//! Camino rápido de los 48 bloques del codificador: cuBLAS para las multiplicaciones (las que caen al residual salen
//! en f32 con beta = 1, sumadas en la misma llamada) y kernels propios fundidos (`cod_nucleos.cu`) para lo demás.
//! El sesgo de cada multiplicación que cae al residual queda «pendiente» y lo suma la RMSNorm siguiente.
//! Por bloque: ~20 lanzamientos (candle hacía ~100, cada uno con su copia de forma a la GPU).

use crate::codificador::{Bloque, CABEZAS, DIM_CABEZA, INTERMEDIO, OCULTO, Salida, Submuestreo, largo_paso2};
use crate::rapido::{cfg, ptr};
use anyhow::{Result, bail};
use candle_core::cuda_backend::cudarc::cublas::{CudaBlas, result as blas, sys as bsys};
use candle_core::cuda_backend::cudarc::driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use candle_core::cuda_backend::cudarc::nvrtc::Ptx;
use candle_core::{DType, Device, Tensor};
use std::sync::Arc;

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/cod_nucleos.ptx"));
const EPS: f32 = 2.441_406_25e-10;
pub const T_MAX: usize = 4096; // marcos del codificador que cubre la tabla de RoPE (≈ 5 min de audio)

macro_rules! lanzar {
    ($s:expr, $f:expr, $c:expr; $($a:expr),* $(,)?) => {{
        let mut lb = $s.stream.launch_builder(&$f);
        $( let v = $a; lb.arg(&v); )*
        unsafe { lb.launch($c) }?;
    }};
}

struct CapaC {
    n_ffn1: u64,
    ffn1: [u64; 6], // gate.w, up.w, down.w, gate.b, up.b, down.b
    n_att: u64,
    wq: u64,
    wk: u64,
    wv: u64,
    wo: u64,
    bo: u64,
    qn: u64,
    kn: u64,
    n_conv: u64,
    pw1: u64,
    pw1_b: u64,
    dw_w: u64,
    dw_b: u64,
    bn_esc: u64,
    bn_corr: u64,
    pw2: u64,
    pw2_b: u64,
    n_ffn2: u64,
    ffn2: [u64; 6],
}

struct Nucleos {
    rms_res: CudaFunction,
    swiglu: CudaFunction,
    cabezas: CudaFunction,
    softmax_mascara: CudaFunction,
    a_bf16: CudaFunction,
    glu: CudaFunction,
    atencion_flash: CudaFunction,
    depthwise: CudaFunction,
    sub_conv01: CudaFunction,
    sub_dw: CudaFunction,
    sub_pw_fin: CudaFunction,
    sesgo_a_residual: CudaFunction,
}

struct SubC {
    w0: u64,
    b0: u64,
    dw: [(u64, u64); 2],
    pw: [(u64, u64); 2],
    sal_w: u64, // columnas permutadas: (frecuencia, canal) en vez de (canal, frecuencia)
    sal_b: u64,
}

pub struct CodRapido {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    k: Nucleos,
    capas: Vec<CapaC>,
    sub: SubC,
    norma: u64,
    cos: u64,
    sin: u64,
    dev: Device,
    _vivos: Vec<Tensor>,
    tf32: bool,
    flash: bool,
}

fn rejilla(total: usize) -> LaunchConfig {
    cfg(((total.div_ceil(256)).min(65535 * 4) as u32, 1), 256)
}

impl CodRapido {
    pub fn new(sub: &Submuestreo, bloques: &[Bloque], norma: &Tensor, inv_freq: &[f32], dev: &Device) -> Result<Self> {
        let Device::Cuda(cd) = dev else { bail!("hace falta CUDA") };
        let stream = cd.cuda_stream();
        let m = stream.context().load_module(Ptx::from_src(PTX))?;
        let f = |n: &str| m.load_function(n);
        let k = Nucleos {
            rms_res: f("rms_res")?,
            swiglu: f("swiglu")?,
            cabezas: f("cabezas")?,
            softmax_mascara: f("softmax_mascara")?,
            a_bf16: f("a_bf16")?,
            glu: f("glu")?,
            atencion_flash: f("atencion_flash")?,
            depthwise: f("depthwise")?,
            sub_conv01: f("sub_conv01")?,
            sub_dw: f("sub_dw")?,
            sub_pw_fin: f("sub_pw_fin")?,
            sesgo_a_residual: f("sesgo_a_residual")?,
        };
        let mut vivos: Vec<Tensor> = Vec::new();
        let mut g = |t: &Tensor| -> Result<u64> {
            let t = t.contiguous()?;
            let p = ptr(&t)?;
            vivos.push(t);
            Ok(p)
        };
        let mut capas = Vec::new();
        for bl in bloques {
            let ffn = |g: &mut dyn FnMut(&Tensor) -> Result<u64>, x: &crate::codificador::Ffn| -> Result<[u64; 6]> {
                Ok([g(&x.gate.w)?, g(&x.up.w)?, g(&x.down.w)?, g(x.gate.b.as_ref().unwrap())?, g(x.up.b.as_ref().unwrap())?,
                    g(x.down.b.as_ref().unwrap())?])
            };
            let c = &bl.conv;
            let f32c = |t: &Tensor| t.to_dtype(DType::F32)?.flatten_all();
            capas.push(CapaC {
                n_ffn1: g(&bl.n_ffn1)?,
                ffn1: ffn(&mut g, &bl.ffn1)?,
                n_att: g(&bl.n_att)?,
                wq: g(&bl.att.q.w)?,
                wk: g(&bl.att.k.w)?,
                wv: g(&bl.att.v.w)?,
                wo: g(&bl.att.o.w)?,
                bo: g(bl.att.o.b.as_ref().unwrap())?,
                qn: g(&bl.att.qn)?,
                kn: g(&bl.att.kn)?,
                n_conv: g(&bl.n_conv)?,
                pw1: g(&c.pw1.w)?,
                pw1_b: g(c.pw1.b.as_ref().unwrap())?,
                dw_w: g(&f32c(&c.dw_w)?)?,
                dw_b: g(&f32c(&c.dw_b)?)?,
                bn_esc: g(&f32c(&c.bn_escala)?)?,
                bn_corr: g(&f32c(&c.bn_corr)?)?,
                pw2: g(&c.pw2.w)?,
                pw2_b: g(c.pw2.b.as_ref().unwrap())?,
                n_ffn2: g(&bl.n_ffn2)?,
                ffn2: ffn(&mut g, &bl.ffn2)?,
            });
        }
        let norma = g(norma)?;
        let sw = sub.salida.w.reshape((OCULTO, 256, 16))?.transpose(1, 2)?.reshape((OCULTO, 4096))?;
        let subc = SubC {
            w0: g(&sub.c0_w)?,
            b0: g(&sub.c0_b)?,
            dw: [(g(&sub.dw[0].0)?, g(&sub.dw[0].1)?), (g(&sub.dw[1].0)?, g(&sub.dw[1].1)?)],
            pw: [(g(&sub.pw[0].w)?, g(sub.pw[0].b.as_ref().unwrap())?), (g(&sub.pw[1].w)?, g(sub.pw[1].b.as_ref().unwrap())?)],
            sal_w: g(&sw)?,
            sal_b: g(sub.salida.b.as_ref().unwrap())?,
        };
        // tabla de RoPE como el camino de candle: ángulo en f32, coseno/seno en f32 y redondeados a bf16
        let a: Vec<f32> = (0..T_MAX).flat_map(|p| inv_freq.iter().map(move |w| p as f32 * w)).collect();
        let a = Tensor::from_vec(a, (T_MAX, DIM_CABEZA / 2), dev)?;
        let cos = g(&a.cos()?.to_dtype(DType::BF16)?)?;
        let sin = g(&a.sin()?.to_dtype(DType::BF16)?)?;
        let blas = CudaBlas::new(stream.clone())?;
        Ok(Self { stream, blas, k, capas, sub: subc, norma, cos, sin, dev: dev.clone(), _vivos: vivos, tf32: std::env::var("PV_F32").is_err(), flash: std::env::var("ATENCION_FLASH").is_ok() })
    }

    /// Y (n, sale) [columnas desde y, paso de fila ldy] = alfa · X (n, entra) · Wᵀ + beta · Y. W (sale, entra) bf16.
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, w: u64, x: u64, y: u64, sale: usize, n: usize, entra: usize, ldy: usize, y_f32: bool, alfa: f32, beta: f32) -> Result<()> {
        let tipo_y = if y_f32 { bsys::cudaDataType::CUDA_R_32F } else { bsys::cudaDataType::CUDA_R_16BF };
        unsafe {
            blas::gemm_ex(
                *self.blas.handle(),
                bsys::cublasOperation_t::CUBLAS_OP_T,
                bsys::cublasOperation_t::CUBLAS_OP_N,
                sale as i32,
                n as i32,
                entra as i32,
                &alfa as *const f32 as *const _,
                w as *const _,
                bsys::cudaDataType::CUDA_R_16BF,
                entra as i32,
                x as *const _,
                bsys::cudaDataType::CUDA_R_16BF,
                entra as i32,
                &beta as *const f32 as *const _,
                y as *mut _,
                tipo_y,
                ldy as i32,
                bsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                bsys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )?
        };
        Ok(())
    }

    /// Codificador completo: mel (b, marcos, 128) bf16 → submuestreo ×8 → 48 bloques → RMSNorm final.
    pub fn forward(&self, mel: &Tensor, validos: &[usize], guardar: &[usize]) -> Result<Salida> {
        let (x_t, h, largos) = self.submuestreo(mel, validos)?;
        let (salida, capas) = self.bloques(x_t, &largos, guardar)?;
        Ok(Salida { sub: h, capas, salida, largos })
    }

    /// Submuestreo ×8 con kernels propios, en «canales al final». Devuelve el residual f32 (b, t/8, 1280), la misma
    /// salida en bf16 y los largos válidos.
    fn submuestreo(&self, mel: &Tensor, validos: &[usize]) -> Result<(Tensor, Tensor, Vec<usize>)> {
        let (bt, t0, _) = mel.dims3()?;
        let mel = mel.contiguous()?;
        let (t1, t2) = (largo_paso2(t0), largo_paso2(largo_paso2(t0)));
        let t3 = largo_paso2(t2);
        let l1: Vec<usize> = validos.iter().map(|&l| largo_paso2(l)).collect();
        let l2: Vec<usize> = l1.iter().map(|&l| largo_paso2(l)).collect();
        let l3: Vec<usize> = l2.iter().map(|&l| largo_paso2(l)).collect();
        let todos: Vec<u32> = [validos, &l1, &l2, &l3].iter().flat_map(|v| v.iter().map(|&x| x as u32)).collect();
        let dev = &self.dev;
        let l_t = Tensor::from_vec(todos, 4 * bt, dev)?;
        let ll = ptr(&l_t)?;
        let (s, kn) = (&self.sub, &self.k);
        let z = |sh: &[usize], dt: DType| Tensor::zeros(sh, dt, dev);
        let a_t = z(&[bt, t2, 32, 256], DType::BF16)?;
        let b_t = z(&[bt, t2, 32, 256], DType::BF16)?;
        let (a, bb) = (ptr(&a_t)?, ptr(&b_t)?);
        let c = LaunchConfig { grid_dim: (32, t2 as u32, bt as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        lanzar!(self, kn.sub_conv01, c; ptr(&mel)?, s.w0, s.b0, s.dw[0].0, s.dw[0].1, ll, bt as i32, t0 as i32, t1 as i32, t2 as i32, a);
        let filas2 = bt * t2 * 32;
        self.gemm(s.pw[0].0, a, bb, 256, filas2, 256, 256, false, 1.0, 0.0)?;
        lanzar!(self, kn.sub_pw_fin, rejilla(filas2 * 256); bb, s.pw[0].1, ll + (8 * bt) as u64, t2 as i32, 32i32, filas2 * 256);
        let c = LaunchConfig { grid_dim: (16, t3 as u32, bt as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        lanzar!(self, kn.sub_dw, c; bb, s.dw[1].0, s.dw[1].1, ll + (12 * bt) as u64, t2 as i32, 32i32, t3 as i32, a);
        let filas3 = bt * t3 * 16;
        self.gemm(s.pw[1].0, a, bb, 256, filas3, 256, 256, false, 1.0, 0.0)?;
        lanzar!(self, kn.sub_pw_fin, rejilla(filas3 * 256); bb, s.pw[1].1, ll + (12 * bt) as u64, t3 as i32, 16i32, filas3 * 256);
        // (b·t3, 16·256) · W'ᵀ → (b·t3, 1280); el sesgo y el paso a f32 en un kernel
        let n = bt * t3;
        let y = z(&[n, OCULTO], DType::BF16)?;
        self.gemm(s.sal_w, bb, ptr(&y)?, OCULTO, n, 4096, OCULTO, false, 1.0, 0.0)?;
        let x_t = z(&[bt, t3, OCULTO], DType::F32)?;
        let h = z(&[bt, t3, OCULTO], DType::BF16)?;
        lanzar!(self, kn.sesgo_a_residual, rejilla(n * OCULTO); ptr(&y)?, s.sal_b, ptr(&x_t)?, ptr(&h)?, n * OCULTO);
        Ok((x_t, h, l3))
    }

    /// Los 48 bloques + RMSNorm final sobre el residual x (b, t, 1280) f32 (se modifica). Devuelve la salida (bf16)
    /// y, para cada índice de `guardar`, la salida de ese bloque (f32, antes de la norma), como el camino de candle.
    fn bloques(&self, x_t: Tensor, largos: &[usize], guardar: &[usize]) -> Result<(Tensor, Vec<(usize, Tensor)>)> {
        let (bt, t, _) = x_t.dims3()?;
        if t > T_MAX {
            bail!("{t} marcos > {T_MAX}");
        }
        let n = bt * t;
        let dev = &self.dev;
        let z = |s: &[usize], dt: DType| Tensor::zeros(s, dt, dev);
        let a_t = z(&[n, OCULTO], DType::BF16)?; // entrada normalizada de cada subcapa
        let gu_t = z(&[n, 2 * INTERMEDIO], DType::BF16)?; // gate|up, qkv o pw1
        let act_t = z(&[n, INTERMEDIO], DType::BF16)?; // SwiGLU / GLU / depthwise
        let tp = if self.flash { t.div_ceil(64) * 64 } else { t };
        let q_t = z(&[bt, CABEZAS, tp, DIM_CABEZA], DType::BF16)?;
        let k_t = z(&[bt, CABEZAS, tp, DIM_CABEZA], DType::BF16)?;
        let v_t = z(&[bt, CABEZAS, tp, DIM_CABEZA], DType::F32)?;
        let s_t = z(&[if self.flash { 1 } else { bt * CABEZAS * t * t }], DType::F32)?;
        let o_t = z(&[n, OCULTO], DType::F32)?;
        let l_t = Tensor::from_vec(largos.iter().map(|&l| l as u32).collect::<Vec<u32>>(), bt, dev)?;
        let (x, a, gu, act, q, kk, v, s, o, ll) =
            (ptr(&x_t)?, ptr(&a_t)?, ptr(&gu_t)?, ptr(&act_t)?, ptr(&q_t)?, ptr(&k_t)?, ptr(&v_t)?, ptr(&s_t)?, ptr(&o_t)?, ptr(&l_t)?);
        let (kn, hd, im) = (&self.k, OCULTO, INTERMEDIO);
        let filas = cfg((n as u32, 1), 320);
        let nulo = 0u64;
        // sesgo pendiente del residual: (puntero, factor)
        let mut pend: (u64, f32) = (0, 0.0);
        let mut capas_out = Vec::new();
        let escala = (DIM_CABEZA as f32).powf(-0.5);
        let ti = t as i32;
        for (i, c) in self.capas.iter().enumerate() {
            // ½ FFN 1
            lanzar!(self, kn.rms_res, filas; x, pend.0, pend.1, c.n_ffn1, a, EPS);
            self.ffn(&c.ffn1, a, gu, act, x, n)?;
            pend = (c.ffn1[5], 0.5);
            // atención
            lanzar!(self, kn.rms_res, filas; x, pend.0, pend.1, c.n_att, a, EPS);
            for (j, w) in [c.wq, c.wk, c.wv].into_iter().enumerate() {
                self.gemm(w, a, gu + (j * hd * 2) as u64, hd, n, hd, 3 * hd, false, 1.0, 0.0)?;
            }
            let ccab = LaunchConfig { grid_dim: (n as u32, 3 * CABEZAS as u32, 1), block_dim: (DIM_CABEZA as u32, 1, 1), shared_mem_bytes: 0 };
            lanzar!(self, kn.cabezas, ccab; gu, c.qn, c.kn, self.cos, self.sin, q, kk, v, ti, tp as i32, EPS);
            if self.flash {
                let cf = LaunchConfig { grid_dim: ((tp / 64) as u32, CABEZAS as u32, bt as u32), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                lanzar!(self, kn.atencion_flash, cf; q, kk, v, ll, ti, tp as i32, escala, a);
            } else {
                self.atencion(q, kk, v, s, o, ll, bt, t, escala)?;
                lanzar!(self, kn.a_bf16, rejilla(n * hd); o, a, n * hd);
            }
            self.gemm(c.wo, a, x, hd, n, hd, hd, true, 1.0, 1.0)?;
            pend = (c.bo, 1.0);
            // convolución
            lanzar!(self, kn.rms_res, filas; x, pend.0, pend.1, c.n_conv, a, EPS);
            self.gemm(c.pw1, a, gu, 2 * hd, n, hd, 2 * hd, false, 1.0, 0.0)?;
            lanzar!(self, kn.glu, rejilla(n * hd); gu, c.pw1_b, ll, ti, a, n * hd);
            lanzar!(self, kn.depthwise, rejilla(n * hd); a, c.dw_w, c.dw_b, c.bn_esc, c.bn_corr, ti, act, n * hd);
            self.gemm(c.pw2, act, x, hd, n, hd, hd, true, 1.0, 1.0)?;
            pend = (c.pw2_b, 1.0);
            // ½ FFN 2
            lanzar!(self, kn.rms_res, filas; x, pend.0, pend.1, c.n_ffn2, a, EPS);
            self.ffn(&c.ffn2, a, gu, act, x, n)?;
            pend = (c.ffn2[5], 0.5);
            if guardar.contains(&i) {
                lanzar!(self, kn.rms_res, filas; x, pend.0, pend.1, nulo, nulo, EPS);
                pend = (0, 0.0);
                capas_out.push((i, x_t.copy()?.reshape((bt, t, hd))?));
            }
            let _ = im;
        }
        let sal = z(&[bt, t, hd], DType::BF16)?;
        lanzar!(self, kn.rms_res, filas; x, pend.0, pend.1, self.norma, ptr(&sal)?, EPS);
        Ok((sal, capas_out))
    }

    /// x += ½·(SwiGLU(a)·W_downᵀ) en f32; el sesgo de down queda pendiente.
    fn ffn(&self, w: &[u64; 6], a: u64, gu: u64, act: u64, x: u64, n: usize) -> Result<()> {
        let (hd, im) = (OCULTO, INTERMEDIO);
        self.gemm(w[0], a, gu, im, n, hd, 2 * im, false, 1.0, 0.0)?;
        self.gemm(w[1], a, gu + (im * 2) as u64, im, n, hd, 2 * im, false, 1.0, 0.0)?;
        lanzar!(self, self.k.swiglu, rejilla(n * im); gu, w[3], w[4], act, im as i32, n * im);
        self.gemm(w[2], act, x, hd, n, im, hd, true, 0.5, 1.0)
    }

    /// Atención completa en f32: S = escala·Q·Kᵀ (bf16 → f32), softmax con máscara, O = P·V (f32) escrita en (b, t, 8·160).
    #[allow(clippy::too_many_arguments)]
    fn atencion(&self, q: u64, k: u64, v: u64, s: u64, o: u64, ll: u64, bt: usize, t: usize, escala: f32) -> Result<()> {
        let (d, nh) = (DIM_CABEZA, CABEZAS);
        let (uno, cero) = (1.0f32, 0.0f32);
        unsafe {
            blas::gemm_strided_batched_ex(
                *self.blas.handle(),
                bsys::cublasOperation_t::CUBLAS_OP_T,
                bsys::cublasOperation_t::CUBLAS_OP_N,
                t as i32,
                t as i32,
                d as i32,
                &escala as *const f32 as *const _,
                k as *const _,
                bsys::cudaDataType::CUDA_R_16BF,
                d as i32,
                (t * d) as i64,
                q as *const _,
                bsys::cudaDataType::CUDA_R_16BF,
                d as i32,
                (t * d) as i64,
                &cero as *const f32 as *const _,
                s as *mut _,
                bsys::cudaDataType::CUDA_R_32F,
                t as i32,
                (t * t) as i64,
                (bt * nh) as i32,
                bsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                bsys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )?;
        }
        let c = LaunchConfig { grid_dim: (t as u32, nh as u32, bt as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        lanzar!(self, self.k.softmax_mascara, c; s, ll, t as i32);
        for fila in 0..bt {
            // salida de la cabeza h en (fila, τ, h·160): columnas con paso 8·160 entre posiciones
            unsafe {
                blas::gemm_strided_batched_ex(
                    *self.blas.handle(),
                    bsys::cublasOperation_t::CUBLAS_OP_N,
                    bsys::cublasOperation_t::CUBLAS_OP_N,
                    d as i32,
                    t as i32,
                    t as i32,
                    &uno as *const f32 as *const _,
                    (v + (fila * nh * t * d * 4) as u64) as *const _,
                    bsys::cudaDataType::CUDA_R_32F,
                    d as i32,
                    (t * d) as i64,
                    (s + (fila * nh * t * t * 4) as u64) as *const _,
                    bsys::cudaDataType::CUDA_R_32F,
                    t as i32,
                    (t * t) as i64,
                    &cero as *const f32 as *const _,
                    (o + (fila * t * nh * d * 4) as u64) as *mut _,
                    bsys::cudaDataType::CUDA_R_32F,
                    (nh * d) as i32,
                    d as i64,
                    nh as i32,
                    if self.tf32 { bsys::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32 } else { bsys::cublasComputeType_t::CUBLAS_COMPUTE_32F },
                    bsys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )?;
            }
        }
        Ok(())
    }
}
