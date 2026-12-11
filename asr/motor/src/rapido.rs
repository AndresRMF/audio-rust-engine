//! Paso rápido del decodificador: buffers fijos, kernels propios (`nucleos.cu`), cuBLAS para las multiplicaciones
//! (con el residual sumado en la misma llamada: salida f32 y beta = 1) y el paso entero grabado como CUDA graph.
//!
//! Un paso = un token por fila: ~117 operaciones en la GPU y UNA llamada desde la CPU. La posición, los largos del
//! audio y las filas terminadas viven en la GPU, así el mismo grafo sirve para todos los pasos de un lote de b filas
//! (se graba una vez por b). El prompt entra de a un token por paso. Q/K/V y gate/up van fusionados en una matriz.

use crate::decodificador::{CABEZAS, CABEZAS_KV, DIM_CABEZA, Decodificador, FIN, INTERMEDIO, OCULTO, VOCAB};
use anyhow::{Result, bail};
use candle_core::cuda_backend::cudarc::cublas::{CudaBlas, result as blas, sys as bsys};
use candle_core::cuda_backend::cudarc::driver::{
    CudaFunction, CudaGraph, CudaStream, DevicePtr, LaunchConfig, PushKernelArg, result as dres, sys as dsys,
};
use candle_core::cuda_backend::{CudaStorageSlice, cudarc::nvrtc::Ptx};
use candle_core::{DType, Device, Storage, Tensor};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

pub const B_MAX: usize = 8;
pub const T_MAX: usize = 448; // marcos del codificador de un trozo de ≤ 35 s (≤ 438)
pub const MAX_POS: usize = 456;
const TRAMOS: usize = 8; // atención partida: tramos de posiciones por cabeza // prompt (6) + 448 nuevos + margen
const EPS: f32 = 2.441_406_25e-10;
const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/nucleos.ptx"));

/// Puntero de GPU de un tensor contiguo (el tensor debe seguir vivo).
pub(crate) fn ptr(t: &Tensor) -> Result<u64> {
    if !t.is_contiguous() {
        bail!("tensor no contiguo");
    }
    let (st, l) = t.storage_and_layout();
    let Storage::Cuda(c) = &*st else { bail!("no está en la GPU") };
    let s = c.device.cuda_stream();
    let (p, tam) = match &c.slice {
        CudaStorageSlice::BF16(x) => (x.device_ptr(&s).0, 2),
        CudaStorageSlice::F32(x) => (x.device_ptr(&s).0, 4),
        CudaStorageSlice::U32(x) => (x.device_ptr(&s).0, 4),
        CudaStorageSlice::U8(x) => (x.device_ptr(&s).0, 1),
        _ => bail!("tipo no soportado"),
    };
    Ok(p + (l.start_offset() * tam) as u64)
}

struct CapaP {
    n_auto: u64,
    wqkv: u64,
    aqn: u64,
    akn: u64,
    wo: u64,
    n_cruz: u64,
    wcq: u64,
    cqn: u64,
    wco: u64,
    n_ffn: u64,
    wgu: u64,
    wdown: u64,
    kc: u64,
    vc: u64,
    ck: u64,
    cv: u64,
}

struct Nucleos {
    incrustar: CudaFunction,
    rmsnorm: CudaFunction,
    qk_rope: CudaFunction,
    norma_cabezas: CudaFunction,
    atencion: CudaFunction,
    silu_mul: CudaFunction,
    argmax: CudaFunction,
    avanzar: CudaFunction,
    copiar_cruzada: CudaFunction,
    gemv: Vec<CudaFunction>, // gemv1..gemv8
    atencion_parcial: CudaFunction,
    combinar: CudaFunction,
}

struct Buffers {
    x: u64,
    h: u64,
    qkv: u64,
    q: u64,
    att: u64,
    gu: u64,
    act: u64,
    logits: u64,
    parte: u64,
    ids: u64,
    salida: u64,
    hecho: u64,
    pos: u64,
    inicio: u64,
    largos: u64,
}

pub struct Rapido {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    k: Nucleos,
    capas: Vec<CapaP>,
    emb: u64,
    norma: u64,
    cos: u64,
    sin: u64,
    buf: Buffers,
    bmax: usize,
    _vivos: Vec<Tensor>,
    _pesos: Arc<Vec<Tensor>>,
    grafos: RefCell<HashMap<usize, CudaGraph>>,
    gemv_propio: bool,
    partida: bool,
}

pub(crate) fn cfg(grid: (u32, u32), block: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (grid.0, grid.1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 }
}

macro_rules! lanzar {
    ($s:expr, $f:expr, $c:expr; $($a:expr),* $(,)?) => {{
        let mut lb = $s.stream.launch_builder(&$f);
        $( let v = $a; lb.arg(&v); )*
        unsafe { lb.launch($c) }?;
    }};
}

impl Rapido {
    pub fn new(dec: &Decodificador, dev: &Device) -> Result<Self> {
        Self::con(dec, dev, B_MAX, None)
    }

    /// Otra instancia con su propio estado (cachés, buffers, grafos) para lotes de hasta `bmax` filas, que comparte
    /// los pesos fusionados de `self`: así la voz puede correr entre dos pasos de un archivo sin tocar su estado.
    pub fn otra(&self, dec: &Decodificador, dev: &Device, bmax: usize) -> Result<Self> {
        Self::con(dec, dev, bmax, Some(self))
    }

    fn con(dec: &Decodificador, dev: &Device, bmax: usize, base: Option<&Rapido>) -> Result<Self> {
        let Device::Cuda(cd) = dev else { bail!("hace falta CUDA") };
        let stream = cd.cuda_stream();
        let m = stream.context().load_module(Ptx::from_src(PTX))?;
        let f = |n: &str| m.load_function(n);
        let k = Nucleos {
            incrustar: f("incrustar")?,
            rmsnorm: f("rmsnorm")?,
            qk_rope: f("qk_rope")?,
            norma_cabezas: f("norma_cabezas")?,
            atencion: f("atencion")?,
            silu_mul: f("silu_mul")?,
            argmax: f("argmax")?,
            avanzar: f("avanzar")?,
            copiar_cruzada: f("copiar_cruzada")?,
            atencion_parcial: f("atencion_parcial")?,
            combinar: f("combinar")?,
            gemv: (1..=8).map(|i| f(&format!("gemv{i}"))).collect::<std::result::Result<Vec<_>, _>>()?,
        };
        let mut vivos: Vec<Tensor> = Vec::new();
        let mut pesos: Vec<Tensor> = Vec::new();
        let mut peso = |t: Tensor| -> Result<u64> {
            let t = t.contiguous()?;
            let p = ptr(&t)?;
            pesos.push(t);
            Ok(p)
        };
        let mut fusion = Vec::new();
        for (i, c) in dec.capas.iter().enumerate() {
            fusion.push(match base {
                Some(r) => (r.capas[i].wqkv, r.capas[i].wgu),
                None => (peso(Tensor::cat(&[&c.aq.w, &c.ak.w, &c.av.w], 0)?)?, peso(Tensor::cat(&[&c.gate.w, &c.up.w], 0)?)?),
            });
        }
        let pesos = match base {
            Some(r) => r._pesos.clone(),
            None => Arc::new(pesos),
        };
        let mut guardar = |t: Tensor| -> Result<u64> {
            let t = t.contiguous()?;
            let p = ptr(&t)?;
            vivos.push(t);
            Ok(p)
        };
        let z = |shape: &[usize], dt: DType| Tensor::zeros(shape, dt, dev);
        let mut capas = Vec::new();
        for (c, &(wqkv, wgu)) in dec.capas.iter().zip(&fusion) {
            capas.push(CapaP {
                n_auto: guardar(c.n_auto.clone())?,
                wqkv,
                aqn: guardar(c.aqn.clone())?,
                akn: guardar(c.akn.clone())?,
                wo: guardar(c.ao.w.clone())?,
                n_cruz: guardar(c.n_cruz.clone())?,
                wcq: guardar(c.cq.w.clone())?,
                cqn: guardar(c.cqn.clone())?,
                wco: guardar(c.co.w.clone())?,
                n_ffn: guardar(c.n_ffn.clone())?,
                wgu,
                wdown: guardar(c.down.w.clone())?,
                kc: guardar(z(&[bmax, CABEZAS_KV, MAX_POS, DIM_CABEZA], DType::BF16)?)?,
                vc: guardar(z(&[bmax, CABEZAS_KV, MAX_POS, DIM_CABEZA], DType::BF16)?)?,
                ck: guardar(z(&[bmax, CABEZAS, T_MAX, DIM_CABEZA], DType::BF16)?)?,
                cv: guardar(z(&[bmax, CABEZAS, T_MAX, DIM_CABEZA], DType::BF16)?)?,
            });
        }
        let buf = Buffers {
            x: guardar(z(&[bmax, OCULTO], DType::F32)?)?,
            h: guardar(z(&[bmax, OCULTO], DType::BF16)?)?,
            qkv: guardar(z(&[bmax, 2048], DType::BF16)?)?,
            q: guardar(z(&[bmax, OCULTO], DType::BF16)?)?,
            att: guardar(z(&[bmax, OCULTO], DType::BF16)?)?,
            gu: guardar(z(&[bmax, 2 * INTERMEDIO], DType::BF16)?)?,
            act: guardar(z(&[bmax, INTERMEDIO], DType::BF16)?)?,
            logits: guardar(z(&[bmax, VOCAB], DType::F32)?)?,
            parte: guardar(z(&[bmax, CABEZAS, TRAMOS, 2 + DIM_CABEZA], DType::F32)?)?,
            ids: guardar(z(&[bmax], DType::U32)?)?,
            salida: guardar(z(&[bmax, MAX_POS], DType::U32)?)?,
            hecho: guardar(z(&[bmax], DType::U32)?)?,
            pos: guardar(z(&[1], DType::U32)?)?,
            inicio: guardar(z(&[1], DType::U32)?)?,
            largos: guardar(z(&[bmax], DType::U32)?)?,
        };
        let emb = guardar(dec.emb.clone())?;
        let norma = guardar(dec.norma.clone())?;
        let cos = guardar(dec.cos.clone())?;
        let sin = guardar(dec.sin.clone())?;
        // espacio de trabajo propio para cuBLAS: así no pide memoria mientras se graba el grafo
        let ws_bytes = 32 << 20;
        let ws = guardar(z(&[ws_bytes], DType::U8)?)?;
        let blas = CudaBlas::new(stream.clone())?;
        unsafe { bsys::cublasSetWorkspace_v2(*blas.handle(), ws as *mut _, ws_bytes).result()? };
        Ok(Self { stream, blas, k, capas, emb, norma, cos, sin, buf, bmax, _vivos: vivos, _pesos: pesos, grafos: RefCell::new(HashMap::new()),
                  gemv_propio: std::env::var("GEMV_PROPIO").is_ok(),
                  partida: std::env::var("ATENCION_PARTIDA").is_ok() })
    }

    /// y (b, sale) = x (b, entra) · Wᵀ (+ beta·y). W (sale, entra) bf16, x bf16; y en f32 o bf16; acumula en f32.
    fn gemm(&self, w: u64, x: u64, y: u64, sale: usize, b: usize, entra: usize, y_f32: bool, beta: f32) -> Result<()> {
        if self.gemv_propio && b <= 8 {
            let g = (sale as u32).div_ceil(8);
            lanzar!(self, self.k.gemv[b - 1], cfg((g, 1), 256); w, x, y, sale as i32, entra as i32, y_f32 as i32, (beta != 0.0) as i32);
            return Ok(());
        }
        let alfa = 1.0f32;
        let tipo_y = if y_f32 { bsys::cudaDataType::CUDA_R_32F } else { bsys::cudaDataType::CUDA_R_16BF };
        unsafe {
            blas::gemm_ex(
                *self.blas.handle(),
                bsys::cublasOperation_t::CUBLAS_OP_T,
                bsys::cublasOperation_t::CUBLAS_OP_N,
                sale as i32,
                b as i32,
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
                sale as i32,
                bsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                bsys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )?
        };
        Ok(())
    }

    /// Atención de un paso para b filas y 8 cabezas de Q: partida en TRAMOS (por omisión) o en un bloque por cabeza.
    #[allow(clippy::too_many_arguments)]
    fn atender(&self, b: usize, q: u64, kk: u64, vv: u64, nkv: i32, tmax: i32, largos: u64, por_fila: i32, extra: i32, escala: f32) -> Result<()> {
        let (k, bf, bb) = (&self.k, &self.buf, b as u32);
        if self.partida {
            let c = LaunchConfig { grid_dim: (8, bb, TRAMOS as u32), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            lanzar!(self, k.atencion_parcial, c; q, kk, vv, bf.parte, 8i32, nkv, tmax, largos, por_fila, extra, escala);
            lanzar!(self, k.combinar, cfg((8, bb), 128); bf.parte, bf.att, 8i32, TRAMOS as i32);
        } else {
            lanzar!(self, k.atencion, cfg((8, bb), 512); q, kk, vv, bf.att, 8i32, nkv, tmax, largos, por_fila, extra, escala);
        }
        Ok(())
    }

    /// Encola un paso completo para b filas (lo que se graba en el grafo).
    fn encolar_paso(&self, b: usize) -> Result<()> {
        let (k, bf) = (&self.k, &self.buf);
        let bb = b as u32;
        let escala = (DIM_CABEZA as f32).powf(-0.5);
        let (h, mp, tm) = (OCULTO as i32, MAX_POS as i32, T_MAX as i32);
        lanzar!(self, k.incrustar, cfg((bb, 1), 256); self.emb, bf.ids, bf.x, h);
        for c in &self.capas {
            // autoatención
            lanzar!(self, k.rmsnorm, cfg((bb, 1), 256); bf.x, c.n_auto, bf.h, h, EPS);
            self.gemm(c.wqkv, bf.h, bf.qkv, 2048, b, OCULTO, false, 0.0)?;
            lanzar!(self, k.qk_rope, cfg((12, bb), 128); bf.qkv, c.aqn, c.akn, self.cos, self.sin, bf.pos, bf.q, c.kc, c.vc, mp, EPS);
            self.atender(b, bf.q, c.kc, c.vc, 4, mp, bf.pos, 0, 1, escala)?;
            self.gemm(c.wo, bf.att, bf.x, OCULTO, b, OCULTO, true, 1.0)?;
            // cruzada con el audio
            lanzar!(self, k.rmsnorm, cfg((bb, 1), 256); bf.x, c.n_cruz, bf.h, h, EPS);
            self.gemm(c.wcq, bf.h, bf.qkv, OCULTO, b, OCULTO, false, 0.0)?;
            lanzar!(self, k.norma_cabezas, cfg((8, bb), 128); bf.qkv, c.cqn, bf.q, EPS);
            self.atender(b, bf.q, c.ck, c.cv, 8, tm, bf.largos, 1, 0, escala)?;
            self.gemm(c.wco, bf.att, bf.x, OCULTO, b, OCULTO, true, 1.0)?;
            // SwiGLU
            lanzar!(self, k.rmsnorm, cfg((bb, 1), 256); bf.x, c.n_ffn, bf.h, h, EPS);
            self.gemm(c.wgu, bf.h, bf.gu, 2 * INTERMEDIO, b, OCULTO, false, 0.0)?;
            let n = (b * INTERMEDIO) as u32;
            lanzar!(self, k.silu_mul, cfg((n.div_ceil(256), 1), 256); bf.gu, bf.act, INTERMEDIO as i32, b as i32);
            self.gemm(c.wdown, bf.act, bf.x, OCULTO, b, INTERMEDIO, true, 1.0)?;
        }
        lanzar!(self, k.rmsnorm, cfg((bb, 1), 256); bf.x, self.norma, bf.h, h, EPS);
        self.gemm(self.emb, bf.h, bf.logits, VOCAB, b, OCULTO, true, 0.0)?;
        lanzar!(self, k.argmax, cfg((bb, 1), 1024); bf.logits, VOCAB as i32, bf.ids, bf.salida, bf.hecho, bf.pos, bf.inicio, mp);
        lanzar!(self, k.avanzar, cfg((1, 1), 1); bf.pos);
        Ok(())
    }

    fn con_grafo<T>(&self, b: usize, f: impl FnOnce(&CudaGraph) -> Result<T>) -> Result<T> {
        if !self.grafos.borrow().contains_key(&b) {
            self.encolar_paso(b)?; // una vez sin grabar: cuBLAS elige y prepara sus kernels
            self.stream.synchronize()?;
            self.stream.begin_capture(dsys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let r = self.encolar_paso(b);
            let g = self.stream.end_capture(dsys::CUgraphInstantiate_flags(0))?;
            r?;
            let Some(g) = g else { bail!("no se grabó el grafo") };
            g.upload()?;
            self.grafos.borrow_mut().insert(b, g);
        }
        f(&self.grafos.borrow()[&b])
    }

    fn htod(&self, dst: u64, src: &[u32]) -> Result<()> {
        unsafe { dres::memcpy_htod_async(dst, src, self.stream.cu_stream())? };
        Ok(())
    }

    fn dtoh(&self, src: u64, n: usize) -> Result<Vec<u32>> {
        let mut v = vec![0u32; n];
        unsafe { dres::memcpy_dtoh_async(&mut v, src, self.stream.cu_stream())? };
        self.stream.synchronize()?;
        Ok(v)
    }

    /// Búsqueda voraz, como `Decodificador::generar`. Lotes de más de B_MAX filas van por partes.
    /// `ceder` se llama cada 4 tokens con la GPU libre (para atender la voz en otra instancia).
    pub fn generar(&self, dec: &Decodificador, audio: &Tensor, largos: &[usize], prompt: &[u32], max_nuevos: usize,
                   ceder: &dyn Fn()) -> Result<Vec<Vec<u32>>> {
        let b = largos.len();
        if b > self.bmax {
            let mut out = Vec::new();
            for i in (0..b).step_by(self.bmax) {
                let n = self.bmax.min(b - i);
                out.extend(self.generar(dec, &audio.narrow(0, i, n)?, &largos[i..i + n], prompt, max_nuevos, ceder)?);
            }
            return Ok(out);
        }
        let t = audio.dim(1)?;
        if t > T_MAX || prompt.len() + max_nuevos > MAX_POS {
            bail!("fuera de los límites del paso rápido (T = {t})");
        }
        self.con_grafo(b, |grafo| {
            // K/V del audio a los buffers fijos (el grafo lee siempre los mismos)
            let cache = dec.preparar(audio, largos)?;
            let total = (b * CABEZAS * t * DIM_CABEZA) as i32;
            for (c, (ka, va)) in self.capas.iter().zip(&cache.audio) {
                for (src, dst) in [(ka, c.ck), (va, c.cv)] {
                    let src = src.contiguous()?;
                    lanzar!(self, self.k.copiar_cruzada, cfg(((total as u32).div_ceil(256), 1), 256); ptr(&src)?, dst, t as i32, T_MAX as i32, total);
                    self.stream.synchronize()?; // `src` vive hasta aquí
                }
            }
            let largos_u: Vec<u32> = largos.iter().map(|&l| l as u32).collect();
            self.htod(self.buf.largos, &largos_u)?;
            self.htod(self.buf.pos, &[0])?;
            self.htod(self.buf.inicio, &[prompt.len() as u32])?;
            self.htod(self.buf.hecho, &vec![0u32; self.bmax])?;
            for &tok in prompt {
                self.htod(self.buf.ids, &vec![tok; b])?;
                grafo.launch()?;
            }
            let mut n = 1; // el último paso del prompt ya dio el primer token
            while n < max_nuevos {
                if (n - 1) % 4 == 0 {
                    if self.dtoh(self.buf.hecho, b)?.iter().all(|&h| h != 0) {
                        break;
                    }
                    ceder();
                }
                grafo.launch()?;
                n += 1;
            }
            let sal = self.dtoh(self.buf.salida, self.bmax * MAX_POS)?;
            let p0 = prompt.len() - 1;
            Ok((0..b)
                .map(|f| {
                    let fila = &sal[f * MAX_POS + p0..f * MAX_POS + p0 + n];
                    match fila.iter().position(|&x| x == FIN) {
                        Some(i) => fila[..=i].to_vec(),
                        None => fila.to_vec(),
                    }
                })
                .collect())
        })
    }
}
