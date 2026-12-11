//! Paso rápido de Higgs: buffers fijos, kernels propios (`nucleos.cu`), cuBLAS para las multiplicaciones (residual en
//! f32 sumado en la misma llamada, beta = 1) y el paso entero grabado como CUDA graph por tamaño de lote.
//!
//! Un paso = un cuadro de audio (40 ms) por fila: embedding de los 8 códigos → 36 capas → cabeza de audio →
//! muestreo → patrón de retardo y parada. La posición, el paso del azar y el estado de cada fila viven en la GPU:
//! la CPU solo lanza el grafo y mira cada tanto si todas terminaron.

use crate::modelo::{Peso, AUDIO_LOGITS, CABEZAS, CABEZAS_KV, CB, DIM, EPS, INTERMEDIO, MAX_POS, Modelo, OCULTO, QKV};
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

pub const MAX_GEN: usize = 2048;
const S_ATN: usize = 32;
pub(crate) const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/nucleos.ptx"));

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
        CudaStorageSlice::I64(x) => (x.device_ptr(&s).0, 8),
        CudaStorageSlice::U8(x) => (x.device_ptr(&s).0, 1),
        _ => bail!("tipo no soportado"),
    };
    Ok(p + (l.start_offset() * tam) as u64)
}

struct CapaP {
    n_in: u64,
    wqkv: u64,
    qn: u64,
    kn: u64,
    wo: u64,
    n_post: u64,
    wgu: u64,
    wdown: u64,
    kc: u64,
    vc: u64,
}

struct Nucleos {
    incrustar_audio: CudaFunction,
    rmsnorm: CudaFunction,
    qk_rope: CudaFunction,
    atencion_parcial: CudaFunction,
    combinar: CudaFunction,
    silu_mul: CudaFunction,
    muestrear: CudaFunction,
    avanzar: CudaFunction,
    copiar_kv: CudaFunction,
    gemv: Vec<CudaFunction>,
    gemv_q8: Vec<CudaFunction>,
}

pub struct Buffers {
    pub x: u64,
    h: u64,
    qkv: u64,
    q: u64,
    att: u64,
    gu: u64,
    act: u64,
    pub logits: u64,
    parte: u64,
    pub codigos: u64,
    pub pos: u64,
    pub paso: u64,
    pub estado: u64,
    pub salida: u64,
    pub temp: u64,
    pub top_p: u64,
    pub top_k: u64,
    pub semilla: u64,
}

pub struct Rapido {
    pub stream: Arc<CudaStream>,
    blas: CudaBlas,
    k: Nucleos,
    capas: Vec<CapaP>,
    audio: u64,
    norma: u64,
    cos: u64,
    sin: u64,
    pub buf: Buffers,
    pub bmax: usize,
    _vivos: Vec<Tensor>,
    grafos: RefCell<HashMap<(usize, bool), CudaGraph>>,
    gemv_propio: bool,
    escalas: HashMap<u64, u64>, // pesos int8 → su vector de escalas
}

fn cfg(grid: (u32, u32, u32), block: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: grid, block_dim: (block, 1, 1), shared_mem_bytes: 0 }
}

macro_rules! lanzar {
    ($s:expr, $f:expr, $c:expr; $($a:expr),* $(,)?) => {{
        let mut lb = $s.stream.launch_builder(&$f);
        $( let v = $a; lb.arg(&v); )*
        unsafe { lb.launch($c) }?;
    }};
}

/// Parámetros de muestreo de una fila.
#[derive(Clone, Copy)]
pub struct Perillas {
    pub temperatura: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub semilla: u32,
}

impl Default for Perillas {
    fn default() -> Self {
        Self { temperatura: 1.0, top_p: 0.95, top_k: 50, semilla: 1234 }
    }
}

impl Rapido {
    pub fn new(m: &Modelo, dev: &Device, bmax: usize) -> Result<Self> {
        let Device::Cuda(cd) = dev else { bail!("hace falta CUDA") };
        let stream = cd.cuda_stream();
        let md = stream.context().load_module(Ptx::from_src(PTX))?;
        let f = |n: &str| md.load_function(n);
        let k = Nucleos {
            incrustar_audio: f("incrustar_audio")?,
            rmsnorm: f("rmsnorm")?,
            qk_rope: f("qk_rope")?,
            atencion_parcial: f("atencion_parcial")?,
            combinar: f("combinar")?,
            silu_mul: f("silu_mul")?,
            muestrear: f("muestrear")?,
            avanzar: f("avanzar")?,
            copiar_kv: f("copiar_kv")?,
            gemv: (1..=8).map(|i| f(&format!("gemv{i}"))).collect::<std::result::Result<Vec<_>, _>>()?,
            gemv_q8: (1..=16).map(|i| f(&format!("gemv_q8_{i}"))).collect::<std::result::Result<Vec<_>, _>>()?,
        };
        // pesos int8 (los cuantizó Modelo::cargar): puntero de q → puntero de sus escalas
        let mut escalas: HashMap<u64, u64> = HashMap::new();
        let mut vivos: Vec<Tensor> = Vec::new();
        let mut guardar = |t: Tensor| -> Result<u64> {
            let t = t.contiguous()?;
            let p = ptr(&t)?;
            vivos.push(t);
            Ok(p)
        };
        let z = |shape: &[usize], dt: DType| Tensor::zeros(shape, dt, dev);
        let mut capas = Vec::new();
        let mut peso = |w: &Peso, guardar: &mut dyn FnMut(Tensor) -> Result<u64>| -> Result<u64> {
            match w {
                Peso::Bf16(t) => guardar(t.clone()),
                Peso::Q8 { q, esc } => {
                    let p = guardar(q.clone())?;
                    escalas.insert(p, guardar(esc.clone())?);
                    Ok(p)
                }
            }
        };
        for c in &m.capas {
            capas.push(CapaP {
                n_in: guardar(c.n_in.clone())?,
                wqkv: peso(&c.wqkv, &mut guardar)?,
                qn: guardar(c.qn.clone())?,
                kn: guardar(c.kn.clone())?,
                wo: peso(&c.wo, &mut guardar)?,
                n_post: guardar(c.n_post.clone())?,
                wgu: peso(&c.wgu, &mut guardar)?,
                wdown: peso(&c.wdown, &mut guardar)?,
                kc: guardar(z(&[bmax, CABEZAS_KV, MAX_POS, DIM], DType::BF16)?)?,
                vc: guardar(z(&[bmax, CABEZAS_KV, MAX_POS, DIM], DType::BF16)?)?,
            });
        }
        let buf = Buffers {
            x: guardar(z(&[bmax, OCULTO], DType::F32)?)?,
            h: guardar(z(&[bmax, OCULTO], DType::BF16)?)?,
            qkv: guardar(z(&[bmax, QKV], DType::BF16)?)?,
            q: guardar(z(&[bmax, CABEZAS * DIM], DType::BF16)?)?,
            att: guardar(z(&[bmax, CABEZAS * DIM], DType::BF16)?)?,
            gu: guardar(z(&[bmax, 2 * INTERMEDIO], DType::BF16)?)?,
            act: guardar(z(&[bmax, INTERMEDIO], DType::BF16)?)?,
            logits: guardar(z(&[bmax, AUDIO_LOGITS], DType::F32)?)?,
            parte: guardar(z(&[bmax, CABEZAS, S_ATN, 2 + DIM], DType::F32)?)?,
            codigos: guardar(z(&[bmax, CB], DType::U32)?)?,
            pos: guardar(z(&[bmax], DType::U32)?)?,
            paso: guardar(z(&[bmax], DType::U32)?)?,
            estado: guardar(z(&[bmax, 4], DType::U32)?)?,
            salida: guardar(z(&[bmax, MAX_GEN, CB], DType::U32)?)?,
            temp: guardar(z(&[bmax], DType::F32)?)?,
            top_p: guardar(z(&[bmax], DType::F32)?)?,
            top_k: guardar(z(&[bmax], DType::U32)?)?,
            semilla: guardar(z(&[bmax], DType::U32)?)?,
        };
        let audio = guardar(m.audio.clone())?;
        let norma = guardar(m.norma.clone())?;
        let cos = guardar(m.cos.clone())?;
        let sin = guardar(m.sin.clone())?;
        let ws_bytes = 32 << 20;
        let ws = guardar(z(&[ws_bytes], DType::U8)?)?;
        let blas = CudaBlas::new(stream.clone())?;
        unsafe { bsys::cublasSetWorkspace_v2(*blas.handle(), ws as *mut _, ws_bytes).result()? };
        Ok(Self { stream, blas, k, capas, audio, norma, cos, sin, buf, bmax, _vivos: vivos, grafos: RefCell::new(HashMap::new()),
                  gemv_propio: std::env::var("GEMV_PROPIO").is_ok(), escalas })
    }

    /// y (b, sale) = x (b, entra) · Wᵀ (+ beta·y). W (sale, entra) bf16, x bf16; y en f32 o bf16; acumula en f32.
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, w: u64, x: u64, y: u64, sale: usize, b: usize, entra: usize, y_f32: bool, beta: f32) -> Result<()> {
        if let Some(&e) = self.escalas.get(&w) {
            if b > 16 {
                bail!("int8: lote de más de 16");
            }
            let g = (sale as u32).div_ceil(8);
            lanzar!(self, self.k.gemv_q8[b - 1], cfg((g, 1, 1), 256); w, e, x, y, sale as i32, entra as i32, y_f32 as i32, (beta != 0.0) as i32);
            return Ok(());
        }
        if self.gemv_propio && b <= 8 {
            let g = (sale as u32).div_ceil(8);
            lanzar!(self, self.k.gemv[b - 1], cfg((g, 1, 1), 256); w, x, y, sale as i32, entra as i32, y_f32 as i32, (beta != 0.0) as i32);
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

    /// Columna + cabeza: códigos (b, 8) → logits (b, 8208). Con `muestreo`, además elige los códigos del siguiente
    /// paso y avanza el patrón de retardo.
    fn encolar_paso(&self, b: usize, muestreo: bool) -> Result<()> {
        let (k, bf) = (&self.k, &self.buf);
        let bb = b as u32;
        let (h, mp, eps) = (OCULTO as i32, MAX_POS as i32, EPS as f32);
        let escala = (DIM as f32).powf(-0.5);
        lanzar!(self, k.incrustar_audio, cfg((bb, 1, 1), 256); self.audio, bf.codigos, bf.x, h);
        for c in &self.capas {
            lanzar!(self, k.rmsnorm, cfg((bb, 1, 1), 256); bf.x, c.n_in, bf.h, h, eps);
            self.gemm(c.wqkv, bf.h, bf.qkv, QKV, b, OCULTO, false, 0.0)?;
            lanzar!(self, k.qk_rope, cfg(((CABEZAS + CABEZAS_KV) as u32, bb, 1), 128); bf.qkv, c.qn, c.kn, self.cos, self.sin, bf.pos, bf.q, c.kc, c.vc, mp, eps);
            lanzar!(self, k.atencion_parcial, cfg((CABEZAS_KV as u32, bb, S_ATN as u32), 128); bf.q, c.kc, c.vc, bf.parte, bf.pos, mp, escala);
            lanzar!(self, k.combinar, cfg((CABEZAS as u32, bb, 1), 128); bf.parte, bf.att);
            self.gemm(c.wo, bf.att, bf.x, OCULTO, b, CABEZAS * DIM, true, 1.0)?;
            lanzar!(self, k.rmsnorm, cfg((bb, 1, 1), 256); bf.x, c.n_post, bf.h, h, eps);
            self.gemm(c.wgu, bf.h, bf.gu, 2 * INTERMEDIO, b, OCULTO, false, 0.0)?;
            let n = (b * INTERMEDIO) as u32;
            lanzar!(self, k.silu_mul, cfg((n.div_ceil(256), 1, 1), 256); bf.gu, bf.act, INTERMEDIO as i32, b as i32);
            self.gemm(c.wdown, bf.act, bf.x, OCULTO, b, INTERMEDIO, true, 1.0)?;
        }
        lanzar!(self, k.rmsnorm, cfg((bb, 1, 1), 256); bf.x, self.norma, bf.h, h, eps);
        self.gemm(self.audio, bf.h, bf.logits, AUDIO_LOGITS, b, OCULTO, true, 0.0)?;
        if muestreo {
            self.encolar_muestreo(b)?;
        }
        Ok(())
    }

    /// Muestreo + patrón de retardo sobre `logits` para las filas 0..b (dentro del grafo).
    pub fn encolar_muestreo(&self, b: usize) -> Result<()> {
        self.muestrear_filas(0, b)
    }

    /// Lo mismo para las filas ini..ini+n (p. ej. la primera muestra de una fila recién llegada, tras su prefill).
    pub fn muestrear_filas(&self, ini: usize, n: usize) -> Result<()> {
        let (k, bf) = (&self.k, &self.buf);
        let i = ini as i32;
        lanzar!(self, k.muestrear, cfg((CB as u32, n as u32, 1), 1024); bf.logits, bf.temp, bf.top_p, bf.top_k, bf.semilla, bf.paso, bf.codigos, i);
        lanzar!(self, k.avanzar, cfg((1, 1, 1), n as u32); bf.codigos, bf.estado, bf.salida, bf.pos, bf.paso, MAX_GEN as i32, MAX_POS as i32, i);
        Ok(())
    }

    /// Solo el muestreo sobre `logits` (para probarlo).
    pub fn solo_muestrear(&self, b: usize) -> Result<()> {
        let (k, bf) = (&self.k, &self.buf);
        lanzar!(self, k.muestrear, cfg((CB as u32, b as u32, 1), 1024); bf.logits, bf.temp, bf.top_p, bf.top_k, bf.semilla, bf.paso, bf.codigos, 0i32);
        Ok(())
    }

    pub fn paso(&self, b: usize, muestreo: bool) -> Result<()> {
        let clave = (b, muestreo);
        if !self.grafos.borrow().contains_key(&clave) {
            // ensayo sin grabar (cuBLAS elige sus kernels) guardando el estado de las filas, para no tocarlo
            let bf = &self.buf;
            let partes = [(bf.codigos, self.bmax * CB), (bf.pos, self.bmax), (bf.paso, self.bmax), (bf.estado, self.bmax * 4)];
            let guardado: Vec<Vec<u32>> = partes.iter().map(|&(p, n)| self.dtoh(p, n)).collect::<Result<_>>()?;
            self.encolar_paso(b, muestreo)?;
            self.stream.synchronize()?;
            for (&(p, _), v) in partes.iter().zip(&guardado) {
                self.htod(p, v)?;
            }
            self.stream.begin_capture(dsys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let r = self.encolar_paso(b, muestreo);
            let g = self.stream.end_capture(dsys::CUgraphInstantiate_flags(0))?;
            r?;
            let Some(g) = g else { bail!("no se grabó el grafo") };
            g.upload()?;
            self.grafos.borrow_mut().insert(clave, g);
        }
        self.grafos.borrow()[&clave].launch()?;
        Ok(())
    }

    pub fn htod<T: candle_core::cuda_backend::cudarc::driver::DeviceRepr>(&self, dst: u64, src: &[T]) -> Result<()> {
        unsafe { dres::memcpy_htod_async(dst, src, self.stream.cu_stream())? };
        self.stream.synchronize()?;
        Ok(())
    }

    pub fn dtoh(&self, src: u64, n: usize) -> Result<Vec<u32>> {
        let mut v = vec![0u32; n];
        unsafe { dres::memcpy_dtoh_async(&mut v, src, self.stream.cu_stream())? };
        self.stream.synchronize()?;
        Ok(v)
    }

    pub fn dtoh_f32(&self, src: u64, n: usize) -> Result<Vec<f32>> {
        let mut v = vec![0f32; n];
        unsafe { dres::memcpy_dtoh_async(&mut v, src, self.stream.cu_stream())? };
        self.stream.synchronize()?;
        Ok(v)
    }

    /// K/V del prefill (por capa, (1, 8, T, 128)) a la caché de la fila `fila`; su posición queda en T.
    pub fn cargar_prefill(&self, kv: &[(Tensor, Tensor)], fila: usize) -> Result<()> {
        let t = self.cargar_kv(kv, fila, 0)?;
        self.fijar(self.buf.pos, fila, t as u32)
    }

    /// K/V (por capa, (1, 8, T, 128)) a la caché de la fila desde la posición `desde`. Devuelve desde + T.
    pub fn cargar_kv(&self, kv: &[(Tensor, Tensor)], fila: usize, desde: usize) -> Result<usize> {
        let t = kv[0].0.dim(2)?;
        if desde + t + MAX_GEN > MAX_POS {
            bail!("prompt de {} posiciones: no caben {MAX_GEN} pasos más", desde + t);
        }
        let total = (CABEZAS_KV * t * DIM) as i32;
        for (c, (kt, vt)) in self.capas.iter().zip(kv) {
            for (src, dst) in [(kt, c.kc), (vt, c.vc)] {
                let src = src.contiguous()?;
                lanzar!(self, self.k.copiar_kv, cfg(((total as u32).div_ceil(256), 1, 1), 256); ptr(&src)?, dst, t as i32, MAX_POS as i32, fila as i32, total, desde as i32);
            }
        }
        self.stream.synchronize()?; // los tensores fuente viven hasta aquí
        Ok(desde + t)
    }

    /// Escribe un u32 de una fila en un buffer por fila (pos, paso…).
    pub fn fijar(&self, buf: u64, fila: usize, v: u32) -> Result<()> {
        unsafe { dres::memcpy_htod_async(buf + (fila * 4) as u64, &[v], self.stream.cu_stream())? };
        self.stream.synchronize()?;
        Ok(())
    }

    /// Marca la fila como terminada (deja de avanzar; su puesto queda libre).
    pub fn terminar_fila(&self, fila: usize) -> Result<()> {
        self.fijar(self.buf.estado, fila * 4 + 2, 1)
    }

    /// Lee las filas [desde, hasta) de la salida (cuadros con retardo) de una fila del lote.
    pub fn leer_salida(&self, fila: usize, desde: usize, hasta: usize) -> Result<Vec<[u32; CB]>> {
        if hasta <= desde {
            return Ok(vec![]);
        }
        let p = self.buf.salida + (((fila * MAX_GEN + desde) * CB) * 4) as u64;
        let v = self.dtoh(p, (hasta - desde) * CB)?;
        Ok(v.chunks_exact(CB).map(|c| std::array::from_fn(|k| c[k])).collect())
    }

    /// Deja la fila lista para generar: perillas, paso del azar y estado en cero.
    pub fn reiniciar_fila(&self, fila: usize, p: Perillas) -> Result<()> {
        let leer = |ptr: u64, n: usize| self.dtoh(ptr, n);
        let mut temp = leer(self.buf.temp, self.bmax)?;
        let mut tp = leer(self.buf.top_p, self.bmax)?;
        let mut tk = leer(self.buf.top_k, self.bmax)?;
        let mut sem = leer(self.buf.semilla, self.bmax)?;
        let mut paso = leer(self.buf.paso, self.bmax)?;
        let mut est = leer(self.buf.estado, self.bmax * 4)?;
        temp[fila] = p.temperatura.to_bits();
        tp[fila] = p.top_p.to_bits();
        tk[fila] = p.top_k;
        sem[fila] = p.semilla;
        paso[fila] = 0;
        est[fila * 4..fila * 4 + 4].copy_from_slice(&[0, u32::MAX, 0, 0]); // cuenta = -1
        for (ptr, v) in [(self.buf.temp, &temp), (self.buf.top_p, &tp), (self.buf.top_k, &tk), (self.buf.semilla, &sem),
                         (self.buf.paso, &paso), (self.buf.estado, &est)] {
            self.htod(ptr, v)?;
        }
        Ok(())
    }
}
