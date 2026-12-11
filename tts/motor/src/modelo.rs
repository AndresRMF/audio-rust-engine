//! Higgs TTS 3 (bosonai/higgs-tts-3-4b) con candle: la columna Qwen3-4B, el embedding/cabeza de audio de 8 codebooks
//! y el armado del prompt. Sirve para el prefill (todo el prompt de una vez) y como referencia del paso rápido.
//!
//! Capa Qwen3: x += Atención(RMSNorm x) ; x += SwiGLU(RMSNorm x). 32 cabezas de Q, 8 de K/V (GQA), 128 por cabeza,
//! RMSNorm por cabeza en Q y K antes de RoPE (θ = 10⁶). Residual en bf16, como transformers.
//! Audio: una matriz [8 × 1026, 2560]; al entrar se suman los 8 códigos del cuadro, al salir da 8 × 1026 logits.
//! Q/K/V y gate/up se guardan YA fusionados (una sola copia en la GPU, la usan el prefill y el paso rápido).

use anyhow::{Result, bail};
use candle_core::cuda_backend::cudarc::driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use candle_core::cuda_backend::cudarc::nvrtc::Ptx;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use std::sync::Arc;

pub const OCULTO: usize = 2560;
pub const CAPAS: usize = 36;
pub const CABEZAS: usize = 32;
pub const CABEZAS_KV: usize = 8;
pub const DIM: usize = 128;
pub const INTERMEDIO: usize = 9728;
pub const QKV: usize = (CABEZAS + 2 * CABEZAS_KV) * DIM; // 6144
pub const CB: usize = 8;
pub const VOC_AUDIO: usize = 1026;
pub const AUDIO_LOGITS: usize = CB * VOC_AUDIO; // 8208
pub const BOC: u32 = 1024;
pub const EOC: u32 = 1025;
pub const EPS: f64 = 1e-6;
pub const MAX_POS: usize = 4096;
pub const PLACEHOLDER: i64 = -100;

/// Un peso de las capas: bf16, o int8 por fila (W ≈ esc[o] · q[o, k], q en ±127 guardado como byte + 128).
pub enum Peso {
    Bf16(Tensor),
    Q8 { q: Tensor, esc: Tensor },
}

impl Peso {
    /// Con `int8`, cuantiza sin entrenar (simétrico, una escala por fila) y suelta el bf16.
    fn nuevo(w: Tensor, int8: bool) -> Result<Self> {
        if !int8 {
            return Ok(Peso::Bf16(w));
        }
        let wf = w.to_dtype(DType::F32)?;
        drop(w);
        let esc = (wf.abs()?.max_keepdim(1)? / 127.0)?.clamp(1e-12f32, f32::MAX)?;
        let q = wf.broadcast_div(&esc)?.round()?.clamp(-127f32, 127f32)?;
        Ok(Peso::Q8 { q: (q + 128.0)?.to_dtype(DType::U8)?, esc: esc.flatten_all()?.contiguous()? })
    }
}

pub struct Capa {
    pub n_in: Tensor,
    pub n_post: Tensor,
    pub wqkv: Peso, // [6144, 2560]
    pub qn: Tensor,
    pub kn: Tensor,
    pub wo: Peso,
    pub wgu: Peso, // [2 · 9728, 2560]
    pub wdown: Peso,
}

/// Núcleos para usar los pesos int8 desde el prefill (los mismos del paso).
struct NucQ8 {
    stream: Arc<CudaStream>,
    gemv: Vec<CudaFunction>,
    deq: CudaFunction,
    tc32: CudaFunction,
    tc64: CudaFunction,
    tc_reducir: CudaFunction,
}

/// Hasta cuántas posiciones el prefill usa el GEMV int8 directo (de a 16 filas por pasada sobre los pesos); más
/// allá, desempaca cada peso a bf16 y usa cuBLAS (núcleos tensoriales).
const PREFILL_GEMV: usize = 48;
/// Bloques a los que apunta el split-K del prefill con núcleos tensoriales (100 SM, 4 warps por bloque).
const TC_BLOQUES: usize = 400;


pub struct Modelo {
    pub emb: Tensor,   // [151936, 2560]
    pub audio: Tensor, // [8208, 2560] (embedding y cabeza)
    pub capas: Vec<Capa>,
    pub norma: Tensor,
    pub cos: Tensor, // [MAX_POS, 64] bf16
    pub sin: Tensor,
    pub dev: Device,
    nuc: NucQ8,
}

fn lineal(x: &Tensor, w: &Tensor) -> candle_core::Result<Tensor> {
    x.broadcast_matmul(&w.t()?)
}

/// (1, t, h·128) → (1, h, t, 128), con RMSNorm por cabeza si se da.
fn cabezas(y: &Tensor, h: usize, n: Option<&Tensor>) -> candle_core::Result<Tensor> {
    let (b, t, _) = y.dims3()?;
    let y = y.reshape((b, t, h, DIM))?;
    let y = match n {
        Some(w) => candle_nn::ops::rms_norm(&y.contiguous()?, w, EPS as f32)?,
        None => y,
    };
    y.transpose(1, 2)?.contiguous()
}

impl Modelo {
    pub fn cargar(archivo: &str, dev: &Device) -> Result<Self> {
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[archivo], DType::BF16, dev)? };
        let int8 = std::env::var("TTS_INT8").is_ok();
        let Device::Cuda(cd) = dev else { bail!("hace falta CUDA") };
        let stream = cd.cuda_stream();
        let md = stream.context().load_module(Ptx::from_src(crate::rapido::PTX))?;
        let nuc = NucQ8 {
            gemv: (1..=16).map(|i| md.load_function(&format!("gemv_q8_{i}"))).collect::<std::result::Result<Vec<_>, _>>()?,
            deq: md.load_function("deq_q8")?,
            tc32: md.load_function("w8a16_32")?,
            tc64: md.load_function("w8a16_64")?,
            tc_reducir: md.load_function("w8a16_reducir")?,

            stream,
        };
        let mut capas = Vec::with_capacity(CAPAS);
        for i in 0..CAPAS {
            let c = vb.pp(format!("body.layers.{i}"));
            let a = c.pp("self_attn");
            let m = c.pp("mlp");
            let q = a.get((CABEZAS * DIM, OCULTO), "q_proj.weight")?;
            let k = a.get((CABEZAS_KV * DIM, OCULTO), "k_proj.weight")?;
            let v = a.get((CABEZAS_KV * DIM, OCULTO), "v_proj.weight")?;
            let g = m.get((INTERMEDIO, OCULTO), "gate_proj.weight")?;
            let u = m.get((INTERMEDIO, OCULTO), "up_proj.weight")?;
            capas.push(Capa {
                n_in: c.get(OCULTO, "input_layernorm.weight")?,
                n_post: c.get(OCULTO, "post_attention_layernorm.weight")?,
                wqkv: Peso::nuevo(Tensor::cat(&[&q, &k, &v], 0)?, int8)?,
                qn: a.get(DIM, "q_norm.weight")?,
                kn: a.get(DIM, "k_norm.weight")?,
                wo: Peso::nuevo(a.get((OCULTO, CABEZAS * DIM), "o_proj.weight")?, int8)?,
                wgu: Peso::nuevo(Tensor::cat(&[&g, &u], 0)?, int8)?,
                wdown: Peso::nuevo(m.get((OCULTO, INTERMEDIO), "down_proj.weight")?, int8)?,
            });
        }
        // RoPE como transformers: frecuencias en f32, cos/sin pasados a bf16
        let inv: Vec<f32> = (0..DIM / 2).map(|i| 1.0 / 1_000_000f32.powf(2.0 * i as f32 / DIM as f32)).collect();
        let f: Vec<f32> = (0..MAX_POS).flat_map(|p| inv.iter().map(move |w| p as f32 * w)).collect();
        let f = Tensor::from_vec(f, (MAX_POS, DIM / 2), dev)?;
        Ok(Self {
            emb: vb.get((151936, OCULTO), "tied.embedding.text_embedding.weight")?,
            audio: vb.get((AUDIO_LOGITS, OCULTO), "tied.embedding.modality_embeddings.0.embedding.weight")?,
            capas,
            norma: vb.get(OCULTO, "body.norm.weight")?,
            cos: f.cos()?.to_dtype(DType::BF16)?,
            sin: f.sin()?.to_dtype(DType::BF16)?,
            dev: dev.clone(),
            nuc,
        })
    }

    /// x (1, T, K) bf16 · Wᵀ → (1, T, O) bf16, con el peso en bf16 o int8.
    fn lineal_p(&self, x: &Tensor, w: &Peso) -> Result<Tensor> {
        use crate::rapido::ptr;
        let (q, esc) = match w {
            Peso::Bf16(w) => return Ok(lineal(x, w)?),
            Peso::Q8 { q, esc } => (q, esc),
        };
        let (o, k) = q.dims2()?;
        let x = x.contiguous()?;
        let (_, t, _) = x.dims3()?;
        let cfg = |g: u32| LaunchConfig { grid_dim: (g, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let (qp, ep) = (ptr(q)?, ptr(esc)?);
        // camino del prefill int8: «tc» (núcleos tensoriales, por omisión), «gemv» o «deq» (los anteriores, para medir)
        // medido (perfil-prefill): GEMV gana hasta ~12 posiciones, núcleos tensoriales hasta ~400 (25 pos.: 20 ms vs
        // 27 GEMV y 24 bf16), y desempacar a bf16 + cuBLAS para las largas (la voz nueva, una sola vez)
        let modo = std::env::var("TTS_PREFILL").unwrap_or_else(|_| {
            if t <= 12 { "gemv" } else if t <= 400 { "tc" } else { "deq" }.into()
        });
        if modo == "tc" {
            let y = Tensor::zeros((1, t, o), DType::BF16, &self.dev)?;
            let (xp, yp) = (ptr(&x)?, ptr(&y)?);
            let (f, bm) = if t <= 32 { (&self.nuc.tc32, 32) } else { (&self.nuc.tc64, 64) };
            // split-K determinista si hay pocos bloques (≥ 4 vueltas de 64 por parte)
            let bloques = (o / 64) * t.div_ceil(bm);
            let sk = (TC_BLOQUES.div_ceil(bloques)).min(k / 64 / 4).clamp(1, 16);
            let part = if sk > 1 { Some(Tensor::zeros((sk, t, o), DType::F32, &self.dev)?) } else { None };
            let pp = part.as_ref().map(ptr).transpose()?.unwrap_or(0);
            let (ti, oi, ki, si) = (t as i32, o as i32, k as i32, sk as i32);
            let mut lb = self.nuc.stream.launch_builder(f);
            lb.arg(&xp).arg(&qp).arg(&ep).arg(&yp).arg(&ti).arg(&oi).arg(&ki).arg(&si).arg(&pp);
            let c = LaunchConfig { grid_dim: ((o / 64) as u32, t.div_ceil(bm) as u32, sk as u32), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { lb.launch(c) }?;
            if sk > 1 {
                let mut lb = self.nuc.stream.launch_builder(&self.nuc.tc_reducir);
                lb.arg(&pp).arg(&ep).arg(&yp).arg(&si).arg(&ti).arg(&oi);
                unsafe { lb.launch(cfg(((t * o) as u32).div_ceil(256))) }?;
            }
            return Ok(y);
        }
        if t > PREFILL_GEMV || modo == "deq" {
            let wb = Tensor::zeros((o, k), DType::BF16, &self.dev)?;
            let n = (o * k) as i64;
            let (wp, ki) = (ptr(&wb)?, k as i32);
            let mut lb = self.nuc.stream.launch_builder(&self.nuc.deq);
            lb.arg(&qp).arg(&ep).arg(&wp).arg(&ki).arg(&n);
            unsafe { lb.launch(cfg((n as u64).div_ceil(256) as u32)) }?;
            return Ok(lineal(&x, &wb)?);
        }
        let y = Tensor::zeros((1, t, o), DType::BF16, &self.dev)?;
        let (xp, yp) = (ptr(&x)?, ptr(&y)?);
        let (oi, ki, cero) = (o as i32, k as i32, 0i32);
        let mut r0 = 0;
        while r0 < t {
            let n = (t - r0).min(16);
            let (xr, yr) = (xp + (r0 * k * 2) as u64, yp + (r0 * o * 2) as u64);
            let mut lb = self.nuc.stream.launch_builder(&self.nuc.gemv[n - 1]);
            lb.arg(&qp).arg(&ep).arg(&xr).arg(&yr).arg(&oi).arg(&ki).arg(&cero).arg(&cero);
            unsafe { lb.launch(cfg((o as u32).div_ceil(8))) }?;
            r0 += n;
        }
        Ok(y)
    }

    /// Embedding de cuadros de audio: códigos [n, 8] (u32) → [n, 2560] bf16 (suma de los 8, redondeada una vez).
    pub fn incrustar_audio(&self, codigos: &Tensor) -> Result<Tensor> {
        let (n, cb) = codigos.dims2()?;
        let off = Tensor::arange(0u32, cb as u32, &self.dev)?.affine(VOC_AUDIO as f64, 0.0)?;
        let idx = codigos.broadcast_add(&off.unsqueeze(0)?)?.flatten_all()?;
        let e = self.audio.index_select(&idx, 0)?.reshape((n, cb, OCULTO))?.to_dtype(DType::F32)?;
        Ok(e.sum(1)?.to_dtype(DType::BF16)?)
    }

    /// Prompt → embeddings (1, T, 2560): `ids` con PLACEHOLDER donde va cada cuadro de `audio` ([n, 8] u32), en orden.
    pub fn incrustar(&self, ids: &[i64], audio: &Tensor) -> Result<Tensor> {
        let t = ids.len();
        let txt: Vec<u32> = ids.iter().map(|&i| i.max(0) as u32).collect();
        let et = self.emb.index_select(&Tensor::from_vec(txt, t, &self.dev)?, 0)?;
        if audio.dim(0)? == 0 {
            return Ok(et.unsqueeze(0)?);
        }
        let ea = self.incrustar_audio(audio)?;
        let mut j = 0u32;
        let sel: Vec<u32> = ids
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if v == PLACEHOLDER {
                    j += 1;
                    t as u32 + j - 1
                } else {
                    i as u32
                }
            })
            .collect();
        let todo = Tensor::cat(&[&et, &ea], 0)?;
        Ok(todo.index_select(&Tensor::from_vec(sel, t, &self.dev)?, 0)?.unsqueeze(0)?)
    }

    /// Todo el prompt de una vez (posiciones 0..T). Devuelve el estado final normado (1, T, 2560) y, por capa, K/V
    /// ya con norma y RoPE: (1, 8, T, 128) cada una.
    pub fn prefill(&self, x: &Tensor) -> Result<(Tensor, Vec<(Tensor, Tensor)>)> {
        self.prefill_con(x, None)
    }

    /// Como `prefill`, pero las posiciones nuevas siguen a un prefijo ya calculado (`pasado`: K/V por capa,
    /// (1, 8, P, 128)): atienden a todo el prefijo y, entre ellas, de forma causal. Devuelve solo las K/V nuevas.
    pub fn prefill_con(&self, x: &Tensor, pasado: Option<&[(Tensor, Tensor)]>) -> Result<(Tensor, Vec<(Tensor, Tensor)>)> {
        let (_, t, _) = x.dims3()?;
        let p0 = pasado.map_or(Ok(0), |p| p[0].0.dim(2))?;
        let cos = self.cos.narrow(0, p0, t)?;
        let sin = self.sin.narrow(0, p0, t)?;
        let total = p0 + t;
        let m: Vec<f32> = (0..t).flat_map(|i| (0..total).map(move |j| if j <= p0 + i { 0.0 } else { f32::NEG_INFINITY })).collect();
        let causal = Tensor::from_vec(m, (1, 1, t, total), &self.dev)?;
        let mut x = x.clone();
        let mut kv = Vec::with_capacity(CAPAS);
        let rep = CABEZAS / CABEZAS_KV;
        for (i, c) in self.capas.iter().enumerate() {
            let h = candle_nn::ops::rms_norm(&x, &c.n_in, EPS as f32)?;
            let qkv = self.lineal_p(&h, &c.wqkv)?;
            let q = cabezas(&qkv.narrow(2, 0, CABEZAS * DIM)?, CABEZAS, Some(&c.qn))?;
            let k = cabezas(&qkv.narrow(2, CABEZAS * DIM, CABEZAS_KV * DIM)?, CABEZAS_KV, Some(&c.kn))?;
            let v = cabezas(&qkv.narrow(2, (CABEZAS + CABEZAS_KV) * DIM, CABEZAS_KV * DIM)?, CABEZAS_KV, None)?;
            let q = candle_nn::rotary_emb::rope(&q, &cos, &sin)?;
            let k = candle_nn::rotary_emb::rope(&k, &cos, &sin)?;
            let ex = |y: &Tensor| -> candle_core::Result<Tensor> {
                let (b, h, s, d) = y.dims4()?;
                y.unsqueeze(2)?.expand((b, h, rep, s, d))?.reshape((b, h * rep, s, d))
            };
            let (kt, vt) = match pasado {
                Some(p) => (Tensor::cat(&[&p[i].0, &k], 2)?, Tensor::cat(&[&p[i].1, &v], 2)?),
                None => (k.clone(), v.clone()),
            };
            let (qf, kf, vf) = (q.to_dtype(DType::F32)?, ex(&kt)?.to_dtype(DType::F32)?, ex(&vt)?.to_dtype(DType::F32)?);
            let s = (qf.matmul(&kf.t()?)? * (DIM as f64).powf(-0.5))?.broadcast_add(&causal)?;
            let y = candle_nn::ops::softmax_last_dim(&s)?.matmul(&vf)?.to_dtype(DType::BF16)?;
            let y = y.transpose(1, 2)?.reshape((1, t, CABEZAS * DIM))?;
            x = (x + self.lineal_p(&y, &c.wo)?)?;
            let h = candle_nn::ops::rms_norm(&x, &c.n_post, EPS as f32)?;
            let gu = self.lineal_p(&h, &c.wgu)?;
            let g = gu.narrow(2, 0, INTERMEDIO)?.silu()?;
            let u = gu.narrow(2, INTERMEDIO, INTERMEDIO)?;
            x = (x + self.lineal_p(&(g * u)?, &c.wdown)?)?;
            kv.push((k, v));
        }
        Ok((candle_nn::ops::rms_norm(&x, &self.norma, EPS as f32)?, kv))
    }

    /// Logits de audio: estado normado (n, 2560) → (n, 8, 1026) f32.
    pub fn logits_audio(&self, h: &Tensor) -> Result<Tensor> {
        let n = h.dim(0)?;
        Ok(lineal(h, &self.audio)?.to_dtype(DType::F32)?.reshape((n, CB, VOC_AUDIO))?)
    }
}

/// [T, 8] → [T + 7, 8]: el codebook c empieza c pasos tarde (BOC antes, EOC después).
pub fn retardar(c: &[[u32; CB]]) -> Vec<[u32; CB]> {
    let t = c.len();
    let mut o = vec![[EOC; CB]; t + CB - 1];
    for k in 0..CB {
        for fila in o.iter_mut().take(k) {
            fila[k] = BOC;
        }
        for i in 0..t {
            o[i + k][k] = c[i][k];
        }
    }
    o
}

/// Deshace el patrón de retardo (el codebook c va c pasos atrasado), con los códigos especiales recortados a 0..1023 (como el códec espera).
pub fn desretardar(d: &[[u32; CB]]) -> Vec<[u32; CB]> {
    let t = d.len().saturating_sub(CB - 1);
    (0..t).map(|i| std::array::from_fn(|k| d[i + k][k].min(BOC - 1))).collect()
}
