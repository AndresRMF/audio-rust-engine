//! Decodificador de Cohere Transcribe 2B: puente 1280→1024 (sin sesgo) → 8 capas → RMSNorm → cabeza atada a los embeddings.
//!
//! Capa: x += AutoAtención(RMSNorm x) ; x += Cruzada(RMSNorm x, audio) ; x += SwiGLU(RMSNorm x). Sin sesgos.
//! AutoAtención: 8 cabezas de Q y 4 de K/V (GQA), 128 por cabeza, RMSNorm por cabeza en Q y K antes de RoPE (θ=10⁴).
//! Cruzada: 8 cabezas, RMSNorm por cabeza en Q y K, sin RoPE; K/V del audio se calculan una vez por audio.
//! Versión 1: caché K/V por concatenación y atención en f32. Lo rápido (caché fija, CUDA graphs) va después.

use crate::codificador::{Lineal, pre, sumar};
use candle_core::{D, DType, Device, Module, Result, Tensor};
use candle_nn::VarBuilder;

pub const OCULTO: usize = 1024;
pub const CABEZAS: usize = 8;
pub const CABEZAS_KV: usize = 4;
pub const DIM_CABEZA: usize = 128;
pub const INTERMEDIO: usize = 3072;
pub const CAPAS: usize = 8;
pub const VOCAB: usize = 16384;
pub const AUDIO: usize = 1280;
pub const MAX_POS: usize = 4096;
pub const FIN: u32 = 3;
pub const RELLENO: u32 = 2;

fn atencion(q: &Tensor, k: &Tensor, v: &Tensor, sesgo: Option<&Tensor>, dt: DType) -> Result<Tensor> {
    let (q, k, v) = (q.to_dtype(DType::F32)?, k.to_dtype(DType::F32)?, v.to_dtype(DType::F32)?);
    let mut s = (q.matmul(&k.t()?)? * (DIM_CABEZA as f64).powf(-0.5))?;
    if let Some(m) = sesgo {
        s = s.broadcast_add(m)?;
    }
    candle_nn::ops::softmax_last_dim(&s)?.matmul(&v)?.to_dtype(dt)
}

/// (b, t, h·d) → (b, h, t, d), con RMSNorm por cabeza si se da.
fn cabezas(y: &Tensor, h: usize, n: Option<&Tensor>) -> Result<Tensor> {
    let (b, t, _) = y.dims3()?;
    let y = y.reshape((b, t, h, DIM_CABEZA))?;
    let y = match n {
        Some(w) => crate::codificador::rms(&y, w)?,
        None => y,
    };
    y.transpose(1, 2)?.contiguous()
}

fn juntar(y: &Tensor) -> Result<Tensor> {
    let (b, h, t, d) = y.dims4()?;
    y.transpose(1, 2)?.reshape((b, t, h * d))
}

pub(crate) struct Capa {
    pub(crate) n_auto: Tensor,
    pub(crate) n_cruz: Tensor,
    pub(crate) n_ffn: Tensor,
    pub(crate) aq: Lineal,
    pub(crate) ak: Lineal,
    pub(crate) av: Lineal,
    pub(crate) ao: Lineal,
    pub(crate) aqn: Tensor,
    pub(crate) akn: Tensor,
    pub(crate) cq: Lineal,
    pub(crate) ck: Lineal,
    pub(crate) cv: Lineal,
    pub(crate) co: Lineal,
    pub(crate) cqn: Tensor,
    pub(crate) ckn: Tensor,
    pub(crate) gate: Lineal,
    pub(crate) up: Lineal,
    pub(crate) down: Lineal,
}

impl Capa {
    fn new(vb: &VarBuilder) -> Result<Self> {
        let l = |n: &str, e: usize, s: usize| Lineal::new(vb, n, e, s, false);
        let kv = CABEZAS_KV * DIM_CABEZA;
        Ok(Self {
            n_auto: vb.get(OCULTO, "self_norm.weight")?,
            n_cruz: vb.get(OCULTO, "cross_norm.weight")?,
            n_ffn: vb.get(OCULTO, "ffn_norm.weight")?,
            aq: l("self_attention.q_proj", OCULTO, OCULTO)?,
            ak: l("self_attention.k_proj", OCULTO, kv)?,
            av: l("self_attention.v_proj", OCULTO, kv)?,
            ao: l("self_attention.o_proj", OCULTO, OCULTO)?,
            aqn: vb.get(DIM_CABEZA, "self_attention.q_norm.weight")?,
            akn: vb.get(DIM_CABEZA, "self_attention.k_norm.weight")?,
            cq: l("cross_attention.q_proj", OCULTO, OCULTO)?,
            ck: l("cross_attention.k_proj", OCULTO, OCULTO)?,
            cv: l("cross_attention.v_proj", OCULTO, OCULTO)?,
            co: l("cross_attention.o_proj", OCULTO, OCULTO)?,
            cqn: vb.get(DIM_CABEZA, "cross_attention.q_norm.weight")?,
            ckn: vb.get(DIM_CABEZA, "cross_attention.k_norm.weight")?,
            gate: l("ffn.gate_proj", OCULTO, INTERMEDIO)?,
            up: l("ffn.up_proj", OCULTO, INTERMEDIO)?,
            down: l("ffn.down_proj", INTERMEDIO, OCULTO)?,
        })
    }
}

/// Estado de una transcripción en curso: K/V propias (crecen) y K/V del audio (fijas).
pub struct Cache {
    propio: Vec<Option<(Tensor, Tensor)>>,
    pub(crate) audio: Vec<(Tensor, Tensor)>,
    sesgo_audio: Option<Tensor>,
    pub pos: usize,
}

pub struct Decodificador {
    pub(crate) emb: Tensor,
    puente: Lineal,
    pub(crate) capas: Vec<Capa>,
    pub(crate) norma: Tensor,
    pub(crate) cos: Tensor,
    pub(crate) sin: Tensor,
    dev: Device,
    pub residual_f32: bool,
}

impl Decodificador {
    pub fn new(vb: VarBuilder) -> Result<Self> {
        let vb = vb.pp("transf_decoder._decoder");
        let capas = (0..CAPAS).map(|i| Capa::new(&vb.pp(format!("layers.{i}")))).collect::<Result<Vec<_>>>()?;
        let dev = vb.device().clone();
        let inv: Vec<f32> = (0..DIM_CABEZA / 2).map(|i| 1.0 / 10_000f32.powf(2.0 * i as f32 / DIM_CABEZA as f32)).collect();
        let f: Vec<f32> = (0..MAX_POS).flat_map(|p| inv.iter().map(move |w| p as f32 * w)).collect();
        let f = Tensor::from_vec(f, (MAX_POS, DIM_CABEZA / 2), &dev)?;
        let dt = DType::BF16;
        Ok(Self {
            emb: vb.get((VOCAB, OCULTO), "embedding.token_embedding.weight")?,
            puente: Lineal::new(&vb, "encoder_bridge", AUDIO, OCULTO, false)?,
            capas,
            norma: vb.get(OCULTO, "final_norm.weight")?,
            cos: f.cos()?.to_dtype(dt)?,
            sin: f.sin()?.to_dtype(dt)?,
            dev,
            residual_f32: std::env::var("RESIDUAL_BF16").is_err(),
        })
    }

    pub fn proyectar(&self, audio: &Tensor) -> Result<Tensor> {
        self.puente.forward(audio)
    }

    /// Calcula una vez las K/V del audio para las 8 capas. audio: salida del codificador (b, T, 1280); largos: marcos válidos.
    pub fn preparar(&self, audio: &Tensor, largos: &[usize]) -> Result<Cache> {
        let a = self.puente.forward(audio)?;
        let (b, t, _) = a.dims3()?;
        let mut kv = Vec::with_capacity(CAPAS);
        for c in &self.capas {
            kv.push((cabezas(&c.ck.forward(&a)?, CABEZAS, Some(&c.ckn))?, cabezas(&c.cv.forward(&a)?, CABEZAS, None)?));
        }
        let sesgo_audio = if largos.iter().any(|&l| l < t) {
            let s: Vec<f32> = largos.iter().flat_map(|&l| (0..t).map(move |i| if i < l { 0.0 } else { f32::NEG_INFINITY })).collect();
            Some(Tensor::from_vec(s, (b, 1, 1, t), &self.dev)?)
        } else {
            None
        };
        Ok(Cache { propio: vec![None; CAPAS], audio: kv, sesgo_audio, pos: 0 })
    }

    /// Pasa `ids` (b, t) desde la posición `cache.pos`; devuelve logits (b, t, vocab) en f32 y avanza la caché.
    pub fn paso(&self, ids: &Tensor, cache: &mut Cache, solo_ultimo: bool) -> Result<Tensor> {
        Ok(self.paso_con(ids, cache, solo_ultimo, &[])?.pop().unwrap())
    }

    /// Como `paso`, pero además devuelve los logits de salidas tempranas: tras las capas indicadas en `tempranas`
    /// (1..=8), con la misma norma final y la misma cabeza. El último elemento son los logits del modelo completo.
    pub fn paso_con(&self, ids: &Tensor, cache: &mut Cache, solo_ultimo: bool, tempranas: &[usize]) -> Result<Vec<Tensor>> {
        let (b, t) = ids.dims2()?;
        let mut salidas = Vec::new();
        let p0 = cache.pos;
        let mut x = self.emb.index_select(&ids.flatten_all()?, 0)?.reshape((b, t, OCULTO))?;
        if self.residual_f32 {
            x = x.to_dtype(DType::F32)?;
        }
        let dt = DType::BF16;
        let cos = self.cos.narrow(0, p0, t)?;
        let sin = self.sin.narrow(0, p0, t)?;
        let total = p0 + t;
        let causal = if t > 1 {
            let m: Vec<f32> = (0..t).flat_map(|i| (0..total).map(move |j| if j <= p0 + i { 0.0 } else { f32::NEG_INFINITY })).collect();
            Some(Tensor::from_vec(m, (1, 1, t, total), &self.dev)?)
        } else {
            None
        };
        for (i, c) in self.capas.iter().enumerate() {
            // autoatención con caché
            let h = pre(&x, &c.n_auto)?;
            let q = candle_nn::rotary_emb::rope(&cabezas(&c.aq.forward(&h)?, CABEZAS, Some(&c.aqn))?, &cos, &sin)?;
            let k = candle_nn::rotary_emb::rope(&cabezas(&c.ak.forward(&h)?, CABEZAS_KV, Some(&c.akn))?, &cos, &sin)?;
            let v = cabezas(&c.av.forward(&h)?, CABEZAS_KV, None)?;
            let (k, v) = match cache.propio[i].take() {
                Some((kc, vc)) => (Tensor::cat(&[&kc, &k], 2)?, Tensor::cat(&[&vc, &v], 2)?),
                None => (k, v),
            };
            cache.propio[i] = Some((k.clone(), v.clone()));
            let rep = |y: &Tensor| -> Result<Tensor> {
                let (b, h, s, d) = y.dims4()?;
                y.unsqueeze(2)?.expand((b, h, CABEZAS / CABEZAS_KV, s, d))?.reshape((b, CABEZAS, s, d))
            };
            let y = atencion(&q, &rep(&k)?, &rep(&v)?, causal.as_ref(), dt)?;
            x = sumar(&x, &c.ao.forward(&juntar(&y)?)?)?;
            // cruzada con el audio
            let h = pre(&x, &c.n_cruz)?;
            let q = cabezas(&c.cq.forward(&h)?, CABEZAS, Some(&c.cqn))?;
            let (ka, va) = &cache.audio[i];
            let y = atencion(&q, ka, va, cache.sesgo_audio.as_ref(), dt)?;
            x = sumar(&x, &c.co.forward(&juntar(&y)?)?)?;
            // SwiGLU
            let h = pre(&x, &c.n_ffn)?;
            x = sumar(&x, &c.down.forward(&(c.gate.forward(&h)?.silu()? * c.up.forward(&h)?)?)?)?;
            if tempranas.contains(&(i + 1)) {
                let h = pre(&x, &self.norma)?;
                salidas.push(h.broadcast_matmul(&self.emb.t()?)?.to_dtype(DType::F32)?);
            }
        }
        cache.pos = total;
        let x = if solo_ultimo { x.narrow(1, t - 1, 1)? } else { x };
        let h = pre(&x, &self.norma)?;
        salidas.push(h.broadcast_matmul(&self.emb.t()?)?.to_dtype(DType::F32)?);
        Ok(salidas)
    }

    /// Búsqueda voraz. Devuelve por fila los tokens nuevos, hasta el fin incluido (o hasta `max_nuevos`).
    pub fn generar(&self, audio: &Tensor, largos: &[usize], prompt: &[u32], max_nuevos: usize) -> Result<Vec<Vec<u32>>> {
        let b = largos.len();
        let mut cache = self.preparar(audio, largos)?;
        let ids: Vec<u32> = (0..b).flat_map(|_| prompt.iter().copied()).collect();
        let mut ids = Tensor::from_vec(ids, (b, prompt.len()), &self.dev)?;
        let mut salida = vec![Vec::new(); b];
        let mut listo = vec![false; b];
        for _ in 0..max_nuevos {
            let lo = self.paso(&ids, &mut cache, true)?;
            let sig: Vec<u32> = lo.squeeze(1)?.argmax(D::Minus1)?.to_vec1()?;
            let sig: Vec<u32> = sig.iter().zip(&listo).map(|(&s, &l)| if l { RELLENO } else { s }).collect();
            for (f, &s) in sig.iter().enumerate() {
                if !listo[f] {
                    salida[f].push(s);
                    listo[f] = s == FIN;
                }
            }
            if listo.iter().all(|&l| l) {
                break;
            }
            ids = Tensor::from_vec(sig, (b, 1), &self.dev)?;
        }
        Ok(salida)
    }
}
