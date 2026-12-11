//! Codificador de Cohere Transcribe 2B: submuestreo ×8 (conv2d) → 48 bloques Conformer «macaron» → RMSNorm final.
//! Versión 1: correcta y verificable contra la referencia; las optimizaciones (kernels fundidos, CUDA graphs) van después.
//!
//! Bloque: x += ½·FFN(RMSNorm x) ; x += Atención(RMSNorm x) ; x += Conv(RMSNorm x) ; x += ½·FFN(RMSNorm x).
//! FFN = SwiGLU con sesgo. Atención: 8 cabezas de 160, RMSNorm por cabeza en Q y K (antes de RoPE), RoPE θ=10⁴,
//! sin sesgo en Q/K/V, con sesgo a la salida. Conv: pointwise 1280→2560, GLU, depthwise k=9, BatchNorm, SiLU,
//! pointwise 1280→1280. Los marcos de relleno se ponen en cero antes de la depthwise.

use candle_core::{D, DType, Device, Module, Result, Tensor};
use candle_nn::VarBuilder;

pub const OCULTO: usize = 1280;
pub const CABEZAS: usize = 8;
pub const DIM_CABEZA: usize = 160;
pub const INTERMEDIO: usize = 3840;
pub const CAPAS: usize = 48;
const EPS_RMS: f32 = 2.441_406_25e-10;
const EPS_BN: f64 = 1e-5;
const CANALES_SUB: usize = 256;
const K_CONV: usize = 9;

pub(crate) struct Lineal {
    pub(crate) w: Tensor,
    pub(crate) b: Option<Tensor>,
}
impl Lineal {
    pub(crate) fn new(vb: &VarBuilder, nombre: &str, entra: usize, sale: usize, sesgo: bool) -> Result<Self> {
        let w = vb.get((sale, entra), &format!("{nombre}.weight"))?;
        let b = if sesgo { Some(vb.get(sale, &format!("{nombre}.bias"))?) } else { None };
        Ok(Self { w, b })
    }
    /// Pesos guardados como conv1d de núcleo 1: (sale, entra, 1).
    fn de_conv1x1(vb: &VarBuilder, nombre: &str, entra: usize, sale: usize) -> Result<Self> {
        let w = vb.get((sale, entra, 1), &format!("{nombre}.weight"))?.squeeze(2)?;
        Ok(Self { w, b: Some(vb.get(sale, &format!("{nombre}.bias"))?) })
    }
}
impl Module for Lineal {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.broadcast_matmul(&self.w.t()?)?;
        match &self.b {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

pub(crate) fn rms(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    candle_nn::ops::rms_norm(&x.contiguous()?, w, EPS_RMS)
}

/// RMSNorm antes de una subcapa: si el residual va en f32, se normaliza en f32 y se entrega en bf16.
pub(crate) fn pre(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    if x.dtype() == DType::F32 { rms(x, &w.to_dtype(DType::F32)?)?.to_dtype(w.dtype()) } else { rms(x, w) }
}

pub(crate) fn sumar(x: &Tensor, y: &Tensor) -> Result<Tensor> {
    x + y.to_dtype(x.dtype())?
}

pub(crate) struct Ffn {
    pub(crate) gate: Lineal,
    pub(crate) up: Lineal,
    pub(crate) down: Lineal,
}
impl Ffn {
    fn new(vb: &VarBuilder) -> Result<Self> {
        Ok(Self {
            gate: Lineal::new(vb, "gate_proj", OCULTO, INTERMEDIO, true)?,
            up: Lineal::new(vb, "up_proj", OCULTO, INTERMEDIO, true)?,
            down: Lineal::new(vb, "down_proj", INTERMEDIO, OCULTO, true)?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.down.forward(&(self.gate.forward(x)?.silu()? * self.up.forward(x)?)?)
    }
}

pub(crate) struct Atencion {
    pub(crate) q: Lineal,
    pub(crate) k: Lineal,
    pub(crate) v: Lineal,
    pub(crate) o: Lineal,
    pub(crate) qn: Tensor,
    pub(crate) kn: Tensor,
}
impl Atencion {
    fn new(vb: &VarBuilder) -> Result<Self> {
        Ok(Self {
            q: Lineal::new(vb, "linear_q", OCULTO, OCULTO, false)?,
            k: Lineal::new(vb, "linear_k", OCULTO, OCULTO, false)?,
            v: Lineal::new(vb, "linear_v", OCULTO, OCULTO, false)?,
            o: Lineal::new(vb, "linear_out", OCULTO, OCULTO, true)?,
            qn: vb.get(DIM_CABEZA, "q_norm.weight")?,
            kn: vb.get(DIM_CABEZA, "k_norm.weight")?,
        })
    }
    /// x: (b, t, 1280). sesgo: (b, 1, 1, t) aditivo en f32 (−∞ en las claves de relleno) o None.
    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor, sesgo: Option<&Tensor>) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let cabezas = |y: Tensor, n: Option<&Tensor>| -> Result<Tensor> {
            let y = y.reshape((b, t, CABEZAS, DIM_CABEZA))?;
            let y = match n {
                Some(w) => rms(&y, w)?,
                None => y,
            };
            y.transpose(1, 2)?.contiguous() // (b, h, t, d)
        };
        let q = candle_nn::rotary_emb::rope(&cabezas(self.q.forward(x)?, Some(&self.qn))?, cos, sin)?;
        let k = candle_nn::rotary_emb::rope(&cabezas(self.k.forward(x)?, Some(&self.kn))?, cos, sin)?;
        let v = cabezas(self.v.forward(x)?, None)?;
        // puntajes y softmax en f32 (como el SDPA de torch por dentro)
        let (q, k, v) = (q.to_dtype(DType::F32)?, k.to_dtype(DType::F32)?, v.to_dtype(DType::F32)?);
        let mut s = (q.matmul(&k.t()?)? * (DIM_CABEZA as f64).powf(-0.5))?;
        if let Some(m) = sesgo {
            s = s.broadcast_add(m)?;
        }
        let p = candle_nn::ops::softmax_last_dim(&s)?;
        let y = p.matmul(&v)?.to_dtype(x.dtype())?; // (b, h, t, d)
        let y = y.transpose(1, 2)?.reshape((b, t, OCULTO))?;
        self.o.forward(&y)
    }
}

/// Convolución depthwise 1D de núcleo K con relleno «same», a mano (candle la haría canal por canal).
/// x: (b, c, t); w: (c, K). Acumula en f32.
fn depthwise_1d(x: &Tensor, w: &Tensor, sesgo: &Tensor) -> Result<Tensor> {
    let (_, _, t) = x.dims3()?;
    let k = w.dim(1)?;
    let p = (k - 1) / 2;
    let xp = x.to_dtype(DType::F32)?.pad_with_zeros(2, p, p)?;
    let w = w.to_dtype(DType::F32)?;
    let mut acc = xp.narrow(2, 0, t)?.broadcast_mul(&w.narrow(1, 0, 1)?)?;
    for j in 1..k {
        acc = (acc + xp.narrow(2, j, t)?.broadcast_mul(&w.narrow(1, j, 1)?)?)?;
    }
    acc.broadcast_add(&sesgo.to_dtype(DType::F32)?.unsqueeze(1)?)
}

/// Depthwise 2D de 3×3, paso 2, relleno 1, a mano. x: (b, c, h, w); peso (c, 1, 3, 3). Acumula en f32.
fn depthwise_2d_paso2(x: &Tensor, w: &Tensor, sesgo: &Tensor) -> Result<Tensor> {
    let (b, c, h, ww) = x.dims4()?;
    let (ho, wo) = ((h - 1) / 2 + 1, (ww - 1) / 2 + 1);
    // relleno 1 a cada lado y uno más al final para poder tomar 2·ho filas desde cualquier desplazamiento
    let xp = x.to_dtype(DType::F32)?.pad_with_zeros(2, 1, 2)?.pad_with_zeros(3, 1, 2)?;
    let w = w.to_dtype(DType::F32)?.reshape((c, 9))?;
    let mut acc: Option<Tensor> = None;
    for i in 0..3 {
        for j in 0..3 {
            let s = xp.narrow(2, i, 2 * ho)?.narrow(3, j, 2 * wo)?.reshape((b, c, ho, 2, wo, 2))?;
            let s = s.narrow(3, 0, 1)?.narrow(5, 0, 1)?.reshape((b, c, ho, wo))?;
            let term = s.broadcast_mul(&w.narrow(1, i * 3 + j, 1)?.reshape((c, 1, 1))?)?;
            acc = Some(match acc {
                Some(a) => (a + term)?,
                None => term,
            });
        }
    }
    acc.unwrap().broadcast_add(&sesgo.to_dtype(DType::F32)?.reshape((c, 1, 1))?)
}

pub(crate) struct ConvModulo {
    pub(crate) pw1: Lineal,
    pub(crate) dw_w: Tensor,
    pub(crate) dw_b: Tensor,
    pub(crate) bn_escala: Tensor, // BatchNorm (eval) plegada: y = x·escala + corrimiento, en f32
    pub(crate) bn_corr: Tensor,
    pub(crate) pw2: Lineal,
}
impl ConvModulo {
    fn new(vb: &VarBuilder) -> Result<Self> {
        let f32 = |t: Tensor| t.to_dtype(DType::F32);
        let media = f32(vb.get(OCULTO, "batch_norm.running_mean")?)?;
        let var = f32(vb.get(OCULTO, "batch_norm.running_var")?)?;
        let g = f32(vb.get(OCULTO, "batch_norm.weight")?)?;
        let beta = f32(vb.get(OCULTO, "batch_norm.bias")?)?;
        let escala = (g / (var + EPS_BN)?.sqrt()?)?;
        let corr = (beta - (&media * &escala)?)?;
        Ok(Self {
            pw1: Lineal::de_conv1x1(vb, "pointwise_conv1", OCULTO, 2 * OCULTO)?,
            dw_w: vb.get((OCULTO, 1, K_CONV), "depthwise_conv.weight")?.squeeze(1)?,
            dw_b: vb.get(OCULTO, "depthwise_conv.bias")?,
            bn_escala: escala.unsqueeze(1)?,
            bn_corr: corr.unsqueeze(1)?,
            pw2: Lineal::de_conv1x1(vb, "pointwise_conv2", OCULTO, OCULTO)?,
        })
    }
    /// x: (b, t, 1280); mascara: (b, t, 1) con 1 en los marcos válidos.
    fn forward(&self, x: &Tensor, mascara: Option<&Tensor>) -> Result<Tensor> {
        let y = self.pw1.forward(x)?; // (b, t, 2560)
        let a = y.narrow(2, 0, OCULTO)?;
        let g = y.narrow(2, OCULTO, OCULTO)?;
        let mut y = (a * candle_nn::ops::sigmoid(&g)?)?; // GLU
        if let Some(m) = mascara {
            y = y.broadcast_mul(m)?;
        }
        let y = y.transpose(1, 2)?.contiguous()?; // (b, c, t)
        let y = depthwise_1d(&y, &self.dw_w, &self.dw_b)?.to_dtype(x.dtype())?; // la depthwise de torch sale en bf16
        let y = y.to_dtype(DType::F32)?.broadcast_mul(&self.bn_escala)?.broadcast_add(&self.bn_corr)?;
        let y = y.to_dtype(x.dtype())?.silu()?;
        self.pw2.forward(&y.transpose(1, 2)?.contiguous()?)
    }
}

pub(crate) struct Bloque {
    pub(crate) ffn1: Ffn,
    pub(crate) att: Atencion,
    pub(crate) conv: ConvModulo,
    pub(crate) ffn2: Ffn,
    pub(crate) n_ffn1: Tensor,
    pub(crate) n_att: Tensor,
    pub(crate) n_conv: Tensor,
    pub(crate) n_ffn2: Tensor,
}
impl Bloque {
    fn new(vb: &VarBuilder) -> Result<Self> {
        Ok(Self {
            ffn1: Ffn::new(&vb.pp("feed_forward1"))?,
            att: Atencion::new(&vb.pp("self_attn"))?,
            conv: ConvModulo::new(&vb.pp("conv"))?,
            ffn2: Ffn::new(&vb.pp("feed_forward2"))?,
            n_ffn1: vb.get(OCULTO, "norm_feed_forward1.weight")?,
            n_att: vb.get(OCULTO, "norm_self_att.weight")?,
            n_conv: vb.get(OCULTO, "norm_conv.weight")?,
            n_ffn2: vb.get(OCULTO, "norm_feed_forward2.weight")?,
        })
    }
    /// `x` puede ir en bf16 (como transformers) o en f32 (flujo residual en f32: las capas siguen en bf16).
    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor, sesgo: Option<&Tensor>, mascara: Option<&Tensor>) -> Result<Tensor> {
        let x = sumar(x, &(self.ffn1.forward(&pre(x, &self.n_ffn1)?)? * 0.5)?)?;
        let x = sumar(&x, &self.att.forward(&pre(&x, &self.n_att)?, cos, sin, sesgo)?)?;
        let x = sumar(&x, &self.conv.forward(&pre(&x, &self.n_conv)?, mascara)?)?;
        sumar(&x, &(self.ffn2.forward(&pre(&x, &self.n_ffn2)?)? * 0.5)?)
    }
}

pub(crate) struct Submuestreo {
    pub(crate) c0_w: Tensor,
    pub(crate) c0_b: Tensor,
    pub(crate) dw: [(Tensor, Tensor); 2],
    pub(crate) pw: [Lineal; 2],
    pub(crate) salida: Lineal,
}

/// Largo tras una conv de paso 2, núcleo 3, relleno 1.
pub fn largo_paso2(l: usize) -> usize {
    (l + 2 - 3) / 2 + 1
}

impl Submuestreo {
    fn new(vb: &VarBuilder) -> Result<Self> {
        let dw = |i: usize| -> Result<(Tensor, Tensor)> {
            Ok((vb.get((CANALES_SUB, 1, 3, 3), &format!("conv.{i}.weight"))?, vb.get(CANALES_SUB, &format!("conv.{i}.bias"))?))
        };
        let pw = |i: usize| -> Result<Lineal> {
            let w = vb.get((CANALES_SUB, CANALES_SUB, 1, 1), &format!("conv.{i}.weight"))?.reshape((CANALES_SUB, CANALES_SUB))?;
            Ok(Lineal { w, b: Some(vb.get(CANALES_SUB, &format!("conv.{i}.bias"))?) })
        };
        Ok(Self {
            c0_w: vb.get((CANALES_SUB, 1, 3, 3), "conv.0.weight")?,
            c0_b: vb.get(CANALES_SUB, "conv.0.bias")?,
            dw: [dw(2)?, dw(5)?],
            pw: [pw(3)?, pw(6)?],
            salida: Lineal::new(vb, "out", CANALES_SUB * 16, OCULTO, true)?,
        })
    }
    /// x: (b, marcos, 128) bf16; validos[i] = marcos válidos. Devuelve (b, marcos/8, 1280) y los largos nuevos.
    fn forward(&self, x: &Tensor, validos: &[usize]) -> Result<(Tensor, Vec<usize>)> {
        let dev = x.device();
        let mascara_t = |t: usize, largos: &[usize], dt: DType| -> Result<Tensor> {
            let m: Vec<f32> = largos.iter().flat_map(|&l| (0..t).map(move |i| if i < l { 1.0 } else { 0.0 })).collect();
            Tensor::from_vec(m, (largos.len(), 1, t, 1), dev)?.to_dtype(dt)
        };
        let dt = x.dtype();
        let (_, t0, _) = x.dims3()?;
        let mut largos = validos.to_vec();
        let x = x.broadcast_mul(&mascara_t(t0, &largos, dt)?.squeeze(1)?)?.unsqueeze(1)?; // (b, 1, t, 128)
        // conv 1→256, paso 2
        let y = x.conv2d(&self.c0_w, 1, 2, 1, 1)?.broadcast_add(&self.c0_b.reshape((CANALES_SUB, 1, 1))?)?;
        largos = largos.iter().map(|&l| largo_paso2(l)).collect();
        let mut y = y.broadcast_mul(&mascara_t(y.dim(2)?, &largos, dt)?)?.silu()?;
        for k in 0..2 {
            let (w, b) = &self.dw[k];
            y = depthwise_2d_paso2(&y, w, b)?.to_dtype(dt)?;
            largos = largos.iter().map(|&l| largo_paso2(l)).collect();
            let m = mascara_t(y.dim(2)?, &largos, dt)?;
            y = y.broadcast_mul(&m)?;
            // pointwise 1×1 = matmul sobre canales
            let (bb, c, h, w2) = y.dims4()?;
            let z = y.reshape((bb, c, h * w2))?.transpose(1, 2)?; // (b, h·w, c)
            let z = self.pw[k].forward(&z)?.transpose(1, 2)?.reshape((bb, c, h, w2))?;
            y = z.broadcast_mul(&m)?.silu()?;
        }
        let (bb, c, t, f) = y.dims4()?; // (b, 256, t/8, 16)
        let y = y.transpose(1, 2)?.contiguous()?.reshape((bb, t, c * f))?;
        Ok((self.salida.forward(&y)?, largos))
    }
}

pub struct Codificador {
    sub: Submuestreo,
    pub(crate) bloques: Vec<Bloque>,
    pub(crate) norma: Tensor,
    rapido: Option<crate::cod_rapido::CodRapido>,
    inv_freq: Vec<f32>,
    dev: Device,
    pub residual_f32: bool,
}

/// Lo que devuelve: la salida final (tras RMSNorm) y, si se piden, las salidas de ciertos bloques (antes de la norma).
pub struct Salida {
    pub sub: Tensor,
    pub capas: Vec<(usize, Tensor)>,
    pub salida: Tensor,
    pub largos: Vec<usize>,
}

impl Codificador {
    pub fn new(vb: VarBuilder) -> Result<Self> {
        let vb = vb.pp("encoder");
        let bloques = (0..CAPAS).map(|i| Bloque::new(&vb.pp(format!("layers.{i}")))).collect::<Result<Vec<_>>>()?;
        let inv_freq: Vec<f32> = (0..DIM_CABEZA / 2).map(|i| 1.0 / 10_000f32.powf(2.0 * i as f32 / DIM_CABEZA as f32)).collect();
        let norma = vb.get(OCULTO, "final_norm.weight")?;
        let sub = Submuestreo::new(&vb.pp("pre_encode"))?;
        let rapido = match vb.device() {
            Device::Cuda(_) if std::env::var("COD_CANDLE").is_err() => Some(
                crate::cod_rapido::CodRapido::new(&sub, &bloques, &norma, &inv_freq, vb.device())
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?,
            ),
            _ => None,
        };
        Ok(Self {
            sub,
            bloques,
            norma,
            rapido,
            inv_freq,
            dev: vb.device().clone(),
            residual_f32: std::env::var("RESIDUAL_BF16").is_err(),
        })
    }

    fn rope(&self, t: usize, dt: DType) -> Result<(Tensor, Tensor)> {
        let f: Vec<f32> = (0..t).flat_map(|p| self.inv_freq.iter().map(move |w| p as f32 * w)).collect();
        let f = Tensor::from_vec(f, (t, DIM_CABEZA / 2), &self.dev)?;
        Ok((f.cos()?.to_dtype(dt)?, f.sin()?.to_dtype(dt)?))
    }

    /// x: (b, marcos, 128); validos: marcos válidos por fila. `guardar`: índices de bloques cuya salida devolver.
    pub fn forward(&self, x: &Tensor, validos: &[usize], guardar: &[usize]) -> Result<Salida> {
        if let Some(r) = &self.rapido {
            if self.residual_f32 && std::env::var("COD_CANDLE").is_err() && x.dim(1)? <= 8 * crate::cod_rapido::T_MAX {
                return r.forward(x, validos, guardar).map_err(|e| candle_core::Error::Msg(e.to_string()));
            }
        }
        // el submuestreo trabaja a resolución completa (256 canales × marcos × 64): de a SUB_LOTE filas para acotar la memoria
        const SUB_LOTE: usize = 4;
        let b0 = x.dim(0)?;
        let (h, largos) = if b0 <= SUB_LOTE {
            self.sub.forward(x, validos)?
        } else {
            let (mut hs, mut ls) = (Vec::new(), Vec::new());
            for i in (0..b0).step_by(SUB_LOTE) {
                let n = SUB_LOTE.min(b0 - i);
                let (h, l) = self.sub.forward(&x.narrow(0, i, n)?, &validos[i..i + n])?;
                hs.push(h);
                ls.extend(l);
            }
            (Tensor::cat(&hs, 0)?, ls)
        };
        let (b, t, _) = h.dims3()?;
        let dt = h.dtype();
        let (cos, sin) = self.rope(t, dt)?;
        let relleno = largos.iter().any(|&l| l < t);
        let (sesgo, mascara) = if relleno {
            let s: Vec<f32> = largos.iter().flat_map(|&l| (0..t).map(move |i| if i < l { 0.0 } else { f32::NEG_INFINITY })).collect();
            let m: Vec<f32> = largos.iter().flat_map(|&l| (0..t).map(move |i| if i < l { 1.0 } else { 0.0 })).collect();
            (Some(Tensor::from_vec(s, (b, 1, 1, t), &self.dev)?), Some(Tensor::from_vec(m, (b, t, 1), &self.dev)?.to_dtype(dt)?))
        } else {
            (None, None)
        };
        let mut capas = Vec::new();
        let sub = h.clone();
        let mut h = if self.residual_f32 { h.to_dtype(DType::F32)? } else { h };
        for (i, bl) in self.bloques.iter().enumerate() {
            h = bl.forward(&h, &cos, &sin, sesgo.as_ref(), mascara.as_ref())?;
            if guardar.contains(&i) {
                capas.push((i, h.clone()));
            }
        }
        let salida = pre(&h, &self.norma)?;
        let _ = D::Minus1;
        Ok(Salida { sub, capas, salida, largos })
    }
}
