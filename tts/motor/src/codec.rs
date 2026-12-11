//! Decodificador del códec de Higgs (HiggsAudioV2Tokenizer, la parte que va de códigos a onda), en candle y f32 como
//! en PyTorch: RVQ (8 codebooks de 1024 × 64, cada uno con su proyección a 1024, sumados) → fc2 (1024 → 256) → DAC:
//! conv k7 (256 → 1024) → 5 bloques [Snake → ConvTranspose ×s → 3 unidades residuales (dil. 1, 3, 9)] → Snake → conv
//! k7 (32 → 1), sin tanh. s = 8, 5, 4, 2, 3: 960 muestras de 24 kHz por cuadro (40 ms).
//!
//! No es causal: para el streaming se decodifica por pedazos con contexto atrás y adelante (`pedazo`).

use anyhow::{Result, bail};
use candle_core::cuda_backend::cudarc::driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use candle_core::cuda_backend::cudarc::nvrtc::Ptx;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use std::sync::Arc;

/// Bloques de hilos a los que se apunta con split-K (la tarjeta tiene 100 SM).
const OBJETIVO_BLOQUES: usize = 200;
const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/codec.ptx"));

pub const MUESTRAS_CUADRO: usize = 960;
const SUBIDAS: [usize; 5] = [8, 5, 4, 2, 3];

struct Conv {
    w: Tensor,
    b: Tensor,
    pad: usize,
    dil: usize,
    wt: Tensor, // [K][Cin][Cout] para el núcleo propio
    k: usize,
    cout: usize,
}

impl Conv {
    fn new(vb: &VarBuilder, sale: usize, entra: usize, k: usize, dil: usize) -> Result<Self> {
        let w = vb.get((sale, entra, k), "weight")?;
        let wt = w.permute((2, 1, 0))?.contiguous()?;
        Ok(Self { w, b: vb.get(sale, "bias")?, pad: (k - 1) * dil / 2, dil, wt, k, cout: sale })
    }
    fn f(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.conv1d(&self.w, self.pad, 1, self.dil, 1)?.broadcast_add(&self.b.reshape((1, (), 1))?)?)
    }
}

/// Snake: x + sin²(αx)/(α + 1e-9), α por canal.
struct Snake {
    a: Tensor,
    inv: Tensor,
}

impl Snake {
    fn new(vb: &VarBuilder, c: usize) -> Result<Self> {
        let a = vb.get((1, c, 1), "alpha")?;
        let inv = (a.clone() + 1e-9)?.recip()?;
        Ok(Self { a, inv })
    }
    fn f(&self, x: &Tensor) -> Result<Tensor> {
        let s = x.broadcast_mul(&self.a)?.sin()?.sqr()?;
        Ok((x + s.broadcast_mul(&self.inv)?)?)
    }
}

struct Residual {
    s1: Snake,
    c1: Conv,
    s2: Snake,
    c2: Conv,
}

struct Bloque {
    snake: Snake,
    wt: Tensor,
    bt: Tensor,
    stride: usize,
    fases: Tensor, // [s][2][Cin][Cout]: por fase r, las tomas de la entrada n−1 (k = r+s) y n (k = r)
    res: Vec<Residual>,
}

struct Nucleos {
    stream: Arc<CudaStream>,
    c64: CudaFunction,
    c32: CudaFunction,
    reducir: CudaFunction,
}

pub struct Codec {
    nuc: Nucleos,
    embed: Vec<Tensor>, // [1024, 64]
    w_out: Vec<Tensor>, // [1024, 64]
    b_out: Tensor,      // suma de los 8 sesgos [1024]
    fc2_w: Tensor,
    fc2_b: Tensor,
    conv1: Conv,
    bloques: Vec<Bloque>,
    snake: Snake,
    conv2: Conv,
    dev: Device,
}

impl Codec {
    pub fn cargar(archivo: &str, dev: &Device) -> Result<Self> {
        let Device::Cuda(cd) = dev else { bail!("hace falta CUDA") };
        let stream = cd.cuda_stream();
        let md = stream.context().load_module(Ptx::from_src(PTX))?;
        let nuc = Nucleos { c64: md.load_function("conv_64x64")?, c32: md.load_function("conv_32x128")?,
                           reducir: md.load_function("reducir")?, stream };
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[archivo], DType::F32, dev)? };
        let vb = vb.pp("tied.embedding.modality_embeddings.0.model");
        let q = vb.pp("quantizer.quantizers");
        let mut embed = Vec::new();
        let mut w_out = Vec::new();
        let mut b_out = Tensor::zeros(1024, DType::F32, dev)?;
        for i in 0..8 {
            let qi = q.pp(i.to_string());
            embed.push(qi.get((1024, 64), "codebook.embed")?);
            w_out.push(qi.get((1024, 64), "project_out.weight")?);
            b_out = (b_out + qi.get(1024, "project_out.bias")?)?;
        }
        let d = vb.pp("acoustic_decoder");
        let mut bloques = Vec::new();
        let mut c = 1024;
        for (i, &s) in SUBIDAS.iter().enumerate() {
            let bv = d.pp(format!("block.{i}"));
            let o = c / 2;
            let res = [1usize, 3, 9]
                .iter()
                .enumerate()
                .map(|(j, &dil)| {
                    let r = bv.pp(format!("res_unit{}", j + 1));
                    Ok(Residual {
                        s1: Snake::new(&r.pp("snake1"), o)?,
                        c1: Conv::new(&r.pp("conv1"), o, o, 7, dil)?,
                        s2: Snake::new(&r.pp("snake2"), o)?,
                        c2: Conv::new(&r.pp("conv2"), o, o, 1, 1)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let wt = bv.get((c, o, 2 * s), "conv_t1.weight")?;
            let orden: Vec<u32> = (0..s).flat_map(|r| [(r + s) as u32, r as u32]).collect();
            let fases = wt.permute((2, 0, 1))?.contiguous()?.index_select(&Tensor::from_vec(orden, 2 * s, dev)?, 0)?.contiguous()?;
            bloques.push(Bloque {
                snake: Snake::new(&bv.pp("snake1"), c)?,
                fases,
                wt,
                bt: bv.get(o, "conv_t1.bias")?,
                stride: s,
                res,
            });
            c = o;
        }
        Ok(Self {
            nuc,
            embed,
            w_out,
            b_out,
            fc2_w: vb.get((256, 1024), "fc2.weight")?,
            fc2_b: vb.get(256, "fc2.bias")?,
            conv1: Conv::new(&d.pp("conv1"), 1024, 256, 7, 1)?,
            bloques,
            snake: Snake::new(&d.pp("snake1"), 32)?,
            conv2: Conv::new(&d.pp("conv2"), 1, 32, 7, 1)?,
            dev: dev.clone(),
        })
    }

    /// Códigos [T, 8] (0..1023) → onda de T·960 muestras (f32, 24 kHz).
    pub fn decodificar(&self, codigos: &[[u32; 8]]) -> Result<Vec<f32>> {
        if codigos.is_empty() {
            return Ok(vec![]);
        }
        Ok(self.decodificar_lote(&[codigos])?.pop().unwrap())
    }

    /// Una convolución con el núcleo propio. `fases` = Some((pesos, s)) para la transpuesta de stride s.
    #[allow(clippy::too_many_arguments)]
    fn conv(&self, x: &Tensor, wt: &Tensor, bias: &Tensor, cout: usize, k: usize, dil: usize, pad: usize,
            transpuesta: Option<usize>, sn: Option<&Snake>, res: Option<&Tensor>) -> Result<Tensor> {
        use crate::rapido::ptr;
        let (b, cin, lin) = x.dims3()?;
        // (fases, posiciones calculadas, largo de salida, paso de salida, corrimiento, tomas, dil, relleno, pesos por fase)
        let (p, nout, lout, ostride, ooff, k, dil, pad, wps) = match transpuesta {
            None => {
                let lout = lin + 2 * pad - dil * (k - 1);
                (1, lout, lout, 1, 0i32, k, dil, pad, 0i64)
            }
            Some(s) => {
                let pt = s.div_ceil(2);
                let lout = (lin - 1) * s + 2 * s + s % 2 - 2 * pt;
                (s, lin + 1, lout, s, -(pt as i32), 2, 1, 1, (2 * cin * cout) as i64)
            }
        };
        let y = Tensor::zeros((b, cout, lout), DType::F32, &self.dev)?;
        let x = x.contiguous()?;
        let (f, bm, bn) = if cout >= 64 { (&self.nuc.c64, 64, 64) } else { (&self.nuc.c32, 32, 128) };
        // split-K: si hay pocos bloques, la suma sobre (toma, canal) se reparte (≥ 8 vueltas por parte)
        let bloques = nout.div_ceil(bn) * cout.div_ceil(bm) * b * p;
        let vueltas = k * cin.div_ceil(16);
        let sk = (OBJETIVO_BLOQUES.div_ceil(bloques)).min(vueltas / 8).clamp(1, 16);
        let part = if sk > 1 { Some(Tensor::zeros((sk, b * cout * lout), DType::F32, &self.dev)?) } else { None };
        let cfg = LaunchConfig {
            grid_dim: (nout.div_ceil(bn) as u32, cout.div_ceil(bm) as u32, (b * p * sk) as u32),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (alfa, inv) = match sn {
            Some(s) => (ptr(&s.a)?, ptr(&s.inv)?),
            None => (0u64, 0u64),
        };
        let res_p = match res {
            Some(r) => ptr(r)?,
            None => 0u64,
        };
        let mut lb = self.nuc.stream.launch_builder(f);
        let (xp, wp, bp, yp) = (ptr(&x)?, ptr(wt)?, ptr(bias)?, ptr(&y)?);
        let ints = [p as i32, cin as i32, lin as i32, cout as i32, nout as i32, k as i32, dil as i32, pad as i32,
                    lout as i32, ostride as i32, ooff];
        lb.arg(&xp).arg(&wp).arg(&bp).arg(&res_p).arg(&yp).arg(&alfa).arg(&inv);
        for v in &ints {
            lb.arg(v);
        }
        lb.arg(&wps);
        let (sk_i, part_p, b_i) = (sk as i32, part.as_ref().map(ptr).transpose()?.unwrap_or(0), b as i32);
        lb.arg(&sk_i).arg(&part_p).arg(&b_i);
        unsafe { lb.launch(cfg) }?;
        if sk > 1 {
            let n = (b * cout * lout) as i32;
            let (cout_i, lout_i) = (cout as i32, lout as i32);
            let mut lb = self.nuc.stream.launch_builder(&self.nuc.reducir);
            lb.arg(&part_p).arg(&bp).arg(&res_p).arg(&yp).arg(&sk_i).arg(&n).arg(&cout_i).arg(&lout_i);
            let cfg = LaunchConfig { grid_dim: ((n as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { lb.launch(cfg) }?;
        }
        Ok(y)
    }

    /// Varias secuencias del MISMO largo T a la vez (una sola pasada por el códec, B en la dimensión del lote), con el
    /// núcleo propio: 2 lanzamientos por unidad residual en vez de ~12, sin im2col.
    pub fn decodificar_lote(&self, lote: &[&[[u32; 8]]]) -> Result<Vec<Vec<f32>>> {
        if std::env::var("CODEC_CANDLE").is_ok() {
            return self.decodificar_lote_candle(lote);
        }
        let (b, t) = (lote.len(), lote[0].len());
        let a = self.cuantizador(lote)?; // [B·T, 256]
        let c = &self.conv1;
        let a = a.reshape((b, t, 256))?.transpose(1, 2)?.contiguous()?;
        let mut x = self.conv(&a, &c.wt, &c.b, c.cout, c.k, c.dil, c.pad, None, None, None)?;
        for bl in &self.bloques {
            let cout = bl.bt.dim(0)?;
            x = self.conv(&x, &bl.fases, &bl.bt, cout, 2, 1, 1, Some(bl.stride), Some(&bl.snake), None)?;
            for r in &bl.res {
                let y = self.conv(&x, &r.c1.wt, &r.c1.b, r.c1.cout, r.c1.k, r.c1.dil, r.c1.pad, None, Some(&r.s1), None)?;
                x = self.conv(&y, &r.c2.wt, &r.c2.b, r.c2.cout, 1, 1, 0, None, Some(&r.s2), Some(&x))?;
            }
        }
        let c = &self.conv2;
        let y = self.conv(&x, &c.wt, &c.b, 1, c.k, c.dil, c.pad, None, Some(&self.snake), None)?;
        Ok(y.squeeze(1)?.to_vec2()?)
    }

    /// RVQ (8 codebooks) + fc2: códigos → [B·T, 256].
    pub fn cuantizador(&self, lote: &[&[[u32; 8]]]) -> Result<Tensor> {
        let n = lote.len() * lote[0].len();
        let mut q = self.b_out.unsqueeze(0)?.broadcast_as((n, 1024))?.contiguous()?;
        for k in 0..8 {
            let idx: Vec<u32> = lote.iter().flat_map(|c| c.iter().map(move |f| f[k])).collect();
            let e = self.embed[k].index_select(&Tensor::from_vec(idx, n, &self.dev)?, 0)?;
            q = (q + e.matmul(&self.w_out[k].t()?)?)?;
        }
        Ok(q.matmul(&self.fc2_w.t()?)?.broadcast_add(&self.fc2_b)?)
    }

    /// El camino original con las operaciones de candle (referencia para verificar el núcleo propio).
    pub fn decodificar_lote_candle(&self, lote: &[&[[u32; 8]]]) -> Result<Vec<Vec<f32>>> {
        let (b, t) = (lote.len(), lote[0].len());
        let n = b * t;
        let mut q = self.b_out.unsqueeze(0)?.broadcast_as((n, 1024))?.contiguous()?;
        for k in 0..8 {
            let idx: Vec<u32> = lote.iter().flat_map(|c| c.iter().map(move |f| f[k])).collect();
            let e = self.embed[k].index_select(&Tensor::from_vec(idx, n, &self.dev)?, 0)?;
            q = (q + e.matmul(&self.w_out[k].t()?)?)?;
        }
        let a = q.matmul(&self.fc2_w.t()?)?.broadcast_add(&self.fc2_b)?; // [B·T, 256]
        let mut x = self.conv1.f(&a.reshape((b, t, 256))?.transpose(1, 2)?.contiguous()?)?;
        for bl in &self.bloques {
            let pad = bl.stride.div_ceil(2);
            x = bl.snake.f(&x)?.conv_transpose1d(&bl.wt, pad, bl.stride % 2, bl.stride, 1, 1)?;
            x = x.broadcast_add(&bl.bt.reshape((1, (), 1))?)?;
            for r in &bl.res {
                let y = r.c2.f(&r.s2.f(&r.c1.f(&r.s1.f(&x)?)?)?)?;
                x = (x + y)?;
            }
        }
        let y = self.conv2.f(&self.snake.f(&x)?)?; // [B, 1, T·960]
        Ok(y.squeeze(1)?.to_vec2()?)
    }

    /// Para el streaming: decodifica los cuadros [ini, fin) usando hasta `atras` cuadros de contexto antes y
    /// `adelante` después (los que haya en `codigos`), y devuelve solo las muestras de [ini, fin).
    pub fn pedazo(&self, codigos: &[[u32; 8]], ini: usize, fin: usize, atras: usize, adelante: usize) -> Result<Vec<f32>> {
        Ok(self.pedazos(&[(codigos, ini, fin)], atras, adelante)?.pop().unwrap())
    }

    /// Varios pedazos (de voces distintas) a la vez: los que tienen la misma ventana van en un solo lote.
    pub fn pedazos(&self, p: &[(&[[u32; 8]], usize, usize)], atras: usize, adelante: usize) -> Result<Vec<Vec<f32>>> {
        let ventanas: Vec<(usize, usize)> =
            p.iter().map(|&(c, ini, fin)| (ini.saturating_sub(atras), (fin + adelante).min(c.len()))).collect();
        let mut out: Vec<Vec<f32>> = vec![vec![]; p.len()];
        let mut largos: Vec<usize> = ventanas.iter().map(|(a, z)| z - a).collect();
        largos.sort_unstable();
        largos.dedup();
        for l in largos {
            let ids: Vec<usize> = (0..p.len()).filter(|&i| ventanas[i].1 - ventanas[i].0 == l).collect();
            let lote: Vec<&[[u32; 8]]> = ids.iter().map(|&i| &p[i].0[ventanas[i].0..ventanas[i].1]).collect();
            let ondas = self.decodificar_lote(&lote)?;
            for (&i, onda) in ids.iter().zip(ondas) {
                let (a, (ini, fin)) = (ventanas[i].0, (p[i].1, p[i].2));
                out[i] = onda[(ini - a) * MUESTRAS_CUADRO..(fin - a) * MUESTRAS_CUADRO].to_vec();
            }
        }
        Ok(out)
    }
}

impl Codec {
    /// Tiempo por tipo de operación (con sincronización tras cada una) para B ventanas de T cuadros.
    pub fn perfil(&self, b: usize, t: usize, vueltas: usize) -> Result<()> {
        use std::collections::BTreeMap;
        let v = vec![[1u32; 8]; t];
        let lote: Vec<&[[u32; 8]]> = (0..b).map(|_| v.as_slice()).collect();
        self.decodificar_lote(&lote)?;
        let mut acc: BTreeMap<String, f64> = BTreeMap::new();
        let mut medir = |n: String, f: &mut dyn FnMut() -> Result<Tensor>| -> Result<Tensor> {
            self.dev.synchronize()?;
            let t0 = std::time::Instant::now();
            let r = f()?;
            self.dev.synchronize()?;
            *acc.entry(n).or_default() += t0.elapsed().as_secs_f64() * 1e3;
            Ok(r)
        };
        let t_total = std::time::Instant::now();
        for _ in 0..vueltas {
            let n = b * t;
            let a = medir("0 rvq+fc2".into(), &mut || {
                let mut q = self.b_out.unsqueeze(0)?.broadcast_as((n, 1024))?.contiguous()?;
                for k in 0..8 {
                    let idx: Vec<u32> = lote.iter().flat_map(|c| c.iter().map(move |f| f[k])).collect();
                    let e = self.embed[k].index_select(&Tensor::from_vec(idx, n, &self.dev)?, 0)?;
                    q = (q + e.matmul(&self.w_out[k].t()?)?)?;
                }
                Ok(q.matmul(&self.fc2_w.t()?)?.broadcast_add(&self.fc2_b)?)
            })?;
            let mut x = medir("1 conv1".into(), &mut || self.conv1.f(&a.reshape((b, t, 256))?.transpose(1, 2)?.contiguous()?))?;
            for (i, bl) in self.bloques.iter().enumerate() {
                let xs = medir(format!("b{i} snake"), &mut || bl.snake.f(&x))?;
                x = medir(format!("b{i} convT"), &mut || {
                    let pad = bl.stride.div_ceil(2);
                    Ok(xs.conv_transpose1d(&bl.wt, pad, bl.stride % 2, bl.stride, 1, 1)?.broadcast_add(&bl.bt.reshape((1, (), 1))?)?)
                })?;
                for r in &bl.res {
                    let y1 = medir(format!("b{i} snake"), &mut || r.s1.f(&x))?;
                    let y2 = medir(format!("b{i} conv k7"), &mut || r.c1.f(&y1))?;
                    let y3 = medir(format!("b{i} snake"), &mut || r.s2.f(&y2))?;
                    let y4 = medir(format!("b{i} conv k1"), &mut || r.c2.f(&y3))?;
                    x = medir(format!("b{i} suma"), &mut || Ok((&x + &y4)?))?;
                }
            }
            let _ = medir("9 final".into(), &mut || Ok(self.conv2.f(&self.snake.f(&x)?)?))?;
        }
        let tot = t_total.elapsed().as_secs_f64() * 1e3 / vueltas as f64;
        println!("B={b} T={t}: {tot:.1} ms por pasada (con sincronizaciones)");
        for (k, v) in acc {
            println!("  {k:14} {:6.2} ms", v / vueltas as f64);
        }
        Ok(())
    }
}

/// Relación señal/ruido en dB de `b` contra `a`.
pub fn snr(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let s: f64 = a[..n].iter().map(|&x| (x as f64).powi(2)).sum();
    let e: f64 = a[..n].iter().zip(&b[..n]).map(|(&x, &y)| ((x - y) as f64).powi(2)).sum();
    10.0 * (s / e.max(1e-30)).log10()
}
