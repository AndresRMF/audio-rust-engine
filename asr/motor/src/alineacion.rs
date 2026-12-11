//! Tiempos por palabra, como `CohereAsrV2Processor.align_word_timestamps` con un texto por fila (por trozo).
//!
//! Las dos cabezas corren en f32 (transformers las fija en fp32: `_keep_in_fp32_modules_strict`); el VarBuilder debe ser F32.
//! 1. Cabeza CTC sobre la salida del bloque 8 del codificador: 14 965 clases por marco de 80 ms (la última, «▁», es el blanco).
//! 2. Cabeza de bordes sobre el bloque 24 + el mel: puntaje de «empieza palabra» y «termina palabra» por marco de 10 ms.
//! 3. Texto → palabras (normalizador + Metaspace del tokenizador) → etiquetas CTC (tokenizador de alineación tras NFKC y casefold).
//! 4. Alineamiento forzado de CTC (Viterbi, mismo desempate que torchaudio) → tramo de cada etiqueta → tramo de cada palabra.
//! 5. Programación dinámica que mueve cada borde hasta 48 marcos hacia donde la cabeza de bordes lo pone (penalidad 0,05 por marco).

use crate::codificador::Lineal;
use anyhow::{Context, Result as AResult};
use candle_core::{D, DType, Module, Result, Tensor};
use candle_nn::VarBuilder;
use tokenizers::{Decoder, Normalizer, OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer, Tokenizer};

pub const CLASES: usize = 14965;
const OCULTO: usize = 256;
const SUB: usize = 8;
const DILATACIONES: [usize; 4] = [1, 2, 4, 8];
const EPS_GN: f64 = 1e-5;
pub const CAPA_CTC: usize = 8;
pub const CAPA_BORDES: usize = 24;
const VENTANA: f64 = 48.0;
const PENALIDAD: f64 = 0.05;
const DURACION_MIN: i64 = 6;
const SALTO_S: f64 = 0.01;

struct BloqueBordes {
    gn_w: Tensor,
    gn_b: Tensor,
    conv_w: Tensor,
    conv_b: Tensor,
    pw: Lineal,
    dil: usize,
}

pub struct Cabezas {
    ctc_w: Tensor,
    ctc_b: Tensor,
    enc_proj: Lineal,
    sub: Tensor,
    mel_w: Tensor,
    mel_b: Tensor,
    bloques: Vec<BloqueBordes>,
    salida: Lineal,
}

fn conv1x1(vb: &VarBuilder, nombre: &str, entra: usize, sale: usize) -> Result<Lineal> {
    let w = vb.get((sale, entra, 1), &format!("{nombre}.weight"))?.squeeze(2)?;
    Ok(Lineal { w, b: Some(vb.get(sale, &format!("{nombre}.bias"))?) })
}

impl Cabezas {
    pub fn new(vb: VarBuilder) -> Result<Self> {
        let vb = vb.pp("aux_ctc");
        let h = vb.pp("boundary_head");
        let bloques = DILATACIONES
            .iter()
            .enumerate()
            .map(|(i, &dil)| {
                let b = h.pp(format!("blocks.{i}"));
                Ok(BloqueBordes {
                    gn_w: b.get(OCULTO, "norm.weight")?.to_dtype(DType::F32)?,
                    gn_b: b.get(OCULTO, "norm.bias")?.to_dtype(DType::F32)?,
                    conv_w: b.get((OCULTO, OCULTO, 5), "conv.weight")?,
                    conv_b: b.get(OCULTO, "conv.bias")?,
                    pw: conv1x1(&b, "pw", OCULTO, OCULTO)?,
                    dil,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            ctc_w: vb.get((CLASES, 1280, 1), &format!("heads.{CAPA_CTC}.net.1.weight"))?.squeeze(2)?,
            ctc_b: vb.get(CLASES, &format!("heads.{CAPA_CTC}.net.1.bias"))?,
            enc_proj: Lineal::new(&h, "enc_proj", 1280, OCULTO, true)?,
            sub: h.get((SUB, OCULTO), "sub")?,
            mel_w: h.get((OCULTO, 128, 5), "mel_proj.weight")?,
            mel_b: h.get(OCULTO, "mel_proj.bias")?,
            bloques,
            salida: conv1x1(&h, "out", OCULTO, 2)?,
        })
    }

    /// Logits CTC (b, T, 14 965) desde la salida del bloque 8 (antes de la norma final), en f32.
    pub fn ctc(&self, h8: &Tensor) -> Result<Tensor> {
        let h = h8.to_dtype(DType::F32)?;
        h.broadcast_matmul(&self.ctc_w.t()?)?.broadcast_add(&self.ctc_b)
    }

    /// Logits de bordes (b, M, 2) en f32, por marco del mel. h24: salida del bloque 24; mel: (b, M, 128); validos: marcos del mel.
    pub fn bordes(&self, h24: &Tensor, mel: &Tensor, validos: &[usize]) -> Result<Tensor> {
        let (b, m, _) = mel.dims3()?;
        let dev = mel.device();
        let h = self.enc_proj.forward(&h24.to_dtype(DType::F32)?)?; // (b, T, 256)
        let t = h.dim(1)?;
        let h = h.unsqueeze(2)?.broadcast_add(&self.sub)?.reshape((b, t * SUB, OCULTO))?;
        let h = if t * SUB < m { h.pad_with_zeros(1, 0, m - t * SUB)? } else { h.narrow(1, 0, m)? };
        let mel_t = mel.to_dtype(DType::F32)?.transpose(1, 2)?.contiguous()?; // (b, 128, M)
        let mp = mel_t.conv1d(&self.mel_w, 2, 1, 1, 1)?.broadcast_add(&self.mel_b.reshape((OCULTO, 1))?)?;
        let mut x = (h.transpose(1, 2)? + mp)?; // (b, 256, M) f32
        let mascara: Vec<f32> = validos.iter().flat_map(|&l| (0..m).map(move |i| if i < l { 1.0 } else { 0.0 })).collect();
        let mascara = Tensor::from_vec(mascara, (b, 1, m), dev)?;
        let n: Vec<f32> = validos.iter().map(|&l| (l * OCULTO) as f32).collect();
        let n = Tensor::from_vec(n, (b, 1, 1), dev)?;
        for bl in &self.bloques {
            // GroupNorm de un grupo con máscara: media y varianza (sesgada) sobre canales × marcos válidos
            let xf = x.to_dtype(DType::F32)?;
            let media = xf.broadcast_mul(&mascara)?.sum_keepdim(2)?.sum_keepdim(1)?.broadcast_div(&n)?;
            let c = xf.broadcast_sub(&media)?;
            let var = c.sqr()?.broadcast_mul(&mascara)?.sum_keepdim(2)?.sum_keepdim(1)?.broadcast_div(&n)?;
            let y = c.broadcast_div(&(var + EPS_GN)?.sqrt()?)?;
            let y = y.broadcast_mul(&bl.gn_w.reshape((OCULTO, 1))?)?.broadcast_add(&bl.gn_b.reshape((OCULTO, 1))?)?;
            let y = y.broadcast_mul(&mascara)?;
            let y = y.conv1d(&bl.conv_w, 2 * bl.dil, 1, bl.dil, 1)?.broadcast_add(&bl.conv_b.reshape((OCULTO, 1))?)?.gelu_erf()?; // GELU exacta (hidden_act="gelu")
            let y = bl.pw.forward(&y.transpose(1, 2)?)?.transpose(1, 2)?;
            x = (x + y)?;
        }
        let y = self.salida.forward(&x.transpose(1, 2)?)?.to_dtype(DType::F32)?; // (b, M, 2)
        y.broadcast_mul(&mascara.transpose(1, 2)?)
    }
}

// ───────────────────────────── texto → palabras y etiquetas ─────────────────────────────

pub struct TextoAlineacion {
    tok: Tokenizer,
    alin: Tokenizer,
    blanco: u32,
}

/// `str.casefold()` de Python: minúsculas carácter por carácter, más los plegados que `lower()` no hace.
fn casefold(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            'ß' | 'ẞ' => o.push_str("ss"),
            'ſ' => o.push('s'),
            'ς' => o.push('σ'),
            _ => o.extend(c.to_lowercase()),
        }
    }
    o
}

impl TextoAlineacion {
    pub fn cargar(dir_modelo: &str) -> AResult<Self> {
        let tok = Tokenizer::from_file(format!("{dir_modelo}/tokenizer.json")).map_err(anyhow::Error::msg)?;
        let alin = Tokenizer::from_file(format!("{dir_modelo}/alignment_tokenizer/tokenizer.json")).map_err(anyhow::Error::msg)?;
        let blanco = alin.token_to_id("▁").context("blanco ▁")?;
        Ok(Self { tok, alin, blanco })
    }

    /// Cada palabra del texto con sus etiquetas CTC (vacías si es solo puntuación). En chino y japonés (sin espacios)
    /// cada token del tokenizador cuenta como palabra.
    pub fn palabras(&self, texto: &str, sin_espacios: bool) -> AResult<Vec<(String, Vec<u32>)>> {
        if sin_espacios {
            let enc = self.tok.encode(texto, false).map_err(anyhow::Error::msg)?;
            let dec = self.tok.get_decoder().context("decodificador")?;
            let mut out = Vec::new();
            for pieza in enc.get_tokens() {
                let palabra = dec.decode(vec![pieza.clone()]).map_err(anyhow::Error::msg)?;
                out.push((palabra.clone(), self.etiquetas(&palabra)?));
            }
            return Ok(out);
        }
        let mut n = tokenizers::NormalizedString::from(texto);
        if let Some(norm) = self.tok.get_normalizer() {
            norm.normalize(&mut n).map_err(anyhow::Error::msg)?;
        }
        let meta = tokenizers::pre_tokenizers::metaspace::Metaspace::new(
            '▁',
            tokenizers::pre_tokenizers::metaspace::PrependScheme::Never,
            true,
        );
        let mut pts = PreTokenizedString::from(n.get());
        meta.pre_tokenize(&mut pts).map_err(anyhow::Error::msg)?;
        let dec = self.tok.get_decoder().context("decodificador")?;
        let mut out = Vec::new();
        for (pieza, _, _) in pts.get_splits(OffsetReferential::Original, OffsetType::Byte) {
            let palabra = dec.decode(vec![pieza.to_string()]).map_err(anyhow::Error::msg)?;
            let e = self.etiquetas(&palabra)?;
            out.push((palabra, e));
        }
        Ok(out)
    }

    /// Etiquetas CTC de una palabra: NFKC + casefold, tokenizador de alineación, sin el blanco.
    fn etiquetas(&self, palabra: &str) -> AResult<Vec<u32>> {
        let mut nf = tokenizers::NormalizedString::from(palabra);
        nf.nfkc();
        let enc = self.alin.encode(casefold(nf.get()), false).map_err(anyhow::Error::msg)?;
        Ok(enc.get_ids().iter().copied().filter(|&i| i != self.blanco).collect())
    }

    pub fn blanco(&self) -> u32 {
        self.blanco
    }
}

// ───────────────────────────── alineamiento forzado (CTC) ─────────────────────────────

/// Port de `torchaudio.functional.forced_align` (CPU): `lp[t][k]` log-probabilidades, `obj` índices de clase, `blanco`.
/// Devuelve la clase de cada marco.
pub fn alinear_ctc(lp: &[Vec<f32>], obj: &[usize], blanco: usize) -> Vec<usize> {
    let t_n = lp.len();
    let l = obj.len();
    let s = 2 * l + 1;
    let r = obj.windows(2).filter(|w| w[0] == w[1]).count();
    let neg = f32::NEG_INFINITY;
    let mut alfa = vec![vec![neg; s]; 2];
    let mut atras = vec![vec![-1i8; s]; t_n];
    let etiqueta = |i: usize| if i % 2 == 0 { blanco } else { obj[i / 2] };
    let mut ini = if t_n as i64 - (l + r) as i64 > 0 { 0 } else { 1 };
    let mut fin = if s == 1 { 1 } else { 2 };
    for i in ini..fin {
        alfa[0][i] = lp[0][etiqueta(i)];
    }
    for t in 1..t_n {
        if t_n - t <= l + r {
            if ini % 2 == 1 && ini / 2 + 1 < l && obj[ini / 2] != obj[ini / 2 + 1] {
                ini += 1;
            }
            ini += 1;
        }
        if t <= l + r {
            if fin % 2 == 0 && fin < 2 * l && obj[fin / 2 - 1] != obj[fin / 2] {
                fin += 1;
            }
            fin += 1;
        }
        let (cur, prev) = (t % 2, (t - 1) % 2);
        for j in 0..s {
            alfa[cur][j] = neg;
        }
        let mut desde = ini;
        if ini == 0 {
            alfa[cur][0] = alfa[prev][0] + lp[t][blanco];
            atras[t][0] = 0;
            desde += 1;
        }
        for i in desde..fin.min(s) {
            let x0 = alfa[prev][i];
            let x1 = alfa[prev][i - 1];
            let x2 = if i % 2 != 0 && i != 1 && obj[i / 2] != obj[i / 2 - 1] { alfa[prev][i - 2] } else { neg };
            let (v, b) = if x2 > x1 && x2 > x0 {
                (x2, 2)
            } else if x1 > x0 && x1 > x2 {
                (x1, 1)
            } else {
                (x0, 0)
            };
            alfa[cur][i] = v + lp[t][etiqueta(i)];
            atras[t][i] = b;
        }
    }
    let u = (t_n - 1) % 2;
    let mut k = if s == 1 || alfa[u][s - 1] > alfa[u][s - 2] { s - 1 } else { s - 2 };
    let mut camino = vec![0; t_n];
    for t in (0..t_n).rev() {
        camino[t] = etiqueta(k);
        k = (k as i64 - atras[t][k].max(0) as i64) as usize;
    }
    camino
}

/// `torchaudio.functional.merge_tokens`: tramos (inicio, fin exclusivo) de cada corrida de una etiqueta no blanca.
pub fn unir_tramos(camino: &[usize], blanco: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < camino.len() {
        let mut j = i + 1;
        while j < camino.len() && camino[j] == camino[i] {
            j += 1;
        }
        if camino[i] != blanco {
            out.push((i, j));
        }
        i = j;
    }
    out
}

/// Port de `_place_word_boundaries`: inicio y fin de cada palabra cerca de sus anclas, en orden, con duración mínima.
pub fn colocar_bordes(ini: &[f64], fin: &[f64], anclas: &[(f64, f64)]) -> Option<Vec<(i64, i64)>> {
    if anclas.is_empty() {
        return Some(vec![]);
    }
    let n = ini.len() as i64;
    let inalc = -1e18f64;
    let mut prev_ini = 0i64;
    let mut prev_val: Vec<f64> = vec![];
    let mut prev_mejor: Vec<f64> = vec![];
    let mut prev_idx: Vec<i64> = vec![];
    let mut atras: Vec<Option<(i64, Vec<i64>)>> = vec![];
    for borde in 0..2 * anclas.len() {
        let a = if borde % 2 == 0 { anclas[borde / 2].0 } else { anclas[borde / 2].1 };
        let bajo = (a - VENTANA).floor().max(0.0) as i64;
        let alto = ((a + VENTANA).ceil() as i64).min(n - 1);
        if bajo > alto {
            return None;
        }
        let puntajes = if borde % 2 == 0 { ini } else { fin };
        let pos: Vec<i64> = (bajo..=alto).collect();
        let sc: Vec<f64> = pos.iter().map(|&p| puntajes[p as usize] - PENALIDAD * (p as f64 - a).abs()).collect();
        let valores: Vec<f64> = if prev_val.is_empty() {
            atras.push(None);
            sc
        } else {
            let hueco = if borde % 2 == 1 { DURACION_MIN } else { 0 };
            let mut v = Vec::with_capacity(pos.len());
            let mut idx = Vec::with_capacity(pos.len());
            for (k, &p) in pos.iter().enumerate() {
                let tarde = (p - hueco).min(prev_ini + prev_val.len() as i64 - 1) - prev_ini;
                let alcanzable = tarde >= 0;
                let tarde = tarde.max(0) as usize;
                let mejor = if alcanzable { prev_mejor[tarde] } else { inalc };
                v.push(if mejor > inalc / 2.0 { sc[k] + mejor } else { inalc });
                idx.push(if alcanzable { prev_idx[tarde] } else { 0 });
            }
            atras.push(Some((prev_ini, idx)));
            v
        };
        if valores.iter().cloned().fold(f64::NEG_INFINITY, f64::max) < inalc / 2.0 {
            return None;
        }
        // máximo acumulado y, entre máximos iguales, la última posición
        let mut mejor = Vec::with_capacity(valores.len());
        let mut idx = Vec::with_capacity(valores.len());
        let (mut m, mut im) = (f64::NEG_INFINITY, 0i64);
        for (k, &v) in valores.iter().enumerate() {
            if v > m {
                m = v;
            }
            if v >= m {
                im = k as i64;
            }
            mejor.push(m);
            idx.push(im);
        }
        prev_ini = bajo;
        prev_val = valores;
        prev_mejor = mejor;
        prev_idx = idx;
    }
    // np.argmax: el primero de los máximos
    let (mut am, mut mv) = (0usize, f64::NEG_INFINITY);
    for (k, &v) in prev_val.iter().enumerate() {
        if v > mv {
            mv = v;
            am = k;
        }
    }
    let mut p = prev_ini + am as i64;
    let mut camino = vec![p];
    let mut v_ini = prev_ini;
    for borde in (1..2 * anclas.len()).rev() {
        let (ini_b, idx) = atras[borde].as_ref().unwrap();
        p = ini_b + idx[(p - v_ini) as usize];
        v_ini = *ini_b;
        camino.push(p);
    }
    camino.reverse();
    Some((0..anclas.len()).map(|w| (camino[2 * w], camino[2 * w + 1])).collect())
}

/// Una palabra con su inicio y fin en segundos dentro de su trozo.
#[derive(Debug, Clone)]
pub struct Palabra {
    pub texto: String,
    pub inicio: f64,
    pub fin: f64,
}

/// Alinea el texto de una fila. `lp_ctc`: log-softmax por marco de la cabeza CTC (solo marcos válidos, todas las clases
/// pedidas en `clases`); `bordes`: logits (largo_mel × 2) de la fila. Devuelve palabras y, si algo falló, por qué.
pub fn alinear_fila(
    palabras: &[(String, Vec<u32>)],
    lp_ctc: &[Vec<f32>],
    clases: &[u32],
    blanco: u32,
    bordes: Option<&[[f32; 2]]>,
    largo_mel: usize,
) -> (Vec<Palabra>, Option<String>) {
    let etiquetas: Vec<u32> = palabras.iter().flat_map(|(_, e)| e.iter().copied()).collect();
    if etiquetas.is_empty() {
        return (vec![], None);
    }
    let marcos = lp_ctc.len();
    let rep = etiquetas.windows(2).filter(|w| w[0] == w[1]).count();
    let Some(partes) = [1usize, 2].into_iter().find(|&p| marcos * p >= etiquetas.len() + rep) else {
        return (vec![], Some(format!("{marcos} marcos son muy pocos para {} etiquetas CTC", etiquetas.len())));
    };
    let pos = |c: u32| clases.iter().position(|&x| x == c).unwrap();
    let obj: Vec<usize> = etiquetas.iter().map(|&e| pos(e)).collect();
    let lp: Vec<Vec<f32>> = lp_ctc.iter().flat_map(|f| std::iter::repeat_n(f.clone(), partes)).collect();
    let camino = alinear_ctc(&lp, &obj, pos(blanco));
    let paso = SUB / partes;
    let tramos: Vec<(usize, usize)> = unir_tramos(&camino, pos(blanco)).into_iter().map(|(a, b)| (a * paso, b * paso)).collect();
    // tramo de cada palabra: inicio de su primera etiqueta, fin de la última
    let mut it = tramos.into_iter();
    let mut por_palabra = Vec::new();
    for (p, e) in palabras {
        let t: Vec<(usize, usize)> = e.iter().filter_map(|_| it.next()).collect();
        if let (Some(a), Some(b)) = (t.first(), t.last()) {
            por_palabra.push((p.clone(), a.0, b.1));
        }
    }
    let ctc: Vec<Palabra> = por_palabra
        .iter()
        .map(|(p, a, b)| Palabra { texto: p.clone(), inicio: *a as f64 * SALTO_S, fin: (*b).min(largo_mel) as f64 * SALTO_S })
        .collect();
    let Some(bordes) = bordes else { return (ctc, None) };
    let logsig = |x: f32| {
        let x = x as f64;
        if x >= 0.0 { -(-x).exp().ln_1p() } else { x - x.exp().ln_1p() }
    };
    let mut si: Vec<f64> = bordes[..largo_mel].iter().map(|b| logsig(b[0])).collect();
    let mut sf: Vec<f64> = bordes[..largo_mel].iter().map(|b| logsig(b[1])).collect();
    si.push(*si.last().unwrap());
    sf.push(*sf.last().unwrap());
    let anclas: Vec<(f64, f64)> = por_palabra.iter().map(|(_, a, b)| (*a as f64, *b as f64)).collect();
    match colocar_bordes(&si, &sf, &anclas) {
        Some(b) => (
            por_palabra
                .iter()
                .zip(b)
                .map(|((p, _, _), (a, f))| Palabra { texto: p.clone(), inicio: a as f64 * SALTO_S, fin: f as f64 * SALTO_S })
                .collect(),
            None,
        ),
        None => (ctc, Some("no se pudieron colocar los bordes; quedan los tiempos de la cabeza CTC".into())),
    }
}

/// Log-softmax de la cabeza CTC en la GPU, y a la CPU solo las columnas que el alineamiento usa.
pub fn lp_columnas(ctc: &Tensor, fila: usize, marcos: usize, clases: &[u32]) -> Result<Vec<Vec<f32>>> {
    let x = ctc.get(fila)?.narrow(0, 0, marcos)?.to_dtype(DType::F32)?;
    let lp = candle_nn::ops::log_softmax(&x, D::Minus1)?;
    let idx = Tensor::from_vec(clases.to_vec(), clases.len(), lp.device())?;
    lp.index_select(&idx, 1)?.to_vec2()
}

/// Chino o japonés por la escritura: más de la mitad de las letras son caracteres chinos o kana (`_is_chinese_or_japanese_script`).
pub fn escritura_cjk(texto: &str) -> bool {
    let es_cjk = |c: char| {
        let u = c as u32;
        matches!(u, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F | 0x3040..=0x30FF | 0x31F0..=0x31FF | 0xFF66..=0xFF9F)
    };
    let letras: Vec<char> = texto.chars().filter(|c| c.is_alphabetic()).collect();
    2 * letras.iter().filter(|&&c| es_cjk(c)).count() > letras.len()
}
