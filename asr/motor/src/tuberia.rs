//! El motor completo en un objeto: audio → mel → codificador → decodificador voraz → texto (+ palabras con tiempos).

use crate::{alineacion, codificador, decodificador, mel, rapido, texto};
use anyhow::Result;
use candle_core::{DType, Device, Tensor};

pub const SR: usize = 16000;
pub const MAX_NUEVOS: usize = 448;
/// Órdenes de voz que se juntan en un lote (estado aparte del decodificador, para no pisar el de un archivo).
pub const VOZ_MAX: usize = 8;

pub struct Motor {
    pub gpu: Device,
    pub(crate) cod: codificador::Codificador,
    pub(crate) dec: decodificador::Decodificador,
    rap: rapido::Rapido,
    rap_voz: rapido::Rapido, // estado aparte (lote 1) para atender la voz en medio de un archivo
    pub(crate) cab: alineacion::Cabezas,
    pub(crate) voc: texto::Vocabulario,
    txt: alineacion::TextoAlineacion,
    pub(crate) mel: mel::Mel,
}

/// Resultado de un lote de trozos: un texto por trozo y, si se pidieron, las palabras con tiempo desde el inicio del lote.
pub struct Lote {
    pub textos: Vec<String>,
    /// por fila, con tiempos desde el inicio de su trozo
    pub palabras: Vec<Vec<alineacion::Palabra>>,
    pub errores: Vec<String>,
}

pub fn sin_espacios(idioma: Option<&str>, texto: &str) -> bool {
    match idioma {
        Some(i) => i == "ja" || i == "zh",
        None => alineacion::escritura_cjk(texto),
    }
}

impl Motor {
    pub fn cargar(modelo: &str, dir_modelo: &str) -> Result<Self> {
        let gpu = Device::new_cuda(0)?;
        let vb = unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[modelo], DType::BF16, &gpu)? };
        let vb32 = unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[modelo], DType::F32, &gpu)? };
        let dec = decodificador::Decodificador::new(vb.clone())?;
        let rap = rapido::Rapido::new(&dec, &gpu)?;
        let rap_voz = rap.otra(&dec, &gpu, VOZ_MAX)?;
        Ok(Self {
            cod: codificador::Codificador::new(vb)?,
            dec,
            rap,
            rap_voz,
            cab: alineacion::Cabezas::new(vb32)?,
            voc: texto::Vocabulario::cargar(&format!("{dir_modelo}/tokenizer.json"))?,
            txt: alineacion::TextoAlineacion::cargar(dir_modelo)?,
            mel: mel::Mel::new(),
            gpu,
        })
    }

    /// Devuelve al driver la memoria que el pool de `cuMemAllocAsync` guardó tras un archivo: en reposo queda el modelo.
    pub fn liberar(&self) -> Result<()> {
        self.gpu.synchronize()?;
        if let Device::Cuda(d) = &self.gpu {
            use candle_core::cuda_backend::cudarc::driver::result;
            let dev = d.cuda_stream().context().cu_device();
            unsafe {
                let pool = result::device::get_mem_pool(dev)?;
                result::mem_pool::trim_to(pool, 0)?;
            }
        }
        Ok(())
    }

    /// Cortes en trozos de ≤ 35 s como el procesador (por el tramo más callado de los últimos 5 s).
    pub fn trozos(audio: &[f32]) -> Vec<(usize, usize)> {
        mel::trozos(audio)
    }

    /// Decodificación voraz por el paso rápido (CUDA graph); si un trozo se sale de sus límites, por candle.
    pub fn generar(&self, audio: &Tensor, largos: &[usize], prompt: &[u32], voz: bool, ceder: &dyn Fn()) -> Result<Vec<Vec<u32>>> {
        if audio.dim(1)? <= rapido::T_MAX && std::env::var("SIN_RAPIDO").is_err() {
            let r = if voz { &self.rap_voz } else { &self.rap };
            return r.generar(&self.dec, audio, largos, prompt, MAX_NUEVOS, ceder);
        }
        Ok(self.dec.generar(audio, largos, prompt, MAX_NUEVOS)?)
    }

    /// Un lote de trozos, de una pasada por el codificador y el decodificador.
    pub fn lote(&self, trozos: &[&[f32]], idioma: Option<&str>, palabras: bool) -> Result<Lote> {
        self.lote_con(trozos, idioma, palabras, true, &|| {})
    }

    /// `voz`: usa el estado aparte del decodificador (lote 1). `ceder` se llama con la GPU libre entre tandas del
    /// codificador (de a `TANDA` trozos) y cada 4 tokens del decodificador: ahí el servidor atiende la voz pendiente.
    pub fn lote_con(&self, trozos: &[&[f32]], idioma: Option<&str>, palabras: bool, voz: bool, ceder: &dyn Fn()) -> Result<Lote> {
        const TANDA: usize = 2;
        let car = self.mel.lote(trozos);
        let x32 = Tensor::from_vec(car.datos, (car.lote, car.marcos, 128), &self.gpu)?;
        let x = x32.to_dtype(DType::BF16)?;
        let guardar: &[usize] = if palabras { &[alineacion::CAPA_CTC, alineacion::CAPA_BORDES] } else { &[] };
        let s = if voz || car.lote <= TANDA {
            self.cod.forward(&x, &car.validos, guardar)?
        } else {
            let mut partes = Vec::new();
            for i in (0..car.lote).step_by(TANDA) {
                let n = TANDA.min(car.lote - i);
                partes.push(self.cod.forward(&x.narrow(0, i, n)?, &car.validos[i..i + n], guardar)?);
                self.gpu.synchronize()?;
                ceder();
            }
            let cat = |f: &dyn Fn(&codificador::Salida) -> Tensor| -> Result<Tensor> {
                Ok(Tensor::cat(&partes.iter().map(f).collect::<Vec<_>>(), 0)?)
            };
            let capas = guardar.iter().enumerate().map(|(j, &i)| Ok((i, cat(&|p| p.capas[j].1.clone())?))).collect::<Result<Vec<_>>>()?;
            codificador::Salida {
                sub: cat(&|p| p.sub.clone())?,
                salida: cat(&|p| p.salida.clone())?,
                largos: partes.iter().flat_map(|p| p.largos.clone()).collect(),
                capas,
            }
        };
        let prompt = self.voc.prompt(idioma)?;
        let generado = self.generar(&s.salida, &s.largos, &prompt, voz, ceder)?;
        let textos: Vec<String> = generado.iter().map(|g| self.voc.decodificar(g)).collect();
        if !palabras {
            return Ok(Lote { textos, palabras: vec![], errores: vec![] });
        }
        let capa = |i: usize| &s.capas.iter().find(|c| c.0 == i).unwrap().1;
        let ctc = self.cab.ctc(capa(alineacion::CAPA_CTC))?;
        let bor = self.cab.bordes(capa(alineacion::CAPA_BORDES), &x32, &car.validos)?;
        let sin_esp = sin_espacios(idioma, &textos.concat());
        let (palabras, errores) = palabras_filas(&self.txt, &textos, &ctc, Some(&bor), &car.validos, sin_esp)?;
        Ok(Lote { textos, palabras, errores })
    }
}

/// Palabras con tiempos desde el inicio del lote para trozos seguidos (uno por fila, en orden), como `_audio_outputs`
/// de transformers: cada trozo se alinea con su propio texto y se corre por la duración de los anteriores.
pub fn palabras_lote(
    txt: &alineacion::TextoAlineacion,
    textos: &[String],
    ctc: &Tensor,
    bordes: Option<&Tensor>,
    validos_mel: &[usize],
    sin_espacios: bool,
) -> Result<(Vec<alineacion::Palabra>, Vec<String>)> {
    let (filas, errores) = palabras_filas(txt, textos, ctc, bordes, validos_mel, sin_espacios)?;
    let mut out = Vec::new();
    let mut desfase = 0f64;
    let r2 = |x: f64| (x * 100.0).round() / 100.0;
    for (f, ps) in filas.into_iter().enumerate() {
        out.extend(ps.into_iter().map(|p| alineacion::Palabra { texto: p.texto, inicio: r2(desfase + p.inicio), fin: r2(desfase + p.fin) }));
        desfase += validos_mel[f] as f64 * 0.01;
    }
    Ok((out, errores))
}

/// Palabras de cada fila con tiempos desde el inicio de SU trozo (las filas pueden ser de pedidos distintos).
pub fn palabras_filas(
    txt: &alineacion::TextoAlineacion,
    textos: &[String],
    ctc: &Tensor,
    bordes: Option<&Tensor>,
    validos_mel: &[usize],
    sin_espacios: bool,
) -> Result<(Vec<Vec<alineacion::Palabra>>, Vec<String>)> {
    let mut out = Vec::new();
    let mut errores = Vec::new();
    for (f, texto) in textos.iter().enumerate() {
        let pal = txt.palabras(texto, sin_espacios)?;
        let mut clases: Vec<u32> = pal.iter().flat_map(|(_, e)| e.iter().copied()).collect();
        clases.push(txt.blanco());
        clases.sort();
        clases.dedup();
        let marcos = validos_mel[f].div_ceil(8);
        let lp = alineacion::lp_columnas(ctc, f, marcos, &clases)?;
        let b: Option<Vec<[f32; 2]>> = match bordes {
            Some(t) => Some(t.get(f)?.narrow(0, 0, validos_mel[f])?.to_vec2::<f32>()?.into_iter().map(|v| [v[0], v[1]]).collect()),
            None => None,
        };
        let (ps, err) = alineacion::alinear_fila(&pal, &lp, &clases, txt.blanco(), b.as_deref(), validos_mel[f]);
        out.push(ps);
        if let Some(e) = err {
            errores.push(e);
        }
    }
    Ok((out, errores))
}
