//! El motor completo: texto + voz de referencia → onda, entera o por pedazos (streaming), con LOTES CONTINUOS.
//!
//! Prompt de clonación: <|tts|> <|ref_text|> texto_ref <|ref_audio|> [cuadros de la voz] | <|text|> texto <|audio|>.
//! Todo lo que va antes de «|» depende solo de la voz: su K/V se calcula UNA vez por voz y se guarda (caché de
//! prefijo); cada pedido calcula solo su texto. Los códigos de cada voz los saca una vez el codificador del códec en
//! PyTorch (`referencia/codificar_voz.py`) y quedan en disco.
//!
//! Lotes continuos: `bmax` puestos (filas) en la GPU. Entre dos pasos, un pedido que espera entra al primer puesto
//! libre (prefill + primera muestra); cada paso avanza a todos los puestos ocupados a la vez (el paso está limitado
//! por leer los pesos, así que cada fila extra casi no cuesta); el que termina libera su puesto en ese momento.

use crate::codec::{Codec, MUESTRAS_CUADRO};
use crate::modelo::{self, AUDIO_LOGITS, CB, MAX_POS, Modelo, PLACEHOLDER};
use crate::rapido::{MAX_GEN, Perillas, Rapido};
use anyhow::{Context, Result, anyhow, bail};
use candle_core::{DType, Device, Tensor};
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::mpsc;
use std::time::Instant;
use tokenizers::Tokenizer;

pub const DIR_MODELO: &str = "models/higgs-tts-3-4b";
// el codificador de la voz (PyTorch, una vez por voz): se pueden cambiar con TTS_PYTHON / TTS_CODIFICAR
const PYTHON: &str = "python3";
const CODIFICAR: &str = "../referencia/codificar_voz.py";
/// Pedazos del streaming: el primero de 6 cuadros (240 ms), con 8 de contexto atrás y `ADELANTE` adelante (8 → 42–51 dB
/// contra decodificar todo: idéntico en la práctica; 12 → exacto).
pub const PEDAZO: usize = 6;
/// Tamaño del pedazo k (el último se repite): empieza chico para que suene pronto y crece para que el códec, que
/// decodifica ATRAS + pedazo + ADELANTE cuadros, gaste menos en contexto (6/6 → 55 ms por segundo de audio, 24 → 17,5).
/// Crece despacio para que lo que ya suena cubra siempre la generación del pedazo siguiente.
pub const PEDAZOS: [usize; 5] = [PEDAZO, 6, 12, 12, 24];
pub const ATRAS: usize = 8;
pub const ADELANTE: usize = 8;
const PREFIJOS: usize = 8; // voces con su K/V guardada (~70 MB cada una con ~480 posiciones)

pub struct Pedido {
    pub texto: String,
    pub voz_wav: Option<Vec<u8>>, // bytes del wav de referencia
    pub voz_texto: String,
    pub perillas: Perillas,
    pub max_pasos: usize,
}

/// Lo que se midió de un pedido.
#[derive(Default, Debug, Clone)]
pub struct Cuenta {
    pub prompt: usize,
    pub nuevo: usize, // posiciones calculadas en el prefill (sin el prefijo guardado)
    pub pasos: usize,
    pub ms_espera: f64,
    pub ms_prefill: f64,
    pub ms_primer_audio: f64,
    pub ms_total: f64,
    pub segundos: f64,
    pub lote_max: usize,
}

impl std::fmt::Display for Cuenta {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "prompt {} ({} nuevas), {} pasos, {:.2} s de audio: espera {:.0} ms, prefill {:.0} ms, primer audio {:.0} ms, \
                   total {:.0} ms ({:.1}× tiempo real), lote hasta {}",
               self.prompt, self.nuevo, self.pasos, self.segundos, self.ms_espera, self.ms_prefill, self.ms_primer_audio,
               self.ms_total, self.segundos * 1e3 / self.ms_total, self.lote_max)
    }
}

pub enum Evento {
    Pedazo(Vec<f32>),
    Fin(Result<Cuenta>),
}

pub struct Trabajo {
    pub pedido: Pedido,
    pub pedazos: bool,
    pub tx: mpsc::Sender<Evento>,
    pub llegada: Instant,
}

/// Un puesto ocupado: el pedido que está generando en esa fila del lote.
struct Puesto {
    tx: mpsc::Sender<Evento>,
    pedazos: bool,
    max_pasos: usize,
    leidas: usize,
    filas: Vec<[u32; CB]>,
    emitidos: usize,
    n_pedazos: usize,
    llegada: Instant,
    c: Cuenta,
}

/// Lo que el bucle del modelo le encarga al códec. Se atiende en orden, así que el cierre de un pedido siempre sale
/// después de su último pedazo.
enum Encargo {
    Pedazos(Vec<Pieza>), // de varias voces: un solo lote del códec
    Entero { tx: mpsc::Sender<Evento>, cuadros: Vec<[u32; CB]>, llegada: Instant, c: Cuenta },
    Fin { tx: mpsc::Sender<Evento>, llegada: Instant, c: Cuenta },
}

struct Pieza {
    tx: mpsc::Sender<Evento>,
    ventana: Vec<[u32; CB]>, // los cuadros [ini - ATRAS, fin + ADELANTE) que haya
    ini: usize,              // el pedazo, relativo a la ventana
    fin: usize,
    primera: bool,
    llegada: Instant,
}

/// El códec, en el MISMO hilo y la misma cola de CUDA que el modelo, entre paso y paso. (Se probó en un hilo y una cola
/// aparte, incluso con la prioridad más alta: mientras corre el grafo del paso, sus núcleos casi no entran; sin el grafo
/// sí se solapan, pero compiten tanto que cada pedazo tarda 79 ms en vez de 13: peor que en serie. LEEME, fase 3.)
struct CodecEnLinea {
    codec: Codec,
    primeros: RefCell<HashMap<usize, f64>>, // primer audio por pedido (va en la cuenta del cierre)
    perfil: bool,
}

impl CodecEnLinea {
    fn cargar(archivo: &str, dev: &Device) -> Result<Self> {
        Ok(Self { codec: Codec::cargar(archivo, dev)?, primeros: Default::default(),
                  perfil: std::env::var("TTS_PERFIL").is_ok() })
    }

    fn atender(&self, e: Encargo) {
        match e {
            Encargo::Pedazos(v) => {
                let t = Instant::now();
                let p: Vec<_> = v.iter().map(|x| (x.ventana.as_slice(), x.ini, x.fin)).collect();
                match self.codec.pedazos(&p, ATRAS, ADELANTE) {
                    Ok(ondas) => {
                        for (x, o) in v.iter().zip(ondas) {
                            if x.primera {
                                self.primeros.borrow_mut().insert(id_llegada(&x.llegada), x.llegada.elapsed().as_secs_f64() * 1e3);
                            }
                            let _ = x.tx.send(Evento::Pedazo(o));
                        }
                    }
                    Err(e) => {
                        let m = format!("{e:#}");
                        for x in &v {
                            let _ = x.tx.send(Evento::Fin(Err(anyhow!("códec: {m}"))));
                        }
                    }
                }
                if self.perfil {
                    eprintln!("[perfil] códec: {} pedazos en {:.1} ms", v.len(), t.elapsed().as_secs_f64() * 1e3);
                }
            }
            Encargo::Entero { tx, cuadros, llegada, mut c } => match self.codec.decodificar(&cuadros) {
                Ok(o) => {
                    c.ms_primer_audio = llegada.elapsed().as_secs_f64() * 1e3;
                    c.ms_total = c.ms_primer_audio;
                    let _ = tx.send(Evento::Pedazo(o));
                    let _ = tx.send(Evento::Fin(Ok(c)));
                }
                Err(e) => {
                    let _ = tx.send(Evento::Fin(Err(e)));
                }
            },
            Encargo::Fin { tx, llegada, mut c } => {
                c.ms_primer_audio = self.primeros.borrow_mut().remove(&id_llegada(&llegada)).unwrap_or(0.0);
                c.ms_total = llegada.elapsed().as_secs_f64() * 1e3;
                let _ = tx.send(Evento::Fin(Ok(c)));
            }
        }
    }
}

/// Identidad de un pedido para el códec: su instante de llegada (único en la práctica; nanosegundos).
fn id_llegada(l: &Instant) -> usize {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    l.hash(&mut h);
    h.finish() as usize
}

type KV = Rc<Vec<(Tensor, Tensor)>>;

pub struct Motor {
    pub gpu: Device,
    m: Modelo,
    rap: Rapido,
    codec: CodecEnLinea,
    tok: Tokenizer,
    esp: HashMap<&'static str, u32>,
    voces: RefCell<HashMap<u64, Vec<[u32; CB]>>>,
    prefijos: RefCell<VecDeque<(u64, KV)>>,
}

fn hash(b: &[u8], extra: &str) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    b.hash(&mut h);
    extra.hash(&mut h);
    h.finish()
}

impl Motor {
    pub fn cargar(bmax: usize) -> Result<Self> {
        let gpu = Device::new_cuda(0)?;
        let archivo = format!("{DIR_MODELO}/model.safetensors");
        let m = Modelo::cargar(&archivo, &gpu)?;
        let rap = Rapido::new(&m, &gpu, bmax)?;
        let codec = CodecEnLinea::cargar(&archivo, &gpu)?;
        let tok = Tokenizer::from_file(format!("{DIR_MODELO}/tokenizer.json")).map_err(anyhow::Error::msg)?;
        let mut esp = HashMap::new();
        for k in ["tts", "ref_text", "ref_audio", "text", "audio"] {
            let id = tok.token_to_id(&format!("<|{k}|>")).with_context(|| format!("falta <|{k}|>"))?;
            esp.insert(k, id);
        }
        // todas las filas empiezan libres (terminadas)
        for f in 0..bmax {
            rap.terminar_fila(f)?;
        }
        Ok(Self { gpu, m, rap, codec, tok, esp, voces: Default::default(), prefijos: Default::default() })
    }

    fn tokens(&self, t: &str) -> Result<Vec<i64>> {
        let e = self.tok.encode(t, false).map_err(anyhow::Error::msg)?;
        Ok(e.get_ids().iter().map(|&i| i as i64).collect())
    }

    /// Códigos de la voz: de la memoria, del disco o (la primera vez) del codificador en PyTorch.
    fn voz(&self, wav: &[u8]) -> Result<Vec<[u32; CB]>> {
        let h = hash(wav, "");
        if let Some(v) = self.voces.borrow().get(&h) {
            return Ok(v.clone());
        }
        let dir = PathBuf::from(std::env::var("HOME")?).join(".cache/motor-tts/voces");
        std::fs::create_dir_all(&dir)?;
        let archivo = dir.join(format!("{h:016x}.safetensors"));
        if !archivo.exists() {
            let tmp = dir.join(format!("{h:016x}.wav"));
            std::fs::write(&tmp, wav)?;
            let py = std::env::var("TTS_PYTHON").unwrap_or_else(|_| PYTHON.into());
            let script = std::env::var("TTS_CODIFICAR").unwrap_or_else(|_| CODIFICAR.into());
            let o = std::process::Command::new(py)
                .args([&script, &*tmp.to_string_lossy(), &*archivo.to_string_lossy()])
                .output()
                .context("codificar la voz")?;
            let _ = std::fs::remove_file(&tmp);
            if !o.status.success() {
                let e = String::from_utf8_lossy(&o.stderr);
                bail!("codificar la voz: {}", &e[e.len().saturating_sub(400)..]);
            }
        }
        let t: HashMap<String, Tensor> = candle_core::safetensors::load(&archivo, &Device::Cpu)?;
        let v: Vec<Vec<i64>> = t["codigos"].to_vec2()?;
        let v: Vec<[u32; CB]> = v.iter().map(|f| std::array::from_fn(|k| f[k] as u32)).collect();
        let mut c = self.voces.borrow_mut();
        if c.len() >= 32 {
            c.clear();
        }
        c.insert(h, v.clone());
        Ok(v)
    }

    /// K/V del prefijo de la voz (todo lo que va antes de <|text|>), guardada por voz.
    fn prefijo(&self, p: &Pedido) -> Result<KV> {
        let clave = match &p.voz_wav {
            Some(w) => hash(w, p.voz_texto.trim()),
            None => 0,
        };
        let hallado = self.prefijos.borrow().iter().position(|(k, _)| *k == clave);
        if let Some(i) = hallado {
            let mut c = self.prefijos.borrow_mut();
            let e = c.remove(i).unwrap();
            let kv = e.1.clone();
            c.push_back(e);
            return Ok(kv);
        }
        let mut ids = vec![self.esp["tts"] as i64];
        let voz = match &p.voz_wav {
            Some(w) => {
                let v = modelo::retardar(&self.voz(w)?);
                if !p.voz_texto.trim().is_empty() {
                    ids.push(self.esp["ref_text"] as i64);
                    ids.extend(self.tokens(p.voz_texto.trim())?);
                }
                ids.push(self.esp["ref_audio"] as i64);
                ids.extend(std::iter::repeat_n(PLACEHOLDER, v.len()));
                v
            }
            None => vec![],
        };
        let voz_t = if voz.is_empty() {
            Tensor::zeros((0, CB), DType::U32, &Device::Cpu)?
        } else {
            Tensor::from_vec(voz.iter().flatten().copied().collect::<Vec<u32>>(), (voz.len(), CB), &self.gpu)?
        };
        let x = self.m.incrustar(&ids, &voz_t)?;
        let (_, kv) = self.m.prefill(&x)?;
        let kv: KV = Rc::new(kv);
        let mut c = self.prefijos.borrow_mut();
        if c.len() >= PREFIJOS {
            c.pop_front();
        }
        c.push_back((clave, kv.clone()));
        Ok(kv)
    }

    /// Pone un pedido en la fila `fila`: prefijo de la voz (guardado) + prefill de su texto + primera muestra.
    fn admitir(&self, fila: usize, t: &Trabajo) -> Result<Puesto> {
        let t0 = Instant::now();
        let p = &t.pedido;
        let pre = self.prefijo(p)?;
        let mut ids = vec![self.esp["text"] as i64];
        ids.extend(self.tokens(p.texto.trim())?);
        ids.push(self.esp["audio"] as i64);
        let p0 = pre[0].0.dim(2)?;
        let total = p0 + ids.len();
        if total + 16 > MAX_POS {
            bail!("el prompt ({total} posiciones) no cabe");
        }
        let x = self.m.incrustar(&ids, &Tensor::zeros((0, CB), DType::U32, &Device::Cpu)?)?;
        let (h, kv) = self.m.prefill_con(&x, Some(&pre))?;
        let lo: Vec<f32> = self.m.logits_audio(&h.narrow(1, ids.len() - 1, 1)?.squeeze(0)?)?.flatten_all()?.to_vec1()?;
        self.rap.cargar_kv(&pre, fila, 0)?;
        self.rap.cargar_kv(&kv, fila, p0)?;
        self.rap.reiniciar_fila(fila, p.perillas)?;
        self.rap.htod(self.rap.buf.logits + (fila * AUDIO_LOGITS * 4) as u64, &lo)?;
        // primera muestra (de los logits del prefill); va en la posición `total`
        self.rap.fijar(self.rap.buf.pos, fila, total as u32)?;
        self.rap.muestrear_filas(fila, 1)?;
        self.rap.fijar(self.rap.buf.pos, fila, total as u32)?;
        let c = Cuenta {
            prompt: total,
            nuevo: ids.len(),
            ms_espera: (t0 - t.llegada).as_secs_f64() * 1e3,
            ms_prefill: t0.elapsed().as_secs_f64() * 1e3,
            ..Default::default()
        };
        Ok(Puesto {
            tx: t.tx.clone(),
            pedazos: t.pedazos,
            max_pasos: p.max_pasos.min(MAX_GEN).min(MAX_POS - total - 2),
            leidas: 0,
            filas: vec![],
            emitidos: 0,
            n_pedazos: 0,
            llegada: t.llegada,
            c,
        })
    }

    /// Mira la fila tras un paso: lee lo nuevo y, si terminó, la cierra. Devuelve (terminó, cuadros sin retardo)
    /// cuando hay algo que decodificar (streaming, o el final).
    fn mirar_fila(&self, fila: usize, q: &mut Puesto, est: &[u32]) -> Result<(bool, Option<Vec<[u32; CB]>>)> {
        let e = &est[fila * 4..fila * 4 + 4];
        let n = e[3] as usize;
        let mut hecho = e[2] != 0;
        if !hecho && n >= q.max_pasos {
            self.rap.terminar_fila(fila)?;
            hecho = true;
        }
        // en streaming solo hace falta mirar cuando ya hay un pedazo entero nuevo (o al final)
        // (n cuadros con retardo = n - 7 sin retardo; el pedazo necesita `tam` + ADELANTE)
        let tam = PEDAZOS[q.n_pedazos.min(PEDAZOS.len() - 1)];
        if !hecho && (!q.pedazos || n < q.emitidos + tam + ADELANTE + CB - 1) {
            return Ok((false, None));
        }
        q.filas.extend(self.rap.leer_salida(fila, q.leidas, n)?);
        q.leidas = n;
        let mut d = q.filas.clone();
        if hecho && (e[2] == 0 || n >= q.max_pasos || e[1] as i32 > 0) {
            d.extend(std::iter::repeat_n([modelo::EOC; CB], CB - 1)); // cortado sin cerrar: se cierra con EOC
        }
        Ok((hecho, Some(modelo::desretardar(&d))))
    }

    /// Tras un paso: lee todas las filas, decodifica en UN lote del códec los pedazos listos de todas las voces y los
    /// entrega; cierra las que terminaron.
    fn entregar(&self, puestos: &mut [Option<Puesto>], b: usize, est: &[u32], activos: usize) {
        let mut vistas: Vec<(usize, bool, Vec<[u32; CB]>)> = Vec::new();
        let mut fallos: Vec<(usize, anyhow::Error)> = Vec::new();
        for f in 0..b {
            let Some(q) = puestos[f].as_mut() else { continue };
            q.c.lote_max = q.c.lote_max.max(activos);
            match self.mirar_fila(f, q, est) {
                Ok((h, Some(c))) => vistas.push((f, h, c)),
                Ok((_, None)) => {}
                Err(e) => fallos.push((f, e)),
            }
        }
        // pedazos de streaming de todas las voces: un solo lote del códec
        let mut piezas: Vec<Pieza> = Vec::new();
        for (f, hecho, cuadros) in &vistas {
            let q = puestos[*f].as_mut().unwrap();
            if !q.pedazos {
                continue;
            }
            let listos = if *hecho { cuadros.len() } else { cuadros.len().saturating_sub(ADELANTE) };
            loop {
                let tam = PEDAZOS[q.n_pedazos.min(PEDAZOS.len() - 1)];
                let e = q.emitidos;
                if e >= listos || (!*hecho && listos - e < tam) {
                    break;
                }
                let fin = (e + tam).min(listos);
                let (a, z) = (e.saturating_sub(ATRAS), (fin + ADELANTE).min(cuadros.len()));
                piezas.push(Pieza { tx: q.tx.clone(), ventana: cuadros[a..z].to_vec(), ini: e - a, fin: fin - a,
                                    primera: e == 0, llegada: q.llegada });
                q.emitidos = fin;
                q.n_pedazos += 1;
            }
        }
        if !piezas.is_empty() {
            self.codec.atender(Encargo::Pedazos(piezas));
        }
        for (f, hecho, cuadros) in vistas {
            if !hecho || puestos[f].is_none() || fallos.iter().any(|(g, _)| *g == f) {
                continue;
            }
            let mut q = puestos[f].take().unwrap();
            q.c.pasos = q.filas.len();
            q.c.segundos = (cuadros.len() * MUESTRAS_CUADRO) as f64 / 24000.0;
            let e = if q.pedazos {
                Encargo::Fin { tx: q.tx, llegada: q.llegada, c: q.c }
            } else {
                Encargo::Entero { tx: q.tx, cuadros, llegada: q.llegada, c: q.c }
            };
            self.codec.atender(e);
        }
        for (f, e) in fallos {
            let _ = self.rap.terminar_fila(f);
            if let Some(q) = puestos[f].take() {
                let _ = q.tx.send(Evento::Fin(Err(e)));
            }
        }
    }

    /// El bucle del hilo de la GPU: recibe trabajos y los lleva en lotes continuos hasta que se cierre el canal.
    pub fn correr(&self, rx: mpsc::Receiver<Trabajo>) {
        let bmax = self.rap.bmax;
        let mut puestos: Vec<Option<Puesto>> = (0..bmax).map(|_| None).collect();
        let mut espera: VecDeque<Trabajo> = VecDeque::new();
        let perfil = std::env::var("TTS_PERFIL").is_ok();
        let (mut t_adm, mut t_paso, mut t_ent, mut n_pasos) = (0f64, 0f64, 0f64, 0usize);
        loop {
            let activos = puestos.iter().filter(|p| p.is_some()).count();
            if activos == 0 && espera.is_empty() {
                match rx.recv() {
                    Ok(t) => espera.push_back(t),
                    Err(_) => return,
                }
            }
            while let Ok(t) = rx.try_recv() {
                espera.push_back(t);
            }
            let ta = Instant::now();
            // entran los que esperan, mientras haya puesto
            while let Some(libre) = puestos.iter().position(Option::is_none) {
                let Some(t) = espera.pop_front() else { break };
                match self.admitir(libre, &t) {
                    Ok(q) => puestos[libre] = Some(q),
                    Err(e) => {
                        let _ = t.tx.send(Evento::Fin(Err(e)));
                    }
                }
            }
            let Some(ultimo) = puestos.iter().rposition(Option::is_some) else { continue };
            let b = ultimo + 1;
            let activos = puestos.iter().filter(|p| p.is_some()).count();
            let tp = Instant::now();
            t_adm += (tp - ta).as_secs_f64();
            let r = self.rap.paso(b, true).and_then(|_| self.rap.dtoh(self.rap.buf.estado, bmax * 4));
            let te = Instant::now();
            t_paso += (te - tp).as_secs_f64();
            let est = match r {
                Ok(e) => e,
                Err(e) => {
                    // la GPU falló: se avisa a todos y se vacía el lote
                    let msg = format!("{e:#}");
                    for p in puestos.iter_mut() {
                        if let Some(q) = p.take() {
                            let _ = q.tx.send(Evento::Fin(Err(anyhow!("{msg}"))));
                        }
                    }
                    continue;
                }
            };
            self.entregar(&mut puestos, b, &est, activos);
            t_ent += te.elapsed().as_secs_f64();
            n_pasos += 1;
            if perfil && n_pasos % 100 == 0 {
                eprintln!("[perfil] 100 pasos (b={b}): admitir {:.0} ms, paso {:.1} ms/paso, entregar {:.1} ms/paso",
                          t_adm * 1e3, t_paso * 10.0, t_ent * 10.0);
                (t_adm, t_paso, t_ent) = (0.0, 0.0, 0.0);
            }
        }
    }
}
