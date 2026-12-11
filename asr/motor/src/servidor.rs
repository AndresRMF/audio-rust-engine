//! Servidor HTTP con el MISMO contrato que `navegador/asr_servidor.py` (:1298), sin dependencias: std + serde_json.
//!
//!   GET  /             → {"ok": true, "modelo": ..., "motor": "rust"}
//!   POST /transcribir  cuerpo = PCM s16le mono 16 kHz (≤ 1 min) → {"texto": ..., "ms": ...}           (órdenes de voz)
//!   POST /archivo      {"audio": ruta, "language": "es"|"", "words": bool} → {"texto", "ms"} o, con words,
//!                      {language, duration, segments: [{start, end, text, words: [{start, end, word}]}], ms}
//!
//! Solo 127.0.0.1 y sin cabecera Origin (un navegador siempre la manda). UN hilo toca la GPU y arma los lotes:
//!   - órdenes de voz: las que estén esperando (mismo idioma, hasta `VOZ_MAX`) van JUNTAS en un lote, con un estado
//!     del decodificador aparte; tienen prioridad y además un turno de archivo las atiende en sus puntos de cesión
//!     (entre tandas de 2 trozos del codificador y cada 4 tokens del decodificador);
//!   - archivos: cada pedido deja todos sus trozos de ≤ 35 s en la cola y el hilo llena lotes de `GRUPO` trozos
//!     tomando uno de cada pedido por turnos (mismo idioma y mismo «words»): varios usuarios comparten el lote y un
//!     archivo corto no espera a que termine uno largo. La memoria no crece con el largo ni con el número de pedidos.
//! Con la cola vacía, `cuMemPoolTrimTo` devuelve la memoria al driver.

use crate::alineacion::Palabra;
use crate::tuberia::{Motor, SR, VOZ_MAX};
use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::Instant;

const MAX_BYTES: usize = SR * 2 * 60;
const GRUPO: usize = 8; // trozos por lote de archivos (un turno tarda ~0,35 s, lo más que espera la voz entre cesiones)
const IDIOMAS: [&str; 14] = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"];
const FIN_FRASE: [char; 4] = ['.', '?', '!', '…'];

struct Voz {
    audio: Arc<Vec<f32>>,
    idioma: Option<String>,
    tx: mpsc::Sender<Result<String>>,
}

type Fila = Result<(String, Vec<Palabra>), String>;

struct Pedido {
    idioma: Option<String>,
    palabras: bool,
    audio: Arc<Vec<f32>>,
    pendientes: VecDeque<(usize, usize, usize)>, // (índice, inicio, fin) en muestras
    tx: mpsc::Sender<(usize, Fila)>,
}

#[derive(Default)]
struct Estado {
    voces: VecDeque<Voz>,
    pedidos: VecDeque<Pedido>,
}

#[derive(Default)]
struct Cola {
    estado: Mutex<Estado>,
    hay: Condvar,
}

impl Cola {
    fn voz(&self, audio: Arc<Vec<f32>>, idioma: Option<String>) -> Result<String> {
        let (tx, rx) = mpsc::channel();
        self.estado.lock().unwrap().voces.push_back(Voz { audio, idioma, tx });
        self.hay.notify_one();
        rx.recv().map_err(|_| anyhow!("el hilo de la GPU murió"))?
    }

    /// Deja los trozos del archivo en la cola y espera cada fila; devuelve (inicio en muestras, texto, palabras) en orden.
    fn archivo(&self, audio: Arc<Vec<f32>>, idioma: Option<String>, palabras: bool) -> Result<Vec<(usize, String, Vec<Palabra>)>> {
        let cortes = Motor::trozos(&audio);
        let n = cortes.len();
        let (tx, rx) = mpsc::channel();
        let pendientes = cortes.iter().enumerate().map(|(i, &(a, b))| (i, a, b)).collect();
        self.estado.lock().unwrap().pedidos.push_back(Pedido { idioma, palabras, audio, pendientes, tx });
        self.hay.notify_one();
        let mut out: Vec<Option<(String, Vec<Palabra>)>> = vec![None; n];
        let mut error = None;
        for _ in 0..n {
            let (i, f) = rx.recv().map_err(|_| anyhow!("el hilo de la GPU murió"))?;
            match f {
                Ok(v) => out[i] = Some(v),
                Err(e) => error = Some(e),
            }
        }
        if let Some(e) = error {
            bail!("{e}");
        }
        Ok(out.into_iter().zip(cortes).map(|(v, (a, _))| {
            let (t, p) = v.unwrap();
            (a, t, p)
        }).collect())
    }

    /// Saca de la cola las voces que van juntas: las del idioma de la primera, hasta `VOZ_MAX`.
    fn tomar_voces(e: &mut Estado) -> Vec<Voz> {
        let Some(idioma) = e.voces.front().map(|v| v.idioma.clone()) else { return vec![] };
        let mut lote = Vec::new();
        let mut resto = VecDeque::new();
        while let Some(v) = e.voces.pop_front() {
            if lote.len() < VOZ_MAX && v.idioma == idioma {
                lote.push(v);
            } else {
                resto.push_back(v);
            }
        }
        e.voces = resto;
        lote
    }

    fn correr_voces(m: &Motor, lote: Vec<Voz>) {
        if std::env::var("LOTES_LOG").is_ok() {
            eprintln!("voz: lote de {}", lote.len());
        }
        let tr: Vec<&[f32]> = lote.iter().map(|v| &v.audio[..]).collect();
        match m.lote(&tr, lote[0].idioma.as_deref(), false) {
            Ok(l) => {
                for (v, t) in lote.iter().zip(l.textos) {
                    let _ = v.tx.send(Ok(t.trim().to_string()));
                }
            }
            Err(e) => {
                let e = format!("{e:#}");
                for v in &lote {
                    let _ = v.tx.send(Err(anyhow!("{e}")));
                }
            }
        }
    }

    /// Desde adentro de un turno de archivo (con la GPU libre): corre ya las órdenes de voz que estén esperando.
    fn urgentes(&self, m: &Motor) {
        loop {
            let lote = Self::tomar_voces(&mut self.estado.lock().unwrap());
            if lote.is_empty() {
                return;
            }
            Self::correr_voces(m, lote);
        }
    }

    /// Un lote de archivos del idioma del pedido que va primero en la rueda: ese pedido siempre lleva un trozo (nadie
    /// se queda sin avanzar) y el resto se llena con los pedidos del mismo idioma a los que les faltan MENOS trozos,
    /// así un archivo corto que llega durante uno largo termina en el siguiente lote. Luego la rueda gira. Si alguna
    /// fila pide palabras, el lote las calcula todas (cuesta ~1 %) y las que no las pidieron no las reciben.
    fn tomar_trozos(e: &mut Estado) -> Vec<(mpsc::Sender<(usize, Fila)>, Arc<Vec<f32>>, usize, usize, usize, bool, Option<String>)> {
        let Some(idioma) = e.pedidos.front().map(|p| p.idioma.clone()) else { return vec![] };
        let mut lote = Vec::new();
        let tomar = |p: &mut Pedido, n: usize, lote: &mut Vec<_>| {
            for _ in 0..n {
                let Some((i, a, b)) = p.pendientes.pop_front() else { break };
                lote.push((p.tx.clone(), p.audio.clone(), i, a, b, p.palabras, p.idioma.clone()));
            }
        };
        tomar(&mut e.pedidos[0], 1, &mut lote);
        let mut orden: Vec<usize> = (0..e.pedidos.len()).filter(|&k| e.pedidos[k].idioma == idioma).collect();
        orden.sort_by_key(|&k| (e.pedidos[k].pendientes.len(), k));
        for k in orden {
            let n = GRUPO - lote.len();
            tomar(&mut e.pedidos[k], n, &mut lote);
        }
        e.pedidos.rotate_left(1);
        e.pedidos.retain(|p| !p.pendientes.is_empty());
        lote
    }

    fn hilo(self: &Arc<Self>, motor: Motor) {
        let mut sucio = false;
        loop {
            let (voces, trozos) = {
                let mut g = self.estado.lock().unwrap();
                if g.voces.is_empty() && g.pedidos.is_empty() && sucio {
                    drop(g);
                    let _ = motor.liberar();
                    sucio = false;
                    continue;
                }
                while g.voces.is_empty() && g.pedidos.is_empty() {
                    g = self.hay.wait(g).unwrap();
                }
                let v = Self::tomar_voces(&mut g);
                let t = if v.is_empty() { Self::tomar_trozos(&mut g) } else { vec![] };
                (v, t)
            };
            sucio = true;
            if !voces.is_empty() {
                Self::correr_voces(&motor, voces);
                continue;
            }
            let palabras = trozos.iter().any(|t| t.5);
            let idioma = trozos[0].6.clone();
            if std::env::var("LOTES_LOG").is_ok() {
                eprintln!("archivos: lote de {} trozos", trozos.len());
            }
            let tr: Vec<&[f32]> = trozos.iter().map(|t| &t.1[t.3..t.4]).collect();
            match motor.lote_con(&tr, idioma.as_deref(), palabras, false, &|| self.urgentes(&motor)) {
                Ok(l) => {
                    let mut pal = l.palabras.into_iter();
                    for (t, texto) in trozos.iter().zip(l.textos) {
                        let p = pal.next().unwrap_or_default();
                        let _ = t.0.send((t.2, Ok((texto, if t.5 { p } else { vec![] }))));
                    }
                }
                Err(e) => {
                    let e = format!("{e:#}");
                    for t in &trozos {
                        let _ = t.0.send((t.2, Err(e.clone())));
                    }
                }
            }
        }
    }
}

fn idioma_de(pedido: Option<&str>) -> Option<String> {
    let i = pedido.unwrap_or("").trim().to_lowercase();
    IDIOMAS.contains(&i.as_str()).then_some(i)
}

/// Agrupa palabras en segmentos como los de Whisper: fin de frase, pausa > 1 s o 40 palabras.
fn segmentos(palabras: &[Value]) -> Vec<Value> {
    let mut segs = Vec::new();
    let mut actual: Vec<Value> = Vec::new();
    for (i, w) in palabras.iter().enumerate() {
        actual.push(w.clone());
        let sig = palabras.get(i + 1);
        let fin_frase = w["word"].as_str().unwrap_or("").trim_end().ends_with(FIN_FRASE);
        let pausa = sig.is_some_and(|s| s["start"].as_f64().unwrap() - w["end"].as_f64().unwrap() > 1.0);
        if sig.is_none() || fin_frase || pausa || actual.len() >= 40 {
            let texto: Vec<&str> = actual.iter().map(|x| x["word"].as_str().unwrap().trim()).collect();
            segs.push(json!({"start": actual[0]["start"], "end": actual.last().unwrap()["end"],
                             "text": texto.join(" "), "words": actual}));
            actual = Vec::new();
        }
    }
    segs
}

fn unir(textos: &[String], idioma: Option<&str>) -> String {
    let t: Vec<&str> = textos.iter().map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    let sep = if crate::tuberia::sin_espacios(idioma, &t.concat()) { "" } else { " " };
    t.join(sep)
}

/// Audio de cualquier largo: sus trozos de ≤ 35 s van a la cola de archivos y comparten lotes con otros pedidos.
fn archivo(cola: &Arc<Cola>, audio: Arc<Vec<f32>>, idioma: Option<String>, palabras: bool) -> Result<Value> {
    let dur = audio.len() as f64 / SR as f64;
    let filas = cola.archivo(audio, idioma.clone(), palabras)?;
    let r2 = |x: f64| (x * 100.0).round() / 100.0;
    let mut textos = Vec::new();
    let mut todas = Vec::new();
    for (ini, texto, ps) in filas {
        let desfase = ini as f64 / SR as f64;
        for p in ps {
            todas.push(json!({"start": r2(p.inicio + desfase), "end": r2(p.fin + desfase), "word": format!(" {}", p.texto)}));
        }
        textos.push(texto);
    }
    let texto = unir(&textos, idioma.as_deref());
    if !palabras {
        return Ok(json!({"texto": texto}));
    }
    Ok(json!({"language": idioma, "duration": (dur * 1000.0).round() / 1000.0, "segments": segmentos(&todas)}))
}

/// Orden de voz: va a la cola de voz (se junta con las que lleguen a la par). Si no cabe en un trozo, va como archivo.
fn corto(cola: &Arc<Cola>, audio: Vec<f32>, idioma: Option<String>) -> Result<String> {
    let audio = Arc::new(audio);
    if Motor::trozos(&audio).len() == 1 {
        return cola.voz(audio, idioma);
    }
    Ok(archivo(cola, audio, idioma, false)?["texto"].as_str().unwrap_or("").to_string())
}

fn leer(ruta: &str) -> Result<Vec<f32>> {
    let o = std::process::Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i", ruta, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"])
        .output()
        .context("ffmpeg")?;
    if !o.status.success() {
        let e = String::from_utf8_lossy(&o.stderr);
        bail!("ffmpeg: {}", &e[e.len().saturating_sub(300)..]);
    }
    Ok(o.stdout.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

fn responder(s: &mut TcpStream, codigo: u16, obj: &Value) {
    let cuerpo = obj.to_string();
    let estado = match codigo {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        _ => "Internal Server Error",
    };
    let _ = write!(s, "HTTP/1.1 {codigo} {estado}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{cuerpo}", cuerpo.len());
}

fn atender(mut s: TcpStream, cola: &Arc<Cola>) -> Result<()> {
    let mut r = BufReader::new(s.try_clone()?);
    let mut linea = String::new();
    r.read_line(&mut linea)?;
    let mut partes = linea.split_whitespace();
    let (metodo, ruta) = (partes.next().unwrap_or("").to_string(), partes.next().unwrap_or("").to_string());
    let (mut largo, mut origen) = (0usize, false);
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        let (k, v) = h.split_once(':').unwrap_or((&h, ""));
        match k.trim().to_ascii_lowercase().as_str() {
            "content-length" => largo = v.trim().parse().unwrap_or(0),
            "origin" => origen = true,
            _ => {}
        }
    }
    if metodo == "GET" {
        responder(&mut s, 200, &json!({"ok": true, "modelo": "cohere-transcribe-2.0-2b", "motor": "rust", "compilado": false}));
        return Ok(());
    }
    if metodo != "POST" || origen || !(ruta == "/transcribir" || ruta == "/archivo") {
        responder(&mut s, 403, &json!({"error": "prohibido"}));
        return Ok(());
    }
    if ruta == "/transcribir" && !(0 < largo && largo <= MAX_BYTES) {
        responder(&mut s, 400, &json!({"error": "audio vacío o demasiado largo"}));
        return Ok(());
    }
    if largo > 1 << 20 && ruta == "/archivo" {
        responder(&mut s, 400, &json!({"error": "pedido demasiado grande"}));
        return Ok(());
    }
    let mut cuerpo = vec![0u8; largo];
    r.read_exact(&mut cuerpo)?;
    let t = Instant::now();
    if ruta == "/transcribir" {
        let audio: Vec<f32> = cuerpo.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect();
        match corto(cola, audio, Some("es".into())) {
            Ok(texto) => responder(&mut s, 200, &json!({"texto": texto, "ms": t.elapsed().as_millis() as u64})),
            Err(e) => responder(&mut s, 500, &json!({"error": format!("{e:#}")})),
        }
        return Ok(());
    }
    let res = (|| -> Result<Result<Value, String>> {
        let job: Value = serde_json::from_slice(if cuerpo.is_empty() { b"{}" } else { &cuerpo })?;
        let pedida = job["audio"].as_str().context("falta audio")?;
        let ruta = std::path::absolute(pedida)?;
        if !ruta.is_file() {
            return Ok(Err(format!("no existe {}", ruta.display())));
        }
        let audio = Arc::new(leer(&ruta.to_string_lossy())?);
        let mut r = archivo(cola, audio, idioma_de(job["language"].as_str()), job["words"].as_bool().unwrap_or(false))?;
        r["ms"] = json!(t.elapsed().as_millis() as u64);
        Ok(Ok(r))
    })();
    match res {
        Ok(Ok(v)) => responder(&mut s, 200, &v),
        Ok(Err(e)) => responder(&mut s, 400, &json!({"error": e})),
        Err(e) => responder(&mut s, 500, &json!({"error": format!("{e:#}")})),
    }
    Ok(())
}

pub fn correr(puerto: u16) -> Result<()> {
    let t0 = Instant::now();
    let cola = Arc::new(Cola::default());
    let (listo_tx, listo_rx) = mpsc::channel::<Result<()>>();
    {
        let cola = cola.clone();
        std::thread::Builder::new().name("gpu".into()).spawn(move || {
            match Motor::cargar(crate::MODELO, crate::DIR_MODELO) {
                Ok(m) => {
                    let _ = listo_tx.send(Ok(()));
                    cola.hilo(m);
                }
                Err(e) => {
                    let _ = listo_tx.send(Err(e));
                }
            }
        })?;
    }
    listo_rx.recv()??;
    // calentar: una orden corta y un archivo con palabras
    let ruido: Vec<f32> = (0..SR * 3).map(|i| ((i as f32 * 0.37).sin()) * 1e-3).collect();
    corto(&cola, ruido.clone(), Some("es".into()))?;
    archivo(&cola, Arc::new(ruido), Some("es".into()), true)?;
    let l = TcpListener::bind(("127.0.0.1", puerto))?;
    println!("cohere-transcribe-2.0-2b (motor Rust) listo en 127.0.0.1:{puerto} ({:.1} s)", t0.elapsed().as_secs_f64());
    for c in l.incoming() {
        let Ok(c) = c else { continue };
        let cola = cola.clone();
        std::thread::spawn(move || {
            let _ = atender(c, &cola);
        });
    }
    Ok(())
}
