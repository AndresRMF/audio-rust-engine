//! Servidor HTTP con el MISMO contrato que `tts_server.py` de la plataforma (así `voice_engine` lo usa igual), más
//! streaming. Solo std + serde_json; solo 127.0.0.1 y sin cabecera Origin (un navegador siempre la manda).
//!
//!   GET  /v1/health      → {"ok": true, "engine": "higgs-rust"}
//!   POST /v1/tts         {text, references:[{audio: base64 wav, text}], seed, tag, temperature, top_p, top_k,
//!                         max_new_tokens} → audio/wav (mono, 16 bits, 24 kHz)
//!   POST /v1/tts_batch   {items:[{text, references, tag}], seed, …perillas} → {"wavs": [base64 wav, …]}
//!   POST /v1/tts_stream  lo mismo que /v1/tts → audio/wav por pedazos (Transfer-Encoding: chunked): la cabecera WAV
//!                        (largo «desconocido») y luego PCM cada 240 ms de audio, a medida que se genera.
//!
//! UN hilo toca la GPU y lleva los pedidos en LOTES CONTINUOS (`motor::Motor::correr`): uno nuevo entra entre dos
//! pasos al primer puesto libre, sin esperar a que terminen los demás. `TTS_LOTE` = puestos (8 por omisión).

use crate::motor::{Evento, Motor, Pedido, Trabajo};
use crate::rapido::Perillas;
use crate::wav;
use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;
use std::time::Instant;

const SR: u32 = 24_000;
const MAX_CUERPO: usize = 64 << 20;

fn b64_decodificar(s: &str) -> Result<Vec<u8>> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        } as u32)
    };
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut n) = (0u32, 0);
    for &c in s.as_bytes() {
        if c == b'=' || c.is_ascii_whitespace() {
            continue;
        }
        acc = (acc << 6) | val(c).context("base64 inválido")?;
        n += 6;
        if n >= 8 {
            n -= 8;
            out.push((acc >> n) as u8);
            acc &= (1 << n) - 1;
        }
    }
    Ok(out)
}

fn b64_codificar(b: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut o = String::with_capacity(b.len().div_ceil(3) * 4);
    for c in b.chunks(3) {
        let v = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= c.len() {
                o.push(T[(v >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                o.push('=');
            }
        }
    }
    o
}

/// Pedido desde el JSON de la plataforma (`body` = el pedido o un item del lote; `base` = perillas del lote).
fn pedido(body: &Value, base: &Value) -> Result<Pedido> {
    let texto = body["text"].as_str().unwrap_or("").trim().to_string();
    if texto.is_empty() {
        bail!("falta el texto");
    }
    let tag = body["tag"].as_str().unwrap_or("").trim();
    let texto = if !tag.is_empty() && tag.contains(':') && tag.chars().all(|c| c.is_alphanumeric() || c == ':' || c == '_') {
        format!("<|{tag}|>{texto}")
    } else {
        texto
    };
    let r = body["references"].get(0);
    let voz_wav = match r.and_then(|r| r["audio"].as_str()) {
        Some(a) if !a.is_empty() => Some(b64_decodificar(a)?),
        _ => None,
    };
    let voz_texto = r.and_then(|r| r["text"].as_str()).unwrap_or("").to_string();
    let num = |k: &str| body.get(k).filter(|v| !v.is_null()).or_else(|| base.get(k).filter(|v| !v.is_null())).and_then(Value::as_f64);
    let semilla = match num("seed").unwrap_or(0.0) as u64 {
        0 => std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.subsec_nanos() | 1,
        s => s as u32,
    };
    let d = Perillas::default();
    Ok(Pedido {
        texto,
        voz_wav,
        voz_texto,
        perillas: Perillas {
            temperatura: num("temperature").map_or(d.temperatura, |v| v as f32),
            top_p: num("top_p").map_or(d.top_p, |v| v as f32),
            top_k: num("top_k").map_or(d.top_k, |v| v as u32),
            semilla,
        },
        max_pasos: num("max_new_tokens").map_or(2048, |v| v as usize),
    })
}

fn responder(s: &mut TcpStream, codigo: u16, tipo: &str, cuerpo: &[u8]) {
    let estado = match codigo {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        _ => "Internal Server Error",
    };
    let _ = write!(s, "HTTP/1.1 {codigo} {estado}\r\nContent-Type: {tipo}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", cuerpo.len());
    let _ = s.write_all(cuerpo);
}

fn json_err(s: &mut TcpStream, codigo: u16, e: &str) {
    responder(s, codigo, "application/json", json!({"error": e}).to_string().as_bytes());
}

/// Manda un pedido al hilo de la GPU y junta la onda entera.
fn encargar(gpu: &mpsc::Sender<Trabajo>, p: Pedido, pedazos: bool) -> Result<mpsc::Receiver<Evento>> {
    let (tx, rx) = mpsc::channel();
    gpu.send(Trabajo { pedido: p, pedazos, tx, llegada: Instant::now() }).map_err(|_| anyhow!("el hilo de la GPU murió"))?;
    Ok(rx)
}

fn juntar(rx: mpsc::Receiver<Evento>) -> Result<(Vec<f32>, String)> {
    let mut onda = Vec::new();
    loop {
        match rx.recv().map_err(|_| anyhow!("el hilo de la GPU murió"))? {
            Evento::Pedazo(o) => onda.extend(o),
            Evento::Fin(r) => return Ok((onda, r?.to_string())),
        }
    }
}

fn sintetizar(gpu: &mpsc::Sender<Trabajo>, p: Pedido) -> Result<(Vec<f32>, String)> {
    juntar(encargar(gpu, p, false)?)
}

fn atender(mut s: TcpStream, gpu: &mpsc::Sender<Trabajo>) -> Result<()> {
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
    if origen {
        json_err(&mut s, 403, "prohibido");
        return Ok(());
    }
    if metodo == "GET" && ruta == "/v1/health" {
        responder(&mut s, 200, "application/json", br#"{"ok": true, "engine": "higgs-rust"}"#);
        return Ok(());
    }
    if metodo != "POST" || !["/v1/tts", "/v1/tts_batch", "/v1/tts_stream"].contains(&ruta.as_str()) {
        json_err(&mut s, 404, "no existe");
        return Ok(());
    }
    if largo > MAX_CUERPO {
        json_err(&mut s, 400, "pedido demasiado grande");
        return Ok(());
    }
    let mut cuerpo = vec![0u8; largo];
    r.read_exact(&mut cuerpo)?;
    let body: Value = match serde_json::from_slice(if cuerpo.is_empty() { b"{}" } else { &cuerpo }) {
        Ok(v) => v,
        Err(e) => {
            json_err(&mut s, 400, &format!("JSON: {e}"));
            return Ok(());
        }
    };
    let t = Instant::now();
    match ruta.as_str() {
        "/v1/tts" => match pedido(&body, &json!({})).and_then(|p| sintetizar(gpu, p)) {
            Ok((onda, cuenta)) => {
                let mut o = wav::cabecera(SR, (onda.len() * 2) as u32);
                o.extend(wav::pcm16(&onda));
                eprintln!("[tts] {cuenta}");
                responder(&mut s, 200, "audio/wav", &o);
            }
            Err(e) => json_err(&mut s, 500, &format!("{e:#}")),
        },
        "/v1/tts_batch" => {
            let res = (|| -> Result<Value> {
                let items = body["items"].as_array().context("faltan items")?;
                if items.is_empty() {
                    bail!("lote vacío");
                }
                // todos a la cola a la vez: entran juntos al lote
                let rxs = items.iter().map(|it| encargar(gpu, pedido(it, &body)?, false)).collect::<Result<Vec<_>>>()?;
                let mut wavs = Vec::new();
                for rx in rxs {
                    let (onda, _) = juntar(rx)?;
                    let mut o = wav::cabecera(SR, (onda.len() * 2) as u32);
                    o.extend(wav::pcm16(&onda));
                    wavs.push(b64_codificar(&o));
                }
                Ok(json!({"wavs": wavs}))
            })();
            match res {
                Ok(v) => {
                    eprintln!("[tts] lote de {} en {:.1} s", v["wavs"].as_array().map_or(0, Vec::len), t.elapsed().as_secs_f64());
                    responder(&mut s, 200, "application/json", v.to_string().as_bytes());
                }
                Err(e) => json_err(&mut s, 500, &format!("{e:#}")),
            }
        }
        _ => {
            let p = match pedido(&body, &json!({})) {
                Ok(p) => p,
                Err(e) => {
                    json_err(&mut s, 400, &format!("{e:#}"));
                    return Ok(());
                }
            };
            let rx = encargar(gpu, p, true)?;
            write!(s, "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")?;
            let trozo = |s: &mut TcpStream, b: &[u8]| -> std::io::Result<()> {
                write!(s, "{:x}\r\n", b.len())?;
                s.write_all(b)?;
                s.write_all(b"\r\n")?;
                s.flush()
            };
            trozo(&mut s, &wav::cabecera(SR, u32::MAX - 36))?;
            loop {
                match rx.recv() {
                    Ok(Evento::Pedazo(o)) => {
                        if trozo(&mut s, &wav::pcm16(&o)).is_err() {
                            break; // el cliente colgó: el hilo de la GPU termina el pedido y descarta
                        }
                    }
                    Ok(Evento::Fin(r)) => {
                        match r {
                            Ok(c) => eprintln!("[tts stream] {c}"),
                            Err(e) => eprintln!("[tts stream] error: {e:#}"),
                        }
                        break;
                    }
                    Err(_) => break,
                }
            }
            let _ = s.write_all(b"0\r\n\r\n");
        }
    }
    Ok(())
}

pub fn correr(puerto: u16) -> Result<()> {
    let t0 = Instant::now();
    let bmax: usize = std::env::var("TTS_LOTE").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let (tx, rx) = mpsc::channel::<Trabajo>();
    let (listo_tx, listo_rx) = mpsc::channel::<Result<()>>();
    std::thread::Builder::new().name("gpu".into()).spawn(move || {
        let m = match Motor::cargar(bmax) {
            Ok(m) => m,
            Err(e) => {
                let _ = listo_tx.send(Err(e));
                return;
            }
        };
        // calentar: grafo de lote 1, kernels de candle y del códec (sin voz)
        let (wtx, wrx) = mpsc::channel();
        let (etx, erx) = mpsc::channel();
        let calentar = Pedido { texto: "Hola.".into(), voz_wav: None, voz_texto: String::new(),
                                perillas: Perillas::default(), max_pasos: 16 };
        let _ = wtx.send(Trabajo { pedido: calentar, pedazos: true, tx: etx, llegada: Instant::now() });
        drop(wtx);
        m.correr(wrx);
        let r = loop {
            match erx.recv() {
                Ok(Evento::Fin(r)) => break r.map(|_| ()),
                Ok(_) => {}
                Err(_) => break Err(anyhow!("el calentamiento no terminó")),
            }
        };
        let _ = listo_tx.send(r);
        m.correr(rx);
    })?;
    listo_rx.recv()??;
    let l = TcpListener::bind(("127.0.0.1", puerto))?;
    eprintln!("[tts] higgs (motor Rust, lotes de hasta {bmax}) listo en 127.0.0.1:{puerto} ({:.1} s)", t0.elapsed().as_secs_f64());
    for c in l.incoming() {
        let Ok(c) = c else { continue };
        let tx = tx.clone();
        std::thread::spawn(move || {
            if let Err(e) = atender(c, &tx) {
                eprintln!("[tts] conexión: {e:#}");
            }
        });
    }
    Ok(())
}
