//! Motor propio de Higgs TTS 3 (fase 1: columna + audio + muestreo).
//!
//!   motor-tts verificar DIR_REF        logits del paso rápido (y del prefill) contra PyTorch, con la misma secuencia
//!   motor-tts muestreo DIR_REF         el muestreo en la GPU contra las probabilidades exactas (20 000 tiradas)
//!   motor-tts medir DIR_REF            ms por paso con lotes de 1, 2, 4 y 8 filas, contexto corto y largo
//!   motor-tts generar DIR_REF SALIDA [semilla]   genera con la voz y el texto de la referencia → códigos [T, 8]
//!   motor-tts codec CODIGOS WAV_REF    códec Rust contra PyTorch y streaming por pedazos contra decodificar todo
//!   motor-tts servidor [puerto]        servidor HTTP con la API de tts_server.py + /v1/tts_stream (8793)
//!
//! DIR_REF = lo que deja `referencia/volcar.py` (ref.safetensors: ids, ref, entrada, logits, forzado).

mod codec;
mod modelo;
mod motor;
mod rapido;
mod servidor;
mod wav;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use modelo::{AUDIO_LOGITS, CB, Modelo, VOC_AUDIO};
use rapido::{MAX_GEN, Perillas, Rapido};
use std::collections::HashMap;
use std::time::Instant;

const MODELO: &str = "models/higgs-tts-3-4b/model.safetensors";

struct Ref {
    ids: Vec<i64>,
    voz: Tensor, // [Tr, 8] u32 (con retardo)
    entrada: Vec<[u32; CB]>,
    logits: Vec<Vec<f32>>, // por paso, 8208
    forzado: Vec<Vec<f32>>,
}

fn leer_ref(dir: &str, gpu: &Device) -> Result<Ref> {
    let t: HashMap<String, Tensor> = candle_core::safetensors::load(format!("{dir}/ref.safetensors"), &Device::Cpu).context("ref.safetensors")?;
    let filas = |n: &str| -> Result<Vec<Vec<f32>>> {
        let x = t[n].to_dtype(DType::F32)?;
        let n0 = x.dim(0)?;
        Ok(x.reshape((n0, AUDIO_LOGITS))?.to_vec2()?)
    };
    let entrada: Vec<Vec<i64>> = t["entrada"].to_vec2()?;
    Ok(Ref {
        ids: t["ids"].to_vec1()?,
        voz: t["ref"].to_dtype(DType::U32)?.to_device(gpu)?,
        entrada: entrada.iter().map(|f| std::array::from_fn(|k| f[k] as u32)).collect(),
        logits: filas("logits")?,
        forzado: filas("forzado")?,
    })
}

/// Máximo y media del error absoluto, y en cuántos codebooks coincide el argmax.
fn comparar(a: &[f32], b: &[f32]) -> (f32, f32, usize) {
    let mut mx = 0f32;
    let mut s = 0f32;
    for (x, y) in a.iter().zip(b) {
        let d = (x - y).abs();
        mx = mx.max(d);
        s += d;
    }
    let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::NEG_INFINITY), |m, (i, &x)| if x > m.1 { (i, x) } else { m }).0;
    let ig = (0..CB).filter(|&c| am(&a[c * VOC_AUDIO..(c + 1) * VOC_AUDIO]) == am(&b[c * VOC_AUDIO..(c + 1) * VOC_AUDIO])).count();
    (mx, s / a.len() as f32, ig)
}

/// KL(p‖q) media por codebook entre softmax(a) = p y softmax(b) = q.
fn kl(a: &[f32], b: &[f32]) -> f64 {
    let mut tot = 0.0;
    for c in 0..CB {
        let (x, y) = (&a[c * VOC_AUDIO..(c + 1) * VOC_AUDIO], &b[c * VOC_AUDIO..(c + 1) * VOC_AUDIO]);
        let lse = |v: &[f32]| {
            let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            m + v.iter().map(|&t| (t as f64 - m).exp()).sum::<f64>().ln()
        };
        let (la, lb) = (lse(x), lse(y));
        tot += x.iter().zip(y).map(|(&p, &q)| {
            let lp = p as f64 - la;
            lp.exp() * (lp - (q as f64 - lb))
        }).sum::<f64>();
    }
    tot / CB as f64
}

fn prefill(m: &Modelo, r: &Ref) -> Result<(Vec<f32>, Vec<(Tensor, Tensor)>)> {
    let x = m.incrustar(&r.ids, &r.voz)?;
    let (h, kv) = m.prefill(&x)?;
    let t = h.dim(1)?;
    let lo = m.logits_audio(&h.narrow(1, t - 1, 1)?.squeeze(0)?)?;
    Ok((lo.flatten_all()?.to_vec1()?, kv))
}

fn verificar(m: &Modelo, gpu: &Device, dir: &str) -> Result<()> {
    let r = leer_ref(dir, gpu)?;
    let mut tiempos = Vec::new();
    for _ in 0..3 {
        let t0 = Instant::now();
        let _ = prefill(m, &r)?;
        gpu.synchronize()?;
        tiempos.push(format!("{:.0}", t0.elapsed().as_secs_f64() * 1e3));
    }
    let (lo0, kv) = prefill(m, &r)?;
    println!("prefill de {} posiciones: {} ms (1.º, 2.º, 3.º)", r.ids.len(), tiempos.join(" / "));
    let (mx, me, ig) = comparar(&lo0, &r.logits[0]);
    println!("prefill vs PyTorch: máx {mx:.3}, media {me:.4}, argmax {ig}/8");
    let rap = Rapido::new(m, gpu, 1)?;
    rap.cargar_prefill(&kv, 0)?;
    drop(kv);
    let (mut peor, mut suma, mut ig_t, mut n) = (0f32, 0f32, 0usize, 0usize);
    let (mut peor_pt, mut ig_pt, mut suma_pt, mut kl_n, mut kl_pt, mut n_pt) = (0f32, 0usize, 0f32, 0f64, 0f64, 0usize);
    for (i, cod) in r.entrada.iter().enumerate() {
        rap.htod(rap.buf.codigos, cod)?;
        rap.paso(1, false)?;
        let lo = rap.dtoh_f32(rap.buf.logits, AUDIO_LOGITS)?;
        let mut pos = rap.dtoh(rap.buf.pos, 1)?;
        pos[0] += 1;
        rap.htod(rap.buf.pos, &pos)?;
        let (mx, me, ig) = comparar(&lo, &r.logits[i + 1]);
        peor = peor.max(mx);
        kl_n += kl(&r.logits[i + 1], &lo);
        suma += me;
        ig_t += ig;
        n += 1;
        // cuánto difiere PyTorch consigo mismo (incremental vs una pasada): la vara para medir lo nuestro
        if i + 1 < r.forzado.len() {
            let (mx2, me2, ig2) = comparar(&r.forzado[i + 1], &r.logits[i + 1]);
            peor_pt = peor_pt.max(mx2);
            suma_pt += me2;
            kl_pt += kl(&r.logits[i + 1], &r.forzado[i + 1]);
            n_pt += 1;
            ig_pt += ig2;
        }
    }
    println!("paso rápido vs PyTorch ({n} pasos forzados): máx {peor:.3}, media {:.4}, KL media {:.5}, argmax igual {:.1} %",
             suma / n as f32, kl_n / n as f64, 100.0 * ig_t as f64 / (n * CB) as f64);
    println!("PyTorch consigo mismo (incremental vs una pasada): máx {peor_pt:.3}, media {:.4}, KL media {:.5}, argmax igual {:.1} %",
             suma_pt / n_pt as f32, kl_pt / n_pt as f64, 100.0 * ig_pt as f64 / (n_pt * CB) as f64);
    Ok(())
}

/// Probabilidades exactas de `_sample` (temperatura 1, top-k 50, top-p 0,95) para un codebook.
fn probs_exactas(lo: &[f32], p: Perillas) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..lo.len()).collect();
    idx.sort_by(|&a, &b| lo[b].partial_cmp(&lo[a]).unwrap().then(a.cmp(&b)));
    let k = p.top_k as usize;
    let kth = lo[idx[k - 1]];
    let n = idx.iter().take_while(|&&i| lo[i] >= kth).count();
    let v0 = lo[idx[0]] as f64;
    let e: Vec<f64> = idx[..n].iter().map(|&i| ((lo[i] as f64 - v0) / p.temperatura as f64).exp()).collect();
    let z: f64 = e.iter().sum();
    let mut m = n;
    let mut ac = 0.0;
    for (i, x) in e.iter().enumerate() {
        if i > 0 && ac > p.top_p as f64 {
            m = i;
            break;
        }
        ac += x / z;
    }
    let z2: f64 = e[..m].iter().sum();
    let mut out = vec![0.0; lo.len()];
    for i in 0..m {
        out[idx[i]] = e[i] / z2;
    }
    out
}

fn muestreo(m: &Modelo, gpu: &Device, dir: &str) -> Result<()> {
    let r = leer_ref(dir, gpu)?;
    let rap = Rapido::new(m, gpu, 1)?;
    let p = Perillas::default();
    rap.reiniciar_fila(0, p)?;
    const TIRADAS: usize = 20_000;
    for paso in [10usize, 60, 150] {
        let lo = &r.logits[paso];
        rap.htod(rap.buf.logits, lo)?;
        let mut cuentas = vec![vec![0usize; VOC_AUDIO]; CB];
        for i in 0..TIRADAS {
            rap.htod(rap.buf.paso, &[i as u32])?;
            rap.solo_muestrear(1)?;
            let c = rap.dtoh(rap.buf.codigos, CB)?;
            for k in 0..CB {
                cuentas[k][c[k] as usize] += 1;
            }
        }
        let mut tvs = Vec::new();
        for k in 0..CB {
            let ex = probs_exactas(&lo[k * VOC_AUDIO..(k + 1) * VOC_AUDIO], p);
            let tv: f64 = ex.iter().zip(&cuentas[k]).map(|(e, &c)| (e - c as f64 / TIRADAS as f64).abs()).sum::<f64>() / 2.0;
            let fuera = cuentas[k].iter().zip(&ex).filter(|&(&c, &e)| c > 0 && e == 0.0).count();
            if fuera > 0 {
                bail!("paso {paso}, codebook {k}: salieron {fuera} códigos con probabilidad 0");
            }
            tvs.push(tv);
        }
        println!("paso {paso}: distancia de variación total por codebook {:?} (ruido esperado con {TIRADAS} tiradas ≈ 0,01–0,03)",
                 tvs.iter().map(|x| (x * 1000.0).round() / 1000.0).collect::<Vec<_>>());
    }
    Ok(())
}

fn medir(m: &Modelo, gpu: &Device, dir: &str) -> Result<()> {
    let r = leer_ref(dir, gpu)?;
    let (_, kv) = prefill(m, &r)?;
    let rap = Rapido::new(m, gpu, 8)?;
    for f in 0..8 {
        rap.cargar_prefill(&kv, f)?;
    }
    drop(kv);
    let t_prompt = r.ids.len() as u32;
    for &largo in &[t_prompt, 2500] {
        for b in [1usize, 2, 4, 8] {
            for f in 0..b {
                rap.reiniciar_fila(f, Perillas { semilla: 7 + f as u32, ..Default::default() })?;
            }
            rap.htod(rap.buf.pos, &vec![largo; 8])?;
            rap.htod(rap.buf.codigos, &vec![modelo::BOC; 8 * CB])?;
            rap.paso(b, true)?; // graba
            rap.htod(rap.buf.pos, &vec![largo; 8])?;
            for f in 0..b {
                rap.reiniciar_fila(f, Perillas { semilla: 7 + f as u32, ..Default::default() })?;
            }
            rap.stream.synchronize()?;
            let n = 100;
            let t = Instant::now();
            for _ in 0..n {
                rap.paso(b, true)?;
            }
            rap.stream.synchronize()?;
            let ms = t.elapsed().as_secs_f64() * 1e3 / n as f64;
            println!("contexto {largo:4}, lote {b}: {ms:.2} ms/paso → {:.1}× tiempo real por fila, {:.1}× en total",
                     40.0 / ms, 40.0 * b as f64 / ms);
        }
    }
    Ok(())
}

fn generar(m: &Modelo, gpu: &Device, dir: &str, salida: &str, semilla: u32) -> Result<()> {
    let r = leer_ref(dir, gpu)?;
    let t0 = Instant::now();
    let (lo0, kv) = prefill(m, &r)?;
    let rap = Rapido::new(m, gpu, 1)?;
    rap.cargar_prefill(&kv, 0)?;
    drop(kv);
    rap.reiniciar_fila(0, Perillas { semilla, ..Default::default() })?;
    rap.htod(rap.buf.logits, &lo0)?;
    let t_prompt = r.ids.len() as u32;
    rap.encolar_muestreo(1)?;
    rap.fijar(rap.buf.pos, 0, t_prompt)?; // la primera muestra va en la posición T (avanzar la había corrido)
    let t1 = Instant::now();
    let mut pasos = 1;
    loop {
        rap.paso(1, true)?;
        pasos += 1;
        if pasos % 8 == 0 && rap.dtoh(rap.buf.estado, 4)?[2] != 0 {
            break;
        }
        if pasos > MAX_GEN + 8 {
            break;
        }
    }
    let est = rap.dtoh(rap.buf.estado, 4)?;
    let n = est[3] as usize;
    let s = rap.dtoh(rap.buf.salida, MAX_GEN * CB)?;
    let filas: Vec<[u32; CB]> = (0..n).map(|i| std::array::from_fn(|k| s[i * CB + k])).collect();
    let mut cod = filas.clone();
    if est[2] == 0 || est[1] as i32 > 0 {
        cod.extend(std::iter::repeat_n([modelo::EOC; CB], CB - 1));
    }
    let cod = modelo::desretardar(&cod);
    let ms = t1.elapsed().as_secs_f64() * 1e3;
    let plano: Vec<i64> = cod.iter().flat_map(|f| f.iter().map(|&x| x as i64)).collect();
    let tt = Tensor::from_vec(plano, (cod.len(), CB), &Device::Cpu)?;
    candle_core::safetensors::save(&HashMap::from([("codigos".to_string(), tt)]), salida)?;
    println!("{n} pasos en {ms:.0} ms ({:.2} ms/paso), {:.2} s de audio, total con prefill {:.0} ms",
             ms / n as f64, cod.len() as f64 * 0.04, t0.elapsed().as_secs_f64() * 1e3);
    Ok(())
}

fn leer_codigos(ruta: &str) -> Result<Vec<[u32; CB]>> {
    let t: HashMap<String, Tensor> = candle_core::safetensors::load(ruta, &Device::Cpu)?;
    let v: Vec<Vec<i64>> = t["codigos"].to_vec2()?;
    Ok(v.iter().map(|f| std::array::from_fn(|k| f[k] as u32)).collect())
}

/// Códec Rust contra el de PyTorch (mismo archivo de códigos) y el streaming por pedazos contra decodificar todo.
fn probar_codec(gpu: &Device, codigos: &str, wav_ref: &str) -> Result<()> {
    let c = codec::Codec::cargar(MODELO, gpu)?;
    let cod = leer_codigos(codigos)?;
    let (r, _) = wav::leer(wav_ref)?;
    let _ = c.decodificar(&cod[..10])?;
    gpu.synchronize()?;
    let t = Instant::now();
    let todo = c.decodificar(&cod)?;
    println!("{} cuadros → {:.2} s en {:.1} ms; contra PyTorch: SNR {:.1} dB (el wav de PyTorch está en 16 bits: techo ~90 dB)",
             cod.len(), todo.len() as f64 / 24000.0, t.elapsed().as_secs_f64() * 1e3, codec::snr(&r, &todo));
    // (primer pedazo, pedazos siguientes, atrás, adelante): SNR contra decodificar todo y costo por segundo de audio
    for (p0, p, atras, adelante) in [(6, 6, 16, 8), (6, 6, 8, 8), (6, 6, 4, 8), (6, 12, 8, 8), (6, 24, 8, 8), (6, 24, 4, 8),
                                     (6, 24, 8, 6), (6, 48, 8, 8), (4, 24, 8, 8)] {
        let (mut onda, mut ms) = (Vec::new(), 0f64);
        let mut ini = 0;
        while ini < cod.len() {
            let fin = (ini + if ini == 0 { p0 } else { p }).min(cod.len());
            let t = Instant::now();
            onda.extend(c.pedazo(&cod, ini, fin, atras, adelante)?);
            ms += t.elapsed().as_secs_f64() * 1e3;
            ini = fin;
        }
        println!("pedazos {p0:2} y luego {p:2}, {atras:2} atrás, {adelante:2} adelante: SNR {:5.1} dB, {:5.1} ms por segundo de audio",
                 codec::snr(&todo, &onda), ms / (cod.len() as f64 * 0.04));
    }
    wav::escribir(&format!("{codigos}.rust.wav"), &todo, 24000)?;
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("servidor") {
        return servidor::correr(a.get(2).and_then(|p| p.parse().ok()).unwrap_or(8793));
    }
    let gpu = Device::new_cuda(0)?;
    let t = Instant::now();
    let m = Modelo::cargar(MODELO, &gpu)?;
    gpu.synchronize()?;
    eprintln!("modelo cargado en {:.1} s", t.elapsed().as_secs_f64());
    match a.get(1).map(String::as_str) {
        Some("verificar") => verificar(&m, &gpu, &a[2]),
        Some("muestreo") => muestreo(&m, &gpu, &a[2]),
        Some("medir") => medir(&m, &gpu, &a[2]),
        Some("codec") => probar_codec(&gpu, &a[2], &a[3]),
        Some("perfil-prefill") => {
            let m = modelo::Modelo::cargar(MODELO, &gpu)?;
            let mut linea = String::new();
            for t in [8usize, 16, 25, 48, 100, 250, 480, 900] {
                let x = (Tensor::randn(0f32, 1.0, (1, t, modelo::OCULTO), &gpu)? * 0.05)?.to_dtype(candle_core::DType::BF16)?;
                m.prefill(&x)?;
                gpu.synchronize()?;
                let t0 = Instant::now();
                for _ in 0..5 {
                    m.prefill(&x)?;
                }
                gpu.synchronize()?;
                linea += &format!("T={t}: {:.1} ms  ", t0.elapsed().as_secs_f64() * 200.0);
            }
            println!("{linea}");
            Ok(())
        }
        Some("perfil-codec") => {
            let c = codec::Codec::cargar(MODELO, &gpu)?;
            if a.get(2).map(String::as_str) == Some("detalle") {
                for (b, t) in [(1, 14), (1, 40), (8, 40)] {
                    c.perfil(b, t, 10)?;
                }
            }
            // núcleo propio contra candle: códigos al azar (fijos), varias formas
            let mut x: u64 = 0x9e3779b97f4a7c15;
            let mut azar = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x % 1024) as u32 };
            for (b, t) in [(1usize, 8usize), (1, 14), (1, 40), (3, 22), (8, 40), (1, 200)] {
                let cods: Vec<Vec<[u32; 8]>> = (0..b).map(|_| (0..t).map(|_| std::array::from_fn(|_| azar())).collect()).collect();
                let lote: Vec<&[[u32; 8]]> = cods.iter().map(|v| v.as_slice()).collect();
                let r = c.decodificar_lote_candle(&lote)?;
                let o = c.decodificar_lote(&lote)?;
                let snr = r.iter().zip(&o).map(|(a, b)| codec::snr(a, b)).fold(f64::INFINITY, f64::min);
                let medir = |f: &dyn Fn() -> Result<Vec<Vec<f32>>>| -> Result<f64> {
                    f()?;
                    let t0 = Instant::now();
                    for _ in 0..10 { f()?; }
                    Ok(t0.elapsed().as_secs_f64() * 100.0)
                };
                let tc = medir(&|| c.decodificar_lote_candle(&lote))?;
                let tp = medir(&|| c.decodificar_lote(&lote))?;
                let tq = medir(&|| { let t = c.cuantizador(&lote)?; let _ = t.sum_all()?.to_scalar::<f32>()?; Ok(vec![]) })?;
                println!("   (cuantizador solo: {tq:.2} ms)");
                println!("B={b} T={t:3}: candle {tc:6.1} ms, propio {tp:6.2} ms (×{:.1}); SNR propio vs candle {snr:.1} dB", tc / tp);
            }
            Ok(())
        }
        Some("generar") => generar(&m, &gpu, &a[2], &a[3], a.get(4).and_then(|s| s.parse().ok()).unwrap_or(1234)),
        _ => bail!("uso: motor-tts verificar|muestreo|medir|generar DIR_REF [SALIDA] [semilla]"),
    }
}
