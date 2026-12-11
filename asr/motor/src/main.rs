//! Motor propio de Cohere Transcribe 2B (bf16) en Rust + candle. Por ahora: espectrograma verificado contra la
//! referencia de transformers (`../referencia/*.safetensors`) y una prueba de humo de CUDA.
//!
//!   cargo run --release -- verificar-mel ../referencia
//!   cargo run --release -- cuda

mod alineacion;
mod codificador;
mod decodificador;
mod mel;
mod rapido;
mod cod_rapido;
mod servidor;
mod texto;
mod tuberia;

use anyhow::{Context, Result, bail};
use candle_core::{D, DType, Device, Tensor};
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("verificar-mel") => verificar_mel(args.get(2).map(String::as_str).unwrap_or("../referencia")),
        Some("cuda") => humo_cuda(),
        Some("verificar-codificador") => verificar_codificador(args.get(2).map(String::as_str).unwrap_or("../referencia")),
        Some("verificar-alineacion") => verificar_alineacion(args.get(2).map(String::as_str).unwrap_or("../referencia")),
        Some("servidor") => servidor::correr(args.get(2).and_then(|p| p.parse().ok()).unwrap_or(1298)),
        Some("medir-decodificador") => medir_decodificador(args.get(2).map(String::as_str).unwrap_or("../referencia")),
        Some("medir-codificador") => medir_codificador(&args[2..]),
        Some("medir-borrador") => medir_borrador(&args[2..]),
        Some("volcar-ctc") => volcar_ctc(&args[2], &args[3..]),
        Some("transcribir") => transcribir(&args[2..]),
        Some("verificar-decodificador") => verificar_decodificador(args.get(2).map(String::as_str).unwrap_or("../referencia")),
        _ => bail!("uso: motor verificar-mel <dir> | verificar-codificador <dir> | verificar-decodificador <dir> | cuda"),
    }
}

fn verificar_mel(dir: &str) -> Result<()> {
    let cpu = Device::Cpu;
    // 1) los filtros calculados aquí contra los de transformers
    let c = candle_core::safetensors::load(format!("{dir}/constantes.safetensors"), &cpu)?;
    let ref_f: Vec<f32> = c["mel_filters"].flatten_all()?.to_vec1()?;
    let mios = mel::filtros_mel();
    let dif = ref_f.iter().zip(&mios).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    println!("filtros mel 128×257: diferencia máxima {dif:.3e}");

    let m = mel::Mel::new();
    for caso in ["voz_5s", "voz_30s", "largo_70s"] {
        let t = candle_core::safetensors::load(format!("{dir}/{caso}.safetensors"), &cpu).context(caso)?;
        let audio: Vec<f32> = t["audio"].to_vec1()?;
        let refe = &t["input_features"]; // lote × marcos × 128
        let (rb, rm, _) = refe.dims3()?;
        let mascara: Vec<Vec<i64>> = t["attention_mask"].to_vec2()?;
        let cortes = mel::trozos(&audio);
        let trozos: Vec<&[f32]> = cortes.iter().map(|&(a, b)| &audio[a..b]).collect();
        let t0 = Instant::now();
        let car = m.lote(&trozos);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if car.lote != rb || car.marcos != rm {
            bail!("{caso}: forma {}×{} contra la referencia {rb}×{rm}", car.lote, car.marcos);
        }
        let validos_ref: Vec<usize> = mascara.iter().map(|f| f.iter().filter(|&&x| x != 0).count()).collect();
        let r: Vec<f32> = refe.flatten_all()?.to_vec1()?;
        let (mut maxd, mut suma, mut n) = (0f32, 0f64, 0usize);
        for (a, b) in r.iter().zip(&car.datos) {
            let d = (a - b).abs();
            maxd = maxd.max(d);
            suma += d as f64;
            n += 1;
        }
        println!(
            "{caso}: {} trozo(s) {:?}, marcos {} (válidos {:?} = ref {:?}) | dif. máx {maxd:.2e}, media {:.2e} | {ms:.1} ms CPU",
            car.lote, cortes, car.marcos, car.validos, validos_ref, suma / n as f64
        );
    }
    Ok(())
}

fn humo_cuda() -> Result<()> {
    let gpu = Device::new_cuda(0)?;
    let a = Tensor::randn(0f32, 1.0, (1024, 1280), &gpu)?.to_dtype(DType::BF16)?;
    let b = Tensor::randn(0f32, 1.0, (1280, 3840), &gpu)?.to_dtype(DType::BF16)?;
    let _ = a.matmul(&b)?; // calentar cuBLAS
    gpu.synchronize()?;
    let t0 = Instant::now();
    let n = 50;
    for _ in 0..n {
        let _ = a.matmul(&b)?;
    }
    gpu.synchronize()?;
    let s = t0.elapsed().as_secs_f64() / n as f64;
    let tflops = 2.0 * 1024.0 * 1280.0 * 3840.0 / s / 1e12;
    println!("CUDA ok: matmul bf16 1024×1280 · 1280×3840 en {:.3} ms ({tflops:.1} TFLOPS)", s * 1e3);
    Ok(())
}

pub const MODELO: &str = "models/cohere-transcribe-2b/model.safetensors";

/// Compara solo los marcos válidos: error relativo ‖a−b‖/‖b‖ y el coseno mínimo por marco.
fn comparar(mio: &Tensor, refe: &Tensor, largos: &[usize]) -> Result<(f64, f64)> {
    let (mut num, mut den, mut cos_min) = (0f64, 0f64, 1f64);
    for (b, &l) in largos.iter().enumerate() {
        let a: Vec<Vec<f32>> = mio.get(b)?.narrow(0, 0, l)?.to_dtype(DType::F32)?.to_vec2()?;
        let r: Vec<Vec<f32>> = refe.get(b)?.narrow(0, 0, l)?.to_vec2()?;
        for (fa, fr) in a.iter().zip(&r) {
            let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
            for (x, y) in fa.iter().zip(fr) {
                let (x, y) = (*x as f64, *y as f64);
                num += (x - y).powi(2);
                den += y * y;
                ab += x * y;
                aa += x * x;
                bb += y * y;
            }
            let c = ab / (aa.sqrt() * bb.sqrt() + 1e-30);
            if c < 0.99 && std::env::var("DETALLE").is_ok() {
                let medio: f64 = (fr.iter().map(|y| (*y as f64).powi(2)).sum::<f64>() / fr.len() as f64).sqrt();
                let (imax, vmax) = fr.iter().enumerate().fold((0, 0f32), |m, (i, v)| if v.abs() > m.1 { (i, v.abs()) } else { m });
                eprintln!("    lote {b} marco {} coseno {c:.3}: norma rms ref {medio:.3}, mía {:.3}, máx ref {vmax:.1} en canal {imax}",
                          a.iter().position(|f| std::ptr::eq(f, fa)).unwrap_or(0),
                          (fa.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / fa.len() as f64).sqrt());
            }
            cos_min = cos_min.min(c);
        }
    }
    Ok(((num / den).sqrt(), cos_min))
}

fn verificar_codificador(dir: &str) -> Result<()> {
    let gpu = Device::new_cuda(0)?;
    let t0 = Instant::now();
    let vb = unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[MODELO], DType::BF16, &gpu)? };
    let cod = codificador::Codificador::new(vb)?;
    gpu.synchronize()?;
    println!("codificador cargado en {:.2} s", t0.elapsed().as_secs_f64());
    let guardar = [0usize, 1, 2, 8, 23, 24, 35, 47];
    for caso in ["voz_5s", "voz_30s", "largo_70s"] {
        let t = candle_core::safetensors::load(format!("{dir}/{caso}.safetensors"), &Device::Cpu).context(caso)?;
        let x = t["input_features"].to_device(&gpu)?.to_dtype(DType::BF16)?;
        let mascara: Vec<Vec<i64>> = t["attention_mask"].to_vec2()?;
        let validos: Vec<usize> = mascara.iter().map(|f| f.iter().filter(|&&v| v != 0).count()).collect();
        let s = cod.forward(&x, &validos, &guardar)?; // calentar
        gpu.synchronize()?;
        let t1 = Instant::now();
        let s2 = cod.forward(&x, &validos, &[])?;
        gpu.synchronize()?;
        let ms = t1.elapsed().as_secs_f64() * 1e3;
        let _ = s2;
        let mut linea = format!("{caso} ({} trozos, {} marcos → {:?}): {ms:.1} ms |", validos.len(), x.dim(1)?, s.largos);
        let (e, c) = comparar(&s.sub, &t["enc.subsampler"], &s.largos)?;
        linea += &format!(" sub {e:.1e}/{c:.4}");
        for (i, h) in &s.capas {
            let (e, c) = comparar(h, &t[&format!("enc.layer{i:02}")], &s.largos)?;
            linea += &format!(" | L{i} {e:.1e}/{c:.4}");
        }
        let (e, c) = comparar(&s.salida, &t["enc.out"], &s.largos)?;
        linea += &format!(" | salida {e:.1e}/{c:.4}");
        println!("{linea}");
        // contra transformers en fp32: ¿quedamos tan cerca de la verdad como transformers en bf16?
        if let Ok(f) = candle_core::safetensors::load(format!("{dir}/{caso}.fp32.safetensors"), &Device::Cpu) {
            let mut l2 = String::from("   contra fp32 —");
            for (nombre, mio, refe) in [("L35", s.capas.iter().find(|c| c.0 == 35).map(|c| &c.1), "enc.layer35"),
                                        ("L47", s.capas.iter().find(|c| c.0 == 47).map(|c| &c.1), "enc.layer47"),
                                        ("salida", Some(&s.salida), "enc.out")] {
                let k = match nombre { "L35" => "fp32.35", "L47" => "fp32.47", _ => "fp32.out" };
                let (e1, c1) = comparar(mio.unwrap(), &f[k], &s.largos)?;
                let (e2, c2) = comparar(&t[refe].to_device(&gpu)?, &f[k], &s.largos)?;
                l2 += &format!(" {nombre}: motor {e1:.1e}/{c1:.3}, transformers-bf16 {e2:.1e}/{c2:.3} |");
            }
            println!("{l2}");
        }
    }
    println!("(error relativo / coseno mínimo por marco, solo marcos válidos)");
    Ok(())
}

fn verificar_decodificador(dir: &str) -> Result<()> {
    let gpu = Device::new_cuda(0)?;
    let vb = unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[MODELO], DType::BF16, &gpu)? };
    let cod = codificador::Codificador::new(vb.clone())?;
    let dec = decodificador::Decodificador::new(vb)?;
    let voc = texto::Vocabulario::cargar(texto::TOKENIZADOR)?;
    let prompt = voc.prompt(Some("es"))?;
    let mut iguales_total = (0usize, 0usize);
    for caso in ["voz_5s", "voz_30s", "largo_70s"] {
        let t = candle_core::safetensors::load(format!("{dir}/{caso}.safetensors"), &Device::Cpu).context(caso)?;
        let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{dir}/{caso}.json"))?)?;
        let x = t["input_features"].to_device(&gpu)?.to_dtype(DType::BF16)?;
        let mascara: Vec<Vec<i64>> = t["attention_mask"].to_vec2()?;
        let validos: Vec<usize> = mascara.iter().map(|f| f.iter().filter(|&&v| v != 0).count()).collect();
        let dip: Vec<Vec<i64>> = t["decoder_input_ids"].to_vec2()?;
        let p_ref: Vec<u32> = dip[0].iter().map(|&v| v as u32).collect();
        if p_ref != prompt {
            bail!("{caso}: prompt distinto: mío {prompt:?}, referencia {p_ref:?}");
        }
        let tok_ref: Vec<Vec<i64>> = t["tokens"].to_vec2()?;
        let n_p = prompt.len();
        // posición del fin en cada fila (la referencia rellena con <pad> tras el fin)
        let fines: Vec<usize> = tok_ref.iter().map(|f| f.iter().skip(n_p).position(|&v| v == 3).map(|i| i + n_p).unwrap_or(f.len() - 1)).collect();

        // 1) proyector, desde la salida del codificador de la referencia (aísla el decodificador)
        let enc_ref = t["enc.out"].to_device(&gpu)?.to_dtype(DType::BF16)?;
        let out_mask: Vec<Vec<i64>> = t["enc.out_mask"].to_vec2()?;
        let largos: Vec<usize> = out_mask.iter().map(|f| f.iter().filter(|&&v| v != 0).count()).collect();
        let (e_p, c_p) = comparar(&dec.proyectar(&enc_ref)?, &t["proyector"], &largos)?;

        // 2) logits con la secuencia de la referencia de una vez (teacher forcing), audio de la referencia
        let seq = t["tokens"].to_dtype(DType::U32)?.to_device(&gpu)?;
        let mut cache = dec.preparar(&enc_ref, &largos)?;
        let lo = dec.paso(&seq, &mut cache, false)?;
        let (e_l, c_l) = comparar(&lo, &t["logits"], &fines)?;
        let am_mio: Vec<Vec<u32>> = lo.argmax(D::Minus1)?.to_vec2()?;
        let am_ref: Vec<Vec<u32>> = t["logits"].argmax(D::Minus1)?.to_vec2()?;
        let (mut ig, mut tot) = (0, 0);
        for (f, &fin) in fines.iter().enumerate() {
            for j in n_p - 1..fin {
                tot += 1;
                ig += (am_mio[f][j] == am_ref[f][j]) as usize;
            }
        }

        // 3) de punta a punta: mi codificador + generación voraz, contra los tokens y el texto de la referencia
        gpu.synchronize()?;
        let t0 = Instant::now();
        let s = cod.forward(&x, &validos, &[])?;
        gpu.synchronize()?;
        let ms_enc = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let generado = dec.generar(&s.salida, &s.largos, &prompt, 448)?;
        gpu.synchronize()?;
        let ms_dec = t1.elapsed().as_secs_f64() * 1e3;
        let rap = rapido::Rapido::new(&dec, &gpu)?;
        let gr = rap.generar(&dec, &s.salida, &s.largos, &prompt, 448, &|| {})?;
        let rap_iguales = gr.iter().enumerate().filter(|(f, g)| {
            let r: Vec<u32> = tok_ref[*f][n_p..=fines[*f]].iter().map(|&v| v as u32).collect();
            **g == r
        }).count();
        println!("   paso rápido: tokens idénticos a la referencia en {rap_iguales}/{} filas", gr.len());
        let mut filas_iguales = 0;
        let mut textos = Vec::new();
        let mut detalle = String::new();
        for (f, g) in generado.iter().enumerate() {
            let r: Vec<u32> = tok_ref[f][n_p..=fines[f]].iter().map(|&v| v as u32).collect();
            if *g == r {
                filas_iguales += 1;
            } else {
                let k = g.iter().zip(&r).position(|(a, b)| a != b).unwrap_or(g.len().min(r.len()));
                detalle += &format!("\n   fila {f}: difiere en el token {k} de {} (mío {:?} vs ref {:?})", r.len(), g.get(k), r.get(k));
            }
            textos.push(voc.decodificar(g));
        }
        iguales_total.0 += filas_iguales;
        iguales_total.1 += generado.len();
        let texto = textos.join(" ");
        let texto_ref = meta["texto"].as_str().unwrap_or_default();
        let n_tok: usize = generado.iter().map(Vec::len).sum();
        println!("{caso}: proyector {e_p:.1e}/{c_p:.4} | logits {e_l:.1e}/{c_l:.4}, argmax igual {ig}/{tot} | tokens voraces iguales {filas_iguales}/{} filas | texto {} | codificador {ms_enc:.0} ms, decodificador {ms_dec:.0} ms ({n_tok} tokens, {:.1} ms/paso){detalle}",
                 generado.len(), if texto == texto_ref { "IGUAL" } else { "DISTINTO" }, ms_dec / generado.iter().map(Vec::len).max().unwrap_or(1) as f64);
        if texto != texto_ref {
            println!("   mío: {texto}\n   ref: {texto_ref}");
        }
    }
    println!("filas con tokens idénticos: {}/{}", iguales_total.0, iguales_total.1);
    Ok(())
}

/// Audio de 16 kHz mono en f32: de un caso de la referencia (`ref:voz_5s`) o de cualquier archivo vía ffmpeg.
fn leer_audio(fuente: &str) -> Result<Vec<f32>> {
    if let Some(caso) = fuente.strip_prefix("ref:") {
        let t = candle_core::safetensors::load(format!("../referencia/{caso}.safetensors"), &Device::Cpu)?;
        return Ok(t["audio"].to_vec1()?);
    }
    let o = std::process::Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i", fuente, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"])
        .output()
        .context("ffmpeg")?;
    if !o.status.success() {
        bail!("ffmpeg: {}", String::from_utf8_lossy(&o.stderr));
    }
    Ok(o.stdout.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

/// De punta a punta con el motor de producción (`tuberia::Motor`): audio → texto (y palabras con PALABRAS=1).
fn transcribir(args: &[String]) -> Result<()> {
    let t0 = Instant::now();
    let m = tuberia::Motor::cargar(MODELO, DIR_MODELO)?;
    m.gpu.synchronize()?;
    eprintln!("cargado en {:.2} s", t0.elapsed().as_secs_f64());
    let idioma = std::env::var("IDIOMA").unwrap_or_else(|_| "es".into());
    let palabras = std::env::var("PALABRAS").is_ok();
    for vuelta in 0..2 {
        for fuente in args {
            let audio = leer_audio(fuente)?;
            let seg = audio.len() as f64 / 16000.0;
            let t = Instant::now();
            let cortes = tuberia::Motor::trozos(&audio);
            let trozos: Vec<&[f32]> = cortes.iter().map(|&(a, b)| &audio[a..b]).collect();
            let l = m.lote(&trozos, Some(&idioma), palabras)?;
            m.gpu.synchronize()?;
            let total = t.elapsed().as_secs_f64() * 1e3;
            if vuelta == 1 {
                eprintln!("{fuente}: {seg:.1} s de audio, {} trozos | total {total:.0} ms (×{:.0} tiempo real){}",
                          trozos.len(), seg * 1e3 / total, if palabras { format!(", {} palabras", l.palabras.iter().map(Vec::len).sum::<usize>()) } else { String::new() });
                println!("{}", l.textos.join(" "));
            }
        }
    }
    Ok(())
}

/// Solo el codificador: voz de 5 s (lote 1) y un archivo en grupos de 8 trozos como el servidor. VUELTAS=n.
fn medir_codificador(args: &[String]) -> Result<()> {
    let m = tuberia::Motor::cargar(MODELO, DIR_MODELO)?;
    let vueltas: usize = std::env::var("VUELTAS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    let fuentes: Vec<String> = if args.is_empty() { vec!["ref:voz_5s".into()] } else { args.to_vec() };
    for fuente in &fuentes {
        let audio = leer_audio(fuente)?;
        let cortes = tuberia::Motor::trozos(&audio);
        let trozos: Vec<&[f32]> = cortes.iter().map(|&(a, b)| &audio[a..b]).collect();
        let grupos: Vec<_> = trozos.chunks(8).map(|g| {
            let car = m.mel.lote(g);
            let x = Tensor::from_vec(car.datos, (car.lote, car.marcos, 128), &m.gpu).unwrap().to_dtype(DType::BF16).unwrap();
            (x, car.validos)
        }).collect();
        let correr = || -> Result<()> {
            for (x, v) in &grupos {
                m.cod.forward(x, v, &[])?;
            }
            Ok(())
        };
        correr()?;
        m.gpu.synchronize()?;
        let t = Instant::now();
        for _ in 0..vueltas {
            correr()?;
        }
        m.gpu.synchronize()?;
        let ms = t.elapsed().as_secs_f64() * 1e3 / vueltas as f64;
        let seg = audio.len() as f64 / 16000.0;
        let forma: Vec<String> = grupos.iter().map(|(x, _)| format!("{:?}", x.dims())).collect();
        println!("{fuente}: {seg:.0} s, {} trozos → codificador {ms:.1} ms | {}", trozos.len(), forma.join(" "));
    }
    Ok(())
}

/// Cuánto acertaría un borrador de decodificación especulativa: el decodificador cortado tras N capas (misma norma
/// y misma cabeza). Con los tokens voraces del modelo completo como verdad, mide α_N = P(argmax_N = token siguiente)
/// con el prefijo correcto (teacher forcing) y la racha esperada de aciertos con k propuestas.
fn medir_borrador(args: &[String]) -> Result<()> {
    let m = tuberia::Motor::cargar(MODELO, DIR_MODELO)?;
    let prompt = m.voc.prompt(Some("es"))?;
    let n_p = prompt.len();
    let capas: Vec<usize> = (1..=7).collect();
    let mut aciertos = vec![0usize; capas.len()];
    let mut total = 0usize;
    // rachas: para cada N, histograma de la longitud de la racha de aciertos desde cada posición (hasta 8)
    let mut rachas = vec![vec![0usize; 9]; capas.len()];
    for fuente in args {
        let audio = leer_audio(fuente)?;
        let cortes = tuberia::Motor::trozos(&audio);
        for grupo in cortes.chunks(8) {
            let tr: Vec<&[f32]> = grupo.iter().map(|&(a, b)| &audio[a..b]).collect();
            let car = m.mel.lote(&tr);
            let x = Tensor::from_vec(car.datos, (car.lote, car.marcos, 128), &m.gpu)?.to_dtype(DType::BF16)?;
            let s = m.cod.forward(&x, &car.validos, &[])?;
            let generados = m.generar(&s.salida, &s.largos, &prompt, false, &|| {})?;
            for (f, g) in generados.iter().enumerate() {
                let mut seq = prompt.clone();
                seq.extend(g);
                let ids = Tensor::from_vec(seq.clone(), (1, seq.len()), &m.gpu)?;
                let mut cache = m.dec.preparar(&s.salida.narrow(0, f, 1)?, &s.largos[f..f + 1])?;
                let sal = m.dec.paso_con(&ids, &mut cache, false, &capas)?;
                let completo: Vec<u32> = sal.last().unwrap().squeeze(0)?.argmax(D::Minus1)?.to_vec1()?;
                // posiciones que predicen un token generado: j = n_p-1 .. len-2 → seq[j+1]
                let objetivo: Vec<u32> = (n_p - 1..seq.len() - 1).map(|j| seq[j + 1]).collect();
                let ok_completo = (n_p - 1..seq.len() - 1).filter(|&j| completo[j] == seq[j + 1]).count();
                if ok_completo != objetivo.len() {
                    eprintln!("aviso: teacher forcing no reproduce la voraz en {}/{}", objetivo.len() - ok_completo, objetivo.len());
                }
                total += objetivo.len();
                for (ci, lo) in sal[..capas.len()].iter().enumerate() {
                    let am: Vec<u32> = lo.squeeze(0)?.argmax(D::Minus1)?.to_vec1()?;
                    let ok: Vec<bool> = (n_p - 1..seq.len() - 1).map(|j| am[j] == seq[j + 1]).collect();
                    aciertos[ci] += ok.iter().filter(|&&o| o).count();
                    for i in 0..ok.len() {
                        let r = ok[i..].iter().take(8).take_while(|&&o| o).count();
                        rachas[ci][r] += 1;
                    }
                }
            }
        }
    }
    println!("{total} tokens");
    for (ci, &n) in capas.iter().enumerate() {
        let a = aciertos[ci] as f64 / total as f64;
        // tokens por pasada de verificación con k propuestas = 1 + E[min(racha, k)]
        let e = |k: usize| 1.0 + (0..=8).map(|r| r.min(k) as f64 * rachas[ci][r] as f64).sum::<f64>() / total as f64;
        // costo relativo por pasada: k pasos del borrador (n/8 de un paso) + 1 verificación (≈ 1 paso)
        let vel = |k: usize| e(k) / (1.0 + k as f64 * n as f64 / 8.0);
        println!("N={n}: α {:.1} % | tokens por pasada k=2 {:.2}, k=4 {:.2}, k=6 {:.2} | aceleración ideal k=2 ×{:.2}, k=4 ×{:.2}, k=6 ×{:.2}",
                 a * 100.0, e(2), e(4), e(6), vel(2), vel(4), vel(6));
    }
    Ok(())
}

/// Por trozo: los tokens voraces del decodificador y la salida voraz de la cabeza CTC (bloque 8, sin repetidos ni
/// blancos), en JSON, para simular borradores fuera.
fn volcar_ctc(salida: &str, args: &[String]) -> Result<()> {
    let m = tuberia::Motor::cargar(MODELO, DIR_MODELO)?;
    let prompt = m.voc.prompt(Some("es"))?;
    let mut filas = Vec::new();
    for fuente in args {
        let audio = leer_audio(fuente)?;
        let cortes = tuberia::Motor::trozos(&audio);
        for grupo in cortes.chunks(8) {
            let tr: Vec<&[f32]> = grupo.iter().map(|&(a, b)| &audio[a..b]).collect();
            let car = m.mel.lote(&tr);
            let x = Tensor::from_vec(car.datos, (car.lote, car.marcos, 128), &m.gpu)?.to_dtype(DType::BF16)?;
            let s = m.cod.forward(&x, &car.validos, &[alineacion::CAPA_CTC])?;
            let generados = m.generar(&s.salida, &s.largos, &prompt, false, &|| {})?;
            let ctc = m.cab.ctc(&s.capas[0].1)?;
            let am: Vec<Vec<u32>> = ctc.argmax(D::Minus1)?.to_vec2()?;
            for (f, g) in generados.iter().enumerate() {
                let mut c = Vec::new();
                let mut prev = u32::MAX;
                for &v in &am[f][..s.largos[f]] {
                    if v != prev {
                        c.push(v);
                    }
                    prev = v;
                }
                filas.push(serde_json::json!({"dec": g, "ctc": c}));
            }
        }
    }
    std::fs::write(salida, serde_json::to_string(&filas)?)?;
    Ok(())
}

pub const DIR_MODELO: &str = "models/cohere-transcribe-2b";

fn comparar_palabras(mias: &[alineacion::Palabra], refe: &serde_json::Value) -> String {
    let r = refe.as_array().cloned().unwrap_or_default();
    let mut texto_igual = mias.len() == r.len();
    let (mut iguales, mut max_d, mut suma) = (0, 0f64, 0f64);
    for (m, x) in mias.iter().zip(&r) {
        texto_igual &= x["text"].as_str() == Some(m.texto.as_str());
        let a = x["timestamp"][0].as_f64().unwrap_or(-1.0);
        let b = x["timestamp"][1].as_f64().unwrap_or(-1.0);
        let d = (m.inicio - a).abs().max((m.fin - b).abs());
        iguales += (d < 1e-6) as usize;
        max_d = max_d.max(d);
        suma += (m.inicio - a).abs() + (m.fin - b).abs();
    }
    format!("{} palabras (ref {}), texto {}, tiempos idénticos {iguales}/{}, dif. máx {:.0} ms, media {:.1} ms",
            mias.len(), r.len(), if texto_igual { "igual" } else { "DISTINTO" }, r.len(), max_d * 1e3, suma / (2.0 * r.len().max(1) as f64) * 1e3)
}

fn verificar_alineacion(dir: &str) -> Result<()> {
    let gpu = Device::new_cuda(0)?;
    let vb = unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[MODELO], DType::BF16, &gpu)? };
    let cod = codificador::Codificador::new(vb.clone())?;
    let vb32 = unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[MODELO], DType::F32, &gpu)? };
    let cab = alineacion::Cabezas::new(vb32)?;
    let txt = alineacion::TextoAlineacion::cargar(DIR_MODELO)?;
    for caso in ["voz_5s", "voz_30s", "largo_70s"] {
        let t = candle_core::safetensors::load(format!("{dir}/{caso}.safetensors"), &Device::Cpu).context(caso)?;
        let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{dir}/{caso}.json"))?)?;
        let textos: Vec<String> = meta["textos_por_trozo"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
        let mel = t["input_features"].to_device(&gpu)?;
        let mascara: Vec<Vec<i64>> = t["attention_mask"].to_vec2()?;
        let validos: Vec<usize> = mascara.iter().map(|f| f.iter().filter(|&&v| v != 0).count()).collect();
        let ctc_ref = t["alineacion.word_timestamp_logits"].to_device(&gpu)?;
        let bordes_ref = t["alineacion.word_boundary_logits"].to_device(&gpu)?;
        let out_mask: Vec<Vec<i64>> = t["enc.out_mask"].to_vec2()?;
        let largos: Vec<usize> = out_mask.iter().map(|f| f.iter().filter(|&&v| v != 0).count()).collect();
        // A) cabezas con las entradas de la referencia
        let ctc_a = cab.ctc(&t["enc.layer08"].to_device(&gpu)?)?;
        let bor_a = cab.bordes(&t["enc.layer24"].to_device(&gpu)?, &mel, &validos)?;
        let (e1, c1) = comparar(&ctc_a, &t["alineacion.word_timestamp_logits"], &largos)?;
        let (e2, _) = comparar(&bor_a, &t["alineacion.word_boundary_logits"], &validos)?;
        println!("{caso}: cabeza CTC {e1:.1e}/{c1:.4} | cabeza de bordes {e2:.1e} (error relativo)");
        // B) el algoritmo con los logits de la referencia: tiene que dar lo mismo que Python
        let (p_ref, err) = tuberia::palabras_lote(&txt, &textos, &ctc_ref, Some(&bordes_ref), &validos, false)?;
        println!("   algoritmo con logits de la referencia: {}{}", comparar_palabras(&p_ref, &meta["palabras"]), if err.is_empty() { String::new() } else { format!(" | {err:?}") });
        // C) todo propio: mi codificador → mis cabezas → algoritmo
        let s = cod.forward(&mel.to_dtype(DType::BF16)?, &validos, &[alineacion::CAPA_CTC, alineacion::CAPA_BORDES])?;
        let h8 = &s.capas.iter().find(|c| c.0 == alineacion::CAPA_CTC).unwrap().1;
        let h24 = &s.capas.iter().find(|c| c.0 == alineacion::CAPA_BORDES).unwrap().1;
        let ctc = cab.ctc(h8)?;
        let bor = cab.bordes(h24, &mel, &validos)?;
        let (p, _) = tuberia::palabras_lote(&txt, &textos, &ctc, Some(&bor), &validos, false)?;
        println!("   todo en Rust: {}", comparar_palabras(&p, &meta["palabras"]));
    }
    Ok(())
}

/// Velocidad del decodificador: voz de 30 s (141 tokens), lote 1 y lote 8, varias vueltas tras calentar.
fn medir_decodificador(dir: &str) -> Result<()> {
    let gpu = Device::new_cuda(0)?;
    let vb = unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[MODELO], DType::BF16, &gpu)? };
    let cod = codificador::Codificador::new(vb.clone())?;
    let dec = decodificador::Decodificador::new(vb)?;
    let voc = texto::Vocabulario::cargar(texto::TOKENIZADOR)?;
    let prompt = voc.prompt(Some("es"))?;
    let t = candle_core::safetensors::load(format!("{dir}/voz_30s.safetensors"), &Device::Cpu)?;
    let x = t["input_features"].to_device(&gpu)?.to_dtype(DType::BF16)?;
    let s = cod.forward(&x, &[3000], &[])?;
    let vueltas: usize = std::env::var("VUELTAS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    let lotes: Vec<usize> = std::env::var("LOTES").map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![1, 8]);
    for lote in lotes {
        let audio = Tensor::cat(&vec![&s.salida; lote], 0)?;
        let largos = vec![s.largos[0]; lote];
        let g = dec.generar(&audio, &largos, &prompt, 448)?; // calentar
        let pasos = g[0].len();
        gpu.synchronize()?;
        let t0 = Instant::now();
        let v_candle = if std::env::var("SOLO_RAPIDO").is_ok() { 1 } else { vueltas };
        for _ in 0..v_candle {
            dec.generar(&audio, &largos, &prompt, 448)?;
        }
        gpu.synchronize()?;
        let ms = t0.elapsed().as_secs_f64() * 1e3 / v_candle as f64;
        println!("candle  lote {lote}: {pasos} pasos en {ms:.1} ms → {:.3} ms por paso | {}", ms / pasos as f64, voc.decodificar(&g[0]).chars().take(50).collect::<String>());
        let r = rapido::Rapido::new(&dec, &gpu)?;
        let g2 = r.generar(&dec, &audio, &largos, &prompt, 448, &|| {})?; // graba el grafo
        gpu.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..vueltas {
            r.generar(&dec, &audio, &largos, &prompt, 448, &|| {})?;
        }
        gpu.synchronize()?;
        let ms2 = t0.elapsed().as_secs_f64() * 1e3 / vueltas as f64;
        let iguales = g.iter().zip(&g2).filter(|(a, b)| a == b).count();
        println!("rápido  lote {lote}: {} pasos en {ms2:.1} ms → {:.3} ms por paso | filas idénticas a candle {iguales}/{lote} | ×{:.1}",
                 g2[0].len(), ms2 / g2[0].len() as f64, ms / ms2);
        if iguales < lote {
            let k = g[0].iter().zip(&g2[0]).position(|(a, b)| a != b);
            println!("   fila 0 difiere en {k:?}: rápido = {}", voc.decodificar(&g2[0]).chars().take(120).collect::<String>());
        }
    }
    Ok(())
}
