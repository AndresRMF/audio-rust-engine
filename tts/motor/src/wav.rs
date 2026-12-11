//! WAV mínimo: leer PCM de 16 bits o float de 32 (mono o se toma el primer canal) y escribir PCM de 16 bits mono.
use anyhow::{Result, bail};

pub fn leer(ruta: &str) -> Result<(Vec<f32>, u32)> {
    let b = std::fs::read(ruta)?;
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        bail!("{ruta}: no es WAV");
    }
    let (mut i, mut fmt, mut sr, mut bits, mut canales) = (12, 0u16, 0u32, 0u16, 1u16);
    while i + 8 <= b.len() {
        let id = &b[i..i + 4];
        let n = u32::from_le_bytes(b[i + 4..i + 8].try_into()?) as usize;
        let d = &b[i + 8..(i + 8 + n).min(b.len())];
        if id == b"fmt " {
            fmt = u16::from_le_bytes(d[0..2].try_into()?);
            canales = u16::from_le_bytes(d[2..4].try_into()?);
            sr = u32::from_le_bytes(d[4..8].try_into()?);
            bits = u16::from_le_bytes(d[14..16].try_into()?);
        } else if id == b"data" {
            let paso = (bits / 8) as usize * canales as usize;
            let v: Vec<f32> = match (fmt, bits) {
                (1, 16) => d.chunks_exact(paso).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect(),
                (3, 32) | (0xFFFE, 32) => d.chunks_exact(paso).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                _ => bail!("{ruta}: formato {fmt}/{bits} bits no soportado"),
            };
            return Ok((v, sr));
        }
        i += 8 + n + (n & 1);
    }
    bail!("{ruta}: sin datos")
}

pub fn pcm16(onda: &[f32]) -> Vec<u8> {
    onda.iter().flat_map(|&x| ((x.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()).collect()
}

pub fn cabecera(sr: u32, bytes: u32) -> Vec<u8> {
    let mut h = Vec::with_capacity(44);
    h.extend(b"RIFF");
    h.extend((36 + bytes).to_le_bytes());
    h.extend(b"WAVEfmt ");
    h.extend(16u32.to_le_bytes());
    h.extend(1u16.to_le_bytes());
    h.extend(1u16.to_le_bytes());
    h.extend(sr.to_le_bytes());
    h.extend((sr * 2).to_le_bytes());
    h.extend(2u16.to_le_bytes());
    h.extend(16u16.to_le_bytes());
    h.extend(b"data");
    h.extend(bytes.to_le_bytes());
    h
}

pub fn escribir(ruta: &str, onda: &[f32], sr: u32) -> Result<()> {
    let d = pcm16(onda);
    let mut o = cabecera(sr, d.len() as u32);
    o.extend(d);
    std::fs::write(ruta, o)?;
    Ok(())
}
