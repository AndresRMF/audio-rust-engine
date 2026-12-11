//! Tokens ↔ texto sin librerías: el vocabulario de `tokenizer.json` (BPE con byte-fallback).
//! Decodificar = saltar especiales, «▁» → espacio, `<0xHH>` → byte, unir en UTF-8 y quitar un espacio inicial.
//! El prompt se arma por nombre de token; no hace falta codificar texto libre.

use anyhow::{Context, Result};
use std::collections::{HashMap, HashSet};

pub const TOKENIZADOR: &str = "models/cohere-transcribe-2b/tokenizer.json";

pub struct Vocabulario {
    piezas: Vec<String>,
    especiales: HashSet<u32>,
    ids: HashMap<String, u32>,
}

impl Vocabulario {
    pub fn cargar(ruta: &str) -> Result<Self> {
        let j: serde_json::Value = serde_json::from_slice(&std::fs::read(ruta).context("tokenizer.json")?)?;
        let vocab = j["model"]["vocab"].as_object().context("vocab")?;
        let mut piezas = vec![String::new(); vocab.len()];
        let mut ids = HashMap::new();
        for (p, i) in vocab {
            let i = i.as_u64().context("id")? as usize;
            if i >= piezas.len() {
                piezas.resize(i + 1, String::new());
            }
            piezas[i] = p.clone();
            ids.insert(p.clone(), i as u32);
        }
        let mut especiales = HashSet::new();
        for t in j["added_tokens"].as_array().context("added_tokens")? {
            let i = t["id"].as_u64().context("id")? as u32;
            let c = t["content"].as_str().unwrap_or_default().to_string();
            if i as usize >= piezas.len() {
                piezas.resize(i as usize + 1, String::new());
            }
            piezas[i as usize] = c.clone();
            ids.insert(c, i);
            if t["special"].as_bool().unwrap_or(false) {
                especiales.insert(i);
            }
        }
        Ok(Self { piezas, especiales, ids })
    }

    pub fn id(&self, pieza: &str) -> Result<u32> {
        self.ids.get(pieza).copied().with_context(|| format!("token desconocido {pieza}"))
    }

    /// `▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|verbatim|> <|idioma|>` (con puntuación, literal).
    /// Sin idioma, `<|unklang|>`: el modelo lo detecta (y no dice cuál era).
    pub fn prompt(&self, idioma: Option<&str>) -> Result<Vec<u32>> {
        let lang = match idioma {
            Some(i) => format!("<|{i}|>"),
            None => "<|unklang|>".to_string(),
        };
        ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", &lang]
            .iter()
            .map(|p| self.id(p))
            .collect()
    }

    pub fn decodificar(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &i in ids {
            if self.especiales.contains(&i) {
                continue;
            }
            let p = &self.piezas[i as usize];
            if p.len() == 6 && p.starts_with("<0x") && p.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&p[3..5], 16) {
                    bytes.push(b);
                    continue;
                }
            }
            bytes.extend_from_slice(p.replace('▁', " ").as_bytes());
        }
        let s = String::from_utf8_lossy(&bytes).into_owned();
        s.strip_prefix(' ').map(str::to_string).unwrap_or(s)
    }
}
