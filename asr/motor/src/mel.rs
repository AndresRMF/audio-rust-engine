//! Espectrograma log-mel de Cohere Transcribe 2 (igual que `CohereAsrFeatureExtractor` de transformers):
//! preénfasis 0,97 → STFT (n_fft 512, ventana Hann de 400 no periódica centrada, salto 160, relleno de ceros
//! de 256 a cada lado) → potencia → 128 filtros mel Slaney → log(x + 2^-24) → normalización por banda
//! (media y desviación sobre los marcos válidos, varianza con n−1) → los marcos de relleno en cero.
//! Sin dither: el de transformers usa el generador de torch y su efecto (1e-5) no cambia el texto.
//!
//! Versión de CPU, de referencia. La de producción irá a la GPU (la medición dio 230 ms por 5 min en CPU).

use rustfft::{num_complex::Complex32, FftPlanner};

pub const SR: usize = 16_000;
pub const N_FFT: usize = 512;
pub const VENTANA: usize = 400;
pub const SALTO: usize = 160;
pub const N_MEL: usize = 128;
pub const N_FREC: usize = N_FFT / 2 + 1;
const PREENFASIS: f32 = 0.97;
const GUARDA_LOG: f32 = 1.0 / 16_777_216.0; // 2^-24
const EPS: f32 = 1e-5;
// trozos: igual que el extractor (35 s, buscar el corte más silencioso en los últimos 5 s, en ventanas de 0,1 s)
const TROZO: usize = 35 * SR;
const CONTEXTO: usize = 5 * SR;
const VENTANA_ENERGIA: usize = 1_600;

/// Filtros mel Slaney (128 × 257), calculados en f64 y pasados a f32 como `transformers.audio_utils.mel_filter_bank`.
pub fn filtros_mel() -> Vec<f32> {
    fn hz_a_mel(f: f64) -> f64 {
        let (min_log_hz, min_log_mel, paso) = (1000.0, 15.0, 27.0 / 6.4f64.ln());
        if f >= min_log_hz { min_log_mel + (f / min_log_hz).ln() * paso } else { 3.0 * f / 200.0 }
    }
    fn mel_a_hz(m: f64) -> f64 {
        let (min_log_hz, min_log_mel, paso) = (1000.0, 15.0, 6.4f64.ln() / 27.0);
        if m >= min_log_mel { min_log_hz * ((m - min_log_mel) * paso).exp() } else { 200.0 * m / 3.0 }
    }
    let (m0, m1) = (hz_a_mel(0.0), hz_a_mel(SR as f64 / 2.0));
    let f_filtro: Vec<f64> = (0..N_MEL + 2).map(|i| mel_a_hz(m0 + (m1 - m0) * i as f64 / (N_MEL + 1) as f64)).collect();
    let f_fft: Vec<f64> = (0..N_FREC).map(|i| (SR as f64 / 2.0) * i as f64 / (N_FREC - 1) as f64).collect();
    let mut out = vec![0f32; N_MEL * N_FREC];
    for m in 0..N_MEL {
        let enorm = 2.0 / (f_filtro[m + 2] - f_filtro[m]);
        for (k, &f) in f_fft.iter().enumerate() {
            let baja = (f - f_filtro[m]) / (f_filtro[m + 1] - f_filtro[m]);
            let sube = (f_filtro[m + 2] - f) / (f_filtro[m + 2] - f_filtro[m + 1]);
            out[m * N_FREC + k] = (baja.min(sube).max(0.0) * enorm) as f32;
        }
    }
    out
}

/// Ventana Hann de 400 no periódica, centrada dentro de 512 (como hace torch.stft con win_length < n_fft).
fn ventana() -> Vec<f32> {
    let mut w = vec![0f32; N_FFT];
    let izq = (N_FFT - VENTANA) / 2;
    for n in 0..VENTANA {
        let x = 2.0 * std::f64::consts::PI * n as f64 / (VENTANA - 1) as f64;
        w[izq + n] = (0.5 - 0.5 * x.cos()) as f32;
    }
    w
}

/// Corta el audio como el extractor: ≤ 30 s va entero; si no, trozos de 35 s cortados en la ventana de 0,1 s
/// con menos energía de sus últimos 5 s. Devuelve (inicio, fin) en muestras.
pub fn trozos(audio: &[f32]) -> Vec<(usize, usize)> {
    let n = audio.len();
    if n as f64 / SR as f64 <= (TROZO - CONTEXTO) as f64 / SR as f64 {
        return vec![(0, n)];
    }
    if n <= TROZO {
        return vec![(0, n)];
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        if i + TROZO >= n {
            out.push((i, n));
            break;
        }
        let (ini, fin) = ((i + TROZO).saturating_sub(CONTEXTO).max(i), (i + TROZO).min(n));
        let corte = if fin <= ini {
            i + TROZO
        } else {
            let seg = &audio[ini..fin];
            if seg.len() <= VENTANA_ENERGIA {
                (ini + fin) / 2
            } else {
                let (mut mejor, mut donde) = (f32::INFINITY, ini);
                let tope = seg.len() - VENTANA_ENERGIA;
                let mut j = 0;
                while j < tope {
                    let w = &seg[j..j + VENTANA_ENERGIA];
                    let e = (w.iter().map(|x| x * x).sum::<f32>() / VENTANA_ENERGIA as f32).sqrt();
                    if e < mejor {
                        mejor = e;
                        donde = ini + j;
                    }
                    j += VENTANA_ENERGIA;
                }
                donde
            }
        };
        let corte = corte.clamp(i + 1, n);
        out.push((i, corte));
        i = corte;
    }
    out
}

pub struct Mel {
    filtros: Vec<f32>,
    rangos: Vec<(usize, usize)>, // por filtro, las frecuencias distintas de cero (los filtros slaney son angostos)
    ventana: Vec<f32>,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
}

/// Resultado de un lote: `marcos` = largo común (relleno), `validos[i]` = marcos reales del trozo i.
pub struct Caracteristicas {
    pub datos: Vec<f32>, // lote × marcos × 128
    pub lote: usize,
    pub marcos: usize,
    pub validos: Vec<usize>,
}

impl Mel {
    pub fn new() -> Self {
        let filtros = filtros_mel();
        let rangos = (0..N_MEL)
            .map(|m| {
                let f = &filtros[m * N_FREC..(m + 1) * N_FREC];
                let a = f.iter().position(|&v| v != 0.0).unwrap_or(0);
                let b = f.iter().rposition(|&v| v != 0.0).map(|i| i + 1).unwrap_or(a);
                (a, b)
            })
            .collect();
        Self { filtros, rangos, ventana: ventana(), fft: FftPlanner::new().plan_fft_forward(N_FFT) }
    }

    /// Un lote de trozos, rellenos con ceros hasta el más largo (como `pad(padding="longest")`).
    pub fn lote(&self, trozos: &[&[f32]]) -> Caracteristicas {
        let largo = trozos.iter().map(|t| t.len()).max().unwrap_or(0);
        let marcos = 1 + largo / SALTO;
        let mut datos = vec![0f32; trozos.len() * marcos * N_MEL];
        let validos: Vec<usize> = trozos.iter().map(|t| t.len() / SALTO).collect(); // (len + 2·256 − 512) / 160
        // un hilo por trozo (los trozos son independientes)
        std::thread::scope(|sc| {
            for ((t, &v), sal) in trozos.iter().zip(&validos).zip(datos.chunks_mut(marcos * N_MEL)) {
                sc.spawn(move || self.uno(t, largo, marcos, v, sal));
            }
        });
        Caracteristicas { datos, lote: trozos.len(), marcos, validos }
    }

    fn uno(&self, audio: &[f32], largo: usize, marcos: usize, validos: usize, sal: &mut [f32]) {
        // preénfasis sobre la señal rellena hasta `largo`; lo de relleno queda en cero
        let mut x = vec![0f32; largo + N_FFT];
        let izq = N_FFT / 2;
        for i in 0..audio.len() {
            x[izq + i] = if i == 0 { audio[0] } else { audio[i] - PREENFASIS * audio[i - 1] };
        }
        let mut buf = vec![Complex32::new(0.0, 0.0); N_FFT];
        let mut potencia = vec![0f32; N_FREC];
        let mut logmel = vec![0f32; marcos * N_MEL];
        for t in 0..marcos {
            let ini = t * SALTO;
            for k in 0..N_FFT {
                buf[k] = Complex32::new(x[ini + k] * self.ventana[k], 0.0);
            }
            self.fft.process(&mut buf);
            for k in 0..N_FREC {
                potencia[k] = buf[k].norm_sqr();
            }
            for m in 0..N_MEL {
                let (a, b) = self.rangos[m];
                let f = &self.filtros[m * N_FREC + a..m * N_FREC + b];
                let s: f32 = f.iter().zip(&potencia[a..b]).map(|(a, b)| a * b).sum();
                logmel[t * N_MEL + m] = (s + GUARDA_LOG).ln();
            }
        }
        // normalizar cada banda con los marcos válidos; el relleno queda en cero
        for m in 0..N_MEL {
            let n = validos.max(1) as f32;
            let media = (0..validos).map(|t| logmel[t * N_MEL + m]).sum::<f32>() / n;
            let var = (0..validos).map(|t| (logmel[t * N_MEL + m] - media).powi(2)).sum::<f32>() / (n - 1.0).max(1.0);
            let de = var.sqrt() + EPS;
            for t in 0..marcos {
                sal[t * N_MEL + m] = if t < validos { (logmel[t * N_MEL + m] - media) / de } else { 0.0 };
            }
        }
    }
}
