# Fase 0: dónde se va el tiempo en Cohere Transcribe 2B (8-dic-2026)

Medido en la GPU 0 (RTX 5000 Ada) con transformers main, bf16, sin compilar salvo donde se indica. Mediana de 3 a 5 repeticiones. Script: `medir.py`; datos: `medicion.json`.

## Modelo
- 2.147 M de parámetros: codificador 1.974 M (92 %), decodificador 151 M.
- Pesos: 4.136 MiB. VRAM pico con una ventana de 5 min (9 trozos): 5.539 MiB.
- Carga de pesos: 1,2 s. El resto del arranque son las importaciones de torch y transformers.

## Por etapa (ms)

| Etapa | Voz 5 s | Voz 30 s | Ventana 5 min (9 trozos) |
|---|---|---|---|
| Espectrograma (CPU, numpy) | 1,6 | 17 | **230** |
| Codificador (reloj) | 56 | 58 | 264 |
| Decodificador: pasos × ms por paso | 18 × 6,8 = 127 | 141 × 7,0 = 1.000 | 169 × 7,4 = 1.252 |
| Alineación por palabra | 3 | 15 | 69 |
| **Total sin compilar** | **189** | **1.128** | **1.604** |
| Total compilado (como producción para voz) | 98 | 260 | — |

Leer el audio de 12 min con ffmpeg: WAV 107 ms; OGG/Opus 526 ms.

## Lo que la GPU de verdad trabaja

| | Reloj | GPU ocupada | Resto (CPU y lanzar kernels) |
|---|---|---|---|
| Codificador, voz 5 s | 56 ms | 18,7 ms | 67 % |
| generate, voz 5 s | 189 ms | 46,5 ms | 75 % |
| generate, ventana 5 min | 1.604 ms | 630 ms | 61 % |

Dentro de la GPU (codificador, ventana de 5 min):

| Tipo de kernel | Parte |
|---|---|
| Multiplicación de matrices (cutlass/cuBLAS) | 61 % |
| Elementales sueltos: silu, potencia de RMSNorm, multiplicar, sumar, RoPE | 28 % |
| Copias | 7 % |
| Convolución | 3 % |
| Atención (memory-efficient de cutlass, no flash) | ~5 % |

## Lecturas
1. **El cuello no es la GPU, es lanzar kernels.**
   - Con voz corta, 3 de cada 4 ms son CPU: Python y cientos de kernels pequeños por capa.
   - Por eso el codificador tarda lo mismo con 5 s que con 30 s de audio (56 contra 58 ms).
   - Producción hoy solo compila el decodificador: el codificador sigue en 56 ms de los 98.
2. **Cada paso del decodificador cuesta 7 ms sin compilar y ~1,4 ms compilado.**
   - El piso teórico es ~0,5 ms: leer 300 MB de pesos por paso a ~576 GB/s.
   - Fundiendo kernels queda margen de ~2×.
   - En archivos (sin compilar hoy) el decodificador es el 78 % del tiempo.
3. **Las matrices ya van bien.** Calculado: unos 94 TFLOPS efectivos en la ventana de 5 min. Un motor propio no las haría más rápidas: cuBLAS es el mismo.
4. **Lo que sí se puede ganar en la GPU es el 28 % de kernels elementales**, fundiéndolos:
   - RMSNorm en un solo kernel;
   - SwiGLU (silu × mul) en uno;
   - suma residual dentro de la salida de la multiplicación;
   - RoPE fundido con Q/K.
   Además: atención flash.
5. **Lo «pequeño» sí importa en archivos.**
   - El espectrograma en CPU cuesta 230 ms por ventana de 5 min, casi lo mismo que todo el codificador en la GPU. En la GPU serían unos pocos ms.
   - Decodificar OGG con ffmpeg: 0,5 s por 12 min.

## Qué esperar del motor en Rust (estimación, no medido)
- **Orden de voz de 5 s:** de 98 ms (producción hoy) a ~25–35 ms.
  - Codificador ~15 ms en la GPU, con CUDA graph.
  - 18 pasos de decodificador a ~0,8 ms.
- **Archivo de 12 min:** de ~5 s a ~1,5 s.
  - Decodificador compilado en lotes.
  - Espectrograma en la GPU.
  - Kernels fundidos.
- **VRAM:** pesos 4,1 GB más activaciones, sin la sobrecarga de torch.

## Prioridades para el motor (por lo que pesa)
1. **Todo en CUDA graphs** (codificador y bucle del decodificador): ataca el 60–75 % de tiempo muerto.
2. **Kernels fundidos** en el codificador: RMSNorm, SwiGLU, residual, RoPE. Es el 28 % de la GPU.
3. **Espectrograma en la GPU** y decodificador de audio propio para WAV/PCM.
4. **Atención flash.**
5. **Alineación en la GPU** (hoy 69 ms por ventana).
