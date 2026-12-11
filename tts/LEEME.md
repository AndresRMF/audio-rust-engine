# Motor propio de Higgs TTS 3 (Rust + CUDA)

Plan completo: hoja «Higgs TTS en motor propio: lotes continuos y streaming» (8-dic-2026). Mismo camino que el motor
ASR (`../asr/motor`): candle para cargar y para el prefill, núcleos propios + cuBLAS + grafo CUDA para el paso.

- `motor/` — crate `motor-tts`. `src/modelo.rs` (Qwen3-4B + audio de 8 codebooks en candle, Q/K/V y gate|up ya
  fusionados, una sola copia), `src/rapido.rs` (paso con buffers fijos y grafo por tamaño de lote; posición, azar y
  estado POR FILA en la GPU), `src/nucleos.cu` (embedding de audio, RMSNorm, norma por cabeza + RoPE, atención partida
  GQA, SwiGLU, muestreo temperatura/top-k/top-p con Philox, patrón de retardo y parada).
- `referencia/volcar.py` — corre el Higgs de PyTorch de la plataforma con semilla fija y guarda prompt, códigos y
  logits de cada paso; `referencia/decodificar.py` — códigos → wav con el códec de PyTorch (hasta la fase 2).
- `escuchar/` — tomas para juzgar de oído (nunca con Whisper).

Compilar: `PATH=$HOME/.cargo/bin:/usr/local/cuda-12.8/bin:$PATH CUDA_COMPUTE_CAP=89 cargo build --release` (en `motor/`).
Correr siempre con `~/bin/gpu-reservar manual "…" --gpu 0 --vram 16000 -- ./target/release/motor-tts …`.

## Fase 1 (8-dic-2026): columna + audio + muestreo — HECHA

| Medida (GPU 0) | PyTorch (plataforma) | Motor Rust |
|---|---|---|
| Paso, lote 1, contexto 482 | 23,1 ms | **17,7 ms** (2,3× tiempo real) |
| Lote 8, contexto 482 | — | 19,7 ms/paso → **16× tiempo real en total** |
| Lote 1 / 8, contexto 2500 | — | 19,4 / 25,1 ms |
| Prefill 482 posiciones | ~50 ms (sdpa) | 235 ms (candle, atención ingenua en f32: pendiente) |
| Carga del modelo | 7,5 s | 0,9 s |

- Verificación con la misma secuencia forzada (199 pasos): KL media contra PyTorch **0,013**; PyTorch contra sí mismo
  (incremental vs una pasada) 0,042. Argmax igual 79 % (PyTorch consigo mismo 78 %: los logits de audio tienen muchos
  casi-empates). Prefill: argmax 8/8.
- Muestreo: 20 000 tiradas por codebook contra las probabilidades exactas de `_sample`: variación total 0,003–0,025
  (ruido), ningún código fuera del top-k/top-p.
- Techo: esta tarjeta lee ~410–430 GB/s en la práctica (medido con PyTorch: suma 408, gemv 426; nominal 576). 7,27 GB
  de pesos por paso → piso ~16,9 ms: estamos al ~95 %. El GEMV propio (`GEMV_PROPIO=1`) empata con cuBLAS y con 8
  cargas en vuelo empeora. Lo que queda: pesos int8 (fase 4) y lotes (fase 3).

Pendiente de la fase 1: que Andres escuche `escuchar/`.

## Fase 2 (8-dic-2026): códec en Rust + streaming + servidor — HECHA

- `src/codec.rs`: decodificador del códec (RVQ 8 × 1024 → fc2 → DAC con 5 subidas ×8·5·4·2·3 = 960 muestras/cuadro,
  Snake, sin tanh) en candle f32. Contra PyTorch: **SNR 60 dB** (el wav de referencia es de 16 bits). 8,2 s de audio
  en 75 ms.
- Streaming por pedazos de 6 cuadros (240 ms) con 16 atrás y `ADELANTE` adelante: 0 → 5 dB, 4 → 22, **8 → 41 dB**
  (elegido), 12 → 119 dB (exacto); ~13 ms por pedazo.
- `src/motor.rs` + `src/servidor.rs`: `motor-tts servidor [8793]`, MISMA API que `tts_server.py` (`/v1/health`,
  `/v1/tts`, `/v1/tts_batch`) + **`/v1/tts_stream`** (WAV por `Transfer-Encoding: chunked`: cabecera y luego PCM cada
  240 ms). Los códigos de cada voz los saca UNA vez `referencia/codificar_voz.py` (el codificador usa HuBERT; queda en
  PyTorch) y se guardan en `~/.cache/motor-tts/voces/` (primera vez con una voz: ~5,4 s; después, nada).
- Prefill: 75 ms caliente (el primero del proceso, ~200 ms: carga de kernels; el servidor calienta al arrancar).

| GPU 0, misma frase y voz (my_voice) | Python `tts_server.py` | Motor Rust |
|---|---|---|
| Audio entero | 4,4 s para 7,96 s (1,8× tiempo real) | 4,1 s para 8,72 s (2,1×) |
| Primer audio (streaming) | — (no existe) | **0,44 s** (prefill 76 + 21 pasos + códec) |
| Arranque | 7,5 s | 1,8 s (incluye calentar) |

- Streaming contra entero, misma semilla: 47 dB (idéntico en la práctica); la misma semilla repite la toma exacta.
- Ojo al comparar: la GPU 0 (escritorio) rinde menos que la 1; Python en la GPU 1 hace 2,05×.

Para escuchar (`escuchar/`): `rust_servidor_entero.wav`, `rust_servidor_streaming.wav`, `python_produccion.wav`
(misma frase y voz; distinta semilla de muestreo que Python, así que la toma no es la misma).

Siguiente: fase 3 (lotes continuos + caché de la voz: el prefill de la voz, 383 de las 482 posiciones, se haría una
vez por voz → primer audio ~0,4 s → ~0,35 s y prefill de ~15 ms).

## Fase 3 (8-dic-2026): lotes continuos + caché de la voz — HECHA

- **Caché de prefijo por voz** (`Modelo::prefill_con`): todo lo que va antes de `<|text|>` (texto de la voz + sus
  ~380 cuadros) se calcula UNA vez por voz y se guarda (8 voces); cada pedido calcula solo su texto (~25 posiciones).
  Prefill 75 → **33 ms**.
- **Lotes continuos** (`Motor::correr`): 8 puestos (`TTS_LOTE`). Entre dos pasos, un pedido que espera entra al primer
  puesto libre (prefill + primera muestra) sin esperar a los demás; el que termina sale en ese paso.
- **Corrección**: la primera muestra (de los logits del prefill) quedaba en la posición T+1 en vez de T (`avanzar`
  sube `pos`): un hueco en la caché. Las tomas de las fases 1 y 2 lo tienen; desde aquí, no.
- **Códec del streaming**: un solo lote del códec por paso para todas las voces, y pedazos que crecen (6, 6, 12, 12,
  24 cuadros) con 8 atrás y 8 adelante: 55 → 17,5 ms por segundo de audio, 42–51 dB contra decodificar todo.
- `/v1/tts_batch` encola todos los items a la vez (entran juntos al lote).

GPU 0, frases de 4–7 s, voz my_voice, streaming (`referencia/carga.py`; «cortes» = silencio si se reprodujera en vivo
desde el primer audio):

| Pedidos a la vez | Primer audio (mediana) | Cortes (peor voz) | Rendimiento total |
|---|---|---|---|
| 1 | **0,40 s** | 0 | 2,1× tiempo real |
| 2 | 0,48 s | 0 | 3,7× |
| 4 | 0,57 s | 0 | 5,8× |
| 8 juntos | 0,75 s | 11 ms | **9,2×** |
| 8, uno cada 300 ms | 0,56 s | 48 ms | 7,9× |
| 16, uno cada 250 ms (satura) | 1,7 s (hacen fila) | 163 ms | 9,1× |

- 16 puestos: 13× en total, pero cortes de hasta ~0,5 s: el códec (en serie con el paso) es el límite. Se queda en 8.
- **Descartado: el códec en un hilo y una cola de CUDA aparte.** Mientras corre el grafo CUDA del paso, los núcleos de
  la otra cola casi no entran (ni con la prioridad más alta, -5; candle se parchó para probarlo): el primer pedazo
  esperaba al final de la generación (1,8–3,2 s). Sin el grafo sí se solapan, pero compiten tanto que cada pedazo pasa
  de 13 a 79 ms: peor que en serie. Lo que queda para el códec: núcleos propios (las convoluciones de candle son
  lentas) o cuDNN.
- Pendiente: prefill de varios pedidos que llegan juntos en una sola pasada (hoy van de a uno: 8 juntos = 265 ms de
  admisión) y que Andres escuche `escuchar/` (`rust_fase3_streaming.wav`, `fase3_lote_0..3.wav`: 4 voces generadas a
  la vez).

## Códec propio (8-dic-2026)

Perfil del códec con candle: la convolución transpuesta con relleno cae en un núcleo ingenuo, las k7 pasan por im2col
(con 8 ventanas, cientos de MB de copia) y Snake son 5 pasadas por memoria: ~1 TFLOP/s, peor que lineal con el lote.

`src/codec.cu`: UN núcleo de convolución como GEMM implícito (f32, sin im2col), con Snake fusionado a la entrada y
sesgo + residual a la salida (2 lanzamientos por unidad residual en vez de ~12). La transpuesta (stride s, núcleo 2s)
se descompone en s fases de 2 tomas cada una, con el mismo núcleo. Split-K determinista (parciales + reducción en
orden fijo) cuando hay pocos bloques: la misma semilla sigue dando el mismo audio. Contra candle: 105–116 dB (redondeo).
`CODEC_CANDLE=1` vuelve al camino viejo; `motor-tts perfil-codec [detalle]` compara.

| Ventanas × cuadros | candle | propio |
|---|---|---|
| 1 × 8 | 6,2 ms | 2,0 ms |
| 1 × 40 | 16,4 ms | 4,1 ms |
| 8 × 40 | 120 ms | 26,5 ms (~6,5 TFLOP/s) |
| 1 × 200 (audio entero de 8 s) | 74 ms | 16 ms |

Servidor (GPU 0, mismas pruebas que la fase 3): el códec pasa a ~1,6 ms por paso con 8 voces (antes ~10) y deja de
ser el límite.

| Pedidos | 8 puestos | 16 puestos (`TTS_LOTE=16`) |
|---|---|---|
| 1 | 0,37 s al primer audio, 2,2× | igual |
| 8 juntos | 0,67 s, **11,8×**, sin cortes | 0,68 s, 11,3×, sin cortes |
| 8, uno cada 300 ms | 0,45 s, sin cortes | 0,44 s, sin cortes |
| 16 juntos | hacen fila (2,8 s), 12,1× | 0,95 s, **18,6×**, sin cortes |
| 16, uno cada 250 ms | 0,9 s (fila), sin cortes | 0,50 s, 12,5×, 19 ms de corte |

16 puestos ya no cortan; cuestan ~600 MB de caché K/V cada uno (4096 posiciones): se decide al llevarlo a producción
según lo que quede libre en la GPU 1. Por omisión, 8.

Lo que queda en el códec, si hiciera falta: núcleos tensoriales (TF32/bf16) y doble búfer en la memoria compartida.

## Fase 4 (8-dic-2026): pesos int8 sin entrenar — a prueba de oído

`TTS_INT8=1`: qkv, o, gate|up y down de las 36 capas (99 % de los bytes del paso) en int8 simétrico POR FILA
(W ≈ escala[o] · q, q en ±127, guardado como byte + 128); activaciones bf16, acumula en f32; GEMV propio
(`gemv_q8_1..16`, 16 pesos por carga). La cabeza/incrustación de audio y las normas quedan en bf16. El prefill sigue
con los pesos bf16 (candle).

| Medida (misma secuencia forzada de 199 pasos) | bf16 | int8 |
|---|---|---|
| KL media contra PyTorch | 0,0133 | **0,0147** |
| argmax igual a PyTorch | 79,0 % | 78,8 % |
| (PyTorch contra sí mismo: KL 0,042, argmax 78,1 %) | | |
| Paso, contexto 2500, lote 1 | 19,5 ms | **10,7 ms** |
| Paso, contexto 482, lote 8 | 20,1 ms | 12,4 ms (25,9× en total) |

El error que mete int8 es una décima parte del que PyTorch tiene consigo mismo: en números, no se distingue.

Servidor, 16 puestos, GPU 0 (la tarjeta estaba más caliente que en las medidas anteriores: bf16 dio 0,42 s):

| Caso | bf16 | int8 |
|---|---|---|
| 1 voz: primer audio | 0,42 s, 2,0× | **0,25 s, 3,6×** |
| 8 juntos | 0,78 s, 9,9× | 0,60 s, 14,7× |
| 16 juntos | 1,1 s, 15,6× | 1,05 s, 18,6× |
| 16, uno cada 250 ms | 0,58 s, cortes 184 ms | **0,40 s, sin cortes** |

**Andres las escuchó (`escuchar/bf16_*` contra `int8_*`): «suenan igual».** Adoptado.

### Prefill desde int8 (un solo juego de pesos)

`Modelo::cargar` cuantiza al cargar (`Peso::Q8`, suelta el bf16) y el prefill y el paso usan los MISMOS pesos int8:
hasta 48 posiciones, el GEMV int8 de a 16 filas por pasada; más, desempaca cada peso a bf16 (`deq_q8`) y va por cuBLAS.

| | bf16 | int8 (todo) |
|---|---|---|
| KL media contra PyTorch (prefill + 199 pasos) | 0,0133 | 0,0151 |
| Prefill de un pedido (~25 posiciones, voz en caché) | 36 ms | 38–43 ms |
| Prefill de una voz nueva (482 posiciones, una vez por voz) | 81 ms | 120 ms |
| VRAM del servidor con 16 puestos | 17,8 GB | **14,3 GB** |
| 1 voz: primer audio | 0,42 s | **0,25 s** |
| 16 juntos | 16,0×, cortes 7 ms | **18,8×, sin cortes** |
| 16, uno cada 250 ms | 0,63 s, cortes 218 ms | **0,38 s, sin cortes** |

De los 14,3 GB, 9,7 son la caché K/V de 16 puestos (604 MB cada uno, para 4096 posiciones): con 8 puestos el motor
ocupa ~9,5 GB. Si hace falta más: caché de 2600 posiciones (prompt ~500 + 2048 pasos) → −37 %, o caché en int8/fp8.

## Fase 5 (9-dic-2026): EN PRODUCCIÓN

`voice_engine` «higgs-3» lanza `~/llm/runtime/motor-tts/motor-tts servidor 8792` (copia del binario; el
codificador de voces, `codificar_voz.py`, también se copió allí) con `TTS_INT8=1 TTS_LOTE=8`, en la GPU 1 por el
planificador (11,5 GB reservados; 9,5 en reposo). Pedidos concurrentes (sin candado). `HIGGS_MOTOR=python` = el
servidor anterior. Comprobado en producción con dos voces clonadas (4,2× tiempo real por voz), sin voz, con emoción, lote
de 5 del Estudio en 0,9 s, 4 avisos a la vez en 0,87 s.

## Prefill int8 con núcleos tensoriales (9-dic-2026)

`w8a16_32/64` en `nucleos.cu`: los pesos int8 se desempacan a bf16 EN LA MEMORIA COMPARTIDA (±127 es exacto en bf16),
WMMA 16×16×16 con acumulación f32, la escala por fila al final; precarga de la vuelta siguiente en registros y split-K
determinista (partes f32 + suma en orden fijo) cuando hay pocos bloques (objetivo 400). El camino se elige por largo:
GEMV hasta 12 posiciones, núcleos tensoriales hasta 400, desempacar a bf16 + cuBLAS para las largas (voz nueva, una
vez). `TTS_PREFILL=gemv|tc|deq` lo fuerza para medir. Precisión igual: KL 0,0150 (antes 0,0151).

Prefill completo (36 capas), GPU 0, ms (`motor-tts perfil-prefill`):

| posiciones | 8 | 16 | 25 | 48 | 100 | 250 | 480 | 900 |
|---|---|---|---|---|---|---|---|---|
| bf16 | 22,2 | 22,2 | 24,1 | 25,1 | 29,5 | 42,3 | 76,5 | 193 |
| int8 antes (GEMV / deq) | 14,2 | 18,7 | 27,4 | 47,2 | 59,0 | 76,8 | 112,9 | 227 |
| **int8 ahora** | 14,3 | 19,2 | **20,5** | **22,8** | **30,4** | **60,8** | 115,5 | 232 |

De punta a punta (servidor, voz ya en caché): prefill del pedido 39 → 33 ms; 1 voz primer audio 256 → 249 ms; 8 a la
vez, primer audio mediana 603 → 565 ms. Ganancia chica: el prefill era ~10 % del primer audio. Lo que queda por arriba
de bf16 en 250+ posiciones es el núcleo WMMA simple (sin `ldmatrix`/`mma.sync` ni tuberías asíncronas): se probaron
bloques de 128 × 128 con 8 warps y salieron PEORES (más lento a 100-480); no vale la pena seguir por ahí mientras el
prefill largo solo ocurra una vez por voz.

En producción desde el 9-dic-2026 00:01 (binario anterior en `~/llm/runtime/motor-tts/motor-tts.anterior`).

## Soplido al inicio y semillas en lote (9-dic-2026)

- Andres oyó «interferencia» antes de la voz en un aviso («Prefill int8 con núcleos…», my_voice, semilla 7): son ~0,8 s
  de soplido plano (~3 kHz, −26 dB) que GENERA EL MODELO con esa semilla; el códec propio da lo mismo que candle
  muestra por muestra. Raro: 1 de 192 tomas en int8 y 0 de 192 en bf16 (≥ 300 ms), y solo con ese texto técnico.
- Semillas: el azar dependía de la fila del lote (subsecuencia fila·8 + codebook); ahora solo del codebook (fila 0 sin
  cambio). Aun así, con otros pedidos a la vez la toma puede salir distinta que sola: el lote cambia el orden de las
  sumas (como en vLLM). Una semilla se repite exacta solo pidiéndola sola.
- Streaming contra entero (mismos códigos): SNR 45–50 dB entre los dos (diferencia solo en las costuras de las
  ventanas del códec); primer audio ~250 ms contra ~1,5–3 s.
