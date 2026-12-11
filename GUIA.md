# Guía para leer los motores de inferencia (voz a texto y Higgs TTS)

Escrita el 9-dic-2026 para estudiar el código de este repositorio (copia pública del repositorio de trabajo). Va de lo general a lo particular: primero qué hicimos y por qué, después cómo está
armado un motor en Rust + CUDA, y al final un recorrido archivo por archivo con el orden en que conviene leerlos. Los
números de línea son de hoy; las funciones se pueden buscar por nombre.

---

## 1. Qué hicimos, en una página

Antes, los dos modelos corrían en Python con PyTorch/transformers:

- **Voz a texto** (Cohere Transcribe 2B, `:1298`): transformers compilado (`torch.compile`), varios minutos de arranque.
- **Texto a voz** (Higgs TTS 3, `:8792`): `tts_server.py` + `tts_engines/higgs.py`, un pedido a la vez, ~1,8× tiempo real.

Ahora cada uno es **un binario de Rust** que carga los pesos `.safetensors` y corre en la GPU con tres piezas:

1. **candle**: una librería de tensores en Rust, parecida a PyTorch, de Hugging Face. La usamos para cargar pesos y
   para las partes que se ejecutan pocas veces (el prefill, los caminos de referencia).
2. **cuBLAS**: las multiplicaciones de matrices grandes, la librería de NVIDIA.
3. **Núcleos CUDA propios** (`.cu`): todo lo demás, fundido a mano para no ir y volver de la memoria entre operaciones
   pequeñas, más algunas multiplicaciones donde cuBLAS no sirve (GEMV de lote pequeño, int8).

Y el paso de generación entero (un token o un cuadro de audio) se **graba como CUDA graph**: la CPU hace UNA llamada por
paso en vez de ~400 lanzamientos.

No se reentrenó nada: los pesos son los mismos. Lo que cambió es *cómo* se ejecutan, y a cada paso se verificó contra
PyTorch.

| | Antes (Python) | Ahora (Rust) |
|---|---|---|
| Voz a texto, orden de voz de 5 s | 74–250 ms | ~37 ms |
| Voz a texto, archivo de 12 min | 5,0 s, WER 3,0 % | 1,3 s, WER 2,6 % |
| Voz a texto, arranque | minutos | ~1 s |
| Higgs, primer audio | ~2–4 s (frase entera) | ~0,25 s (streaming) |
| Higgs, 8 voces a la vez | en fila, una por una | ~14× tiempo real en total |
| Higgs, arranque | 7,5 s | ~3 s |

### Por qué Rust y no C++

Rust compila a código de máquina como C++, sin recolector de basura y con la misma velocidad, pero el compilador
verifica la memoria: quién es dueño de cada dato, que nada se use después de liberado, que dos hilos no escriban lo
mismo a la vez. En un servidor que corre semanas, eso evita los fallos más típicos de C++. Además:

- `cargo` resuelve dependencias y compila todo con un comando (en C++ habría que pelear con CMake).
- candle ya trae CUDA, cuBLAS y la carga de safetensors.
- Los `.cu` se compilan a PTX (el «ensamblador» portable de NVIDIA) en `build.rs` y quedan DENTRO del binario.

---

## 2. Lo mínimo de Rust para leer este código

No hace falta saber Rust a fondo. Con esto se lee casi todo:

| Lo que verá | Qué significa |
|---|---|
| `fn f(x: &Tensor) -> Result<Tensor>` | función que recibe una referencia prestada (no se copia) y devuelve un resultado o un error |
| `algo()?` | «si falló, devuelve el error hacia arriba»; es el `try/raise` de Rust |
| `let x = …;` / `let mut x = …;` | variable inmutable / mutable (por omisión todo es inmutable) |
| `struct Puesto { … }` + `impl Puesto { fn … }` | una clase: datos aparte, métodos en el `impl` |
| `enum Encargo { Pedazos(…), Entero{…}, Fin{…} }` | una unión con etiqueta: un valor es UNA de las variantes; se recorre con `match` |
| `Option<T>` | `Some(valor)` o `None` (no existe `null`) |
| `Vec<T>`, `HashMap<K, V>` | lista y diccionario |
| `RefCell<…>` + `.borrow()` / `.borrow_mut()` | mutar algo dentro de un objeto que se pasa como inmutable; si dos lo prestan mutable a la vez, falla en ejecución (nos pasó una vez: «already borrowed») |
| `Arc<…>`, `Mutex<…>`, `mpsc::channel` | compartir entre hilos, candado, y canal para mandar mensajes de un hilo a otro |
| `unsafe { … }` | aquí el compilador no puede verificar: lanzar un núcleo con punteros crudos a la GPU, copiar memoria |
| `u32`, `i32`, `f32`, `usize` | enteros sin y con signo de 32 bits, flotante de 32 bits, tamaño de memoria (64 bits) |
| `macro_rules! lanzar` | una macro: genera código; aquí arma los argumentos de un núcleo y lo lanza |
| `#[derive(Clone, Copy)]` | el compilador escribe solo el código para copiar el tipo |
| `const X: usize = 8;` | constante de compilación |

**Lanzar un núcleo** siempre se ve así (`tts/motor/src/rapido.rs:111`):

```rust
lanzar!(self, k.rmsnorm, cfg((b, 1, 1), 256); bf.x, c.n_in, bf.h, h, eps);
//            núcleo     rejilla, hilos por bloque; argumentos (punteros u64 a la GPU y escalares)
```

Es el equivalente de `rmsnorm<<<dim3(b,1,1), 256>>>(x, n_in, h, h, eps)` en C++ CUDA.

Los punteros a la GPU se manejan como `u64` (direcciones crudas) en el camino rápido: el tensor de candle es dueño de
la memoria y nosotros solo tomamos su dirección con `ptr(&tensor)` (`rapido.rs:24`).

---

## 3. Lo mínimo de CUDA para leer los núcleos

- Un **núcleo** (`__global__ void f(...)`) corre en miles de hilos a la vez. Los hilos se agrupan en **bloques**
  (hasta 1024 hilos) y los bloques en una **rejilla**. `blockIdx`, `threadIdx` dicen quién es cada hilo.
- Un **warp** = 32 hilos que ejecutan la misma instrucción juntos. `__shfl_xor_sync` pasa valores entre hilos de un warp
  sin tocar memoria: así se hacen las sumas rápidas.
- **Memoria**: global (la VRAM, lenta, ~420 GB/s medidos en esta tarjeta), **compartida** (`__shared__`, dentro del
  bloque, ~100 veces más rápida, se coordina con `__syncthreads()`), registros (lo más rápido).
- **Núcleos tensoriales**: unidades que multiplican bloques pequeños de matrices (16×16×16) en un ciclo. Se usan con
  `wmma::` (o `mma.sync`). Solo aceptan bf16/fp16/tf32/int8 a la entrada y acumulan en f32.
- `__ldg(p)`: lectura por la caché de solo lectura. `uint4`: cargar 16 bytes de una vez (8 bf16) en vez de 2.
- **CUDA graph**: se «graba» una secuencia de lanzamientos una vez y luego se repite con UNA llamada. Quita el costo de
  la CPU (≈ 5–10 µs por lanzamiento × 400 lanzamientos ≈ 3 ms por paso).

### La idea que manda en todo: el paso está limitado por memoria, no por cálculo

Generar UN token (o un cuadro de audio) para una fila obliga a leer TODOS los pesos del modelo una vez:

- Higgs (Qwen3-4B, bf16): 7,27 GB por paso. A ~420 GB/s → **piso de ~17 ms por paso**. Medimos 17,7: el 95 % del techo.
- Con 8 filas a la vez se leen los mismos 7,27 GB y se hacen 8 cuentas con cada peso → casi el mismo tiempo para 8 veces
  el trabajo. **Por eso los lotes continuos multiplican el rendimiento.**
- Con int8 se leen la mitad de bytes → el paso baja de 19,5 a 10,7 ms.

El prefill (procesar el prompt entero de una vez) es lo contrario: muchas posiciones por cada peso leído → limitado por
cálculo, y ahí sí conviene cuBLAS o núcleos tensoriales.

Esta diferencia explica casi todas las decisiones del código: GEMV propio para el paso, cuBLAS para el prefill, y el
cuidado de leer cada fila de pesos UNA sola vez para todas las filas del lote.

---

## 4. Estructura común de los dos motores

```
inference/
├── GUIA.md                  ← esta guía
├── asr/                     voz a texto (Cohere Transcribe 2B)
│   ├── LEEME.md             diseño, mediciones y estado, fase por fase
│   ├── medicion/            fase 0: dónde se iba el tiempo en transformers; pruebas de carga
│   ├── referencia/          el ORÁCULO: guardar.py vuelca cada etapa de transformers para comparar
│   └── motor/               el crate de Rust
│       ├── Cargo.toml       dependencias
│       ├── build.rs         compila los .cu a PTX con nvcc
│       └── src/ …
└── tts/                     texto a voz (Higgs TTS 3)
    ├── LEEME.md
    ├── referencia/          volcar.py (oráculo), codificar_voz.py (voz → códigos, PyTorch), carga.py, cliente.py
    └── motor/src/ …
```

Los dos siguen el mismo método, que conviene tener en la cabeza al leer:

1. **Oráculo primero.** Un script de Python corre el modelo original y guarda la salida de cada etapa. Cada pieza de Rust
   se compara contra eso (`motor verificar-…`) antes de optimizarla.
2. **Versión correcta en candle** (lenta, legible). Sigue en el código como camino de referencia, y casi siempre se puede
   volver a ella con una variable de entorno (`SIN_RAPIDO=1`, `COD_CANDLE=1`, `CODEC_CANDLE=1`, `TTS_PREFILL=…`).
3. **Camino rápido** con buffers fijos, núcleos propios, cuBLAS y grafo. Se vuelve a verificar contra el oráculo.
4. **Medir antes de optimizar** (`perfil-…`, `medir`, Nsight Systems) y anotar en el `LEEME.md` lo que se descartó y
   por qué.

Y las mismas reglas de diseño:

- **Residual en f32.** Los pesos y las multiplicaciones van en bf16, pero la suma que corre a lo largo de las capas
  (`x += …`) se guarda en f32. cuBLAS escribe la salida en f32 con `beta = 1`, así suma el residual en la misma llamada
  (en `gemm(…, y_f32 = true, beta = 1.0)`).
- **Fusionar.** Q/K/V en una sola matriz, gate y up en otra; norma + RoPE + escribir la caché en un solo núcleo.
- **Estado de cada fila en la GPU** (posición, azar, terminado). Así el MISMO grafo sirve para todos los pasos, y la CPU
  no tiene que preguntar nada entre pasos.
- **Servidor sin dependencias**: HTTP escrito con `std` + `serde_json`, solo 127.0.0.1, rechaza pedidos con cabecera
  `Origin` (un navegador siempre la manda: así ninguna página web puede usarlo). Un solo hilo toca la GPU.

---

## 5. Higgs TTS 3 (texto a voz) — `tts/motor/src/`

### 5.1 El modelo

- **Columna**: Qwen3-4B. 36 capas, oculto 2560, 32 cabezas de Q y 8 de K/V (GQA: cada K/V sirve a 4 Q), 128 por cabeza,
  SwiGLU con intermedio 9728, RMSNorm por cabeza en Q y K antes de RoPE (θ = 10⁶).
- **Audio**: el sonido se representa con un **códec** (como un MP3 aprendido): cada 40 ms de audio = 1 cuadro =
  **8 códigos** (8 «codebooks» de 1024 valores, cuantización vectorial residual: el 1.º da lo grueso, cada uno siguiente
  corrige al anterior). Más 2 especiales: BOC = 1024 (empieza), EOC = 1025 (termina).
- **Entrada y salida de audio**: UNA matriz [8 × 1026, 2560] (atada). Al entrar se suman los 8 vectores del cuadro; al
  salir, la misma matriz da 8 × 1026 logits: el modelo predice los 8 códigos del cuadro siguiente a la vez.
- **Patrón de retardo**: el codebook k va retrasado k pasos respecto al 0 (el 0 del cuadro t sale junto al 1 del t−1…).
  Así cada codebook fino se predice viendo ya el grueso del mismo cuadro. `desretardar` (`modelo.rs:330`) lo deshace.
- **Prompt de clonación**:
  `<|tts|> <|ref_text|> texto_de_la_voz <|ref_audio|> [~380 cuadros de la voz] <|text|> texto_nuevo <|audio|>`.
- **Códec (decodificador)**: códigos → RVQ (8 × 1024 × 64, cada uno proyectado a 1024 y sumados) → fc2 (1024 → 256) →
  DAC: conv k7 → 5 bloques [Snake → convolución transpuesta ×s → 3 unidades residuales con dilatación 1, 3, 9] → Snake →
  conv k7 a 1 canal. s = 8·5·4·2·3 = 960 muestras de 24 kHz por cuadro. Snake: `x + sin²(αx)/α`.
- El **codificador** del códec (wav → códigos, usa HuBERT) quedó en PyTorch: `referencia/codificar_voz.py`. Se corre UNA
  vez por voz (~6 s) y los códigos se guardan en `~/.cache/motor-tts/voces/<hash>.safetensors`.

### 5.2 Orden de lectura recomendado

| # | Archivo | Líneas | Qué mirar |
|---|---|---|---|
| 1 | `tts/LEEME.md` | 230 | la historia completa con tablas: fases 1–5, códec, int8, streaming |
| 2 | `modelo.rs` | 333 | el modelo en candle: cómo se carga, el prefill, `Peso` (bf16/int8), `lineal_p` |
| 3 | `rapido.rs` | 424 | el paso rápido: buffers, `encolar_paso`, `gemm`, `paso` con el grafo |
| 4 | `nucleos.cu` | 500 | los núcleos del paso, el muestreo, int8 y el prefill con núcleos tensoriales |
| 5 | `motor.rs` | 495 | lotes continuos, caché de la voz, streaming |
| 6 | `codec.rs` + `codec.cu` | 382 + 118 | el códec: candle de referencia y el núcleo de convolución propio |
| 7 | `servidor.rs` | 310 | la API HTTP y el streaming por `chunked` |
| 8 | `main.rs` | 381 | los subcomandos de verificación y medida (cómo se probó cada cosa) |
| 9 | `wav.rs` | 60 | escribir WAV |

### 5.3 `modelo.rs` — el modelo en candle

- Constantes arriba (`CAPAS`, `CABEZAS_KV`, `INTERMEDIO`, `CB`, `AUDIO_LOGITS = 8208`, `EOC`, `MAX_POS = 4096`).
- `enum Peso { Bf16(Tensor), Q8 { q, esc } }` + `Peso::nuevo` (línea ~40): **la cuantización int8**. Por cada fila de la
  matriz: `esc = max|w| / 127`, `q = round(w / esc)` en [−127, 127]. Se guarda como byte con +128 porque candle no tiene
  tipo i8. Se hace al cargar (no hay archivo int8 en disco). Sin entrenar: medimos KL 0,015 contra PyTorch bf16, menos
  que lo que PyTorch difiere de sí mismo (0,042), y usted lo aprobó de oído.
- `lineal_p` (línea ~160): la multiplicación del prefill con pesos int8. Elige el camino por número de posiciones:
  ≤ 12 → GEMV int8; ≤ 400 → `w8a16` con núcleos tensoriales; más → desempacar a bf16 y cuBLAS. `TTS_PREFILL` lo fuerza.
- `incrustar` (232): ids de texto → embedding de texto; cuadros de audio → suma de los 8 embeddings de audio.
- `prefill_con(x, pasado)` (265): el prompt de una vez; si recibe `pasado` (la K/V del prefijo de la voz), continúa las
  posiciones desde ahí. **Esto es lo que hace posible la caché de la voz.**
- `desretardar` (330).

### 5.4 `rapido.rs` + `nucleos.cu` — el paso rápido (lo más importante)

`Rapido::new` reserva TODOS los buffers una vez (x, h, qkv, att, gu, logits, códigos, posición, azar, estado, salida) y
la caché K/V de `bmax` filas × 4096 posiciones (~600 MB por fila). Nada se reserva durante la generación.

`encolar_paso` (`rapido.rs:266`) es el modelo entero en ~15 líneas. Por paso, para `b` filas:

```
incrustar_audio          8 códigos de cada fila → x (f32)
por cada una de las 36 capas:
  rmsnorm                x → h (bf16)
  gemm wqkv              h → qkv          (Q/K/V fusionados: 6144 salidas)
  qk_rope                norma por cabeza + RoPE en pos[fila]; K y V a la caché de la fila
  atencion_parcial       flash-decoding con GQA (ver abajo)
  combinar               junta los tramos
  gemm wo                att → x, SUMANDO al residual (f32, beta = 1)
  rmsnorm                x → h
  gemm wgu               h → gate|up (19 456)
  silu_mul               SwiGLU
  gemm wdown             → x, sumando al residual
rmsnorm final + gemm audio → 8208 logits por fila
muestrear + avanzar      (dentro del mismo grafo)
```

`gemm` (`rapido.rs:222`) decide quién multiplica: con pesos int8 → `gemv_q8_B`; con bf16 y lote pequeño → cuBLAS (el
GEMV propio empata con cuBLAS en bf16 y quedó como opción `GEMV_PROPIO=1`).

`paso(b, muestreo)` (línea 314): la primera vez que ve un tamaño de lote `b`, hace un **ensayo** (para que cuBLAS elija
sus núcleos), restaura el estado de las filas, y **graba el grafo**. Las siguientes veces solo hace `launch()`. Hay un
grafo por tamaño de lote (1..8).

Los núcleos de `nucleos.cu`, en el orden en que aparecen:

| Núcleo | Línea | Idea |
|---|---|---|
| `incrustar_audio` | 51 | suma de 8 filas de la matriz de audio, un bloque por fila |
| `rmsnorm` | 62 | reducción en el bloque (`suma_bloque`, con `__shfl_xor_sync`) y escala |
| `qk_rope` | 72 | una cabeza por bloque de 128 hilos (un hilo por dimensión): norma de la cabeza, RoPE con cos/sin precalculados, escribe K/V en `kc/vc[fila][cabeza][pos]` |
| `atencion_parcial` + `combinar` | 100, 133 | **flash-decoding**: con una sola consulta por fila no hay paralelismo suficiente, así que las posiciones se parten en `S_ATN = 32` tramos; cada bloque calcula máximo, suma y acumulado de su tramo; `combinar` los junta con el truco del softmax en línea. Un warp por cabeza de Q, las 4 cabezas del grupo GQA comparten la lectura de K/V |
| `silu_mul` | 150 | SwiGLU elemento a elemento |
| `muestrear` | 162 | temperatura → top-k → top-p → sorteo, por codebook: los 1026 logits se ordenan con un **ordenamiento bitónico** de 2048 en memoria compartida (1024 hilos); el azar es **Philox** (curand) con semilla, subsecuencia = codebook y desplazamiento = paso de la fila |
| `avanzar` | 228 | patrón de retardo y parada por fila: los primeros 7 pasos fuerzan BOC en los codebooks que aún no empiezan; al ver EOC en el codebook 0 cuenta 6 pasos más y marca la fila terminada; anota el cuadro en `salida[fila][n]` y sube `pos` |
| `copiar_kv` | 251 | K/V del prefill → caché de una fila, desde una posición |
| `gemv_t<B>` | 266 | **GEMV de lote pequeño**: un warp por fila de pesos, la lee UNA vez con cargas de 16 bytes y 4 en vuelo, y la multiplica por las B filas de x. Así 8 filas cuestan casi lo mismo que 1 |
| `gemv_q8_t<B>` | 324 | lo mismo con pesos int8: 16 pesos por carga de 16 bytes, `XOR 0x80808080` convierte byte+128 a entero con signo, la escala de la fila se aplica al final |
| `deq_q8` | 395 | int8 → bf16 en memoria global (para el prefill largo) |
| `w8a16_t<BM>` | 400–490 | **prefill int8 con núcleos tensoriales**: cada bloque carga 64 de K de los pesos int8, los desempaca a bf16 EN LA MEMORIA COMPARTIDA (−127..127 es exacto en bf16), WMMA 16×16×16 multiplica acumulando en f32, la escala al final. La vuelta siguiente se precarga en registros mientras se multiplica la actual; si hay pocos bloques, reparte K entre varios (split-K) y `w8a16_reducir` suma las partes **en orden fijo** para que el resultado sea siempre idéntico |

### 5.5 `motor.rs` — lotes continuos, caché de voz y streaming

Lea el comentario de arriba del archivo y luego, en orden:

- `voz(wav)` (227): códigos de la voz, de memoria → disco → o llama a `codificar_voz.py` (subproceso de Python).
- `prefijo(p)` (262): la **K/V del prefijo de la voz** con caché LRU de 8 voces. El prefijo es ~95 % del prompt, así que
  cada pedido procesa solo su texto (~25 posiciones): prefill de 75 a ~30 ms.
- `admitir(fila, t)` (306): mete un pedido en un puesto libre: prefill del texto continuando la K/V de la voz, copia de
  K/V a la fila, reinicia su estado (`reiniciar_fila`), pone los logits del prefill y saca la primera muestra.
- `mirar_fila` (351): después de un paso, lee lo nuevo de una fila solo cuando ya alcanza para un pedazo de audio (o al
  terminar). Leer de la GPU obliga a sincronizar, así que se evita.
- `entregar` (376): manda a decodificar al códec, en UN lote por paso, todos los pedazos de todas las voces.
- `correr(rx)` (436): **el bucle**. Mientras haya trabajo: admite pedidos que esperan en puestos libres → un paso para
  todas las filas ocupadas → mira cada fila → entrega audio → libera puestos de las que terminaron. Los pedidos llegan
  por un canal `mpsc` desde el servidor.

**Streaming**: el códec no es causal (cada muestra depende de cuadros de antes y de después), así que se decodifica por
pedazos con contexto: `PEDAZOS = [6, 6, 12, 12, 24]` cuadros (crecen para no gastar códec cuando ya hay colchón),
`ATRAS = 8` y `ADELANTE = 8` cuadros de contexto. Contra decodificar todo de una vez: 45–50 dB (inaudible).

**Lo que se intentó y no sirvió** (está en el LEEME): el códec en otro hilo y otra cola de CUDA. Mientras corre el grafo
del paso, los núcleos de la otra cola casi no entran, ni con prioridad máxima. Por eso el códec corre en línea, entre
pasos, y por eso se le escribió un núcleo propio rápido.

### 5.6 `codec.rs` + `codec.cu` — el códec

- `codec.rs` tiene DOS caminos: `decodificar_lote_candle` (referencia, fiel a PyTorch: SNR 60 dB) y `decodificar_lote`
  (núcleos propios, 105–116 dB contra candle).
- `codec.cu`, `conv_gemm<BM, BN, BK>`: **una convolución 1D como GEMM implícito**. En vez de armar la matriz «im2col»
  (copiar cada ventana de entrada, cientos de MB), cada bloque lee directo de la entrada las posiciones que necesita.
  Fusiona Snake a la entrada y sesgo + residual a la salida: una unidad residual pasa de ~12 lanzamientos a 2.
- **La convolución transpuesta** (subir ×s con núcleo 2s) se descompone en s «fases»: las salidas o ≡ r (mód s) solo
  dependen de 2 entradas, así que cada fase es una convolución normal de 2 tomas con sus propios pesos (los arma
  `codec.rs` al cargar). Mismo núcleo para todo.
- Dos formas de bloque (`conv_64x64`, `conv_32x128`) según haya más canales o más posiciones; split-K determinista con
  `reducir`. Resultado: 8 ventanas × 40 cuadros de 120 a 26,5 ms.

### 5.7 `servidor.rs`

- Misma API que `tts_server.py` de la plataforma: `/v1/health`, `/v1/tts` (WAV entero), `/v1/tts_batch` (varios textos;
  entran todos juntos al lote) y, nuevo, `/v1/tts_stream`: WAV con `Transfer-Encoding: chunked` (cabecera con largo
  «infinito» y luego PCM a medida que sale). Así `voice_engine.py` lo usa sin cambios.
- Al arrancar calienta con un «Hola.» (que se graben los primeros grafos y se carguen los núcleos).
- `TTS_INT8=1`, `TTS_LOTE=8` los pone `voice_engine` al lanzarlo.

### 5.8 Cómo se verificó (léalo en `main.rs`)

- `verificar` (93): fuerza la MISMA secuencia que PyTorch y compara logits paso a paso (KL media, argmax). PyTorch contra
  sí mismo (incremental vs una pasada) da KL 0,042; nosotros 0,013 en bf16 y 0,015 en int8.
- `muestreo` (168): 20 000 tiradas por codebook contra las probabilidades exactas: ningún código fuera de top-k/top-p.
- `medir`, `perfil-codec`, `perfil-prefill`: tiempos.
- `codec`: códec Rust contra PyTorch y streaming contra decodificar todo (SNR).

---

## 6. Cohere Transcribe 2B (voz a texto) — `asr/motor/src/`

### 6.1 El modelo

Es un modelo **codificador–decodificador** (como Whisper):

- **Espectrograma log-mel** (128 bandas, 10 ms por marco) del audio de 16 kHz.
- **Codificador**: submuestreo ×8 con convoluciones 2D (80 ms por marco) → **48 bloques Conformer «macaron»** (oculto
  1280): `x += ½·FFN ; x += Atención ; x += Convolución ; x += ½·FFN`, cada uno con su RMSNorm. La convolución del
  Conformer es pointwise → GLU → depthwise k = 9 → BatchNorm → SiLU → pointwise.
- **Decodificador**: puente 1280 → 1024, 8 capas con autoatención (GQA 8/4, RoPE), **atención cruzada** al audio y
  SwiGLU; cabeza atada a los embeddings. Genera el texto token a token (voraz: siempre el más probable).
- **Tiempos por palabra**: dos cabezas extra, una CTC sobre el bloque 8 y una de bordes sobre el bloque 24, más un
  alineamiento forzado (Viterbi) y una programación dinámica que ajusta los bordes.
- Audio largo: trozos de ≤ 35 s con 5 s de contexto; los trozos van en lote.

### 6.2 Orden de lectura recomendado

| # | Archivo | Líneas | Qué mirar |
|---|---|---|---|
| 1 | `asr/LEEME.md` | 95 | estado y tablas, en orden cronológico |
| 2 | `mel.rs` | 189 | espectrograma en CPU (STFT con rustfft, filtros Slaney) y el corte en trozos |
| 3 | `codificador.rs` | 395 | el codificador en candle: legible, es la especificación |
| 4 | `decodificador.rs` | 246 | el decodificador en candle con caché por concatenación |
| 5 | `texto.rs` | 81 | tokens → texto sin librerías (byte-fallback) y el prompt |
| 6 | `rapido.rs` + `nucleos.cu` | 406 + 319 | paso rápido del decodificador con grafo (mismo diseño que Higgs) |
| 7 | `cod_rapido.rs` + `cod_nucleos.cu` | 397 + 360 | codificador rápido: cuBLAS + 7 núcleos fundidos |
| 8 | `alineacion.rs` | 452 | tiempos por palabra |
| 9 | `tuberia.rs` | 188 | todo junto: audio → texto (+ palabras) |
| 10 | `servidor.rs` | 396 | colas con prioridad: la voz no espera a los archivos |
| 11 | `main.rs` | 544 | verificaciones y medidas |

Sugerencia: lea Higgs primero. El paso rápido del ASR (`rapido.rs`) es casi el mismo diseño; lo nuevo aquí es el
codificador (Conformer) y el servidor con prioridades.

### 6.3 Puntos clave

- **Codificador rápido** (`cod_rapido.rs`): por bloque, ~20 lanzamientos en vez de ~100 de candle. El sesgo de cada
  multiplicación que cae al residual queda «pendiente» y lo suma la RMSNorm siguiente (`rms_res`,
  `cod_nucleos.cu:60`): una pasada por memoria menos. El submuestreo trabaja en disposición «canales al final» y
  calcula la primera convolución al vuelo dentro de la siguiente (`sub_conv01`): el tensor de resolución completa
  nunca existe en memoria.
- **Depthwise + BatchNorm + SiLU** en un núcleo (`depthwise`), con la BatchNorm «plegada» en escala y corrimiento al
  cargar.
- **Atención del codificador**: P·V en TF32 por omisión. Hay una atención flash propia (`atencion_flash`, WMMA) correcta
  pero más lenta que cuBLAS en esta versión: queda como estudio (`ATENCION_FLASH=1`).
- **Decodificador**: el mismo esquema que Higgs (residual f32, Q/K/V fusionados, flash-decoding con `atencion_parcial` +
  `combinar`, `argmax` en la GPU que marca la fila terminada al ver el fin, grafo por tamaño de lote). La K/V de la
  atención cruzada se calcula UNA vez por audio y se copia a un buffer fijo (`copiar_cruzada`).
- **Servidor** (`servidor.rs`): un solo hilo toca la GPU. Las órdenes de voz que esperan se juntan en un lote (hasta 8);
  los archivos dejan todos sus trozos en la cola y se mezclan en lotes de 8. Un archivo **cede la GPU** entre tandas de
  2 trozos del codificador y cada 4 tokens del decodificador para atender voz: la voz espera como mucho ~80 ms.
- **Se midió y se descartó** la decodificación especulativa sin entrenar: el decodificador tiene solo 8 capas y un
  borrador cuesta casi lo que verifica (techo ×1,13).

---

## 7. Cómo se conecta con la plataforma

| Motor | Lo lanza | Binario en producción | Volver a Python |
|---|---|---|---|
| ASR | `navegador-stt.service` (`ASR_MOTOR=rust`) | `~/llm/runtime/motor-asr/motor servidor` (:1298) | `ASR_MOTOR=cohere` |
| Higgs | `voice_engine.py` («higgs-3», con `TTS_INT8=1 TTS_LOTE=8`) | `~/llm/runtime/motor-tts/motor-tts servidor 8792` | `HIGGS_MOTOR=python` |

- Producción usa una **copia** del binario: recompilar en `inference/` no toca nada. Para actualizar: copiar y reiniciar
  (el anterior queda como `.anterior`).
- `gpu_scheduler.py` los reconoce por su línea de comando («firmas») y les reserva VRAM en la GPU 1.
- `voice_engine.synth_stream()` + `voz_avisos.py`: los avisos suenan mientras se generan (~0,3 s).

---

## 8. Ejercicios para estudiarlo con las manos

Todos en la GPU 0, con `~/bin/gpu-reservar manual "estudio" --gpu 0 --vram 16000 -- <comando>`, desde
`tts/motor` (compilar antes con el comando del `LEEME.md`):

1. **Ver el techo de memoria**: `./target/release/motor-tts medir ../referencia/my_voice` con y sin `TTS_INT8=1`. Compare
   ms por paso con 1 y 8 filas: el lote casi no cuesta.
2. **Ver los núcleos en el tiempo**: `nsys profile -t cuda ./target/release/motor-tts perfil-prefill` y
   `nsys stats -r cuda_gpu_kern_sum <archivo>.nsys-rep`. Compare `TTS_PREFILL=gemv|tc|deq`.
3. **Romper algo a propósito** y ver que la verificación lo atrapa: por ejemplo, quite `* esc[o]` en `w8a16_t` y corra
   `TTS_INT8=1 TTS_PREFILL=tc ./target/release/motor-tts verificar ../referencia/my_voice` (la KL se dispara). Vuelva a
   dejarlo como estaba.
4. **Cambiar el tamaño de los pedazos del streaming** (`PEDAZOS` en `motor.rs`) y medir con
   `python ../referencia/carga.py 8793 8 -` contra un servidor de prueba en 8793: primer audio y cortes.
5. **Leer un núcleo con lápiz**: `gemv_t<B>` es el mejor para empezar (60 líneas, toda la idea del ancho de banda);
   después `atencion_parcial` + `combinar` (flash-decoding); al final `w8a16_t` (núcleos tensoriales).

---

## 9. Para profundizar (lo que queda abierto)

- **Prefill int8** por encima de ~250 posiciones: el núcleo WMMA simple pierde contra cuBLAS bf16. Lo siguiente sería
  `ldmatrix` + `mma.sync` directos y copias asíncronas (`cp.async`) con doble búfer, como hace Marlin.
- **Caché K/V más chica** (~2600 posiciones en vez de 4096) para meter más puestos en la misma VRAM.
- **Prefill de varios pedidos juntos** en una sola pasada (hoy entran de a uno entre pasos).
- **Semillas en lote**: hoy una toma se repite exacta solo pedida sola (el lote cambia el orden de las sumas). Hacerlo
  exacto exigiría que cada fila siempre sume en el mismo orden, sin importar cuántas filas hay.
- En el ASR: especulativa con cabezas entrenadas (tipo Medusa) y el bucle entero en un grafo (nodos condicionales).
