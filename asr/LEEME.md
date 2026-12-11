# Motor propio de Cohere Transcribe 2B (bf16), en Rust + candle

**Meta (Andres, 8-dic-2026):**
- bf16 tal cual, sin cuantizar;
- sin depender de transformers sin publicar ni de Python;
- todo el pipeline compilado de antemano y optimizado (CUDA graphs, kernels fundidos, espectrograma en la GPU);
- mismo contrato HTTP que :1298 (`navegador/asr_servidor.py`), para entrar detrás de `ASR_MOTOR=rust`.

**Carpetas:**
- `medicion/`: fase 0, dónde se va el tiempo en transformers (`RESULTADOS.md`, hoja 3db712e15a44).
- `referencia/`: el oráculo. `guardar.py` guarda la salida de cada etapa de transformers (bf16, GPU, sin dither) para 3 casos: voz de 5 s, voz de 30 s y 70 s en 3 trozos. Incluye:
  - audio, `input_features`, `attention_mask`, prompt;
  - salida del submuestreo y de las capas 0, 1, 2, 8, 23, 24, 35 y 47;
  - `enc.out`, proyector, tokens, logits con la secuencia completa, logits de alineación;
  - en el `.json`: texto y palabras con sus tiempos.
  - `constantes.safetensors`: filtros mel y ventana. El argmax de los logits reproduce el 100 % de los tokens.
- `motor/`: el crate de Rust.
  - Compilar: `PATH=$HOME/.cargo/bin:/usr/local/cuda-12.8/bin:$PATH CUDA_COMPUTE_CAP=89 cargo build --release`.

**Estado:**
- [x] Espectrograma + corte en trozos, en CPU (`src/mel.rs`), contra la referencia:
  - filtros, dif. máx 3,7e-9;
  - características, dif. máx 1,8e-4 (redondeo de f32);
  - trozos y marcos válidos idénticos.
- [x] CUDA con candle: matmul bf16 a ~143 TFLOPS en la GPU 0.
- [x] Codificador (`src/codificador.rs`): submuestreo ×8, 48 bloques Conformer y norma final. Las depthwise van a mano (candle las haría canal por canal). BatchNorm plegada en escala y corrimiento. Atención en f32.
  - **Flujo residual en f32** (pesos y multiplicaciones en bf16); `RESIDUAL_BF16=1` vuelve al esquema de transformers.
  - Verificación capa por capa (`motor verificar-codificador ../referencia`), solo sobre marcos válidos y contra transformers **fp32** (`referencia/*.fp32.safetensors`):

    | Caso | Error relativo de la salida: motor | transformers-bf16 |
    |---|---|---|
    | voz 5 s | 1,1e-2 | 6,0e-2 |
    | voz 30 s | 1,4e-2 | 2,6e-2 |
    | 70 s en 3 trozos | 3,1e-2 | 7,2e-2 |

    El motor queda más cerca de la verdad que transformers en bf16.
  - Unos pocos marcos con activaciones gigantes (hasta 120 en un canal) divergen en las últimas capas. Le pasa igual a transformers-bf16 contra su fp32: es ruido de bf16, no un error de implementación.
  - Velocidad sin optimizar: 29 ms (5 s), 72 ms (30 s), 211 ms (70 s en lote de 3). Transformers sin compilar: 56 ms y 58 ms.
- [x] Decodificador (`src/decodificador.rs`): puente 1280→1024, 8 capas (GQA 8/4, RoPE, norma QK; cruzada sin RoPE con K/V del audio calculadas una vez), cabeza atada. Generación voraz con caché por concatenación. Residual en f32.
  - `motor verificar-decodificador ../referencia`: proyector exacto; logits 4,4e-3 de error relativo; argmax igual en 481/481 posiciones; tokens voraces idénticos en 5/5 filas; texto idéntico en los 3 casos.
- [x] Tokens → texto sin librerías (`src/texto.rs`): vocabulario de `tokenizer.json`, byte-fallback, prompt armado por nombre de token.
- [x] Mel rápido: solo las frecuencias no nulas de cada filtro (suma idéntica) y un hilo por trozo. 12 min: de 1.416 ms a 17 ms, sin tocar el resultado.
- [x] De punta a punta solo en Rust: `motor transcribir <archivo|ref:caso>` (ffmpeg → mel → codificador → decodificador → texto).

  | Audio | Motor Rust (sin optimizar) | Producción (transformers compilado) |
  |---|---|---|
  | voz 5 s | 70 ms | 74–250 ms |
  | voz 30 s | 325 ms | — |
  | 12 min (`banco/largo_qwen4.wav`) | **3,2 s**, WER **2,69 %** (23 trozos de 35 s en un lote) | 5,0 s, WER 3,02 % (ventanas de 5 min) |

  Reparto en 12 min: mel 17 ms, codificador 1,9 s, decodificador 1,3 s (174 pasos, ~1,8 ms por paso en modo inmediato; transformers inmediato: 7 ms).
- [x] Tiempos por palabra (`src/alineacion.rs`): cabeza CTC (bloque 8) y cabeza de bordes (bloque 24 + mel), las dos en **f32** (transformers las fija en fp32); la de bordes usa GELU exacta. Texto → palabras → etiquetas CTC con la librería `tokenizers` (Rust puro, la misma que usa Python por dentro). Alineamiento forzado de CTC (port de `torchaudio.forced_align`, mismo desempate), `merge_tokens` y la programación dinámica de bordes (ventana 48, penalidad 0,05, mínimo 6 marcos).
  - `motor verificar-alineacion ../referencia`: cabezas 3e-7 (CTC) y 1e-4 (bordes, el mismo error que la referencia tiene contra fp32). Con los logits de la referencia, 280 de 280 palabras con tiempos **idénticos**. Todo en Rust: 277–278 de 280 idénticas; el resto se corre 10 ms, por el bf16 del codificador.
- [x] **Paso rápido del decodificador** (`src/rapido.rs` + `src/nucleos.cu`, PTX compilado por `build.rs`): buffers fijos, cuBLAS con el residual sumado en la misma llamada (salida f32, beta = 1), Q/K/V y gate/up fusionados, 8 kernels propios (RMSNorm, norma QK + RoPE + caché, atención de un paso con 16 warps, SwiGLU, argmax con fin/relleno en la GPU…), y el paso entero grabado como **CUDA graph** (uno por tamaño de lote; posición, largos y filas terminadas viven en la GPU). Tokens idénticos a la referencia en 5/5 filas.
  - Por paso: lote 1 de 1,79 a 0,85 ms (×2,1); lote 8 de 3,28 a 1,15 ms (×2,9). Piso ≈ 0,55 ms (leer ~270 MB de pesos por token); el 75 % del tiempo de GPU ya son las multiplicaciones de cuBLAS.
  - De punta a punta: voz 5 s 60 → 48 ms; voz 30 s 325 → 190 ms; 12 min 3,3 → 2,5 s (WER 2,60 %). Ahora el **codificador** es el cuello en archivos (~1,9 s de 2,5).
  - `SIN_RAPIDO=1` vuelve al camino de candle; trozos con más de 448 marcos también van por candle.
- [x] **Codificador rápido** (`src/cod_rapido.rs` + `src/cod_nucleos.cu`): submuestreo con kernels propios en «canales al final» (conv0 + SiLU evaluada al vuelo dentro de la depthwise: el tensor de resolución completa ya no existe; la permutación final va en los pesos), y los 48 bloques con cuBLAS (las salidas que caen al residual en f32 con beta = 1, el sesgo pendiente lo suma la RMSNorm siguiente) + 7 kernels fundidos (RMSNorm, SwiGLU, cabezas con norma + RoPE, softmax con máscara, GLU, depthwise + BatchNorm + SiLU). ~20 lanzamientos por bloque (candle: ~100, con copias de forma a la GPU). Error contra fp32 igual o menor que candle; WER y tiempos de palabras iguales. `COD_CANDLE=1` vuelve al camino de candle.
  - Codificador: voz 5 s 33 → 14 ms; 30 s 79 → 25 ms; 12 min 1,82 → 0,55 s (543 ms de GPU: 2/3 multiplicaciones casi al máximo de la tarjeta).
  - De punta a punta (servidor): voz 5 s 49 → 37 ms; 12 min 2,45 → 1,28 s (palabras 1,40 s), WER 2,60 %; reposo 5,0 GB, pico 5,7 GB (antes 7,0).
  - `B_MAX` del paso rápido y `GRUPO` del servidor siguen en 8: con 16, los 12 min bajan a 1,14 s pero la voz espera más durante un archivo y el reposo pasa de 5 GB. Con todo en un lote (CLI `transcribir`, 23 trozos y B_MAX 24) los 12 min salen en 0,87 s.
- [x] **La voz ya no espera a los archivos**: el paso rápido tiene una segunda instancia (lote 1, pesos compartidos, su propio estado y grafos) para la voz, y el turno de un archivo cede la GPU entre tandas de 2 trozos del codificador y cada 4 tokens del decodificador (`Motor::lote_con(…, ceder)`, `Cola::urgentes`). Órdenes de voz cada ~120 ms durante un archivo de 12 min: mediana 44 ms, máximo 76 ms (antes hasta ~400 ms); el archivo sale igual. Reposo 5,07 GB.
- [x] Atención del codificador: P·V en **TF32** por omisión (`PV_F32=1` vuelve a f32): ~90 → ~59 ms en los 12 min, mismo error contra fp32. **Flash propia** escrita (`atencion_flash`, WMMA bf16 para Q·Kᵀ y TF32 para P·V, softmax en línea, sin escribir S; `ATENCION_FLASH=1`): correcta, pero esta primera versión es más lenta (85 ms). Para ganarle a cuBLAS haría falta copia asíncrona con doble búfer, tramos más grandes y `mma.sync` directo; techo de ganancia ~45 ms (≈ 3 % de un archivo, nada en voz).
- [x] Decodificación especulativa sin entrenar: medida (8-dic, `motor medir-borrador`, `motor volcar-ctc`, 12 min, 3506 tokens) y DESCARTADA.
  Decodificador cortado tras N capas: α 7 % (N=1) … 55 % (N=5), 94 % (N=6), 99 % (N=7); con 8 capas el borrador cuesta casi
  lo que verifica, techo ideal ×1,13. Cabeza CTC (bloque 8): su salida voraz es ruido, solo sirve para alinear. N-gramas de lo
  ya transcrito: 1,2 tokens por pasada como mucho.
- [x] Concurrencia (8-dic, `src/servidor.rs`, carga en `medicion/carga/carga.py`): las órdenes de voz que esperan van
  juntas en un lote (mismo idioma, hasta `VOZ_MAX` = 8, estado del decodificador aparte); los archivos dejan todos sus
  trozos en la cola y cada lote de 8 mezcla pedidos: uno por turnos (rueda) lleva siempre un trozo y el resto va a los
  que les faltan menos. Las palabras no separan lotes. Textos idénticos al pedido solo, palabras del largo idénticas.

  | GPU 0, puerto 1299 | Antes (fila) | Ahora (lotes) |
  |---|---|---|
  | 8 voces de 5 s a la vez, la última | 311 ms | 111 ms |
  | 16 voces a la vez, la última | 625 ms | 193 ms |
  | 4 / 8 archivos de 1 min a la vez | 0,82 / 1,60 s | 0,63 / 1,05 s |
  | 4 archivos de 1 min durante uno de 12 min | 1,78 s | 1,21 s (mediana) |
  | Voz durante todo eso | 40 / 87 ms | 49 / 90 ms (mediana / máx.) |
  | Una sola voz | igual (misma mediana) | |
  | VRAM reposo / pico con carga | 5,07 / — GB | 5,23 / 5,91 GB |
- [ ] Especulativa con cabezas entrenadas (tipo Medusa/MTP, 1 capa sobre el estado final, autodestiladas con nuestras salidas).
- [ ] Todo el bucle en un grafo (nodos condicionales).
- [x] Servidor HTTP con el contrato de :1298 (`motor servidor [puerto]`, `src/servidor.rs` + `src/tuberia.rs`), solo std + serde_json. Un hilo de GPU con cola de prioridad (la voz pasa primero); archivos en grupos de 8 trozos; el submuestreo va de a 4 trozos; al terminar cada archivo, `cuMemPoolTrimTo` devuelve la memoria.

  | Medida (GPU 0, puerto 1299) | Motor Rust | Producción (Python compilado) |
  |---|---|---|
  | Arranque | 0,9 s | varios minutos (compila cubetas) |
  | Voz 5 s | 60 ms | 74–250 ms |
  | 12 min, texto / con palabras | 3,3 s / 3,4 s, WER 2,69 % | 5,0 s, WER 3,02 % |
  | Voz mientras corre un archivo | 290 ms | — |
  | VRAM en reposo / pico (12 min) | 4,6 GB / 7,0 GB | 4,8–5,0 GB / — |
- [x] En producción desde el 8-dic-2026 (18:00): `ASR_MOTOR=rust` en `navegador-stt.service`, binario copiado a `~/llm/runtime/motor-asr/motor` (recompilar no toca producción: copiar y reiniciar el servicio). `ASR_MOTOR=cohere` vuelve a Python.
- [x] Probado con la voz de Andres (8-dic-2026): «transcribió muy bien y fue casi instantáneo».
