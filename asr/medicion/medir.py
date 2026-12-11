"""Fase 0 del motor propio: dónde se va el tiempo en Cohere Transcribe 2B (transformers, bf16), por etapa y por kernel.
Uso (GPU 0): gpu-reservar manual "medir asr" --gpu 0 -- <venv>/python -I medir.py salida.json"""
import json, statistics as st, subprocess, sys, time
from collections import defaultdict
import numpy as np, torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, CompileConfig

MID = "models/cohere-transcribe-2b"
WAV = "samples/long_70s.wav"
SR, R = 16000, 5
res = {}
def sync(): torch.cuda.synchronize()
def cron(fn, n=R):
    ts, out = [], None
    for _ in range(n):
        sync(); t = time.perf_counter(); out = fn(); sync(); ts.append((time.perf_counter() - t) * 1000)
    return round(st.median(ts), 2), out

t = time.perf_counter(); proc = AutoProcessor.from_pretrained(MID)
model = AutoModelForSpeechSeq2Seq.from_pretrained(MID, dtype=torch.bfloat16).to("cuda").eval(); sync()
res["carga_ms"] = round((time.perf_counter() - t) * 1000)
enc, dec = model.model.encoder, model.model.decoder

# ── leer audio ──
def ffmpeg(ruta): return np.frombuffer(subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", ruta, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True).stdout, dtype=np.float32)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", WAV, "-c:a", "libopus", "/tmp/claude-1000/s/876467834729/scratchpad/largo.ogg"])
res["leer_wav_12min_ms"], A = cron(lambda: ffmpeg(WAV), 3)
res["leer_ogg_12min_ms"], _ = cron(lambda: ffmpeg("/tmp/claude-1000/s/876467834729/scratchpad/largo.ogg"), 3)
casos = {"voz_5s": A[SR*20:SR*25], "voz_30s": A[SR*60:SR*90], "ventana_5min": A[:SR*300]}

# ── hooks: codificador y decodificador dentro de generate ──
marcas = defaultdict(list)
def pre(nombre):
    def f(*a, **k): sync(); marcas[nombre + "_t0"].append(time.perf_counter())
    return f
def post(nombre):
    def f(*a, **k): sync(); marcas[nombre].append((time.perf_counter() - marcas[nombre + "_t0"][-1]) * 1000)
    return f
hooks = [enc.register_forward_pre_hook(pre("enc")), enc.register_forward_hook(post("enc")),
         dec.register_forward_pre_hook(pre("dec")), dec.register_forward_hook(post("dec"))]

for nombre, audio in casos.items():
    r = {"audio_s": len(audio) / SR}
    r["features_ms"], inp = cron(lambda: proc.apply_transcription_request(audio, language="es"))
    r["features_solo_extractor_ms"], _ = cron(lambda: proc.feature_extractor(audio, sampling_rate=SR, return_tensors="pt"))
    r["a_gpu_ms"], inp = cron(lambda: proc.apply_transcription_request(audio, language="es").to("cuda", dtype=torch.bfloat16), 1)
    r["trozos"] = len(inp["audio_chunk_index"]); r["marcos"] = inp["input_features"].shape[1]
    kw = {k: v for k, v in inp.items() if k != "audio_chunk_index"}
    for palabras in (False, True):
        marcas.clear()
        tot, out = cron(lambda: model.generate(**kw, max_new_tokens=448, return_alignment_logits=palabras), 3)
        seqs = out.sequences if palabras else out
        n = len(marcas["dec"]) // 3
        etiqueta = "con_palabras" if palabras else "texto"
        r[etiqueta] = {"generate_total_ms": tot, "encoder_ms": round(st.median(marcas["enc"]), 2),
                       "decoder_pasos": n, "decoder_paso_ms": round(st.median(marcas["dec"]), 3),
                       "decoder_total_ms": round(sum(marcas["dec"]) / 3, 1), "tokens_salida": int(seqs.shape[1])}
        if palabras:
            txt = proc.decode(seqs, skip_special_tokens=True)
            r["alinear_ms"], _ = cron(lambda: proc.align_word_timestamps(txt, out.alignment_logits, inp["attention_mask"], language="es", audio_chunk_index=inp["audio_chunk_index"]), 3)
        r["decode_texto_ms"], _ = cron(lambda: proc.decode(seqs, skip_special_tokens=True, audio_chunk_index=inp["audio_chunk_index"]))
    res[nombre] = r
    print(nombre, json.dumps(r), flush=True)
for h in hooks: h.remove()

# ── compilado (como producción para voz): total; el codificador va igual que sin compilar ──
cfg = dict(cache_implementation="static", compile_config=CompileConfig())
for nombre in ("voz_5s", "voz_30s"):
    inp = proc.apply_transcription_request(casos[nombre], language="es").to("cuda", dtype=torch.bfloat16)
    kw = {k: v for k, v in inp.items() if k != "audio_chunk_index"}
    for _ in range(3): model.generate(**kw, max_new_tokens=448, **cfg)
    res[nombre]["compilado_total_ms"], o = cron(lambda: model.generate(**kw, max_new_tokens=448, **cfg))
    print(nombre, "compilado", res[nombre]["compilado_total_ms"], flush=True)

# ── kernels de la GPU por categoría ──
def categoria(n):
    n = n.lower()
    if any(k in n for k in ("gemm", "cutlass", "cublas", "sm80_xmma", "sm90", "ampere_", "matmul", "splitk")): return "matrices (GEMM)"
    if any(k in n for k in ("flash", "fmha", "attention", "efficient_attention", "softmax")): return "atención"
    if "conv" in n or "cudnn" in n or "implicit" in n: return "convolución"
    if "norm" in n or "rms" in n or "group" in n: return "normalización"
    if "copy" in n or "memcpy" in n or "memset" in n or "cat" in n: return "copias"
    if "reduce" in n: return "reducciones"
    return "elementales (silu, suma, rope, mul…)"
def perfil(fn):
    from torch.profiler import profile, ProfilerActivity
    fn(); sync()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        fn(); sync()
    por, top = defaultdict(float), defaultdict(float)
    for e in p.events():
        if e.device_type.name == "CUDA":
            por[categoria(e.name)] += e.device_time; top[e.name[:90]] += e.device_time
    tot = sum(por.values())
    return {"gpu_total_ms": round(tot / 1000, 2), "por_categoria_%": {k: round(100 * v / tot, 1) for k, v in sorted(por.items(), key=lambda x: -x[1])},
            "top10_ms": {k: round(v / 1000, 2) for k, v in sorted(top.items(), key=lambda x: -x[1])[:10]}}
for nombre in ("voz_5s", "ventana_5min"):
    inp = proc.apply_transcription_request(casos[nombre], language="es").to("cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        res[nombre]["kernels_encoder"] = perfil(lambda: enc(inp["input_features"], attention_mask=inp["attention_mask"]))
        kw = {k: v for k, v in inp.items() if k != "audio_chunk_index"}
        res[nombre]["kernels_generate"] = perfil(lambda: model.generate(**kw, max_new_tokens=448))
    print(nombre, "kernels", json.dumps(res[nombre]["kernels_encoder"]["por_categoria_%"]), flush=True)
res["vram_pico_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
res["pesos_mib"] = round(sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20)
res["params_M"] = {"encoder": round(sum(p.numel() for p in enc.parameters()) / 1e6), "decoder": round(sum(p.numel() for p in dec.parameters()) / 1e6),
                   "total": round(sum(p.numel() for p in model.parameters()) / 1e6)}
json.dump(res, open(sys.argv[1], "w"), ensure_ascii=False, indent=1); print("listo")
