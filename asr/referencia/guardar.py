"""Referencia («oráculo») para el motor en Rust: la salida de cada etapa de Cohere Transcribe 2B (transformers, bf16, GPU),
guardada en safetensors por caso. El motor tiene que igualarla etapa por etapa (tolerancia de bf16).

Sin dither (el extractor por omisión suma ruido de 1e-5 con el generador de torch, imposible de copiar bit a bit en Rust;
su efecto en el texto es nulo). Casos: voz de 5 s, voz de 30 s y 70 s (dos trozos de ≤ 35 s, con relleno en el lote).
Uso: gpu-reservar manual "referencia asr" --gpu 0 -- <venv>/python -I guardar.py"""
import json, os
import numpy as np, torch, librosa
from safetensors.torch import save_file
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

MID = "models/cohere-transcribe-2b"
WAV = "samples/long_70s.wav"
OUT = os.path.dirname(os.path.abspath(__file__))
SR = 16000
CAPAS = [0, 1, 2, 8, 23, 24, 35, 47]   # 8 = la que lee la cabeza de tiempos (CTC), 24 = la de bordes de palabra

proc = AutoProcessor.from_pretrained(MID)
proc.feature_extractor.dither = 0.0
model = AutoModelForSpeechSeq2Seq.from_pretrained(MID, dtype=torch.bfloat16).to("cuda").eval()
enc = model.model.encoder
A = librosa.load(WAV, sr=SR)[0]
casos = {"voz_5s": A[SR * 20:SR * 25], "voz_30s": A[SR * 60:SR * 90], "largo_70s": A[SR * 100:SR * 170]}
f32 = lambda t: t.detach().float().contiguous().cpu()

indice = {}
for nombre, audio in casos.items():
    t = {"audio": torch.from_numpy(np.ascontiguousarray(audio))}
    inp = proc.apply_transcription_request(audio, language="es")
    t["input_features"] = f32(inp["input_features"]); t["attention_mask"] = inp["attention_mask"].to(torch.int64).contiguous()
    t["decoder_input_ids"] = inp["decoder_input_ids"].to(torch.int64).contiguous()
    g = inp.to("cuda", dtype=torch.bfloat16)
    kw = {k: v for k, v in g.items() if k != "audio_chunk_index"}
    capturas = {}
    hooks = [enc.subsampler.register_forward_hook(lambda m, a, o: capturas.__setitem__("enc.subsampler", f32(o)))]
    for i in CAPAS:
        hooks.append(enc.layers[i].register_forward_hook(lambda m, a, o, i=i: capturas.__setitem__(f"enc.layer{i:02d}", f32(o[0] if isinstance(o, tuple) else o))))
    with torch.inference_mode():
        eo = enc(g["input_features"], attention_mask=g["attention_mask"])
        for h in hooks: h.remove()
        t.update(capturas)
        t["enc.out"] = f32(eo.last_hidden_state); t["enc.out_mask"] = eo.attention_mask.to(torch.int64).contiguous().cpu()
        t["proyector"] = f32(model.model.multi_modal_projector(eo.last_hidden_state))
        out = model.generate(**kw, max_new_tokens=448, return_alignment_logits=True)
        seq = out.sequences
        t["tokens"] = seq.to(torch.int64).contiguous().cpu()
        # logits con la secuencia completa de una vez (teacher forcing): lo que el decodificador debe dar en cada paso
        dmask = (seq != proc.tokenizer.pad_token_id).long()
        lo = model(input_features=g["input_features"], attention_mask=g["attention_mask"], decoder_input_ids=seq,
                   decoder_attention_mask=dmask).logits
        t["logits"] = f32(lo)
        al = out.alignment_logits
        for k in ("word_boundary_logits", "word_timestamp_logits"):
            v = getattr(al, k, None) if not isinstance(al, dict) else al.get(k)
            if v is not None: t[f"alineacion.{k}"] = f32(v)
    txt = proc.decode(seq, skip_special_tokens=True)
    texto = proc.decode(seq, skip_special_tokens=True, audio_chunk_index=inp["audio_chunk_index"])[0]
    palabras = proc.align_word_timestamps(txt, al, g["attention_mask"], language="es", audio_chunk_index=inp["audio_chunk_index"])[0]
    save_file(t, os.path.join(OUT, f"{nombre}.safetensors"))
    meta = {"texto": texto, "textos_por_trozo": txt, "audio_chunk_index": inp["audio_chunk_index"],
            "palabras": palabras["chunks"], "prompt_tokens": proc.tokenizer.convert_ids_to_tokens(t["decoder_input_ids"][0].tolist()),
            "formas": {k: list(v.shape) for k, v in t.items()}, "dtype_modelo": "bfloat16", "dither": 0.0}
    json.dump(meta, open(os.path.join(OUT, f"{nombre}.json"), "w"), ensure_ascii=False, indent=1, default=list)
    indice[nombre] = {"texto": texto[:100], "MB": round(os.path.getsize(os.path.join(OUT, f"{nombre}.safetensors")) / 2**20, 1)}
    print(nombre, json.dumps(indice[nombre], ensure_ascii=False), flush=True)
json.dump(indice, open(os.path.join(OUT, "indice.json"), "w"), ensure_ascii=False, indent=1)
print("listo")
