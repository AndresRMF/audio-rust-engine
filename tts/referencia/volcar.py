"""Referencia para verificar el motor Rust de Higgs: corre el Higgs de PyTorch de la plataforma (tts_engines/higgs.py)
con una voz y una frase, semilla fija, y guarda todo lo que el motor nuevo debe reproducir.

  python volcar.py salida_dir [voz] [texto]      (env `audio`)

Guarda en salida_dir/:
  ref.safetensors  ids (prompt, -100 = cuadro de audio), ref (códigos con retardo de la voz [Tr, 8]),
                   entrada (códigos que entran en cada paso [N, 8]), logits (logits de audio de cada paso [N, 8, 1026]),
                   forzado (logits de audio con todo en UNA pasada, misma secuencia [N, 8, 1026])
  ref.json         texto, texto de la voz, ms por paso medidos
  ref.wav          lo que sale (para escuchar)
"""
import json, sys, time
from pathlib import Path

import soundfile as sf
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parent))
from higgs_pytorch import BOC, EOC, PLACEHOLDER, SR, Higgs, _sample, _State, undelay  # noqa: E402

salida = Path(sys.argv[1]); salida.mkdir(parents=True, exist_ok=True)
voz = sys.argv[2] if len(sys.argv) > 2 else "my_voice"
texto = sys.argv[3] if len(sys.argv) > 3 else ("Buenas tardes, señor. El motor de transcripción ya atiende varios pedidos a la vez, "
                                               "y ahora vamos a escribir uno propio para la voz.")
vdir = Path("voices") / voz
meta = json.loads((vdir / "voice.json").read_text())
ref_text = meta.get("text") or meta.get("ref_text") or ""
data, sr = sf.read(str(vdir / "ref.wav"), dtype="float32", always_2d=True)
wav = torch.from_numpy(data.mean(1))

m = Higgs(str(Path("models/higgs-tts-3-4b")), device="cuda")
torch.manual_seed(1234); torch.cuda.manual_seed(1234)
with torch.inference_mode():
    ref = m._ref_codes(wav, sr)
    ids = [m.ids["tts"]]
    if ref_text.strip():
        ids += [m.ids["ref_text"]] + m.tok.encode(ref_text.strip(), add_special_tokens=False).ids
    ids += [m.ids["ref_audio"]] + [PLACEHOLDER] * ref.shape[0]
    ids += [m.ids["text"]] + m.tok.encode(texto.strip(), add_special_tokens=False).ids + [m.ids["audio"]]
    t = torch.tensor(ids, device=m.device)
    mask = t == PLACEHOLDER
    def incrustar(t, mask, ref):
        e = m.backbone.model.embed_tokens(t.clamp_min(0).view(1, -1))
        e[0, mask] = m.audio.embed(ref.to(m.device)).to(e.dtype)
        return e
    emb = incrustar(t, mask, ref)
    out = m.backbone.model(inputs_embeds=emb, use_cache=True)
    past, hidden = out.past_key_values, out.last_hidden_state[:, -1]
    st, rows, entradas, logs, tiempos = _State(m.n), [], [], [], []
    for _ in range(2048):
        lo = m.audio.logits(hidden)[0].float()
        logs.append(lo.cpu())
        codes = _sample(lo, 1.0, 0.95, 50).long()
        if st.warmup < m.n:
            codes[st.warmup + 1:] = BOC
            st.warmup += 1
        elif st.countdown is not None:
            st.countdown -= 1
            st.done = st.countdown <= 0
        elif int(codes[0]) == EOC:
            st.countdown = max(0, m.n - 2)
            st.done = m.n <= 2
        rows.append(codes.cpu())
        if st.done:
            break
        entradas.append(codes.cpu())
        torch.cuda.synchronize(); t0 = time.perf_counter()
        nxt = m.audio.embed(codes.view(1, 1, -1)).to(emb.dtype)
        out = m.backbone.model(inputs_embeds=nxt, past_key_values=past, use_cache=True)
        past, hidden = out.past_key_values, out.last_hidden_state[:, -1]
        torch.cuda.synchronize(); tiempos.append((time.perf_counter() - t0) * 1e3)
    entrada = torch.stack(entradas) if entradas else torch.zeros((0, m.n), dtype=torch.long)
    # todo en una pasada: prompt + cuadros que entraron, logits de audio en las posiciones que predicen cada paso
    t2 = torch.cat([t, torch.full((entrada.shape[0],), PLACEHOLDER, device=m.device)])
    mask2 = t2 == PLACEHOLDER
    todos = torch.cat([ref, entrada]).to(m.device)
    emb2 = incrustar(t2, mask2, todos)
    h2 = m.backbone.model(inputs_embeds=emb2).last_hidden_state[0, len(ids) - 1:]
    forzado = m.audio.logits(h2).float().cpu()
    codes = undelay(torch.stack(rows)).clamp(0, BOC - 1)
    onda = m.decode(codes)

save_file({"ids": torch.tensor(ids, dtype=torch.int64), "ref": ref.to(torch.int64).contiguous(),
           "entrada": entrada.to(torch.int64).contiguous(), "logits": torch.stack(logs).contiguous(),
           "forzado": forzado.contiguous()}, str(salida / "ref.safetensors"))
sf.write(str(salida / "ref.wav"), onda.numpy(), SR)
tt = sorted(tiempos)
(salida / "ref.json").write_text(json.dumps({"voz": voz, "texto": texto, "ref_text": ref_text, "prompt": len(ids),
    "pasos": len(rows), "ms_paso_mediana": tt[len(tt) // 2], "audio_s": len(onda) / SR}, ensure_ascii=False, indent=1))
d = (forzado - torch.stack(logs)[: forzado.shape[0]]).abs().max().item()
print(f"prompt {len(ids)} (voz {ref.shape[0]} cuadros), {len(rows)} pasos, {tt[len(tt)//2]:.1f} ms/paso, "
      f"{len(onda)/SR:.1f} s de audio; incremental vs una pasada: máx {d:.3f}")
