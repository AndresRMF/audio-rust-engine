"""
Higgs TTS 3 (bosonai/higgs-tts-3-4b) en PyTorch puro — sin SGLang ni vLLM.

Corre en el env `audio` (transformers 5.x trae `HiggsAudioV2TokenizerModel`, el
códec). Basado en la ruta «native» del nodo de ComfyUI de Saganaki22
(github.com/Saganaki22/Higgs_v3-TTS-ComfyUI, MIT): aquí sin nada de ComfyUI.

El modelo, en cuatro piezas:
- **backbone** = un Qwen3-4B normal (`Qwen3ForCausalLM` de transformers);
- **embedding/cabeza de audio** = una matriz [8 × 1026, 2560] compartida: 8
  códigos por cuadro de audio (25 fps), sumados al entrar, 8 logits al salir;
- **patrón de retardo**: el códigobook c va c pasos atrasado (BOC antes, EOC
  después), así cada paso predice 8 códigos que dependen de los anteriores;
- **códec** (`HiggsAudioV2TokenizerModel`, 24 kHz) que viene DENTRO de los mismos
  pesos con el prefijo `tied.embedding.modality_embeddings.0.model.`.

Prompt de clonación:  <|tts|> <|ref_text|> texto_ref <|ref_audio|> [códigos ref]
                      <|text|> texto <|audio|>   → genera cuadros hasta EOC.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from torch import nn
from transformers import (HiggsAudioV2TokenizerConfig, HiggsAudioV2TokenizerModel,
                          Qwen3Config, Qwen3ForCausalLM)

BOC, EOC = 1024, 1025          # inicio / fin de códigos en cada codebook
STOP = -1
PLACEHOLDER = -100             # posición del prompt que lleva un cuadro de audio
SR = 24_000
CODEC_PREFIX = "tied.embedding.modality_embeddings.0.model."
CODEC_CONFIG = Path(__file__).with_name("higgs_codec_config.json")
RENAME = {   # nombre en el safetensors → nombre en nuestro módulo
    "tied.embedding.text_embedding.": "backbone.model.embed_tokens.",
    "body.layers.": "backbone.model.layers.",
    "body.norm.": "backbone.model.norm.",
    "tied.head.text_head.": "backbone.lm_head.",
    "tied.embedding.modality_embeddings.0.embedding.": "audio_emb.",
    "tied.head.modality_heads.0.": "audio_head.",
}


class FusedCodebooks(nn.Module):
    """Una sola matriz para los 8 codebooks; la cabeza comparte el peso."""

    def __init__(self, n: int, vocab: int, hidden: int):
        super().__init__()
        self.n, self.vocab = n, vocab
        self.weight = nn.Parameter(torch.empty(n * vocab, hidden))

    def embed(self, codes: torch.Tensor) -> torch.Tensor:          # [..., n] → [..., hidden]
        off = torch.arange(self.n, device=codes.device, dtype=codes.dtype) * self.vocab
        return F.embedding(codes + off, self.weight).sum(dim=-2)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:        # [B, hidden] → [B, n, vocab]
        return F.linear(hidden, self.weight).view(hidden.shape[0], self.n, self.vocab)


def delay(codes: torch.Tensor) -> torch.Tensor:
    """[T, n] → [T+n-1, n]: el codebook c empieza c pasos tarde."""
    t, n = codes.shape
    out = torch.full((t + n - 1, n), EOC, dtype=codes.dtype)
    for c in range(n):
        out[:c, c] = BOC
        out[c:c + t, c] = codes[:, c]
    return out


def undelay(delayed: torch.Tensor) -> torch.Tensor:
    l, n = delayed.shape
    t = l - (n - 1)
    return torch.stack([delayed[c:c + t, c] for c in range(n)], dim=1)


def _sample(logits: torch.Tensor, temperature: float, top_p: float, top_k: int) -> torch.Tensor:
    """[n, vocab] → [n], cada codebook por su cuenta."""
    if temperature <= 1e-5:
        return logits.argmax(-1)
    logits = logits / temperature
    if top_k > 0:
        kth = logits.topk(min(top_k, logits.shape[-1]), dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if 0 < top_p < 1:
        srt, idx = logits.sort(dim=-1, descending=True)
        drop = srt.softmax(-1).cumsum(-1) > top_p
        drop[:, 1:] = drop[:, :-1].clone()
        drop[:, 0] = False
        logits = logits.masked_fill(drop.scatter(-1, idx, drop), float("-inf"))
    return logits.softmax(-1).multinomial(1).squeeze(-1)


@dataclass
class _State:
    n: int
    warmup: int = 0                  # cuadros del arranque del patrón de retardo
    countdown: int | None = None     # tras EOC en el codebook 0, faltan n-2 cuadros
    done: bool = False


class Higgs:
    params = {"temperature": 1.0, "top_p": 0.95, "top_k": 50, "max_new_tokens": 2048}

    def __init__(self, model_dir: str, device: str = "cuda", dtype=torch.bfloat16):
        self.dir, self.device, self.dtype = Path(model_dir), torch.device(device), dtype
        cfg = json.loads((self.dir / "config.json").read_text())
        enc = cfg["audio_encoder_config"]
        tcfg = Qwen3Config(**cfg["text_config"])
        tcfg._attn_implementation = "sdpa"
        with torch.device("meta"):
            self.backbone = Qwen3ForCausalLM(tcfg)
            self.audio = FusedCodebooks(enc["num_codebooks"], enc["vocab_size"], enc["out_dim"])
        self.n = enc["num_codebooks"]
        self._load_weights()
        self.codec = self._load_codec()
        raw = Tokenizer.from_file(str(self.dir / "tokenizer.json"))
        added = {t.content: i for i, t in raw.get_added_tokens_decoder().items()}
        self.tok = raw
        self.ids = {k: added[f"<|{k}|>"] for k in ("tts", "ref_text", "ref_audio", "text", "audio")}
        self._ref_cache: dict[str, torch.Tensor] = {}

    # ---- carga ---------------------------------------------------------------
    def _tensors(self):
        idx = json.loads((self.dir / "model.safetensors.index.json").read_text())["weight_map"]
        for shard in sorted(set(idx.values())):
            with safe_open(str(self.dir / shard), framework="pt", device="cpu") as f:
                for k in f.keys():
                    yield k, f

    def _load_weights(self):
        mods = {"backbone": self.backbone, "audio_emb": self.audio, "audio_head": self.audio}
        loaded = 0
        for key, f in self._tensors():
            if key.startswith(CODEC_PREFIX):
                continue
            name = next((dst + key[len(src):] for src, dst in RENAME.items() if key.startswith(src)), None)
            if name is None:
                continue
            head, rest = name.split(".", 1)
            if head == "backbone":
                target, attr = self.backbone, rest
            else:                                    # audio_emb.weight / audio_head.weight
                target, attr = self.audio, rest
            mod = target
            *path, leaf = attr.split(".")
            for p in path:
                mod = getattr(mod, p)
            t = f.get_tensor(key).to(self.dtype)
            setattr(mod, leaf, nn.Parameter(t.to(self.device), requires_grad=False))
            loaded += 1
        # cabezas atadas: el lm_head del texto es el embedding (no se usa para audio)
        self.backbone.lm_head.weight = self.backbone.model.embed_tokens.weight
        rotary = self.backbone.model.rotary_emb
        self.backbone.model.rotary_emb = type(rotary)(self.backbone.config).to(self.device)
        left = [n for n, p in self.backbone.named_parameters() if p.is_meta]
        if left:
            raise RuntimeError(f"Higgs: faltaron {len(left)} pesos, p. ej. {left[:3]}")
        self.backbone.eval()
        self.loaded = loaded

    def _load_codec(self):
        cfg = json.loads(CODEC_CONFIG.read_text())
        for k in ("architectures", "transformers_version"):
            cfg.pop(k, None)
        model = HiggsAudioV2TokenizerModel(HiggsAudioV2TokenizerConfig(**cfg)).eval()
        state = {}
        for key, f in self._tensors():
            if key.startswith(CODEC_PREFIX):
                state[key[len(CODEC_PREFIX):]] = f.get_tensor(key)
        missing, _ = model.load_state_dict(state, strict=False)
        if len(missing) > len(state) // 2:
            raise RuntimeError(f"códec: {len(missing)} pesos sin cargar")
        return model.to(self.device, torch.float32).requires_grad_(False)

    # ---- audio ↔ códigos -------------------------------------------------------
    @torch.no_grad()
    def encode(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        """onda mono → códigos [T, n]."""
        import torchaudio
        wav = wav.float().view(1, 1, -1)
        if sr != SR:
            wav = torchaudio.functional.resample(wav, sr, SR)
        if wav.shape[-1] < SR:
            wav = F.pad(wav, (0, SR - wav.shape[-1]))
        codes = self.codec.encode(wav.to(self.device)).audio_codes          # [1, n, T]
        return codes[0].T.long().cpu()

    def _ref_codes(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        """Códigos (con retardo) de una muestra, guardados por contenido: el Estudio
        manda la MISMA voz en cada fragmento y codificarla cuesta ~0,3 s (medido)."""
        import hashlib
        key = hashlib.sha1(wav.numpy().tobytes() + str(sr).encode()).hexdigest()
        if key not in self._ref_cache:
            if len(self._ref_cache) >= 16:
                self._ref_cache.pop(next(iter(self._ref_cache)))
            self._ref_cache[key] = delay(self.encode(wav, sr))
        return self._ref_cache[key]

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        return self.codec.decode(codes.T.unsqueeze(0).to(self.device)).audio_values.view(-1).float().cpu()

    # ---- generación ---------------------------------------------------------------
    @torch.inference_mode()
    def synth(self, text: str, ref_wav: torch.Tensor | None = None, ref_sr: int = SR, ref_text: str = "",
              temperature: float = 1.0, top_p: float = 0.95, top_k: int = 50,
              max_new_tokens: int = 2048, seed: int | None = None) -> torch.Tensor:
        """→ onda mono float32 a 24 kHz."""
        if seed:
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
        ref = self._ref_codes(ref_wav, ref_sr) if ref_wav is not None else None
        ids = [self.ids["tts"]]
        if ref is not None:
            if ref_text.strip():
                ids += [self.ids["ref_text"]] + self.tok.encode(ref_text.strip(), add_special_tokens=False).ids
            ids += [self.ids["ref_audio"]] + [PLACEHOLDER] * ref.shape[0]
        ids += [self.ids["text"]] + self.tok.encode(text.strip(), add_special_tokens=False).ids + [self.ids["audio"]]

        t = torch.tensor(ids, device=self.device)
        mask = t == PLACEHOLDER
        emb = self.backbone.model.embed_tokens(t.clamp_min(0).view(1, -1))
        if ref is not None:
            emb[0, mask] = self.audio.embed(ref.to(self.device)).to(emb.dtype)
        out = self.backbone.model(inputs_embeds=emb, use_cache=True)
        past, hidden = out.past_key_values, out.last_hidden_state[:, -1]
        st, rows = _State(self.n), []
        for _ in range(max_new_tokens):
            codes = _sample(self.audio.logits(hidden)[0].float(), temperature, top_p, top_k).long()
            if st.warmup < self.n:                       # arranque: codebooks > i siguen en BOC
                codes[st.warmup + 1:] = BOC
                st.warmup += 1
            elif st.countdown is not None:
                st.countdown -= 1
                st.done = st.countdown <= 0
            elif int(codes[0]) == EOC:
                st.countdown = max(0, self.n - 2)
                st.done = self.n <= 2
            rows.append(codes.cpu())             # el paso que cierra también lleva códigos
            if st.done:
                break
            nxt = self.audio.embed(codes.view(1, 1, -1)).to(emb.dtype)
            out = self.backbone.model(inputs_embeds=nxt, past_key_values=past, use_cache=True)
            past, hidden = out.past_key_values, out.last_hidden_state[:, -1]
        if len(rows) < self.n:
            raise RuntimeError("Higgs no generó audio")
        delayed = torch.stack(rows)
        # si se cortó por max_new_tokens, cerrar el patrón de retardo con EOC
        if not st.done:
            delayed = torch.cat([delayed, torch.full((self.n - 1, self.n), EOC)], 0)
        codes = undelay(delayed).clamp(0, BOC - 1)
        return self.decode(codes)

    # ---- en lote --------------------------------------------------------------------
    @torch.inference_mode()
    def synth_batch(self, items: list[dict], temperature: float = 1.0, top_p: float = 0.95,
                    top_k: int = 50, max_new_tokens: int = 2048,
                    seed: int | None = None) -> list[torch.Tensor]:
        """Varios textos a la vez: `items` = [{text, ref_wav, ref_sr, ref_text}]. Un
        paso del modelo sirve a todas las filas; el paso está limitado por leer los
        pesos (8 GB por paso), así que cada fila extra casi no cuesta (medido 28-oct).

        Relleno a la IZQUIERDA + máscara de atención + posiciones desde la máscara: así
        el último token de cada fila queda alineado y la caché crece igual para todas.
        Cada fila tiene su máquina de parada; una que terminó sigue alimentándose (su
        salida se ignora) hasta que acaben todas."""
        if seed:
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
        embs = []
        for it in items:
            ref = self._ref_codes(it["ref_wav"], it.get("ref_sr", SR)) if it.get("ref_wav") is not None else None
            ids = [self.ids["tts"]]
            if ref is not None:
                if (it.get("ref_text") or "").strip():
                    ids += [self.ids["ref_text"]] + self.tok.encode(it["ref_text"].strip(), add_special_tokens=False).ids
                ids += [self.ids["ref_audio"]] + [PLACEHOLDER] * ref.shape[0]
            ids += [self.ids["text"]] + self.tok.encode(it["text"].strip(), add_special_tokens=False).ids + [self.ids["audio"]]
            t = torch.tensor(ids, device=self.device)
            e = self.backbone.model.embed_tokens(t.clamp_min(0))
            if ref is not None:
                e[t == PLACEHOLDER] = self.audio.embed(ref.to(self.device)).to(e.dtype)
            embs.append(e)
        b, lmax = len(embs), max(e.shape[0] for e in embs)
        emb = embs[0].new_zeros((b, lmax, embs[0].shape[-1]))
        mask = torch.zeros((b, lmax), dtype=torch.long, device=self.device)
        for i, e in enumerate(embs):
            emb[i, lmax - e.shape[0]:] = e
            mask[i, lmax - e.shape[0]:] = 1
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
        out = self.backbone.model(inputs_embeds=emb, attention_mask=mask, position_ids=pos, use_cache=True)
        past, hidden = out.past_key_values, out.last_hidden_state[:, -1]
        last = pos[:, -1:]
        states = [_State(self.n) for _ in range(b)]
        rows: list[list[torch.Tensor]] = [[] for _ in range(b)]
        for _ in range(max_new_tokens):
            logits = self.audio.logits(hidden).float()                     # [b, n, V]
            codes = _sample(logits.view(b * self.n, -1), temperature, top_p, top_k).view(b, self.n).long()
            host = codes.cpu()                                             # un solo sync por paso
            for i, st in enumerate(states):
                if st.done:
                    continue
                c = host[i]
                if st.warmup < self.n:
                    c[st.warmup + 1:] = BOC
                    st.warmup += 1
                elif st.countdown is not None:
                    st.countdown -= 1
                    st.done = st.countdown <= 0
                elif int(c[0]) == EOC:
                    st.countdown = max(0, self.n - 2)
                    st.done = self.n <= 2
                rows[i].append(c.clone())
            if all(st.done for st in states):
                break
            nxt = self.audio.embed(host.to(self.device).view(b, 1, self.n)).to(emb.dtype)
            mask = torch.cat([mask, mask.new_ones((b, 1))], dim=1)
            last = last + 1
            out = self.backbone.model(inputs_embeds=nxt, attention_mask=mask, position_ids=last,
                                      past_key_values=past, use_cache=True)
            past, hidden = out.past_key_values, out.last_hidden_state[:, -1]
        wavs = []
        for st, r in zip(states, rows):
            if len(r) < self.n:
                raise RuntimeError("Higgs no generó audio en una fila del lote")
            delayed = torch.stack(r)
            if not st.done:
                delayed = torch.cat([delayed, torch.full((self.n - 1, self.n), EOC)], 0)
            wavs.append(self.decode(undelay(delayed).clamp(0, BOC - 1)))
        return wavs
