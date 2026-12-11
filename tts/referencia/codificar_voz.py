"""Voz de referencia (wav) → códigos [T, 8] del códec de Higgs (safetensors, clave «codigos»), env `audio`.
El motor Rust lo llama UNA vez por voz y guarda el resultado (el codificador usa HuBERT: queda en PyTorch por ahora).
  python codificar_voz.py voz.wav salida.safetensors
"""
import sys
from pathlib import Path

import soundfile as sf
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parent))
from higgs_pytorch import Higgs  # noqa: E402

h = Higgs.__new__(Higgs)
h.dir, h.device = Path("models/higgs-tts-3-4b"), torch.device("cuda")
h.codec = h._load_codec()
data, sr = sf.read(sys.argv[1], dtype="float32", always_2d=True)
codes = h.encode(torch.from_numpy(data.mean(1)), sr)
save_file({"codigos": codes.to(torch.int64).contiguous()}, sys.argv[2])
print(f"{codes.shape[0]} cuadros")
