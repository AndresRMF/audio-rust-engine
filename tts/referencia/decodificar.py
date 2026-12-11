"""Códigos [T, 8] (safetensors, clave «codigos») → wav 24 kHz con el códec de Higgs (env `audio`). Solo carga el códec.
  python decodificar.py codigos.safetensors salida.wav
"""
import sys
from pathlib import Path

import soundfile as sf
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).parent))
from higgs_pytorch import SR, Higgs  # noqa: E402

h = Higgs.__new__(Higgs)
h.dir, h.device = Path("models/higgs-tts-3-4b"), torch.device("cuda")
h.codec = h._load_codec()
for entrada, salida in zip(sys.argv[1::2], sys.argv[2::2]):
    c = load_file(entrada)["codigos"].long()
    onda = h.decode(c)
    sf.write(salida, onda.numpy(), SR)
    print(f"{salida}: {len(onda) / SR:.2f} s")
