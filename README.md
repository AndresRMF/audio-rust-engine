# Audio Rust Engine

Hand-written inference engines in **Rust + CUDA** for two open speech models, built to replace their PyTorch
servers in a local, single-GPU voice assistant:

| Folder | Model | What it does |
|---|---|---|
| `asr/` | Cohere Transcribe 2B | speech-to-text, concurrent batching, word timestamps (CTC alignment) |
| `tts/` | Higgs TTS 3 (Qwen3-4B backbone + audio codec) | text-to-speech with voice cloning: int8 weights, continuous batching (8 slots), streaming, own codec decoder |

Both load the original `.safetensors` weights (nothing was retrained) and were checked step by step against the
PyTorch reference.

> This is a **snapshot** of a personal project, published as a portfolio piece. It is not maintained and it is not a
> drop-in library. The design notes, measurements and the reading guide are in Spanish (`GUIA.md`, `asr/LEEME.md`,
> `tts/LEEME.md`).

## How it is built

- **candle** (Hugging Face's Rust tensor library) to load weights and for the rarely-run paths (prefill, references).
- **cuBLAS** for large matrix multiplications.
- **Own CUDA kernels** (`*.cu`, compiled to PTX by `build.rs`) for everything else: fused norm/RoPE/attention,
  small-batch GEMV, int8 weight-only GEMV and tensor-core (WMMA) w8a16 prefill, the audio codec convolutions.
- The whole decode step is captured as a **CUDA graph**: one launch per step instead of ~400.
- Plain `std` HTTP servers (no async runtime): a GPU thread with a priority queue, chunked streaming of PCM audio.

## Results (RTX 5000 Ada, sm_89)

**Speech-to-text** (vs. `transformers` + `torch.compile`):

| | Rust engine | PyTorch |
|---|---|---|
| Startup | 0.9 s | several minutes (compilation) |
| 5 s voice command | 60 ms | 74–250 ms |
| 12 min file | 3.3 s, WER 2.69 % | 5.0 s, WER 3.02 % |

**Text-to-speech** (vs. the PyTorch server, one request at a time, ~1.8× real time):

| | Rust engine (int8) |
|---|---|
| Decode step, batch 1 | 10.7 ms at 2,500 tokens of context (PyTorch: 23.1 ms at 482) |
| First audio, 1 voice | 0.25 s |
| 16 concurrent voices | 18.8× real time in total, no gaps |
| int8 error vs. PyTorch | KL 0.015 (PyTorch vs. itself: 0.042) |

Together with an LLM served by llama.cpp, the full voice loop (VAD → ASR → LLM streaming → TTS streaming) reaches
the first audio of the reply ~0.55 s after the user stops speaking.

## Build

```bash
export PATH=$HOME/.cargo/bin:/usr/local/cuda-12.8/bin:$PATH CUDA_COMPUTE_CAP=89
cd asr/motor && cargo build --release     # binary: motor  (servidor [port])
cd tts/motor && cargo build --release     # binary: motor-tts  (servidor [port])
```

Model paths are constants that point to `models/cohere-transcribe-2b` and `models/higgs-tts-3-4b` (relative to the
working directory); download the weights from Hugging Face. The TTS voice encoder and the reference scripts in
`tts/referencia/` use the PyTorch implementation in `tts/referencia/higgs_pytorch.py`. Weights and audio are not
included.

## License

The code in this repository is released under the [MIT License](LICENSE).

The model weights are **not** included and are not covered by this license. Cohere Transcribe and Higgs TTS are
distributed by their authors under their own licenses; anyone who downloads them must follow those terms.
