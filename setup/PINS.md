# Pins

Upstream repo commits and checkpoint SHA-256s actually installed (filled in phase 1).

## Repos (third_party/)

| Repo | URL | Commit | Date |
| --- | --- | --- | --- |
| UltraSinger (baseline, tag v0.0.13; date = commit date) | https://github.com/rakuri255/UltraSinger | 8317001c28592f0cb7e062f129da0c8c6c0df2d0 | 2026-12-02 |

## Checkpoints ($VM_MODELS)

| Stage | File | SHA-256 |
| --- | --- | --- |
| UltraSinger baseline | `ultrasinger/hf` Systran/faster-whisper-large-v2 @ f0fe8156 `model.bin` | bf2a9746382e1aa7ffff6b3a0d137ed9edbd9670c3b87e5d35f5e85e70d0333a |
| UltraSinger baseline | `ultrasinger/hf` adefossez/HTDemucs @ cbc8a9b1 `955717e8.safetensors` | d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd |
| UltraSinger baseline | `ultrasinger/torch` `wav2vec2_fairseq_base_ls960_asr_ls960.pth` (English aligner) | 488fd4f16de84438ffc945334278c1b9fb9b7159a806c1080b16111a958c945d |

## UltraSinger baseline venv

`third_party/UltraSinger/.venv`: upstream `uv.lock` (`uv sync --frozen --extra linux`), Python 3.12,
then torch 2.8.0+cu128, torchvision 0.23.0+cu128, torchaudio 2.8.0+cu128 (a later plain `uv sync`
would revert these). Installed set: `setup/ultrasinger.freeze.txt`. Models download on first
run to `$VM_MODELS/ultrasinger/`; other languages pull their own wav2vec2 aligner on first use
(add its hash here). The pyannote VAD and SwiftF0 weights ship inside the pip packages (freeze).
