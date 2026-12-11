# Pins

Upstream repo commits and checkpoint SHA-256s actually installed (filled in phase 1).

## Repos (third_party/)

| Repo | URL | Commit | Date |
| --- | --- | --- | --- |
| UltraSinger (baseline, tag v0.0.13; date = commit date) | https://github.com/rakuri255/UltraSinger | 8317001c28592f0cb7e062f129da0c8c6c0df2d0 | 2026-12-02 |

## Checkpoints ($VM_MODELS)

| Stage | File | SHA-256 |
| --- | --- | --- |

## UltraSinger baseline venv

`third_party/UltraSinger/.venv`: upstream `uv.lock` (`uv sync --frozen --extra linux`), Python 3.12,
then torch 2.8.0+cu128, torchvision 0.23.0+cu128, torchaudio 2.8.0+cu128 (a later plain `uv sync`
would revert these). Installed set: `setup/ultrasinger.freeze.txt`. Models download on first
run (Whisper large-v2, Demucs htdemucs, wav2vec2 aligner) to `$VM_MODELS/ultrasinger/`.
