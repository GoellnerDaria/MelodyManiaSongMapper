#!/usr/bin/env bash
# Run the pinned UltraSinger on one audio file with the baseline settings.
# Usage: eval/baselines/ultrasinger/run.sh <audio> <output dir>
set -euo pipefail
[[ $# -eq 2 ]] || { echo "usage: $0 <audio> <output dir>" >&2; exit 2; }
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
DIR="$ROOT/third_party/UltraSinger"
VM_MODELS="${VM_MODELS:-$HOME/vm-models}"
audio="$(realpath "$1")"
out="$(mkdir -p "$2" && realpath "$2")"
# Model downloads (Whisper, wav2vec2 aligners, Demucs) go to $VM_MODELS, not ~/.cache.
export HF_HOME="$VM_MODELS/ultrasinger/hf"
export TORCH_HOME="$VM_MODELS/ultrasinger/torch"
# UltraSinger silently falls back to CPU; the baseline is defined as a GPU run.
"$DIR/.venv/bin/python" -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else "error: no CUDA")'
cd "$DIR/src"
exec "$DIR/.venv/bin/python" UltraSinger.py -i "$audio" -o "$out" \
  --format_version 1.0.0 --metadata_source tags
