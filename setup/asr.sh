#!/usr/bin/env bash
# env asr (s02, s03a): uv venv envs/asr, Python 3.12, torch 2.8.0+cu128, qwen-asr (transformers
# backend, torch SDPA, no flash-attn), syncedlyrics, jiwer, then the smoke test (setup/smoke/asr.py:
# Qwen3-ASR-1.7B on the smoke Lead, Qwen3-ForcedAligner-0.6B on the smoke Dry lead -> Words).
# Weights: setup/PINS.md "Downloads" -> $VM_MODELS/hf/Qwen/. Pins: setup/PINS.md.
# Usage: setup/asr.sh [--skip-install]
source "$(dirname "$0")/common.sh"

ENV="$ROOT/envs/asr"
PY="$ENV/bin/python"

require_fixture
# The smoke test reads the sep smoke test's Lead and Dry lead: fail before installing anything.
for f in 01_lead.wav 01_lead_dry.wav; do
  if [[ ! -f "$ROOT/work/_smoke/$f" ]]; then
    echo "error: $ROOT/work/_smoke/$f is missing: run setup/sep.sh first" >&2
    exit 1
  fi
done

if [[ "${1:-}" != "--skip-install" ]]; then
  "$ROOT/setup/download_models.sh"

  [[ -x "$PY" ]] || uv venv "$ENV" --python 3.12
  uv pip install --python "$PY" --index-url "$TORCH_INDEX" \
    "torch==$TORCH_VERSION" "torchaudio==$TORCHAUDIO_VERSION"
  uv pip install --python "$PY" -r "$ROOT/setup/asr.requirements.txt"
  freeze_env asr
fi

check_torch_cuda "$PY"

"$PY" "$ROOT/setup/smoke/asr.py"
