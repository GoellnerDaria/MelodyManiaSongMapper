#!/usr/bin/env bash
# env misc (s00, s05-s08): uv venv envs/misc, Python 3.11, torch 2.8.0+cu128, onnxruntime-gpu
# (CUDA 12), beat-this, pesto-pitch and the pure-python stage packages, then the smoke test
# (setup/smoke/misc.py: RMVPE ONNX + PESTO on the smoke Dry lead, Beat This! final0 on the clip).
# Stage env only: dev tooling stays in the root uv project. Pins: setup/PINS.md.
# Usage: setup/misc.sh [--skip-install]
source "$(dirname "$0")/common.sh"

ENV="$ROOT/envs/misc"
PY="$ENV/bin/python"

require_fixture
# The smoke test reads the sep smoke test's Dry lead: fail before installing anything if it is missing.
if [[ ! -f "$ROOT/work/_smoke/01_lead_dry.wav" ]]; then
  echo "error: $ROOT/work/_smoke/01_lead_dry.wav is missing: run setup/sep.sh first" >&2
  exit 1
fi

if [[ "${1:-}" != "--skip-install" ]]; then
  "$ROOT/setup/download_models.sh"

  [[ -x "$PY" ]] || uv venv "$ENV" --python 3.11
  uv pip install --python "$PY" --index-url "$TORCH_INDEX" \
    "torch==$TORCH_VERSION" "torchaudio==$TORCHAUDIO_VERSION"
  uv pip install --python "$PY" -r "$ROOT/setup/misc.requirements.txt"
  freeze_env misc
fi

check_torch_cuda "$PY"
"$PY" - <<'PYEOF'
import onnxruntime as ort
print("onnxruntime", ort.__version__, "providers", ort.get_available_providers())
assert "CUDAExecutionProvider" in ort.get_available_providers(), "onnxruntime-gpu has no CUDA provider"
PYEOF

"$PY" "$ROOT/setup/smoke/misc.py"
