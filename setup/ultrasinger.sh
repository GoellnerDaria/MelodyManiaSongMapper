#!/usr/bin/env bash
# UltraSinger baseline (phase 0): clone the pinned release into third_party/UltraSinger, build its own
# uv venv with CUDA torch, and smoke-check it. Not a stage env (no envs.toml entry).
# Usage: setup/ultrasinger.sh [--skip-install]
# Pinned commit and date: setup/PINS.md. Run command line: eval/baselines/ultrasinger/README.md.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TAG="v0.0.13"
COMMIT="8317001c28592f0cb7e062f129da0c8c6c0df2d0"
REPO="https://github.com/rakuri255/UltraSinger"
DIR="$ROOT/third_party/UltraSinger"
export UV_LINK_MODE=copy

if [[ "${1:-}" != "--skip-install" ]]; then
  if [[ ! -d "$DIR/.git" ]]; then
    git clone --depth 1 --branch "$TAG" "$REPO" "$DIR"
  fi
  got_commit="$(git -C "$DIR" rev-parse HEAD)"
  if [[ "$got_commit" != "$COMMIT" ]]; then
    echo "error: $DIR is at $got_commit, expected $COMMIT ($TAG); delete the clone and rerun" >&2
    exit 1
  fi
  # Upstream's install/CUDA/linux_cuda_gpu.sh, with --frozen so uv.lock is honoured.
  # Python 3.12 as in upstream's Dockerfile: on 3.13 pydub fails (audioop was removed).
  (cd "$DIR" && uv sync --frozen --extra linux --python 3.12)
  uv pip install --python "$DIR/.venv/bin/python" --force-reinstall --no-deps \
    --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0
  # uv.lock no longer describes the venv after the torch swap: record what is actually installed.
  uv pip freeze --python "$DIR/.venv/bin/python" > "$ROOT/setup/ultrasinger.freeze.txt"
fi

"$DIR/.venv/bin/python" - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
assert torch.version.cuda == "12.8", "expected the PyTorch CUDA 12.8 build"
assert torch.cuda.is_available(), "PyTorch cannot see the GPU"
EOF

# Import check: UltraSinger and the libraries behind its default models.
(cd "$DIR/src" && "$DIR/.venv/bin/python" -c \
  'import UltraSinger, whisperx, demucs, swift_f0; print("imports ok")')

# Smoke check: one run on the fixture clip, format 1.0.0, GPU, default models.
fixture="$(cd "$ROOT" && uv run --quiet python -c \
  'import tomllib; print(tomllib.load(open("config.toml","rb"))["eval"]["fixture_audio"])')"
[[ "$fixture" = /* ]] || fixture="$ROOT/$fixture"
if [[ ! -f "$fixture" ]]; then
  echo "SKIP smoke run: fixture audio $fixture is missing (see eval/fixtures/README.md)"
  exit 0
fi

out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
"$ROOT/eval/baselines/ultrasinger/run.sh" "$fixture" "$out"
txt="$(find "$out" -name '*.txt' ! -name '*[Kk]araoke*' | head -n 1)"
if [[ -z "$txt" ]]; then
  echo "FAIL: UltraSinger wrote no chart under $out" >&2
  exit 1
fi
if ! head -n 1 "$txt" | grep -qx '#VERSION:1.0.0'; then
  echo "FAIL: $txt does not start with #VERSION:1.0.0" >&2
  exit 1
fi
(cd "$ROOT" && uv run --quiet python -c '
import sys
from vm.ultrastar import read, validate
problems = validate(read(sys.argv[1]))
# Informational only: chart quality is what the baseline measures, not a smoke failure.
print(f"parsed {sys.argv[1]}: {len(problems)} validation problem(s)")
for p in problems[:10]:
    print("  ", p)
' "$txt")
echo "OK: UltraSinger smoke run passed"
