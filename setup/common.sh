# Shared setup, sourced by every setup/<env>.sh:  source "$(dirname "$0")/common.sh"
# Sets ROOT and the model caches (same values as vm/paths.py model_env() for stage subprocesses):
#   VM_MODELS (default ~/vm-models), HF_HOME=$VM_MODELS/hf, TORCH_HOME=$VM_MODELS/torch.
# Helpers: check_torch_cuda, require_fixture (exit 1 if eval/fixtures/short.wav is missing), checkout_pinned, freeze_env.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export VM_MODELS="${VM_MODELS:-$HOME/vm-models}"
export HF_HOME="$VM_MODELS/hf"
export TORCH_HOME="$VM_MODELS/torch"
export UV_LINK_MODE=copy
mkdir -p "$VM_MODELS" "$HF_HOME" "$TORCH_HOME"

TORCH_VERSION="2.8.0"
TORCHAUDIO_VERSION="2.8.0"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"

# Fail early (exit 1) with a message saying where to put the clip.
require_fixture() {
  (cd "$ROOT" && uv run --quiet python -m vm.smoke check-fixture) >/dev/null
}

# checkout_pinned <url> <tag-or-empty> <commit> <dir>: clone once, then insist on the exact commit.
checkout_pinned() {
  local url="$1" tag="$2" commit="$3" dir="$4"
  if [[ ! -d "$dir/.git" ]]; then
    if [[ -n "$tag" ]]; then
      git clone --depth 1 --branch "$tag" "$url" "$dir"
    else
      git clone "$url" "$dir" && git -C "$dir" checkout --detach "$commit"
    fi
  fi
  local got
  got="$(git -C "$dir" rev-parse HEAD)"
  if [[ "$got" != "$commit" ]]; then
    echo "error: $dir is at $got, expected $commit ${tag:+($tag)}; delete the clone and rerun" >&2
    exit 1
  fi
}

# freeze_env <env>: record what is installed in envs/<env> as setup/<env>.freeze.txt.
freeze_env() {
  uv pip freeze --python "$ROOT/envs/$1/bin/python" > "$ROOT/setup/$1.freeze.txt"
}

# check_torch_cuda <python>: the env has the cu128 torch build and sees the GPU.
check_torch_cuda() {
  "$1" - <<'PYEOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
assert torch.version.cuda == "12.8", "expected the PyTorch CUDA 12.8 build"
assert torch.cuda.is_available(), "PyTorch cannot see the GPU"
PYEOF
}
