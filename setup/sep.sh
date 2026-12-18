#!/usr/bin/env bash
# env sep (s01): uv venv envs/sep, Python 3.11, torch 2.8.0+cu128, MSST at its pinned release with
# the HyperACE patch, then the smoke test (setup/smoke/sep.py: HyperACE v2 vocals + becruily deux,
# averaged into the Vocal stem, the becruily karaoke split into Lead + Backing, then
# DeReverb BS-RoFormer: Lead -> Dry lead). Pins: setup/PINS.md.
# Usage: setup/sep.sh [--skip-install]
source "$(dirname "$0")/common.sh"

MSST_URL="https://github.com/ZFTurbo/Music-Source-Separation-Training"
MSST_TAG="v1.0.24"
MSST_COMMIT="1ad1194b6f99aa367087e2ea9102d304cc46517b"
MSST="$ROOT/third_party/msst"
ENV="$ROOT/envs/sep"
PY="$ENV/bin/python"
HYPERACE="$VM_MODELS/sep/hyperace_v2_voc"

require_fixture

if [[ "${1:-}" != "--skip-install" ]]; then
  "$ROOT/setup/download_models.sh"

  checkout_pinned "$MSST_URL" "$MSST_TAG" "$MSST_COMMIT" "$MSST"
  # Local patch (PINS.md "Local patches"): new model type bs_roformer_hyperace + HyperACE's own model file.
  if git -C "$MSST" apply --check "$ROOT/setup/patches/msst-hyperace.patch" 2>/dev/null; then
    git -C "$MSST" apply "$ROOT/setup/patches/msst-hyperace.patch"
  elif ! git -C "$MSST" apply --reverse --check "$ROOT/setup/patches/msst-hyperace.patch" 2>/dev/null; then
    echo "error: setup/patches/msst-hyperace.patch neither applies nor is applied in $MSST" >&2
    exit 1
  fi
  cp "$HYPERACE/bs_roformer.py" "$MSST/models/bs_roformer/bs_roformer_hyperace.py"

  [[ -x "$PY" ]] || uv venv "$ENV" --python 3.11
  uv pip install --python "$PY" --index-url "$TORCH_INDEX" \
    "torch==$TORCH_VERSION" "torchaudio==$TORCHAUDIO_VERSION"
  uv pip install --python "$PY" -r "$ROOT/setup/sep.requirements.txt"
  freeze_env sep
fi

check_torch_cuda "$PY"

"$PY" "$ROOT/setup/smoke/sep.py"
