#!/usr/bin/env bash
# Fetch the pinned model files listed in the "Downloads" table of setup/PINS.md into $VM_MODELS.
# Present files are not fetched again; every file's SHA-256 is checked against the pin on each run.
source "$(dirname "$0")/common.sh"
cd "$ROOT" && uv run --quiet python -m vm.models
