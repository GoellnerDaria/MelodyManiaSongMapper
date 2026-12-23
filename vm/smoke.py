"""Shared helpers for the model-level smoke tests in setup/smoke/<env>.py (phase 1).

Stdlib only (vm/ has no torch): the env smoke scripts import it with the repo root on sys.path;
the GPU meter `Peak` lives in setup/smoke/peak.py. Smoke tests run in pipeline order and write into work/_smoke/.

    python -m vm.smoke check-fixture     # exit 1 with a message if short.wav is missing
"""
from __future__ import annotations

import sys
import tomllib
from pathlib import Path

from vm.paths import ROOT, WORK_ROOT

SMOKE_DIR = WORK_ROOT / "_smoke"
VRAM_DOC = ROOT / "setup" / "VRAM.md"
VRAM_HEADER = ("| Env | Model | torch peak MiB | nvidia-smi peak MiB | runtime s | audio s | date |\n"
               "| --- | --- | --- | --- | --- | --- | --- |")
VRAM_KEYS = ("env", "model", "torch_peak_mib", "smi_peak_mib", "runtime_s", "audio_s", "date")
VRAM_INTRO = """# VRAM and runtime per model

Written by the smoke tests (`setup/smoke/<env>.py`) on `eval/fixtures/short.wav`, one row per model;
a rerun replaces the row. Peaks and runtime cover model build, checkpoint load and inference. *torch peak* = `torch.cuda.max_memory_allocated()`; *nvidia-smi peak* =
the highest `used_memory` of the smoke process sampled every 50 ms (includes the CUDA context and
the caching allocator's reserve; onnxruntime models only show up here). Rows naming an issue come
from eval runners on full songs instead: peak maxima, runtime and audio summed over the songs.
"""


def fixture(config: Path | None = None, root: Path = ROOT) -> Path:
    """Path of the smoke fixture clip; exit 1 with a clear message if it is missing."""
    with open(config or root / "config.toml", "rb") as f:
        rel = tomllib.load(f)["eval"]["fixture_audio"]
    p = Path(rel) if Path(rel).is_absolute() else root / rel
    if not p.is_file():
        print(f"error: smoke fixture {p} is missing. Put a ~20 s clip with lead vocals there "
              f"(a 20 s clip you own, cut from a dev Reference; see eval/fixtures/README.md), "
              f"or point [eval] fixture_audio in config.toml at it.", file=sys.stderr)
        raise SystemExit(1)
    return p


def require_input(path: Path, env: str) -> Path:
    """An input written by an earlier smoke test in the chain; exit 1 if it is missing."""
    if not Path(path).is_file():
        print(f"error: {path} is missing: run setup/{env}.sh first", file=sys.stderr)
        raise SystemExit(1)
    return Path(path)


def record_vram(doc: Path, row: dict) -> None:
    """Insert or replace the (env, model) row of the VRAM table."""
    doc = Path(doc)
    line = "| " + " | ".join(str(row[k]) for k in VRAM_KEYS) + " |"
    key = f"| {row['env']} | {row['model']} |"
    text = doc.read_text(encoding="utf-8") if doc.exists() else VRAM_INTRO + "\n" + VRAM_HEADER + "\n"
    lines = text.splitlines()
    for i, old in enumerate(lines):
        if old.startswith(key):
            lines[i] = line
            break
    else:
        last = max(i for i, l in enumerate(lines) if l.startswith("|"))
        lines.insert(last + 1, line)
    doc.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    if argv == ["check-fixture"]:
        print(fixture())
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
