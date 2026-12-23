"""Smoke test, env sep: the separation chain on eval/fixtures/short.wav -> work/_smoke/.

Run by setup/sep.sh with envs/sep/bin/python. Model-level (stages are still stubs, phase 1): the
chain (setup/smoke/sep_chain.py) runs each vocal model (HyperACE v2 vocals, becruily deux) and
keeps its stem as 01_vocals_<model>.wav, averages them into 01_vocals.wav (the ensemble Vocal stem),
splits that with the karaoke model into 01_lead.wav + 01_backing.wav (Lead energy share in
01_karaoke.json), and dereverbs the Lead into 01_lead_dry.wav (01_dereverb.json). Every stem has the
input's length and rate and is not silent (the Backing may be). Peak VRAM + runtime per model go to
setup/VRAM.md. Exit 1 on any failure.
"""
from __future__ import annotations

import sys
import tomllib
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sep_chain import (DEREVERB, KARAOKE, LEAD, LEAD_DRY, BACKING, ROOT, VOCALS, SepError,  # noqa: E402
                       run_chain, vocal_models)
from vm.smoke import SMOKE_DIR, VRAM_DOC, fixture, record_vram  # noqa: E402


def main() -> int:
    clip = fixture()
    with open(ROOT / "config.toml", "rb") as f:
        s01 = tomllib.load(f)["s01"]
    try:
        models = vocal_models(s01["vocal_models"])
        runs = run_chain(clip, SMOKE_DIR, models, int(s01["overlap"]))
    except SepError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1
    for r in runs:
        record_vram(VRAM_DOC, {"env": "sep", "model": r.model, "torch_peak_mib": r.torch_peak_mib,
                               "smi_peak_mib": r.smi_peak_mib, "runtime_s": r.runtime_s,
                               "audio_s": r.audio_s, "date": date.today().isoformat()})
    print(f"OK: sep smoke test passed ({' + '.join(m.name for m in models)} -> {VOCALS}; "
          f"{KARAOKE.name} -> {LEAD} + {BACKING}; {DEREVERB.name} -> {LEAD_DRY})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
