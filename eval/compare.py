"""Compare two eval runs: per-metric deltas and per-song regressions.

    python eval/compare.py <run A> <run B> [--metric onset_pitch_f1] [--threshold 0.02]

Runs are folder names in eval/runs/ (a unique prefix or substring is enough); "latest" and "prev"
are the newest and second-newest runs. A is the baseline, B the candidate.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from metrics import DIRECTION, METRICS  # noqa: E402
from run import REFS, unreliable_reasons  # noqa: E402
from vm.config import load_config  # noqa: E402
from vm.jsonio import read_json  # noqa: E402

RUNS = ROOT / "eval" / "runs"


def resolve(name: str) -> Path:
    runs = sorted(p for p in RUNS.iterdir() if (p / "summary.json").exists()) if RUNS.exists() else []
    if name in ("latest", "prev"):
        k = 1 if name == "latest" else 2
        if len(runs) < k:
            sys.exit(f"not enough runs for '{name}'")
        return runs[-k]
    hits = [p for p in runs if p.name == name] or [p for p in runs if name in p.name]
    if len(hits) != 1:
        sys.exit(f"run '{name}': {len(hits)} matches in {RUNS}")
    return hits[0]


def num(v: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def per_song(run: Path) -> dict[str, dict]:
    with open(run / "per_song.csv", newline="") as f:
        return {r["song"]: r for r in csv.DictReader(f)}


def better(metric: str, delta: float) -> bool:
    return delta * DIRECTION.get(metric, 1) > 0


def reliability_tag(song: str, gap_limit_ms: float) -> str:
    meta_path = REFS / song / "meta.json"
    reasons = unreliable_reasons(read_json(meta_path), gap_limit_ms) if meta_path.exists() else []
    return f"  [less reliable: {'; '.join(reasons)}]" if reasons else ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--metric", default="onset_pitch_f1", help="metric for per-song regressions")
    ap.add_argument("--threshold", type=float, default=0.02)
    args = ap.parse_args(argv)

    ra, rb = resolve(args.a), resolve(args.b)
    sa, sb = (json.loads((r / "summary.json").read_text()) for r in (ra, rb))
    print(f"A: {ra.name}  (git {sa['git']}, config {sa['config']}, {sa['n_songs']} songs, "
          f"{sa['n_failed']} failed)")
    print(f"B: {rb.name}  (git {sb['git']}, config {sb['config']}, {sb['n_songs']} songs, "
          f"{sb['n_failed']} failed)\n")

    print(f"{'metric':24} {'A':>10} {'B':>10} {'delta':>10}")
    for m in METRICS:
        a, b = num(sa.get(m)), num(sb.get(m))
        d = b - a
        tag = "" if math.isnan(d) or abs(d) < 1e-9 else ("  +" if better(m, d) else "  -")
        print(f"{m:24} {a:10.4f} {b:10.4f} {d:+10.4f}{tag}")

    pa, pb = per_song(ra), per_song(rb)
    common = sorted(set(pa) & set(pb))
    regressions, newly_failed = [], []
    for s in common:
        if pb[s]["error"] and not pa[s]["error"]:
            newly_failed.append((s, pb[s]["error"]))
            continue
        a, b = num(pa[s].get(args.metric)), num(pb[s].get(args.metric))
        d = b - a
        if not math.isnan(d) and abs(d) >= args.threshold and not better(args.metric, d):
            regressions.append((s, a, b, d))
    # octave errors must never rise on any song (fine-tune acceptance rule)
    octave_up = [s for s in common if num(pb[s].get("octave_error_rate")) >
                 num(pa[s].get("octave_error_rate")) + 1e-9]

    print(f"\nper-song regressions in {args.metric} (|delta| >= {args.threshold}): {len(regressions)}")
    gap_limit = float(load_config().get("eval", {}).get("unreliable_gap_delta_ms", 500))
    for s, a, b, d in sorted(regressions, key=lambda x: x[3] * DIRECTION.get(args.metric, 1)):
        print(f"  {s:30} {a:.4f} -> {b:.4f} ({d:+.4f}){reliability_tag(s, gap_limit)}")
    if newly_failed:
        print(f"\nnewly failed: {len(newly_failed)}")
        for s, e in newly_failed:
            print(f"  {s:30} {e}")
    if octave_up:
        print(f"\noctave-error rate rose on: {', '.join(octave_up)}")
    only = sorted(set(pa) ^ set(pb))
    if only:
        print(f"\nsongs not in both runs: {', '.join(only)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
