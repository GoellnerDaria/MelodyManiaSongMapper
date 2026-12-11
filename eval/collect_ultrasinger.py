"""Copy UltraSinger's chart into eval/baselines/ultrasinger/<ref id>.txt in the project's pitch numbering.

    uv run python eval/collect_ultrasinger.py <UltraSinger output dir> <ref id>

UltraSinger writes pitch = MIDI - 48 ("C4 == 48", src/modules/Ultrastar/coverter/ultrastar_converter.py);
the project and the References use MIDI - 60. Without the shift every UltraSinger note scores as an
octave error. Its "[Karaoke].txt" twin is skipped.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "eval" / "baselines" / "ultrasinger"
SHIFT = -12

# "T beat len pitch[ text]" for every note type; group 3 is the pitch.
_NOTE = re.compile(r"^([:*FRG]\s+-?\d+\s+-?\d+\s+)(-?\d+)(.*)$", re.S)


def to_project_pitch(text: str) -> str:
    """Shift every note's pitch by SHIFT semitones; every other byte stays as it is."""
    out = []
    for line in text.splitlines(keepends=True):
        m = _NOTE.match(line)
        out.append(f"{m[1]}{int(m[2]) + SHIFT}{m[3]}" if m else line)
    return "".join(out)


def collect(out_dir: Path, ref_id: str, dest: Path = DEST) -> Path:
    charts = [p for p in Path(out_dir).rglob("*.txt") if not p.name.endswith("[Karaoke].txt")]
    if len(charts) != 1:
        raise ValueError(f"{out_dir}: expected one UltraSinger chart, found {len(charts)}")
    target = Path(dest) / f"{ref_id}.txt"
    target.write_text(to_project_pitch(charts[0].read_text(encoding="utf-8")), encoding="utf-8")
    return target


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path, help="the -o folder given to run.sh")
    ap.add_argument("ref_id")
    args = ap.parse_args(argv)
    try:
        print(collect(args.out_dir, args.ref_id))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
