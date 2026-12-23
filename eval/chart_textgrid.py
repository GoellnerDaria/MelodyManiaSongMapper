"""Reference chart -> Praat TextGrid, as the starting point for hand-fixed Word times (#28), root env.

    uv run python eval/chart_textgrid.py <ref id>...     # -> eval/refs/<id>/words.draft.TextGrid

Two interval tiers, each Word of the chart (vm.ultrastar.words: its notes joined) as one interval:
- `words`: edit this one in Praat. Move every start and end to where the singer starts and stops,
  by ear and spectrogram, on the **Lead** (work/_test/<id>/01_lead.wav), not the Dry lead, so the
  truth isn't set by the dereverb model. The chart's times are only a guide: they sit on the beat
  grid (~40-50 ms) and charters often shorten or stretch notes.
- `chart_words`: the chart's times, left untouched for comparison.
A Word whose chart end runs into the next Word's start is cut there (a tier can't overlap).

When a song is finished, save it as eval/refs/<id>/words.TextGrid: eval/words.py then scores that
song against it (starts and ends) instead of the chart. The draft is never used and stays
local (gitignored); the finished words.TextGrid is committed (.gitignore exception).
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vm import ultrastar as us  # noqa: E402
from vm.textgrid import Interval, TextGrid, Tier, write_textgrid  # noqa: E402

REFS = ROOT / "eval" / "refs"
TEST_DIR = ROOT / "work" / "_test"
DRAFT = "words.draft.TextGrid"
LABELS = "words.TextGrid"


def chart_textgrid(song: us.Song, duration_s: float) -> TextGrid:
    ws = us.words(song)
    ivs = []
    for k, (text, a, b) in enumerate(ws):
        if k + 1 < len(ws):
            b = min(b, ws[k + 1][1])
        ivs.append(Interval(round(a, 4), round(b, 4), text))
    end = max(duration_s, ivs[-1].end if ivs else 0.0)
    return TextGrid(0.0, end, [Tier("words", ivs), Tier("chart_words", list(ivs))])


def wav_duration(path: Path) -> float:
    """Duration of a RIFF WAV from its header (float32 WAVs too, which stdlib wave can't read)."""
    with open(path, "rb") as f:
        if f.read(4) != b"RIFF":
            raise ValueError(f"{path}: not a RIFF file")
        f.read(8)
        rate = block = None
        while True:
            head = f.read(8)
            if len(head) < 8:
                raise ValueError(f"{path}: no data chunk")
            cid, size = head[:4], struct.unpack("<I", head[4:])[0]
            if cid == b"fmt ":
                fmt = f.read(size)
                rate, block = struct.unpack("<I", fmt[4:8])[0], struct.unpack("<H", fmt[12:14])[0]
            elif cid == b"data":
                return size / block / rate
            else:
                f.seek(size + (size & 1), 1)


def write(song: us.Song, duration_s: float, path: Path) -> None:
    write_textgrid(chart_textgrid(song, duration_s), path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("refs", nargs="+", help="Reference ids (folders in eval/refs/)")
    args = ap.parse_args(argv)
    for ref in args.refs:
        lead = TEST_DIR / ref / "01_lead.wav"
        if not lead.is_file():
            print(f"skip {ref}: {lead} missing (run eval/separate_refs.py first)", file=sys.stderr)
            continue
        song = us.read(REFS / ref / "chart.txt")
        out = REFS / ref / DRAFT
        write(song, wav_duration(lead), out)
        print(f"{out.relative_to(ROOT)}: {len(us.words(song))} Words; open with {lead.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
