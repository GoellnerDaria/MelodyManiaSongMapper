"""Record each Reference's Melody Mania play score (the admission evidence) in its meta.json.

    uv run python eval/import_scores.py <scores.log> [--refs eval/refs] [--threshold 8800] [--dry-run]

Reads the score report exported from Melody Mania's Database.json (one table entry per song: best
score, player, difficulty, date, number of scores at or above the threshold; the following
indented rows are the other scores). Each entry is matched to a Reference by "Artist - Title",
using both meta.json's and the chart's #ARTIST/#TITLE (so a misspelt artist in the chart still
matches); names the report truncated with "…" match by prefix. Writes meta.json -> "admission":

    {"best_score": 9778, "player": "Player02", "difficulty": "Easy", "date": "2026-12-15 21:08",
     "played_as": "solo", "scores_at_or_above_threshold": 5, "threshold": 8800,
     "source": "Melody Mania score report"}

Then lists References without a score, References below the threshold, and report entries that
match no Reference. Exit code 1 if any Reference lacks a qualifying score. Re-running replaces the
admission block. See "Admission rule" in eval/refs/README.md.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vm import ultrastar as us  # noqa: E402
from vm.jsonio import write_json  # noqa: E402

DIFF = r"(Easy|Medium|Hard)"
DATE = r"(\d{4}-\d\d-\d\d \d\d:\d\d)"
ENTRY = re.compile(rf"^\s*\d+\s+(SOLO|DUET|\?+)\s+(\d+)\s+(.+?)\s{{2,}}(\S+)\s+{DIFF}\s+{DATE}\s+(\d+)\s*$")
OTHER = re.compile(rf"^\s+(\d+)\s+(\S+)\s+{DIFF}\s+{DATE}\s*$")


@dataclass
class Entry:
    name: str
    type: str  # SOLO, DUET, or ???? (report could not find the song file)
    best: int
    player: str
    difficulty: str
    date: str
    hits: int
    scores: list[int]


def parse_report(text: str) -> list[Entry]:
    """Parse the per-song table of a Melody Mania score report; stops at the SUMMARY section."""
    entries: list[Entry] = []
    for line in text.splitlines():
        if line.strip() == "SUMMARY":
            break
        if m := ENTRY.match(line):
            typ, best, name, player, diff, date, hits = m.groups()
            entries.append(Entry(name.strip(), typ, int(best), player, diff, date, int(hits), [int(best)]))
        elif (m := OTHER.match(line)) and entries:
            entries[-1].scores.append(int(m.group(1)))
    return entries


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("’", "'").replace("‘", "'")
    return " ".join(text.casefold().split())


def matches(entry_name: str, keys: set[str]) -> bool:
    if entry_name.endswith("…"):  # check before norm(): NFKC turns "…" into "..."
        prefix = norm(entry_name[:-1])
        return any(k.startswith(prefix) for k in keys)
    return norm(entry_name) in keys


def ref_keys(ref: Path, meta: dict) -> set[str]:
    keys = {norm(f"{meta['artist']} - {meta['title']}")}
    song = us.read(ref / "chart.txt")
    keys.add(norm(f"{song.artist} - {song.title}"))
    return keys


def import_scores(report: str, refs_dir: Path, threshold: int = 8800, dry_run: bool = False) -> dict:
    """Write the admission block into every matched Reference; returns what was found and missed."""
    entries = parse_report(report)
    refs = {d: json.loads((d / "meta.json").read_text(encoding="utf-8"))
            for d in sorted(Path(refs_dir).iterdir()) if (d / "meta.json").is_file()}
    keys = {d: ref_keys(d, m) for d, m in refs.items()}
    used: set[int] = set()
    result = {"admitted": [], "below": [], "missing": [], "ambiguous": [], "unmatched": []}
    for d, meta in refs.items():
        hits = [i for i, e in enumerate(entries) if matches(e.name, keys[d])]
        if len(hits) > 1:
            result["ambiguous"].append((d.name, [entries[i].name for i in hits]))
            continue
        if not hits:
            result["missing"].append(d.name)
            continue
        used.add(hits[0])
        e = entries[hits[0]]
        meta["admission"] = {
            "best_score": e.best, "player": e.player, "difficulty": e.difficulty, "date": e.date,
            "played_as": "duet" if e.type == "DUET" else "solo",
            "scores_at_or_above_threshold": sum(s >= threshold for s in e.scores),
            "threshold": threshold, "source": "Melody Mania score report"}
        (result["admitted"] if e.best >= threshold else result["below"]).append((d.name, e))
        if not dry_run:
            write_json(d / "meta.json", meta)
    result["unmatched"] = [e for i, e in enumerate(entries) if i not in used]
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report", type=Path, help="Melody Mania score report (scores.log)")
    ap.add_argument("--refs", type=Path, default=ROOT / "eval" / "refs")
    ap.add_argument("--threshold", type=int, default=8800)
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args(argv)
    r = import_scores(args.report.read_text(encoding="utf-8"), args.refs, args.threshold, args.dry_run)
    print(f"admitted (>= {args.threshold}): {len(r['admitted'])}")
    duets = [n for n, e in r["admitted"] if e.type == "DUET"]
    if duets:
        print(f"scored as duet (check the solo chart matches what was played): {', '.join(duets)}")
    for n, e in r["below"]:
        print(f"BELOW THRESHOLD: {n}: best {e.best}")
    for n in r["missing"]:
        print(f"NO SCORE: {n}")
    for n, names in r["ambiguous"]:
        print(f"AMBIGUOUS: {n}: {names}")
    for e in r["unmatched"]:
        print(f"report entry without a Reference: {e.name} ({e.best})")
    return 1 if r["below"] or r["missing"] or r["ambiguous"] else 0


if __name__ == "__main__":
    sys.exit(main())
