"""Line-seeded aligner windows (#16): LRCLIB synced lyrics -> windows of a few lines each.

    uv run python eval/line_windows.py fetch <ref id> [--artist A] [--title T]   # -> words/lrclib.json
    uv run python eval/line_windows.py build <ref id> [--cap 30]                 # -> words/lines_<cap>s.json

fetch queries LRCLIB /api/get (artist, title, duration from the ASR cache, as s02 will) and keeps the
response. build groups the synced lines into windows of at most --cap seconds and writes them in the
format of eval/align_words.py's ASR cache, so `align_words.py --text lines` aligns the lyric text
instead of a fresh ASR per window. Language: the majority of the ASR cache's windows.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LRC_LINE = re.compile(r"^\[(\d+):(\d+(?:\.\d+)?)\]\s?(.*)$")


def parse_lrc(text: str) -> list[tuple[float, str]]:
    """(start s, text) per synced line; empty lines (instrumental marks) are kept with text ""."""
    out = []
    for raw in text.splitlines():
        m = LRC_LINE.match(raw.strip())
        if m:
            out.append((int(m.group(1)) * 60 + float(m.group(2)), m.group(3).strip()))
    return out


def group_lines(lines: list[tuple[float, str]], cap_s: float, duration_s: float, pre_s: float = 0.0,
                max_line_s: float = 10.0) -> list[dict]:
    """Group synced lines into windows {"start", "end", "text"} of at most cap_s (unless one line is
    longer). A line runs to the next mark (an empty line too), at most max_line_s. Each window starts
    pre_s before its first line (LRC times are approximate); touching windows share that cut.
    """
    spans = []
    for k, (t, text) in enumerate(lines):
        nxt = lines[k + 1][0] if k + 1 < len(lines) else duration_s
        if text:
            spans.append((t, min(nxt, t + max_line_s, duration_s), text))
    return group_spans(spans, cap_s, pre_s)


def group_spans(spans: list[tuple[float, float, str]], cap_s: float, pre_s: float = 0.0) -> list[dict]:
    """Lines (start, end, text) in order -> windows {"start", "end", "text"} of at most cap_s (unless
    one line is longer); each window starts pre_s before its first line, touching windows share that cut."""
    groups: list[list[tuple[float, float, str]]] = []
    for sp in spans:
        if groups and sp[1] - groups[-1][0][0] <= cap_s:
            groups[-1].append(sp)
        else:
            groups.append([sp])
    out: list[dict] = []
    for k, g in enumerate(groups):
        start = max(0.0, g[0][0] - pre_s, out[-1]["end"] if out else 0.0)
        end = g[-1][1]
        if k + 1 < len(groups):
            end = min(end, groups[k + 1][0][0] - pre_s)
        # a negative pre_s can push the start past a very short group's end: keep it non-inverted
        out.append({"start": start, "end": max(end, start), "text": " ".join(x[2] for x in g)})
    return out


# --- CLI -------------------------------------------------------------------------------------
def words_dir(song: str) -> Path:
    return ROOT / "work" / "_dev" / song / "words"


def _asr_cache(song: str) -> dict:
    caches = sorted(words_dir(song).glob("asr_*s.json"))
    if not caches:
        raise SystemExit(f"no ASR cache in {words_dir(song)}: run eval/align_words.py on {song} first")
    return json.loads(caches[0].read_text())


def lrclib_query(song: str, artist: str | None = None, title: str | None = None) -> dict:
    """The /api/get query of a Reference: meta.json artist/title (or overrides), audio duration."""
    meta = json.loads((ROOT / "eval" / "refs" / song / "meta.json").read_text())
    duration = _asr_cache(song)["windows"][-1]["end"]
    return {"artist_name": artist or meta["artist"], "track_name": title or meta["title"],
            "duration": round(duration)}


def fetch(song: str, artist: str | None, title: str | None) -> Path:
    q = lrclib_query(song, artist, title)
    duration = _asr_cache(song)["windows"][-1]["end"]
    url = "https://lrclib.net/api/get?" + urllib.parse.urlencode(q)
    req = urllib.request.Request(url, headers={"User-Agent": "voice-mapper-eval/0.1"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
    if abs(float(data.get("duration") or 0) - duration) > 2:
        raise SystemExit(f"LRCLIB duration {data.get('duration')} s vs. audio {duration:.1f} s: not this version")
    if not data.get("syncedLyrics"):
        raise SystemExit(f"LRCLIB has no synced lyrics for {q}")
    out = words_dir(song) / "lrclib.json"
    out.write_text(json.dumps({"query": q, "response": data}, indent=2, ensure_ascii=False) + "\n")
    return out


def build(song: str, cap: float, pre_s: float, max_line_s: float) -> Path:
    asr = _asr_cache(song)
    lrc = json.loads((words_dir(song) / "lrclib.json").read_text())["response"]["syncedLyrics"]
    duration = asr["windows"][-1]["end"]
    language = Counter(w["language"] for w in asr["windows"] if w["language"]).most_common(1)[0][0]
    wins = [w | {"language": language} for w in
            group_lines(parse_lrc(lrc), cap, duration, pre_s=pre_s, max_line_s=max_line_s)]
    out = words_dir(song) / f"lines_{cap:g}s.json"
    out.write_text(json.dumps({"song": song, "text_from": "lrclib.json", "cap_s": cap, "pre_s": pre_s,
                               "max_line_s": max_line_s, "duration_s": duration, "windows": wins},
                              indent=2, ensure_ascii=False) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["fetch", "build"])
    ap.add_argument("songs", nargs="+")
    ap.add_argument("--artist")
    ap.add_argument("--title")
    ap.add_argument("--cap", type=float, nargs="+", default=[30.0], help="max window length(s), s")
    ap.add_argument("--pre", type=float, default=0.0,
                    help="window starts this long before its line, s (#16 sweep: 0 best of -0.25..1)")
    ap.add_argument("--max-line", type=float, default=10.0, help="longest line span, s")
    args = ap.parse_args(argv)
    for song in args.songs:
        if args.cmd == "fetch":
            print(fetch(song, args.artist, args.title).relative_to(ROOT))
        else:
            for cap in args.cap:
                p = build(song, cap, args.pre, args.max_line)
                n = len(json.loads(p.read_text())["windows"])
                print(f"{p.relative_to(ROOT)}: {n} windows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
