"""Oracle aligner text from the Reference chart (#31, part of #11): chart lyrics instead of ASR text.

    uv run python eval/chart_windows.py [<ref id>...]     # -> work/_dev/<id>/words/chart*.json

s03 never has a chart, so these are upper limits (text vs. timing), not candidate configs. Text =
the chart Words eval/words.py truth_from_chart scores against (syllables joined), with the chart's
line breaks. Files, in the format of eval/align_words.py's ASR cache (its --text sources):

  chart_10s.json            2a: the 10 s ASR windows (words/asr_10s.json cuts), each with the chart
                            Words placed by its ASR text (eval/text_place.py). No chart time is used.
  chartlines_20s.json       2b: chart lines grouped to <= 20 s by their chart times (like
                            eval/line_windows.py build). Leaks line timing: oracle, chart line times.
  chartfull.json            one window over the whole audio, all chart Words. No chart time is used.
  chartfullchunks_240s.json songs over 300 s only (Qwen3-ForcedAligner is built for <= ~5 min): the
                            10 s windows merged into <= 240 s chunks, Words placed as in 2a.

Language: the majority of the ASR windows' labels (align_words.py --language ref overrides it).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import line_windows  # noqa: E402
import metrics  # noqa: E402
import text_place  # noqa: E402
from vm import ultrastar as us  # noqa: E402

DEV_DIR = ROOT / "work" / "_dev"
FULL_QWEN_MAX_S = 300.0   # longer songs get chartfullchunks for Qwen
CHUNK_S = 240.0
LINES_CAP_S = 20.0


def chart_text(song: us.Song) -> tuple[list[str], list[int]]:
    """The chart's Words in order and the indices of the Words that start a line (not the first)."""
    words, breaks = [], []
    for ln in us.line_words(song):
        if words:
            breaks.append(len(words))
        words += [w for w, _, _ in ln]
    return words, breaks


def _language(asr: dict) -> str:
    langs = Counter(w["language"] for w in asr["windows"] if w.get("language"))
    return langs.most_common(1)[0][0] if langs else ""


_ROMANIZER = None


def _matching(song: us.Song, windows: list[dict]) -> tuple[list[dict], text_place.Tokenize]:
    """Windows and tokenizer for the placement. A Japanese chart is romaji while Qwen3-ASR writes
    Japanese script, and the two split Words differently: romanize the ASR text (eval/ja_match.py,
    MeCab readings) and match morae. Otherwise the scorer's word tokens."""
    if us.chart_language(song) != "Japanese":
        return windows, text_place.word_tokens(metrics.lang_code(song))
    import ja_match
    global _ROMANIZER
    texts = [w["text"] for w in windows]
    if ja_match.has_japanese(texts):
        _ROMANIZER = _ROMANIZER or ja_match.Romanizer()
        texts = [_ROMANIZER.word_romaji([t])[0] if ja_match.has_japanese([t]) else t for t in texts]
    return [{**w, "text": t} for w, t in zip(windows, texts)], ja_match.morae


def _placed(song: us.Song, windows: list[dict]) -> list[dict]:
    """windows (start, end, ASR text) -> same bounds with the placed chart Words as text."""
    words, breaks = chart_text(song)
    parts = text_place.place_words(words, breaks, *_matching(song, windows))
    return [{"start": w["start"], "end": w["end"], "language": w.get("language", ""),
             "text": " ".join(words[i] for i in idx)} for w, idx in zip(windows, parts)]


def chart_in_windows(song: us.Song, asr: dict) -> list[dict]:
    """2a: the ASR windows with the chart Words placed into them."""
    lang = _language(asr)
    return [{**w, "language": lang} for w in _placed(song, asr["windows"])]


def chart_chunks(song: us.Song, asr: dict, max_s: float = CHUNK_S) -> list[dict]:
    """The ASR windows merged into chunks <= max_s, chart Words placed into them."""
    lang = _language(asr)
    return [{**w, "language": lang} for w in _placed(song, text_place.merge_windows(asr["windows"], max_s))]


def chart_full(song: us.Song, asr: dict) -> list[dict]:
    """One window over the whole audio with every chart Word."""
    return [{"start": 0.0, "end": asr["windows"][-1]["end"], "language": _language(asr),
             "text": " ".join(chart_text(song)[0])}]


def chart_line_windows(song: us.Song, cap_s: float = LINES_CAP_S) -> list[dict]:
    """2b: chart lines (first Word start .. last Word end) grouped to <= cap_s. Uses chart times."""
    spans = [(ln[0][1], ln[-1][2], " ".join(w for w, _, _ in ln)) for ln in us.line_words(song)]
    return line_windows.group_spans(spans, cap_s)


def build(ref: str) -> list[Path]:
    wdir = DEV_DIR / ref / "words"
    asr = json.loads((wdir / "asr_10s.json").read_text())
    song = us.read(ROOT / "eval" / "refs" / ref / "chart.txt")
    lang = _language(asr)
    duration = asr["windows"][-1]["end"]
    files = {"chart_10s.json": ("chart Words placed into the 10 s ASR windows, no chart times",
                                chart_in_windows(song, asr)),
             f"chartlines_{LINES_CAP_S:g}s.json": ("oracle, chart line times",
                                                    [{**w, "language": lang} for w in
                                                     chart_line_windows(song, LINES_CAP_S)]),
             "chartfull.json": ("whole chart text, one window, no chart times", chart_full(song, asr))}
    if duration > FULL_QWEN_MAX_S:
        files[f"chartfullchunks_{CHUNK_S:g}s.json"] = (
            f"chart Words placed into <= {CHUNK_S:g} s chunks of the ASR windows, no chart times",
            chart_chunks(song, asr, CHUNK_S))
    out = []
    for name, (what, wins) in files.items():
        p = wdir / name
        p.write_text(json.dumps({"song": ref, "text_from": "eval/refs/<id>/chart.txt", "what": what,
                                 "oracle": True, "duration_s": duration, "windows": wins},
                                indent=2, ensure_ascii=False) + "\n")
        out.append(p)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("refs", nargs="*", help="Reference ids (default: every song with words/asr_10s.json)")
    args = ap.parse_args(argv)
    refs = args.refs or sorted(p.parents[1].name for p in DEV_DIR.glob("*/words/asr_10s.json"))
    for ref in refs:
        for p in build(ref):
            print(p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
