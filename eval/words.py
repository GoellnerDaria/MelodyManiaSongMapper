"""Word harness (#13): score an aligned word list against ground-truth Words.

Ground truth is a list of (word, start_s, end_s | None); the estimate is a list of dicts with
"text", "start", "end" (a 03_words.json-style word list). Words are matched with eval/metrics.py's
normalize_words + _match_words, so word_within_300ms and word_onset_mae_ms mean the same as in the
chart metrics (UltraSinger: 0.684 on dev, #25). A Japanese Reference (romaji) against an estimate in
Japanese script is matched at mora level instead (eval/ja_match.py, #21); then the unit of
word_within_300ms is the Reference Word, not the token.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import ja_match  # noqa: E402
import metrics  # noqa: E402
from vm import ultrastar as us  # noqa: E402
from vm.config import load_config  # noqa: E402
from vm.textgrid import read_textgrid  # noqa: E402

REFS = ROOT / "eval" / "refs"
RESULTS = ROOT / "eval" / "word_results.csv"
CLIP = "clip"   # song id of the smoke clip (eval/fixtures/short.wav); truth = its hand labels (#12)

WITHIN_S = metrics.WORD_WITHIN_S


def _tokens(items, lang):
    """(normalized token, index of the source item) for each token."""
    return [(tok, k) for k, text in enumerate(items) for tok in metrics.normalize_words(text, lang)]


def _ms(x) -> float:
    return float(x) * 1000.0


_ROMANIZER: ja_match.Romanizer | None = None


def match(truth: list[tuple], est: list[dict], lang: str) -> tuple[list[tuple[int, int, float]], int]:
    """(truth Word index, estimate Word index, estimated onset s) per matched unit, and the number of
    units: tokens (metrics.normalize_words + _match_words), or Reference Words for a Japanese
    Reference against Japanese-script Words (morae, eval/ja_match.py)."""
    global _ROMANIZER
    if lang == "ja" and ja_match.has_japanese([x["text"] for x in est]):
        _ROMANIZER = _ROMANIZER or ja_match.Romanizer()
        return ja_match.match_onsets([t[0] for t in truth], est, _ROMANIZER, [t[1] for t in truth])
    rt = _tokens([t[0] for t in truth], lang)
    et = _tokens([x["text"] for x in est], lang)
    pairs = metrics._match_words([t for t, _ in rt], [t for t, _ in et],
                                 [truth[k][1] for _, k in rt], [est[k]["start"] for _, k in et])
    return [(rt[i][1], et[j][1], est[et[j][1]]["start"]) for i, j in pairs], len(rt)


def word_metrics(truth: list[tuple[str, float, float | None]], est: list[dict],
                 lang: str = "en") -> dict:
    pairs, n_units = match(truth, est, lang)
    out: dict = {"n_truth": len(truth), "n_est": len(est)}
    n_zero = sum(x["end"] <= x["start"] for x in est)
    out["n_zero_length"] = n_zero
    out["zero_length_share"] = n_zero / len(est) if est else float("nan")
    if est and all("raw_start" in x for x in est):
        # cause of a zero-length Word: the model put start and end in the same 80 ms class, or
        # the decode (fix_timestamp) collapsed an out-of-order raw span onto a neighbour
        zl = [x for x in est if x["end"] <= x["start"]]
        out["n_zero_same_class"] = sum(x["raw_start"] == x["raw_end"] for x in zl)
        out["n_zero_fix_timestamp"] = len(zl) - out["n_zero_same_class"]
    out["truth_matched_share"] = len({i for i, _, _ in pairs}) / len(truth) if truth else float("nan")

    on, off, zero = [], [], []
    for i, j, onset in pairs:
        t, e = truth[i], est[j]
        on.append(abs(onset - t[1]))
        zero.append(e["end"] <= e["start"])
        if t[2] is not None:
            off.append(abs(e["end"] - t[2]))
    on, off, zero = np.array(on), np.array(off), np.array(zero, dtype=bool)
    # onset error split by the estimate's shape; "within" here is a share of the matched Words
    for name, sel in (("span", on[~zero]), ("zero", on[zero]), ("matched", on)):
        out[f"{name}_onset_mae_ms"] = _ms(sel.mean()) if len(sel) else float("nan")
        out[f"{name}_onset_median_ms"] = _ms(np.median(sel)) if len(sel) else float("nan")
        out[f"{name}_within_300ms"] = float((sel <= WITHIN_S).mean()) if len(sel) else float("nan")
    out["word_onset_mae_ms"] = _ms(on.mean()) if len(on) else float("nan")
    out["word_onset_median_ms"] = _ms(np.median(on)) if len(on) else float("nan")
    # share of truth tokens matched and within 300 ms (as in metrics.lyric_metrics)
    out["word_within_300ms"] = float((on <= WITHIN_S).sum() / n_units) if n_units else float("nan")
    out["word_offset_mae_ms"] = _ms(off.mean()) if len(off) else float("nan")
    return out


# --- ground truth ----------------------------------------------------------------------------
def truth_from_textgrid(path: str | Path, tier: str = "words") -> list[tuple[str, float, float]]:
    """Hand-labelled Words: every interval of the tier with a non-blank label."""
    return [(iv.text.strip(), iv.start, iv.end)
            for iv in read_textgrid(path).tier(tier).intervals if iv.text.strip()]


def truth_from_chart(path: str | Path) -> tuple[list[tuple[str, float, None]], str]:
    """A Reference chart's Words (onsets only: a chart's note ends are not word ends) + language."""
    song = us.read(path)
    return [(word, a, None) for word, a, _ in us.words(song)], metrics.lang_code(song)


LABELS = "words.TextGrid"   # finished hand labels of a Reference (#28, eval/chart_textgrid.py)


def truth_for(song: str, cfg: dict | None = None, with_source: bool = False):
    """Ground truth of a harness song: the clip's hand labels (#12), a Reference's finished hand
    labels (eval/refs/<id>/words.TextGrid, #28; starts and ends), else the Reference's chart
    (onsets only). Returns (truth, lang), plus the source name if with_source."""
    if song == CLIP:
        cfg = cfg or load_config()
        path = ROOT / cfg["eval"]["fixture_words"]
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing: no hand labels for the clip (#12)")
        truth, lang, source = truth_from_textgrid(path), "en", "hand labels"
    else:
        truth, lang = truth_from_chart(REFS / song / "chart.txt")
        source = "chart"
        if (REFS / song / LABELS).is_file():
            truth, source = truth_from_textgrid(REFS / song / LABELS), "hand labels"
    return (truth, lang, source) if with_source else (truth, lang)


# --- CLI -------------------------------------------------------------------------------------
ROW_KEYS = ["n_truth", "n_est", "truth_matched_share", "word_within_300ms", "word_onset_mae_ms",
            "word_onset_median_ms", "matched_within_300ms", "n_zero_length", "zero_length_share",
            "n_zero_same_class", "n_zero_fix_timestamp", "span_onset_median_ms", "span_within_300ms",
            "zero_onset_median_ms", "zero_within_300ms", "word_offset_mae_ms"]
SETUP_KEYS = ["song", "input", "window", "decode", "respan"]  # window: e.g. 30s, 30s_pad0.5, lines30s


def score_file(path: Path) -> dict:
    """Score one harness word list (eval/align_words.py output); saves <path>.score.json."""
    data = json.loads(path.read_text())
    if "words" not in data or "song" not in data:
        raise FileNotFoundError("not a harness word list (no 'song'/'words')")
    truth, lang, source = truth_for(data["song"], with_source=True)
    m = word_metrics(truth, data["words"], lang)
    setup = {k: data.get(k) for k in SETUP_KEYS}
    out = {"file": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path), **setup,
           "truth": source, **m}
    path.with_suffix(".score.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def _fmt(v) -> str:
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.4f}" if abs(v) < 10 else f"{v:.1f}"
    return "" if v is None else str(v)


def append_rows(rows: list[dict], note: str, results: Path = RESULTS) -> None:
    keys = ["time", "note", "file", *SETUP_KEYS, *ROW_KEYS]
    new = not results.exists()
    with open(results, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore", lineterminator="\n")
        if new:
            wr.writeheader()
        now = datetime.now().isoformat(timespec="seconds")
        for r in rows:
            wr.writerow({"time": now, "note": note, **{k: _fmt(r.get(k)) for k in keys[2:]}})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score harness word lists against their ground truth.")
    ap.add_argument("files", nargs="+", type=Path, help="word lists written by eval/align_words.py")
    ap.add_argument("--note", default="", help="free text for the results row")
    ap.add_argument("--no-save", action="store_true", help="print only; no row in eval/word_results.csv")
    args = ap.parse_args(argv)
    rows = []
    for p in args.files:
        if p.name.endswith(".score.json") or p.name.startswith("asr_"):
            continue   # the scorer's own output and the ASR cache share the folder
        try:
            rows.append(score_file(p.resolve()))
        except FileNotFoundError as e:
            print(f"skip {p}: {e}", file=sys.stderr)
    cols = ["song", "input", "window", "decode", "respan", "truth_matched_share", "word_within_300ms",
            "matched_within_300ms", "word_onset_median_ms", "n_zero_length", "n_zero_same_class",
            "n_zero_fix_timestamp", "span_onset_median_ms", "zero_onset_median_ms", "word_offset_mae_ms"]
    print("\t".join(cols))
    for r in rows:
        print("\t".join(_fmt(r.get(c)) for c in cols))
    if rows and not args.no_save:
        append_rows(rows, args.note)
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
