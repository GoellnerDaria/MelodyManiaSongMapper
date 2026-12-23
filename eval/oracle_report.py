"""Tables of the #31 oracle text tests (eval/oracle_text.py report / wer): markdown on stdout.

Reads the <word list>.score.json files of eval/words.py (plain lists, not _respan) in work/_dev.
Song mean = mean word_within_300ms over songs; pooled = over truth Words (each song weighted by its
Words): within 300 ms, unmatched (text), matched but > 300 ms (timing). Kumiko Noma – Lilium
(Latin) stays out of the means and gets its own column.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import refresh  # noqa: E402
from oracle_text import LILIUM, VARIANTS  # noqa: E402

INPUT_NAMES = {"dry": "Dry lead", "lead": "Lead"}
ALIGNER_NAMES = {"monotonic": "Qwen monotonic", "mms_fa": "MMS_FA"}


def pooled(rows: list[dict]) -> dict:
    n = sum(r["n_truth"] for r in rows)
    within = sum(r["word_within_300ms"] * r["n_truth"] for r in rows) / n
    matched = sum(r["truth_matched_share"] * r["n_truth"] for r in rows) / n
    return {"within": round(within, 4), "unmatched": round(1 - matched, 4),
            "late": round(matched - within, 4)}


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def scores(ref: str, window_base: str, decode: str, inp: str) -> dict | None:
    """The score of one plain word list: --language ref, else English (the Japanese split fallback)."""
    for lang in ("ref", "English"):
        p = refresh.DEV_DIR / ref / "words" / f"{inp}_{window_base}_pad0.5_lang{lang}_{decode}.score.json"
        if p.is_file():
            return json.loads(p.read_text())
    return None


def configs() -> list[tuple[str, str, str]]:
    """(row label, window base, decode): the current four setups, then the oracle variants."""
    out = [("10 s ASR text (current)", "10s", "monotonic"), ("10 s ASR text (current)", "10s", "mms_fa"),
           ("LRCLIB lines 20 s (current)", "lines20s", "monotonic"),
           ("LRCLIB lines 20 s (current)", "lines20s", "mms_fa")]
    labels = {"2a": "2a chart text in 10 s windows", "2b": "2b chart lines 20 s (oracle, chart line times)",
              "full": "full song, one window", "chunks": "full song > 5 min, <= 240 s chunks"}
    for v in VARIANTS:
        for decode in (["monotonic", "mms_fa"] if "mms_fa" in v.aligners else ["monotonic"]):
            out.append((labels[v.key], v.window_base, decode))
    return out


def _fmt(x: float) -> str:
    return "–" if x != x else f"{x:.3f}"


def japanese(refs: list[str]) -> set[str]:
    from vm import ultrastar as us
    return {r for r in refs if us.chart_language(us.read(refresh.REFS / r / "chart.txt")) == "Japanese"}


def table(refs: list[str]) -> str:
    ja = japanese(refs)
    head = ("| setup | aligner | input | songs | song mean | pooled within | unmatched (text) | "
            "matched > 300 ms (timing) | Japanese song mean | Lilium |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    lines = [head]
    for label, base, decode in configs():
        for inp in ("dry", "lead"):
            rows = {r: s for r in refs if (s := scores(r, base, decode, inp))}
            main = [s for r, s in rows.items() if r != LILIUM]
            if not main:
                continue
            p = pooled(main)
            lil = rows.get(LILIUM)
            lines.append(f"| {label} | {ALIGNER_NAMES[decode]} | {INPUT_NAMES[inp]} | {len(main)} | "
                         f"{_fmt(_mean([s['word_within_300ms'] for s in main]))} | {_fmt(p['within'])} | "
                         f"{_fmt(p['unmatched'])} | {_fmt(p['late'])} | "
                         f"{_fmt(_mean([s['word_within_300ms'] for r, s in rows.items() if r in ja]))} | "
                         f"{_fmt(lil['word_within_300ms']) if lil else '–'} |")
    return "\n".join(lines)


PAIRS = [  # (question, A (window base), B (window base)): B - A on the songs both have
    ("text gain: 2a vs. 10 s ASR text", "10s", "chart10s"),
    ("placement cost: full song vs. 2a", "chart10s", "chartfull"),
    ("chunks (> 5 min, Qwen) vs. 2a", "chart10s", "chartfullchunks240s"),
    ("correct line times: 2b vs. LRCLIB lines", "lines20s", "chartlines20s"),
]


def pairs(refs: list[str]) -> str:
    """Song means of two setups on the songs both have (Lilium excluded)."""
    lines = ["| comparison | aligner | input | songs | A | B | B − A |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for q, a, b in PAIRS:
        for decode in ("monotonic", "mms_fa"):
            for inp in ("dry", "lead"):
                both = [(sa, sb) for r in refs if r != LILIUM
                        and (sa := scores(r, a, decode, inp)) and (sb := scores(r, b, decode, inp))]
                if not both:
                    continue
                ma = _mean([x["word_within_300ms"] for x, _ in both])
                mb = _mean([y["word_within_300ms"] for _, y in both])
                lines.append(f"| {q} | {ALIGNER_NAMES[decode]} | {INPUT_NAMES[inp]} | {len(both)} | "
                             f"{_fmt(ma)} | {_fmt(mb)} | {mb - ma:+.3f} |")
    return "\n".join(lines)


def report(refs: list[str], languages: dict[str, str] | None = None) -> str:
    ja = japanese(refs)
    out = (f"### word_within_300ms, {len(refs)} dev References\n\n{table(refs)}\n\n"
           f"### Same songs, song mean\n\n{pairs(refs)}\n\n"
           f"### Same songs, song mean, non-Japanese only\n\n{pairs([r for r in refs if r not in ja])}\n")
    if languages:
        out += "\n### --language of the Japanese charts\n\n| Reference | --language |\n| --- | --- |\n" + \
            "\n".join(f"| {r} | {languages[r]} |" for r in sorted(ja)) + "\n"
    return out


def wer_table(refs: list[str]) -> str:
    """WER of the ASR text (words/asr_10s.json) and of LRCLIB's synced lines vs. the chart text.
    Japanese charts are romaji while Qwen3-ASR (and LRCLIB) write Japanese script, and the two split
    Words differently: there the text is romanized (eval/ja_match.py) and the error rate is over
    morae (marked "morae"); it has its own mean."""
    import chart_windows
    import ja_match
    import line_windows
    import metrics
    from vm import ultrastar as us
    rows, asr_w, lrc_w, ja_asr, ja_lrc = [], [], [], [], []
    ja = japanese(refs)
    romanizer = ja_match.Romanizer() if ja else None

    def morae(text: str) -> list[str]:
        if ja_match.has_japanese([text]):
            text = romanizer.word_romaji([text])[0]
        return ja_match.morae(text)

    for r in refs:
        song = us.read(refresh.REFS / r / "chart.txt")
        lang = metrics.lang_code(song)
        chart = " ".join(chart_windows.chart_text(song)[0])
        ref = morae(chart) if r in ja else metrics.normalize_words(chart, lang)
        wdir = refresh.DEV_DIR / r / "words"
        asr_text = " ".join(w["text"] for w in json.loads((wdir / "asr_10s.json").read_text())["windows"])
        cells = []
        for text, acc in ((asr_text, ja_asr if r in ja else asr_w), (None, ja_lrc if r in ja else lrc_w)):
            if text is None:
                lrc = wdir / "lrclib.json"
                if not lrc.is_file():
                    cells.append("–")
                    continue
                text = " ".join(t for _, t in line_windows.parse_lrc(
                    json.loads(lrc.read_text())["response"]["syncedLyrics"]))
            w = metrics.wer(ref, morae(text) if r in ja else metrics.normalize_words(text, lang))
            if r != LILIUM:
                acc.append(w)
            cells.append(f"{w:.3f}" + (" (morae)" if r in ja else ""))
        rows.append(f"| {r} | {cells[0]} | {cells[1]} |")
    head = "| Reference | ASR WER | LRCLIB WER |\n| --- | --- | --- |"
    mean = (f"| **mean**, word WER (without Lilium and Japanese; ASR {len(asr_w)}, LRCLIB {len(lrc_w)} "
            f"songs) | **{_mean(asr_w):.3f}** | **{_mean(lrc_w):.3f}** |")
    ja_mean = (f"| **mean**, mora error rate, Japanese (ASR {len(ja_asr)}, LRCLIB {len(ja_lrc)} songs) | "
               f"**{_mean(ja_asr):.3f}** | **{_mean(ja_lrc):.3f}** |")
    return "\n".join([head, *rows, mean, ja_mean])
