"""Pure helpers for the asr smoke test (setup/smoke/asr.py), unit-tested in tests/.

- spread_collapsed: PROVISIONAL, NOT A FINAL SOLUTION. Gives zero-length Words from Qwen3-ForcedAligner a
  span (docs/forced-aligner-zero-length.md; the real fix is tracked in GitHub issue #11).
- word_problems: are the aligned Words usable (start < end, in order, inside the clip)?
- transcript_problems: is the ASR result non-empty and in the expected language?
"""
from __future__ import annotations


def _collapsed(word: dict) -> bool:
    return word["end"] <= word["start"]


def spread_collapsed(words: list[dict], min_s: float, duration_s: float) -> tuple[list[dict], int]:
    """PROVISIONAL, NOT A FINAL SOLUTION (issue #11): give each run of zero-length Words a span.

    Words are dicts with "text", "start", "end" (s), in order. A run of zero-length Words is spread
    over the gap between its neighbours: each gets min_s, the rest of the gap is shared by character
    count. At the clip edges the run is not stretched past where the aligner put it. A gap narrower
    than min_s per Word borrows time from the neighbours, as long as each keeps min_s; if even that is
    too little, the Words share what there is equally (word_problems then reports them).
    Returns (new list, number of Words whose times changed, neighbours included); the input is kept.
    This only makes the times usable downstream; it does not make them right.
    """
    if min_s <= 0:
        raise ValueError(f"min_s must be > 0, got {min_s}")
    out = [dict(x) for x in words]
    n, i = len(out), 0
    while i < n:
        if not _collapsed(out[i]):
            i += 1
            continue
        j = i
        while j < n and _collapsed(out[j]):
            j += 1
        need = min_s * (j - i)
        left, right = _gap(out, i, j, need, duration_s)
        if right - left < need:
            left, right = _widen(out, i, j, left, right, need, min_s, duration_s)
        _spread(out[i:j], left, right, min_s)
        i = j
    return out, sum(a != b for a, b in zip(out, words))


def _gap(out: list[dict], i: int, j: int, need: float, duration_s: float) -> tuple[float, float]:
    """The span a run out[i:j] may fill: between its neighbours, or near the aligner times at an edge."""
    first, last = out[i], out[j - 1]
    if i == 0 and j == len(out):
        left = max(0.0, min(first["start"], duration_s - need))
        return left, min(duration_s, left + need)
    if j == len(out):
        left = out[i - 1]["end"]
        return left, min(duration_s, max(last["end"], left + need))
    right = out[j]["start"]
    if i == 0:
        return max(0.0, min(first["start"], right - need)), right
    return out[i - 1]["end"], right


def _widen(out, i, j, left, right, need, min_s, duration_s):
    """Borrow up to the missing time from both sides; neighbours keep min_s and are trimmed."""
    spare_left = max(0.0, left - out[i - 1]["start"] - min_s) if i > 0 else left
    spare_right = max(0.0, out[j]["end"] - right - min_s) if j < len(out) else max(0.0, duration_s - right)
    missing = need - (right - left)
    take_left = min(spare_left, missing / 2)
    take_right = min(spare_right, missing - take_left)
    take_left = min(spare_left, missing - take_right)
    left, right = left - take_left, right + take_right
    if i > 0:
        out[i - 1]["end"] = min(out[i - 1]["end"], left)
    if j < len(out):
        out[j]["start"] = max(out[j]["start"], right)
    return left, right


def _spread(run: list[dict], left: float, right: float, min_s: float) -> None:
    width = right - left
    if width >= min_s * len(run):
        chars = [max(len(x["text"]), 1) for x in run]
        rest = width - min_s * len(run)
        shares = [min_s + rest * c / sum(chars) for c in chars]
    else:
        shares = [width / len(run)] * len(run)
    t = left
    for x, share in zip(run, shares):
        x["start"] = t
        t += share
        x["end"] = t
    run[-1]["end"] = right   # no float drift past the next Word


def word_problems(words: list[dict], duration_s: float, eps: float = 1e-6) -> list[str]:
    """What is wrong with aligned Words for a clip of duration_s; [] if they look sane."""
    if not words:
        return ["no Words"]
    problems = []
    for k, x in enumerate(words):
        label = f"Word {k + 1} {x['text']!r} {x['start']:.3f}-{x['end']:.3f} s"
        if not x["start"] < x["end"]:
            problems.append(f"{label}: needs start < end")
        if x["start"] < -eps or x["end"] > duration_s + eps:
            problems.append(f"{label}: outside the clip (0-{duration_s:.2f} s)")
        if k and x["start"] < words[k - 1]["end"] - eps:
            problems.append(f"{label}: overlaps the Word before ({words[k - 1]['end']:.3f} s)")
    return problems


def transcript_problems(text: str, language: str, expected_language: str) -> list[str]:
    """What is wrong with an ASR result (text, detected language); [] if it looks sane."""
    problems = []
    if not text.strip():
        problems.append("ASR text is empty")
    if not language:
        problems.append(f"no language detected (expected {expected_language})")
    elif language != expected_language:
        problems.append(f"detected language is {language!r}, expected {expected_language!r}")
    return problems
