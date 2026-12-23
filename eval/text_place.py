"""Place lyric text into audio windows without lyric times (#31): the ASR words of each window are
the anchors.

    place_words(words, breaks, windows, tokenize) -> list of word indices per window

Source-agnostic: words is any lyric text in order (chart Words for the #31 oracle tests, LRCLIB
lines later), breaks the word indices that start a line. Only the windows' bounds and ASR text are
used, never a time of the lyric source.

1. Tokenize both sides with the same function (word_tokens: eval/metrics.py normalize_words; for
   romaji vs. romanized Japanese ASR text, morae, since the two split Words differently) and match
   the tokens (LCS, eval/seqmatch.py, no times). A lyric word goes to the window of its first
   matched token.
2. Lyric words between two anchors in the same window go to that window. A run between anchors in
   windows a < b is divided over windows a..b (split_run): at the line breaks nearest the windows'
   duration shares, else at those shares.
3. Words before the first anchor go to its window, words after the last to its window. With no
   anchor at all, the whole text is divided over every window as in 2.

No dependencies beyond eval/metrics.py + eval/seqmatch.py (root env and env asr).
"""
from __future__ import annotations

from collections.abc import Callable

Tokenize = Callable[[str], list[str]]


def word_tokens(lang: str) -> Tokenize:
    """The scorer's tokens (eval/metrics.py normalize_words) as the matching unit."""
    from metrics import normalize_words
    return lambda text: normalize_words(text, lang)


def split_run(n: int, breaks: list[int], durations: list[float]) -> list[int]:
    """Cut a run of n words into len(durations) consecutive parts: the cut offsets (0..n,
    non-decreasing, one fewer than windows). Each cut goes to the offset its window's duration
    share gives, snapped to the nearest line break offset (in 0..n) if there is any."""
    total = sum(durations) or 1.0
    cuts, acc, lo = [], 0.0, 0
    for d in durations[:-1]:
        acc += d
        target = n * acc / total
        cands = [b for b in breaks if lo <= b <= n]
        cut = min(cands, key=lambda b: (abs(b - target), b)) if cands else round(target)
        cut = max(lo, min(n, cut))
        cuts.append(cut)
        lo = cut
    return cuts


def _anchors(words: list[str], windows: list[dict], tokenize: Tokenize) -> list[int | None]:
    """Window index of each lyric word's first matched token, or None."""
    from seqmatch import lcs_pairs
    ref = [(tok, i) for i, w in enumerate(words) for tok in tokenize(w)]
    est = [(tok, k) for k, win in enumerate(windows) for tok in tokenize(win["text"])]
    out: list[int | None] = [None] * len(words)
    for i, j in lcs_pairs([t for t, _ in ref], [t for t, _ in est]):
        wi = ref[i][1]
        if out[wi] is None:
            out[wi] = est[j][1]
    return out


def place_words(words: list[str], breaks: list[int], windows: list[dict], tokenize: Tokenize
                ) -> list[list[int]]:
    """Indices of the lyric words placed in each window (in order, every word exactly once)."""
    win_of = _anchors(words, windows, tokenize)
    anchored = [i for i, w in enumerate(win_of) if w is not None]
    dur = [max(0.0, w["end"] - w["start"]) for w in windows]
    if not anchored:
        segments = [(0, len(words), 0, len(windows) - 1)]
    else:
        first, last = anchored[0], anchored[-1]
        for i in range(first):
            win_of[i] = win_of[first]
        for i in range(last + 1, len(words)):
            win_of[i] = win_of[last]
        segments = []
        for a, b in zip(anchored, anchored[1:]):
            if b > a + 1:
                segments.append((a + 1, b, win_of[a], win_of[b]))
    for lo, hi, wa, wb in segments:   # run words[lo:hi] over windows wa..wb
        if wa == wb:
            for i in range(lo, hi):
                win_of[i] = wa
            continue
        cuts = split_run(hi - lo, [b - lo for b in breaks if lo <= b <= hi], dur[wa:wb + 1])
        bounds = [0, *cuts, hi - lo]
        for k in range(wb - wa + 1):
            for i in range(lo + bounds[k], lo + bounds[k + 1]):
                win_of[i] = wa + k
    out: list[list[int]] = [[] for _ in windows]
    for i, w in enumerate(win_of):
        out[w].append(i)
    return out


def merge_windows(windows: list[dict], max_s: float) -> list[dict]:
    """Consecutive windows merged into chunks of at most max_s (a longer window stays alone); a chunk
    keeps the joined ASR text and the most common non-empty language of its windows. The cuts stay
    where the windows were cut (low energy on the Lead)."""
    from collections import Counter
    groups: list[list[dict]] = []
    for w in windows:
        if groups and w["end"] - groups[-1][0]["start"] <= max_s:
            groups[-1].append(w)
        else:
            groups.append([w])
    out = []
    for g in groups:
        langs = Counter(w["language"] for w in g if w.get("language"))
        out.append({"start": g[0]["start"], "end": g[-1]["end"],
                    "language": langs.most_common(1)[0][0] if langs else "",
                    "text": " ".join(w["text"] for w in g if w["text"])})
    return out
