"""Optimal token alignment for the eval matchers (#25): metrics._match_words and ja_match.match_onsets.

No dependencies, so it runs in the root env and in the asr env (eval/ja_match.py).

The pairing is a longest common subsequence (LCS): the most tokens matched, in order. difflib's
SequenceMatcher, used before, takes the longest common block first and recurses around it; with
repeated choruses that block can pair a Reference chorus with the wrong occurrence in the estimate
and shift every Word in between (Slimane – Mon amour, #22).

LCS rather than Levenshtein: a substitution is no better than a deletion plus an insertion for
scoring, and only matched pairs are used.

Tie-break: many pairings share the maximum count when a line repeats and the estimate has one
repeat less (Tokio Hotel – Automatic: an earliest-match rule paired a stretch with the earlier
occurrence, 7–15 s off). Given token times, the pairing with the smallest sum of |onset
difference| (whole ms) wins; the count always comes first, so timing never buys a match. Left
over ties (or no times): match before skipping the Reference token before skipping the estimate
token, scanning forward.
"""
from __future__ import annotations

from collections.abc import Hashable, Sequence

_SCALE = 10 ** 12   # one matched token outweighs any total time cost in ms
_MATCH, _SKIP_REF, _SKIP_EST = 0, 1, 2


def lcs_pairs(ref: Sequence[Hashable], est: Sequence[Hashable],
              ref_t: Sequence[float] | None = None, est_t: Sequence[float] | None = None
              ) -> list[tuple[int, int]]:
    """(ref index, est index) of a longest common subsequence, both indices increasing; with times
    (seconds, one per token), the one of least total onset difference among the longest."""
    n, m = len(ref), len(est)
    if not n or not m:
        return []
    if (ref_t is None) != (est_t is None):
        raise ValueError("give times for both sequences or for neither")
    timed = ref_t is not None
    if timed and (len(ref_t) != n or len(est_t) != m):
        raise ValueError("one time per token")
    rt = [round(t * 1000) for t in ref_t] if timed else None
    et = [round(t * 1000) for t in est_t] if timed else None
    # suffix scores (matches * _SCALE - cost) of ref[i:] vs est[j:], two rows; moves per cell
    below = [0] * (m + 1)
    moves = [bytearray(m) for _ in range(n)]
    for i in range(n - 1, -1, -1):
        row = [0] * (m + 1)
        mv, a = moves[i], ref[i]
        for j in range(m - 1, -1, -1):
            best, move = below[j], _SKIP_REF
            if row[j + 1] > best:
                best, move = row[j + 1], _SKIP_EST
            if a == est[j]:
                s = below[j + 1] + _SCALE - (abs(rt[i] - et[j]) if timed else 0)
                if s >= best:
                    best, move = s, _MATCH
            row[j] = best
            mv[j] = move
        below = row
    out, i, j = [], 0, 0
    while i < n and j < m:
        move = moves[i][j]
        if move == _MATCH:
            out.append((i, j))
            i += 1
            j += 1
        elif move == _SKIP_REF:
            i += 1
        else:
            j += 1
    return out
