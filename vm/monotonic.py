"""Monotonic decode over Qwen3-ForcedAligner's per-slot class log-probs (#15).

The aligner predicts each Word's start and end as one of ~5000 classes of 80 ms, one distribution
per slot (slot 2k = Word k's start, 2k+1 its end). qwen-asr takes the argmax per slot and repairs
the order afterwards (fix_timestamp), which collapses Words. This decode instead picks the in-order
path with the highest total log-prob (dynamic programming with a running max, O(slots x classes)):

- a Word's end >= its start + min_classes;
- the next Word's start >= the previous Word's end;
- classes outside first_valid .. n_valid - 1 (past the window's end, or in its padding) are never
  chosen.

numpy only (no torch): unit-tested without the model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Decoded:
    classes: np.ndarray       # [slots] chosen class per slot
    confidence: list[float]   # per Word: min(p(start class), p(end class)), from the unfloored log-probs


def decode(logprobs: np.ndarray, min_classes: int = 1, n_valid: int | None = None,
           floor: float | None = None, first_valid: int = 0) -> Decoded:
    """Best in-order path. logprobs [2 * n_words, n_classes]; only classes first_valid .. n_valid - 1
    may be chosen (the window, or its core when the audio was padded); the returned classes keep
    their index in logprobs.

    If n_words * min_classes does not fit into the window, min_classes shrinks to what fits (0 at
    worst: zero-length Words, still in order) rather than failing.
    floor: per-slot cost cap; log-probs below it count as the floor, so a slot that is sure of an
    out-of-order class costs at most -floor to override instead of pulling its neighbours along.
    """
    raw = np.asarray(logprobs, dtype=np.float64)
    if n_valid is not None:
        raw = raw[:, :max(first_valid + 1, n_valid)]
    raw = raw[:, first_valid:]
    lp = raw if floor is None else np.maximum(raw, floor)
    n_slots, n_classes = lp.shape
    if n_slots == 0:
        return Decoded(classes=np.zeros(0, dtype=np.int64), confidence=[])
    min_classes = min(min_classes, (n_classes - 1) // max(1, n_slots // 2))
    back = np.zeros((n_slots, n_classes), dtype=np.int64)
    score = lp[0].copy()
    for i in range(1, n_slots):
        gap = min_classes if i % 2 else 0
        # best predecessor at or below each class: running max over the previous slot's scores
        run_arg = _running_argmax(score)
        prev = np.full(n_classes, -np.inf)
        idx = np.full(n_classes, -1, dtype=np.int64)
        if gap < n_classes:
            prev[gap:] = score[run_arg[: n_classes - gap]]
            idx[gap:] = run_arg[: n_classes - gap]
        score = lp[i] + prev
        back[i] = idx
    classes = np.zeros(n_slots, dtype=np.int64)
    classes[-1] = int(np.argmax(score))
    for i in range(n_slots - 1, 0, -1):
        classes[i - 1] = back[i, classes[i]]
    p = np.exp(raw[np.arange(n_slots), classes])
    return Decoded(classes=classes + first_valid, confidence=[float(min(p[i], p[i + 1])) for i in range(0, n_slots - 1, 2)])


def _running_argmax(x: np.ndarray) -> np.ndarray:
    """For each k: an index j <= k with x[j] = max(x[:k + 1]) (the latest on ties)."""
    is_max = x >= np.maximum.accumulate(x)
    return np.maximum.accumulate(np.where(is_max, np.arange(len(x)), 0))
