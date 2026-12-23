"""Keep a CTC forced alignment inside a window's core (#20).

eval/ctc_align.py runs MMS_FA on a window padded with real neighbouring audio (#16). Clamping the
Words to the core afterwards collapses a Word that CTC put in the padding onto the core's edge
(zero-length). Instead, frames outside the core may only emit blank: every token then lies in the
core, and CTC still gives each token at least one frame.

numpy only (no torch): unit-tested without the model (tests/test_ctc_core.py).
"""
from __future__ import annotations

import math

import numpy as np


def core_frames(core: tuple[float, float], frame_s: float, n_frames: int) -> tuple[int, int]:
    """Frames first .. last - 1 lie wholly inside core (s): frame k spans [k, k + 1) * frame_s."""
    eps = 1e-9   # float rounding: an edge exactly on a frame boundary counts as on it
    first = max(0, math.ceil(core[0] / frame_s - eps))
    last = min(n_frames, math.floor(core[1] / frame_s + eps))
    return first, max(first, last)


def mask_outside_core(emission: np.ndarray, first: int, last: int, blank: int) -> np.ndarray:
    """Copy of emission [frames, tokens] (log-probs) where frames outside first .. last - 1 can only
    emit blank (the other tokens get -inf)."""
    out = np.array(emission, copy=True)
    outside = np.ones(out.shape[0], dtype=bool)
    outside[first:last] = False
    keep = out[outside, blank].copy()
    out[outside] = -np.inf
    out[outside, blank] = keep
    return out


def min_frames(tokens: list[list[int]]) -> int:
    """Fewest frames a CTC path over the Words' tokens needs: one per token, plus a blank between
    equal adjacent tokens (also across a Word boundary)."""
    flat = [t for word in tokens for t in word]
    return len(flat) + sum(a == b for a, b in zip(flat, flat[1:]))


def emission_chunks(n: int, chunk: int, context: int, hop: int) -> list[tuple[int, int, int, int | None]]:
    """Plan for computing a CTC emission over n samples in pieces (a full song is too long for one
    attention pass): per piece (context start, context end, first kept frame, last kept frame or
    None for the end). Piece k covers samples [k * chunk, (k + 1) * chunk) plus context on both
    sides; frame f of a piece starts at sample context start + f * hop, so the kept frames tile the
    audio once. chunk and context must be multiples of hop."""
    if chunk % hop or context % hop:
        raise ValueError("chunk and context must be multiples of hop")
    plan = []
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        c0, c1 = max(0, s0 - context), min(n, s1 + context)
        plan.append((c0, c1, (s0 - c0) // hop, None if s1 == n else (s1 - c0) // hop))
    return plan
