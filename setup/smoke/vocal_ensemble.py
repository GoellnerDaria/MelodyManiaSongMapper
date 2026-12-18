"""Vocal ensemble: average the vocal waveforms of several separation models into one Vocal stem.

numpy only, so the root test suite can import it (tests/test_vocal_ensemble.py); setup/smoke/sep.py uses
it now; s01 can take it over once the ensemble is enabled (the phase 2 MVP runs one model).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def average_stems(stems: Sequence[np.ndarray]) -> np.ndarray:
    """Sample-wise mean of equally shaped (channels, samples) stems, as float32."""
    if not stems:
        raise ValueError("no stems to average")
    shapes = {s.shape for s in stems}
    if len(shapes) != 1:
        raise ValueError(f"stems differ in shape: {sorted(shapes)}")
    return np.mean(np.stack(stems), axis=0, dtype=np.float64).astype(np.float32)
