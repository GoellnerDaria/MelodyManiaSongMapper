"""Karaoke split: the karaoke model gives the Lead; the Backing is the rest of the Vocal stem.

numpy only, so the root test suite can import it (tests/test_karaoke_split.py); setup/smoke/sep.py
uses it now, s01 takes it over in phase 2.
"""
from __future__ import annotations

import numpy as np


def _same_shape(vocals: np.ndarray, lead: np.ndarray) -> None:
    if vocals.shape != lead.shape:
        raise ValueError(f"lead shape {lead.shape} differs from vocals shape {vocals.shape}")


def backing_of(vocals: np.ndarray, lead: np.ndarray) -> np.ndarray:
    """Backing = Vocal stem − Lead, sample-wise, for equally shaped (channels, samples) arrays."""
    _same_shape(vocals, lead)
    return (vocals.astype(np.float64) - lead).astype(np.float32)


def energy_share(whole: np.ndarray, part: np.ndarray) -> float:
    """Energy of part / energy of whole (= the RMS ratio squared), e.g. Lead of the Vocal stem
    (s01 warns below lead_energy_warn) or Dry lead of the Lead."""
    if whole.shape != part.shape:
        raise ValueError(f"part shape {part.shape} differs from whole shape {whole.shape}")
    total = float(np.sum(np.square(whole, dtype=np.float64)))
    if total == 0.0:
        raise ValueError("whole is silent: energy share undefined")
    return float(np.sum(np.square(part, dtype=np.float64))) / total
