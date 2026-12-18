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


def lead_energy_share(vocals: np.ndarray, lead: np.ndarray) -> float:
    """Lead energy / Vocal stem energy (= the RMS ratio squared). s01 warns below lead_energy_warn."""
    _same_shape(vocals, lead)
    total = float(np.sum(np.square(vocals, dtype=np.float64)))
    if total == 0.0:
        raise ValueError("vocal stem is silent: lead energy share undefined")
    return float(np.sum(np.square(lead, dtype=np.float64))) / total
