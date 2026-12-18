"""Pure-numpy helpers for the misc smoke test (setup/smoke/misc.py), unit-tested in tests/.

- rmvpe_f0: decode the RMVPE ONNX salience (Scicom-intl/rmvpe-onnx) into f0 / voicing / confidence
  the way RVC does (the repo's pitch_onnx.py hardcodes the CPU provider and clips the edge window).
- f0_problems: is an f0 track at the hop, over the whole clip, with enough frames sung in range?
- agreement: s05's agreement mask (both voiced, within N cents) and how much the two trackers agree.
- pulse_tempo / pulse_problems: Tempo + residual of the Pulse fit; are the Beat This! outputs usable?
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# RMVPE (RVC's mapping): 360 bins of 20 cents from 1997.38 cents re 10 Hz = 31.70 Hz.
RMVPE_CENTS = 1997.3794084376191 + 20.0 * np.arange(360)
SINGING_HZ = (65.0, 1100.0)    # C2-C#6: a plausible sung f0
MIN_SUNG_SHARE = 0.05          # a clip with singing has at least this share of frames voiced in range


def rmvpe_f0(salience: np.ndarray, threshold: float, width: int = 4):
    """salience [T, 360] -> (f0 Hz [T], voiced bool [T], confidence [T]); f0 is 0 where unvoiced.

    Pitch = salience-weighted mean of the bins within `width` of the peak; confidence = peak salience.
    Like RVC's decoder (and unlike pitch_onnx.py, which clips the window and so repeats edge bins),
    the window is zero-padded past bins 0 and 359.
    """
    sal = np.asarray(salience, dtype=np.float64)
    conf = sal.max(1)
    padded = np.pad(sal, ((0, 0), (width, width)))
    cents_padded = np.pad(RMVPE_CENTS, width)
    idx = sal.argmax(1)[:, None] + np.arange(2 * width + 1)[None, :]   # peak +- width in padded coords
    w = np.maximum(np.take_along_axis(padded, idx, 1), 0)
    cents = (w * cents_padded[idx]).sum(1) / np.maximum(w.sum(1), 1e-12)
    voiced = conf > threshold
    return np.where(voiced, 10.0 * 2 ** (cents / 1200.0), 0.0), voiced, conf


def f0_problems(times, f0, voiced, duration_s: float, hop_s: float = 0.010) -> list[str]:
    """What is wrong with an f0 track for a clip of duration_s; [] if it looks sane."""
    times = np.asarray(times, dtype=np.float64)
    problems = []
    steps = np.diff(times)
    if len(steps) == 0 or not np.allclose(steps, hop_s, atol=1e-4):
        got = f"{np.median(steps) * 1000:.1f} ms" if len(steps) else "fewer than 2 frames"
        problems.append(f"hop is {got}, expected {hop_s * 1000:.0f} ms")
    if len(times) == 0 or times[0] > hop_s or times[-1] < duration_s - hop_s:
        span = f"{times[0]:.2f}-{times[-1]:.2f} s" if len(times) else "nothing"
        problems.append(f"track covers {span}, clip is 0-{duration_s:.2f} s")
    f0, voiced = np.asarray(f0, dtype=np.float64), np.asarray(voiced, dtype=bool)
    sung = voiced & (f0 >= SINGING_HZ[0]) & (f0 <= SINGING_HZ[1])
    share = sung.mean() if len(sung) else 0.0
    if share < MIN_SUNG_SHARE:
        problems.append(f"only {share:.1%} of frames voiced within {SINGING_HZ[0]:.0f}-"
                        f"{SINGING_HZ[1]:.0f} Hz (need {MIN_SUNG_SHARE:.0%}; {voiced.mean() if len(voiced) else 0:.1%} voiced at all)")
    return problems


def pulse_tempo(pulses) -> tuple[float, float]:
    """Pulse times (s) -> (Tempo in BPM, residual RMS in ms) of the least-squares fit index -> time."""
    t = np.asarray(pulses, dtype=np.float64)
    slope, intercept = np.polyfit(np.arange(len(t)), t, 1)
    residual = t - (slope * np.arange(len(t)) + intercept)
    return 60.0 / slope, float(np.sqrt(np.mean(residual ** 2)) * 1000.0)


def pulse_problems(pulses, downbeats) -> list[str]:
    """What is wrong with Beat This! output (Pulse and Downbeat times, s); [] if it looks sane."""
    p = np.asarray(pulses, dtype=np.float64)
    problems = []
    if len(p) < 2:
        problems.append(f"{len(p)} pulses, need at least 2 for a Tempo")
    elif not (np.diff(p) > 0).all():
        problems.append("pulse times are not strictly increasing")
    if len(downbeats) == 0:
        problems.append("no downbeat")
    return problems


@dataclass(frozen=True)
class Agreement:
    mask: np.ndarray            # per frame: both voiced and within the cent tolerance (s05 step 2)
    voicing_share: float        # share of frames where both trackers make the same voicing call
    within_cents_share: float   # of the frames voiced in both, the share within the tolerance


def agreement(f0_a, voiced_a, f0_b, voiced_b, cents: float) -> Agreement:
    """Compare two f0 tracks frame by frame (same hop; the longer one is cut to the shorter)."""
    n = min(len(f0_a), len(f0_b))
    fa, fb = np.asarray(f0_a, dtype=np.float64)[:n], np.asarray(f0_b, dtype=np.float64)[:n]
    va, vb = np.asarray(voiced_a, dtype=bool)[:n], np.asarray(voiced_b, dtype=bool)[:n]
    both = va & vb
    diff = 1200 * np.abs(np.log2(np.where(both, fa, 1.0) / np.where(both, fb, 1.0)))
    mask = both & (diff <= cents)
    return Agreement(mask, float((va == vb).mean()) if n else 0.0,
                     float(mask.sum() / both.sum()) if both.any() else 0.0)
