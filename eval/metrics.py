"""Chart-vs-chart metrics. Both inputs are vm.ultrastar.Song objects (reference and estimate).

| Area        | Metric                                                                  |
| Lyrics      | WER vs. reference text (normalized)                                      |
| Word timing | mean absolute word-onset error, share within 300 ms                      |
| Notes       | onset F1 (±50 ms), onset+pitch F1, onset+pitch+offset F1, octave errors |
|             | (estimate first moved by whole octaves to the Reference, see octave_align) |
| Grid        | BPM match within 1 % (allowing ×2 / ×0.5), GAP error ms (only if BPM matches)|
| Chart       | line-break F1 (±1 ref beat), golden-note overlap (time IoU)              |
"""
from __future__ import annotations

import math
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vm import ultrastar as us  # noqa: E402
from seqmatch import lcs_pairs  # noqa: E402

ONSET_TOL_S = 0.05
PITCH_TOL_CENTS = 50.0
OFFSET_RATIO = 0.2
WORD_WITHIN_S = 0.3
BPM_TOL = 0.01
PITCH_OFFSET_WARN_ST = 1.5  # |pitch_offset_st| above this: key mismatch or wrong pitch, flag the song

LANG_CODES = {"english": "en", "german": "de", "deutsch": "de", "french": "fr", "spanish": "es",
              "italian": "it", "portuguese": "pt", "dutch": "nl", "polish": "pl", "swedish": "sv",
              "danish": "da", "norwegian": "no", "finnish": "fi", "russian": "ru", "japanese": "ja",
              "korean": "ko", "turkish": "tr", "czech": "cz"}

# Notes that carry a pitch the game scores. F = freestyle, R/G = rap (pitch ignored in game).
PITCHED = {":", "*"}


# --- lyrics ----------------------------------------------------------------------------------
def lang_code(song: us.Song) -> str:
    lang = song.headers.get("LANGUAGE", "English").split(",")[0].strip().lower()
    return LANG_CODES.get(lang, lang[:2] or "en")


def _num_to_words(tok: str, lang: str) -> str:
    try:
        from num2words import num2words
        return num2words(int(tok), lang=lang)
    except Exception:
        return tok


def normalize_words(text: str, lang: str = "en") -> list[str]:
    """Lowercase, strip punctuation (apostrophes too), numbers -> words, NFC."""
    text = unicodedata.normalize("NFC", text.lower()).replace("~", "")
    text = re.sub(r"[’'`´]", "", text)
    text = re.sub(r"[^\w\s]|_", " ", text)
    out = []
    for tok in text.split():
        if tok.isdigit():
            out += re.sub(r"[^\w\s]", " ", _num_to_words(tok, lang)).split()
        else:
            out.append(tok)
    return out


def wer(ref: list[str], hyp: list[str]) -> float:
    if not ref:
        return float("nan") if not hyp else 1.0
    import jiwer
    return float(jiwer.wer(" ".join(ref), " ".join(hyp) if hyp else ""))


def _match_words(ref: list[str], est: list[str], ref_t: list[float] | None = None,
                 est_t: list[float] | None = None) -> list[tuple[int, int]]:
    """(ref index, est index) of the matched tokens: the most tokens in order (LCS); with onset
    times, ties go to the least total onset difference (eval/seqmatch.py, #25)."""
    return lcs_pairs(ref, est, ref_t, est_t)


def lyric_metrics(ref: us.Song, est: us.Song) -> dict:
    lang = lang_code(ref)
    rw = [(w, a) for word, a, _ in us.words(ref) for w in normalize_words(word, lang)]
    ew = [(w, a) for word, a, _ in us.words(est) for w in normalize_words(word, lang)]
    out = {"wer": wer([w for w, _ in rw], [w for w, _ in ew])}
    pairs = _match_words([w for w, _ in rw], [w for w, _ in ew], [a for _, a in rw], [a for _, a in ew])
    if pairs:
        err = np.array([abs(rw[i][1] - ew[j][1]) for i, j in pairs])
        out["word_onset_mae_ms"] = float(err.mean() * 1000)
        # share of *reference* words that were matched and within 300 ms
        out["word_within_300ms"] = float((err <= WORD_WITHIN_S).sum() / len(rw))
    else:
        out["word_onset_mae_ms"] = float("nan")
        out["word_within_300ms"] = 0.0 if rw else float("nan")
    return out


# --- notes -----------------------------------------------------------------------------------
def chart_notes(song: us.Song, track: str = "P1") -> tuple[np.ndarray, np.ndarray]:
    """(intervals [N,2] in seconds, pitches [N] in Hz) of the pitched notes."""
    iv, hz = [], []
    for n in song.notes(track):
        if n.type not in PITCHED:
            continue
        iv.append((song.beat_to_s(n.beat), song.beat_to_s(n.beat + n.length)))
        hz.append(440.0 * 2 ** ((n.midi - 69) / 12))
    return np.array(iv, dtype=float).reshape(-1, 2), np.array(hz, dtype=float)


def octave_error_rate(ref_iv, ref_hz, est_iv, est_hz) -> float:
    """Among onset-matched note pairs: share whose pitch is off by a whole number of octaves (≠ 0)."""
    from mir_eval.transcription import match_note_onsets
    if len(ref_iv) == 0 or len(est_iv) == 0:
        return float("nan")
    pairs = match_note_onsets(ref_iv, est_iv, onset_tolerance=ONSET_TOL_S, strict=False)
    if not pairs:
        return float("nan")
    errs = 0
    for i, j in pairs:
        semis = 12 * math.log2(est_hz[j] / ref_hz[i])
        octs = round(semis / 12)
        if octs != 0 and abs(semis - 12 * octs) <= 0.5:
            errs += 1
    return errs / len(pairs)


def octave_align(ref_iv, ref_hz, est_iv, est_hz) -> tuple[int, float]:
    """(octave shift, residual offset in semitones) of the estimate against the Reference.

    Game charts are often notated whole octaves off the sung pitch (UltraStar-style games ignore
    the octave when scoring a singer), so a whole-song octave offset says nothing about the
    transcriber. Over onset-matched note pairs: shift = median semitone difference / 12, rounded;
    residual = median difference left after that shift. A residual well away from 0 means a key
    mismatch or a wrong pitch track and is only reported, never aligned away.
    """
    from mir_eval.transcription import match_note_onsets
    if len(ref_iv) == 0 or len(est_iv) == 0:
        return 0, float("nan")
    pairs = match_note_onsets(ref_iv, est_iv, onset_tolerance=ONSET_TOL_S, strict=False)
    if not pairs:
        return 0, float("nan")
    diffs = np.array([12 * math.log2(est_hz[j] / ref_hz[i]) for i, j in pairs])
    shift = int(round(float(np.median(diffs)) / 12))
    return shift, float(np.median(diffs - 12 * shift))


def note_metrics(ref: us.Song, est: us.Song) -> dict:
    """Note metrics after moving the estimate by whole octaves to the Reference (octave_align);
    octave_error_rate then counts only octave jumps within the song."""
    from mir_eval.transcription import onset_precision_recall_f1, precision_recall_f1_overlap
    r_iv, r_hz = chart_notes(ref)
    e_iv, e_hz = chart_notes(est)
    out = {"n_ref_notes": len(r_iv), "n_est_notes": len(e_iv)}
    if len(r_iv) == 0 or len(e_iv) == 0:
        return out | {"onset_f1": 0.0, "onset_pitch_f1": 0.0, "onset_pitch_offset_f1": 0.0,
                      "octave_error_rate": float("nan"), "octave_shift": 0,
                      "pitch_offset_st": float("nan")}
    shift, residual = octave_align(r_iv, r_hz, e_iv, e_hz)
    out["octave_shift"], out["pitch_offset_st"] = shift, residual
    e_hz = e_hz * 2.0 ** -shift
    out["onset_f1"] = onset_precision_recall_f1(r_iv, e_iv, onset_tolerance=ONSET_TOL_S)[2]
    out["onset_pitch_f1"] = precision_recall_f1_overlap(
        r_iv, r_hz, e_iv, e_hz, onset_tolerance=ONSET_TOL_S, pitch_tolerance=PITCH_TOL_CENTS,
        offset_ratio=None)[2]
    out["onset_pitch_offset_f1"] = precision_recall_f1_overlap(
        r_iv, r_hz, e_iv, e_hz, onset_tolerance=ONSET_TOL_S, pitch_tolerance=PITCH_TOL_CENTS,
        offset_ratio=OFFSET_RATIO)[2]
    out["octave_error_rate"] = octave_error_rate(r_iv, r_hz, e_iv, e_hz)
    return out


# --- grid ------------------------------------------------------------------------------------
def grid_metrics(ref: us.Song, est: us.Song) -> dict:
    ratio = est.bpm / ref.bpm
    match = any(abs(ratio * f - 1) <= BPM_TOL for f in (1.0, 0.5, 2.0))
    if not match:
        # Two unrelated grids: comparing their GAPs measures nothing. NaN drops out of averages.
        return {"bpm_ratio": ratio, "bpm_match": 0.0, "gap_err_ms": float("nan"),
                "grid_phase_err_ms": float("nan")}
    gap_err = abs(est.gap_ms - ref.gap_ms)
    # Distance of the estimated GAP to the nearest reference quarter note (4 UltraStar beats):
    # a GAP one bar off is a different but valid grid choice, a phase error is not.
    q = 4 * ref.beat_ms
    d = (est.gap_ms - ref.gap_ms) % q
    return {"bpm_ratio": ratio, "bpm_match": 1.0, "gap_err_ms": gap_err,
            "grid_phase_err_ms": min(d, q - d)}


# --- chart -----------------------------------------------------------------------------------
def _f1(n_match: int, n_ref: int, n_est: int) -> float:
    if n_ref == 0 and n_est == 0:
        return float("nan")
    p = n_match / n_est if n_est else 0.0
    r = n_match / n_ref if n_ref else 0.0
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def line_break_f1(ref: us.Song, est: us.Song) -> float:
    from mir_eval.util import match_events
    rb = np.array([ref.beat_to_s(ln.break_beat) for ln in ref.lines if ln.break_beat is not None])
    eb = np.array([est.beat_to_s(ln.break_beat) for ln in est.lines if ln.break_beat is not None])
    if len(rb) == 0 or len(eb) == 0:
        return _f1(0, len(rb), len(eb))
    matches = match_events(rb, eb, ref.beat_ms / 1000.0)
    return _f1(len(matches), len(rb), len(eb))


def _union(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _length(iv) -> float:
    return sum(b - a for a, b in iv)


def _intersection(x, y) -> float:
    i = j = 0
    tot = 0.0
    while i < len(x) and j < len(y):
        lo, hi = max(x[i][0], y[j][0]), min(x[i][1], y[j][1])
        tot += max(0.0, hi - lo)
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return tot


def golden_overlap(ref: us.Song, est: us.Song) -> float:
    """Time IoU of golden notes (* and G)."""
    def gold(s):
        return _union([(s.beat_to_s(n.beat), s.beat_to_s(n.beat + n.length))
                       for n in s.notes() if n.type in ("*", "G")])
    g_r, g_e = gold(ref), gold(est)
    inter = _intersection(g_r, g_e)
    union = _length(g_r) + _length(g_e) - inter
    return float("nan") if union == 0 else inter / union


# --- all -------------------------------------------------------------------------------------
METRICS = ["wer", "word_onset_mae_ms", "word_within_300ms", "onset_f1", "onset_pitch_f1",
           "onset_pitch_offset_f1", "octave_error_rate", "bpm_match", "gap_err_ms",
           "grid_phase_err_ms", "line_break_f1", "golden_overlap"]
# direction: +1 = higher is better, -1 = lower is better (for compare.py)
DIRECTION = {"wer": -1, "word_onset_mae_ms": -1, "octave_error_rate": -1, "gap_err_ms": -1,
             "grid_phase_err_ms": -1}


def score(ref: us.Song, est: us.Song) -> dict:
    out = {}
    out |= lyric_metrics(ref, est)
    out |= note_metrics(ref, est)
    out |= grid_metrics(ref, est)
    out["line_break_f1"] = line_break_f1(ref, est)
    out["golden_overlap"] = golden_overlap(ref, est)
    return out


def aggregate(rows: list[dict]) -> dict:
    """nan-aware mean of each metric over songs."""
    out = {}
    for m in METRICS:
        vals = [r[m] for r in rows if m in r and r[m] is not None and not math.isnan(r[m])]
        out[m] = float(np.mean(vals)) if vals else float("nan")
    return out
