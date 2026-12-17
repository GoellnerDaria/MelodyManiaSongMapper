"""Metric tests on tiny synthetic charts."""
import copy
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

import metrics  # noqa: E402
from vm import ultrastar as us  # noqa: E402

# BPM 300 -> one beat = 50 ms. GAP 1000 ms.
REF = """#TITLE:t
#ARTIST:a
#MP3:a.mp3
#BPM:300
#GAP:1000
#LANGUAGE:English
: 0 8 0 Hel
: 8 8 2 lo␣
: 20 8 4 two␣
- 32
* 40 16 5 world␣
: 60 8 7 77␣
E
""".replace("␣", " ")  # ␣ marks meaningful trailing spaces


def ref():
    return us.parse(REF)


def test_identical_chart_is_perfect():
    m = metrics.score(ref(), ref())
    assert m["wer"] == 0
    assert m["word_onset_mae_ms"] == 0 and m["word_within_300ms"] == 1
    for k in ("onset_f1", "onset_pitch_f1", "onset_pitch_offset_f1", "bpm_match",
              "line_break_f1", "golden_overlap"):
        assert m[k] == pytest.approx(1.0), k
    assert m["octave_error_rate"] == 0 and m["gap_err_ms"] == 0 and m["grid_phase_err_ms"] == 0


def test_normalize_words_numbers_and_punctuation():
    assert metrics.normalize_words("Don't STOP, 77!") == ["dont", "stop", "seventy", "seven"]


def test_wer_counts_substitution():
    est = ref()
    est.lines[0].notes[2].text = "too "
    m = metrics.lyric_metrics(ref(), est)
    # ref words: hello two world seventy seven -> 1 substitution / 5
    assert m["wer"] == pytest.approx(1 / 5)


def test_whole_song_octave_shift_is_aligned_away():
    # Charts are often notated whole octaves off the sung pitch (the game ignores octave), so the
    # estimate is moved by whole octaves to the Reference before pitch scoring.
    for octaves in (1, -2):
        est = ref()
        for n in est.notes():
            n.pitch += 12 * octaves
        m = metrics.note_metrics(ref(), est)
        assert m["octave_shift"] == octaves
        assert m["onset_pitch_f1"] == pytest.approx(1.0)
        assert m["octave_error_rate"] == 0
        assert m["pitch_offset_st"] == 0


def test_octave_jump_within_song_is_still_an_error():
    est = ref()
    est.notes()[0].pitch += 12  # one of five pitched notes jumps an octave
    m = metrics.note_metrics(ref(), est)
    assert m["octave_shift"] == 0
    assert m["onset_pitch_f1"] == pytest.approx(0.8)
    assert m["octave_error_rate"] == pytest.approx(1 / 5)


def test_non_octave_offset_is_reported_not_aligned():
    est = ref()
    for n in est.notes():
        n.pitch += 17  # one octave + 5 semitones
    m = metrics.note_metrics(ref(), est)
    assert m["octave_shift"] == 1
    assert m["pitch_offset_st"] == pytest.approx(5.0)
    assert m["onset_pitch_f1"] == 0.0


def test_semitone_error_is_not_octave_error():
    est = ref()
    est.notes()[0].pitch += 1
    m = metrics.note_metrics(ref(), est)
    assert m["octave_error_rate"] == 0
    assert m["onset_pitch_f1"] == pytest.approx(0.8)  # 4 of 5 pitched notes match


def test_onset_shift_beyond_tolerance():
    est = ref()
    est.headers["GAP"] = "1060"  # every note 60 ms late (> 50 ms)
    m = metrics.note_metrics(ref(), est)
    assert m["onset_f1"] == 0.0
    w = metrics.lyric_metrics(ref(), est)
    assert w["word_onset_mae_ms"] == pytest.approx(60)
    assert w["word_within_300ms"] == 1.0


def test_bpm_match_allows_double_and_half():
    for bpm, ok in (("600", 1.0), ("150", 1.0), ("302", 1.0), ("310", 0.0), ("200", 0.0)):
        est = ref()
        est.headers["BPM"] = bpm
        assert metrics.grid_metrics(ref(), est)["bpm_match"] == ok, bpm


def test_grid_phase_ignores_whole_quarter_shifts():
    est = ref()
    est.headers["GAP"] = str(1000 + 4 * 50 * 3)  # 3 quarter notes later
    g = metrics.grid_metrics(ref(), est)
    assert g["gap_err_ms"] == pytest.approx(600)
    assert g["grid_phase_err_ms"] == pytest.approx(0)
    est.headers["GAP"] = "1030"
    assert metrics.grid_metrics(ref(), est)["grid_phase_err_ms"] == pytest.approx(30)


def test_line_break_f1_tolerance_one_beat():
    est = ref()
    est.lines[0].break_beat = 33  # 1 beat off: ok
    assert metrics.line_break_f1(ref(), est) == pytest.approx(1.0)
    est.lines[0].break_beat = 36  # 4 beats off: miss
    assert metrics.line_break_f1(ref(), est) == 0.0


def test_golden_overlap_partial():
    est = ref()
    est.lines[1].notes[0].type = ":"
    est.lines[1].notes[1].type = "*"  # different note golden -> no overlap
    assert metrics.golden_overlap(ref(), est) == 0.0
    est2 = copy.deepcopy(ref())
    est2.lines[1].notes[0].length = 8  # half of the golden note
    assert metrics.golden_overlap(ref(), est2) == pytest.approx(0.5)


def test_freestyle_and_rap_excluded_from_note_metrics():
    est = ref()
    est.notes()[0].type = "F"
    iv, hz = metrics.chart_notes(est)
    assert len(iv) == 4


def test_empty_estimate():
    est = us.parse("#TITLE:t\n#ARTIST:a\n#MP3:a.mp3\n#BPM:300\n#GAP:1000\nE\n")
    m = metrics.score(ref(), est)
    assert m["onset_pitch_f1"] == 0 and m["wer"] == 1.0
    assert math.isnan(m["octave_error_rate"])


def test_aggregate_ignores_nan():
    agg = metrics.aggregate([{"wer": 0.2}, {"wer": float("nan")}, {"wer": 0.4}])
    assert agg["wer"] == pytest.approx(0.3)


def test_gap_is_not_scored_when_bpm_does_not_match():
    est = ref()
    est.headers["BPM"] = "378"
    est.headers["GAP"] = "1030"
    g = metrics.grid_metrics(ref(), est)
    assert g["bpm_match"] == 0.0
    assert math.isnan(g["gap_err_ms"]) and math.isnan(g["grid_phase_err_ms"])
