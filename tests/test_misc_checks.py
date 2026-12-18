import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "setup" / "smoke"))
import misc_checks as mc  # noqa: E402


def test_rmvpe_salience_peak_decodes_to_its_bin_pitch():
    # RVC's mapping: bin 0 = 1997.38 cents re 10 Hz = 31.70 Hz (the model card's "32.70 Hz" is off);
    # bins are 20 cents, so bin 180 is 3600 cents = 3 octaves up = 253.6 Hz
    sal = np.zeros((2, 360), dtype=np.float32)
    sal[0, 0] = 0.9
    sal[1, 180] = 0.9
    f0, voiced, conf = mc.rmvpe_f0(sal, threshold=0.35)
    np.testing.assert_allclose(f0, [31.70, 253.6], rtol=1e-4)
    assert voiced.tolist() == [True, True]
    np.testing.assert_allclose(conf, [0.9, 0.9])


def test_rmvpe_frames_below_the_threshold_are_unvoiced_with_f0_zero():
    sal = np.zeros((1, 360), dtype=np.float32)
    sal[0, 100] = 0.2
    f0, voiced, conf = mc.rmvpe_f0(sal, threshold=0.35)
    assert f0.tolist() == [0.0] and voiced.tolist() == [False]
    np.testing.assert_allclose(conf, [0.2], rtol=1e-6)


def test_rmvpe_equal_salience_on_two_bins_decodes_halfway_between_them():
    sal = np.zeros((1, 360), dtype=np.float32)
    sal[0, 0] = sal[0, 1] = 0.8   # 31.70 Hz and 20 cents up -> 10 cents up = 31.70 * 2**(10/1200)
    f0, _, _ = mc.rmvpe_f0(sal, threshold=0.35)
    np.testing.assert_allclose(f0, [31.883], rtol=1e-4)


def track(duration_s=20.0, hop_s=0.010, hz=220.0, voiced_share=0.5):
    times = np.arange(int(round(duration_s / hop_s)) + 1) * hop_s
    voiced = np.arange(len(times)) < voiced_share * len(times)
    return times, np.where(voiced, hz, 0.0), voiced


def test_a_10ms_track_over_the_clip_with_sung_frames_has_no_problems():
    assert mc.f0_problems(*track(), duration_s=20.0) == []


def test_a_track_at_another_hop_is_a_problem():
    problems = mc.f0_problems(*track(hop_s=0.016), duration_s=20.0)
    assert any("hop" in p for p in problems)


def test_a_track_that_stops_before_the_clip_ends_is_a_problem():
    problems = mc.f0_problems(*track(duration_s=15.0), duration_s=20.0)
    assert any("covers" in p for p in problems)


@pytest.mark.parametrize("kwargs", [{"voiced_share": 0.0}, {"voiced_share": 0.01}, {"hz": 30.0}, {"hz": 3000.0}])
def test_a_track_without_enough_sung_frames_is_a_problem(kwargs):
    # singing range 65-1100 Hz (C2-C#6); at least 5 % of frames voiced inside it
    problems = mc.f0_problems(*track(**kwargs), duration_s=20.0)
    assert any("voiced" in p for p in problems)


def test_pulses_every_half_second_give_tempo_120_with_no_residual():
    tempo, residual_ms = mc.pulse_tempo(0.26 + 0.5 * np.arange(40))
    assert tempo == pytest.approx(120.0)
    assert residual_ms == pytest.approx(0.0, abs=1e-6)


def test_pulses_jittering_10ms_around_the_grid_give_about_10ms_residual():
    jitter = 0.010 * np.where(np.arange(200) % 2 == 0, 1.0, -1.0)
    tempo, residual_ms = mc.pulse_tempo(0.5 * np.arange(200) + jitter)
    assert tempo == pytest.approx(120.0, rel=1e-3)
    assert residual_ms == pytest.approx(10.0, rel=0.02)


def test_increasing_pulses_with_a_downbeat_have_no_problems():
    assert mc.pulse_problems([0.26, 0.94, 1.62, 2.28], [0.26]) == []


@pytest.mark.parametrize("pulses, downbeats, word", [
    ([0.26, 0.94, 0.94, 2.28], [0.26], "increasing"),
    ([0.26, 1.62, 0.94, 2.28], [0.26], "increasing"),
    ([0.26], [0.26], "pulses"),
    ([0.26, 0.94, 1.62, 2.28], [], "downbeat"),
])
def test_beat_tracks_that_cannot_give_a_tempo_are_problems(pulses, downbeats, word):
    assert any(word in p.lower() for p in mc.pulse_problems(pulses, downbeats))


def test_agreement_counts_frames_voiced_in_both_and_within_the_cent_tolerance():
    # frame 0: same pitch; 1: 40 cents apart; 2: a semitone apart; 3: only one voiced; 4: neither
    f0_a = np.array([220.0, 220.0, 220.0, 220.0, 0.0])
    f0_b = np.array([220.0, 220.0 * 2 ** (40 / 1200), 220.0 * 2 ** (100 / 1200), 0.0, 0.0])
    va, vb = f0_a > 0, f0_b > 0
    ag = mc.agreement(f0_a, va, f0_b, vb, cents=50)
    assert ag.mask.tolist() == [True, True, False, False, False]
    assert ag.voicing_share == pytest.approx(4 / 5)      # frames 0-2 and 4 agree on voicing
    assert ag.within_cents_share == pytest.approx(2 / 3)  # of the 3 frames voiced in both
