"""Monotonic decode over the aligner's per-slot class log-probs (vm/monotonic.py, #15)."""
import numpy as np
import pytest

from vm.monotonic import decode

K = 30  # classes in these toy windows


def slots(*peaks, low=-12.0, high=-0.1):
    """Log-probs [slots, K]: each slot peaked at its class (a dict {class: logp} for several peaks)."""
    lp = np.full((len(peaks), K), low)
    for i, pk in enumerate(peaks):
        for c, v in (pk.items() if isinstance(pk, dict) else [(pk, high)]):
            lp[i, c] = v
    return lp


def test_an_argmax_already_in_order_is_kept():
    # Word 0: 2-5, Word 1: 5-9 (touching is allowed), Word 2: 12-13
    lp = slots(2, 5, 5, 9, 12, 13)
    res = decode(lp, min_classes=1)
    assert res.classes.tolist() == [2, 5, 5, 9, 12, 13]


def test_an_out_of_order_slot_moves_to_its_best_in_order_class():
    # Word 1's start peaks at 1 (before Word 0's end at 5); its second choice, 6, is in order
    lp = slots(2, 5, {1: -0.5, 6: -1.5}, 9)
    res = decode(lp, min_classes=1)
    assert res.classes.tolist() == [2, 5, 6, 9]


def test_a_word_gets_at_least_min_classes_even_if_start_and_end_peak_on_one_class():
    lp = slots(4, 4, 10, 12)
    res = decode(lp, min_classes=2)
    s, e = res.classes[0], res.classes[1]
    assert e - s >= 2
    assert res.classes[2] >= e


def test_classes_past_the_windows_end_are_never_chosen():
    # the last Word's end peaks at 25, but the window only holds classes 0..19
    lp = slots(2, 5, 8, {25: -0.1, 15: -3.0})
    res = decode(lp, min_classes=1, n_valid=20)
    assert res.classes.tolist() == [2, 5, 8, 15]


def test_too_many_words_for_the_window_shrinks_the_minimum_length_instead_of_failing():
    # 4 Words x 2 classes do not fit into 6 valid classes
    lp = slots(0, 1, 2, 3, 4, 5, 5, 5)
    res = decode(lp, min_classes=2, n_valid=6)
    c = res.classes
    assert all(c[i] <= c[i + 1] for i in range(len(c) - 1))
    assert c.max() < 6


def test_a_floor_stops_one_confidently_wrong_slot_from_pulling_its_neighbours_along():
    # Word 0 sits at 10-12 (second choices 2-4 at -10). Word 1's start is sure of class 5 (out of
    # order) and near-impossible anywhere else (-50).
    lp = np.full((4, K), -50.0)
    lp[0, 10], lp[0, 2] = -0.1, -10.0
    lp[1, 12], lp[1, 4] = -0.1, -10.0
    lp[2, 5] = -0.1
    lp[3, 20] = -0.1
    # without a floor, moving Word 0 (cost 2 x 10) beats moving Word 1's start (cost 50)
    assert decode(lp, min_classes=1).classes.tolist() == [2, 4, 5, 20]
    # with a floor of -5 per slot, overriding the one wrong slot is the cheaper path
    c = decode(lp, min_classes=1, floor=-5.0).classes.tolist()
    assert c[:2] == [10, 12] and c[3] == 20 and 12 <= c[2] <= 20


def test_each_word_gets_the_lower_probability_of_its_two_chosen_classes_as_confidence():
    lp = slots(2, 5, {1: np.log(0.6), 6: np.log(0.3)}, 9, high=np.log(0.9))
    res = decode(lp, min_classes=1)
    assert res.confidence == pytest.approx([0.9, 0.3])


def test_no_words_decode_to_nothing():
    res = decode(np.zeros((0, K)))
    assert res.classes.tolist() == [] and res.confidence == []


def test_classes_before_first_valid_are_never_chosen_and_keep_their_index():
    # padding before the window's core: Word 0's start peaks at 1, the core starts at class 3
    lp = slots({1: -0.1, 4: -2.0}, 6, 8, 9)
    res = decode(lp, min_classes=1, first_valid=3, n_valid=20)
    assert res.classes.tolist() == [4, 6, 8, 9]
