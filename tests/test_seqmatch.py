"""Optimal token alignment (eval/seqmatch.py, #25)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from seqmatch import lcs_pairs  # noqa: E402


def test_the_most_tokens_are_matched_in_order():
    # one longest pairing: a, b, d (skipping x, y and the estimate's c)
    assert lcs_pairs("xabyd", "acbd") == [(1, 0), (2, 2), (4, 3)]


def test_without_times_a_tie_goes_to_the_earliest_match():
    assert lcs_pairs("aa", "a") == [(0, 0)]
    assert lcs_pairs("a", "aa") == [(0, 0)]


def test_with_times_a_tie_goes_to_the_nearest_occurrence_but_never_costs_a_match():
    assert lcs_pairs("aa", "a", [1.0, 9.0], [8.0]) == [(1, 0)]
    # "ab" far off still beats a single near "b"
    assert lcs_pairs("ab", "ab", [0.0, 1.0], [50.0, 51.0]) == [(0, 0), (1, 1)]


def test_times_must_come_for_both_sides_one_per_token():
    with pytest.raises(ValueError):
        lcs_pairs("ab", "ab", [0.0, 1.0], None)
    with pytest.raises(ValueError):
        lcs_pairs("ab", "ab", [0.0], [0.0, 1.0])
