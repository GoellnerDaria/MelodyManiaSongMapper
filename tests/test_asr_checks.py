import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "setup" / "smoke"))
import asr_checks as ac  # noqa: E402


def w(text, start, end):
    return {"text": text, "start": start, "end": end}


def spans(words):
    return [(x["text"], round(x["start"], 3), round(x["end"], 3)) for x in words]


def test_collapsed_run_between_neighbours_is_spread_over_the_gap_by_character_count():
    # Dry lead on short.wav: "him" and "I" both collapse onto 9.68 / 9.76 between "with" and "can't"
    words = [w("with", 9.04, 9.68), w("him", 9.68, 9.68), w("I", 9.76, 9.76), w("can't", 10.32, 10.40)]
    fixed, changed = ac.spread_collapsed(words, min_s=0.04, duration_s=20.0)
    # gap 9.68-10.32 = 0.64 s; each Word gets 0.04 s, the remaining 0.56 s goes 3:1 by characters
    assert spans(fixed) == [("with", 9.04, 9.68), ("him", 9.68, 10.14), ("I", 10.14, 10.32),
                            ("can't", 10.32, 10.40)]
    assert changed == 2


def test_collapsed_first_word_ends_at_its_neighbour_and_starts_no_earlier_than_the_model_put_it():
    # Dry lead: "Give" collapses to 2.96 right before "me" 2.96-3.04; no left neighbour, so the span
    # is not stretched back to the clip start: it starts at the collapsed time, or min_s earlier
    words = [w("Give", 2.96, 2.96), w("me", 2.96, 3.04)]
    fixed, changed = ac.spread_collapsed(words, min_s=0.04, duration_s=20.0)
    assert spans(fixed) == [("Give", 2.92, 2.96), ("me", 2.96, 3.04)]
    assert changed == 1


def test_collapsed_last_word_starts_at_its_neighbour_and_ends_no_earlier_than_the_model_put_it():
    words = [w("someone", 15.68, 17.36), w("else", 17.36, 17.36)]
    fixed, _ = ac.spread_collapsed(words, min_s=0.04, duration_s=20.0)
    assert spans(fixed) == [("someone", 15.68, 17.36), ("else", 17.36, 17.40)]


def test_edge_run_never_leaves_the_clip():
    words = [w("a", 0.0, 0.0), w("b", 0.0, 0.0), w("c", 0.01, 0.5)]
    fixed, _ = ac.spread_collapsed(words, min_s=0.04, duration_s=1.0)
    assert fixed[0]["start"] == 0.0
    words = [w("a", 0.2, 0.99), w("b", 1.0, 1.0)]
    fixed, _ = ac.spread_collapsed(words, min_s=0.04, duration_s=1.0)
    assert fixed[-1]["end"] == 1.0


def test_run_in_a_gap_too_narrow_for_min_s_borrows_time_from_both_neighbours():
    words = [w("a", 1.0, 1.5), w("b", 1.5, 1.5), w("c", 1.5, 2.0)]
    fixed, changed = ac.spread_collapsed(words, min_s=0.04, duration_s=20.0)
    assert spans(fixed) == [("a", 1.0, 1.48), ("b", 1.48, 1.52), ("c", 1.52, 2.0)]
    assert changed == 3   # the trimmed neighbours count as changed


def test_a_clip_whose_words_all_collapsed_is_spread_from_the_collapsed_time():
    words = [w("a", 3.0, 3.0), w("bb", 3.0, 3.0)]
    fixed, changed = ac.spread_collapsed(words, min_s=0.04, duration_s=20.0)
    assert spans(fixed) == [("a", 3.0, 3.04), ("bb", 3.04, 3.08)]
    assert changed == 2


def test_words_with_a_span_are_left_alone_and_the_input_is_not_changed():
    words = [w("a", 1.0, 1.2), w("b", 1.3, 1.5)]
    fixed, changed = ac.spread_collapsed(words, min_s=0.04, duration_s=20.0)
    assert fixed == words and fixed is not words and changed == 0
    collapsed = [w("a", 1.0, 1.0), w("b", 1.3, 1.5)]
    ac.spread_collapsed(collapsed, min_s=0.04, duration_s=20.0)
    assert collapsed[0] == w("a", 1.0, 1.0)


def test_sane_words_have_no_problems():
    assert ac.word_problems([w("a", 0.0, 0.5), w("b", 0.5, 1.0)], duration_s=1.0) == []


@pytest.mark.parametrize("words, needle", [
    ([], "no Words"),
    ([w("a", 0.5, 0.5)], "start < end"),
    ([w("a", -0.1, 0.5)], "outside the clip"),
    ([w("a", 0.5, 1.2)], "outside the clip"),
    ([w("a", 0.2, 0.6), w("b", 0.5, 0.9)], "overlaps"),
])
def test_word_problems_name_what_is_wrong(words, needle):
    problems = ac.word_problems(words, duration_s=1.0)
    assert len(problems) == 1 and needle in problems[0]


def test_non_empty_english_transcript_has_no_problems():
    assert ac.transcript_problems("Give me reasons", "English", expected_language="English") == []


@pytest.mark.parametrize("text, language, needle", [
    ("   ", "English", "empty"),
    ("Gib mir Gründe", "German", "German"),
    ("Give me reasons", "English,Chinese", "English,Chinese"),
    ("Give me reasons", "", "no language"),
])
def test_transcript_problems_name_what_is_wrong(text, language, needle):
    problems = ac.transcript_problems(text, language, expected_language="English")
    assert len(problems) == 1 and needle in problems[0]


def test_neighbours_too_short_to_give_time_are_never_broken():
    # a and c are only 10 ms long: they cannot lend 20 ms each; b stays as narrow as it must
    words = [w("a", 1.0, 1.01), w("b", 1.01, 1.01), w("c", 1.01, 1.02)]
    fixed, _ = ac.spread_collapsed(words, min_s=0.04, duration_s=20.0)
    assert spans(fixed)[0] == ("a", 1.0, 1.01) and spans(fixed)[2] == ("c", 1.01, 1.02)
    assert all(x["end"] >= x["start"] for x in fixed)


def test_a_run_longer_than_the_clip_allows_gets_equal_non_negative_shares():
    words = [w("a", 0.0, 0.0), w("bbbbbbb", 0.0, 0.0)]
    fixed, _ = ac.spread_collapsed(words, min_s=0.04, duration_s=0.05)
    assert spans(fixed) == [("a", 0.0, 0.025), ("bbbbbbb", 0.025, 0.05)]


def test_min_s_must_be_positive():
    with pytest.raises(ValueError):
        ac.spread_collapsed([w("a", 1.0, 1.0)], min_s=0.0, duration_s=2.0)
