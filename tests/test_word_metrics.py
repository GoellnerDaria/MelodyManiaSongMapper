"""Word harness metrics (eval/words.py): an aligned word list against ground-truth Words."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

import words  # noqa: E402


def w(text, start, end):
    return {"text": text, "start": start, "end": end}


TRUTH = [("Give", 1.0, 1.5), ("me", 1.5, 1.8), ("reasons", 2.0, 3.0)]


def test_matching_words_score_their_onset_and_offset_errors():
    est = [w("Give", 1.1, 1.5), w("me", 1.9, 2.0), w("reasons", 2.0, 2.8)]
    m = words.word_metrics(TRUTH, est)
    assert m["n_truth"] == 3 and m["n_est"] == 3
    assert m["truth_matched_share"] == 1.0
    # onset errors 100, 400, 0 ms
    assert m["word_onset_mae_ms"] == pytest.approx(500 / 3)
    assert m["word_within_300ms"] == pytest.approx(2 / 3)
    assert m["word_onset_median_ms"] == pytest.approx(100)
    # offset errors 0, 200, 200 ms
    assert m["word_offset_mae_ms"] == pytest.approx(400 / 3)
    assert m["n_zero_length"] == 0 and m["zero_length_share"] == 0.0


def test_zero_length_words_are_counted_and_their_onset_error_reported_apart():
    # "Give" and "me" collapsed onto one point; "reasons" keeps a span
    est = [w("Give", 1.5, 1.5), w("me", 1.5, 1.5), w("reasons", 2.1, 2.9)]
    m = words.word_metrics(TRUTH, est)
    assert m["n_zero_length"] == 2
    assert m["zero_length_share"] == pytest.approx(2 / 3)
    # zero-length Words: onset errors 500 and 0 ms; spanned: 100 ms
    assert m["zero_onset_mae_ms"] == pytest.approx(250)
    assert m["zero_within_300ms"] == pytest.approx(0.5)
    assert m["span_onset_mae_ms"] == pytest.approx(100)
    assert m["span_within_300ms"] == 1.0


def test_a_missing_word_counts_against_within_300ms_but_not_against_the_onset_error():
    # "me" was not transcribed; the extra "oh" (an ad-lib) has no truth Word
    est = [w("Give", 1.0, 1.5), w("oh", 1.6, 1.7), w("reasons", 2.0, 3.0)]
    m = words.word_metrics(TRUTH, est)
    assert m["truth_matched_share"] == pytest.approx(2 / 3)
    assert m["word_onset_mae_ms"] == 0
    assert m["word_within_300ms"] == pytest.approx(2 / 3)
    assert m["matched_within_300ms"] == 1.0


def test_words_are_matched_on_normalized_text():
    truth = [("Can't", 1.0, 1.4), ("stop!", 1.4, 2.0)]
    est = [w("cant", 1.0, 1.4), w("Stop", 1.4, 2.0)]
    assert words.word_metrics(truth, est)["truth_matched_share"] == 1.0


def test_truth_without_ends_gives_no_offset_error():
    truth = [(t, a, None) for t, a, _ in TRUTH]
    est = [w(t, a, b) for t, a, b in TRUTH]
    m = words.word_metrics(truth, est)
    assert m["word_onset_mae_ms"] == 0
    assert m["word_offset_mae_ms"] != m["word_offset_mae_ms"]  # NaN


def test_zero_length_words_are_classified_by_cause_when_raw_model_times_are_given():
    est = [
        # raw start and end in the same 80 ms class
        {"text": "Give", "start": 1.04, "end": 1.04, "raw_start": 1.04, "raw_end": 1.04},
        # raw span out of order, snapped onto a neighbour by fix_timestamp
        {"text": "me", "start": 1.52, "end": 1.52, "raw_start": 1.52, "raw_end": 0.0},
        {"text": "reasons", "start": 2.0, "end": 3.0, "raw_start": 2.0, "raw_end": 3.0},
    ]
    m = words.word_metrics(TRUTH, est)
    assert m["n_zero_same_class"] == 1
    assert m["n_zero_fix_timestamp"] == 1


def test_zero_length_causes_are_absent_without_raw_times():
    m = words.word_metrics(TRUTH, [w("Give", 1.0, 1.0)])
    assert "n_zero_same_class" not in m


def test_hand_labels_give_truth_words_with_ends_and_skip_blank_intervals(tmp_path):
    from vm.textgrid import Interval, TextGrid, Tier, write_textgrid
    tier = Tier("words", [Interval(0.0, 1.0, " "), Interval(1.0, 1.5, "Give"),
                          Interval(1.5, 1.6, ""), Interval(1.6, 1.8, "me")])
    path = tmp_path / "labels.TextGrid"
    write_textgrid(TextGrid(0.0, 2.0, [tier]), path)
    assert words.truth_from_textgrid(path) == [("Give", 1.0, 1.5), ("me", 1.6, 1.8)]


def test_reference_chart_gives_truth_words_without_ends(tmp_path):
    chart = tmp_path / "chart.txt"
    # BPM 300 -> one beat = 50 ms, GAP 1000 ms
    chart.write_text("#TITLE:t\n#ARTIST:a\n#MP3:a.mp3\n#BPM:300\n#GAP:1000\n"
                     ": 0 8 0 Hel\n: 8 8 2 lo \n: 20 8 4 two \nE\n")
    truth, lang = words.truth_from_chart(chart)
    assert truth == [("Hello", 1.0, None), ("two", 2.0, None)]
    assert lang == "en"


CHORUS_SONG = {"A": "walking down the road".split(), "B": "you told me so".split(),
               "C": "oh mon amour oh mon amour".split()}


def test_a_missed_bridge_does_not_pair_the_later_choruses_with_the_wrong_occurrence():
    # Verse, chorus, bridge, chorus, chorus; the estimate missed the bridge. difflib took the
    # longest common block first (the last two Reference choruses), paired it with the first two
    # estimate choruses and left only the verse right; an optimal alignment keeps every chorus
    # with its own occurrence (#25). Each sung Word is at the time of its own Reference Word.
    song = [(word, part) for part in "ACBCC" for word in CHORUS_SONG[part]]
    truth = [(word, float(t), None) for t, (word, _) in enumerate(song)]
    est = [w(word, float(t), t + 0.5) for t, (word, part) in enumerate(song) if part != "B"]
    m = words.word_metrics(truth, est)
    assert m["word_within_300ms"] == pytest.approx(22 / 26)   # all but the 4 bridge Words


def test_a_line_sung_once_less_is_paired_with_the_occurrence_nearest_in_time():
    # The Reference repeats a line, the estimate has it once: both pairings match as many tokens,
    # so the times decide (#25; Tokio Hotel – Automatic paired a stretch 7–15 s off).
    line = "theres no love in it".split()
    truth = [("intro", 0.0, None)] + [(word, 10.0 * rep + k, None)
                                      for rep in (1, 2) for k, word in enumerate(line)]
    est = [w("intro", 0.0, 0.5)] + [w(word, 20.0 + k, 20.5 + k) for k, word in enumerate(line)]
    m = words.word_metrics(truth, est)
    assert m["word_onset_mae_ms"] == 0
    assert m["word_within_300ms"] == pytest.approx(6 / 11)
