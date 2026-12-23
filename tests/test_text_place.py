"""eval/text_place.py: lyric text placed into audio windows by ASR anchors, no lyric times (#31)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import text_place as tp  # noqa: E402

EN = tp.word_tokens("en")


def test_split_run_cuts_at_the_line_break_nearest_the_duration_share():
    # 6 unplaced words between two windows of 10 s and 10 s; lines start at words 2 and 5 of the run
    assert tp.split_run(6, [2, 5], [10.0, 10.0]) == [2]


def test_split_run_without_line_breaks_cuts_by_window_duration():
    assert tp.split_run(8, [], [30.0, 10.0]) == [6]


W3 = [{"start": 0.0, "end": 10.0, "text": "hello world"}, {"start": 10.0, "end": 20.0, "text": ""},
      {"start": 20.0, "end": 30.0, "text": "goodbye moon"}]


def test_matched_words_follow_their_asr_window_and_a_run_fills_the_window_between():
    words = ["Hello", "world", "la", "la", "Goodbye", "moon"]
    assert tp.place_words(words, [2, 4], W3, EN) == [[0, 1], [2, 3], [4, 5]]


def test_misheard_words_stay_with_their_neighbours_window():
    win = [{"start": 0.0, "end": 10.0, "text": "I am the wall rust"},
           {"start": 10.0, "end": 20.0, "text": "you are my sunshine"}]
    words = ["I'm", "the", "walrus,", "you", "are", "my", "sunshine"]
    assert tp.place_words(words, [3], win, EN) == [[0, 1, 2], [3, 4, 5, 6]]


def test_words_before_the_first_and_after_the_last_anchor_join_that_anchors_window():
    words = ["oh", "oh", "hello", "world", "goodbye", "moon", "yeah"]
    assert tp.place_words(words, [], W3, EN) == [[0, 1, 2, 3], [], [4, 5, 6]]


def test_no_anchor_divides_the_text_by_window_duration():
    win = [{"start": 0.0, "end": 10.0, "text": ""}, {"start": 10.0, "end": 30.0, "text": "zzz"}]
    assert tp.place_words(["a", "b", "c"], [], win, EN) == [[0], [1, 2]]


def test_chunks_merge_consecutive_windows_up_to_the_cap_and_keep_their_text():
    win = [{"start": 10.0 * k, "end": 10.0 * (k + 1), "text": f"w{k}", "language": "English"}
           for k in range(7)]
    chunks = tp.merge_windows(win, 30.0)
    assert [(c["start"], c["end"], c["text"]) for c in chunks] == [
        (0.0, 30.0, "w0 w1 w2"), (30.0, 60.0, "w3 w4 w5"), (60.0, 70.0, "w6")]
    assert chunks[0]["language"] == "English"


def test_a_window_longer_than_the_cap_is_a_chunk_of_its_own():
    win = [{"start": 0.0, "end": 5.0, "text": "a", "language": ""},
           {"start": 5.0, "end": 50.0, "text": "", "language": ""},
           {"start": 50.0, "end": 55.0, "text": "b", "language": "English"}]
    assert [(c["start"], c["end"]) for c in tp.merge_windows(win, 30.0)] == [
        (0.0, 5.0), (5.0, 50.0), (50.0, 55.0)]


def test_a_sub_word_tokenizer_anchors_words_split_differently_in_the_asr_text():
    # romaji: the chart writes "toorisugita", the romanized ASR "toori sugita" (mora-like tokens)
    win = [{"start": 0.0, "end": 10.0, "text": "futari no aida"},
           {"start": 10.0, "end": 20.0, "text": "toori sugita kaze"}]
    chars = lambda t: [c for c in t.lower() if c.isalpha()]  # noqa: E731
    assert tp.place_words(["Futari", "no", "aida", "toorisugita", "kaze"], [3], win, chars) == [
        [0, 1, 2], [3, 4]]
