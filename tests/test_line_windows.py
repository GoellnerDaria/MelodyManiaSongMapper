"""Line-seeded windows (eval/line_windows.py, #16): LRC parsing and grouping lines into windows."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

import line_windows as lw  # noqa: E402

LRC = """[00:13.50] I used to rule the world
[00:17.20] Seas would rise when I gave the word
[00:21.00]
[01:02.25] Now in the morning I sleep alone
"""


def test_lrc_lines_parse_to_times_and_text_with_empty_lines_kept():
    assert lw.parse_lrc(LRC) == [(13.5, "I used to rule the world"),
                                 (17.2, "Seas would rise when I gave the word"),
                                 (21.0, ""), (62.25, "Now in the morning I sleep alone")]


def test_lines_are_grouped_up_to_the_cap_and_touching_windows_share_a_cut_before_the_next_line():
    lines = [(10.0, "a b"), (14.0, "c d"), (19.0, "e f"), (23.0, "g h")]
    wins = lw.group_lines(lines, cap_s=10.0, duration_s=40.0, pre_s=0.5, max_line_s=5.0)
    # "a b" + "c d" span 10-19 (fits 10 s); adding "e f" (to 23) would not
    assert [w["text"] for w in wins] == ["a b c d", "e f g h"]
    assert wins[0]["start"] == pytest.approx(9.5)
    assert wins[0]["end"] == pytest.approx(18.5) and wins[1]["start"] == pytest.approx(18.5)
    # the last line runs max_line_s at most
    assert wins[1]["end"] == pytest.approx(28.0)


def test_an_instrumental_mark_ends_the_line_and_the_next_window_starts_just_before_its_line():
    lines = [(10.0, "a b"), (13.0, ""), (40.0, "c d")]
    wins = lw.group_lines(lines, cap_s=30.0, duration_s=45.0, pre_s=0.5, max_line_s=8.0)
    assert [(w["start"], w["end"], w["text"]) for w in wins] == [
        (9.5, 13.0, "a b"), (39.5, 45.0, "c d")]


def test_a_cut_after_the_line_time_never_gives_an_inverted_window():
    # two marks 0.1 s apart: the first line is shorter than the 0.25 s cut after its time
    lines = [(10.0, "a"), (10.1, "b"), (14.0, "")]
    wins = lw.group_lines(lines, cap_s=0.05, duration_s=20.0, pre_s=-0.25)
    assert all(w["end"] >= w["start"] for w in wins)
