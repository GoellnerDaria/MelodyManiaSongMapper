"""eval/chart_windows.py: oracle aligner text from the Reference chart (#31)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import chart_windows as cw  # noqa: E402
from vm import ultrastar as us  # noqa: E402


def chart(gap: int, bpm: int = 300) -> us.Song:
    return us.parse(f"""#TITLE:t
#ARTIST:a
#BPM:{bpm}
#GAP:{gap}
: 0 4 0 Hel
: 4 4 0 lo 
: 8 4 0 world 
- 14
: 16 4 0 la 
: 20 4 0 la 
- 26
: 400 4 0 Good
: 404 4 0 bye 
: 408 4 0 moon 
E
""")


ASR = {"windows": [{"start": 0.0, "end": 10.0, "language": "English", "text": "hello world"},
                   {"start": 10.0, "end": 20.0, "language": "", "text": ""},
                   {"start": 20.0, "end": 30.0, "language": "English", "text": "goodbye moon"}]}


def test_chart_text_is_the_scored_words_with_line_breaks():
    words, breaks = cw.chart_text(chart(0))
    assert words == ["Hello", "world", "la", "la", "Goodbye", "moon"]
    assert breaks == [2, 4]


def test_fixed_windows_carry_the_placed_chart_text_on_the_asr_cuts():
    out = cw.chart_in_windows(chart(0), ASR)
    assert [(w["start"], w["end"], w["text"]) for w in out] == [
        (0.0, 10.0, "Hello world"), (10.0, 20.0, "la la"), (20.0, 30.0, "Goodbye moon")]
    assert all(w["language"] == "English" for w in out)


def test_no_chart_time_reaches_the_fixed_or_full_song_windows():
    # same text, very different timing (GAP 0 vs 61 s, other BPM): identical aligner input
    a, b = chart(0), chart(61000, bpm=97)
    assert cw.chart_in_windows(a, ASR) == cw.chart_in_windows(b, ASR)
    assert cw.chart_full(a, ASR) == cw.chart_full(b, ASR)
    assert cw.chart_chunks(a, ASR, 15.0) == cw.chart_chunks(b, ASR, 15.0)
    # the line-time oracle (2b) does use them
    assert cw.chart_line_windows(a, 20.0) != cw.chart_line_windows(b, 20.0)


def test_full_song_is_one_window_over_the_whole_audio():
    assert cw.chart_full(chart(0), ASR) == [
        {"start": 0.0, "end": 30.0, "language": "English",
         "text": "Hello world la la Goodbye moon"}]


def test_chart_lines_are_grouped_to_the_cap_by_their_chart_times():
    # BPM 300: beat = 50 ms; lines 0-0.6 s, 0.8-1.2 s, 20-20.6 s
    out = cw.chart_line_windows(chart(0), 5.0)
    assert [(round(w["start"], 3), round(w["end"], 3), w["text"]) for w in out] == [
        (0.0, 1.2, "Hello world la la"), (20.0, 20.6, "Goodbye moon")]


def test_japanese_charts_are_placed_by_morae_of_the_romanized_asr_text():
    song = us.parse("""#TITLE:t
#ARTIST:a
#LANGUAGE:Japanese
#BPM:300
#GAP:0
: 0 4 0 Fu
: 4 4 0 ta
: 8 4 0 ri 
: 12 4 0 no 
- 18
: 20 4 0 too
: 24 4 0 ri
: 28 4 0 su
: 32 4 0 gi
: 36 4 0 ta 
: 40 4 0 kaze 
E
""")
    asr = {"windows": [{"start": 0.0, "end": 10.0, "language": "Japanese", "text": "futari no"},
                       {"start": 10.0, "end": 20.0, "language": "Japanese", "text": "toori sugi ta kaze"}]}
    out = cw.chart_in_windows(song, asr)
    assert [w["text"] for w in out] == ["Futari no", "toorisugita kaze"]
