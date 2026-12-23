"""Reference chart -> Praat TextGrid for hand-fixing Word times (eval/chart_textgrid.py, #28)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

import chart_textgrid as ct  # noqa: E402
import words  # noqa: E402
from vm import ultrastar as us  # noqa: E402
from vm.textgrid import read_textgrid  # noqa: E402

# BPM 300 -> one beat = 15 / 300 s = 50 ms; GAP 1000 ms
CHART = """#TITLE:T
#ARTIST:A
#LANGUAGE:English
#BPM:300
#GAP:1000
: 0 4 5 Ne
: 4 2 7 ver
: 8 6 5  gon
: 14 2 4 na
- 20
: 24 4 5 give
E
"""


def test_words_and_chart_words_tiers_hold_the_charts_word_spans(tmp_path):
    tg = ct.chart_textgrid(us.parse(CHART), duration_s=5.0)
    assert [t.name for t in tg.tiers] == ["words", "chart_words"]
    labelled = [(iv.text, round(iv.start, 3), round(iv.end, 3)) for iv in tg.tier("words").intervals]
    assert labelled == [("Never", 1.0, 1.3), ("gonna", 1.4, 1.8), ("give", 2.2, 2.4)]
    assert tg.tier("chart_words").intervals == tg.tier("words").intervals
    assert (tg.xmin, tg.xmax) == (0.0, 5.0)


def test_a_word_running_into_the_next_is_cut_at_the_next_start():
    chart = CHART.replace(": 4 2 7 ver", ": 4 6 7 ver")   # "Never" now ends at beat 10 > 8
    tg = ct.chart_textgrid(us.parse(chart), duration_s=5.0)
    first, second = tg.tier("words").intervals[:2]
    assert first.end == second.start == pytest.approx(1.4)


def test_export_round_trips_through_praat_format(tmp_path):
    path = tmp_path / "x.TextGrid"
    ct.write(us.parse(CHART), 5.0, path)
    back = [(iv.text, round(iv.start, 3), round(iv.end, 3))
            for iv in read_textgrid(path).tier("words").intervals if iv.text]
    assert back == [("Never", 1.0, 1.3), ("gonna", 1.4, 1.8), ("give", 2.2, 2.4)]


def test_scorer_prefers_finished_hand_labels_over_the_chart(tmp_path, monkeypatch):
    ref = tmp_path / "song"
    ref.mkdir()
    (ref / "chart.txt").write_text(CHART, encoding="utf-8")
    monkeypatch.setattr(words, "REFS", tmp_path)
    truth, lang, source = words.truth_for("song", with_source=True)
    assert source == "chart" and truth[0][2] is None
    # a draft is not used; the finished file is, with the chart's language
    ct.write(us.parse(CHART), 5.0, ref / ct.DRAFT)
    assert words.truth_for("song", with_source=True)[2] == "chart"
    ct.write(us.parse(CHART), 5.0, ref / ct.LABELS)
    truth, lang, source = words.truth_for("song", with_source=True)
    assert source == "hand labels" and lang == "en"
    assert truth[0] == ("Never", pytest.approx(1.0), pytest.approx(1.3))
