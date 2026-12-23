"""Romaji References vs. Japanese-script Words (eval/ja_match.py, #21)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

import ja_match as jm  # noqa: E402
import words  # noqa: E402


def w(text, start, end):
    return {"text": text, "start": start, "end": end}


def test_morae_ignore_spelling_variants_of_usdb_romaji():
    # particle wo/o, long vowels (ou, oo, macron), sokuon, m/n before b
    assert jm.morae("Boku wo") == jm.morae("boku o") == ["bo", "ku", "o"]
    assert jm.morae("kinou") == jm.morae("kinō") == jm.morae("kino")
    assert jm.morae("tooi") == jm.morae("tōi")
    assert jm.morae("Kokkara") == ["ko", "ka", "ra"]
    assert jm.morae("shimbun") == jm.morae("shinbun") == ["shi", "n", "bu", "n"]
    assert jm.morae("Daitan-futeki") == ["da", "i", "ta", "n", "fu", "te", "ki"]


def test_japanese_script_is_detected_only_in_kana_or_kanji():
    assert jm.has_japanese(["僕", "を"])
    assert jm.has_japanese(["hey", "キス"])
    assert not jm.has_japanese(["Boku", "wo"])


def test_romanized_estimate_keeps_each_morae_with_its_source_word():
    per_word = jm.Romanizer().word_morae(["まだ", "この", "世界", "は", "僕", "を"])
    assert per_word == [["ma", "da"], ["ko", "no"], ["se", "ka", "i"], ["wa"], ["bo", "ku"], ["o"]]


def test_truth_word_matched_inside_an_estimate_word_gets_an_interpolated_onset():
    truth = ["Mada", "kono", "sekai", "wa", "Boku", "wo"]
    est = [w("まだこの", 1.0, 2.0), w("世界は", 2.0, 3.0), w("僕を", 3.0, 3.6)]
    pairs, n = jm.match_onsets(truth, est, jm.Romanizer())
    assert n == 6
    got = {t: (e, round(on, 3)) for t, e, on in pairs}
    assert got[0] == (0, 1.0)          # "Mada": first mora of est word 0
    assert got[1] == (0, 1.5)          # "kono": mora 2 of 4 in est word 0
    assert got[2] == (1, 2.0)
    assert got[3] == (1, 2.75)         # "wa": mora 3 of 4 in 世界は
    assert got[5] == (2, 3.4)          # "wo": mora 2 of 3 in 僕を


def test_a_truth_word_whose_first_mora_is_unmatched_is_not_paired():
    pairs, n = jm.match_onsets(["Sakura", "yoru"], [w("夜", 5.0, 5.5)], jm.Romanizer())
    assert n == 2 and [t for t, *_ in pairs] == [1]


def test_word_metrics_switches_to_morae_for_a_japanese_reference_with_japanese_words():
    truth = [("Mada", 1.0, None), ("kono", 1.5, None), ("sekai", 2.1, None), ("wa", 3.4, None)]
    est = [w("まだ", 1.0, 1.4), w("この", 1.5, 2.0), w("世界", 2.0, 2.6), w("は", 2.6, 3.0)]
    m = words.word_metrics(truth, est, "ja")
    assert m["truth_matched_share"] == 1.0
    assert m["word_within_300ms"] == pytest.approx(0.75)   # "wa" is 0.8 s off
    # without the switch, romaji and kana share no token at all
    assert words.word_metrics(truth, [w("Mada", 1.0, 1.4)], "ja")["truth_matched_share"] == 0.25


def test_romaji_per_word_gives_every_word_letters_and_keeps_context():
    rom = jm.Romanizer().word_romaji(["千", "本", "桜", "夜", "に", "hey"])
    assert all(rom)                                   # no Word left without letters
    assert rom[1] == "bon"                            # 千本 read together; 本 alone would be "hon"
    assert rom[4] == "ni" and rom[5].lower() == "hey"


def test_a_missed_bridge_does_not_pair_the_later_choruses_with_the_wrong_occurrence():
    # As tests/test_word_metrics.py (#25), at mora level: verse, chorus, bridge, chorus, chorus;
    # the estimate (Japanese script) missed the bridge.
    parts = {"A": [("Kimi", "君"), ("no", "の"), ("koe", "声"), ("mo", "も")],
             "B": [("Daitan", "大胆"), ("futeki", "不敵")],
             "C": [("Senbonzakura", "千本桜"), ("yoru", "夜"), ("ni", "に"), ("magire", "紛れ")]}
    song = [(*word, part) for part in "ACBCC" for word in parts[part]]
    truth = [roma for roma, _, _ in song]
    est = [w(kana, float(t), t + 0.5) for t, (_, kana, part) in enumerate(song) if part != "B"]
    pairs, n = jm.match_onsets(truth, est, jm.Romanizer())
    right = sum(abs(onset - t) < 1e-9 for t, _, onset in pairs)
    assert right == n - 2   # all but the 2 bridge Words


def test_a_line_sung_once_less_is_paired_with_the_occurrence_nearest_in_time():
    # As tests/test_word_metrics.py (#25): with the truth onsets, the times break the tie.
    line = [("Yoru", "夜"), ("ni", "に"), ("magire", "紛れ")]
    truth = [roma for _ in (1, 2) for roma, _ in line]
    onsets = [10.0 * rep + k for rep in (1, 2) for k in range(len(line))]
    est = [w(kana, 20.0 + k, 20.5 + k) for k, (_, kana) in enumerate(line)]
    pairs, _ = jm.match_onsets(truth, est, jm.Romanizer(), onsets)
    assert [t for t, _, _ in pairs] == [3, 4, 5]
