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
