"""eval/oracle_report.py + eval/oracle_text.py pure parts (#31)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import oracle_report as orp  # noqa: E402
import oracle_text as ot  # noqa: E402


def test_pooled_split_weights_songs_by_their_truth_words():
    rows = [{"n_truth": 100, "truth_matched_share": 0.9, "word_within_300ms": 0.8},
            {"n_truth": 300, "truth_matched_share": 0.5, "word_within_300ms": 0.2}]
    # within (80 + 60) / 400, unmatched (10 + 150) / 400, matched but late (10 + 90) / 400
    assert orp.pooled(rows) == {"within": 0.35, "unmatched": 0.4, "late": 0.25}


def test_japanese_split_falls_back_to_english_when_it_changes_the_word_count():
    assert ot.split_language(219, 312) == "English"
    assert ot.split_language(207, 203) == "ref"
