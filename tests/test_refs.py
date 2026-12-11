"""Reference meta.json checks: the sync block is required, large changes mark a Reference less reliable."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from run import sync_problems, unreliable_reasons  # noqa: E402

GOOD = {"sync": {"method": "manual", "usdb_id": 12345, "audio_release": "Album version",
                 "gap_delta_ms": -340, "bpm_old": 300.0, "bpm_new": 300.0, "retimed": []}}


def test_complete_sync_block_passes():
    assert sync_problems(GOOD) == []


def test_missing_sync_block_is_refused():
    assert sync_problems({"artist": "A"}) == ["no 'sync' block"]


def test_missing_and_wrong_fields_are_named():
    meta = {"sync": dict(GOOD["sync"], usdb_id="12345")}
    del meta["sync"]["retimed"]
    problems = sync_problems(meta)
    assert "sync.retimed missing" in problems
    assert any(p.startswith("sync.usdb_id has wrong type") for p in problems)


def test_small_gap_move_is_reliable():
    assert unreliable_reasons(GOOD, 500) == []


def test_large_gap_bpm_change_and_retiming_are_reported():
    meta = {"sync": dict(GOOD["sync"], gap_delta_ms=-900, bpm_new=301.0, retimed=["chorus 2"])}
    reasons = unreliable_reasons(meta, 500)
    assert len(reasons) == 3
    assert "re-timed: chorus 2" in reasons
