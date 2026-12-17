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


def test_own_chart_without_usdb_id_passes():
    meta = {"sync": dict(GOOD["sync"], method="own", usdb_id=None)}
    assert sync_problems(meta) == []


def test_usdb_id_key_is_still_required():
    meta = {"sync": dict(GOOD["sync"])}
    del meta["sync"]["usdb_id"]
    assert sync_problems(meta) == ["sync.usdb_id missing"]


def test_null_usdb_id_is_only_allowed_for_own_charts():
    meta = {"sync": dict(GOOD["sync"], method="usdb_syncer", usdb_id=None)}
    assert sync_problems(meta) == ["sync.usdb_id is null but method is not 'own'"]


def test_song_list_reads_commas_or_file(tmp_path):
    from run import song_list
    assert song_list("a, b,c") == ["a", "b", "c"]
    f = tmp_path / "subset.txt"
    f.write_text("# header\na   # ballad\n\nb\n", encoding="utf-8")
    assert song_list(f"@{f}") == ["a", "b"]
