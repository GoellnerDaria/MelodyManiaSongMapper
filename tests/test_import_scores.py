"""eval/import_scores.py: Melody Mania score report -> meta.json "admission" blocks."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from import_scores import import_scores, parse_report  # noqa: E402

REPORT = """MELODY MANIA SCORE REPORT
=========================
Threshold:  8800 points

   #  TYPE    BEST  ARTIST - TITLE                                 PLAYER              DIFF     DATE               HITS
----------------------------------------------------------------------------------------------------------------------------
   1  SOLO    9778  Linkin Park - Castle of glass                  Player02            Easy     2026-12-15 21:08      2
              9661                                                 Player01            Easy     2026-12-15 21:08
   2  DUET    9559  Olivia Rodrigo & Robert Smith - What’s Wrong…  Player02            Easy     2026-10-20 21:30      1
   3  SOLO    9174  Conan Grey - Yours                             Player02            Easy     2026-10-14 22:54      1
   4  ????    9129  Pablo Brooks - Lover In The Dark               Player02            Easy     2026-07-22 23:57      1

SUMMARY
=======
   9  SOLO    1000  Not A Table Row - Ignored                      Player01            Easy     2026-01-01 00:00      1
"""


def ref(refs: Path, rid: str, artist: str, title: str, chart_artist: str | None = None) -> Path:
    d = refs / rid
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"artist": artist, "title": title, "sync": {}}), encoding="utf-8")
    (d / "chart.txt").write_text(f"#TITLE:{title}\n#ARTIST:{chart_artist or artist}\n#BPM:300\n"
                                 ": 0 4 5 la\nE\n", encoding="utf-8")
    return d


def test_parse_report_reads_entries_and_other_scores_until_summary():
    entries = parse_report(REPORT)
    assert [e.name for e in entries][0] == "Linkin Park - Castle of glass"
    assert len(entries) == 4
    assert entries[0].scores == [9778, 9661]
    assert entries[1].type == "DUET" and entries[1].name.endswith("…")


def test_import_matches_truncated_misspelt_and_reports_leftovers(tmp_path):
    refs = tmp_path / "refs"
    ref(refs, "linkin-park-castle-of-glass", "Linkin Park", "Castle of glass")
    ref(refs, "olivia", "Olivia Rodrigo & Robert Smith", "What's Wrong with Me")  # straight apostrophe
    ref(refs, "conan-gray-yours", "Conan Gray", "Yours", chart_artist="Conan Grey")
    ref(refs, "no-score", "Nobody", "Nothing")
    r = import_scores(REPORT, refs)
    assert r["missing"] == ["no-score"]
    assert [e.name for e in r["unmatched"]] == ["Pablo Brooks - Lover In The Dark"]
    adm = json.loads((refs / "linkin-park-castle-of-glass" / "meta.json").read_text())["admission"]
    assert adm["best_score"] == 9778 and adm["scores_at_or_above_threshold"] == 2
    assert adm["player"] == "Player02" and adm["date"] == "2026-12-15 21:08"
    olivia = json.loads((refs / "olivia" / "meta.json").read_text())["admission"]
    assert olivia["played_as"] == "duet"
    assert "admission" in json.loads((refs / "conan-gray-yours" / "meta.json").read_text())


def test_below_threshold_is_reported_and_dry_run_writes_nothing(tmp_path):
    refs = tmp_path / "refs"
    d = ref(refs, "conan-gray-yours", "Conan Gray", "Yours", chart_artist="Conan Grey")
    r = import_scores(REPORT, refs, threshold=9500, dry_run=True)
    assert [n for n, _ in r["below"]] == ["conan-gray-yours"]
    assert "admission" not in json.loads((d / "meta.json").read_text())
