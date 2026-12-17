"""eval/import_ref.py: a song folder (Chart + audio, optional USDB syncer .usdb) becomes a Reference."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from import_ref import import_ref  # noqa: E402
from run import sync_problems  # noqa: E402

CHART = """#VERSION:1.0.0
#TITLE:Slow Dancing In The Dark
#ARTIST:Joji
#MP3:Joji - Slow Dancing In The Dark.m4a
#BPM:344.68
#GAP:22710
: 0 4 5 Ne
: 4 2 7 ver
E
"""


def song_folder(tmp_path: Path, chart: str = CHART, files=("Joji - Slow Dancing In The Dark.m4a",),
                usdb: dict | None = None) -> Path:
    src = tmp_path / "src" / "Joji - Slow Dancing In The Dark"
    src.mkdir(parents=True)
    (src / "Joji - Slow Dancing In The Dark.txt").write_text(chart, encoding="utf-8")
    for name in files:
        (src / name).write_bytes(name.encode())
    if usdb is not None:
        (src / "e84kGJmkPPQ.usdb").write_text(json.dumps(usdb), encoding="utf-8")
    return src


def test_usdb_song_becomes_a_complete_reference(tmp_path):
    src = song_folder(tmp_path, usdb={"song_id": 25652, "audio": {"resource": "K3Qzzggn--s"}})

    ref = import_ref(src, tmp_path / "refs")

    assert ref == tmp_path / "refs" / "joji-slow-dancing-in-the-dark"
    assert (ref / "chart.txt").read_text(encoding="utf-8") == CHART
    assert (ref / "audio.m4a").read_bytes() == b"Joji - Slow Dancing In The Dark.m4a"
    meta = json.loads((ref / "meta.json").read_text(encoding="utf-8"))
    assert meta["artist"] == "Joji"
    assert meta["title"] == "Slow Dancing In The Dark"
    assert meta["sync"] == {"method": "usdb_syncer", "usdb_id": 25652,
                            "audio_release": "YouTube K3Qzzggn--s", "gap_delta_ms": 0,
                            "bpm_old": 344.68, "bpm_new": 344.68, "retimed": []}
    assert sync_problems(meta) == []


def test_own_chart_takes_the_audio_its_header_names_and_accepts_overrides(tmp_path):
    chart = CHART.replace("#ARTIST:Joji", "#ARTIST:Jojy").replace(
        "#MP3:Joji - Slow Dancing In The Dark.m4a", "#MP3:clip [abc].mp3")
    src = song_folder(tmp_path, chart=chart, files=("clip [abc].mp3", "clip [abc].mp4"))

    ref = import_ref(src, tmp_path / "refs", artist="Joji", split="test")

    assert ref.name == "joji-slow-dancing-in-the-dark"
    assert [p.name for p in sorted(ref.iterdir())] == ["audio.mp3", "chart.txt", "meta.json"]
    meta = json.loads((ref / "meta.json").read_text(encoding="utf-8"))
    assert meta["artist"] == "Joji"
    assert meta["split"] == "test"
    assert meta["sync"]["method"] == "own"
    assert meta["sync"]["usdb_id"] is None
    assert meta["sync"]["audio_release"] == "clip [abc].mp3"
    assert sync_problems(meta) == []


def test_duet_is_refused_and_nothing_is_written(tmp_path):
    duet = CHART.replace(": 0 4 5 Ne\n", "P1\n: 0 4 5 Ne\nP2\n: 8 2 3 Yo \n")
    src = song_folder(tmp_path, chart=duet)

    with pytest.raises(ValueError, match="duet"):
        import_ref(src, tmp_path / "refs")
    assert not (tmp_path / "refs").exists()


def test_existing_reference_is_never_overwritten(tmp_path):
    src = song_folder(tmp_path)
    ref = tmp_path / "refs" / "joji-slow-dancing-in-the-dark"
    ref.mkdir(parents=True)
    (ref / "chart.txt").write_text("hand-fixed", encoding="utf-8")

    with pytest.raises(FileExistsError):
        import_ref(src, tmp_path / "refs")
    assert (ref / "chart.txt").read_text(encoding="utf-8") == "hand-fixed"


def test_missing_audio_is_refused_and_nothing_is_written(tmp_path):
    src = song_folder(tmp_path, files=("something else.mp3",))

    with pytest.raises(FileNotFoundError, match="Joji - Slow Dancing In The Dark.m4a"):
        import_ref(src, tmp_path / "refs")
    assert not (tmp_path / "refs").exists()


def test_chart_without_audio_header_is_refused(tmp_path):
    src = song_folder(tmp_path, chart=CHART.replace("#MP3:Joji - Slow Dancing In The Dark.m4a\n", ""))

    with pytest.raises(ValueError, match="#MP3"):
        import_ref(src, tmp_path / "refs")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_video_audio_is_stream_copied_to_m4a(tmp_path):
    chart = CHART.replace("Slow Dancing In The Dark.m4a", "Slow Dancing In The Dark.mp4")
    src = song_folder(tmp_path, chart=chart, files=())
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=16x16:d=1",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:v", "libx264",
                    "-c:a", "aac", "-shortest", str(src / "Joji - Slow Dancing In The Dark.mp4")], check=True)
    ref = import_ref(src, tmp_path / "refs")
    assert sorted(p.name for p in ref.iterdir()) == ["audio.m4a", "chart.txt", "meta.json"]
