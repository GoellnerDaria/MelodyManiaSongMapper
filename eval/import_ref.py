"""Turn a song folder (Chart + audio, optional USDB syncer .usdb) into a Reference.

    uv run python eval/import_ref.py "<song folder>" [--id ID] [--artist A] [--title T] [--split dev|test]

Writes eval/refs/<id>/{chart.txt, meta.json, audio.<ext>}; the source folder is left untouched.
If the chart names a video, its AAC audio stream is copied (no re-encode) to audio.m4a.
The Chart is copied unchanged (git normalizes its line endings on commit). See eval/refs/README.md for the meta.json fields.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEO_EXT = (".mp4", ".mkv", ".mov")  # charts whose #MP3 names a video: audio stream copied to audio.m4a
sys.path.insert(0, str(ROOT))

from vm import ultrastar as us  # noqa: E402
from vm.jsonio import write_json  # noqa: E402


def slug(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")


def import_ref(src: Path, refs_dir: Path, *, ref_id: str | None = None, artist: str | None = None,
               title: str | None = None, split: str | None = None) -> Path:
    """Copy the Chart and its audio into refs_dir/<id>/ and write meta.json; returns the new folder.

    The sync block records the Chart as delivered (gap_delta_ms 0, BPM unchanged); edit it after a
    manual GAP/BPM fix. A .usdb file (USDB syncer) gives usdb_id and the audio source.
    """
    src = Path(src)
    chart_path = _one(src.glob("*.txt"), src, "chart (.txt)")
    song = us.read(chart_path)
    if len(song.tracks) > 1:
        raise ValueError(f"{chart_path}: duet chart ({', '.join(song.tracks)}); References are solo only")
    audio_name = song.headers.get("AUDIO") or song.headers.get("MP3")
    if not audio_name:
        raise ValueError(f"{chart_path}: no #MP3 or #AUDIO header names the audio")
    audio = src / audio_name
    if not audio.is_file():
        raise FileNotFoundError(f"{audio}: audio named in the chart header is missing")
    artist = artist or song.artist
    title = title or song.title

    usdb_files = list(src.glob("*.usdb"))
    if usdb_files:
        usdb_path = _one(usdb_files, src, ".usdb")
        try:
            usdb = json.loads(usdb_path.read_text(encoding="utf-8"))
            method, usdb_id = "usdb_syncer", int(usdb["song_id"])
            release = f"YouTube {usdb['audio']['resource']}"
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"{usdb_path}: not a USDB syncer file ({e!r})") from e
    else:
        method, usdb_id, release = "own", None, audio.name
    sync = {"method": method, "usdb_id": usdb_id, "audio_release": release,
            "gap_delta_ms": 0, "bpm_old": song.bpm, "bpm_new": song.bpm, "retimed": []}
    meta = {"artist": artist, "title": title, "sync": sync}
    if split:
        meta["split"] = split

    ref = Path(refs_dir) / (ref_id or slug(f"{artist} {title}"))
    if ref.exists():
        raise FileExistsError(f"{ref}: Reference exists; never overwritten")
    # Build next to the target and rename, so a failed import leaves no half-built Reference.
    ref.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{ref.name}.", dir=ref.parent))
    try:
        shutil.copyfile(chart_path, tmp / "chart.txt")
        if audio.suffix.lower() in VIDEO_EXT:
            _extract_audio(audio, tmp / "audio.m4a")
        else:
            shutil.copyfile(audio, tmp / f"audio{audio.suffix.lower()}")
        write_json(tmp / "meta.json", meta)
        tmp.rename(ref)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return ref


def _extract_audio(video: Path, dest: Path) -> None:
    """Copy the first audio stream out of a video without re-encoding (same samples, same timing)."""
    codec = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                            "stream=codec_name", "-of", "csv=p=0", str(video)],
                           capture_output=True, text=True, check=True).stdout.strip()
    if codec != "aac":
        raise ValueError(f"{video}: audio codec {codec or 'none'!r}, expected aac to copy into .m4a")
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:a:0", "-vn", "-c:a", "copy",
                    str(dest)], check=True)


def _one(paths, src: Path, what: str) -> Path:
    found = sorted(paths)
    if len(found) != 1:
        raise ValueError(f"{src}: expected exactly one {what}, found {len(found)}")
    return found[0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="song folder: one chart .txt, its audio, optional .usdb")
    ap.add_argument("--refs", type=Path, default=ROOT / "eval" / "refs")
    ap.add_argument("--id", dest="ref_id", help="default: slug of '<artist> <title>'")
    ap.add_argument("--artist", help="override the chart's #ARTIST (e.g. to fix a misspelling)")
    ap.add_argument("--title", help="override the chart's #TITLE")
    ap.add_argument("--split", choices=["dev", "test"], help="default: assigned by id hash")
    args = ap.parse_args(argv)
    try:
        ref = import_ref(args.src, args.refs, ref_id=args.ref_id, artist=args.artist,
                         title=args.title, split=args.split)
    except (ValueError, FileNotFoundError, FileExistsError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(ref)
    return 0


if __name__ == "__main__":
    sys.exit(main())
