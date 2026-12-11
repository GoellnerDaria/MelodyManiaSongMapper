import json
import subprocess
import sys

import pytest

from vm import paths
from vm.textgrid import Interval, TextGrid, Tier, read_textgrid, write_textgrid


def test_stage_order_runs_pitch_before_notes():
    assert paths.STAGE_IDS == ("s00", "s01", "s02", "s03", "s05", "s04", "s06", "s07", "s08")
    assert [s.id for s in paths.stage_range("s03-s07")] == ["s03", "s05", "s04", "s06", "s07"]
    assert [s.id for s in paths.stage_range("s04")] == ["s04"]
    with pytest.raises(ValueError):
        paths.stage_range("s08-s03")


def test_every_stage_has_a_script():
    for s in paths.STAGES:
        assert s.script.exists(), s.script


def test_resolve_outputs_uses_meta(tmp_path):
    (tmp_path / "00_meta.json").write_text(json.dumps({"artist": "AC/DC", "title": "T.N.T."}))
    outs = paths.resolve_outputs(paths.BY_ID["s08"], tmp_path)
    assert outs[0].name == "AC_DC - T.N.T.txt"


def test_textgrid_roundtrip(tmp_path):
    tg = TextGrid(0.0, 3.0, [
        Tier("words", [Interval(0.5, 1.0, 'say "hi"'), Interval(1.2, 2.0, "item [3]")]),
        Tier("phones", [Interval(0.5, 0.7, "s"), Interval(0.7, 1.0, "ey")]),
    ])
    p = tmp_path / "a.TextGrid"
    write_textgrid(tg, p)
    back = read_textgrid(p)
    words = [iv for iv in back.tier("words").intervals if iv.text]
    assert [(iv.start, iv.end, iv.text) for iv in words] == [(0.5, 1.0, 'say "hi"'), (1.2, 2.0, "item [3]")]
    # gaps are filled with empty intervals so Praat accepts the file
    assert back.tier("words").intervals[0] == Interval(0.0, 0.5, "")
    assert back.tier("phones").intervals[-1].end == 3.0


def test_stage_stub_skips_when_outputs_exist(tmp_path):
    for name in ("05_f0.npz",):
        (tmp_path / name).write_bytes(b"x")
    r = subprocess.run([sys.executable, str(paths.BY_ID["s05"].script), "--work", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "skipping" in r.stderr


def test_stage_stub_not_implemented(tmp_path):
    r = subprocess.run([sys.executable, str(paths.BY_ID["s05"].script), "--work", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "NotImplementedError" in r.stderr
