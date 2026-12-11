import pytest

from vm import ultrastar as us

CHART = """#VERSION:1.0.0
#TITLE:Song Title
#ARTIST:Artist
#MP3:Artist - Song Title.mp3
#BPM:120
#GAP:12345
#LANGUAGE:English
#CREATOR:Voice Mapper (auto)
: 0 4 5 Ne
: 4 2 7 ver␣
- 10
: 12 3 5 gon
* 15 3 4 na␣
E
""".replace("␣", " ")  # ␣ marks meaningful trailing spaces


def test_parse_basic():
    s = us.parse(CHART)
    assert s.title == "Song Title" and s.bpm == 120 and s.gap_ms == 12345
    assert len(s.lines) == 2
    assert s.lines[0].break_beat == 10 and s.lines[1].break_beat is None
    n = s.notes()
    assert [x.beat for x in n] == [0, 4, 12, 15]
    assert n[1].text == "ver " and n[3].type == "*"
    assert n[0].midi == 65


def test_roundtrip_exact():
    s = us.parse(CHART)
    assert us.dumps(s) == CHART
    assert us.validate(s) == []


def test_write_file_format(tmp_path):
    p = tmp_path / "x.txt"
    us.write(us.parse(CHART), p)
    raw = p.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw
    assert raw.rstrip(b"\n").endswith(b"\nE")
    assert us.read(p).notes() == us.parse(CHART).notes()


def test_version_110_headers():
    s = us.parse(CHART)
    s.headers["VOCALS"] = "v.mp3"
    out = us.dumps(s, "1.1.0")
    assert "#AUDIO:Artist - Song Title.mp3" in out and "#VOCALS:v.mp3" in out
    assert "#VOCALS" not in us.dumps(s, "1.0.0")


def test_timing():
    s = us.parse(CHART)
    assert s.beat_ms == pytest.approx(125.0)
    assert s.beat_to_s(4) == pytest.approx(12.845)


def test_words():
    w = us.words(us.parse(CHART))
    assert [x[0] for x in w] == ["Never", "gonna"]
    assert w[0][1] == pytest.approx(12.345)
    assert w[0][2] == pytest.approx(12.345 + 6 * 0.125)


def test_comma_bpm_cp1252_and_crlf():
    raw = "#TITLE:Caf\xe9\r\n#ARTIST:A\r\n#MP3:a.mp3\r\n#BPM:240,5\r\n#GAP:0\r\n: 0 1 0 x\r\nE\r\n"
    s = us.parse(us._decode(raw.encode("cp1252")))
    assert s.title == "Café" and s.bpm == 240.5
    assert s.notes()[0].text == "x"


def test_relative_mode():
    raw = "#TITLE:t\n#ARTIST:a\n#MP3:a.mp3\n#BPM:100\n#RELATIVE:yes\n: 0 2 0 a \n- 4 6\n: 0 2 0 b \nE\n"
    s = us.parse(raw)
    assert [n.beat for n in s.notes()] == [0, 6]
    assert s.lines[0].break_beat == 4
    assert "RELATIVE" not in s.headers


def test_duet():
    raw = "#TITLE:t\n#ARTIST:a\n#MP3:a.mp3\n#BPM:100\nP1\n: 0 2 0 a \nP2\n: 4 2 3 b \nE\n"
    s = us.parse(raw)
    assert set(s.tracks) == {"P1", "P2"}
    assert s.notes("P2")[0].pitch == 3
    assert us.parse(us.dumps(s)).notes("P2") == s.notes("P2")


def test_validate_catches_problems():
    s = us.parse(CHART)
    s.lines[0].notes[1].beat = 2          # overlaps first note (0..4)
    s.lines[0].break_beat = None          # missing break
    errs = us.validate(s)
    assert any("overlap" in e for e in errs)
    assert any("missing line break" in e for e in errs)
