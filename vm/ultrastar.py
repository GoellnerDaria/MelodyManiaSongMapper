"""UltraStar .txt read/write and validation.

Timing: one beat = 15 / BPM seconds, so t_ms = GAP + beat * 15000 / BPM.
Reads 0.x (incl. #RELATIVE), 1.0.0 and 1.1.0 files, cp1252 fallback for old charts, and duets
(P1/P2). Writes 1.0.0 by default, 1.1.0 on request.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

NOTE_TYPES = {":": "normal", "*": "golden", "F": "freestyle", "R": "rap", "G": "rap_golden"}

# Header order for writing; anything else in `headers` is appended after these.
HEADER_ORDER = ["VERSION", "TITLE", "ARTIST", "MP3", "AUDIO", "VOCALS", "INSTRUMENTAL", "COVER",
                "BACKGROUND", "VIDEO", "VIDEOGAP", "BPM", "GAP", "START", "END", "LANGUAGE",
                "GENRE", "YEAR", "EDITION", "CREATOR"]


@dataclass
class Note:
    type: str      # one of NOTE_TYPES keys
    beat: int
    length: int
    pitch: int     # UltraStar pitch = MIDI - 60
    text: str      # syllable; the last syllable of a word carries the trailing space

    @property
    def midi(self) -> int:
        return self.pitch + 60


@dataclass
class Line:
    notes: list[Note] = field(default_factory=list)
    break_beat: int | None = None   # beat of the "- n" after this line; None for the last line


@dataclass
class Song:
    headers: dict[str, str] = field(default_factory=dict)
    tracks: dict[str, list[Line]] = field(default_factory=dict)  # "P1", "P2"; solo songs use "P1"

    # --- header helpers ---------------------------------------------------------------
    @property
    def bpm(self) -> float:
        return float(self.headers["BPM"].replace(",", "."))

    @property
    def gap_ms(self) -> float:
        return float(self.headers.get("GAP", "0").replace(",", "."))

    @property
    def title(self) -> str:
        return self.headers.get("TITLE", "")

    @property
    def artist(self) -> str:
        return self.headers.get("ARTIST", "")

    @property
    def lines(self) -> list[Line]:
        return self.tracks.get("P1", [])

    def notes(self, track: str = "P1") -> list[Note]:
        return [n for ln in self.tracks.get(track, []) for n in ln.notes]

    # --- timing ------------------------------------------------------------------------
    @property
    def beat_ms(self) -> float:
        return 15000.0 / self.bpm

    def beat_to_s(self, beat: float) -> float:
        return (self.gap_ms + beat * self.beat_ms) / 1000.0


# ---------------------------------------------------------------------------------------------
def _decode(raw: bytes) -> str:
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252")


# "T beat len pitch text": exactly one space before the text; the text keeps its own spaces.
_NOTE_RE = re.compile(r"^(\S)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)(?: (.*))?$")


def parse(text: str) -> Song:
    song = Song()
    track = "P1"
    song.tracks[track] = [Line()]
    relative = False
    offset = 0  # #RELATIVE: beats are relative to the last line break

    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r\n")
        if not line.strip():
            continue
        c = line[0]
        if c == "#":
            key, _, val = line[1:].partition(":")
            key = key.strip().upper()
            song.headers[key] = val.strip()
            if key == "RELATIVE" and val.strip().lower() in ("yes", "true", "1"):
                relative = True
            continue
        if c == "E":
            break
        if c == "P" and line[1:].strip().isdigit():
            track = f"P{int(line[1:].strip())}"
            song.tracks.setdefault(track, [])
            if not song.tracks[track] or song.tracks[track][-1].notes:
                song.tracks[track].append(Line())
            offset = 0
            continue
        if c == "-":
            parts = line[1:].split()
            b = int(parts[0]) + offset if parts else None
            song.tracks[track][-1].break_beat = b
            if relative:
                offset += int(parts[1]) if len(parts) > 1 else int(parts[0])
            song.tracks[track].append(Line())
            continue
        if c in NOTE_TYPES:
            m = _NOTE_RE.match(line)
            if not m:
                raise ValueError(f"bad note line: {raw_line!r}")
            beat, length, pitch = int(m[2]) + offset, int(m[3]), int(m[4])
            song.tracks[track][-1].notes.append(Note(c, beat, length, pitch, m[5] or ""))
            continue
        # unknown line types are ignored (some editors write comments)

    for name in list(song.tracks):
        song.tracks[name] = [ln for ln in song.tracks[name] if ln.notes]
        if song.tracks[name]:
            song.tracks[name][-1].break_beat = None
        else:
            del song.tracks[name]
    song.headers.pop("RELATIVE", None)
    return song


def read(path: str | Path) -> Song:
    return parse(_decode(Path(path).read_bytes()))


def chart_language(song: Song) -> str:
    """The chart's #LANGUAGE (first entry) as a language name ("Japanese"), English if none.
    A note in parentheses is dropped: "Japanese (romanized)" is a romaji chart of a Japanese song."""
    lang = song.headers.get("LANGUAGE", "")
    return re.sub(r"\(.*?\)", "", lang.split(",")[0]).strip().title() or "English"


def dumps(song: Song, version: str = "1.0.0") -> str:
    h = dict(song.headers)
    h["VERSION"] = version
    if version.startswith("1.1"):
        if "MP3" in h and "AUDIO" not in h:
            h["AUDIO"] = h["MP3"]
    else:
        for k in ("AUDIO", "VOCALS", "INSTRUMENTAL"):
            if k == "AUDIO" and "MP3" not in h and "AUDIO" in h:
                h["MP3"] = h["AUDIO"]
            h.pop(k, None)
    keys = [k for k in HEADER_ORDER if k in h] + [k for k in h if k not in HEADER_ORDER]
    out = [f"#{k}:{h[k]}" for k in keys]
    duet = len(song.tracks) > 1
    for name, lines in song.tracks.items():
        if duet:
            out.append(name)
        for ln in lines:
            for n in ln.notes:
                out.append(f"{n.type} {n.beat} {n.length} {n.pitch} {n.text}")
            if ln.break_beat is not None:
                out.append(f"- {ln.break_beat}")
    out.append("E")
    return "\n".join(out) + "\n"


def write(song: Song, path: str | Path, version: str = "1.0.0") -> None:
    """UTF-8 without BOM, \\n line endings, E as the last line."""
    Path(path).write_bytes(dumps(song, version).encode("utf-8"))


# ---------------------------------------------------------------------------------------------
def validate(song: Song) -> list[str]:
    """Structural problems that make a chart unplayable or wrong. Empty list = OK."""
    errs = []
    for k in ("TITLE", "ARTIST", "BPM"):
        if k not in song.headers:
            errs.append(f"missing #{k}")
    if "MP3" not in song.headers and "AUDIO" not in song.headers:
        errs.append("missing #MP3/#AUDIO")
    try:
        if song.bpm <= 0:
            errs.append("BPM must be > 0")
    except (KeyError, ValueError):
        errs.append("unreadable BPM")
    for name, lines in song.tracks.items():
        prev_end = None
        prev_beat = None
        for i, ln in enumerate(lines):
            if not ln.notes:
                errs.append(f"{name} line {i}: empty")
                continue
            for n in ln.notes:
                if n.type not in NOTE_TYPES:
                    errs.append(f"{name} beat {n.beat}: bad type {n.type!r}")
                if n.length < 1:
                    errs.append(f"{name} beat {n.beat}: length < 1")
                if prev_beat is not None and n.beat <= prev_beat:
                    errs.append(f"{name} beat {n.beat}: beats not increasing")
                if prev_end is not None and n.beat < prev_end:
                    errs.append(f"{name} beat {n.beat}: overlaps previous note (ends {prev_end})")
                prev_beat, prev_end = n.beat, n.beat + n.length
            last = i == len(lines) - 1
            if last and ln.break_beat is not None:
                errs.append(f"{name} last line has a line break")
            if not last:
                if ln.break_beat is None:
                    errs.append(f"{name} line {i}: missing line break")
                else:
                    end = ln.notes[-1].beat + ln.notes[-1].length
                    nxt = lines[i + 1].notes[0].beat if lines[i + 1].notes else end
                    if not end <= ln.break_beat <= nxt:
                        errs.append(f"{name} line {i}: break {ln.break_beat} outside gap {end}..{nxt}")
    return errs


def words(song: Song, track: str = "P1") -> list[tuple[str, float, float]]:
    """(word, start_s, end_s) by joining syllables until one ends with a space or a line ends."""
    return [w for ln in line_words(song, track) for w in ln]


def line_words(song: Song, track: str = "P1") -> list[list[tuple[str, float, float]]]:
    """words() per line; a line without a Word gives no entry."""
    lines = []
    for ln in song.tracks.get(track, []):
        out: list[tuple[str, float, float]] = []
        cur, t0, t1 = "", None, None
        for n in ln.notes:
            if n.type == "F" and not n.text.strip():
                continue
            if t0 is None:
                t0 = song.beat_to_s(n.beat)
            # A syllable starting with a space begins a new word (both conventions exist).
            if n.text.startswith(" ") and cur.strip():
                out.append((cur.strip(), t0, t1))
                cur, t0 = "", song.beat_to_s(n.beat)
            cur += n.text
            t1 = song.beat_to_s(n.beat + n.length)
            if n.text.endswith(" "):
                if cur.strip():
                    out.append((cur.strip(), t0, t1))
                cur, t0 = "", None
        if cur.strip():
            out.append((cur.strip(), t0, t1))
        # "~" marks a held continuation, not text
        out = [(w.replace("~", ""), a, b) for w, a, b in out if w.replace("~", "").strip()]
        if out:
            lines.append(out)
    return lines
