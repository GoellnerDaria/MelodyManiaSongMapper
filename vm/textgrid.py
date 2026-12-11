"""Minimal Praat TextGrid io for interval tiers (long text format). No praatio needed here."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Interval:
    start: float
    end: float
    text: str


@dataclass
class Tier:
    name: str
    intervals: list[Interval] = field(default_factory=list)


@dataclass
class TextGrid:
    xmin: float
    xmax: float
    tiers: list[Tier] = field(default_factory=list)

    def tier(self, name: str) -> Tier:
        for t in self.tiers:
            if t.name == name:
                return t
        raise KeyError(name)


def _q(s: str) -> str:
    return '"' + s.replace('"', '""') + '"'


def _filled(tier: Tier, xmin: float, xmax: float) -> list[Interval]:
    """Praat needs contiguous intervals: fill gaps with empty labels."""
    out, t = [], xmin
    for iv in sorted(tier.intervals, key=lambda i: i.start):
        if iv.start > t + 1e-9:
            out.append(Interval(t, iv.start, ""))
        out.append(iv)
        t = iv.end
    if t < xmax - 1e-9:
        out.append(Interval(t, xmax, ""))
    return out


def write_textgrid(tg: TextGrid, path: str | Path) -> None:
    lines = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "",
             f"xmin = {tg.xmin}", f"xmax = {tg.xmax}", "tiers? <exists>",
             f"size = {len(tg.tiers)}", "item []:"]
    for i, tier in enumerate(tg.tiers, 1):
        ivs = _filled(tier, tg.xmin, tg.xmax)
        lines += [f"    item [{i}]:", '        class = "IntervalTier"', f"        name = {_q(tier.name)}",
                  f"        xmin = {tg.xmin}", f"        xmax = {tg.xmax}",
                  f"        intervals: size = {len(ivs)}"]
        for j, iv in enumerate(ivs, 1):
            lines += [f"        intervals [{j}]:", f"            xmin = {iv.start}",
                      f"            xmax = {iv.end}", f"            text = {_q(iv.text)}"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# quoted string | number | "[12]" index (matched so its digits are not read as a number) | <exists>
_TOKEN = re.compile(r'"((?:[^"]|"")*)"|([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)|\[\s*\d*\s*\]|<exists>')


def read_textgrid(path: str | Path) -> TextGrid:
    """Reads long and short text formats (interval tiers only; point tiers are skipped)."""
    raw = Path(path).read_bytes()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
    toks = []
    for m in _TOKEN.finditer(text):
        if m.group(1) is not None:
            toks.append(m.group(1).replace('""', '"'))
        elif m.group(2) is not None:
            toks.append(float(m.group(2)))
    # toks: "ooTextFile", "TextGrid", xmin, xmax, size, then per tier: class, name, xmin, xmax, n, ...
    it = iter(toks[2:])
    xmin, xmax, n = next(it), next(it), int(next(it))
    tg = TextGrid(xmin, xmax)
    for _ in range(n):
        cls, name, _x0, _x1, count = next(it), next(it), next(it), next(it), int(next(it))
        tier = Tier(name)
        for _ in range(count):
            if cls == "IntervalTier":
                a, b, lab = next(it), next(it), next(it)
                tier.intervals.append(Interval(a, b, lab))
            else:
                next(it), next(it)
        if cls == "IntervalTier":
            tg.tiers.append(tier)
    return tg
