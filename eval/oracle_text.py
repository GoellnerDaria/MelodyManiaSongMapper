"""#31 oracle text tests (part of #11): run the chart-text grid and report it.

    uv run python eval/oracle_text.py run [--songs <ref id>...] [--variants 2a ...]   # align (env asr) + score
    uv run python eval/oracle_text.py report                     # tables (markdown) on stdout
    uv run python eval/oracle_text.py wer                        # ASR / LRCLIB text vs. chart text

Text from eval/chart_windows.py (run it first). Grid per variant: {Qwen monotonic, MMS_FA} x
{Dry lead, Lead}, pad 0.5, --language ref, every dev Reference:

  2a     chart  10 s   chart Words placed into the 10 s ASR windows (no chart times)
  2b     chartlines 20 s  chart lines with their chart times (oracle, chart line times)
  full   chartfull        whole chart text, one window; Qwen only for songs <= 300 s
  chunks chartfullchunks 240 s  Qwen, songs > 300 s: <= 240 s chunks, Words placed as in 2a

MMS_FA takes the romaji of Japanese charts directly (no uroman/cutlet). Both aligners split the
text into Words with qwen-asr's processor: Japanese (nagisa) for Japanese charts unless that split
changes the Word count by more than JA_SPLIT_TOL (it breaks "rururu" into letters), then English;
`report` lists which. Kumiko Noma – Lilium (Latin) is kept out of the means and shown on its own.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import refresh  # noqa: E402  (dev songs, work/_dev, env pythons)
from vm import ultrastar as us  # noqa: E402

from chart_windows import FULL_QWEN_MAX_S  # noqa: E402  (songs over it get chartfullchunks for Qwen)

LILIUM = "kumiko-noma-lilium-tv"
JA_SPLIT_TOL = 0.10


@dataclass(frozen=True)
class Variant:
    key: str
    text: str
    window: float
    note: str
    aligners: tuple[str, ...] = ("qwen", "mms_fa")

    @property
    def window_base(self) -> str:
        return "chartfull" if self.text == "chartfull" else f"{self.text}{self.window:g}s"


VARIANTS = [
    Variant("2a", "chart", 10, "#31 oracle 2a: chart text placed into the 10 s ASR windows, no chart times"),
    Variant("2b", "chartlines", 20, "#31 oracle 2b: chart lines as windows (oracle, chart line times)"),
    Variant("full", "chartfull", 0, "#31 oracle full song: whole chart text, one window, no chart times"),
    Variant("chunks", "chartfullchunks", 240,
            "#31 oracle full song > 5 min: chart text in <= 240 s chunks (2a placement), Qwen only",
            aligners=("qwen",)),
]
ALIGNERS = {"qwen": ["--aligner", "qwen", "--decode", "monotonic"], "mms_fa": ["--aligner", "mms_fa"]}
DECODE = {"qwen": "monotonic", "mms_fa": "mms_fa"}


def duration(ref: str) -> float:
    return json.loads((refresh.DEV_DIR / ref / refresh.ASR_CACHE).read_text())["windows"][-1]["end"]


def applies(v: Variant, aligner: str, ref: str) -> bool:
    if aligner not in v.aligners:
        return False
    if v.text == "chartfullchunks":
        return duration(ref) > FULL_QWEN_MAX_S
    if v.text == "chartfull" and aligner == "qwen":
        return duration(ref) <= FULL_QWEN_MAX_S
    return True


def split_language(n_words: int, n_japanese_split: int) -> str:
    """--language for a Japanese chart: ref (Japanese) unless nagisa's split of the romaji changes
    the Word count by more than JA_SPLIT_TOL, then English."""
    return "ref" if abs(n_japanese_split - n_words) <= JA_SPLIT_TOL * n_words else "English"


def languages(refs: list[str]) -> dict[str, str]:
    """--language per song (ref, or English for a Japanese chart nagisa splits badly)."""
    import chart_windows
    ja = [r for r in refs if us.chart_language(us.read(refresh.REFS / r / "chart.txt")) == "Japanese"]
    out = {r: "ref" for r in refs}
    if ja:
        texts = {r: chart_windows.chart_text(us.read(refresh.REFS / r / "chart.txt"))[0] for r in ja}
        code = ("import sys, json; from qwen_asr.inference.qwen3_forced_aligner import "
                "Qwen3ForceAlignProcessor as P; p = P(); d = json.load(sys.stdin); "
                "print(json.dumps({r: len(p.encode_timestamp(' '.join(w), 'Japanese')[0]) "
                "for r, w in d.items()}))")
        res = subprocess.run([refresh.env_python("asr"), "-c", code], input=json.dumps(texts),
                             capture_output=True, text=True, check=True)
        counts = json.loads(res.stdout.strip().splitlines()[-1])
        out.update({r: split_language(len(texts[r]), counts[r]) for r in ja})
    return out


def word_lists(v: Variant, aligner: str, ref: str, lang: str) -> list[Path]:
    stem = f"{v.window_base}_pad0.5_lang{lang}_{DECODE[aligner]}"
    return [refresh.DEV_DIR / ref / "words" / f"{inp}_{stem}{r}.json"
            for inp in refresh.INPUTS for r in ("", "_respan")]


def run(refs: list[str], variants: list[str] | None = None) -> int:
    langs = languages(refs)
    import words
    failed = []
    for v in VARIANTS:
        if variants and v.key not in variants:
            continue
        for aligner in v.aligners:
            for lang in sorted(set(langs.values())):
                songs = [r for r in refs if langs[r] == lang and applies(v, aligner, r)]
                if not songs:
                    continue
                cmd = [refresh.env_python("asr"), "eval/align_words.py", "--text", v.text, "--window",
                       f"{v.window:g}", "--pad", "0.5", "--language", lang, *ALIGNERS[aligner],
                       "--inputs", *refresh.INPUTS, "--songs"]
                print(f"\n== {v.key} {aligner} --language {lang}: {len(songs)} songs", flush=True)
                if subprocess.run([*cmd, *songs], cwd=ROOT).returncode:
                    for s in songs:   # one failing song must not stop the rest
                        if subprocess.run([*cmd, s], cwd=ROOT).returncode:
                            failed.append(f"{v.key}/{aligner}/{s}")
                files = [p for s in songs for p in word_lists(v, aligner, s, lang) if p.is_file()]
                rows = [words.score_file(p) for p in files]
                words.append_rows(rows, v.note)
                print(f"   scored {len(rows)} word lists")
    if failed:
        print(f"FAILED: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["run", "report", "wer"])
    ap.add_argument("--songs", nargs="+")
    ap.add_argument("--variants", nargs="+", choices=[v.key for v in VARIANTS], help="run: only these")
    args = ap.parse_args(argv)
    refs = args.songs or refresh.dev_songs()
    if args.cmd == "run":
        return run(refs, args.variants)
    import oracle_report
    print(oracle_report.report(refs, languages(refs)) if args.cmd == "report"
          else oracle_report.wer_table(refs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
