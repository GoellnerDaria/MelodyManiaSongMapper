"""Keep dev artifacts current (#30): list, and with --run regenerate, missing and stale outputs.

    uv run python eval/refresh.py                  # per step: missing / stale / current, every dev Reference
    uv run python eval/refresh.py --run            # regenerate missing + stale outputs in pipeline order
    uv run python eval/refresh.py --config /tmp/c.toml --songs <ref id>...   # another config.toml

Steps (per dev Reference, in work/_dev/<id>/), until the stages exist (then vm.py per song):
  separate   eval/separate_refs.py (env sep): 00_mix.wav + stems, 01_separate.json
  asr        words/asr_10s.json: Qwen3-ASR on the Lead windows (written by eval/align_words.py)
  lrclib     words/lrclib.json (eval/line_windows.py fetch); words/lrclib_missing.json when LRCLIB
             has no matching synced lyrics for the query (not retried until the query changes)
  lines      words/lines_20s.json (eval/line_windows.py build)
  words:<c>  word lists of each WORD_CONFIGS setup, Lead and Dry lead (eval/align_words.py, env asr)
  score      <word list>.score.json + rows in eval/word_results.csv (eval/words.py)

Stale = a sidecar field differs from what config.toml and setup/PINS.md give now (model, checkpoint
SHA-256, params), or an input file is newer than the output, or an upstream step is not current.
LRCLIB title/artist overrides (and songs known to have no lyrics) live in eval/lrclib_overrides.toml.
The report goes to stdout, and to work/_dev/refresh.json when it covers the whole dev set with
config.toml (no --songs, no --config). Test-split References are never touched.
Not tracked: code changes in the eval scripts themselves (a new matcher or decode); after one,
delete the affected outputs and --run.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import sys
import tomllib
import urllib.error
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from vm.models import Pin  # noqa: E402


@dataclass
class Status:
    state: str                      # missing | stale | current | unavailable | n/a
    reasons: list[str] = field(default_factory=list)
    waits: list[str] = field(default_factory=list)   # upstream steps that are not current yet


_ABSENT = object()   # a sidecar field that is not there (differs from any expected value but None)


def decide(sidecar: dict | None, expected: dict, missing: list[str], output_mtime: float = 0.0,
           input_mtimes: dict[str, float] | None = None) -> Status:
    if missing:
        return Status("missing", [f"no {', '.join(missing)}"])
    side = sidecar or {}
    reasons = [f"{k}: {side.get(k, '(none)')} -> {v}" for k, v in expected.items()
               if side.get(k, None if v is None else _ABSENT) != v]
    reasons += [f"{name} is newer" for name, t in (input_mtimes or {}).items() if t > output_mtime]
    return Status("stale", reasons) if reasons else Status("current")


# --- expected sidecar fields, from config + pinned checkpoints ---------------------------------
SEP_CHAIN = ("karaoke", "dereverb")   # run after the vocal models on every song (sep_chain.py)


def _ckpt_sha(pins: list[Pin], key: str) -> str:
    """SHA-256 of the pinned .ckpt under $VM_MODELS/sep/<key>/."""
    hits = [p.sha256 for p in pins if p.target.startswith(f"sep/{key}/") and p.target.endswith(".ckpt")]
    if len(hits) != 1:
        raise KeyError(f"setup/PINS.md has {len(hits)} .ckpt rows for sep/{key}/")
    return hits[0]


def expected_separate(cfg: dict, pins: list[Pin]) -> dict:
    s01 = cfg["s01"]
    keys = [*s01["vocal_models"], *SEP_CHAIN]
    return {"vocal_models": list(s01["vocal_models"]), "overlap": int(s01["overlap"]),
            "checkpoint_sha256": {k: _ckpt_sha(pins, k) for k in keys}}


ASR_REPO = "Qwen/Qwen3-ASR-1.7B"
ALIGNER_REPO = "Qwen/Qwen3-ForcedAligner-0.6B"
MMS_TARGET = "torchaudio/mms_fa/model.pt"


@dataclass(frozen=True)
class WordConfig:
    """One eval/align_words.py setup of the word harness; its word lists are <input>_<stem>[_respan].json."""
    name: str
    text: str                 # "asr" (low-energy windows + Qwen3-ASR text) or "lines" (LRCLIB lines)
    window: float             # s
    aligner: str              # "qwen" or "mms_fa"
    decode: str = "argmax_fix"   # qwen only
    romanize: str | None = None  # mms_fa only
    pad: float = 0.5
    language: str = "ref"
    languages: tuple[str, ...] = ()   # only for References in these languages (ref_language)
    exclude: tuple[str, ...] = ()     # not for these

    def applies(self, language: str) -> bool:
        return (not self.languages or language in self.languages) and language not in self.exclude

    @property
    def window_name(self) -> str:
        return ("lines" if self.text == "lines" else "") + f"{self.window:g}s" + \
            (f"_pad{self.pad:g}" if self.pad else "") + (f"_lang{self.language}" if self.language else "")

    @property
    def decode_name(self) -> str:
        if self.aligner == "mms_fa":
            return "mms_fa" + (f"_{self.romanize}" if self.romanize else "")
        return self.decode

    @property
    def text_file(self) -> str:
        return f"{self.text}_{self.window:g}s.json"

    def stem(self, inp: str) -> str:
        return f"{inp}_{self.window_name}_{self.decode_name}"

    def args(self) -> list[str]:
        """eval/align_words.py flags (without --songs/--inputs)."""
        out = ["--text", self.text, "--window", f"{self.window:g}", "--pad", f"{self.pad:g}",
               "--aligner", self.aligner]
        if self.language:
            out += ["--language", self.language]
        if self.aligner == "qwen":
            out += ["--decode", self.decode]
        if self.romanize:
            out += ["--romanize", self.romanize]
        return out


def hf_pin(pins: list[Pin], repo: str) -> dict:
    """model / revision / weight SHA-256s of a pinned HF repo, as setup/smoke/asr.py model_pin writes them."""
    rows = [p for p in pins if p.repo == repo]
    if not rows:
        raise KeyError(f"{repo} has no rows in setup/PINS.md")
    return {"model": repo, "revision": rows[0].revision,
            "checkpoint_sha256": {p.file: p.sha256 for p in rows if p.file.endswith(".safetensors")}}


def expected_words(wc: WordConfig, cfg: dict, pins: list[Pin]) -> dict:
    """The header fields eval/align_words.py writes for this setup (machine paths and versions left out)."""
    if wc.aligner == "qwen":
        model = hf_pin(pins, ALIGNER_REPO)
    else:
        mms = [p for p in pins if p.target == MMS_TARGET]
        if not mms:
            raise KeyError(f"{MMS_TARGET} has no row in setup/PINS.md")
        model = {"model": "torchaudio MMS_FA", "checkpoint_sha256": {mms[0].file: mms[0].sha256}}
    return {"window": wc.window_name, "pad_s": wc.pad, "decode": wc.decode_name,
            "decode_opts": {"min_word_ms": float(cfg["s03"]["min_word_ms"]), "floor": None},
            "text_from": f"words/{wc.text_file}", "language": wc.language, "romanize": wc.romanize,
            **model, "dtype": "bfloat16" if wc.aligner == "qwen" else "float32"}


# --- the step graph --------------------------------------------------------------------------
TODO = ("missing", "stale")
SKIP = ("unavailable", "n/a")   # no source (LRCLIB has no lyrics) or not this song's step


def propagate(statuses: dict[str, Status], deps: dict[str, list[str]]) -> dict[str, Status]:
    """Per song, in pipeline order (deps lists upstream steps first): a step after a missing or
    stale step waits for it (and a current one is stale: its inputs will change); a step after an
    unavailable or not-applicable one is not applicable."""
    out: dict[str, Status] = {}
    for step, st in statuses.items():
        ups = [out[u] for u in deps.get(step, []) if u in out]
        if any(u.state in SKIP for u in ups):
            out[step] = Status("n/a", ["no upstream source"])
            continue
        waits = [u for u in deps.get(step, []) if u in out and out[u].state in TODO]
        if waits and st.state == "current":
            st = Status("stale", [f"after {', '.join(waits)}"])
        out[step] = Status(st.state, list(st.reasons), waits)
    return out


def runnable(st: Status) -> bool:
    return st.state in TODO and not st.waits



# --- the dev set and its files -----------------------------------------------------------------
DEV_DIR = ROOT / "work" / "_dev"
REFS = ROOT / "eval" / "refs"
OVERRIDES = ROOT / "eval" / "lrclib_overrides.toml"
REPORT = DEV_DIR / "refresh.json"
INPUTS = {"lead": "01_lead.wav", "dry": "01_lead_dry.wav"}
ASR_WINDOW = 10.0
LINES = {"cap_s": 20.0, "pre_s": 0.0, "max_line_s": 10.0}   # eval/line_windows.py build
ASR_CACHE = f"words/asr_{ASR_WINDOW:g}s.json"
LINES_FILE = f"words/lines_{LINES['cap_s']:g}s.json"
LRCLIB, LRCLIB_MISSING = "words/lrclib.json", "words/lrclib_missing.json"

# The current word harness setups (commit a43fde8): ASR 10 s windows and LRCLIB line windows of
# <= 20 s, each with Qwen monotonic and MMS_FA (Japanese: MMS_FA with uroman and with cutlet).
WORD_CONFIGS = [
    WordConfig("asr10-qwen", "asr", 10, "qwen", decode="monotonic"),
    WordConfig("asr10-mms", "asr", 10, "mms_fa", exclude=("Japanese",)),
    WordConfig("asr10-mms-uroman", "asr", 10, "mms_fa", romanize="uroman", languages=("Japanese",)),
    WordConfig("asr10-mms-cutlet", "asr", 10, "mms_fa", romanize="cutlet", languages=("Japanese",)),
    WordConfig("lines20-qwen", "lines", 20, "qwen", decode="monotonic"),
    WordConfig("lines20-mms", "lines", 20, "mms_fa", exclude=("Japanese",)),
    WordConfig("lines20-mms-uroman", "lines", 20, "mms_fa", romanize="uroman", languages=("Japanese",)),
    WordConfig("lines20-mms-cutlet", "lines", 20, "mms_fa", romanize="cutlet", languages=("Japanese",)),
]
ASR_CONFIG = WORD_CONFIGS[0]   # its align_words.py run also writes the ASR cache
STEPS = ["separate", "asr", "lrclib", "lines", *(f"words:{c.name}" for c in WORD_CONFIGS), "score"]


def deps_of(step: str) -> list[str]:
    if step == "separate":
        return []
    if step == "asr":
        return ["separate"]
    if step == "lrclib":
        return ["asr"]
    if step == "lines":
        return ["asr", "lrclib"]
    if step.startswith("words:"):
        wc = next(c for c in WORD_CONFIGS if f"words:{c.name}" == step)
        return ["separate", "asr" if wc.text == "asr" else "lines"]
    raise KeyError(f"{step}: score's upstream depends on the song (song_status)")


def dev_songs() -> list[str]:
    from run import split_of
    return [d.name for d in sorted(REFS.iterdir()) if (d / "meta.json").is_file()
            and split_of(d.name, json.loads((d / "meta.json").read_text())) == "dev"]


def _json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _mtime(path: Path) -> float:
    return path.stat().st_mtime


@functools.cache
def overrides() -> dict:
    if not OVERRIDES.is_file():
        return {}
    with open(OVERRIDES, "rb") as f:
        return tomllib.load(f)


@dataclass
class Song:
    """One dev Reference and what its steps need to know."""
    id: str
    dir: Path
    language: str
    truth: Path       # the file eval/words.py scores against
    truth_source: str


def song_info(song: str) -> Song:
    from vm import ultrastar as us
    import words
    chart = REFS / song / "chart.txt"
    labels = REFS / song / words.LABELS
    truth, source = (labels, "hand labels") if labels.is_file() else (chart, "chart")
    return Song(song, DEV_DIR / song, us.chart_language(us.read(chart)), truth, source)


# --- status of one step of one song -------------------------------------------------------------
def worst(parts: list[Status]) -> Status:
    """Combine per-file statuses: missing > stale > current; reasons of the worst kind, deduplicated."""
    for state in ("missing", "stale"):
        hit = [p for p in parts if p.state == state]
        if hit:
            return Status(state, list(dict.fromkeys(r for p in hit for r in p.reasons)))
    return Status("current")


def _file_status(out: Path, expected: dict, inputs: list[Path], song_dir: Path,
                 sidecar: dict | None = None) -> Status:
    if not out.is_file():
        return decide(None, expected, [str(out.relative_to(song_dir))])
    side = sidecar if sidecar is not None else _json(out)
    return decide(side, expected, [], _mtime(out),
                  {str(p.relative_to(song_dir)) if p.is_relative_to(song_dir) else p.name: _mtime(p)
                   for p in inputs if p.is_file()})


def separation_outputs(cfg: dict) -> list[str]:
    vocal = [f"01_vocals_{k}.wav" for k in cfg["s01"]["vocal_models"]]
    return ["00_mix.wav", *vocal, "01_vocals.wav", "01_lead.wav", "01_backing.wav", "01_karaoke.json",
            "01_lead_dry.wav", "01_dereverb.json", "01_separate.json"]


def status_separate(s: Song, cfg: dict, pins: list[Pin]) -> Status:
    names = separation_outputs(cfg)
    missing = [n for n in names if not (s.dir / n).is_file()]
    if missing:
        return decide(None, {}, missing)
    audio = sorted((REFS / s.id).glob("audio.*"))
    return decide(_json(s.dir / "01_separate.json"), expected_separate(cfg, pins), [],
                  min(_mtime(s.dir / n) for n in names), {a.name: _mtime(a) for a in audio})


def expected_asr(pins: list[Pin]) -> dict:
    return {"input": INPUTS["lead"], "window_s": ASR_WINDOW, **hf_pin(pins, ASR_REPO)}


def status_asr(s: Song, cfg: dict, pins: list[Pin]) -> Status:
    return _file_status(s.dir / ASR_CACHE, expected_asr(pins), [s.dir / INPUTS["lead"]], s.dir)


def lrclib_query(s: Song) -> dict:
    import line_windows
    o = overrides().get(s.id, {})
    return line_windows.lrclib_query(s.id, o.get("artist"), o.get("title"))


def status_lrclib(s: Song, cfg: dict, pins: list[Pin]) -> Status:
    if "none" in overrides().get(s.id, {}):
        return Status("unavailable", [f"lrclib_overrides.toml: {overrides()[s.id]['none']}"])
    if not (s.dir / ASR_CACHE).is_file():
        return Status("missing", ["needs the ASR cache (duration)"])
    expected = {"query": lrclib_query(s)}
    miss = _json(s.dir / LRCLIB_MISSING)
    if miss is not None and miss.get("query") == expected["query"]:
        return Status("unavailable", [miss.get("error", "no lyrics")])
    return _file_status(s.dir / LRCLIB, expected, [], s.dir)


def status_lines(s: Song, cfg: dict, pins: list[Pin]) -> Status:
    return _file_status(s.dir / LINES_FILE, {**LINES, "text_from": "lrclib.json"},
                        [s.dir / LRCLIB, s.dir / ASR_CACHE], s.dir)


def word_files(wc: WordConfig) -> list[tuple[str, str]]:
    """(input key, word list file name) of a setup: plain and respanned, per input."""
    return [(inp, f"words/{wc.stem(inp)}{r}.json") for inp in INPUTS for r in ("", "_respan")]


def status_words(wc: WordConfig, s: Song, cfg: dict, pins: list[Pin]) -> Status:
    if not wc.applies(s.language):
        return Status("n/a", [f"not for {s.language}"])
    exp = expected_words(wc, cfg, pins)
    text = s.dir / "words" / wc.text_file
    return worst([_file_status(s.dir / f, exp, [s.dir / INPUTS[inp], text], s.dir)
                  for inp, f in word_files(wc)])


def score_targets(s: Song, applicable: list[WordConfig]) -> list[Path]:
    return [s.dir / f for wc in applicable for _, f in word_files(wc)]


def status_score_file(s: Song, wl: Path) -> Status:
    out = wl.with_suffix(".score.json")
    return _file_status(out, {"truth": s.truth_source}, [wl, s.truth], s.dir)


def song_status(s: Song, cfg: dict, pins: list[Pin]) -> dict[str, Status]:
    """Every step's status for one song, propagated down the step graph."""
    raw: dict[str, Status] = {
        "separate": status_separate(s, cfg, pins), "asr": status_asr(s, cfg, pins),
        "lrclib": status_lrclib(s, cfg, pins), "lines": status_lines(s, cfg, pins),
        **{f"words:{c.name}": status_words(c, s, cfg, pins) for c in WORD_CONFIGS}}
    out = propagate(raw, {k: deps_of(k) for k in raw})
    applicable = [c for c in WORD_CONFIGS if out[f"words:{c.name}"].state != "n/a"]
    score = worst([status_score_file(s, wl) for wl in score_targets(s, applicable)])
    deps = {**{k: [] for k in out}, "score": [f"words:{c.name}" for c in applicable]}
    return propagate({**out, "score": score}, deps)


# --- runners -------------------------------------------------------------------------------------
def env_python(env: str) -> str:
    from vm.config import load_envs
    return load_envs()[env]


def _call(cmd: list[str]) -> bool:
    print("$", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode == 0


def run_separate(songs: list[Song]) -> None:
    _call([env_python("sep"), "eval/separate_refs.py", *(s.id for s in songs), "--force"])


def run_align(wc: WordConfig, songs: list[Song]) -> None:
    """All songs in one call (one model load); on a failure, song by song (one bad song must not
    stop the rest)."""
    cmd = [env_python("asr"), "eval/align_words.py", *wc.args(), "--inputs", *INPUTS, "--songs"]
    if not _call([*cmd, *(s.id for s in songs)]) and len(songs) > 1:
        for s in songs:
            _call([*cmd, s.id])


def run_asr(songs: list[Song]) -> None:
    for s in songs:   # align_words.py reuses an ASR cache that exists: remove the stale one
        (s.dir / ASR_CACHE).unlink(missing_ok=True)
    run_align(ASR_CONFIG, songs)


def run_lrclib(songs: list[Song]) -> None:
    import line_windows
    for s in songs:
        q = lrclib_query(s)
        o = overrides().get(s.id, {})
        try:
            line_windows.fetch(s.id, o.get("artist"), o.get("title"))
            (s.dir / LRCLIB_MISSING).unlink(missing_ok=True)
            print(f"  {s.id}: lrclib.json")
        except (SystemExit, urllib.error.HTTPError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code != 404:
                print(f"  {s.id}: LRCLIB HTTP {e.code}, retry later", file=sys.stderr)
                continue
            if isinstance(e, SystemExit) and not str(e.code).startswith("LRCLIB"):
                print(f"  {s.id}: {e.code}", file=sys.stderr)   # not an answer from LRCLIB
                continue
            msg = f"HTTP {e.code}" if isinstance(e, urllib.error.HTTPError) else str(e.code)
            (s.dir / LRCLIB).unlink(missing_ok=True)
            (s.dir / LRCLIB_MISSING).write_text(json.dumps(
                {"query": q, "error": msg, "date": date.today().isoformat()},
                indent=2, ensure_ascii=False) + "\n")
            print(f"  {s.id}: no lyrics ({msg})")
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"  {s.id}: LRCLIB unreachable ({e}), retry later", file=sys.stderr)


def run_lines(songs: list[Song]) -> None:
    import line_windows
    for s in songs:
        line_windows.build(s.id, LINES["cap_s"], LINES["pre_s"], LINES["max_line_s"])


def run_score(songs: list[Song], cfg: dict, pins: list[Pin]) -> None:
    import words
    rows = []
    for s in songs:
        st = song_status(s, cfg, pins)
        applicable = [c for c in WORD_CONFIGS if st[f"words:{c.name}"].state == "current"]
        for wl in score_targets(s, applicable):
            if status_score_file(s, wl).state != "current":
                rows.append(words.score_file(wl))
    if rows:
        words.append_rows(rows, "eval/refresh.py")
    print(f"  scored {len(rows)} word lists")


def run_step(step: str, songs: list[Song], cfg: dict, pins: list[Pin]) -> None:
    if step == "separate":
        run_separate(songs)
    elif step == "asr":
        run_asr(songs)
    elif step == "lrclib":
        run_lrclib(songs)
    elif step == "lines":
        run_lines(songs)
    elif step == "score":
        run_score(songs, cfg, pins)
    else:
        run_align(next(c for c in WORD_CONFIGS if f"words:{c.name}" == step), songs)


# --- report --------------------------------------------------------------------------------------
STATES = ("current", "stale", "missing", "unavailable", "n/a")


def report(table: dict[str, dict[str, Status]], failed: dict[str, list[str]]) -> dict:
    counts = {step: {k: sum(t[step].state == k for t in table.values()) for k in STATES}
              for step in STEPS}
    todo = {step: sorted(s for s, t in table.items() if t[step].state in TODO) for step in STEPS}
    needs_override = {s: t["lrclib"].reasons[0] if t["lrclib"].reasons else ""
                      for s, t in table.items() if t["lrclib"].state == "unavailable"
                      and "none" not in overrides().get(s, {})}
    return {"date": date.today().isoformat(), "songs": len(table), "counts": counts, "todo": todo,
            "failed": {k: v for k, v in failed.items() if v}, "lrclib_needs_override": needs_override,
            "reasons": {s: {k: v.reasons for k, v in t.items() if v.state in TODO}
                        for s, t in table.items() if any(v.state in TODO for v in t.values())}}


def print_report(rep: dict) -> None:
    w = max(len(s) for s in STEPS)
    print(f"\n{rep['songs']} dev References\n{'step':<{w}}  " + "  ".join(f"{k:>11}" for k in STATES))
    for step, c in rep["counts"].items():
        print(f"{step:<{w}}  " + "  ".join(f"{c[k]:>11}" for k in STATES))
    for step, songs in rep["todo"].items():
        if songs:
            print(f"\n{step}: {len(songs)} to do")
            for s in songs[:10]:
                print(f"  {s}: {'; '.join(rep['reasons'][s][step])[:150]}")
            if len(songs) > 10:
                print(f"  ... {len(songs) - 10} more (work/_dev/refresh.json)")
    for step, songs in rep["failed"].items():
        print(f"\nFAILED {step}: {', '.join(songs)}")
    if rep["lrclib_needs_override"]:
        print(f"\nLRCLIB has no lyrics for {len(rep['lrclib_needs_override'])} songs: add an "
              f"artist/title override (or none = \"reason\") in eval/lrclib_overrides.toml")
        for s, why in rep["lrclib_needs_override"].items():
            print(f"  {s}: {why}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="store_true", help="regenerate missing and stale outputs")
    ap.add_argument("--songs", nargs="+", help="dev Reference ids (default: all dev References)")
    ap.add_argument("--config", type=Path, help="config.toml to compare against (and to run with)")
    args = ap.parse_args(argv)
    if args.config:
        os.environ["VM_CONFIG"] = str(args.config.resolve())   # in-process and for the subprocesses
    from vm.config import load_config
    from vm.models import read_pins
    cfg, pins = load_config(), read_pins(ROOT / "setup" / "PINS.md")
    dev = dev_songs()
    if args.songs:
        not_dev = [s for s in args.songs if s not in dev]
        if not_dev:
            print(f"not dev References (refresh never touches the test split): {', '.join(not_dev)}",
                  file=sys.stderr)
            return 2
    songs = [song_info(s) for s in (args.songs or dev)]

    failed: dict[str, list[str]] = {}
    if args.run:
        for step in STEPS:
            table = {s.id: song_status(s, cfg, pins) for s in songs}
            todo = [s for s in songs if runnable(table[s.id][step])]
            if not todo:
                continue
            print(f"\n== {step}: {len(todo)} songs", flush=True)
            run_step(step, todo, cfg, pins)
            after = {s.id: song_status(s, cfg, pins)[step] for s in todo}
            failed[step] = [s for s, st in after.items() if st.state in TODO]
    table = {s.id: song_status(s, cfg, pins) for s in songs}
    rep = report(table, failed)
    print_report(rep)
    if not args.songs and not args.config:   # the report describes the whole dev set as configured
        REPORT.write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n")
    return 1 if rep["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
