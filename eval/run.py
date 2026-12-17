"""Score a system against the reference charts in eval/refs.

    python eval/run.py --split dev                          # Voice Mapper, full pipeline
    python eval/run.py --split dev --stages s03-s08         # reuse cached s00-s02, rerun s03..s08
    python eval/run.py --split dev --system ultrasinger     # score charts in eval/baselines/ultrasinger/
    python eval/run.py --split dev --system x --pred-dir D  # score charts in D/<ref id>.txt or D/<ref id>/*.txt

Reference layout: eval/refs/<id>/{chart.txt, meta.json, audio.* (gitignored or symlink)}.
meta.json: {"artist", "title", "split": "dev"|"test", "audio": optional path, "sync": {...}} (see
eval/refs/README.md). A Reference without a complete "sync" block is refused.
Songs without "split" are assigned deterministically (70 % dev / 30 % test by id hash).

Per-song rows go to eval/runs/<run id>/per_song.csv, the aggregate row is appended to eval/results.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import metrics  # noqa: E402
from vm import ultrastar as us  # noqa: E402
from vm.config import config_hash, load_config  # noqa: E402
from vm.jsonio import read_json  # noqa: E402
from vm.paths import BY_ID, STAGE_IDS, resolve_outputs, stage_range, work_for_audio  # noqa: E402
from vm.stage import git_hash  # noqa: E402

REFS = ROOT / "eval" / "refs"
RUNS = ROOT / "eval" / "runs"
RESULTS = ROOT / "eval" / "results.csv"
AUDIO_EXT = (".mp3", ".ogg", ".opus", ".m4a", ".flac", ".wav", ".webm")


def split_of(ref_id: str, meta: dict) -> str:
    if meta.get("split") in ("dev", "test"):
        return meta["split"]
    h = int(hashlib.sha256(ref_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "dev" if h < 0.7 else "test"


# usdb_id is null for a Chart that is not from USDB (e.g. method "own").
SYNC_KEYS = {"method": str, "usdb_id": (int, type(None)), "audio_release": str,
             "gap_delta_ms": (int, float), "bpm_old": (int, float), "bpm_new": (int, float),
             "retimed": list}


def sync_problems(meta: dict) -> list[str]:
    """What is missing or malformed in a Reference's meta.json "sync" block (empty list = ok)."""
    sync = meta.get("sync")
    if not isinstance(sync, dict):
        return ["no 'sync' block"]
    out = []
    for k, typ in SYNC_KEYS.items():
        v = sync.get(k)
        if k not in sync or (v is None and not isinstance(None, typ)):
            out.append(f"sync.{k} missing")
        elif not isinstance(v, typ) or isinstance(v, bool):
            out.append(f"sync.{k} has wrong type {type(v).__name__}")
    if "usdb_id" in sync and sync["usdb_id"] is None and sync.get("method") != "own":
        out.append("sync.usdb_id is null but method is not 'own'")
    return out


def unreliable_reasons(meta: dict, gap_limit_ms: float) -> list[str]:
    """Why a Reference is less reliable: a large GAP move, a BPM change or re-timed sections."""
    sync = meta.get("sync") or {}
    out = []
    gap = sync.get("gap_delta_ms")
    if isinstance(gap, (int, float)) and abs(gap) > gap_limit_ms:
        out.append(f"GAP moved {gap:+.0f} ms")
    if sync.get("bpm_old") is not None and sync.get("bpm_old") != sync.get("bpm_new"):
        out.append(f"BPM {sync['bpm_old']} -> {sync['bpm_new']}")
    if sync.get("retimed"):
        out.append("re-timed: " + ", ".join(map(str, sync["retimed"])))
    return out


def load_refs(split: str, only: list[str] | None = None) -> list[dict]:
    refs, bad = [], []
    for d in sorted(p for p in REFS.iterdir() if p.is_dir()) if REFS.exists() else []:
        if not (d / "chart.txt").exists():
            continue
        meta = read_json(d / "meta.json") if (d / "meta.json").exists() else {}
        if only and d.name not in only:
            continue
        if split != "all" and split_of(d.name, meta) != split:
            continue
        if problems := sync_problems(meta):
            bad.append(f"{d.name}: {'; '.join(problems)}")
            continue
        refs.append({"id": d.name, "dir": d, "meta": meta})
    if bad:
        sys.exit("References without a complete sync block (see eval/refs/README.md):\n  "
                 + "\n  ".join(bad))
    return refs


def ref_audio(ref: dict) -> Path | None:
    if ref["meta"].get("audio"):
        p = Path(ref["meta"]["audio"]).expanduser()
        return p if p.is_absolute() else ref["dir"] / p
    for p in sorted(ref["dir"].iterdir()):
        if p.stem == "audio" and p.suffix.lower() in AUDIO_EXT:
            return p
    return None


def predict_vm(ref: dict, stages: str, device: str) -> Path:
    """Run the pipeline on one reference song; returns the written chart."""
    audio = ref_audio(ref)
    if audio is None or not audio.exists():
        raise FileNotFoundError(f"no audio for {ref['id']}")
    first = stage_range(stages)[0].id
    last = stage_range(stages)[-1].id
    base = [sys.executable, str(ROOT / "vm.py"), "run", str(audio), "--device", device]
    for k in ("artist", "title", "album"):
        if ref["meta"].get(k):
            base += [f"--{k}", ref["meta"][k]]
    i = STAGE_IDS.index(first)
    if i > 0:  # earlier stages: cached if present, computed otherwise
        subprocess.run(base + ["--to", STAGE_IDS[i - 1]], check=True)
    subprocess.run(base + ["--from", first, "--to", last, "--force"], check=True)

    work = work_for_audio(audio)
    if work is None:
        raise FileNotFoundError(f"pipeline left no work folder for {audio}")
    return resolve_outputs(BY_ID["s08"], work)[0]


def find_pred(pred_dir: Path, ref_id: str) -> Path:
    for cand in (pred_dir / f"{ref_id}.txt",):
        if cand.exists():
            return cand
    d = pred_dir / ref_id
    if d.is_dir():
        txts = sorted(d.glob("*.txt"))
        if txts:
            return txts[0]
    raise FileNotFoundError(f"no prediction for {ref_id} in {pred_dir}")


def song_list(arg: str) -> list[str]:
    """--songs value: "a,b,c" or "@path" (one ref id per line; blank lines and # comments ignored)."""
    if arg.startswith("@"):
        lines = Path(arg[1:]).read_text(encoding="utf-8").splitlines()
        return [ln.split("#", 1)[0].strip() for ln in lines if ln.split("#", 1)[0].strip()]
    return [s.strip() for s in arg.split(",") if s.strip()]


def fmt(v) -> str:
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.4f}"
    return str(v)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--system", default="vm", help="'vm' runs the pipeline; anything else scores charts")
    ap.add_argument("--pred-dir", type=Path, help="default: eval/baselines/<system>")
    ap.add_argument("--stages", default=f"{STAGE_IDS[0]}-{STAGE_IDS[-1]}", help="vm only, e.g. s03-s08")
    ap.add_argument("--songs", help="comma-separated ref ids, or @file with one id per line (# comments)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--note", default="", help="free text stored with the run")
    args = ap.parse_args(argv)

    refs = load_refs(args.split, song_list(args.songs) if args.songs else None)
    if not refs:
        print(f"no reference songs for split '{args.split}' in {REFS}", file=sys.stderr)
        return 1
    pred_dir = args.pred_dir or ROOT / "eval" / "baselines" / args.system

    run_id = f"{datetime.now():%Y%m%d-%H%M%S}_{args.system}_{args.split}"
    run_dir = RUNS / run_id
    n = 1
    while run_dir.exists():  # two runs in the same second
        n += 1
        run_dir = RUNS / f"{run_id}-{n}"
    run_id = run_dir.name
    run_dir.mkdir(parents=True)
    rows = []
    for ref in refs:
        row = {"song": ref["id"], "error": ""}
        try:
            pred = predict_vm(ref, args.stages, args.device) if args.system == "vm" \
                else find_pred(pred_dir, ref["id"])
            est = us.read(pred)
            row["chart_errors"] = len(us.validate(est))
            row |= metrics.score(us.read(ref["dir"] / "chart.txt"), est)
        except Exception as e:  # a failed song is a result, not a crash
            row["error"] = f"{type(e).__name__}: {e}"
            (run_dir / f"{ref['id']}.err").write_text(traceback.format_exc())
        rows.append(row)
        status = row["error"] or f"onset+pitch F1 {fmt(row.get('onset_pitch_f1', float('nan')))}"
        print(f"{ref['id']:30} {status}")

    cols = ["song", "error", "chart_errors"] + metrics.METRICS + ["n_ref_notes", "n_est_notes", "bpm_ratio",
                                                                  "octave_shift", "pitch_offset_st"]
    with open(run_dir / "per_song.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k, "")) for k in cols})

    ok = [r for r in rows if not r["error"]]
    agg = metrics.aggregate(ok)
    summary = {"run": run_id, "time": datetime.now().isoformat(timespec="seconds"),
               "system": args.system, "split": args.split,
               "stages": args.stages if args.system == "vm" else "",
               "git": git_hash(), "config": config_hash(load_config()),
               "n_songs": len(rows), "n_failed": len(rows) - len(ok), "note": args.note} | agg
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    new = not RESULTS.exists()
    with open(RESULTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        if new:
            w.writeheader()
        w.writerow({k: fmt(v) for k, v in summary.items()})

    print(f"\nrun {run_id}: {len(ok)}/{len(rows)} scored")
    for m in metrics.METRICS:
        print(f"  {m:24} {fmt(agg[m])}")
    off = [r for r in ok if abs(r.get("pitch_offset_st", 0) or 0) > metrics.PITCH_OFFSET_WARN_ST]
    if off:
        print(f"\npitch offset beyond whole octaves (> {metrics.PITCH_OFFSET_WARN_ST} semitones): key mismatch"
              " between Reference and audio, or a wrong pitch track. Check the song if every system shows it.")
        for r in off:
            print(f"  {r['song']:40} {r['pitch_offset_st']:+.1f} st (octave shift {r['octave_shift']:+d})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
