#!/usr/bin/env python3
"""Voice Mapper orchestrator. Stdlib only: it calls each stage's env python as a subprocess.

    vm.py run song.mp3                      # full pipeline
    vm.py run song.mp3 --from s03           # rerun s03..s08 (earlier outputs reused)
    vm.py run --work work/<id> --only s04   # one stage on an existing work folder
    vm.py status work/<id>
    vm.py stages
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from vm.config import load_envs
from vm.jsonio import read_json, write_json
from vm.log import get_logger
from vm.paths import BY_ID, STAGE_IDS, STAGES, WORK_ROOT, Stage, file_key, model_env, resolve_outputs

log = get_logger("vm")


def select(args) -> list[Stage]:
    if args.only:
        ids = [s.strip() for s in args.only.split(",")]
        bad = [i for i in ids if i not in BY_ID]
        if bad:
            sys.exit(f"unknown stage(s): {', '.join(bad)}")
        return [s for s in STAGES if s.id in ids]
    i = STAGE_IDS.index(args.from_) if args.from_ else 0
    j = STAGE_IDS.index(args.to) if args.to else len(STAGES) - 1
    return list(STAGES[i:j + 1])


def run_one(stage: Stage, work: Path, envs: dict, args, extra: list[str] | None = None) -> None:
    outputs = resolve_outputs(stage, work)
    if not args.force and all(p.exists() for p in outputs):
        log.info("%s %s: outputs exist, skipping", stage.id, stage.name)
        return
    py = envs.get(stage.env)
    if not py or not Path(py).exists():
        sys.exit(f"{stage.id}: python for env '{stage.env}' not found ({py}). Run setup/{stage.env}.sh "
                 f"or fix envs.toml.")
    cmd = [py, str(stage.script), "--work", str(work), "--device", args.device]
    if args.force:
        cmd.append("--force")
    cmd += extra or []
    log.info("%s %s: %s", stage.id, stage.name, " ".join(cmd))
    rc = subprocess.run(cmd, env={**os.environ, **model_env()}).returncode
    # The orchestrator trusts outputs, not logs or exit codes alone.
    missing = [p.name for p in resolve_outputs(stage, work) if not p.exists()]
    if rc != 0 or missing:
        sys.exit(f"{stage.id} failed (exit {rc}; missing: {', '.join(missing) or 'none'})")


def ingest(audio: Path, args, envs: dict, rerun: bool) -> Path:
    """Run s00 into a staging folder, then move it to work/<song id>. Cached by input file hash."""
    root = Path(args.work_root)
    root.mkdir(parents=True, exist_ok=True)
    index_path = root / "index.json"
    index = read_json(index_path) if index_path.exists() else {}
    key = file_key(audio)
    s00 = BY_ID["s00"]
    if key in index and not rerun:
        work = root / index[key]
        if all(p.exists() for p in resolve_outputs(s00, work)):
            log.info("s00 ingest: cached as %s", work)
            return work

    staging = root / f".ingest-{key}"
    shutil.rmtree(staging, ignore_errors=True)
    extra = ["--input", str(audio.resolve())]
    for k in ("artist", "title", "album"):
        if getattr(args, k):
            extra += [f"--{k}", getattr(args, k)]
    force, args.force = args.force, True  # the staging folder is always fresh
    try:
        run_one(s00, staging, envs, args, extra)
    finally:
        args.force = force
    song_id = read_json(staging / "00_meta.json")["song_id"]
    work = root / song_id
    if work.exists():
        for f in staging.iterdir():
            dst = work / f.name
            if f.name == "log.txt" and dst.exists():
                with open(dst, "a", encoding="utf-8") as out:
                    out.write(f.read_text(encoding="utf-8"))
            else:
                f.replace(dst)
        shutil.rmtree(staging)
    else:
        staging.rename(work)
    index[key] = song_id
    write_json(index_path, index)
    log.info("s00 ingest: %s", work)
    return work


def cmd_run(args) -> None:
    envs = load_envs()
    stages = select(args)
    if args.audio:
        audio = Path(args.audio)
        if not audio.exists():
            sys.exit(f"no such file: {audio}")
        work = ingest(audio, args, envs, rerun=args.force and any(s.id == "s00" for s in stages))
        stages = [s for s in stages if s.id != "s00"]
    elif args.work:
        work = Path(args.work).resolve()
        if not (work / "00_meta.json").exists():
            sys.exit(f"{work} has no 00_meta.json; run with an audio file first")
        if any(s.id == "s00" for s in stages):
            sys.exit("s00 needs an audio file: vm.py run <audio>")
    else:
        sys.exit("give an audio file or --work")

    for stage in stages:
        run_one(stage, work, envs, args)
    log.info("done: %s", work)


def cmd_status(args) -> None:
    work = Path(args.work)
    for s in STAGES:
        outs = resolve_outputs(s, work)
        have = sum(p.exists() for p in outs)
        mark = "ok  " if have == len(outs) else ("part" if have else "-   ")
        rt = ""
        side = work / f"{s.id}.meta.json"
        if side.exists():
            rt = f"{read_json(side).get('runtime_s', '?')}s"
        print(f"{s.id} {s.name:9} [{s.env:5}] {mark} {rt}")


def cmd_stages(_args) -> None:
    for s in STAGES:
        print(f"{s.id} {s.name:9} env={s.env:5} outputs: {', '.join(s.outputs)}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="vm.py", description="Voice Mapper: song -> UltraStar chart")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the pipeline")
    r.add_argument("audio", nargs="?", help="input audio file")
    r.add_argument("--work", help="existing work folder (instead of an audio file)")
    r.add_argument("--work-root", default=str(WORK_ROOT))
    r.add_argument("--from", dest="from_", choices=STAGE_IDS)
    r.add_argument("--to", choices=STAGE_IDS)
    r.add_argument("--only", help="comma-separated stage ids")
    r.add_argument("--force", action="store_true", help="rerun selected stages even if outputs exist")
    r.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    r.add_argument("--artist")
    r.add_argument("--title")
    r.add_argument("--album")
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("status", help="show which stage outputs exist")
    s.add_argument("work")
    s.set_defaults(fn=cmd_status)

    sub.add_parser("stages", help="list stages").set_defaults(fn=cmd_stages)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
