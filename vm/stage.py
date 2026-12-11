"""Common stage CLI: --work, --force, --device, skip-if-done, sidecar, output check.

A stage script looks like:

    import sys; from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from vm.stage import run_stage

    def main(ctx):
        ...  # write ctx.work / "07_chart.json"
        ctx.models["name"] = {"checkpoint": path, "sha256": ctx.sha256(path)}

    if __name__ == "__main__":
        sys.exit(run_stage("s07", main))
"""
from __future__ import annotations

import argparse
import hashlib
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from vm.config import load_config
from vm.jsonio import write_json
from vm.log import get_logger
from vm.paths import BY_ID, ROOT, Stage, resolve_outputs


@dataclass
class StageContext:
    stage: Stage
    work: Path
    device: str
    args: argparse.Namespace
    config: dict              # this stage's [sNN] table from config.toml
    log: object
    models: dict = field(default_factory=dict)   # filled by the stage for the sidecar
    warnings: list = field(default_factory=list)  # collected by s07 into 07_chart.json

    def path(self, name: str) -> Path:
        return self.work / name

    @staticmethod
    def sha256(path: str | Path, chunk: int = 1 << 20) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while b := f.read(chunk):
                h.update(b)
        return h.hexdigest()

    def warn(self, msg: str, **extra) -> None:
        self.log.warning(msg)
        self.warnings.append({"stage": self.stage.id, "message": msg, **extra})


def git_hash() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def run_stage(stage_id: str, main: Callable[[StageContext], None],
              add_args: Callable[[argparse.ArgumentParser], None] | None = None,
              argv: list[str] | None = None) -> int:
    stage = BY_ID[stage_id]
    ap = argparse.ArgumentParser(description=f"{stage.id} {stage.name}")
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--force", action="store_true", help="rerun even if outputs exist")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--config", type=Path, default=None, help="config.toml override")
    if add_args:
        add_args(ap)
    args = ap.parse_args(argv)

    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    log = get_logger(stage.id, work)
    cfg = load_config(args.config).get(stage.id, {})
    # CLI flags override config.toml values of the same name.
    for k, v in vars(args).items():
        if k in cfg and v is not None:
            cfg[k] = v

    outputs = resolve_outputs(stage, work)
    if not args.force and all(p.exists() for p in outputs):
        log.info("outputs exist, skipping (use --force to rerun)")
        return 0

    ctx = StageContext(stage, work, args.device, args, cfg, log)
    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log.info("start")
    main(ctx)
    runtime = time.time() - t0

    write_json(work / f"{stage.id}.meta.json", {
        "stage": stage.id, "name": stage.name, "started": started,
        "runtime_s": round(runtime, 2), "device": args.device,
        "params": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "config": cfg, "models": ctx.models, "warnings": ctx.warnings,
        "git": git_hash(), "python": sys.version.split()[0], "host": platform.node(),
    })

    outputs = resolve_outputs(stage, work)  # s00 may have just written the meta that names them
    missing = [p.name for p in outputs if not p.exists()]
    if missing:
        log.error("missing outputs: %s", ", ".join(missing))
        return 1
    log.info("done in %.1fs", runtime)
    return 0
