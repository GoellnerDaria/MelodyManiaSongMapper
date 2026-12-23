"""Load config.toml (stage params, thresholds) and envs.toml (stage env -> python)."""
from __future__ import annotations

import hashlib
import json
import os
import tomllib
from pathlib import Path

from vm.paths import ROOT


def config_path() -> Path:
    """config.toml, or the file $VM_CONFIG names (eval/refresh.py --config passes it to subprocesses)."""
    return Path(os.environ.get("VM_CONFIG") or ROOT / "config.toml")


def load_config(path: Path | None = None) -> dict:
    with open(path or config_path(), "rb") as f:
        return tomllib.load(f)


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def load_envs(path: Path | None = None) -> dict[str, str]:
    """env name -> python executable. ~ and $VARS are expanded; relative paths are repo-relative."""
    with open(path or ROOT / "envs.toml", "rb") as f:
        raw = tomllib.load(f)["envs"]
    out = {}
    for name, exe in raw.items():
        p = Path(os.path.expandvars(os.path.expanduser(exe)))
        out[name] = str(p if p.is_absolute() or "/" not in exe else ROOT / p)
    return out
