"""Repo paths, the stage table and its declared outputs."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STAGES_DIR = ROOT / "stages"
WORK_ROOT = ROOT / "work"
EVAL_DIR = ROOT / "eval"


def models_dir() -> Path:
    """Model weights live outside the repo: $VM_MODELS, default ~/vm-models."""
    return Path(os.environ.get("VM_MODELS", "~/vm-models")).expanduser()


def model_env() -> dict[str, str]:
    """Cache variables every stage subprocess gets (same as setup/common.sh)."""
    m = models_dir()
    return {"VM_MODELS": str(m), "HF_HOME": str(m / "hf"), "TORCH_HOME": str(m / "torch")}


@dataclass(frozen=True)
class Stage:
    id: str          # "s03"
    name: str        # "align"
    env: str         # key in envs.toml
    outputs: tuple[str, ...]  # files in the work folder; "{title}" is resolved from 00_meta.json

    @property
    def script(self) -> Path:
        return STAGES_DIR / f"{self.id}_{self.name}.py"


# Execution order: s05 (pitch) runs before s04 (notes), see CLAUDE.md "Stage contract".
STAGES: tuple[Stage, ...] = (
    Stage("s00", "ingest", "misc", ("00_meta.json", "00_mix.wav")),
    Stage("s01", "separate", "sep", ("01_vocals.wav", "01_instrumental.wav",
                                     "01_lead.wav", "01_backing.wav", "01_lead_dry.wav")),
    Stage("s02", "lyrics", "asr", ("02_lyrics.json",)),
    Stage("s03", "align", "asr", ("03_words.json", "03_alignment.TextGrid")),
    Stage("s05", "pitch", "misc", ("05_f0.npz",)),
    Stage("s04", "notes", "notes", ("04_notes.json",)),
    Stage("s06", "beats", "misc", ("06_beats.json",)),
    Stage("s07", "chart", "misc", ("07_chart.json",)),
    Stage("s08", "write", "misc", ("{artist} - {title}.txt", "report.json")),
)
STAGE_IDS = tuple(s.id for s in STAGES)
BY_ID = {s.id: s for s in STAGES}


def stage_range(spec: str) -> list[Stage]:
    """'s03-s08' -> stages from s03 to s08 in execution order; 's04' -> [s04]."""
    if "-" in spec:
        a, b = spec.split("-", 1)
        i, j = STAGE_IDS.index(a), STAGE_IDS.index(b)
        if i > j:
            raise ValueError(f"empty stage range {spec}")
        return list(STAGES[i:j + 1])
    return [BY_ID[spec]]


def safe_filename(s: str) -> str:
    bad = '<>:"/\\|?*'
    return "".join("_" if c in bad or ord(c) < 32 else c for c in s).strip(" .") or "untitled"


def resolve_outputs(stage: Stage, work: Path, meta: dict | None = None) -> list[Path]:
    out = []
    for name in stage.outputs:
        if "{" in name:
            if meta is None:
                from vm.jsonio import read_json
                meta_path = work / "00_meta.json"
                meta = read_json(meta_path) if meta_path.exists() else {}
            name = name.format(artist=safe_filename(meta.get("artist", "Unknown")),
                               title=safe_filename(meta.get("title", "Unknown")))
        out.append(work / name)
    return out


def file_key(path: Path) -> str:
    """Hash of the input file bytes: maps an input file to its work folder via work/index.json."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()[:16]


def work_for_audio(audio: Path, work_root: Path = WORK_ROOT) -> Path | None:
    index = Path(work_root) / "index.json"
    if not index.exists():
        return None
    song_id = json.loads(index.read_text(encoding="utf-8")).get(file_key(audio))
    return Path(work_root) / song_id if song_id else None
