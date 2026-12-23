"""Full-song separation runner for dev References (#19), env sep: stems for the word harness.

    envs/sep/bin/python eval/separate_refs.py <ref id>... [--force]

For each Reference id: decode eval/refs/<id>/audio.* to work/_dev/<id>/00_mix.wav (44.1 kHz stereo
float32, as s00 will), then run the s01 separation chain (setup/smoke/sep_chain.py: vocal ensemble,
karaoke split, dereverb) into work/_dev/<id>/. A song whose outputs all exist is skipped unless
--force. Song by song: one model is loaded at a time either way, so the VRAM peak is the same as
model by model, and MSST's demix already runs long songs in chunks.

Per song, 01_separate.json records peak VRAM and runtime per model. At the end one summary row per
model ("<model> (full songs, #19)": peak maxima, summed runtime and audio over every song in
work/_dev with a 01_separate.json) goes
to setup/VRAM.md, and the Lead energy share of every given song is printed, flagged below
config.toml [s01] lead_energy_warn (flagged, not dropped). Exit 1 if any song failed.

Pure helpers (missing_outputs, summarize, lead_flag) import without torch (tests/test_separate_refs.py).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "eval" / "refs"
DEV_DIR = ROOT / "work" / "_dev"
MIX = "00_mix.wav"
SIDECAR = "01_separate.json"
SAMPLE_RATE = 44100


def missing_outputs(out_dir: Path, names: list[str]) -> list[str]:
    """The names that are not files in out_dir."""
    return [n for n in names if not (Path(out_dir) / n).is_file()]


def summarize(songs: list[list[dict]]) -> list[dict]:
    """Per-song model runs -> one row per model (first-seen order): peak maxima, summed runtime/audio."""
    rows: dict[str, dict] = {}
    for runs in songs:
        for r in runs:
            row = rows.setdefault(r["model"], {"model": r["model"], "torch_peak_mib": 0,
                                               "smi_peak_mib": 0, "runtime_s": 0.0,
                                               "audio_s": 0.0, "songs": 0})
            row["torch_peak_mib"] = max(row["torch_peak_mib"], r["torch_peak_mib"])
            row["smi_peak_mib"] = max(row["smi_peak_mib"], r["smi_peak_mib"])
            row["runtime_s"] = round(row["runtime_s"] + r["runtime_s"], 1)
            row["audio_s"] = round(row["audio_s"] + r["audio_s"], 1)
            row["songs"] += 1
    return list(rows.values())


def lead_flag(share: float | None, warn: float) -> str:
    """Flag for the Lead energy share table: s01 warns below lead_energy_warn."""
    if share is None:
        return "no 01_karaoke.json"
    return "below lead_energy_warn" if share < warn else ""


def audio_of(ref_id: str) -> Path:
    found = sorted((REFS / ref_id).glob("audio.*"))
    if not found:
        raise FileNotFoundError(f"no eval/refs/{ref_id}/audio.*")
    return found[0]


def decode(src: Path, dst: Path) -> None:
    """src -> 44.1 kHz stereo float32 WAV (FFmpeg), as s00 decodes 00_mix.wav."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part.wav")
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
                    "-vn", "-ac", "2", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_f32le", str(tmp)],
                   check=True)
    tmp.replace(dst)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("refs", nargs="+", help="Reference ids (folders in eval/refs/)")
    ap.add_argument("--force", action="store_true", help="re-decode and re-separate existing songs")
    args = ap.parse_args(argv)

    sys.path.insert(0, str(ROOT / "setup" / "smoke"))
    from sep_chain import DEREVERB, KARAOKE, KARAOKE_JSON, SepError, output_names, run_chain, vocal_models
    from vm.config import load_config
    from vm.models import sha256
    from vm.smoke import VRAM_DOC, record_vram

    s01 = load_config()["s01"]   # config.toml, or $VM_CONFIG (eval/refresh.py --config)
    models = vocal_models(s01["vocal_models"])
    overlap = int(s01["overlap"])
    names = [MIX, *output_names(models), SIDECAR]
    hashes: dict[str, str] = {}   # what eval/refresh.py compares against setup/PINS.md (once per call)

    failed: list[str] = []
    for ref_id in args.refs:
        out = DEV_DIR / ref_id
        if not args.force and not missing_outputs(out, names):
            print(f"== {ref_id}: outputs exist, skipped (--force to redo)")
            continue
        print(f"== {ref_id}")
        try:
            src = audio_of(ref_id)
            if args.force or not (out / MIX).is_file():
                decode(src, out / MIX)
            runs = run_chain(out / MIX, out, models, overlap)
            hashes = hashes or {m.key: sha256(m.ckpt) for m in (*models, KARAOKE, DEREVERB)}
        except (SepError, FileNotFoundError, subprocess.CalledProcessError) as e:
            print(f"FAIL {ref_id}: {e}", file=sys.stderr)
            failed.append(ref_id)
            continue
        (out / SIDECAR).write_text(json.dumps({
            "ref": ref_id, "source": str(src.relative_to(ROOT)), "mix": MIX,
            "vocal_models": [m.key for m in models], "overlap": overlap, "checkpoint_sha256": hashes,
            "runs": [r.__dict__ for r in runs], "date": date.today().isoformat()}, indent=2) + "\n")

    # summary over every separated song, not only the ids of this call (a subset must not shrink it)
    songs = [json.loads(p.read_text())["runs"] for p in sorted(DEV_DIR.glob(f"*/{SIDECAR}"))]
    for row in summarize(songs):
        record_vram(VRAM_DOC, {"env": "sep", "model": f"{row['model']} (full songs, #19)",
                               "torch_peak_mib": row["torch_peak_mib"],
                               "smi_peak_mib": row["smi_peak_mib"], "runtime_s": row["runtime_s"],
                               "audio_s": row["audio_s"], "date": date.today().isoformat()})

    warn = float(s01["lead_energy_warn"])
    print(f"\n| Reference | Lead energy share | flag (lead_energy_warn {warn}) |\n| --- | --- | --- |")
    for ref_id in args.refs:
        k = DEV_DIR / ref_id / KARAOKE_JSON
        share = json.loads(k.read_text())["lead_energy_share"] if k.is_file() else None
        print(f"| {ref_id} | {'–' if share is None else f'{share:.3f}'} | {lead_flag(share, warn)} |")
    if failed:
        print(f"FAILED: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
