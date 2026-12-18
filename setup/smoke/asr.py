"""Smoke test, env asr: Qwen3-ASR-1.7B on the smoke Lead, Qwen3-ForcedAligner-0.6B on the smoke Dry lead.

Run by setup/asr.sh with envs/asr/bin/python. Model-level (stages are still stubs, phase 1):
- Qwen3-ASR-1.7B (bf16, torch SDPA, no flash-attn) transcribes work/_smoke/01_lead.wav. The text must
  be non-empty and the detected language must be config.toml [eval] fixture_language.
  -> work/_smoke/02_asr.json (smoke-only; the s02 output stays 02_lyrics.json).
- Qwen3-ForcedAligner-0.6B (bf16, SDPA) aligns that text to work/_smoke/01_lead_dry.wav: the Dry lead
  gives far fewer zero-length Words than the Lead (docs/forced-aligner-zero-length.md).
  Zero-length Words get a span from asr_checks.spread_collapsed: PROVISIONAL, NOT A FINAL SOLUTION
  (GitHub issue #11). Every Word must then have start < end inside the clip, in order.
  -> work/_smoke/03_words.json + 03_words.meta.json: the Words the hfa and notes smoke tests read.
Weights come from $VM_MODELS/hf/Qwen/<repo> (setup/PINS.md "Downloads", verified by
setup/download_models.sh). Peak VRAM + runtime per model go to setup/VRAM.md.
Exit 1 on any failure; a missing Lead or Dry lead fails with "run setup/sep.sh first".
"""
from __future__ import annotations

import gc
import json
import sys
import tomllib
from datetime import date
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # vm.*

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner  # noqa: E402

import asr_checks as ac  # noqa: E402  (setup/smoke/asr_checks.py)
from peak import Peak  # noqa: E402  (setup/smoke/peak.py)
from vm.models import read_pins  # noqa: E402
from vm.paths import models_dir  # noqa: E402
from vm.smoke import SMOKE_DIR, VRAM_DOC, fixture, record_vram, require_input  # noqa: E402

ASR_REPO = "Qwen/Qwen3-ASR-1.7B"
ALIGNER_REPO = "Qwen/Qwen3-ForcedAligner-0.6B"
LEAD = SMOKE_DIR / "01_lead.wav"
LEAD_DRY = SMOKE_DIR / "01_lead_dry.wav"
ASR_JSON = SMOKE_DIR / "02_asr.json"
WORDS_JSON = SMOKE_DIR / "03_words.json"
WORDS_META = SMOKE_DIR / "03_words.meta.json"
LOAD_KW = {"dtype": torch.bfloat16, "device_map": "cuda:0", "attn_implementation": "sdpa"}


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    raise SystemExit(1)


def model_pin(repo: str) -> dict:
    """Local dir, revision and weight SHA-256s of a pinned HF repo (setup/PINS.md "Downloads")."""
    pins = [p for p in read_pins(ROOT / "setup" / "PINS.md") if p.repo == repo]
    if not pins:
        fail(f"{repo} has no rows in the Downloads table of setup/PINS.md")
    local = models_dir() / "hf" / repo
    missing = [p.target for p in pins if not (models_dir() / p.target).is_file()]
    if missing:
        fail(f"{', '.join(missing)} missing under {models_dir()}: run setup/download_models.sh")
    return {"model": repo, "revision": pins[0].revision, "path": str(local),
            "checkpoint_sha256": {p.file: p.sha256 for p in pins if p.file.endswith(".safetensors")}}


def release() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def read_mono(path: Path) -> tuple[np.ndarray, int]:
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return np.ascontiguousarray(y.mean(1)), sr


def vram_row(name: str, pk: Peak, audio_s: float) -> None:
    print(f"  {name}: torch peak {pk.torch_mib} MiB, nvidia-smi peak {pk.smi_mib} MiB, {pk.runtime_s} s")
    record_vram(VRAM_DOC, {"env": "asr", "model": name, "torch_peak_mib": pk.torch_mib,
                           "smi_peak_mib": pk.smi_mib, "runtime_s": pk.runtime_s,
                           "audio_s": round(audio_s, 1), "date": date.today().isoformat()})


def main() -> int:
    fixture()
    lead = require_input(LEAD, "sep")
    dry = require_input(LEAD_DRY, "sep")
    with open(ROOT / "config.toml", "rb") as f:
        cfg = tomllib.load(f)
    language_expected = cfg["eval"]["fixture_language"]
    min_s = float(cfg["s03"]["min_word_ms"]) / 1000.0
    if not torch.cuda.is_available():
        fail("PyTorch cannot see the GPU")
    asr_pin, aligner_pin = model_pin(ASR_REPO), model_pin(ALIGNER_REPO)

    # ASR on the Lead
    mono, sr = read_mono(lead)
    duration_s = len(mono) / sr
    with Peak() as pk:
        asr = Qwen3ASRModel.from_pretrained(asr_pin["path"], **LOAD_KW)
        try:
            with torch.inference_mode():
                result = asr.transcribe((mono, sr))[0]
        finally:
            del asr
            release()
    vram_row("Qwen3-ASR-1.7B", pk, duration_s)
    asr_runtime = pk.runtime_s
    text, language = result.text.strip(), result.language
    print(f"ASR ({language}): {text!r}")
    problems = ac.transcript_problems(text, language, expected_language=language_expected)
    if problems:
        fail("Qwen3-ASR: " + "; ".join(problems))
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    ASR_JSON.write_text(json.dumps({
        "input": LEAD.name, **asr_pin, "qwen_asr": version("qwen-asr"), "dtype": "bfloat16",
        "attn_implementation": "sdpa", "language": language, "text": text,
        "runtime_s": asr_runtime, "date": date.today().isoformat()}, indent=2, ensure_ascii=False) + "\n")

    # Forced alignment of that text on the Dry lead
    mono, sr = read_mono(dry)
    dry_duration_s = len(mono) / sr
    with Peak() as pk:
        aligner = Qwen3ForcedAligner.from_pretrained(aligner_pin["path"], **LOAD_KW)
        try:
            with torch.inference_mode():
                items = aligner.align((mono, sr), text, language)[0].items
        finally:
            del aligner
            release()
    vram_row("Qwen3-ForcedAligner-0.6B", pk, dry_duration_s)
    # times after qwen-asr's own fix_timestamp (not the raw model classes)
    aligned = [{"text": it.text, "start": float(it.start_time), "end": float(it.end_time)} for it in items]
    collapsed = sum(x["end"] <= x["start"] for x in aligned)
    # PROVISIONAL, NOT A FINAL SOLUTION (issue #11): give zero-length Words a span.
    words, respanned = ac.spread_collapsed(aligned, min_s=min_s, duration_s=dry_duration_s)
    print(f"Aligner: {len(words)} Words, {collapsed} zero-length; {respanned} Words respanned "
          f"(provisional, issue #11)")
    problems = ac.word_problems(words, dry_duration_s)
    if problems:
        fail("Qwen3-ForcedAligner: " + "; ".join(problems))

    WORDS_JSON.write_text(json.dumps({"words": [
        {"text": x["text"], "start": round(x["start"], 3), "end": round(x["end"], 3),
         "confidence": None, "respanned": x != a,
         "fix_timestamp_start": a["start"], "fix_timestamp_end": a["end"]}
        for x, a in zip(words, aligned)]}, indent=2, ensure_ascii=False) + "\n")
    WORDS_META.write_text(json.dumps({
        "input": LEAD_DRY.name, "text_from": ASR_JSON.name, "output": WORDS_JSON.name,
        **aligner_pin, "qwen_asr": version("qwen-asr"), "dtype": "bfloat16",
        "attn_implementation": "sdpa", "language": language,
        "respan": {"method": "setup/smoke/asr_checks.py spread_collapsed",
                   "status": "provisional, not a final solution (issue #11)",
                   "min_word_ms": cfg["s03"]["min_word_ms"], "zero_length_words": collapsed,
                   "respanned_words": respanned,
                   "fix_timestamp_start/end": "times after qwen-asr's fix_timestamp, before the respan"},
        "runtime_s": pk.runtime_s, "date": date.today().isoformat()}, indent=2) + "\n")

    print(f"OK: asr smoke test passed (Qwen3-ASR -> {ASR_JSON.name}; ForcedAligner -> {WORDS_JSON.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
