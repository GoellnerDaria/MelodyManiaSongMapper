"""Smoke test, env misc: RMVPE + PESTO on the smoke Dry lead, Beat This! on the smoke mix.

Run by setup/misc.sh with envs/misc/bin/python. Model-level (stages are still stubs, phase 1):
- RMVPE ONNX (Scicom-intl/rmvpe-onnx) under onnxruntime-gpu on the CUDA execution provider (fails if
  the session would run on CPU) and PESTO (pesto-pitch, mir-1k_g7) on work/_smoke/01_lead_dry.wav at
  the config.toml [s05] hop. Each track must have frames at that hop over the whole clip and enough
  voiced frames in a singing range (misc_checks.f0_problems). Both go to work/_smoke/05_f0.npz.
- Beat This! final0 (dbn=False) on eval/fixtures/short.wav: Pulse times must increase and there must
  be at least one Downbeat; the Tempo of the least-squares Pulse fit is printed. -> 06_pulses.json.
Peak VRAM + runtime per model go to setup/VRAM.md (RMVPE: only the nvidia-smi peak means anything,
torch cannot see onnxruntime's memory). Checkpoint hashes + results: 05_f0.meta.json, 06_pulses.json.
Exit 1 on any failure; a missing Dry lead fails with "run setup/sep.sh first".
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
import onnxruntime as ort  # noqa: E402
import soundfile as sf  # noqa: E402
import soxr  # noqa: E402
import pesto  # noqa: E402
import torch  # noqa: E402

import misc_checks as mc  # noqa: E402  (setup/smoke/misc_checks.py)
from peak import Peak  # noqa: E402  (setup/smoke/peak.py)
from vm.models import sha256  # noqa: E402
from vm.paths import models_dir  # noqa: E402
from vm.smoke import SMOKE_DIR, VRAM_DOC, fixture, record_vram, require_input  # noqa: E402

RMVPE_ONNX = models_dir() / "rmvpe" / "rmvpe.onnx"
RMVPE_SR = 16000
PESTO_MODEL = "mir-1k_g7"
BEAT_CHECKPOINT = "final0"
# fetched by beat-this from an unversioned URL, so the hash is the pin (setup/PINS.md "Other checkpoints")
BEAT_SHA256 = "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331"
LEAD_DRY = SMOKE_DIR / "01_lead_dry.wav"
F0_NPZ = SMOKE_DIR / "05_f0.npz"
F0_META = SMOKE_DIR / "05_f0.meta.json"
PULSES_JSON = SMOKE_DIR / "06_pulses.json"


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    raise SystemExit(1)


def vram_row(name: str, pk: Peak, audio_s: float) -> None:
    print(f"  {name}: torch peak {pk.torch_mib} MiB, nvidia-smi peak {pk.smi_mib} MiB, {pk.runtime_s} s")
    record_vram(VRAM_DOC, {"env": "misc", "model": name, "torch_peak_mib": pk.torch_mib,
                           "smi_peak_mib": pk.smi_mib, "runtime_s": pk.runtime_s,
                           "audio_s": round(audio_s, 1), "date": date.today().isoformat()})


def run_rmvpe(mono: np.ndarray, sr: int, threshold: float):
    """Mono audio -> (f0, voiced, confidence) per 10 ms frame, frame i at i * 10 ms."""
    ort.preload_dlls()   # CUDA 12 / cuDNN 9 from torch's nvidia-*-cu12 wheels
    audio = soxr.resample(mono, sr, RMVPE_SR).astype(np.float32)
    sess = ort.InferenceSession(str(RMVPE_ONNX), providers=["CUDAExecutionProvider"])
    try:
        if sess.get_providers()[0] != "CUDAExecutionProvider":
            fail(f"RMVPE session runs on {sess.get_providers()}, not CUDAExecutionProvider "
                 f"(onnxruntime available: {ort.get_available_providers()})")
        salience = sess.run(None, {"audio": audio[None]})[0][0]
    finally:
        del sess
        gc.collect()
    return mc.rmvpe_f0(salience, threshold)


def run_pesto(mono: np.ndarray, sr: int, hop_ms: float, threshold: float):
    """Mono audio -> (times s, f0 Hz with 0 where unvoiced, voiced, confidence)."""
    try:
        ts, f0, conf, _ = pesto.predict(torch.from_numpy(mono).cuda(), sr, step_size=hop_ms,
                                        model_name=PESTO_MODEL)
        ts, f0, conf = (x.float().cpu().numpy().astype(np.float64) for x in (ts, f0, conf))
    finally:
        gc.collect()
        torch.cuda.empty_cache()
    voiced = conf > threshold
    return ts / 1000.0, np.where(voiced, f0, 0.0), voiced, conf


def run_beat_this(audio: np.ndarray, sr: int):
    from beat_this.inference import Audio2Beats
    model = Audio2Beats(checkpoint_path=BEAT_CHECKPOINT, device="cuda", dbn=False)
    try:
        pulses, downbeats = model(audio, sr)
        ckpt = beat_checkpoint()
        if sha256(ckpt) != BEAT_SHA256:
            fail(f"{ckpt}: SHA-256 {sha256(ckpt)} is not the pinned {BEAT_SHA256} (setup/PINS.md); "
                 f"the unversioned download changed")
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return np.asarray(pulses, dtype=np.float64), np.asarray(downbeats, dtype=np.float64)


def beat_checkpoint() -> Path:
    """Where beat-this's torch.hub download puts the checkpoint (under $TORCH_HOME)."""
    return Path(torch.hub.get_dir()) / "checkpoints" / f"beat_this-{BEAT_CHECKPOINT}.ckpt"


def check_track(name: str, times, f0, voiced, duration_s: float, hop_s: float) -> None:
    problems = mc.f0_problems(times, f0, voiced, duration_s, hop_s)
    sung = f0[voiced]
    print(f"{name}: {len(times)} frames, {voiced.mean():.1%} voiced, "
          f"median voiced f0 {np.median(sung) if len(sung) else 0:.1f} Hz")
    if problems:
        fail(f"{name}: " + "; ".join(problems))


def main() -> int:
    clip = fixture()
    dry = require_input(LEAD_DRY, "sep")
    with open(ROOT / "config.toml", "rb") as f:
        cfg = tomllib.load(f)
    s05, s06 = cfg["s05"], cfg["s06"]
    hop_ms = float(s05["hop_ms"])
    hop_s = hop_ms / 1000.0
    rmvpe_voicing, pesto_voicing = float(s05["rmvpe_voicing"]), float(s05["pesto_voicing"])
    if s06["beat_checkpoint"] != BEAT_CHECKPOINT or s06["dbn"]:
        fail(f"config.toml [s06] asks for {s06['beat_checkpoint']} dbn={s06['dbn']}; the smoke test "
             f"covers {BEAT_CHECKPOINT} dbn=false")
    if hop_ms != 10:
        fail(f"config.toml [s05] hop_ms is {hop_ms}; RMVPE's frame hop is fixed at 10 ms")
    if not RMVPE_ONNX.is_file():
        fail(f"{RMVPE_ONNX} is missing: run setup/download_models.sh")
    if not torch.cuda.is_available():
        fail("PyTorch cannot see the GPU")

    y, sr = sf.read(str(dry), dtype="float32", always_2d=True)
    mono = np.ascontiguousarray(y.mean(1))
    duration_s = len(mono) / sr

    # RMVPE: frame i at i * hop
    with Peak() as pk:
        f0_r, voiced_r, conf_r = run_rmvpe(mono, sr, rmvpe_voicing)
    vram_row("RMVPE (onnxruntime CUDA)", pk, duration_s)
    rmvpe_runtime = pk.runtime_s
    # RMVPE gives no timestamps (frame i is at i * 10 ms by construction), so for it the hop check
    # holds trivially and the real check is the frame count covering the clip.
    t_r = np.arange(len(f0_r)) * hop_s
    check_track("RMVPE", t_r, f0_r, voiced_r, duration_s, hop_s)

    with Peak() as pk:
        t_p, f0_p, voiced_p, conf_p = run_pesto(mono, sr, hop_ms, pesto_voicing)
    vram_row("PESTO", pk, duration_s)
    pesto_runtime = pk.runtime_s
    check_track("PESTO", t_p, f0_p, voiced_p, duration_s, hop_s)

    ag = mc.agreement(f0_r, voiced_r, f0_p, voiced_p, float(s05["agree_cents"]))
    print(f"RMVPE/PESTO: voicing agrees on {ag.voicing_share:.1%} of frames; "
          f"{ag.within_cents_share:.1%} of frames voiced in both are within {s05['agree_cents']} cents")

    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(F0_NPZ, rmvpe_time=t_r, rmvpe_f0=f0_r, rmvpe_confidence=conf_r,
             pesto_time=t_p, pesto_f0=f0_p, pesto_confidence=conf_p)
    pesto_ckpt = Path(pesto.__file__).parent / "weights" / f"{PESTO_MODEL}.ckpt"
    F0_META.write_text(json.dumps({
        "input": LEAD_DRY.name, "output": F0_NPZ.name, "hop_ms": hop_ms,
        "rmvpe": {"model": "Scicom-intl/rmvpe-onnx", "checkpoint": RMVPE_ONNX.name,
                  "checkpoint_sha256": sha256(RMVPE_ONNX), "onnxruntime": ort.__version__,
                  "provider": "CUDAExecutionProvider", "voicing": rmvpe_voicing,
                  "voiced_share": round(float(voiced_r.mean()), 4), "runtime_s": rmvpe_runtime},
        "pesto": {"model": f"pesto-pitch {version('pesto-pitch')}",
                  "checkpoint": pesto_ckpt.name, "checkpoint_sha256": sha256(pesto_ckpt),
                  "voicing": pesto_voicing,
                  "voiced_share": round(float(voiced_p.mean()), 4), "runtime_s": pesto_runtime},
        "voicing_agreement": round(ag.voicing_share, 4),
        "within_agree_cents_share": round(ag.within_cents_share, 4),
        "date": date.today().isoformat()}, indent=2) + "\n")

    # Beat This! on the mix
    mix, mix_sr = sf.read(str(clip), dtype="float64")
    with Peak() as pk:
        pulses, downbeats = run_beat_this(mix, mix_sr)
    vram_row("Beat This! final0", pk, len(mix) / mix_sr)
    problems = mc.pulse_problems(pulses, downbeats)
    if problems:
        fail("Beat This!: " + "; ".join(problems))
    tempo, residual_ms = mc.pulse_tempo(pulses)
    print(f"Beat This!: {len(pulses)} pulses, {len(downbeats)} downbeats; "
          f"Tempo {tempo:.2f} BPM (fit residual {residual_ms:.1f} ms)")
    PULSES_JSON.write_text(json.dumps({
        "input": clip.name, "model": "Beat This!", "checkpoint": beat_checkpoint().name,
        "checkpoint_sha256": BEAT_SHA256, "dbn": False,
        "pulses": [round(float(t), 3) for t in pulses],
        "downbeats": [round(float(t), 3) for t in downbeats],
        "tempo_bpm": round(tempo, 3), "residual_ms": round(residual_ms, 2),
        "runtime_s": pk.runtime_s, "date": date.today().isoformat()}, indent=2) + "\n")

    print(f"OK: misc smoke test passed (RMVPE + PESTO -> {F0_NPZ.name}; Beat This! -> {PULSES_JSON.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
