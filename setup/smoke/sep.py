"""Smoke test, env sep: HyperACE v2 vocals on eval/fixtures/short.wav -> a Vocal stem in work/_smoke/.

Run by setup/sep.sh with envs/sep/bin/python. Model-level (stages are still stubs, phase 1):
load the checkpoint on CUDA, separate, check the stem has the input's length and sample rate and
is not silent, and record peak VRAM + runtime in setup/VRAM.md. Exit 1 on any failure.
"""
from __future__ import annotations

import gc
import sys
import tomllib
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MSST = ROOT / "third_party" / "msst"
sys.path[:0] = [str(ROOT), str(MSST)]  # vm.* and MSST's top-level models/, utils/

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from vm.paths import models_dir  # noqa: E402
from peak import Peak  # noqa: E402  (setup/smoke/peak.py)
from vm.smoke import SMOKE_DIR, VRAM_DOC, fixture, record_vram  # noqa: E402

MODEL_TYPE = "bs_roformer_hyperace"   # added to MSST by setup/patches/msst-hyperace.patch
MODEL_NAME = "HyperACE v2 vocals"
MODEL_DIR = models_dir() / "sep" / "hyperace_v2_voc"
CKPT = MODEL_DIR / "bs_roformer_voc_hyperacev2.ckpt"
CONFIG = MODEL_DIR / "config.yaml"
OUT = SMOKE_DIR / "01_vocals_hyperace_v2_voc.wav"
MIN_RMS = 1e-4   # -80 dBFS: below this the stem counts as silent


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    raise SystemExit(1)


def separate(audio: np.ndarray, overlap: int) -> np.ndarray:
    """(channels, samples) at the model rate -> vocal stem, same shape."""
    from utils.model_utils import demix
    from utils.settings import get_model_from_config

    model, config = get_model_from_config(MODEL_TYPE, str(CONFIG))
    model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
    model = model.to("cuda").eval()
    config.inference.num_overlap = overlap
    try:
        stems = demix(config, model, audio, torch.device("cuda"), MODEL_TYPE, pbar=False)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return stems["vocals"]


def main() -> int:
    clip = fixture()
    for p in (CKPT, CONFIG):
        if not p.is_file():
            fail(f"{p} is missing: run setup/download_models.sh")
    if not torch.cuda.is_available():
        fail("PyTorch cannot see the GPU")
    with open(ROOT / "config.toml", "rb") as f:
        overlap = int(tomllib.load(f)["s01"]["overlap"])

    from utils.settings import load_config
    model_sr = int(load_config(MODEL_TYPE, str(CONFIG)).audio.sample_rate)
    info = sf.info(str(clip))
    mix, _ = librosa.load(str(clip), sr=model_sr, mono=False)
    if mix.ndim == 1:
        mix = np.stack([mix, mix])

    with Peak() as pk:
        vocals = separate(mix, overlap)

    if vocals.shape != mix.shape:
        fail(f"demix returned shape {vocals.shape}, expected the mix shape {mix.shape}")
    if info.samplerate != model_sr:
        vocals = librosa.resample(vocals, orig_sr=model_sr, target_sr=info.samplerate)
        if abs(vocals.shape[-1] - info.frames) > 2:   # resampling rounding only
            fail(f"resampled stem has {vocals.shape[-1]} frames, input {info.frames}")
        vocals = librosa.util.fix_length(vocals, size=info.frames, axis=-1)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    sf.write(str(OUT), vocals.T.astype(np.float32), info.samplerate, subtype="FLOAT")

    back = sf.info(str(OUT))
    stem, _ = sf.read(str(OUT), dtype="float32")
    rms = float(np.sqrt(np.mean(stem ** 2)))
    print(f"{OUT.name}: {back.frames} frames @ {back.samplerate} Hz (input {info.frames} @ "
          f"{info.samplerate}), rms {rms:.4f}; torch peak {pk.torch_mib} MiB, nvidia-smi peak "
          f"{pk.smi_mib} MiB, {pk.runtime_s} s")
    if (back.frames, back.samplerate) != (info.frames, info.samplerate):
        fail("Vocal stem length or sample rate differs from the input")
    if not np.isfinite(stem).all():
        fail("Vocal stem contains NaN/inf")
    if rms < MIN_RMS:
        fail(f"Vocal stem is silent (rms {rms:.2e})")

    record_vram(VRAM_DOC, {"env": "sep", "model": MODEL_NAME, "torch_peak_mib": pk.torch_mib,
                           "smi_peak_mib": pk.smi_mib, "runtime_s": pk.runtime_s,
                           "audio_s": round(info.frames / info.samplerate, 1),
                           "date": date.today().isoformat()})
    print(f"OK: sep smoke test passed ({MODEL_NAME})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
