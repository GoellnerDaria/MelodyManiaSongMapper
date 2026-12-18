"""Smoke test, env sep: vocal ensemble on eval/fixtures/short.wav -> a Vocal stem in work/_smoke/.

Run by setup/sep.sh with envs/sep/bin/python. Model-level (stages are still stubs, phase 1): for
each vocal model (HyperACE v2 vocals, becruily deux) load the checkpoint on CUDA, separate, check
the stem has the input's length and sample rate and is not silent, keep it as
01_vocals_<model>.wav and record peak VRAM + runtime in setup/VRAM.md. Then average the vocal
waveforms into 01_vocals.wav (the ensemble Vocal stem) and check that too. Exit 1 on any failure.
"""
from __future__ import annotations

import gc
import sys
import tomllib
from dataclasses import dataclass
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
from vocal_ensemble import average_stems  # noqa: E402  (setup/smoke/vocal_ensemble.py; MSST has its own ensemble.py)
from peak import Peak  # noqa: E402  (setup/smoke/peak.py)
from vm.smoke import SMOKE_DIR, VRAM_DOC, fixture, record_vram  # noqa: E402



@dataclass(frozen=True)
class VocalModel:
    key: str          # id in config.toml [s01] vocal_models and in the output file name
    name: str         # row name in setup/VRAM.md
    model_type: str   # MSST get_model_from_config type
    ckpt: Path
    config: Path
    stem: str         # demix output key of the vocal stem (the config's training.instruments)

    @property
    def out(self) -> Path:
        return SMOKE_DIR / f"01_vocals_{self.key}.wav"


_SEP = models_dir() / "sep"
MODELS = {m.key: m for m in (
    # bs_roformer_hyperace is added to MSST by setup/patches/msst-hyperace.patch
    VocalModel("hyperace_v2_voc", "HyperACE v2 vocals", "bs_roformer_hyperace",
               _SEP / "hyperace_v2_voc" / "bs_roformer_voc_hyperacev2.ckpt",
               _SEP / "hyperace_v2_voc" / "config.yaml", "vocals"),
    # config.yaml, not config_deux_becruily.yaml: same network, inference only (setup/PINS.md)
    VocalModel("becruily_deux", "becruily deux", "mel_band_roformer",
               _SEP / "becruily_deux" / "becruily_deux.ckpt",
               _SEP / "becruily_deux" / "config.yaml", "Vocals"),
)}
OUT = SMOKE_DIR / "01_vocals.wav"   # the ensemble Vocal stem
MIN_RMS = 1e-4   # -80 dBFS: below this the stem counts as silent


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    raise SystemExit(1)


def separate(m: VocalModel, audio: np.ndarray, overlap: int) -> np.ndarray:
    """(channels, samples) at the model rate -> vocal stem, same shape."""
    from utils.model_utils import demix
    from utils.settings import get_model_from_config

    model, config = get_model_from_config(m.model_type, str(m.config))
    model.load_state_dict(torch.load(m.ckpt, map_location="cpu", weights_only=True))
    model = model.to("cuda").eval()
    config.inference.num_overlap = overlap
    try:
        stems = demix(config, model, audio, torch.device("cuda"), m.model_type, pbar=False)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    if m.stem not in stems:
        fail(f"{m.name}: demix gave stems {sorted(stems)}, expected {m.stem!r}")
    return stems[m.stem]


def to_input_rate(stem: np.ndarray, model_sr: int, info) -> np.ndarray:
    """Resample a stem from the model rate back to the input's rate and exact length."""
    if info.samplerate == model_sr:
        return stem
    stem = librosa.resample(stem, orig_sr=model_sr, target_sr=info.samplerate)
    if abs(stem.shape[-1] - info.frames) > 2:   # resampling rounding only
        fail(f"resampled stem has {stem.shape[-1]} frames, input {info.frames}")
    return librosa.util.fix_length(stem, size=info.frames, axis=-1)


def write_checked(path: Path, stem: np.ndarray, info) -> None:
    """Write (channels, samples) as float WAV, read it back, check length/rate/finite/not silent."""
    sf.write(str(path), stem.T.astype(np.float32), info.samplerate, subtype="FLOAT")
    back = sf.info(str(path))
    data, _ = sf.read(str(path), dtype="float32")
    rms = float(np.sqrt(np.mean(data ** 2)))
    print(f"{path.name}: {back.frames} frames @ {back.samplerate} Hz (input {info.frames} @ "
          f"{info.samplerate}), rms {rms:.4f}")
    if (back.frames, back.samplerate) != (info.frames, info.samplerate):
        fail(f"{path.name}: length or sample rate differs from the input")
    if not np.isfinite(data).all():
        fail(f"{path.name}: contains NaN/inf")
    if rms < MIN_RMS:
        fail(f"{path.name}: silent (rms {rms:.2e})")


def main() -> int:
    clip = fixture()
    with open(ROOT / "config.toml", "rb") as f:
        s01 = tomllib.load(f)["s01"]
    overlap = int(s01["overlap"])
    unknown = [k for k in s01["vocal_models"] if k not in MODELS]
    if unknown:
        fail(f"config.toml [s01] vocal_models names unknown models {unknown}; known: {sorted(MODELS)}")
    models = [MODELS[k] for k in s01["vocal_models"]]
    for m in models:
        for p in (m.ckpt, m.config):
            if not p.is_file():
                fail(f"{p} is missing: run setup/download_models.sh")
    if not torch.cuda.is_available():
        fail("PyTorch cannot see the GPU")

    from utils.settings import load_config
    info = sf.info(str(clip))
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    vocal_stems = []
    for m in models:
        model_sr = int(load_config(m.model_type, str(m.config)).audio.sample_rate)
        mix, _ = librosa.load(str(clip), sr=model_sr, mono=False)
        if mix.ndim == 1:
            mix = np.stack([mix, mix])
        with Peak() as pk:
            stem = separate(m, mix, overlap)
        if stem.shape != mix.shape:
            fail(f"{m.name}: demix returned shape {stem.shape}, expected the mix shape {mix.shape}")
        stem = to_input_rate(stem, model_sr, info)
        write_checked(m.out, stem, info)
        print(f"  {m.name}: torch peak {pk.torch_mib} MiB, nvidia-smi peak {pk.smi_mib} MiB, "
              f"{pk.runtime_s} s")
        record_vram(VRAM_DOC, {"env": "sep", "model": m.name, "torch_peak_mib": pk.torch_mib,
                               "smi_peak_mib": pk.smi_mib, "runtime_s": pk.runtime_s,
                               "audio_s": round(info.frames / info.samplerate, 1),
                               "date": date.today().isoformat()})
        vocal_stems.append(stem)

    write_checked(OUT, average_stems(vocal_stems), info)
    print(f"OK: sep smoke test passed ({' + '.join(m.name for m in models)} -> {OUT.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
