"""Smoke test, env sep: vocal ensemble + karaoke split on eval/fixtures/short.wav -> work/_smoke/.

Run by setup/sep.sh with envs/sep/bin/python. Model-level (stages are still stubs, phase 1): for
each vocal model (HyperACE v2 vocals, becruily deux) load the checkpoint on CUDA, separate, check
the stem has the input's length and sample rate and is not silent, keep it as
01_vocals_<model>.wav and record peak VRAM + runtime in setup/VRAM.md. Then average the vocal
waveforms into 01_vocals.wav (the ensemble Vocal stem) and check that too. The karaoke model
(becruily karaoke) splits that Vocal stem: its `Vocals` output is the Lead (01_lead.wav, must not be
silent), the Backing is the rest (01_backing.wav, may be silent on a clip without backing vocals).
The Lead's energy share of the Vocal stem is printed and written to 01_karaoke.json. Last, the
dereverb model (DeReverb BS-RoFormer) turns the Lead into the Dry lead: its `noreverb` output is
01_lead_dry.wav (input length and rate, must not be silent); its energy share of the Lead goes to
01_dereverb.json. Exit 1 on any failure.
"""
from __future__ import annotations

import gc
import json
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

from vm.models import sha256  # noqa: E402
from vm.paths import models_dir  # noqa: E402
from vocal_ensemble import average_stems  # noqa: E402  (setup/smoke/vocal_ensemble.py; MSST has its own ensemble.py)
from karaoke_split import backing_of, energy_share  # noqa: E402  (setup/smoke/karaoke_split.py)
from peak import Peak  # noqa: E402  (setup/smoke/peak.py)
from vm.smoke import SMOKE_DIR, VRAM_DOC, fixture, record_vram  # noqa: E402


@dataclass(frozen=True)
class SepModel:
    key: str          # id in config.toml [s01] vocal_models; vocal models write 01_vocals_<key>.wav
    name: str         # row name in setup/VRAM.md
    model_type: str   # MSST get_model_from_config type
    ckpt: Path
    config: Path
    stem: str         # demix output key of the wanted stem (the config's training.instruments)

    @property
    def out(self) -> Path:
        return SMOKE_DIR / f"01_vocals_{self.key}.wav"


_SEP = models_dir() / "sep"
MODELS = {m.key: m for m in (
    # bs_roformer_hyperace is added to MSST by setup/patches/msst-hyperace.patch
    SepModel("hyperace_v2_voc", "HyperACE v2 vocals", "bs_roformer_hyperace",
               _SEP / "hyperace_v2_voc" / "bs_roformer_voc_hyperacev2.ckpt",
               _SEP / "hyperace_v2_voc" / "config.yaml", "vocals"),
    # config.yaml, not config_deux_becruily.yaml: same network, inference only (setup/PINS.md)
    SepModel("becruily_deux", "becruily deux", "mel_band_roformer",
               _SEP / "becruily_deux" / "becruily_deux.ckpt",
               _SEP / "becruily_deux" / "config.yaml", "Vocals"),
)}
# target_instrument Vocals: demix returns only the Lead (setup/PINS.md)
KARAOKE = SepModel("karaoke", "becruily karaoke", "bs_roformer",
                   _SEP / "karaoke" / "bs_roformer_karaoke_frazer_becruily.ckpt",
                   _SEP / "karaoke" / "config.yaml", "Vocals")
# target_instrument noreverb: demix returns only the Dry lead (setup/PINS.md)
DEREVERB = SepModel("dereverb", "DeReverb BS-RoFormer", "bs_roformer",
                    _SEP / "dereverb" / "dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt",
                    _SEP / "dereverb" / "config.yaml", "noreverb")
OUT = SMOKE_DIR / "01_vocals.wav"   # the ensemble Vocal stem
LEAD = SMOKE_DIR / "01_lead.wav"
BACKING = SMOKE_DIR / "01_backing.wav"
KARAOKE_JSON = SMOKE_DIR / "01_karaoke.json"
LEAD_DRY = SMOKE_DIR / "01_lead_dry.wav"
DEREVERB_JSON = SMOKE_DIR / "01_dereverb.json"
MIN_RMS = 1e-4   # -80 dBFS: below this the stem counts as silent


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    raise SystemExit(1)


def separate(m: SepModel, audio: np.ndarray, overlap: int) -> np.ndarray:
    """(channels, samples) at the model rate -> the model's stem m.stem (Vocal stem, Lead or Dry lead), same shape."""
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


def to_model_rate(stem: np.ndarray, model_sr: int, info) -> np.ndarray:
    """Resample a stem at the input's rate to the model rate (for a model fed another stem)."""
    if info.samplerate == model_sr:
        return stem
    return librosa.resample(stem, orig_sr=info.samplerate, target_sr=model_sr)


def write_checked(path: Path, stem: np.ndarray, info, may_be_silent: bool = False) -> None:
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
    if rms < MIN_RMS and not may_be_silent:
        fail(f"{path.name}: silent (rms {rms:.2e})")


def model_rate(m: SepModel) -> int:
    from utils.settings import load_config
    return int(load_config(m.model_type, str(m.config)).audio.sample_rate)


def run_model(m: SepModel, audio: np.ndarray, model_sr: int, overlap: int, info) -> tuple[np.ndarray, Peak]:
    """Separate audio (at model_sr), record peak VRAM + runtime; return the stem at the input rate + the meter."""
    if audio.ndim == 1:
        audio = np.stack([audio, audio])
    with Peak() as pk:
        stem = separate(m, audio, overlap)
    if stem.shape != audio.shape:
        fail(f"{m.name}: demix returned shape {stem.shape}, expected the input shape {audio.shape}")
    print(f"  {m.name}: torch peak {pk.torch_mib} MiB, nvidia-smi peak {pk.smi_mib} MiB, "
          f"{pk.runtime_s} s")
    record_vram(VRAM_DOC, {"env": "sep", "model": m.name, "torch_peak_mib": pk.torch_mib,
                           "smi_peak_mib": pk.smi_mib, "runtime_s": pk.runtime_s,
                           "audio_s": round(info.frames / info.samplerate, 1),
                           "date": date.today().isoformat()})
    return to_input_rate(stem, model_sr, info), pk


def main() -> int:
    clip = fixture()
    with open(ROOT / "config.toml", "rb") as f:
        s01 = tomllib.load(f)["s01"]
    overlap = int(s01["overlap"])
    unknown = [k for k in s01["vocal_models"] if k not in MODELS]
    if unknown:
        fail(f"config.toml [s01] vocal_models names unknown models {unknown}; known: {sorted(MODELS)}")
    models = [MODELS[k] for k in s01["vocal_models"]]
    for m in (*models, KARAOKE, DEREVERB):
        for p in (m.ckpt, m.config):
            if not p.is_file():
                fail(f"{p} is missing: run setup/download_models.sh")
    if not torch.cuda.is_available():
        fail("PyTorch cannot see the GPU")

    info = sf.info(str(clip))
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    vocal_stems = []
    for m in models:
        sr = model_rate(m)
        mix, _ = librosa.load(str(clip), sr=sr, mono=False)
        stem, _ = run_model(m, mix, sr, overlap, info)
        write_checked(m.out, stem, info)
        vocal_stems.append(stem)

    vocals = average_stems(vocal_stems)
    write_checked(OUT, vocals, info)

    # Karaoke split of the Vocal stem (at the input rate) -> Lead + Backing
    sr = model_rate(KARAOKE)
    lead, pk = run_model(KARAOKE, to_model_rate(vocals, sr, info), sr, overlap, info)
    write_checked(LEAD, lead, info)
    write_checked(BACKING, backing_of(vocals, lead), info, may_be_silent=True)
    share = energy_share(vocals, lead)
    rms_ratio = share ** 0.5
    print(f"Lead energy share of the Vocal stem: {share:.3f} (RMS ratio {rms_ratio:.3f})")
    KARAOKE_JSON.write_text(json.dumps({
        "model": KARAOKE.name, "checkpoint": KARAOKE.ckpt.name,
        "checkpoint_sha256": sha256(KARAOKE.ckpt), "overlap": overlap, "runtime_s": pk.runtime_s,
        "input": OUT.name, "lead": LEAD.name, "backing": BACKING.name,
        "lead_energy_share": round(share, 4), "lead_rms_ratio": round(rms_ratio, 4),
        "date": date.today().isoformat()}, indent=2) + "\n")

    # Dereverb of the Lead (at the input rate) -> Dry lead
    sr = model_rate(DEREVERB)
    dry, pk = run_model(DEREVERB, to_model_rate(lead, sr, info), sr, overlap, info)
    write_checked(LEAD_DRY, dry, info)
    dry_share = energy_share(lead, dry)
    dry_rms_ratio = dry_share ** 0.5
    print(f"Dry lead energy share of the Lead: {dry_share:.3f} (RMS ratio {dry_rms_ratio:.3f})")
    DEREVERB_JSON.write_text(json.dumps({
        "model": DEREVERB.name, "checkpoint": DEREVERB.ckpt.name,
        "checkpoint_sha256": sha256(DEREVERB.ckpt), "overlap": overlap, "runtime_s": pk.runtime_s,
        "input": LEAD.name, "output": LEAD_DRY.name,
        "dry_energy_share": round(dry_share, 4), "dry_rms_ratio": round(dry_rms_ratio, 4),
        "date": date.today().isoformat()}, indent=2) + "\n")

    print(f"OK: sep smoke test passed ({' + '.join(m.name for m in models)} -> {OUT.name}; "
          f"{KARAOKE.name} -> {LEAD.name} + {BACKING.name}; {DEREVERB.name} -> {LEAD_DRY.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
