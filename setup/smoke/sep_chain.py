"""The s01 separation chain, env sep: mix -> Vocal stem ensemble -> Lead + Backing -> Dry lead.

    run_chain(mix_wav, out_dir, models, overlap) -> list[ModelRun]

For each vocal model (HyperACE v2 vocals, becruily deux) load the checkpoint on CUDA, separate and
keep the stem as 01_vocals_<model>.wav; average them into 01_vocals.wav (the ensemble Vocal stem).
The karaoke model (becruily karaoke) splits that Vocal stem: its `Vocals` output is the Lead
(01_lead.wav), the Backing is the rest (01_backing.wav, may be silent). The Lead's energy share of
the Vocal stem goes to 01_karaoke.json. The dereverb model (DeReverb BS-RoFormer) turns the Lead into
the Dry lead (01_lead_dry.wav); its energy share of the Lead goes to 01_dereverb.json. Every stem
has the input's length and rate and is checked (finite, not silent). One model is loaded at a time
and freed before the next (CLAUDE.md). Any failed check raises SepError.

Used by the sep smoke test (setup/smoke/sep.py, on the fixture) and by eval/separate_refs.py (#19,
full dev References); s01 takes it over in phase 2.
"""
from __future__ import annotations

import gc
import json
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MSST = ROOT / "third_party" / "msst"
for _p in (str(ROOT), str(MSST), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)   # vm.*, MSST's top-level models/ utils/, the sibling helpers

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from vm.models import sha256  # noqa: E402
from vm.paths import models_dir  # noqa: E402
from vocal_ensemble import average_stems  # noqa: E402  (MSST has its own ensemble.py)
from karaoke_split import backing_of, energy_share  # noqa: E402
from peak import Peak  # noqa: E402


class SepError(Exception):
    """A separation check failed (missing checkpoint, wrong shape, silent or non-finite stem)."""


@dataclass(frozen=True)
class SepModel:
    key: str          # id in config.toml [s01] vocal_models; vocal models write 01_vocals_<key>.wav
    name: str         # row name in setup/VRAM.md
    model_type: str   # MSST get_model_from_config type
    ckpt: Path
    config: Path
    stem: str         # demix output key of the wanted stem (the config's training.instruments)

    @property
    def out_name(self) -> str:
        return f"01_vocals_{self.key}.wav"


@dataclass(frozen=True)
class ModelRun:
    """Peak VRAM and runtime of one model on one input (model build + checkpoint load + inference)."""
    model: str
    torch_peak_mib: int
    smi_peak_mib: int
    runtime_s: float
    audio_s: float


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
VOCALS = "01_vocals.wav"   # the ensemble Vocal stem
LEAD = "01_lead.wav"
BACKING = "01_backing.wav"
KARAOKE_JSON = "01_karaoke.json"
LEAD_DRY = "01_lead_dry.wav"
DEREVERB_JSON = "01_dereverb.json"
MIN_RMS = 1e-4   # -80 dBFS: below this the stem counts as silent


def output_names(models: list[SepModel]) -> list[str]:
    """Every file run_chain writes into out_dir, for these vocal models."""
    return [*(m.out_name for m in models), VOCALS, LEAD, BACKING, KARAOKE_JSON, LEAD_DRY,
            DEREVERB_JSON]


def vocal_models(keys: list[str]) -> list[SepModel]:
    """config.toml [s01] vocal_models -> SepModels; SepError on an unknown key."""
    unknown = [k for k in keys if k not in MODELS]
    if unknown:
        raise SepError(f"config.toml [s01] vocal_models names unknown models {unknown}; "
                       f"known: {sorted(MODELS)}")
    return [MODELS[k] for k in keys]


def check_checkpoints(models: list[SepModel]) -> None:
    for m in (*models, KARAOKE, DEREVERB):
        for p in (m.ckpt, m.config):
            if not p.is_file():
                raise SepError(f"{p} is missing: run setup/download_models.sh")
    if not torch.cuda.is_available():
        raise SepError("PyTorch cannot see the GPU")


def separate(m: SepModel, audio: np.ndarray, overlap: int) -> np.ndarray:
    """(channels, samples) at the model rate -> the model's stem m.stem, same shape."""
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
        raise SepError(f"{m.name}: demix gave stems {sorted(stems)}, expected {m.stem!r}")
    return stems[m.stem]


def to_input_rate(stem: np.ndarray, model_sr: int, info) -> np.ndarray:
    """Resample a stem from the model rate back to the input's rate and exact length."""
    if info.samplerate == model_sr:
        return stem
    stem = librosa.resample(stem, orig_sr=model_sr, target_sr=info.samplerate)
    if abs(stem.shape[-1] - info.frames) > 2:   # resampling rounding only
        raise SepError(f"resampled stem has {stem.shape[-1]} frames, input {info.frames}")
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
        raise SepError(f"{path.name}: length or sample rate differs from the input")
    if not np.isfinite(data).all():
        raise SepError(f"{path.name}: contains NaN/inf")
    if rms < MIN_RMS and not may_be_silent:
        raise SepError(f"{path.name}: silent (rms {rms:.2e})")


def model_rate(m: SepModel) -> int:
    from utils.settings import load_config
    return int(load_config(m.model_type, str(m.config)).audio.sample_rate)


def run_model(m: SepModel, audio: np.ndarray, model_sr: int, overlap: int, info
              ) -> tuple[np.ndarray, ModelRun]:
    """Separate audio (at model_sr) with peak VRAM + runtime; return the stem at the input rate."""
    if audio.ndim == 1:
        audio = np.stack([audio, audio])
    with Peak() as pk:
        stem = separate(m, audio, overlap)
    if stem.shape != audio.shape:
        raise SepError(f"{m.name}: demix returned shape {stem.shape}, expected {audio.shape}")
    print(f"  {m.name}: torch peak {pk.torch_mib} MiB, nvidia-smi peak {pk.smi_mib} MiB, "
          f"{pk.runtime_s} s")
    run = ModelRun(m.name, pk.torch_mib, pk.smi_mib, pk.runtime_s,
                   round(info.frames / info.samplerate, 1))
    return to_input_rate(stem, model_sr, info), run


def _sidecar(m: SepModel, overlap: int, run: ModelRun, **fields) -> str:
    return json.dumps({"model": m.name, "checkpoint": m.ckpt.name,
                       "checkpoint_sha256": sha256(m.ckpt), "overlap": overlap,
                       "runtime_s": run.runtime_s, **fields,
                       "date": date.today().isoformat()}, indent=2) + "\n"


def run_chain(mix: Path, out_dir: Path, models: list[SepModel], overlap: int) -> list[ModelRun]:
    """Separate mix into out_dir (files: output_names(models)); return one ModelRun per model."""
    check_checkpoints(models)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = sf.info(str(mix))
    runs: list[ModelRun] = []

    vocal_stems = []
    for m in models:
        sr = model_rate(m)
        audio, _ = librosa.load(str(mix), sr=sr, mono=False)
        stem, run = run_model(m, audio, sr, overlap, info)
        runs.append(run)
        write_checked(out_dir / m.out_name, stem, info)
        vocal_stems.append(stem)
        del audio
    vocals = average_stems(vocal_stems)
    del vocal_stems
    write_checked(out_dir / VOCALS, vocals, info)

    # Karaoke split of the Vocal stem (at the input rate) -> Lead + Backing
    sr = model_rate(KARAOKE)
    lead, run = run_model(KARAOKE, to_model_rate(vocals, sr, info), sr, overlap, info)
    runs.append(run)
    write_checked(out_dir / LEAD, lead, info)
    write_checked(out_dir / BACKING, backing_of(vocals, lead), info, may_be_silent=True)
    share = energy_share(vocals, lead)
    print(f"Lead energy share of the Vocal stem: {share:.3f} (RMS ratio {share ** 0.5:.3f})")
    (out_dir / KARAOKE_JSON).write_text(_sidecar(
        KARAOKE, overlap, run, input=VOCALS, lead=LEAD, backing=BACKING,
        lead_energy_share=round(share, 4), lead_rms_ratio=round(share ** 0.5, 4)))
    del vocals

    # Dereverb of the Lead (at the input rate) -> Dry lead
    sr = model_rate(DEREVERB)
    dry, run = run_model(DEREVERB, to_model_rate(lead, sr, info), sr, overlap, info)
    runs.append(run)
    write_checked(out_dir / LEAD_DRY, dry, info)
    dry_share = energy_share(lead, dry)
    print(f"Dry lead energy share of the Lead: {dry_share:.3f} (RMS ratio {dry_share ** 0.5:.3f})")
    (out_dir / DEREVERB_JSON).write_text(_sidecar(
        DEREVERB, overlap, run, input=LEAD, output=LEAD_DRY,
        dry_energy_share=round(dry_share, 4), dry_rms_ratio=round(dry_share ** 0.5, 4)))
    return runs
