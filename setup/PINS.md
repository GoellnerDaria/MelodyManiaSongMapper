# Pins

Upstream repo commits and checkpoint SHA-256s actually installed (filled in phase 1).

## Repos (third_party/)

| Repo | URL | Commit | Date |
| --- | --- | --- | --- |
| UltraSinger (baseline, tag v0.0.13; date = commit date) | https://github.com/rakuri255/UltraSinger | 8317001c28592f0cb7e062f129da0c8c6c0df2d0 | 2026-12-02 |
| MSST (env sep, tag v1.0.24) | https://github.com/ZFTurbo/Music-Source-Separation-Training | 1ad1194b6f99aa367087e2ea9102d304cc46517b | 2026-11-29 |

### Local patches

| Repo | Patch | What |
| --- | --- | --- |
| MSST | `setup/patches/msst-hyperace.patch` (`git apply` by `setup/sep.sh`) | adds model type `bs_roformer_hyperace` to `utils/settings.py` → `get_model_from_config` |
| MSST | copy of `$VM_MODELS/sep/hyperace_v2_voc/bs_roformer.py` → `models/bs_roformer/bs_roformer_hyperace.py` | HyperACE's own BS-RoFormer variant (SegmModel/HyperACE blocks), pinned by the Downloads row below |

## Downloads (setup/download_models.sh)

`setup/download_models.sh` reads this table: it fetches each file from the HF repo at the given
revision into `$VM_MODELS/<Target>` and checks its SHA-256 on every run (present files are not
fetched again; a mismatch fails). Add one row per file; keep the column order.

| Model | HF repo | Revision | File | Target | SHA-256 | License |
| --- | --- | --- | --- | --- | --- | --- |
| HyperACE v2 vocals | pcunwa/BS-Roformer-HyperACE | 5b1f8283125d5e4a3614d0e3635a636e09c84059 | `v2_voc/bs_roformer_voc_hyperacev2.ckpt` | `sep/hyperace_v2_voc/bs_roformer_voc_hyperacev2.ckpt` | 54cf516f621f2f460bf660ed137e244b8931bf7a2ce85ddceecff816dbc4d668 | none stated (no license on the model card; personal use) |
| HyperACE v2 vocals | pcunwa/BS-Roformer-HyperACE | 5b1f8283125d5e4a3614d0e3635a636e09c84059 | `v2_voc/config.yaml` | `sep/hyperace_v2_voc/config.yaml` | 033e57abee226a480ef410e0631b9fe00e8b7bc9a3bb5fe55659d0b43a238701 | none stated |
| HyperACE v2 vocals | pcunwa/BS-Roformer-HyperACE | 5b1f8283125d5e4a3614d0e3635a636e09c84059 | `v2_voc/bs_roformer.py` | `sep/hyperace_v2_voc/bs_roformer.py` | 48571e20d70ea8f245cffc6afbfa279f62042e7ba16fbaa3fe43dd2cbc25e1db | none stated |
| becruily deux | becruily/mel-band-roformer-deux | 40817a605358ef4ddd99eb49aa6578f35f94080c | `becruily_deux.ckpt` | `sep/becruily_deux/becruily_deux.ckpt` | 10255c02295bf3e3865d4ee50ff752d7b19b124ed5fd93b147babc4333eda3aa | CC-BY-NC-4.0 |
| becruily deux | becruily/mel-band-roformer-deux | 40817a605358ef4ddd99eb49aa6578f35f94080c | `config.yaml` | `sep/becruily_deux/config.yaml` | 638cc7c67495a8c19bc6b3347ec350e203b3bfa869dc2e4d369a1ed1a3a7304d | CC-BY-NC-4.0 |
| becruily karaoke | becruily/bs-roformer-karaoke | a1acef3592c43eb91bcc433adc393c911a947414 | `bs_roformer_karaoke_frazer_becruily.ckpt` | `sep/karaoke/bs_roformer_karaoke_frazer_becruily.ckpt` | eb90ee24c1154d83fbcfd27e96182f19e061557cc6e4746953125e08c29389f9 | none stated (no license on the model card; personal use) |
| becruily karaoke | becruily/bs-roformer-karaoke | a1acef3592c43eb91bcc433adc393c911a947414 | `config.yaml` | `sep/karaoke/config.yaml` | 1d3b58b473025183d0d3c91e7a444cb5f1418d9f34e8f46b8d2fb10d2cc8ab34 | none stated |
| DeReverb BS-RoFormer | anvuew/dereverb_bs_roformer | bd5c6b55a429b4b74ce85fe5dcb690cfe36d91ec | `dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt` | `sep/dereverb/dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt` | b4dfa4c4aa251c0afc303e5d512d904a1c2255e51d8d0dbfbddb18d740563d42 | GPL-3.0 |
| DeReverb BS-RoFormer | anvuew/dereverb_bs_roformer | bd5c6b55a429b4b74ce85fe5dcb690cfe36d91ec | `config.yaml` | `sep/dereverb/config.yaml` | 5022524393c946974ec160df81b82299cd0055fb1f1b51058cb251098d9a01b7 | GPL-3.0 |
| RMVPE ONNX | Scicom-intl/rmvpe-onnx | df25b8a1296f183d0bd8ddabeb616f0dcbf26d54 | `rmvpe.onnx` | `rmvpe/rmvpe.onnx` | 648e1a7bf3795f39498841d35c2a100ab4997c045e7d5ed555b02aef0f3dfa32 | MIT |

becruily deux ships two configs with the same `model:` block (so the same network): `config.yaml`
(inference only, uploaded 2025-10-15) and `config_deux_becruily.yaml` (the training config: optimizer,
loss and `dim_t` fields, plus a `!!python/tuple` tag that only `yaml.FullLoader` accepts). We use
`config.yaml`: it carries nothing MSST inference ignores and loads with any YAML loader. Its stem
names are `Vocals` / `Instrumental` (capitalised).

becruily karaoke ships `config.yaml` and `config_karaoke_frazer_becruily.yaml`; both are the same
blob (git oid a0170aea), so only `config.yaml` is fetched. It names the stems `Vocals` /
`Instrumental` with `target_instrument: Vocals`, so MSST's demix returns only `Vocals`: that is the
Lead, and the Backing is the Vocal stem minus the Lead. Its `!!python/tuple` tags load through MSST's
`yaml.FullLoader`. The model card states no license (the README has tags only).

DeReverb BS-RoFormer comes from `anvuew/dereverb_bs_roformer` (the guide's `anvuew/deverb_bs_roformer`
repo name is wrong); its model card states GPL-3.0. Only the current top-level checkpoint and its
`config.yaml` are fetched (`archive/` holds two older `deverb_*` variants). The config's stems are
`noreverb` / `reverb` with `target_instrument: noreverb`, so MSST's demix returns only `noreverb`:
that is the Dry lead. Model type `bs_roformer`, 44.1 kHz stereo; `!!python/tuple` tags as karaoke.

RMVPE ONNX comes from `Scicom-intl/rmvpe-onnx` (MIT; the original RVC `rmvpe.pt` exported with its
mel front end inside the graph: 16 kHz mono in, `salience` [1, T, 360] out, T = N // 160 + 1, frame
*i* at *i* × 10 ms). Only `rmvpe.onnx` is fetched. The repo's `pitch_onnx.py` is not used: it hardcodes
`CPUExecutionProvider`, and it clips the 9-bin decode window at the edges, so it repeats bins 0 and 359;
`setup/smoke/misc_checks.py` → `rmvpe_f0` decodes the salience the way RVC does (window zero-padded).
Bin 0 is 1997.38 cents re 10 Hz = **31.70 Hz** (the model card says 32.70 Hz, which is wrong).

## Other checkpoints ($VM_MODELS, not fetched by download_models.sh)

| Stage | File | SHA-256 |
| --- | --- | --- |
| UltraSinger baseline | `ultrasinger/hf` Systran/faster-whisper-large-v2 @ f0fe8156 `model.bin` | bf2a9746382e1aa7ffff6b3a0d137ed9edbd9670c3b87e5d35f5e85e70d0333a |
| UltraSinger baseline | `ultrasinger/hf` adefossez/HTDemucs @ cbc8a9b1 `955717e8.safetensors` | d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd |
| UltraSinger baseline | `ultrasinger/torch` `wav2vec2_fairseq_base_ls960_asr_ls960.pth` (English aligner) | 488fd4f16de84438ffc945334278c1b9fb9b7159a806c1080b16111a958c945d |
| s05 PESTO (env misc) | `pesto/weights/mir-1k_g7.ckpt` inside the `pesto-pitch==2.0.1` wheel (LGPL-3.0) | 16c32e06ddd950e3e4866dfa3c7f8a87c4988f8adf43e57977b189f031f26f3e |
| s06 Beat This! (env misc) | `torch/hub/checkpoints/beat_this-final0.ckpt`, fetched on first use by `beat-this==1.1.0` from `https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt` (unversioned URL; MIT) | 8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331 |

The misc smoke test writes both hashes again into `work/_smoke/05_f0.meta.json` and
`06_pulses.json`; compare them with this table after a reinstall (the Beat This! URL is not pinned).

## UltraSinger baseline venv

`third_party/UltraSinger/.venv`: upstream `uv.lock` (`uv sync --frozen --extra linux`), Python 3.12,
then torch 2.8.0+cu128, torchvision 0.23.0+cu128, torchaudio 2.8.0+cu128 (a later plain `uv sync`
would revert these). Installed set: `setup/ultrasinger.freeze.txt`. Models download on first
run to `$VM_MODELS/ultrasinger/`; other languages pull their own wav2vec2 aligner on first use
(add its hash here). The pyannote VAD and SwiftF0 weights ship inside the pip packages (freeze).

## misc env (pip packages, no repo clone)

`setup/misc.requirements.txt` pins the stage packages (`beat-this==1.1.0`, `pesto-pitch==2.0.1`,
`onnxruntime-gpu==1.26.0`, …); installed set: `setup/misc.freeze.txt`. onnxruntime-gpu 1.26.0 is the
last PyPI build for CUDA 12 (1.27+ link CUDA 13, and cuDNN 9 has the same soname for both, so they
would clash with torch's cu12 libraries). It loads torch's `nvidia-*-cu12` wheels through
`onnxruntime.preload_dlls()`, so no `[cuda]`/`[cudnn]` extras are installed.
