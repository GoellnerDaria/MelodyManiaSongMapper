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
revision (or from the direct URL in the repo column, revision `-`) into `$VM_MODELS/<Target>` and checks its SHA-256 on every run (present files are not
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
| Qwen3-ASR-1.7B | Qwen/Qwen3-ASR-1.7B | 7278e1e70fe206f11671096ffdd38061171dd6e5 | `chat_template.json` | `hf/Qwen/Qwen3-ASR-1.7B/chat_template.json` | 75a8cfca24f00de72d796fbfed6858fc9614ef3dabd8696684cc3bc03a9c58ff | Apache-2.0 |
| Qwen3-ASR-1.7B | Qwen/Qwen3-ASR-1.7B | 7278e1e70fe206f11671096ffdd38061171dd6e5 | `config.json` | `hf/Qwen/Qwen3-ASR-1.7B/config.json` | 2e74a751548b8ad7d7526d29365ad8144c345d8b412b1152d25dc6698452712f | Apache-2.0 |
| Qwen3-ASR-1.7B | Qwen/Qwen3-ASR-1.7B | 7278e1e70fe206f11671096ffdd38061171dd6e5 | `generation_config.json` | `hf/Qwen/Qwen3-ASR-1.7B/generation_config.json` | 1da527824d81e07118facff437e03f2e24a23311e3bdeb2368973fe77e5f275c | Apache-2.0 |
| Qwen3-ASR-1.7B | Qwen/Qwen3-ASR-1.7B | 7278e1e70fe206f11671096ffdd38061171dd6e5 | `merges.txt` | `hf/Qwen/Qwen3-ASR-1.7B/merges.txt` | 8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5 | Apache-2.0 |
| Qwen3-ASR-1.7B | Qwen/Qwen3-ASR-1.7B | 7278e1e70fe206f11671096ffdd38061171dd6e5 | `model-00001-of-00002.safetensors` | `hf/Qwen/Qwen3-ASR-1.7B/model-00001-of-00002.safetensors` | a4cd1f1a04d90b757dc7f7dd26254e69a013b19e80efe590a83c6a3bde8608d6 | Apache-2.0 |
| Qwen3-ASR-1.7B | Qwen/Qwen3-ASR-1.7B | 7278e1e70fe206f11671096ffdd38061171dd6e5 | `model-00002-of-00002.safetensors` | `hf/Qwen/Qwen3-ASR-1.7B/model-00002-of-00002.safetensors` | 6e0b9d9e09e2e0238e7ef3cc8a484ab387e91b90f1900bedf88bc92d7929ccfc | Apache-2.0 |
| Qwen3-ASR-1.7B | Qwen/Qwen3-ASR-1.7B | 7278e1e70fe206f11671096ffdd38061171dd6e5 | `model.safetensors.index.json` | `hf/Qwen/Qwen3-ASR-1.7B/model.safetensors.index.json` | f994739fe38e5210b9e3e8ce6c6307315e2ceac3cb630e7b7414d69dce520f60 | Apache-2.0 |
| Qwen3-ASR-1.7B | Qwen/Qwen3-ASR-1.7B | 7278e1e70fe206f11671096ffdd38061171dd6e5 | `preprocessor_config.json` | `hf/Qwen/Qwen3-ASR-1.7B/preprocessor_config.json` | 45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d | Apache-2.0 |
| Qwen3-ASR-1.7B | Qwen/Qwen3-ASR-1.7B | 7278e1e70fe206f11671096ffdd38061171dd6e5 | `tokenizer_config.json` | `hf/Qwen/Qwen3-ASR-1.7B/tokenizer_config.json` | 4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c | Apache-2.0 |
| Qwen3-ASR-1.7B | Qwen/Qwen3-ASR-1.7B | 7278e1e70fe206f11671096ffdd38061171dd6e5 | `vocab.json` | `hf/Qwen/Qwen3-ASR-1.7B/vocab.json` | ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910 | Apache-2.0 |
| Qwen3-ForcedAligner-0.6B | Qwen/Qwen3-ForcedAligner-0.6B | c7cbfc2048c462b0d63a45797104fc9db3ad62b7 | `chat_template.json` | `hf/Qwen/Qwen3-ForcedAligner-0.6B/chat_template.json` | 75a8cfca24f00de72d796fbfed6858fc9614ef3dabd8696684cc3bc03a9c58ff | Apache-2.0 |
| Qwen3-ForcedAligner-0.6B | Qwen/Qwen3-ForcedAligner-0.6B | c7cbfc2048c462b0d63a45797104fc9db3ad62b7 | `config.json` | `hf/Qwen/Qwen3-ForcedAligner-0.6B/config.json` | d616c65d46c4b90bdc651b0a0963ea932732241140f337f9bb6b0335a9c8ef09 | Apache-2.0 |
| Qwen3-ForcedAligner-0.6B | Qwen/Qwen3-ForcedAligner-0.6B | c7cbfc2048c462b0d63a45797104fc9db3ad62b7 | `generation_config.json` | `hf/Qwen/Qwen3-ForcedAligner-0.6B/generation_config.json` | 948d089b23bca1d214e768d59c4438365665f52ec6d33678f4062206b3fbbb8c | Apache-2.0 |
| Qwen3-ForcedAligner-0.6B | Qwen/Qwen3-ForcedAligner-0.6B | c7cbfc2048c462b0d63a45797104fc9db3ad62b7 | `merges.txt` | `hf/Qwen/Qwen3-ForcedAligner-0.6B/merges.txt` | 8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5 | Apache-2.0 |
| Qwen3-ForcedAligner-0.6B | Qwen/Qwen3-ForcedAligner-0.6B | c7cbfc2048c462b0d63a45797104fc9db3ad62b7 | `model.safetensors` | `hf/Qwen/Qwen3-ForcedAligner-0.6B/model.safetensors` | 47831d0e82f96b20e9034dba01a075ee06436654719f6a68289e49f1b65ce0e7 | Apache-2.0 |
| Qwen3-ForcedAligner-0.6B | Qwen/Qwen3-ForcedAligner-0.6B | c7cbfc2048c462b0d63a45797104fc9db3ad62b7 | `preprocessor_config.json` | `hf/Qwen/Qwen3-ForcedAligner-0.6B/preprocessor_config.json` | 45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d | Apache-2.0 |
| Qwen3-ForcedAligner-0.6B | Qwen/Qwen3-ForcedAligner-0.6B | c7cbfc2048c462b0d63a45797104fc9db3ad62b7 | `tokenizer_config.json` | `hf/Qwen/Qwen3-ForcedAligner-0.6B/tokenizer_config.json` | 3ab80063f8511deb9566e6ad438d17b7a6277fcffd52d92854112f19d36bd81c | Apache-2.0 |
| Qwen3-ForcedAligner-0.6B | Qwen/Qwen3-ForcedAligner-0.6B | c7cbfc2048c462b0d63a45797104fc9db3ad62b7 | `vocab.json` | `hf/Qwen/Qwen3-ForcedAligner-0.6B/vocab.json` | ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910 | Apache-2.0 |
| MMS_FA (torchaudio 2.8 bundle, CTC forced aligner; #17 comparison only) | https://dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt | - | `model.pt` | `torchaudio/mms_fa/model.pt` | 20ef12963ab4924bef49ac4fc7f58ad5da2ee43b2c11bc8c853c9b90ecdbc680 | CC-BY-NC-4.0 (personal use) |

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

Qwen3-ASR-1.7B and Qwen3-ForcedAligner-0.6B (Apache-2.0) are fetched file by file at the pinned
revision into `$VM_MODELS/hf/Qwen/<repo>/` (a plain local folder under `HF_HOME`, not the hub cache)
and loaded from there with `from_pretrained(<folder>)`, so no download happens at run time. The
safetensors SHA-256s are the HF LFS oids; README.md and .gitattributes are not fetched. The
aligner's `timestamp_segment_time` is 80 ms (one start and one end class per Word; see
`docs/forced-aligner-zero-length.md`).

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

## asr env (pip packages, no repo clone)

`setup/asr.requirements.txt` pins `qwen-asr==0.0.6` (PyPI; source https://github.com/QwenLM/Qwen3-ASR),
which itself pins `transformers==4.57.6` and `accelerate==1.12.0`, plus `syncedlyrics==1.0.1` and
`jiwer==4.0.0`; installed set: `setup/asr.freeze.txt`. Python 3.12, torch 2.8.0+cu128, transformers
backend with `attn_implementation="sdpa"`; no flash-attn. qwen-asr also pulls in gradio and flask for
its demo CLI (unused).
