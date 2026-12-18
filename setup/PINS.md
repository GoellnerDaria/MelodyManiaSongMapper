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

## Other checkpoints ($VM_MODELS, not fetched by download_models.sh)

| Stage | File | SHA-256 |
| --- | --- | --- |
| UltraSinger baseline | `ultrasinger/hf` Systran/faster-whisper-large-v2 @ f0fe8156 `model.bin` | bf2a9746382e1aa7ffff6b3a0d137ed9edbd9670c3b87e5d35f5e85e70d0333a |
| UltraSinger baseline | `ultrasinger/hf` adefossez/HTDemucs @ cbc8a9b1 `955717e8.safetensors` | d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd |
| UltraSinger baseline | `ultrasinger/torch` `wav2vec2_fairseq_base_ls960_asr_ls960.pth` (English aligner) | 488fd4f16de84438ffc945334278c1b9fb9b7159a806c1080b16111a958c945d |

## UltraSinger baseline venv

`third_party/UltraSinger/.venv`: upstream `uv.lock` (`uv sync --frozen --extra linux`), Python 3.12,
then torch 2.8.0+cu128, torchvision 0.23.0+cu128, torchaudio 2.8.0+cu128 (a later plain `uv sync`
would revert these). Installed set: `setup/ultrasinger.freeze.txt`. Models download on first
run to `$VM_MODELS/ultrasinger/`; other languages pull their own wav2vec2 aligner on first use
(add its hash here). The pyannote VAD and SwiftF0 weights ship inside the pip packages (freeze).
