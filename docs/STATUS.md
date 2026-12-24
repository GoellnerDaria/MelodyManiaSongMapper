# Status

| Phase | Goal | State |
| --- | --- | --- |
| 0 | Repo skeleton, orchestrator, eval harness, baselines | **gate met 2026-12-17**: UltraSinger scored on dev and test (once); Melody Mania subset optional, open |
| 1 | Five envs + all checkpoints (gate: all five smoke tests pass) | in progress: sep (HyperACE v2 vocals + becruily deux ensemble, becruily karaoke split, dereverb), asr (Qwen3-ASR + ForcedAligner) and misc (RMVPE, PESTO, Beat This!) smoke pass 2026-12-18. **Blocked by #11** (aligner zero-length Words) for all further work |
| 2 | End-to-end MVP | – |
| 3 | Voting, octave fixes, grid fit | – |
| 4 | Charting rules + threshold tuning | – |
| 5 | Fine-tune on DALI + USDB | – |
| 6 | Packaging | – |
| 7 | GUI integration (scope to be grilled) | – |
| 8 | Built-in chart editor, no external tools (scope to be grilled) | – |

## Phase 0 – open items

Decisions from the 2026-12-11 grilling session (terms in `GLOSSARY.md`):

- Reference set: start with **12 References** (solo songs only; ≥ 5 German, ≥ 5 other non-English as
  far as possible; live recordings optional). That passes the phase 0 gate; grow to 30+ before the
  phase 3 gate. Choose audio to match the USDB chart, fix GAP/BPM by hand, record changes in
  `meta.json` → `sync` (see `eval/refs/README.md`). No automatic sync script.
- UltraSinger baseline: latest release tag cloned to `third_party/UltraSinger`, its own uv venv,
  default models, format 1.0.0, GPU. Commit in `setup/PINS.md`, command line in
  `eval/baselines/ultrasinger/README.md`. Not an `envs.toml` entry. Charts go in
  `eval/baselines/ultrasinger/<ref id>.txt`, then
  `uv run python eval/run.py --split dev --system ultrasinger` (and `--split test` once).
  **Installed 2026-12-11** (`setup/ultrasinger.sh`): v0.0.13, Python 3.12, CUDA OK, imports OK.
  UltraSinger charts go through `eval/collect_ultrasinger.py` (pitch −12: it writes MIDI − 48).
  GAP/grid-phase errors are only scored when BPM matches. Dry run on the 3 References:
  onset+pitch F1 0.19, onset F1 0.33, WER 0.19, BPM match 0/3.
  Smoke run on `short.wav` passed (all models on CUDA, chart is #VERSION:1.0.0, parses with 0
  validation problems); checkpoint hashes in `setup/PINS.md`. No baseline charts yet (no References).
- **UltraSinger baseline (2026-12-17):** charts for 119 of 120 References in
  `eval/baselines/ultrasinger/` (`run_split.sh`, ~20 s per song on the 4080). Kumiko Noma – Lilium
  fails: WhisperX has no Latin align model. Dev score, run `20261217-170558_ultrasinger_dev`, 83/84 (words ≤ 300 ms with the difflib
  matcher; 0.684 since #25, see below):

  | WER | words ≤ 300 ms | onset F1 | onset+pitch F1 | +offset F1 | octave err | BPM match | line-break F1 |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | 0.366 | 0.636 | 0.376 | **0.210** | 0.057 | 0.052 | 0.024 | 0.041 |

  Pitch metrics are **octave-aligned** (decided 2026-12-17): per song the estimate is moved by whole
  octaves to the Reference before scoring, because ~30 of 83 dev References are notated 1–5 octaves
  off the sung pitch (the game ignores octave). Without it onset+pitch F1 was 0.146 (run
  `20261217-163223`). Residual non-octave offsets are flagged, not aligned: Conan Gray – Never
  Ending Song +5, I See Fire −4, Over the Rainbow −2, Little Talks −2, this is me trying +2;
  check them if Voice Mapper shows the same offset. `word_onset_mae_ms` (3008) is dominated by a
  few songs with garbled transcriptions (Baka Mitai WER 1.98); read it together with
  `word_within_300ms`.
  **Re-scored 2026-12-23 with the LCS word matcher (#25**, `eval/seqmatch.py`; difflib paired
  repeated choruses with the wrong occurrence): dev run `20261223-153536_ultrasinger_dev`,
  `word_within_300ms` **0.684** (was 0.636), `word_onset_mae_ms` 425 (was 3008); all other metrics
  unchanged. Compare word scores against 0.684 from now on. The test split was not re-scored (phase gates only).
  **Test split, scored once at the phase 0 gate** (run `20261217-171012_ultrasinger_test`, 36/36):
  WER 0.328, words ≤ 300 ms 0.619, onset F1 0.397, **onset+pitch F1 0.227**, +offset F1 0.072,
  octave err 0.046, BPM match 0.028, line-break F1 0.044. Close to dev, so the split is
  representative. Flagged offset: Billy Talent – Rusted From The Rain +2 st.
- References: **120 in `eval/refs/`**, imported 2026-12-17 from `eval/refs_src/` (122 folders;
  EPIC – Suffering refused as a duet; `chappell-roan-pink-pony-club` dropped because its chart fails
  `validate`: a second `F` layer jumps back from beat 1675 to 1634). Split: 84 dev / 36 test;
  `vicky-leandros-ich-liebe-das-leben` pinned to `test` so each split has German (2 dev / 1 test;
  still below the ≥ 5 target). Languages: 105 English (one English/Korean), 9 Japanese, 3 German,
  1 French, 1 Latin, 1 Swedish.
  **Sync:** every Reference was sung in Melody Mania (on another PC) with this audio file and
  scored ≥ 8800 before it was added. This counts as the play-through check, so sync blocks stay as
  delivered (`gap_delta_ms: 0`), with no per-song GAP review. Scores were recorded 2026-12-17 by
  `eval/import_scores.py` from the exported report (`scores.log` on the song drive): all 120 are
  ≥ 8800 (best 8820–9778, 118 on Easy, 2 on Medium). Little Talks and ZAYN & Taylor Swift were
  scored as **duets** (`played_as: "duet"`); the References use the solo charts, which have the same
  BPM/GAP as the duet versions, so the sync evidence is indirect for those two.
  Import fixes were applied to staged copies only, so `eval/refs_src/` is unchanged: Conan Gray
  (`--artist` fix, stray `: 0` line dropped), Evanescence (no `#MP3` header, so one was added;
  syncer audio download had failed), Little Talks (solo `.txt` used, `[MULTI]` duet chart skipped;
  two singers, hard case). `notes` in meta.json record these.
- Melody Mania built-in AI baseline: **optional, not part of any gate** (decided 2026-12-17; the
  gates compare against UltraSinger only). Run once by hand on the 15 dev References in
  `eval/baselines/melodymania/subset.txt` before the phase 3 gate; score both baselines on that
  subset with `--songs @eval/baselines/melodymania/subset.txt`. UI automation was considered and
  dropped: 15 runs by hand are quicker.
- `eval/fixtures/short.wav` (20 s clip with singing): supplied by the user, gitignored; path in
  `config.toml` → `[eval] fixture_audio`.

## Phase 1 – decisions (grilling 2026-12-18)

- **Smoke tests are model-level.** Stages are still stubs, so each `setup/<env>.sh` ends with
  `setup/smoke/<env>.py`: load each checkpoint on CUDA, run inference on `eval/fixtures/short.wav`,
  check that the outputs look sane (files, shapes, durations, non-empty text), and record peak VRAM.
  These scripts are thrown away or folded into the stages in phase 2.
- **uv for all six envs, no Miniforge** (`docs/adr/0001-uv-for-all-stage-envs.md`). MFA is deferred.
- s03 calls env **hfa** (CLAUDE.md fixed). SOFA SynthGT is an alternative only and is not downloaded
  in phase 1.
- Repos: latest release tag if the repo has one, else HEAD. The commit goes into PINS.md, and the
  scripts check that exact commit out (as `ultrasinger.sh` does).
- All weights live under `$VM_MODELS` (default `~/vm-models`): `HF_HOME=$VM_MODELS/hf` and
  `TORCH_HOME=$VM_MODELS/torch`, set in `setup/common.sh` and in `vm/paths.py` for stage subprocesses.
- GAME: PyTorch from the release weights (phase 5 fine-tunes it). The ONNX mirror is a fallback only.
- HubertFA GTSinger runs through `infer.py` (torch < 2.9) with no ONNX export.
- Licenses: personal, non-commercial use, so the CC-BY-NC(-SA) and unlicensed weights are fine. Record
  each license in PINS.md and never bundle weights.
- `setup/VRAM.md`: per model, both `torch.cuda.max_memory_allocated()` and an `nvidia-smi` sampled
  peak (onnxruntime models are invisible to torch).
- Phone alignment: download both HubertFA GTSinger (English, CMUdict) and wolfgitpr HubertFA v0.0.7
  (`1218_hfa_model_new_dict.zip`: zh/ja/en). Other languages get no phone tier for now (s07 splits
  proportionally). Phase 1 runs a smoke test only on GTSinger.
- `setup/sep.sh` copies HyperACE's `v2_voc/bs_roformer.py` into the MSST clone as a new model type.
  This local patch is listed in PINS.md. The dereverb source is `anvuew/dereverb_bs_roformer`
  (`dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt`, GPL-3.0); the guide's `deverb_bs_roformer` repo name is wrong.
- Smoke tests are chained in pipeline order into `work/_smoke/` (sep → asr → misc → hfa → notes).
  A smoke test with missing inputs fails with "run setup/<env>.sh first"; `setup/all.sh` runs them all.
- torch 2.8.0+cu128 in every env, unless a repo refuses it.
- misc is a stage env only (s00, s05–s08). Dev tooling stays in the root uv project.
- `download_models.sh` fetches only the chosen files, pinned to the HF revision SHA, and checks each
  SHA-256 against PINS.md on re-runs.
- asr: no flash-attn; use torch SDPA. The smoke test records ASR and aligner runtime in VRAM.md.
  Add the pinned prebuilt wheel (`flash_attn-2.8.3.post2+cu12torch2.8…cp312`) only if ASR is a real
  share of per-song time. Never build from source: the system nvcc is CUDA 13.5, torch is cu128.
- **SingMelody runs on openvpi/GAME code** through our own wrapper (`docs/adr/0002`). Its code repo is
  404; the HF weights match GAME's architecture. There is no SingMelody env: the env running GAME code
  is named **`notes`** and hosts both checkpoints (SingMelody, GAME-1.0-large from release v1.0.0)
  plus phase 5 training. So there are five envs: sep, asr, hfa, misc, notes. The smoke test runs
  both checkpoints with `--t0 0` (placeholder); finding t is a GitHub issue.
- Naming: "Melody Mania" is the game, "GAME" only the openvpi model.
- misc gets `pyphen` only in phase 1. eng-syl pulls in full TensorFlow and is decided in phase 4
  (own CPU env, `tensorflow-cpu`, or another splitter).
- A missing `short.wav` makes a smoke test **fail** (exit 1), not skip.
- Build order: `setup/common.sh` + `download_models.sh` → sep → asr → misc → hfa → notes →
  `setup/all.sh` + `setup/VRAM.md`, one commit per env once its smoke test passes. No eval scores in
  these commits: no model or rule changes.

## Phase 1 – progress

- **2026-12-18, #2:** `setup/common.sh` (VM_MODELS/HF_HOME/TORCH_HOME, fixture check, pinned
  checkout, freeze), `setup/download_models.sh` (reads the "Downloads" table of `setup/PINS.md`:
  fetches at the pinned HF revision, checks SHA-256 on every run), `vm/smoke.py` (fixture,
  `work/_smoke/`, VRAM row upsert, torch + nvidia-smi peak). `setup/sep.sh` builds `envs/sep`
  (Python 3.11, torch 2.8.0+cu128, MSST v1.0.24 + HyperACE patch) from scratch and its smoke test
  writes `work/_smoke/01_vocals_hyperace_v2_voc.wav`. HyperACE v2 vocals on the 20 s clip: torch
  peak 2.4 GB, nvidia-smi 3.6–3.7 GB, 3.9–5.2 s incl. model load (`setup/VRAM.md`).
- **2026-12-18, #3:** becruily deux (Mel-Band RoFormer, `config.yaml`, not the training config;
  reason in PINS.md) joins the sep smoke test, which now runs every model in `config.toml` [s01]
  `vocal_models`, keeps `01_vocals_<model>.wav` per model and writes their average as
  `work/_smoke/01_vocals.wav` (`setup/smoke/vocal_ensemble.py`). deux: torch peak 2.1 GB,
  nvidia-smi 2.5 GB, 3.5 s. On the clip the two vocal stems correlate at 0.988 with zero lag.
- **2026-12-18, #4:** becruily karaoke (BS-RoFormer, `becruily/bs-roformer-karaoke` @ a1acef35,
  no license stated) splits `work/_smoke/01_vocals.wav` into `01_lead.wav` (its `Vocals` output) and
  `01_backing.wav` (Vocal stem − Lead; `setup/smoke/karaoke_split.py`, unit-tested). Torch peak
  2.1 GB, nvidia-smi 3.3 GB, 1.6 s. On the clip the Lead holds **0.899 of the Vocal stem's energy**
  (RMS ratio 0.948; `work/_smoke/01_karaoke.json`), above `lead_energy_warn` 0.5. The share is
  energy (RMS ratio squared), as the s01 spec says "50 % of vocal energy".
- **2026-12-18, #5:** DeReverb BS-RoFormer (`anvuew/dereverb_bs_roformer` @ bd5c6b55,
  `dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt`, GPL-3.0) turns `work/_smoke/01_lead.wav` into
  `01_lead_dry.wav` (its `noreverb` output; same length and rate as the Lead, not silent). Torch peak
  1.3 GB, nvidia-smi 2.1 GB, 2.0 s. On the clip the Dry lead holds **0.735 of the Lead's energy**
  (RMS ratio 0.857; `work/_smoke/01_dereverb.json`). All four sep models are in; sep is done.
- **2026-12-18, #7:** `setup/misc.sh` builds `envs/misc` (Python 3.11, torch 2.8.0+cu128,
  onnxruntime-gpu 1.26.0: the last CUDA 12 build, running on torch's cu12 libraries; beat-this 1.1.0,
  pesto-pitch 2.0.1, librosa, soundfile, scipy, praatio, mutagen, pyphen; no eng-syl). Its smoke test
  (`setup/smoke/misc.py`, helpers in `misc_checks.py`, unit-tested) runs RMVPE ONNX (fails unless the
  session is on `CUDAExecutionProvider`) and PESTO on `work/_smoke/01_lead_dry.wav` at 10 ms →
  `05_f0.npz`, and Beat This! final0 (`dbn=False`) on the clip → `06_pulses.json` (smoke-only; the
  s06 output stays `06_beats.json`); it fails if the Beat This! checkpoint hash differs from PINS.md. On the clip:
  RMVPE 57.4 % voiced (median 291 Hz), PESTO 57.7 % (294 Hz); voicing agrees on 97.3 % of frames and
  98.9 % of frames voiced in both are within 50 cents. 30 Pulses, 8 Downbeats, Tempo 89.04 BPM, fit
  residual 8.7 ms. New `config.toml` [s05] `rmvpe_voicing = 0.35` (Scicom-intl's PTDB-TUG pick; RVC
  uses 0.03) and `pesto_voicing = 0.12`, both provisional until tuned on dev. RMVPE: nvidia-smi peak
  776 MiB (torch sees 0), 0.6 s; PESTO 367 / 766 MiB, 0.5 s; Beat This! 166 / 482 MiB, 0.6 s. The
  PESTO and Beat This! nvidia-smi peaks include the process's CUDA context and whatever onnxruntime
  still holds after RMVPE (they run in one process). The RMVPE model card's "bin 0 = 32.70 Hz" is
  wrong: RVC's mapping gives 31.70 Hz (PINS.md).
- **2026-12-18, #6:** `setup/asr.sh` builds `envs/asr` (Python 3.12, torch 2.8.0+cu128, qwen-asr
  0.0.6 with transformers 4.57.6, syncedlyrics 1.0.1, jiwer 4.0.0; torch SDPA, no flash-attn). Both
  models are fetched by `download_models.sh` at pinned revisions into `$VM_MODELS/hf/Qwen/`. Its smoke
  test (`setup/smoke/asr.py`, helpers in `asr_checks.py`, unit-tested) runs Qwen3-ASR-1.7B (bf16) on
  `work/_smoke/01_lead.wav` → `02_asr.json` (smoke-only): English, "Give me reasons we should be
  complete. You should be with him. I can't compete. You looked at me like I was someone else."
  Torch peak 4481 MiB, nvidia-smi 4824 MiB, 1.8–2.2 s. Qwen3-ForcedAligner-0.6B (bf16) aligns that
  text to the **Dry lead** (decided 2026-12-18 on the smoke clip: 8 instead of 17 of 24 zero-length Words on the Lead; provisional, not scored on dev)
  → `03_words.json`, the input for the hfa and notes smoke tests: 1917 / 3596 MiB, 0.7 s. ASR is
  ~2 s per 20 s of audio, so flash-attn is not added for now.
  **The aligner gives zero-length Words on singing** (80 ms classes + the package's `fix_timestamp`;
  `docs/forced-aligner-zero-length.md`). 8 of 24 get a span from `spread_collapsed`, a **provisional
  respan, not a final solution**; the investigation and the real fix are issue **#11, which blocks
  all further work** (#1, #8, #9, #10). New `config.toml` [eval] `fixture_language = "English"`.
- **2026-12-23, #30:** `eval/refresh.py` keeps the dev artifacts current (the CLAUDE.md rule):
  per dev Reference and step (separate, asr, lrclib, lines, the 8 word harness setups in
  `WORD_CONFIGS`, score) it lists missing / stale / current from the sidecars vs. `config.toml` +
  `setup/PINS.md` and input mtimes; `--run` regenerates in pipeline order, `--config` compares
  against another config (also passed to the subprocesses as `$VM_CONFIG`). Report in
  `work/_dev/refresh.json`. **`work/_test/` is now `work/_dev/`** (paths in `eval/word_results.csv`
  and the `.score.json` files rewritten). `01_separate.json` now records every model's checkpoint
  SHA-256 and the ASR cache its model pin; for the 84 existing songs both were backfilled from the
  pins (no PINS.md row ever changed; the checkpoints on disk were hashed and match). LRCLIB
  overrides live in `eval/lrclib_overrides.toml`; a song without lyrics gets
  `words/lrclib_missing.json` and is not retried until its query changes. First `--run`: lines and
  their word lists rebuilt for coldplay + kpop (their ASR cache was newer; scores identical), 120
  respan lists scored for the first time (identical to the plain lists), and 17 songs confirmed without
  LRCLIB lyrics (13 × 404, 3 other version, 1 unsynced: listed in the report as needing an override).
  A second `--run` does nothing.
- **2026-12-24, #31 (oracle text, part of #11):** chart lyrics as aligner input on all 84 dev
  References (`eval/chart_windows.py`, `eval/text_place.py`, `eval/oracle_text.py`; write-up in
  `docs/forced-aligner-zero-length.md`). Song mean `word_within_300ms`, Dry lead: perfect text in
  the 10 s windows (2a) gives MMS_FA 0.850 (+0.063 on the 76 songs of the current row) and Qwen
  0.708 (+0.060; +0.047 without Japanese); chart line times (2b, oracle) MMS_FA 0.872, Qwen 0.714;
  the whole song in one window MMS_FA 0.821, Qwen 0.186 (Qwen needs short windows). Qwen does not
  gain more than MMS_FA from perfect text (input for #29). WER vs. chart: ASR 0.185, LRCLIB 0.098
  (Japanese, over morae: 0.425 / 0.241).
  MMS_FA computes emissions in 30 s pieces above 60 s (`vm/ctc_core.py` `emission_chunks`).
  Oracle outputs are experiments: `eval/refresh.py` does not track them.

## Machine notes (2026-12-11)

- RTX 4080 16 GB, driver 620.85; git, git-lfs, ffmpeg, uv present.
- Not yet installed: Miniforge (conda/mamba), `hf` CLI – needed for phase 1.
