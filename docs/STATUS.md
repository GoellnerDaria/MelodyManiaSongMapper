# Status

| Phase | Goal | State |
| --- | --- | --- |
| 0 | Repo skeleton, orchestrator, eval harness, baselines | **gate met 2026-12-17**: UltraSinger scored on dev and test (once); Melody Mania subset optional, open |
| 1 | Six envs + all checkpoints | – |
| 2 | End-to-end MVP | – |
| 3 | Voting, octave fixes, grid fit | – |
| 4 | Charting rules + threshold tuning | – |
| 5 | Fine-tune on DALI + USDB | – |
| 6 | Packaging | – |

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
  fails: WhisperX has no Latin align model. Dev score, run `20261217-170558_ultrasinger_dev`, 83/84:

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

## Machine notes (2026-12-11)

- RTX 4080 16 GB, driver 620.85; git, git-lfs, ffmpeg, uv present.
- Not yet installed: Miniforge (conda/mamba), `hf` CLI – needed for phase 1.
