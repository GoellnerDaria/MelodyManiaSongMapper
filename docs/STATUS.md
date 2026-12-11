# Status

| Phase | Goal | State |
| --- | --- | --- |
| 0 | Repo skeleton, orchestrator, eval harness, baselines | skeleton + harness done; baselines pending |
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
- References so far (3 of 12, all English, all dev by id hash; import with `eval/import_ref.py`):
  `joji-slow-dancing-in-the-dark` (USDB 25652), `olivia-rodrigo-robert-smith-whats-wrong-with-me`
  (USDB 32547; two singers on a solo chart, kept on purpose as a hard case, `notes` in meta.json), `conan-gray-yours`
  (own chart, no GAP header; stray `: 0` line removed before import, also
  in the `eval/refs_src/` copy; chart.txt keeps `#ARTIST:Conan Grey`, meta.json has the fix). EPIC – Suffering dropped
  (duet). Sync blocks record the charts as delivered (`gap_delta_ms: 0`); play each through once in
  Melody Mania to confirm. Originals are in `eval/refs_src/` (gitignored).
- Melody Mania built-in AI baseline: **dev split only**, once, under `eval/baselines/melodymania/`;
  record version and settings in its README.
- `eval/fixtures/short.wav` (20 s clip with singing): supplied by the user, gitignored; path in
  `config.toml` → `[eval] fixture_audio`.

## Machine notes (2026-12-11)

- RTX 4080 16 GB, driver 620.85; git, git-lfs, ffmpeg, uv present.
- Not yet installed: Miniforge (conda/mamba), `hf` CLI – needed for phase 1.
