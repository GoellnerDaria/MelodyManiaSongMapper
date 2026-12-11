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

- Reference set: add songs to `eval/refs/` (see its README). Needs the user's audio + USDB charts.
- UltraSinger baseline: install in its own env, run on the refs with format 1.0.0, put charts in
  `eval/baselines/ultrasinger/<ref id>.txt`, then `uv run python eval/run.py --split dev --system ultrasinger`.
- Melody Mania built-in AI baseline: same layout under `eval/baselines/melodymania/`.
- `eval/fixtures/short.wav` (20 s clip) for the phase 1 smoke tests.

## Machine notes (2026-12-11)

- RTX 4080 16 GB, driver 620.85; git, git-lfs, ffmpeg, uv present.
- Not yet installed: Miniforge (conda/mamba), `hf` CLI – needed for phase 1.
