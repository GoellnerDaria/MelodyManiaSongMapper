# Melody Mania built-in AI baseline

Phase 0 baseline: the chart Melody Mania's own AI workflow makes from the audio alone. **Dev split
only, run once.** It is done by hand in the game; Voice Mapper never calls it.

## Run record (fill in when you do it)

| Field | Value |
| --- | --- |
| Date | |
| Melody Mania version | |
| Platform | |
| AI workflow / menu used | |
| Settings changed from default | |
| Edited the result by hand? | must be **no**: the baseline is the raw output |
| References run (ids) | |
| Notes | |

## Steps

1. List the dev References:
   `uv run python -c "import sys; sys.path.insert(0,'eval'); from run import load_refs; print([r['id'] for r in load_refs('dev')])"`
2. For each one, give Melody Mania the Reference's audio (`eval/refs/<id>/audio.*`, or the path in
   its `meta.json`) and **not** the Reference chart. The AI must start from audio only.
3. Save the generated chart, unedited, as `eval/baselines/melodymania/<ref id>.txt`. Only the
   `.txt` is needed: delete any audio the game copies next to it.
4. Fill in the run record above, then score:
   `uv run python eval/run.py --split dev --system melodymania`

## Check after scoring

- **Pitch numbering:** UltraSinger turned out to write MIDI − 48 instead of MIDI − 60, so every
  note scored as an octave error. If `octave_error_rate` comes out high (≳ 0.3), the same thing has
  probably happened here. Fix it the way `eval/collect_ultrasinger.py` does, then score again.
- **Format:** the harness reads `#VERSION:1.0.0` and older charts. If Melody Mania writes a newer
  version, check that `vm/ultrastar.py` parses it without errors before trusting the scores.
