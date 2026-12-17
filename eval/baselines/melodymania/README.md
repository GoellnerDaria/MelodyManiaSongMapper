# Melody Mania built-in AI baseline

The chart Melody Mania's own AI workflow makes from the audio alone. **Optional, not a gate
requirement:** every phase gate compares against UltraSinger only. This baseline answers a practical
question instead: is Voice Mapper better than the mapper you already have in the game?

**Run it once, by hand, on the 15 dev References in [`subset.txt`](subset.txt)**, chosen for
variety (ballad, rock, metal, rap, electronic, Japanese, German, French, Latin, a two-singer hard
case). That is enough for a rough better/worse answer, and it is quicker by hand than writing UI
automation (the game has no command line). Do it before the phase 3 gate; Voice Mapper never calls it.

## Run record (fill in when you do it)

| Field | Value |
| --- | --- |
| Date | |
| Melody Mania version | |
| Platform | |
| AI workflow / menu used | |
| Settings changed from default | |
| Edited the result by hand? | must be **no**: the baseline is the raw output |
| References run (ids) | `subset.txt` (all 15, or list the ones done) |
| Notes | |

## Steps

1. Take the References listed in `subset.txt`.
2. For each one, give Melody Mania the Reference's audio (`eval/refs/<id>/audio.*`, or the path in
   its `meta.json`) and **not** the Reference chart. The AI must start from audio only.
3. Save the generated chart, unedited, as `eval/baselines/melodymania/<ref id>.txt`. Only the
   `.txt` is needed: delete any audio the game copies next to it.
4. Fill in the run record above, then score both systems on the same songs:
   `uv run python eval/run.py --split dev --system melodymania --songs @eval/baselines/melodymania/subset.txt`
   `uv run python eval/run.py --split dev --system ultrasinger --songs @eval/baselines/melodymania/subset.txt`
   and compare the two runs with `eval/compare.py`.

## Check after scoring

- **Pitch numbering:** UltraSinger turned out to write MIDI − 48 instead of MIDI − 60, so every
  note scored as an octave error. If `octave_error_rate` comes out high (≳ 0.3), the same thing has
  probably happened here. Fix it the way `eval/collect_ultrasinger.py` does, then score again.
- **Format:** the harness reads `#VERSION:1.0.0` and older charts. If Melody Mania writes a newer
  version, check that `vm/ultrastar.py` parses it without errors before trusting the scores.
