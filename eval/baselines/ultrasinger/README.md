# UltraSinger baseline

Phase 0 baseline: [UltraSinger](https://github.com/rakuri255/UltraSinger) at release `v0.0.13`
(commit in `setup/PINS.md`), default models, format 1.0.0, GPU. It is not a stage env and has no
`envs.toml` entry.

## Install

```sh
setup/ultrasinger.sh            # clone, uv venv (Python 3.12, CUDA 12.8 torch), import + smoke check
setup/ultrasinger.sh --skip-install   # checks only
```

The smoke check runs once on `[eval] fixture_audio` and skips if the clip is missing.

## Settings

| Setting | Value |
| --- | --- |
| Separation | Demucs `htdemucs` (default) |
| Transcription | WhisperX `large-v2` (default), float16, batch 16 |
| Pitch | SwiftF0 (default) |
| Hyphenation, key quantization | on (defaults) |
| `--format_version` | `1.0.0` |
| `--metadata_source` | `tags` (no MusicBrainz lookup; keeps runs offline and repeatable) |
| Model cache | `$VM_MODELS/ultrasinger/{hf,torch}` via `HF_HOME` / `TORCH_HOME` |

## Producing the baseline charts

Per Reference, with the audio named in its `meta.json` (or `eval/refs/<id>/audio.*`):

```sh
eval/baselines/ultrasinger/run.sh <audio> /tmp/us/<ref id>
uv run python eval/collect_ultrasinger.py /tmp/us/<ref id> <ref id>
```

`collect_ultrasinger.py` writes `eval/baselines/ultrasinger/<ref id>.txt` and **shifts every pitch
down 12**: UltraSinger numbers pitch as MIDI − 48, the project and the References as MIDI − 60.
Without it every note scores as an octave error (dry run: onset+pitch F1 0.005 → 0.19). It skips
the `[Karaoke].txt` UltraSinger writes next to the chart.

UltraSinger names its output folder and `#ARTIST`/`#TITLE` from the audio's tags; untagged audio
becomes `Unknown Artist - <file name>`. That does not affect scoring. MuseScore is not installed,
so the sheet-music step is skipped (harmless).

`run.sh` holds the exact command line (`UltraSinger.py -i <audio> -o <out>` plus the flags above)
and refuses to run without CUDA.

Then score: `uv run python eval/run.py --split dev --system ultrasinger` (and `--split test` once, at
the phase 0 gate).
