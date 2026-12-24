# Voice Mapper – implementation and setup guide for Claude Code

Dec 11, 2026 · @Daria Göllner

This guide turns the [model research doc](https://claude.ai/artifact/WijKoe8UPh6VUNfshy7fEb) into a build plan that Claude Code can execute phase by phase. Each phase ends with a measurable gate on your reference set.

## Working with Claude Code

1. Create the repo, then put sections 3, 6 and 7 of this guide (exported as Markdown) into `CLAUDE.md` at the repo root. Claude Code reads it at the start of every session.
2. Run **one phase per session** (section 10 has the prompts). Start each with `/clear` so the context holds the guide, not stale output.
3. Let Claude Code do the environment work: cloning repos, writing `setup/*.sh`, debugging CUDA/version conflicts. Research repos break; that is the expected path, not a failure.
4. Never let a stage share a Python env with another research repo. If a repo needs an old torch, give it its own env.

### Rules to paste into CLAUDE.md

```markdown
## Project rules
- One stage = one script = one env. Stages talk only through files in work/<song-id>/.
- Every stage script: `python stages/sNN_name.py --work work/<id> [--force]`; skip if outputs exist.
- Every stage writes a JSON sidecar with model name, checkpoint hash, params and runtime.
- Load one GPU model at a time; free it (del + torch.cuda.empty_cache()) before exit.
- Never vendor model weights into git. Downloads go to $VM_MODELS (default ~/vm-models).
- Any change to a model or rule must be scored with `python eval/run.py` before and after; paste both scores in the commit message.
- Pin every dependency (uv.lock / conda env export). Record upstream repo commit hashes in setup/PINS.md.
```

## Prerequisites

Use Linux (or WSL2 on Windows) with a recent NVIDIA driver; several research repos assume Linux paths and build steps.

| Item | Requirement | Why |
| --- | --- | --- |
| GPU | NVIDIA, 16 GB VRAM | All inference fits; fine-tuning needs the tricks in section 9 |
| Driver | Recent enough for CUDA 12.x (`nvidia-smi` shows the max CUDA version) | Each env brings its own CUDA runtime via pip/conda wheels; no system CUDA toolkit needed |
| RAM | 32 GB recommended | Separation of long songs, DALI preprocessing |
| Disk | \~60 GB free | \~20 GB envs + checkpoints, rest for DALI audio and work folders |
| Tools | `git`, `git-lfs`, FFmpeg on PATH, [Miniforge](https://github.com/conda-forge/miniforge) (conda/mamba), [uv](https://docs.astral.sh/uv/), `huggingface-cli` | Mixed env managers: MFA is conda-only, SingMelody uses uv |
| Claude Code | Installed and logged in, run from the repo root | Section 10 |

```bash
sudo apt install -y git git-lfs ffmpeg build-essential
curl -LsSf https://astral.sh/uv/install.sh | sh
# Miniforge: see github.com/conda-forge/miniforge for the installer
pip install -U "huggingface_hub[cli]"
export VM_MODELS=~/vm-models  # add to ~/.bashrc
```

## Repository layout and stage contract

The orchestrator is plain Python with no ML dependencies; it only calls each stage's env Python as a subprocess.

```text
voice-mapper/
  CLAUDE.md
  vm.py                    # orchestrator CLI: vm.py run song.mp3 [--from s03] [--only s04]
  vm/                      # tiny shared lib: paths, json io, logging, TextGrid io (no torch)
  envs.toml                # stage -> python executable of its env
  stages/
    s00_ingest.py          # env: misc
    s01_separate.py        # env: sep
    s02_lyrics.py          # env: asr
    s03_align.py           # env: asr (Qwen aligner) + subprocess to env: sofa
    s04_notes.py           # env: notes (SingMelody) + subprocess to env: game
    s05_pitch.py           # env: misc
    s06_beats.py           # env: misc
    s07_chart.py           # env: misc (pure python + numpy)
    s08_write.py           # env: misc
  third_party/             # git clones, pinned commits (gitignored)
  setup/                   # one install script per env + PINS.md
  eval/                    # reference set, metrics, run.py
  train/                   # DALI/USDB data prep + fine-tune configs
  work/<song-id>/          # per-song artifacts (gitignored)
```

### Work folder files

| File | Written by | Content |
| --- | --- | --- |
| `00_meta.json` | s00 | artist, title, album, duration, sample rate, song id (hash of audio) |
| `00_mix.wav` | s00 | 44.1 kHz stereo decode of the input |
| `01_vocals.wav`, `01_instrumental.wav` | s01 | ensemble vocal stem + instrumental |
| `01_lead.wav`, `01_backing.wav` | s01 | karaoke split of the vocal stem |
| `01_lead_dry.wav` | s01 | dereverbed lead (the transcription input) |
| `02_lyrics.json` | s02 | lines: text, display text, optional start/end; source; ASR text; WER vs. source |
| `03_words.json` | s03 | words with start/end and confidence (Qwen aligner) |
| `03_alignment.TextGrid` | s03 | word + phone tiers (+ breath tier from HubertFA) |
| `04_notes.json` | s04 | per word: list of notes (onset, offset, midi float) from each model, plus the voted result |
| `05_f0.npz` | s05 | time, f0 Hz, confidence for RMVPE and PESTO |
| `06_beats.json` | s06 | Pulses, Downbeats, fitted Tempo, BPM, GAP, fit residual |
| `07_chart.json` | s07 | list of Tracks → Lines → Notes (beats, types, Syllables) and Line breaks; Repair counts; warnings |
| `<Artist> - <Title>.txt` + audio | s08 | UltraStar output |
| `log.txt`, `*.meta.json` | all | logs and per-stage sidecars |

### Stage contract

- CLI: `--work <dir>`, `--force`, `--device cuda|cpu`, plus stage-specific flags with defaults in `config.toml`.
- Exit code 0 only if all declared outputs exist. The orchestrator checks outputs, not logs.
- Stages never read files from a later stage. Stage 4 may read 05 only if the orchestrator runs s05 first; make the order `s00 s01 s02 s03 s05 s04 s06 s07 s08`.

## Environment setup

Six envs, one install script each in `setup/`. Commands below come from each repo's README as of this guide's date; Claude Code should pin the commit it actually installs in `setup/PINS.md`.

| Env | Stages | Python | Manager |
| --- | --- | --- | --- |
| `sep` | s01 | 3.11 | conda |
| `asr` | s02, s03a | 3.12 | conda |
| `hfa` | s03b | 3.10 | conda |
| `notes` | s04 SingMelody | per repo | uv |
| `game` | s04 GAME vote, training | 3.12 | conda |
| `misc` | s00, s05–s08, orchestrator | 3.11 | uv |

### sep – separation (ZFTurbo MSST)

MSST needs PyTorch 2.6 or newer with a matching torchaudio ([repo](https://github.com/ZFTurbo/Music-Source-Separation-Training)).

```bash
conda create -n vm-sep python=3.11 -y && conda activate vm-sep
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/ZFTurbo/Music-Source-Separation-Training third_party/msst
pip install -r third_party/msst/requirements.txt
# inference pattern (one call per model):
python third_party/msst/inference.py --model_type bs_roformer \
  --config_path <cfg.yaml> --start_check_point <model.ckpt> \
  --input_folder <in_dir> --store_dir <out_dir>
# ensembling: third_party/msst/ensemble.py (see docs/ensemble.md)
```

### asr – Qwen3-ASR + Qwen3-ForcedAligner

```bash
conda create -n vm-asr python=3.12 -y && conda activate vm-asr
pip install -U qwen-asr syncedlyrics jiwer
MAX_JOBS=4 pip install -U flash-attn --no-build-isolation   # optional
```

Use `Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="cuda:0")` and `Qwen3ForcedAligner.from_pretrained("Qwen/Qwen3-ForcedAligner-0.6B", ...)`; `aligner.align(audio, text, language)` returns items with `.text`, `.start_time`, `.end_time`. Timestamps cover up to 5 minutes per call, so align per section or per line ([repo](https://github.com/QwenLM/Qwen3-ASR)).

### hfa – HubertFA (singing phoneme alignment)

```bash
conda create -n vm-hfa python=3.10 -y && conda activate vm-hfa
git clone https://github.com/wolfgitpr/HubertFA third_party/hubertfa
pip install -r third_party/hubertfa/requirements_onnx.txt   # inference only
# input: <name>.wav + <name>.lab (space-separated phonemes) in one folder
python third_party/hubertfa/onnx_infer.py --onnx_path <model.onnx> \
  --wav_folder <segments_dir> --language en --np AP,EP
```

The English GTSinger checkpoint is a PyTorch checkpoint, so either run `infer.py` (needs `requirements.txt` with torch < 2.9) or export it to ONNX first. HubertFA's README gives no English dictionary details: have Claude Code generate the `.lab` phonemes from the stage-3a words with a CMUdict/G2P step and check the phoneme set against the checkpoint's config.

### notes – SingMelody

```bash
git clone https://github.com/pymaster17/SingMelody third_party/singmelody
cd third_party/singmelody && uv sync
export MELODY_CACHE_DIR=$VM_MODELS/singmelody   # weights auto-download here
uv run python transcribe_one.py --backend game song.wav song.TextGrid --out notes/
```

### game – openvpi GAME

```bash
conda create -n vm-game python=3.12 -y && conda activate vm-game
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu129
git clone https://github.com/openvpi/GAME third_party/game
pip install -r third_party/game/requirements.txt
# align notes to known word boundaries:
python third_party/game/infer.py align ...   # args per README
```

The README's tested setup is Python 3.12, PyTorch 2.8.0, CUDA 12.9, Lightning 2.6.1 ([repo](https://github.com/openvpi/GAME)). Pretrained weights are on the releases page.

### misc – ingest, pitch, beats, charting, writer

```bash
uv venv envs/misc --python 3.11 && source envs/misc/bin/activate
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install beat-this soundfile librosa numpy scipy onnxruntime-gpu pesto-pitch \
  pyphen eng-syl praatio mutagen
```

Beat This! API: `File2Beats(checkpoint_path="final0", device="cuda", dbn=False)` returns `(beats, downbeats)` ([repo](https://github.com/CPJKU/beat_this)). For RMVPE use the ONNX export ([Scicom-intl/rmvpe-onnx](https://huggingface.co/Scicom-intl/rmvpe-onnx)) under onnxruntime, so this env needs no RVC code.

### Smoke test per env

Each `setup/<env>.sh` ends by running its stage on `eval/fixtures/short.wav` (a 20 s clip you own) and asserting the outputs exist. Claude Code fixes the env until all six pass.

## Model checkpoints

Download everything into `$VM_MODELS/<name>/` with `setup/download_models.sh`, and record each file's SHA-256 in `setup/PINS.md`. Every separation checkpoint needs its matching YAML config from the same repo.

| Stage | Model | Source | License | Target folder |
| --- | --- | --- | --- | --- |
| s01 | BS-RoFormer HyperACE v2 (vocals) | [pcunwa/BS-Roformer-HyperACE](https://huggingface.co/pcunwa/BS-Roformer-HyperACE) | none stated | `sep/hyperace_v2_voc/` |
| s01 | Mel-Band RoFormer deux | [becruily/mel-band-roformer-deux](https://huggingface.co/becruily/mel-band-roformer-deux) | CC-BY-NC-4.0 | `sep/becruily_deux/` |
| s01 | BS-RoFormer karaoke | [becruily/bs-roformer-karaoke](https://huggingface.co/becruily/bs-roformer-karaoke) (or anvuew's) | none stated | `sep/karaoke/` |
| s01 | DeReverb BS-RoFormer | [anvuew/deverb\_bs\_roformer](https://huggingface.co/anvuew/deverb_bs_roformer) | see card | `sep/dereverb/` |
| s02 | Qwen3-ASR-1.7B | `Qwen/Qwen3-ASR-1.7B` (HF cache) | Apache-2.0 | HF cache |
| s03a | Qwen3-ForcedAligner-0.6B | `Qwen/Qwen3-ForcedAligner-0.6B` | Apache-2.0 | HF cache |
| s03b | HubertFA GTSinger | [Silasimo/HubertFA-GTSinger](https://huggingface.co/Silasimo/HubertFA-GTSinger) | CC-BY-NC-SA-4.0 | `hfa/gtsinger/` |
| s03b alt | SOFA SynthGT (English) | [Silasimo/SOFA-SynthGT](https://huggingface.co/Silasimo/SOFA-SynthGT) | CC-BY-NC-SA-4.0 | `sofa/synthgt/` |
| s04 | SingMelody `game-multilingual-singlestep-v1` | [pymaster/SingMelody](https://huggingface.co/pymaster/SingMelody) (auto) | MIT | `singmelody/` via `MELODY_CACHE_DIR` |
| s04 | GAME Large | openvpi/GAME releases or [ONNX mirror](https://huggingface.co/aaatmy/game-large-onnx) | CC-BY-NC-SA-4.0 | `game/large/` |
| s05 | RMVPE ONNX | [Scicom-intl/rmvpe-onnx](https://huggingface.co/Scicom-intl/rmvpe-onnx) | MIT | `rmvpe/` |
| s05 | PESTO | bundled with `pesto-pitch` | open | – |
| s06 | Beat This! `final0` | auto-download by `beat-this` | MIT | package cache |

```bash
hf download pcunwa/BS-Roformer-HyperACE --local-dir $VM_MODELS/sep/hyperace_v2_voc
hf download becruily/mel-band-roformer-deux --local-dir $VM_MODELS/sep/becruily_deux
hf download becruily/bs-roformer-karaoke --local-dir $VM_MODELS/sep/karaoke
hf download anvuew/deverb_bs_roformer --local-dir $VM_MODELS/sep/dereverb
hf download Silasimo/HubertFA-GTSinger --local-dir $VM_MODELS/hfa/gtsinger
hf download aaatmy/game-large-onnx --local-dir $VM_MODELS/game/large
hf download Scicom-intl/rmvpe-onnx --local-dir $VM_MODELS/rmvpe
```

Some repos hold several checkpoints (HyperACE has vocal and instrumental variants). Have Claude Code list each repo's files first and pick the vocal v2 file explicitly.

## Stage specs (s00–s06)

Each spec lists the steps, the outputs, and the checks that should raise a warning in `07_chart.json`.

### s00 – Ingest

1. Read tags (mutagen) for artist, title, album, duration; allow CLI overrides.
2. Decode to `00_mix.wav`, 44.1 kHz stereo float32 (FFmpeg).
3. Song id = first 12 hex chars of the SHA-256 of the decoded audio.

### s01 – Separation

1. Run HyperACE v2 voc and becruily deux on `00_mix.wav` (overlap 2–4, training chunk size).
2. Average the two vocal waveforms → `01_vocals.wav`; instrumental = mix − vocals, or deux's instrumental stem (A/B on the reference set).
3. Karaoke model on `01_vocals.wav` → `01_lead.wav`, `01_backing.wav`.
4. Dereverb on lead → `01_lead_dry.wav`. Flag `--no-dereverb` keeps it switchable for evaluation.
5. Check: lead RMS vs. vocals RMS; if lead holds < 50 % of vocal energy, warn "possible duet or karaoke-model failure".

### s02 – Lyrics

1. Query LRCLIB `/api/get` (artist, title, album, duration ± 2 s), then `syncedlyrics.search(..., enhanced=True)`. Keep word-level times if present.
2. Run Qwen3-ASR-1.7B on `01_lead.wav` and on `00_mix.wav`; keep both texts.
3. Normalize for comparison (lowercase, strip punctuation, numbers to words) and compute WER of each ASR text vs. the fetched lyrics.
4. Expand collapsed repeats ("x2", missing repeated choruses) by aligning fetched lines to the ASR word sequence.
5. No lyrics found → use the better ASR transcript and set `source: "asr"`, warning "lyrics transcribed – review". WER > 35 % vs. fetched lyrics → warn "lyrics may be a different version".

### s03 – Alignment

1. **Words (asr env):** Qwen3-ForcedAligner on `01_lead.wav`, per line or per ≤ 4-minute window, seeded by LRCLIB/word times. Output `03_words.json`.
2. **Phonemes (hfa env):** cut the lead per word (± 80 ms pad), write `.lab` from G2P, run HubertFA; constrain phones to the word span. Output phone + breath tiers.
3. Write `03_alignment.TextGrid` with tiers `words`, `phones`, `breaths` (praatio).
4. Checks: words shorter than 40 ms or longer than 8 s, or gaps where RMVPE shows strong voicing but no word → warning.
5. Fallback flag `--aligner mfa` keeps MFA usable for unsupported languages.

### s05 – Pitch (run before s04)

1. RMVPE (ONNX) and PESTO on `01_lead_dry.wav`, 10 ms hop. Save both with confidences in `05_f0.npz`.
2. Agreement mask: both voiced and within 50 cents. Octave-flag mask: difference within 12 ± 0.5 semitones.

### s04 – Notes

1. SingMelody (notes env) with `03_alignment.TextGrid` and `01_lead_dry.wav` → notes per word.
2. GAME `infer.py align` (game env) on the same word boundaries → second set of notes.
3. Vote per word: same note count and pitches within 0.5 semitone → accept. Otherwise choose the candidate whose notes best match the RMVPE/PESTO agreement f0 (median per note), tie → SingMelody.
4. Store both candidates plus the voted result and a per-word confidence in `04_notes.json`.

### s06 – Beats and BPM

1. Beat This! `final0`, `dbn=False`, on `00_mix.wav` → Pulses and Downbeats (see `GLOSSARY.md`: a Pulse is a musical beat, a Beat is the UltraStar sixteenth-note unit).
2. Least-squares fit of Pulse index → time; Tempo = 60 / slope; residual RMS = stability.
3. Tempo octave: for BPM = 0.5×, 1×, 2× Tempo, snap all note onsets to a 1/16 grid and keep the tempo with the lowest median snap error.
4. Residual RMS > 30 ms → warning "tempo drifts"; fit per section and report.
5. GAP = time of the grid's beat 0, chosen as the last grid beat before the first note, in ms.

## Charting rules and UltraStar writer (s07–s08)

s07 works on a list of Tracks and runs every rule (line breaks, golden share, key estimate) per Track. v1 produces exactly one Track (the Lead); the list keeps duets possible later. All thresholds live in `config.toml` so the evaluation grid search in section 8 can tune them.

### s07 – Charting, in this order

1. **Syllables:** vowel phones per word from the `phones` tier = syllable count. Spell-split with `eng_syl` (English) or `pyphen` (others); if counts differ, re-split the spelling to match the phone count.
2. **Notes → syllables:** each note goes to the syllable whose vowel span it overlaps most; extra notes on one syllable get `~`. Only Words of the final lyric text are charted; ad-libs outside it are not.
   **Repairs** – a Chart never contains text without a Note. Per Syllable, stop at the first step that works:
   1. The Syllable has ≥ 1 Note → done.
   2. *Split:* take the Note with the largest overlap with the Syllable's span (or the nearest Note in time if none overlaps) and split it at the Syllable boundary; both pieces keep the pitch. Only if both pieces are ≥ 1 beat.
   3. *Merge within Word:* append the Syllable's text to the adjacent Syllable of the same Word whose Note is closer in time (tie → previous).
   4. *Create:* if the whole Word has no Note and its aligned span is ≥ 1 beat, create a Note over the span: median f0 pitch if voiced, else a Rap note (`R`).
   5. *Merge across Words:* if the Word's span is < 1 beat, attach its text to the previous Word's last Note (first Word of a Line → the next Word).

   Syllable boundaries come from phone timings when the aligner gives them, else the Word span is split in proportion to each Syllable's vowel count. Count each Repair step per song; the counts go to `07_chart.json`, `report.json` and eval. A Repair rate above `repair_warn_rate` raises a warning.
3. **Octave fix:** if a note's pitch differs from the median agreement f0 by \~12 semitones, take the f0 octave; if a note jumps > 12 semitones from both neighbours and f0 is unsure, pull it toward the neighbours.
4. **Key-aware rounding:** estimate the key from the duration-weighted pitch histogram; round pitches within 0.3 semitone of a boundary toward the scale.
5. **Grid:** beat length = 15 / BPM seconds; `beat = round((t_ms − GAP) / (15000 / BPM))`; pitch = MIDI − 60.
6. **Clean:** min length 1 beat; no overlaps (trim the earlier note); merge same-pitch notes inside one syllable; drop notes < 60 ms unless they carry a whole word.
7. **Line breaks:** LRCLIB lines first; else breaths (s03); else pauses > `line_gap_beats`; cap line length at `max_words_per_line`. Put the `-` beat in the gap middle.
8. **Note types:** `*` golden for the top `golden_share` (default 7 %) of notes by length × pitch stability; `R` (Rap note) where both f0 trackers are unvoiced but words exist. Voice Mapper never writes `F` or `G` in v1 (the parser still reads them).
9. **Warnings:** collect all stage warnings plus low-confidence words into `07_chart.json`.

### s08 – Writer

- Target `#VERSION:1.0.0`; flag `--format 1.1.0` adds `#AUDIO`, `#VOCALS`, `#INSTRUMENTAL`.
- Write UTF-8 without BOM, `\n` line endings, `E` as the last line.
- Copy `00_mix` as `<Artist> - <Title>.mp3` (or .ogg), plus vocals/instrumental files for 1.1.0.
- Text: last syllable of each word carries the trailing space.
- One Track → plain notes; more than one Track → `P1`/`P2` sections (duets; not produced in v1).
- Write `report.json` with warnings, lyrics source, WER, tempo residual, Repair counts and per-line confidence.

```text
#VERSION:1.0.0
#TITLE:Song Title
#ARTIST:Artist
#MP3:Artist - Song Title.mp3
#BPM:120
#GAP:12345
#LANGUAGE:English
#CREATOR:Voice Mapper (auto)
: 0 4 5 Ne
: 4 2 7 ver 
- 10
: 12 3 5 gon
: 15 3 4 na 
E
```

- **Round-trip test:** a parser in `vm/ultrastar.py` reads the written file back; unit tests check that beats increase, notes never overlap and every line ends correctly.

## Evaluation harness

Build this before any model work: every later phase is accepted or rejected by `eval/run.py`.

### Reference set

- 30–50 songs you own, each with a high-quality USDB chart: mixed tempo, ballads, rap, at least 5 German and 5 non-English/German songs; live recordings only if a matching chart exists. Solo songs only (no duets) in v1.
- Start with 12 References to pass the phase 0 gate; grow to 30+ before the phase 3 gate.
- Store as `eval/refs/<id>/{audio, chart.txt, meta.json}`; audio stays outside git.
- Pick the audio release the USDB chart was synced to, so fixing is usually a GAP change only (radio edit vs. album version can cut whole sections).
- Fix each reference chart's GAP/BPM by hand in an editor and play it through once in Melody Mania; record the changes in `meta.json` → `sync` (see `eval/refs/README.md`). No automatic sync script; a later tool may only *suggest* an offset for a human to confirm.
- Split 70/30 into `dev` (for tuning) and `test` (scored only at phase gates).

### Metrics (`eval/metrics.py`)

| Area | Metric | Tool |
| --- | --- | --- |
| Lyrics | WER vs. reference text (normalized) | `jiwer` |
| Word timing | Mean absolute word-onset error, % within 300 ms | own code |
| Notes | Onset F1 (±50 ms), onset+pitch F1, onset+pitch+offset F1, octave-error rate | `mir_eval.transcription` |
| Grid | BPM match within 1 % (allowing ×2 / ×0.5), GAP error ms | own code |
| Chart | Line-break F1 (±1 beat), golden-note overlap | own code |
| Overall | Simulated score: sing the reference melody into the chart's scoring rules | own code (stretch goal) |

### Run modes

- `python eval/run.py --split dev --stages s03-s08` reuses cached earlier stages, so a rule tweak reruns in minutes.
- Results append to `eval/results.csv` with the git hash and config hash; `eval/compare.py A B` prints per-metric deltas and per-song regressions.
- Baselines scored once at phase 0: UltraSinger (forced to format 1.0.0) and Melody Mania's built-in AI workflow.

## Fine-tuning the note model (DALI + USDB)

Fine-tune GAME first (documented training pipeline), then port the recipe to SingMelody's conditional mode. Expect this to be the largest single accuracy gain.

### Data

1. **DALI v2:** 7,756 songs of karaoke-derived notes and lyrics. Annotations are on [Zenodo](https://zenodo.org/records/3576083) as a restricted dataset (request access); audio comes from YouTube links via the [DALI tools](https://github.com/gabolsgabs/DALI). Expect some dead links.
2. **USDB:** your own downloaded charts + matching audio, excluding every song in `eval/refs`.
3. **Preprocess with your own pipeline:** run s00–s03 and s05 on each song, so training audio matches inference audio (separated, dereverbed lead).
4. **Clean:** compute median (chart pitch − RMVPE pitch) per song; a constant 12-semitone offset → shift; a scattered offset → drop. Drop songs whose chart onsets miss the aligned words by > 300 ms median.
5. Convert to GAME's `index.csv` format (name, notes, durations, optional language) and slice into ≤ 15 s segments at line breaks.

### Training within 16 GB

GAME's default config (\~50M params) uses about 20 GB of GPU memory ([repo](https://github.com/openvpi/GAME)), so change:

- batch size halved, gradient accumulation ×2 (same effective batch);
- bf16 mixed precision (`precision: bf16-mixed` in Lightning);
- shorter maximum segment length if still out of memory;
- start from the released GAME Large weights, low learning rate, and hold out 5 % of DALI as validation.

If it still does not fit, rent a 24 GB+ GPU for the training run only; inference stays local.

### Acceptance

The fine-tuned model replaces the released one only if onset+pitch F1 on `eval` dev improves and no song's octave-error rate rises.

## Phased roadmap with Claude Code prompts

Run the phases in order; each prompt assumes `CLAUDE.md` holds this guide. Do not start a phase until the previous gate passes.

| Phase | Goal | Gate |
| --- | --- | --- |
| 0 | Repo skeleton, orchestrator, eval harness, baselines | `eval/run.py` scores UltraSinger on dev |
| 1 | Six envs + all checkpoints | All six smoke tests pass |
| 2 | End-to-end MVP | Every dev song yields a file Melody Mania opens |
| 3 | Voting, octave fixes, grid fit | Note onset+pitch F1 beats UltraSinger on dev |
| 4 | Charting rules + threshold tuning | Line-break F1 and golden overlap improve; test split checked once |
| 5 | Fine-tune on DALI + USDB | Onset+pitch F1 up, octave errors not up |
| 6 | Packaging (CLI, optional ONNX) | Fresh-machine install from scripts works |
| 7 | GUI integration | To be set in its grilling session |
| 8 | Built-in chart editor (fix charts without external tools) | To be set in its grilling session |

### Phase 0

```text
Read CLAUDE.md. Create the repo layout from "Repository layout and stage contract":
vm.py orchestrator (run/--from/--only, output checks, logging), vm/ shared lib,
envs.toml, config.toml, and eval/ with metrics.py, run.py, compare.py as specified
in "Evaluation harness". Write unit tests for metrics with tiny synthetic charts.
Then install UltraSinger in its own env, run it on eval/refs (format 1.0.0) and
record baseline scores. Stop and show me the baseline table.
```

### Phase 1

```text
Implement setup/<env>.sh for sep, asr, hfa, notes, game, misc exactly as in
"Environment setup", and setup/download_models.sh from "Model checkpoints".
Clone third_party repos at their current HEAD and record commits + file SHA-256s
in setup/PINS.md. Each script ends with a smoke test on eval/fixtures/short.wav.
Debug until all six pass. Report VRAM peak per stage (torch.cuda.max_memory_allocated
or nvidia-smi sampling) in setup/VRAM.md.
```

### Phase 2

```text
Implement stages s00-s08 per "Stage specs" and "Charting rules", but MVP only:
s01 single model (HyperACE) + karaoke, no ensemble; s04 SingMelody only;
s07 steps 1, 2, 5, 6, 7 only. Run the full dev split, fix crashes, then
run eval and compare against the baseline. Show me per-song failures.
```

### Phase 3

```text
Add: s01 ensemble + dereverb switch, s05 PESTO, s04 GAME vote, s06 regression
grid fit with tempo-octave choice, s07 octave fix + key-aware rounding.
Add each change as its own commit with before/after eval scores on dev.
Revert any change that does not improve its target metric.
```

### Phase 4

```text
Implement s07 steps 3, 4, 8, 9 and the breath-based line breaks. Then write
eval/tune.py: grid search over config.toml thresholds on dev (cache s00-s06).
Apply the best config, run the test split once, and report dev vs. test.
```

### Phase 5

```text
Follow "Fine-tuning the note model". Build train/prepare_dali.py and
train/prepare_usdb.py (exclude eval songs), the cleaning step, and GAME index.csv
export. Fine-tune GAME within 16 GB (bf16, half batch, grad accumulation).
Evaluate on dev; if it wins, port the recipe to SingMelody's conditional mode.
```

### Phase 6

```text
Add `vm.py doctor` (checks envs, models, GPU), a one-command installer that
runs setup/*.sh, and a README. Optional: export GAME/SingMelody networks to ONNX
and verify outputs against PyTorch on the dev split. Ship download scripts,
never weights (several are CC-BY-NC).
```

### Phase 7

GUI integration. Scope, design and gate are not set yet: grill them at the start of the phase,
then write the prompt here.

### Phase 8

A built-in editor for fixing a generated chart (lyrics, timing, pitch, line breaks, GAP/BPM)
inside Voice Mapper, so no external tool such as UltraSinger or a separate UltraStar editor is
needed. Scope, design and gate are not set yet: grill them at the start of the phase, then write
the prompt here.

## Sources

- [Model research doc](https://claude.ai/artifact/WijKoe8UPh6VUNfshy7fEb) (benchmarks and model choices behind this guide)
- [ZFTurbo Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)
- [Qwen3-ASR and Qwen3-ForcedAligner](https://github.com/QwenLM/Qwen3-ASR)
- [HubertFA](https://github.com/wolfgitpr/HubertFA) · [HubertFA-GTSinger checkpoint](https://huggingface.co/Silasimo/HubertFA-GTSinger)
- [SingMelody weights](https://huggingface.co/pymaster/SingMelody) · [openvpi GAME](https://github.com/openvpi/GAME) · [GAME Large ONNX](https://huggingface.co/aaatmy/game-large-onnx)
- [Beat This!](https://github.com/CPJKU/beat_this) · [RMVPE ONNX](https://huggingface.co/Scicom-intl/rmvpe-onnx)
- [DALI dataset tools](https://github.com/gabolsgabs/DALI) · [DALI on Zenodo](https://zenodo.org/records/3576083)
- [UltraSinger](https://github.com/rakuri255/UltraSinger)
