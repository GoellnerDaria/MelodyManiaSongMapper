# Voice Mapper – CLAUDE.md

Voice Mapper turns a song (audio file) into an UltraStar chart (`#VERSION:1.0.0`) for Melody Mania.
The full build plan lives in `docs/voice-mapper-guide.md` (environment setup, model checkpoints,
evaluation harness, fine-tuning, phased roadmap with per-phase prompts). Read the relevant section
there when a phase prompt refers to it by name.

Work one roadmap phase per session. Current phase status is tracked in `docs/STATUS.md`.

## Project rules
- One stage = one script = one env. Stages talk only through files in work/<song-id>/.
- Every stage script: `python stages/sNN_name.py --work work/<id> [--force]`; skip if outputs exist.
- Every stage writes a JSON sidecar with model name, checkpoint hash, params and runtime.
- Load one GPU model at a time; free it (del + torch.cuda.empty_cache()) before exit.
- Never vendor model weights into git. Downloads go to $VM_MODELS (default ~/vm-models).
- Any change to a model or rule must be scored with `python eval/run.py` before and after; paste both scores in the commit message.
- Dev artifacts track the project state: once a stage (or a model or setting in it) is finished and scored, regenerate its outputs and everything downstream for every dev Reference. Stale outputs are found from the stage sidecars (model, checkpoint hash, params), not by hand: `uv run python eval/refresh.py` lists missing/stale/current per step and song, `--run` regenerates them (dev References live in `work/_dev/<id>/`). The test split stays untouched until phase gates.
- Pin every dependency (uv.lock / `setup/<env>.freeze.txt`; all envs are uv, see docs/adr/0001). Record upstream repo commit hashes in setup/PINS.md.
- The repo root is this folder (the guide calls it `voice-mapper/`).
- Dev tooling (orchestrator, eval, tests) runs from the root uv project: `uv run pytest`, `uv run python vm.py ...`.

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
    s03_align.py           # env: asr (Qwen aligner) + subprocess to env: hfa
    s04_notes.py           # env: notes (openvpi/GAME code: SingMelody + GAME-1.0-large checkpoints)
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

1. **Words (asr env):** Qwen3-ForcedAligner on `01_lead_dry.wav`, per line or per ≤ 4-minute window, seeded by LRCLIB/word times. Output `03_words.json`. The Dry lead instead of `01_lead.wav` is provisional (decided 2026-12-18 on the smoke clip only: 8 instead of 17 of 24 zero-length Words; not yet scored on dev). The aligner gives zero-length Words on singing; until issue #11 settles the method, they get a span by a **provisional respan, not a final solution** (`docs/forced-aligner-zero-length.md`).
2. **Phonemes (hfa env):** cut the lead per word (± 80 ms pad), write `.lab` from G2P, run HubertFA; constrain phones to the word span. Output phone + breath tiers.
3. Write `03_alignment.TextGrid` with tiers `words`, `phones`, `breaths` (praatio).
4. Checks: words shorter than 40 ms or longer than 8 s, or gaps where RMVPE shows strong voicing but no word → warning.
5. Fallback flag `--aligner mfa` keeps MFA usable for unsupported languages.

### s05 – Pitch (run before s04)

1. RMVPE (ONNX) and PESTO on `01_lead_dry.wav`, 10 ms hop. Save both with confidences in `05_f0.npz`.
2. Agreement mask: both voiced and within 50 cents. Octave-flag mask: difference within 12 ± 0.5 semitones.

### s04 – Notes

1. SingMelody checkpoint via openvpi/GAME `infer.py align --nsteps 1` (notes env; our wrapper, see docs/adr/0002) with the word tier of `03_alignment.TextGrid` and `01_lead_dry.wav` → notes per word.
2. GAME-1.0-large via the same `infer.py align` on the same word boundaries → second set of notes.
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

## Agent skills

### Issue tracker

Issues live in GitHub Issues for GoellnerDaria/MelodyManiaSongMapper, via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Label names: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-pair-debug` (local addition: human + agent pair session, mainly debugging), `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.
