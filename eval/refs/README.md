# Reference set

30–50 songs you own, each with a high-quality USDB chart: mixed tempo, ballads, rap, ≥ 5 German,
≥ 5 other non-English songs; live recordings only if a matching chart exists. **Solo songs only**
(no duet charts) in v1. Start with 12 to pass the phase 0 gate, grow to 30+ before the phase 3 gate.
See "Evaluation harness" in docs/voice-mapper-guide.md and the terms in GLOSSARY.md.

```text
eval/refs/<id>/
  chart.txt     # Reference chart, GAP/BPM fixed against *this* audio
  meta.json     # see below
  audio.mp3     # gitignored; or set "audio": "/abs/path.mp3" in meta.json
```

## Fixing a Reference chart

1. **Choose the audio to match the chart**, not the other way round. USDB charts often name the
   release or video they were synced to; using that exact version usually turns the fix into a GAP
   change. A radio edit vs. album version can cut whole sections, which no GAP/BPM change fixes.
2. Fix GAP (and BPM if needed) by hand in an editor (Melody Mania's song editor or Yass Reloaded),
   then play it through once in Melody Mania.
3. Record what you changed in `meta.json` → `sync`. A large change marks a less reliable
   Reference; `compare.py` flags it next to the song.

## meta.json

```json
{"artist": "...", "title": "...", "album": "...", "split": "dev",
 "audio": "/abs/path.mp3",
 "sync": {"method": "manual", "usdb_id": 12345,
          "audio_release": "Album version, 2011 remaster",
          "gap_delta_ms": -340, "bpm_old": 300.0, "bpm_new": 300.0,
          "retimed": ["chorus 2"]}}
```

`sync` is required: `eval/run.py` refuses a Reference without a complete `sync` block.
`retimed` is a list of re-timed sections (empty if none). `split` and `audio` are optional.
Songs without `"split"` are assigned 70/30 dev/test by a hash of the id. Score `test` only at phase gates.
