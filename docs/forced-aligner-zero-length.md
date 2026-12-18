# Qwen3-ForcedAligner: zero-length Words on singing

Found 2026-12-18 while building the asr env (#6). Investigation and real fix: GitHub issue #11.

## Behavior

Qwen3-ForcedAligner-0.6B (`qwen-asr==0.0.6`, bf16 and fp32 alike) gives many Words with
start = end on sung audio. On `eval/fixtures/short.wav` (Joji – Slow Dancing In The Dark, 20 s),
with the ASR text "Give me reasons we should be complete. You should be with him. I can't compete.
You looked at me like I was someone else." (24 Words):

| Input | Zero-length Words |
| --- | --- |
| `01_lead.wav` (Lead) | 17 / 24 |
| `01_lead_dry.wav` (Dry lead) | 8 / 24 (7 when peak-normalized) |
| `00_mix` (`short.wav`) | 13 / 24 |
| Lead, peak-normalized to 0.9 | 17 / 24 (no change) |
| Lead / Dry lead with 1 s silence padded | 13 / 24, 14 / 24 (worse) |

## Cause

Both sit in `qwen_asr/inference/qwen3_forced_aligner.py`:

1. **80 ms classes.** The model predicts each Word's start and end as a class of 80 ms
   (`timestamp_segment_time: 80` in the checkpoint's `config.json`). Start and end in the same
   class → start = end (e.g. "be" 9.04–9.04).
2. **The package's repair.** On singing the 48 raw times (start + end per Word) are not in order.
   `fix_timestamp` keeps the longest non-decreasing subsequence; a run of 1–2 out-of-order values is
   **copied from the nearest kept neighbour** (→ start = end), a run of ≥ 3 is **interpolated
   evenly** between the neighbours (so "reasons" and "we" are both exactly 0.336 s: invented, not
   measured).

## Raw vs. fixed times, Dry lead

"Model" = the raw predicted times; "fixed" = after `fix_timestamp`. The Dry lead and Lead share the
timeline of `short.wav`.

| # | Word | model start | model end | fixed start | fixed end | zero-length cause |
|---|---|---|---|---|---|---|
| 1 | Give | 13.44 | 13.76 | 2.96 | 2.96 | fix: out-of-order value snapped to a neighbour |
| 2 | me | 2.96 | 3.04 | 2.96 | 3.04 |  |
| 3 | reasons | 2.96 | 15.68 | 3.38 | 3.71 |  |
| 4 | we | 8.96 | 0.00 | 4.05 | 4.38 |  |
| 5 | should | 4.72 | 4.96 | 4.72 | 4.96 |  |
| 6 | be | 8.96 | 5.04 | 4.96 | 5.04 |  |
| 7 | complete | 5.44 | 6.24 | 5.44 | 6.24 |  |
| 8 | You | 8.24 | 8.48 | 8.24 | 8.48 |  |
| 9 | should | 8.80 | 8.96 | 8.80 | 8.96 |  |
| 10 | be | 9.04 | 9.04 | 9.04 | 9.04 | model: start and end in the same 80 ms bin |
| 11 | with | 8.96 | 11.92 | 9.04 | 9.68 |  |
| 12 | him | 9.68 | 10.40 | 9.68 | 9.68 | fix: out-of-order value snapped to a neighbour |
| 13 | I | 9.76 | 11.84 | 9.76 | 9.76 | fix: out-of-order value snapped to a neighbour |
| 14 | can't | 10.32 | 10.40 | 10.32 | 10.40 |  |
| 15 | compete | 10.80 | 11.92 | 10.80 | 10.80 | fix: out-of-order value snapped to a neighbour |
| 16 | You | 11.04 | 11.84 | 11.04 | 11.84 |  |
| 17 | looked | 13.68 | 14.16 | 11.84 | 13.44 |  |
| 18 | at | 13.44 | 11.92 | 13.44 | 13.44 | fix: out-of-order value snapped to a neighbour |
| 19 | me | 13.52 | 11.92 | 13.52 | 13.52 | fix: out-of-order value snapped to a neighbour |
| 20 | like | 13.60 | 15.12 | 13.60 | 15.12 |  |
| 21 | I | 15.12 | 11.92 | 15.12 | 15.12 | fix: out-of-order value snapped to a neighbour |
| 22 | was | 15.60 | 15.68 | 15.60 | 15.68 |  |
| 23 | someone | 15.68 | 17.36 | 15.68 | 17.36 |  |
| 24 | else | 16.48 | 17.60 | 17.36 | 17.60 |  |

Worth checking by ear: "compete" (raw 10.80–11.92 looks plausible, the fix collapses it) and
"You looked" (probably starts near 13.4 s, not 11.04).

## Raw vs. fixed times, Lead

| # | Word | model start | model end | fixed start | fixed end | zero-length cause |
|---|---|---|---|---|---|---|
| 1 | Give | 0.00 | 13.76 | 0.00 | 0.00 | fix: out-of-order value snapped to a neighbour |
| 2 | me | 13.68 | 13.76 | 0.00 | 0.00 | fix: out-of-order value snapped to a neighbour |
| 3 | reasons | 2.96 | 15.68 | 0.00 | 0.00 | fix: out-of-order value snapped to a neighbour |
| 4 | we | 15.44 | 15.68 | 0.00 | 0.00 | fix: out-of-order value snapped to a neighbour |
| 5 | should | 0.00 | 0.00 | 0.00 | 0.00 | model: start and end in the same 80 ms bin |
| 6 | be | 0.00 | 0.00 | 0.00 | 0.00 | model: start and end in the same 80 ms bin |
| 7 | complete | 0.00 | 15.68 | 0.00 | 0.00 | fix: out-of-order value snapped to a neighbour |
| 8 | You | 8.24 | 8.48 | 8.24 | 8.48 |  |
| 9 | should | 8.72 | 8.96 | 8.72 | 8.96 |  |
| 10 | be | 9.04 | 9.04 | 9.04 | 9.04 | model: start and end in the same 80 ms bin |
| 11 | with | 9.04 | 15.68 | 9.04 | 9.04 | fix: out-of-order value snapped to a neighbour |
| 12 | him | 9.68 | 19.04 | 9.68 | 9.84 |  |
| 13 | I | 0.00 | 19.04 | 10.00 | 10.16 |  |
| 14 | can't | 10.32 | 10.48 | 10.32 | 10.48 |  |
| 15 | compete | 10.80 | 11.92 | 10.80 | 11.92 |  |
| 16 | You | 13.44 | 11.84 | 13.44 | 13.44 | fix: out-of-order value snapped to a neighbour |
| 17 | looked | 13.68 | 14.16 | 13.44 | 13.44 | fix: out-of-order value snapped to a neighbour |
| 18 | at | 13.44 | 13.44 | 13.44 | 13.44 | model: start and end in the same 80 ms bin |
| 19 | me | 13.44 | 11.84 | 13.44 | 13.44 | fix: out-of-order value snapped to a neighbour |
| 20 | like | 13.76 | 13.44 | 13.44 | 13.44 | fix: out-of-order value snapped to a neighbour |
| 21 | I | 13.44 | 11.84 | 13.44 | 13.44 | fix: out-of-order value snapped to a neighbour |
| 22 | was | 15.60 | 15.68 | 15.60 | 15.68 |  |
| 23 | someone | 15.68 | 15.68 | 15.68 | 15.68 | model: start and end in the same 80 ms bin |
| 24 | else | 13.76 | 15.68 | 15.68 | 15.68 | fix: out-of-order value snapped to a neighbour |

## Status

- **Provisional respan, not a final solution** (decided 2026-12-18; the user called it "the repair
  option", but the code avoids the word because *Repair* is the s07 term in `GLOSSARY.md`). The asr
  smoke test aligns on the Dry lead and `setup/smoke/asr_checks.py` → `spread_collapsed` gives each
  run of zero-length Words a span:
  - between two neighbours: the whole gap, each Word ≥ `[s03] min_word_ms` (40 ms), the rest shared
    by character count;
  - at the clip edges (no neighbour): not stretched past where the aligner put it ("Give" becomes
    2.92–2.96, not 0–2.96);
  - in a gap narrower than 40 ms per Word: the neighbours lend time as long as each keeps 40 ms.

  This only makes the times usable as input for the hfa and notes smoke tests; it does not make them
  right. Note that a respanned Word next to a long pause takes the whole pause.
- The investigation and the real fix are tracked in GitHub issue #11 (it blocks all further work).

### Times written to `work/_smoke/03_words.json` (Dry lead, after the respan)

Only the 8 changed Words; the other 16 keep the "fixed" times of the table above.

| Word | fixed start | fixed end | respanned start | respanned end |
|---|---|---|---|---|
| Give | 2.96 | 2.96 | 2.92 | 2.96 |
| be | 9.04 | 9.04 | 8.96 | 9.04 |
| him | 9.68 | 9.68 | 9.68 | 10.14 |
| I | 9.76 | 9.76 | 10.14 | 10.32 |
| compete | 10.80 | 10.80 | 10.40 | 11.04 |
| at | 13.44 | 13.44 | 13.44 | 13.52 |
| me | 13.52 | 13.52 | 13.52 | 13.60 |
| I | 15.12 | 15.12 | 15.12 | 15.60 |

`03_words.json` keeps both: `start`/`end` (respanned) and `fix_timestamp_start`/`fix_timestamp_end`
(qwen-asr's output); the raw model classes are only in the tables above.
