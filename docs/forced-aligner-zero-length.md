# Qwen3-ForcedAligner: zero-length Words on singing

Found 2026-12-18 while building the asr env (#6); full-song test run below. Investigation and real fix: GitHub issue #11.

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

## Full songs (test run 2026-12-18)

Two dev References, full length: KPop Demon Hunters (Huntr/x) – What It Sounds Like (250 s) and
Coldplay – Viva la vida (242 s). Chain: the sep smoke code (vocal ensemble, karaoke, dereverb) on the
whole song, Qwen3-ASR on the Lead and Qwen3-ForcedAligner on the Dry lead per chunk (qwen-asr's
`split_audio_into_chunks`, low-energy cut), then `spread_collapsed`. Each Word was matched to the
Reference chart's words (`vm.ultrastar.words`, difflib on normalized text) to measure the start
error. Ad-hoc scripts, not in the repo; outputs in `work/_test/<ref id>/` (gitignored).

### Chunks of ~175 s (the aligner's 180 s limit, qwen-asr's default split)

| | What It Sounds Like | Viva la vida |
| --- | --- | --- |
| Zero-length Words, Dry lead | **309 / 419 (74 %)** | **105 / 284 (37 %)** |
| Zero-length Words, Lead | 317 / 419 | 84 / 284 |
| … of those (Dry lead): same 80 ms class / out of order, snapped | 111 / 198 | 9 / 96 |
| Raw model times going backwards | 231 / 837 | 161 / 567 |
| Start error, Words with a span (median, within 300 ms) | 13.9 s, 23 % | 258 ms, 54 % |
| Start error, zero-length Words before → after the respan (median) | 18.2 s → 16.9 s | 15.7 s → 13.1 s |
| Longest respanned Word | 2.6 s | 24.6 s |

- **The zero-length Words are a symptom: on long audio the aligner loses track of time.** The first
  ~20 s align within about 100 ms on both songs. After that the aligner's times fall further and
  further behind the Reference (What It Sounds Like: 24 s instead of 40 s, then 102 s instead of
  146 s) and then stick: 66 Words all at 102.24 s, 104 Words at ~194 s, which the Reference spreads
  over 70 s. Raw times reach 194 s inside a 175 s chunk.
- **Where:** Viva la vida builds up toward the end of chunk 0 (150–180 s: 53 of 80 Words zero-length).
  What It Sounds Like collapses through most of chunk 0 and almost all of chunk 1 (180–210 s: 106 of
  108).
- **The Dry lead is not always better:** on Viva la vida the Lead had fewer zero-length Words (84 vs.
  105), unlike the smoke clip.
- **The respan** gives every Word start < end with no overlaps (0 `word_problems` on both songs), but
  cannot fix times that are already wrong, and a respanned Word next to a pause takes the whole pause.

### Chunks of 30 s (ASR and aligner per chunk)

| | What It Sounds Like | Viva la vida |
| --- | --- | --- |
| Zero-length Words, Dry lead | 137 / 425 (32 %) | **22 / 288 (8 %)** |
| Start error, Words with a span (median, within 300 ms) | 72 ms, 79 % | 103 ms, 95 % |
| Start error, zero-length Words before → after the respan (median, within 300 ms) | 519 → 520 ms, 36 → 37 % | 91 → 245 ms, 80 → 55 % |
| Start error, all Words after the respan (median, within 300 ms) | 127 ms, **66 %** | 104 ms, **92 %** |
| Longest run of zero-length Words | 9 | 2 |

For comparison, the UltraSinger baseline gets 64 % of words within 300 ms on the dev split
(`docs/STATUS.md`). With 30 s chunks the zero-length Words are scattered, in short runs, and mostly
within ~0.5 s of the right place. There the respan can make them **worse** (Viva la vida: 91 → 245 ms
median): it starts a run at the previous Word's end, which is often later than where the aligner put
it. Caveat: the ASR text changes with the chunk length too (Reference words matched: 83 → 89 % and
70 → 91 %), so better text may explain part of the gain. Chunk length is the biggest lever found so
far: try shorter windows, ideally seeded by lyric line times as the s03 spec plans.

## Word harness baseline (#13, 2026-12-22)

The word harness replaces the ad-hoc scripts above; every later #11 ticket is compared with this
baseline.

```sh
envs/asr/bin/python eval/align_words.py [--window 30] [--inputs lead dry] [--songs clip <ref id>...]
uv run python eval/words.py work/_smoke/words/*.json work/_test/*/words/*.json --note "..."
```

`eval/align_words.py` (asr env) cuts windows on the Lead at low energy (qwen-asr's
`split_audio_into_chunks`), runs Qwen3-ASR on each Lead window (cached in `words/asr_<w>s.json`, so
both inputs align the same text) and the aligner on each window of each input. It writes per input
`<input>_<w>s_<decode>.json` and `..._respan.json` (after `spread_collapsed`) into
`work/_smoke/words/` (clip) or `work/_test/<ref id>/words/`. The forward pass is one function
(`timestamp_logits`, a copy of `Qwen3ForcedAligner.align`'s input building that keeps the logits at
the `<timestamp>` slots); the decode is a separate function (`DECODES`). Regression check: on the clip
the copy + `argmax_fix` gives exactly the package's `align()` times (Lead and Dry lead, 24/24 Words).

`eval/words.py` (root env) matches Words the way `eval/metrics.py` does (`normalize_words`,
`_match_words`), saves `<file>.score.json` and appends a row per file to `eval/word_results.csv`.
Ground truth: the hand labels (`[eval] fixture_words`, #12) for the clip, the Reference chart's Words
(`vm.ultrastar.words`) for the songs (onsets only; chart note ends are not word ends).

- `word_within_300ms`: share of **truth** Words matched and within 300 ms (as in `eval/run.py`;
  UltraSinger 0.636 on dev). `matched_within_300ms`: share of **matched** Words within 300 ms (what
  the 2026-12-18 tables above call "within 300 ms").
- `truth_matched_share`: share of truth Words matched at all (text effect, not timing).
- `span_*` / `zero_*`: onset error of matched Words with a span / zero-length Words.
- Zero-length cause (from the raw slots): `same_class` = raw start and end in the same 80 ms class;
  `fix_timestamp` = raw span out of order, collapsed by the package's repair.

### Baseline: argmax + `fix_timestamp`, 30 s windows

| Song | Input | respan | matched | within 300 ms (truth) | within 300 ms (matched) | median onset err | zero-length (same class / fix) | median err, span / zero | offset MAE |
|---|---|---|---|---|---|---|---|---|---|
| clip | Dry lead | – | 1.00 | 0.625 | 0.625 | 153 ms | 8 / 24 (1 / 7) | 163 / 114 ms | 485 ms |
| clip | Dry lead | yes | 1.00 | 0.625 | 0.625 | 133 ms | 0 | 133 ms | 420 ms |
| clip | Lead | – | 1.00 | 0.417 | 0.417 | 560 ms | 17 / 24 (5 / 12) | 18 / 1314 ms | 1850 ms |
| clip | Lead | yes | 1.00 | 0.542 | 0.542 | 254 ms | 0 | 254 ms | 650 ms |
| Viva la vida | Dry lead | – | 0.92 | **0.837** | 0.927 | 107 ms | 22 / 287 (3 / 19) | 105 / 189 ms | – |
| Viva la vida | Dry lead | yes | 0.92 | 0.824 | 0.912 | 108 ms | 0 | 108 ms | – |
| Viva la vida | Lead | – | 0.92 | 0.820 | 0.908 | 103 ms | 22 / 287 (8 / 14) | 103 / 283 ms | – |
| Viva la vida | Lead | yes | 0.92 | 0.810 | 0.897 | 105 ms | 0 | 105 ms | – |
| What It Sounds Like | Dry lead | – | 0.89 | 0.560 | 0.628 | 125 ms | 154 / 426 (27 / 127) | 72 / 566 ms | – |
| What It Sounds Like | Dry lead | yes | 0.89 | 0.558 | 0.625 | 134 ms | 0 | 134 ms | – |
| What It Sounds Like | Lead | – | 0.89 | **0.582** | 0.652 | 129 ms | 154 / 426 (45 / 109) | 74 / 490 ms | – |
| What It Sounds Like | Lead | yes | 0.89 | 0.573 | 0.642 | 147 ms | 0 | 147 ms | – |

- **Reproduction of the 2026-12-18 numbers** ("66 % / 92 % within 300 ms after the respan", Dry lead):
  those are shares of the *matched* Words. Viva la vida reproduces (0.912 vs. 92 %, 22 zero-length
  Words both times). What It Sounds Like gives 0.625 vs. 66 % and 154 vs. 137 zero-length Words. The
  difference is in the windows: the old script cut slightly elsewhere (up to 0.4 s), and Qwen3-ASR
  then gave different text in 3 of 9 windows. With the old windows and text, the harness gets 133
  zero-length Words (old run: 137) and 95 % identical times; the rest is the sub-sample position of
  the cut. **The argmax decode is sensitive to tiny input changes**: a few Words per song flip
  between zero-length and spanned.
- **Most zero-length Words come from `fix_timestamp`**, not from the 80 ms classes, at 30 s windows
  too: 7 of 8 (clip), 19 of 22 (Viva la vida), 127 of 154 (What It Sounds Like) on the Dry lead.
  The out-of-order slots are the target of the monotonic decode (#14, #15).
- **The respan does not help on full songs** (−0.2 to −1.4 points within 300 ms, truth-based); it
  only helps on the clip's Lead, where 17 Words had collapsed. Zero-length Words are less accurate
  than Words with a span (median 189–566 ms vs. 72–105 ms), but the respan does not move them closer.
- **Dry lead vs. Lead is not settled**: the Dry lead is clearly better on the clip and slightly better
  on Viva la vida; the Lead is better on What It Sounds Like. Re-check on more songs (#16).
- Ground truth caveat: the Reference charts' note onsets are a game chart's timing, not a phonetic
  word onset; a ~100 ms median error for Words with a span is close to that noise floor.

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
