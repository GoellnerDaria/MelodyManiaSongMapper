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
error. Ad-hoc scripts, not in the repo; outputs in `work/_dev/<ref id>/` (gitignored).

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

**Matcher note (#25):** all harness scores from here up to the #22 section were scored with the
difflib word matcher, which can pair a repeated chorus with the wrong occurrence. The #22 and #23
tables below are re-scored with the LCS matcher (`eval/seqmatch.py`); the earlier tables are not.

The word harness replaces the ad-hoc scripts above; every later #11 ticket is compared with this
baseline.

```sh
envs/asr/bin/python eval/align_words.py [--window 30] [--inputs lead dry] [--songs clip <ref id>...]
uv run python eval/words.py work/_smoke/words/*.json work/_dev/*/words/*.json --note "..."
```

`eval/align_words.py` (asr env) cuts windows on the Lead at low energy (qwen-asr's
`split_audio_into_chunks`), runs Qwen3-ASR on each Lead window (cached in `words/asr_<w>s.json`, so
both inputs align the same text) and the aligner on each window of each input. It writes per input
`<input>_<w>s_<decode>.json` and `..._respan.json` (after `spread_collapsed`) into
`work/_smoke/words/` (clip) or `work/_dev/<ref id>/words/`. The forward pass is one function
(`timestamp_logits`, a copy of `Qwen3ForcedAligner.align`'s input building that keeps the logits at
the `<timestamp>` slots); the decode is a separate function (`DECODES`). Regression check (`envs/asr/bin/python eval/inspect_logits.py check`): on the clip the copy +
`argmax_fix` gives exactly the package's `align()` times (Lead and Dry lead, 24/24 Words).

`eval/words.py` (root env) matches Words the way `eval/metrics.py` does (`normalize_words`,
`_match_words`), saves `<file>.score.json` and appends a row per file to `eval/word_results.csv`.
Ground truth: the hand labels (`[eval] fixture_words`, #12) for the clip, the Reference chart's Words
(`vm.ultrastar.words`) for the songs (onsets only; chart note ends are not word ends).

- `word_within_300ms`: share of **truth** Words matched and within 300 ms (as in `eval/run.py`;
  UltraSinger 0.636 on dev with the difflib matcher, 0.684 with the LCS matcher of #25). `matched_within_300ms`: share of **matched** Words within 300 ms (what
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

## Logit distributions at the timestamp slots (#14, 2026-12-22)

`eval/inspect_logits.py dump` (asr env) keeps `log_softmax(logits)` at every `<timestamp>` slot
(`timestamp_logits` from the harness, the same forward pass as `align()`; regression check above) for
all 30 s windows of the Dry lead: clip (1 window, 48 slots), What It Sounds Like (7 windows, 852
slots), Viva la vida (7 windows, 574 slots). `eval/inspect_logits.py report` (root env) compares them
with the truth (hand labels: starts and ends; charts: starts only). "Out of order" = a slot that
`fix_timestamp` drops (not in the longest non-decreasing subsequence of the argmax classes).

### Example slots, clip (Dry lead)

| Word | slot | truth | argmax (p) | kept by `fix_timestamp`? | top classes (time: p) |
|---|---|---|---|---|---|
| Give | start | 2.80 | 13.44 (0.25) | dropped | 13.44: .25, **2.80: .16**, 13.36: .08, 0.00: .08, 2.88: .05 |
| him | end | 10.14 | 10.40 (0.04) | dropped | 10.40: .04, **10.16: .03**, 10.08: .02, 8.96: .02, 11.84: .02 |
| compete | start | 10.79 | 10.80 (0.28) | kept | **10.80: .28**, 10.88: .07, 10.72: .05 |
| compete | end | 12.00 | 11.92 (0.14) | dropped | **11.92: .14**, 11.84: .12, 11.04: .11 |
| You | start | 13.39 | 11.04 (0.07) | kept | **13.44: .07**, 11.04: .07, 11.20: .06 |
| You | end | 13.74 | 11.84 (0.16) | kept | 11.84: .16, 11.92: .13, 11.04: .06 |
| looked | start | 13.74 | 13.68 (0.12) | dropped | **13.68: .12**, 13.76: .12, 11.04: .05 |

**The cause is confirmed against the hand labels**, including both ear checks: "compete" is sung
10.79–12.00 s, so the raw 10.80–11.92 was right and `fix_timestamp` collapsed it; "You looked"
starts at 13.39 s, not 11.04. The argmax was often right where `fix_timestamp` dropped it, and
`fix_timestamp` kept a wrong one ("You" 11.04–11.84) because it only looks at the order of the
argmax values. Many slots are multimodal, with a second peak at another Word's time in the window
("Give" start: 13.44 is where "You looked" is sung).

### Statistics, all 30 s windows (1474 slots)

| | in order (1177) | out of order (297) |
|---|---|---|
| peak probability p10 / median / p90 | 0.05 / 0.24 / 0.71 | 0.03 / 0.05 / 0.18 |
| entropy p10 / median / p90 (nats; uniform over a 30 s window ≈ 5.9) | 1.25 / 3.47 / 5.09 | 3.51 / 4.83 / 5.59 |
| multimodal (a second peak ≥ 10 % of the top one, > 3 classes away) | 55 % | 93 % |
| mass past the window's end, median (slots with > 0.5) | 0.009 (0) | 0.024 (0) |
| truth start: rank 0 / ≤ 2 / ≤ 10 | 28 % / 59 % / 84 % (n = 529) | 8 % / 26 % / 54 % (n = 164) |
| truth start: p(true class ± 160 ms), median | 0.45 | 0.08 |
| truth start: argmax error, median | 82 ms | 1205 ms |

Per song the picture is the same; Viva la vida is the most peaked (median peak probability 0.41 for
in-order slots), What It Sounds Like and the clip the flattest (0.10–0.11).

**Is a peaked slot a right slot?** Argmax error of truth starts by the slot's peak probability:

| peak p | n | in order | median error | ≤ 300 ms | > 1 s |
|---|---|---|---|---|---|
| < 0.1 | 248 | 50 % | 761 ms | 36 % | 44 % |
| 0.1–0.3 | 168 | 83 % | 67 ms | 89 % | 7 % |
| 0.3–0.5 | 115 | 95 % | 91 ms | 96 % | 1 % |
| ≥ 0.5 | 162 | 97 % | 74 ms | 100 % | 0 % |

**Out-of-order slots, in-order alternative:** taking the range between the kept neighbours, the best
class inside it has ≥ 50 % of the argmax probability for 65 % of the slots and ≥ 10 % for 97 %.
Choosing it slot by slot (a greedy stand-in for the decode) halves the median start error of the
out-of-order truth starts (1205 → 540 ms), but only lifts ≤ 300 ms from 30 % to 37 %: when the kept
neighbours are wrong, so is the range.

### Verdict: go for the monotonic decode (#15)

- **Go.** The bad slots are the flat ones, and they are the ones `fix_timestamp` drops. The truth
  class usually has some mass there, and an in-order class is almost always competitive. A joint
  decode can weigh the confident slots against the flat ones, which the greedy range check above can't.
- **No temperature.** For a decode that maximizes the sum of log-probs, a temperature scales every
  term equally and doesn't change the path. It only matters together with a cap.
- **A cost cap is not needed against confident outliers:** no slot with peak p ≥ 0.5 is off by more
  than 1 s, and only 3 % of them are out of order. A floor on the per-slot log-prob is still worth one
  sweep in #15, as a guard against single near-zero classes forcing a long detour; default off.
- **Masking past the window's end** costs nothing but barely matters at 30 s (no slot has > 0.5 of
  its mass there; the 194 s times came from 175 s chunks).
- **Per-Word confidence:** the probability of the chosen class (not margin or entropy, as #15 first
  suggested) is a usable signal (below 0.1,
  44 % of starts are off by > 1 s); the decode should report it.

## Monotonic decode (#15, 2026-12-22)

`vm/monotonic.py` → `decode` (numpy only; unit tests in `tests/test_monotonic.py`) replaces argmax +
`fix_timestamp`: the in-order path with the highest total log-prob over the slots, by dynamic
programming with a running max (O(slots × classes)). Rules: a Word's end ≥ its start +
max(1, ⌈`[s03] min_word_ms` / 80⌉) classes; the next Word's start ≥ the previous Word's end (touching
allowed); classes past the window's end are masked. If the Words don't fit into the window at that
minimum, the minimum shrinks to what fits (0 at worst) instead of failing. Optional `floor` (per-slot
cost cap). Per-Word `confidence` = the lower probability of its two chosen classes. The harness
runs it as `--decode monotonic [--floor F]`.

### Scores, 30 s windows (`word_within_300ms`, truth-based)

| Song | Input | argmax + fix | argmax + fix + respan | **monotonic** | median onset error, fix → monotonic | offset MAE, fix → monotonic |
|---|---|---|---|---|---|---|
| clip | Dry lead | 0.625 | 0.625 | **0.667** | 153 → 57 ms | 485 → 407 ms |
| clip | Lead | 0.417 | 0.542 | **0.500** | 560 → 232 ms | 1850 → 623 ms |
| Viva la vida | Dry lead | 0.837 | 0.824 | **0.858** | 107 → 105 ms | – |
| Viva la vida | Lead | 0.820 | 0.810 | **0.837** | 103 → 100 ms | – |
| What It Sounds Like | Dry lead | 0.560 | 0.558 | **0.621** | 125 → 95 ms | – |
| What It Sounds Like | Lead | 0.582 | 0.573 | **0.678** | 129 → 77 ms | – |

- With the respan the monotonic word lists are identical to those without (scored: same numbers),
  since no Word is zero-length.
- The monotonic decode beats argmax + `fix_timestamp` everywhere (+2 to +10 points), and beats it with
  the respan everywhere except the clip's Lead (12 vs. 13 of 24 Words). Zero-length Words: **0** on all
  songs (by construction; the minimum never had to shrink).
- Share of matched Words within 300 ms (the 2026-12-18 measure): Viva la vida 0.950 (Dry lead), What
  It Sounds Like 0.760 (Lead). The old tables had 92 % and 66 % after the respan.
- **Floor sweep** (log-prob floor −2 / −4 / −6): −2 is much worse everywhere (What It Sounds Like Dry
  lead 0.621 → 0.414), −4 is within ±0.01 of no floor except the clip (worse), −6 equals no floor. As
  #14 predicted, confident outliers don't need a cap: **no floor**.
- **Confidence** (all matched Words of the 6 runs): below 0.02, 41 % within 300 ms and 31 % off by
  > 1 s; 0.05–0.1: 81 %; 0.1–0.3: 95 %; ≥ 0.3: 100 %. A third of the Words are below 0.05: a cheap
  flag for s07's low-confidence warning, and the natural trigger for a second opinion (#17).
- Dry lead vs. Lead stays mixed (Dry better on the clip and Viva la vida, Lead better on What It
  Sounds Like); re-checked with the windowing in #16.

**Decision on `spread_collapsed`: it shrinks to an edge case.** With the monotonic decode a Word is
never zero-length unless a window holds more Words than 80 ms classes allow, which no window has
reached. The respan stays only as a guard for that case and leaves the main path; its removal from
the smoke test and the "provisional" wording follow in #18 together with the final method.

## Windows: LRCLIB lines vs. fixed lengths, padding (#16, 2026-12-22)

`eval/line_windows.py fetch` gets the synced lyrics from LRCLIB `/api/get` (artist, title, duration
within 2 s; What It Sounds Like needs `--artist HUNTR/X`). `build` groups the lines into windows of at
most `--cap` s (a line runs to the next mark, an empty instrumental mark too, at most 10 s; touching
windows share their cut) → `words/lines_<cap>s.json`. `align_words.py --text lines` aligns the
**lyric text** per line window (no ASR); `--text asr` (default) keeps the low-energy windows with
Qwen3-ASR text. `--pad P` gives the aligner P s of the real neighbouring audio on each side. The
monotonic decode only picks classes inside the window itself (`first_valid`/`n_valid`), so the padding
is cut back off without clamping. All runs: monotonic decode, no floor; 0 zero-length Words in every
run.

### Where to cut a line window

LRC line times are approximate. The window's cut relative to the line time (`--pre`, s before the
line) matters more than any other line-window setting. Dry lead, pad 0.5, `word_within_300ms`:

| pre | Viva, cap 10 | WISL, cap 10 | Viva, cap 20 | WISL, cap 20 |
|---|---|---|---|---|
| 1.0 s before | 0.502 | 0.731 | 0.827 | 0.766 |
| 0.3 s before | 0.709 | 0.834 | 0.865 | 0.810 |
| **at the line time** | 0.799 | **0.851** | 0.879 | **0.825** |
| 0.25 s after | **0.824** | 0.814 | **0.889** | 0.797 |

With an early cut the Words land early (median signed error per window −80 to −220 ms at 0.3 s, one
window −693 ms): the aligner pulls the first Words toward the start of its window. Default now
`pre = 0`.

### Sweep (`word_within_300ms`, truth-based; pre = 0 for line windows)

| Window | Pad | Viva Dry | Viva Lead | WISL Dry | WISL Lead | mean Dry | mean Lead |
|---|---|---|---|---|---|---|---|
| fixed 10 s | – | 0.865 | 0.844 | 0.825 | 0.731 | 0.845 | 0.788 |
| fixed 10 s | 0.5 s | 0.869 | 0.844 | 0.825 | 0.755 | 0.847 | **0.800** |
| fixed 20 s | – | 0.571 * | 0.550 * | 0.786 | 0.722 | 0.678 | 0.636 |
| fixed 20 s | 0.5 s | 0.581 * | 0.543 * | 0.766 | 0.694 | 0.674 | 0.619 |
| fixed 30 s | – | 0.858 | 0.837 | 0.621 | 0.678 | 0.740 | 0.758 |
| fixed 30 s | 0.5 s | 0.848 | 0.841 | 0.589 | 0.672 | 0.718 | 0.756 |
| lines ≤ 10 s | – | 0.789 | 0.744 | 0.845 | 0.744 | 0.817 | 0.744 |
| lines ≤ 10 s | 0.5 s | 0.799 | 0.734 | **0.851** | 0.718 | 0.825 | 0.726 |
| lines ≤ 20 s | – | 0.851 | 0.844 | 0.829 | 0.746 | 0.840 | 0.795 |
| **lines ≤ 20 s** | **0.5 s** | 0.879 | 0.834 | 0.825 | 0.737 | **0.852** | 0.786 |
| lines ≤ 30 s | – | 0.875 | 0.844 | 0.657 | 0.637 | 0.766 | 0.741 |
| lines ≤ 30 s | 0.5 s | **0.889** | 0.844 | 0.621 | 0.650 | 0.755 | 0.747 |

\* Text effect, not timing: in two 20 s windows Qwen3-ASR wrote another version of the chorus
("church bells" for "Jerusalem bells"), and the word matcher then paired a repeated chorus with the
wrong occurrence, 55 s away (only 76 % of the Reference Words matched vs. 92–94 % at 10 and 30 s).

- **Window length is the lever, as at 175 → 30 s:** What It Sounds Like gains 20 points from 30 s to
  ≤ 20 s windows (fixed or line). Viva la vida is fine at any length except where the text breaks.
- **Line windows vs. fixed windows: a tie on timing.** Lines ≤ 20 s + 0.5 s pad (0.852) and fixed 10 s
  + 0.5 s pad (0.847) are within one Word in a hundred. The line windows bring the lyric text: 96 %
  (Viva) and 99.6 % (WISL) of the Reference Words matched, vs. 94 % and 89 % with ASR text. That helps
  WER and the chart, and doesn't show in `word_within_300ms` because the extra matched Words are
  timed no better than the rest.
- **Padding:** small and not consistent (−0.04 to +0.03); slightly positive at the two winning settings.
  Silence padding made things worse (13–14 instead of 8 zero-length Words on the clip); real audio
  doesn't.
- **Dry lead vs. Lead, re-checked with the winning settings: the Dry lead wins on both songs** (lines
  ≤ 20 s + pad: Viva 0.879 vs. 0.834, WISL 0.825 vs. 0.737; fixed 10 s + pad: 0.869 vs. 0.844, 0.825
  vs. 0.755). The Lead's edge on What It Sounds Like at 30 s (#15) does not survive shorter windows.

**Chosen windowing:** LRCLIB line windows of ≤ 20 s, cut at the line time, 0.5 s of real audio padding,
on the Dry lead. Without line times: fixed low-energy windows of ≤ 10 s with the same padding. Both
with the monotonic decode. Against the #13 baseline (argmax + `fix_timestamp`, 30 s, Dry lead, with
the respan): Viva la vida 0.824 → **0.879**, What It Sounds Like 0.558 → **0.825**.

## CTC baseline: torchaudio MMS_FA (#17, 2026-12-22)

The pinned torchaudio 2.8 (asr env) still has `torchaudio.functional.forced_align` and the `MMS_FA`
bundle (deprecated upstream, not removed). Weights: `$VM_MODELS/torchaudio/mms_fa/model.pt`, pinned by
URL + SHA-256 in `setup/PINS.md` (CC-BY-NC-4.0, personal use); `vm/models.py` now accepts a direct
URL in the repo column. `eval/ctc_align.py` runs it per window (resampled to 16 kHz, `with_star=False`,
20 ms frames) on **the same Words** as Qwen (qwen-asr's word split), the same windows, text and
padding; times were clamped to the window's core (masked since #20). `align_words.py --aligner mms_fa`.

Text: MMS_FA's dictionary is a–z and `'`; Words are lowercased with accents stripped. Non-Latin text
needs romanizing (not installed at #17; see #23): the harness songs are all English, so this was not tested.
A Word with no letters left (digits) is not aligned and gets a zero-length span (none occurred). The
zero-length Words that do occur (5 in What It Sounds Like at 10 s windows, 1 on the Lead with line
windows) are Words CTC placed in the padding: clamping to the window's core collapses them onto the
window edge. A core-masked CTC path (as in the monotonic decode) would avoid that.

### Scores (`word_within_300ms`, truth-based; Qwen = monotonic decode)

| Song | Input | Windows | Qwen | **MMS_FA** | matched ≤ 300 ms, Qwen → MMS_FA | median onset error, Qwen → MMS_FA |
|---|---|---|---|---|---|---|
| clip | Dry lead | the whole 20 s clip as one window, ASR text | 0.667 | **0.958** | 0.667 → 0.958 | 57 → 50 ms |
| clip | Lead | the whole 20 s clip as one window, ASR text | 0.500 | **1.000** | 0.500 → 1.000 | 232 → 51 ms |
| Viva la vida | Dry lead | lines ≤ 20 s + 0.5 s pad | 0.879 | **0.934** | 0.937 → 0.996 | 104 → 67 ms |
| Viva la vida | Lead | lines ≤ 20 s + 0.5 s pad | 0.834 | **0.934** | 0.889 → 0.996 | 113 → 65 ms |
| Viva la vida | Dry lead | fixed 10 s + 0.5 s pad | 0.869 | **0.910** | 0.947 → 0.993 | 103 → 68 ms |
| What It Sounds Like | Dry lead | lines ≤ 20 s + 0.5 s pad | 0.825 | **0.899** | 0.829 → 0.903 | 60 → 40 ms |
| What It Sounds Like | Lead | lines ≤ 20 s + 0.5 s pad | 0.737 | **0.895** | 0.741 → 0.899 | 82 → 42 ms |
| What It Sounds Like | Dry lead | fixed 10 s + 0.5 s pad | 0.825 | **0.882** | 0.924 → 0.988 | 50 → 34 ms |

Clip offsets (hand-labelled ends), offset MAE: Dry lead 407 → 131 ms, Lead 623 → 173 ms.

- **MMS_FA wins every comparison**, on both inputs. With fixed windows 99 % of the matched Words are
  within 300 ms; what is left of the gap to 1.0 is mostly text (Words that don't match the Reference).
  The remaining misses on What It Sounds Like with line windows sit in one section ("Hey! (Oh-oh,
  oh-oh)…", 156–175 s): LRCLIB's backing-vocal text in a chorus that repeats "this is what it sounds
  like", where the word matcher pairs repeats with the wrong occurrence (median −4.3 s): text, not
  timing.
- **It no longer matters much whether the input is the Lead or the Dry lead** (all song runs within
  0.004 of each other); the Lead is even better on the clip.
- **Runtime and VRAM** (2 songs × 2 inputs, 984 s of audio, line windows): MMS_FA 4.5 s including
  loading, torch peak 1672 MiB, nvidia-smi peak 3258 MiB (`setup/VRAM.md`); the Qwen aligner on the same
  run 3.1 s, 1924 / 2548 MiB. Both are negligible next to separation.

### Recommendation: replace the Qwen aligner with MMS_FA for word timing, keep Qwen as the fallback

- MMS_FA for s03 word times on Latin-script lyrics, on the windows chosen in #16.
- Qwen3-ForcedAligner + monotonic decode stays as the fallback where MMS_FA can't be used: non-Latin
  scripts until uroman is pinned and scored (9 Japanese References on the dev/test splits; Qwen handles
  Japanese natively), and Words MMS_FA can't spell (digits; none on these songs). No combination per Word: on these songs
  there is no Word class where Qwen is better, so a confidence-based mix has nothing to win yet.
- Licence: CC-BY-NC-4.0, same as becruily deux already in the chain (personal use).

## MMS_FA: Words stay in the window core (#20, 2026-12-23)

The zero-length Words of the CTC baseline were Words CTC put in the padding, clamped onto the core's
edge afterwards. Now the emission is masked instead (`vm/ctc_core.py`, unit-tested): frames outside
the core may only emit blank, so the CTC path itself keeps every token (≥ 1 frame each) inside the
core. If a core had fewer frames than the text needs (one per token plus a blank between repeats),
the window would fall back to clamping; that never happened here. `align_words.py --aligner mms_fa`
now masks by default (word lists `..._mms_fa.json`); `--mms-core clamp` reproduces #17
(`..._mms_fa_clamp.json`). The `mms_fa` rows of #17 in `eval/word_results.csv` are clamp results.

The second option of the ticket (clamp, then give a collapsed Word one 20 ms frame from its
neighbour) was not built: masking already removes every zero-length Word without losing score.

| Song | Input | Windows | zero-length, clamp → mask | `word_within_300ms`, clamp → mask | onset MAE, clamp → mask |
|---|---|---|---|---|---|
| clip | Dry lead | whole clip, ASR text | 0 → 0 | 0.958 → 0.958 | 74.5 → 74.5 ms |
| clip | Lead | whole clip, ASR text | 0 → 0 | 1.000 → 1.000 | 61.2 → 61.2 ms |
| clip | Dry lead | fixed 10 s + 0.5 s pad | 0 → 0 | 0.875 → 0.875 | 81.5 → 81.5 ms |
| clip | Lead | fixed 10 s + 0.5 s pad | 0 → 0 | 0.833 → 0.833 | 97.0 → 97.0 ms |
| Viva la vida | Dry lead | fixed 10 s + 0.5 s pad | 0 → 0 | 0.910 → 0.910 | 73.6 → 73.7 ms |
| Viva la vida | Lead | fixed 10 s + 0.5 s pad | 0 → 0 | 0.914 → 0.914 | 70.9 → 71.0 ms |
| Viva la vida | Dry lead | lines ≤ 20 s + 0.5 s pad | 0 → 0 | 0.934 → 0.934 | 68.7 → 68.0 ms |
| Viva la vida | Lead | lines ≤ 20 s + 0.5 s pad | 0 → 0 | 0.934 → 0.934 | 67.6 → 67.0 ms |
| What It Sounds Like | Dry lead | fixed 10 s + 0.5 s pad | **5 → 0** | 0.882 → 0.882 | 53.6 → 52.6 ms |
| What It Sounds Like | Lead | fixed 10 s + 0.5 s pad | **5 → 0** | 0.886 → 0.886 | 52.5 → 51.6 ms |
| What It Sounds Like | Dry lead | lines ≤ 20 s + 0.5 s pad | 0 → 0 | 0.899 → 0.899 | 387.5 → 387.5 ms |
| What It Sounds Like | Lead | lines ≤ 20 s + 0.5 s pad | **1 → 0** | 0.895 → **0.899** | 286.5 → 285.4 ms |

- Masking never scores worse; it fixes the edge Words and moves a few onsets by one or two frames.
- The large onset MAE on What It Sounds Like with line windows is the backing-vocal section noted in
  #17 (text matched to the wrong repeat), not timing.
- Side note: on the clip, fixed 10 s windows score below the whole 20 s clip as one window (Dry lead
  0.875 vs. 0.958): a cut at 10 s with Qwen3-ASR text per piece. With LRCLIB line windows this
  fallback is not used.

## Japanese References: mora matching (#21, 2026-12-23)

The Japanese Reference charts are USDB-style romaji ("Mada kono sekai wa boku wo …", long vowels as
"ou"/"oo", "supiido"), while Qwen3-ASR and LRCLIB give kana/kanji. Token matching found nothing
(UltraSinger: `word_within_300ms` 0.000, WER ≈ 2 on both songs). `eval/words.py` now switches to
`eval/ja_match.py` when the Reference is Japanese and the estimate has Japanese script:

- **Romanizer: cutlet** (Hepburn, MeCab + UniDic-lite, foreign spellings off; pinned in `uv.lock`).
  Against the chart romaji, on LRCLIB's text of both songs, it matched more morae than pykakasi
  (Sparkle 0.541 vs. 0.522, Senbonzakura 0.870 vs. 0.836) and reads the particle は as "wa"
  (pykakasi: "ha"). The estimate Words are romanized **together**, because qwen-asr splits kanji one
  character per Word (千 / 本 / 桜) and a reading needs its context; each MeCab token's morae go back
  to the Word its characters came from.
- **Matching unit: morae**, after folding USDB's spelling variants on both sides (particle wo/o, long
  vowels ou/oo/ō/uu/ei… to one vowel, sokuon, m → n before b/p/m). USDB Words and Japanese morphemes
  split differently ("kainarashitetai" = 飼 / いならしてたいみたいだ), so Words can't be matched 1:1. A
  Reference Word counts as matched if its first mora is; its onset estimate is the start of the
  estimate Word holding that mora, plus the mora's share of that Word's span. `word_within_300ms` is
  then a share of Reference Words (not tokens).
- English (and every non-Japanese) score is unchanged: all 128 existing `.score.json` re-scored
  identically.

Qwen3-ASR text, fixed 10 s + 0.5 s pad windows, Qwen + monotonic decode:

| Song | Input | `truth_matched_share` | `word_within_300ms` | matched ≤ 300 ms | median onset error |
|---|---|---|---|---|---|
| Senbonzakura | Dry lead | 0.566 | 0.377 | 0.667 | 118 ms |
| Senbonzakura | Lead | 0.566 | 0.377 | 0.667 | 135 ms |
| Sparkle | Dry lead | 0.730 | 0.560 | 0.767 | 85 ms |
| Sparkle | Lead | 0.730 | 0.527 | 0.723 | 84 ms |

These runs used Qwen3-ASR's language tag, which was "English" (#22), so qwen-asr split the kanji one
per Word; with the Japanese split (`--language ref`, #22) the Dry lead rises to 0.429 / 0.688. Their
word lists were overwritten by the #22 runs before the `_lang` suffix existed; the rows stay in
`eval/word_results.csv`.

Where the share is still low, the text is the reason: Qwen3-ASR sometimes switches language
mid-song: on Senbonzakura it outputs English lines ("Sealed in the sky far from the ground …", the
meaning of the verse, not its sound), on Sparkle romaji lines. Romaji lines still match (cutlet
passes ASCII through). LRCLIB text (#22) avoids this.

**The same problem applies to `eval/run.py`'s chart metrics** (`metrics.lyric_metrics`: lyric WER and
word timing), which match tokens of the estimated chart against the Reference chart. A Voice Mapper
chart with Japanese-script lyrics would score WER ≈ 2 and timing 0 against the romaji References.
Tracked in #24.

## Dev scores of the chosen setup (#22, 2026-12-23)

All 15 separated dev References (13 from #19 + the two `work/_dev` songs), `word_within_300ms`
(truth-based), Qwen = Qwen3-ForcedAligner + monotonic decode, UltraSinger from
`eval/runs/20261223-153536_ultrasinger_dev/per_song.csv`. Rows in `eval/word_results.csv`: note "#22 …"
(difflib matcher), re-scored as note "#25 …" with the LCS matcher (`eval/seqmatch.py`). **The table
below shows the #25 scores**; the #22 run had Slimane at 0.140 (wrong-chorus pairing, see below),
the Latin-script means at 0.820 / 0.823 (MMS_FA lines) and UltraSinger at 0.756.

- **Lines** = LRCLIB synced lyrics → line windows ≤ 20 s, cut at the line time, 0.5 s real-audio pad,
  lyric text (`line_windows.py fetch/build --cap 20`, `align_words.py --text lines --window 20 --pad 0.5`).
  LRCLIB had synced lyrics at a matching duration (±2 s) for all 15. Overrides: `--title "Mon amour"`
  (Slimane; "Mon amour (ESC 2024 France)" is not on LRCLIB), `--title スパークル` (RADWIMPS; the
  romaji title matched a 410 s entry, 2.1 s off). HUNTR/X as in #16.
- **10 s** = fixed low-energy 10 s windows + 0.5 s pad with Qwen3-ASR text (the fallback).
- **Language**: `align_words.py --language ref` (new) sets the word-split language from the
  Reference's `#LANGUAGE`. **Qwen3-ASR tags sung German, French and Japanese as "English"** (raw
  output `language English<asr_text>Leg dich in jede Figur…`, 10 s and 30 s windows), and qwen-asr
  picks its word split by that tag: Japanese text was split one kanji per Word instead of into
  morphemes. Latin-script text splits the same either way. s02 can't take the language from
  Qwen3-ASR's tag on singing.
- Zero-length Words: **0** in all 112 word lists (per song in `eval/word_results.csv`, as is
  `truth_matched_share` for every column). Word lists of a `--language` run carry `_lang<value>` in
  their window name (here `..._pad0.5_langref_...`), so they don't overwrite a run without it.

| Song | MMS_FA lines, Dry lead | MMS_FA lines, Lead | Qwen lines, Dry lead | Qwen lines, Lead | MMS_FA 10 s, Dry lead | MMS_FA 10 s, Lead | Qwen 10 s, Dry lead | Qwen 10 s, Lead | UltraSinger | matched share (lines, Dry lead) |
|---|---|---|---|---|---|---|---|---|---|---|
| billie-eilish-what-was-i-made-for | 0.827 | 0.839 | 0.524 | 0.506 | 0.798 | 0.816 | 0.524 | 0.500 | 0.667 | 0.994 |
| imagine-dragons-believer | 0.668 | 0.712 | 0.603 | 0.625 | 0.678 | 0.683 | 0.639 | 0.632 | 0.656 | 0.969 |
| imagine-dragons-radioactive | 0.794 | 0.785 | 0.664 | 0.614 | 0.830 | 0.839 | 0.664 | 0.587 | 0.735 | 0.892 |
| olivia-rodrigo-drivers-license | 0.938 | 0.930 | 0.767 | 0.726 | 0.905 | 0.924 | 0.787 | 0.723 | 0.902 | 0.978 |
| hozier-too-sweet | 0.939 | 0.949 | 0.817 | 0.785 | 0.958 | 0.961 | 0.878 | 0.846 | 0.900 | 1.000 |
| frank-sinatra-my-way | 0.946 | 0.942 | 0.955 | 0.942 | 0.938 | 0.938 | 0.934 | 0.921 | 0.851 | 0.984 |
| evanescence-bring-me-to-life | 0.897 | 0.882 | 0.324 | 0.324 | 0.782 | 0.767 | 0.309 | 0.301 | 0.679 | 0.989 |
| john-legend-all-of-me | 0.973 | 0.988 | 0.846 | 0.823 | 0.962 | 0.970 | 0.867 | 0.825 | 0.837 | 0.991 |
| philipp-poisel-wie-soll-ein-mensch-das-ertragen | 0.841 | 0.847 | 0.799 | 0.799 | 0.609 | 0.609 | 0.524 | 0.534 | 0.730 | 0.889 |
| udo-jurgens-griechischer-wein | 0.983 | 0.983 | 0.921 | 0.884 | 0.942 | 0.946 | 0.888 | 0.888 | 0.896 | 0.983 |
| slimane-mon-amour-esc-2024-france | 0.585 | 0.590 | 0.530 | 0.505 | 0.705 | 0.700 | 0.550 | 0.515 | 0.785 | 0.894 |
| coldplay-viva-la-vida | 0.934 | 0.934 | 0.879 | 0.834 | 0.910 | 0.913 | 0.869 | 0.844 | 0.872 | 0.958 |
| kpop-demon-hunters-huntr-x-what-it-sounds-like | 0.899 | 0.899 | 0.825 | 0.737 | 0.882 | 0.886 | 0.825 | 0.755 | 0.915 | 0.996 |
| wagakki-band-senbonzakura | – | – | 0.047 | 0.047 | – | – | 0.439 | 0.415 | 0.000 | 0.891 |
| radwimps-sparkle | – | – | 0.000 | 0.000 | – | – | 0.698 | 0.682 | 0.000 | 0.309 |
| **mean, 13 Latin-script** | 0.864 | 0.868 | 0.727 | 0.700 | 0.838 | 0.843 | 0.712 | 0.683 | 0.802 | |
| **mean, 2 Japanese** | – | – | 0.024 | 0.024 | – | – | 0.568 | 0.548 | 0.000 | |

### Where MMS_FA loses (to Qwen or UltraSinger)

- **slimane-mon-amour** (0.585 vs. UltraSinger 0.785; 0.140 in the #22 run): the #22 score was the
  **matcher**: the timing is right (Words within ~1 s all through), but the difflib matcher took the
  longest common block first and paired the first chorus of the Reference with the second chorus of
  the estimate (the first differs by one word), which shifted half the song by ~50 s. Fixed in #25
  (LCS, ties by time). What remains is the **window**: fixed 10 s windows score 0.700–0.705 here, line
  windows 0.585–0.590. The Qwen3-ASR text also turns into English mid-song ("I reenact the scene").
- **imagine-dragons-believer** (0.668–0.712, UltraSinger 0.656): **separation.** The Lead holds only
  0.418 of the vocal energy (#19 flag, below `lead_energy_warn`), so shouted backing parts are lost or mixed in.
- **What It Sounds Like** (0.899 vs. UltraSinger 0.915): **text/matcher**, the backing-vocal section
  of #17.
- **frank-sinatra-my-way**, Dry lead lines: Qwen 0.955 vs. MMS_FA 0.946, within noise (2–3 Words).
- **Japanese** (MMS_FA not run; non-Latin, #23): Qwen with line windows scores **0.047 / 0.000** because
  **LRCLIB's line times don't fit these recordings** (window): Senbonzakura's LRCLIB file puts
  "大胆不敵…" at 16.6 s, the Reference at 56 s (median error −21 s); Sparkle's is the album version
  (人間開花), 8 s late and with other verses (+55 s). With fixed 10 s windows Qwen gets 0.439 /
  0.698 (#25 matcher; 0.429 / 0.688 in the #22 run; UltraSinger 0.000: no matcher before #21). The #21 table above used the ASR's
  "English" tag, so kanji were split one per Word; with the Japanese split the Dry lead scores rise
  from 0.377 / 0.560 to 0.429 / 0.688.
- Qwen loses to MMS_FA most on **evanescence** (0.324 vs. 0.897): the Qwen aligner drifts by seconds
  inside windows (75th percentile +2.7 s), in the duet parts.

### Recommendation for #18

- **Input stem: Lead or Dry lead, no real difference.** MMS_FA with line windows: mean 0.868 (Lead) vs.
  0.864 (Dry lead), Lead better on 6, Dry lead on 4; fixed 10 s windows: Lead better on 9 of 13, mean
  0.843 vs. 0.838. Lead is the slightly better pick and does not depend on the dereverb model.
- **Fixed-window fallback: good enough as a fallback**, not as the default. Mean 0.838–0.843 vs.
  0.864–0.868 with lines, and still above UltraSinger (0.802 on these 13); it loses most where the
  ASR text is bad (Poisel 0.841 → 0.609), and wins on Slimane, Radioactive and Too Sweet. On songs where LRCLIB's timing does not fit the recording
  (both Japanese songs), fixed windows are much better, so s03 needs a check that the LRCLIB line
  times fit the audio before it uses line windows (e.g. line onsets vs. the Lead's voiced energy, or
  the aligner's confidence per window), falling back to fixed windows otherwise.
- MMS_FA + line windows beats UltraSinger on 11 of 13 Latin-script songs (mean 0.864/0.868 vs.
  0.802); it loses only on Slimane (window) and What It Sounds Like (text).

## MMS_FA on Japanese: uroman vs. cutlet (#23, 2026-12-23)

MMS_FA's dictionary is a–z and `'`, so non-Latin Words are romanized first, one string per Word so the
times stay per Word: `align_words.py --aligner mms_fa --romanize uroman|cutlet` (asr env, pinned in
`setup/asr.requirements.txt`; uroman ships its data in the wheel, so no `PINS.md` row).

- **uroman** 1.3.1.1 (any script, per Word): reads kanji as **Mandarin pinyin** (世界 → "shijie",
  千本桜 → "1000benying", は → "ha") and turns numeral kanji into digits (二 → "2", 三千 → "3000"),
  which stay unaligned (zero-length; 6 on Senbonzakura).
- **cutlet** (Japanese readings over the joined Words, `eval/ja_match.py` → `word_romaji`; the reading
  uses context, e.g. 千本 → "sen" + "bon"), with **uroman as the fallback** for Words cutlet leaves without
  letters: Qwen3-ASR's text for these Japanese songs also contains **simplified Chinese and Hangul**
  (县, 伤口, 기노마드와…).

`word_within_300ms` (matched ≤ 300 ms in brackets), Qwen3-ASR text, fixed 10 s + 0.5 s pad, language
from the Reference (#22). Line windows are not usable here: LRCLIB's times don't fit either recording
(#22; all aligners ≤ 0.08).

| Song | Input | Qwen + monotonic | MMS_FA + uroman | **MMS_FA + cutlet** | zero-length (cutlet) |
|---|---|---|---|---|---|
| Senbonzakura | Dry lead | 0.439 (0.782) | 0.519 (0.932) | **0.547** (0.983) | 0 |
| Senbonzakura | Lead | 0.415 (0.740) | 0.514 (0.924) | **0.547** (0.983) | 0 |
| Sparkle | Dry lead | 0.698 (0.948) | 0.688 (0.939) | **0.701** (0.956) | 1 |
| Sparkle | Lead | 0.682 (0.930) | 0.691 (0.939) | **0.707** (0.965) | 1 |

Scores with the #25 matcher (LCS, ties by time; rows "#25 …" in `eval/word_results.csv`); the #23 run
had 0.429 / 0.406 / 0.688 / 0.675 for Qwen and 0.543 / 0.543 / 0.695 / 0.698 for cutlet, same ranking.
(`truth_matched_share` is 0.556–0.561 / 0.733–0.736 for all three: same text, so mostly the timing
differs; the time tie-break moves a few first morae.
The remaining zero-length Word on Sparkle is the digit "8" in the ASR text.)

**Recommendation: use MMS_FA for all scripts**, with cutlet (+ uroman fallback) for Japanese and
uroman for other non-Latin scripts. MMS_FA + cutlet beats Qwen + monotonic on both songs and both
inputs (+0.01 to +0.14), and has far fewer Words off by more than 300 ms. Qwen3-ForcedAligner is no
longer needed as the non-Latin fallback. That changes the decision recorded on #18 (Qwen as the
fallback for non-Latin scripts): the #18 ADR should record MMS_FA everywhere. Untested: Korean and
Chinese References (none on dev with stems), where uroman alone would be used.

## Oracle text: chart lyrics as aligner input (#31, 2026-12-24)

What do the aligners reach with **perfect text**? The Reference `chart.txt` gives the true lyric
text (the Words `eval/words.py` scores against, syllables joined, with the chart's line breaks;
Japanese charts are romaji). These are **oracle tests**: s03 never has a chart, so the numbers are
upper limits for #18/#29, not candidate configs.

- **2a, chart text in the 10 s windows** (`chart10s_…`): the same low-energy 10 s windows and 0.5 s
  pad as today. Each window gets the chart Words that match its Qwen3-ASR text (LCS,
  `eval/text_place.py`); unmatched runs between anchors in different windows are cut at the line
  break nearest the windows' duration share. **No chart time reaches the aligner**
  (`tests/test_chart_windows.py` shifts GAP and BPM and gets identical windows). Japanese: the
  ASR text is romanized (`eval/ja_match.py`) and matched by morae, since romaji and MeCab split
  Words differently; matching romaji Words against Japanese script left one anchor in
  radwimps-nandemo-nai-ya and piled 1482 letters into one 12 s window.
  `text_place.place_words` is source-agnostic, for the "LRCLIB text in fixed windows" ticket.
- **2b, chart lines with chart times** (`chartlines20s_…`, note "oracle, chart line times"): line
  windows grouped to ≤ 20 s like `eval/line_windows.py build`. Leaks line timing.
- **Full song** (`chartfull_…`): the whole chart text against the whole audio, one window, no ASR.
  MMS_FA computes its emission in 30 s pieces with 2 s context for audio over 60 s
  (`vm/ctc_core.py` `emission_chunks`; a single attention pass over a song does not fit in VRAM;
  98 % frame-argmax agreement with one pass on a 55 s excerpt, one-off check). Qwen only on songs
  ≤ 300 s (74 of 84: 73 in the means plus Lilium); the 10 songs over 5 min get ≤ 240 s chunks merged from the 10 s windows, Words placed as in
  2a (`chartfullchunks240s_…`), reported on their own.

Grid: {Qwen monotonic, MMS_FA} × {Dry lead, Lead}, pad 0.5, `--language ref`, all 84 dev
References (`eval/chart_windows.py`, then `eval/oracle_text.py run`; tables by
`eval/oracle_text.py report` / `wer`). 2016 rows in `eval/word_results.csv`, notes `#31 oracle …`.
Japanese: MMS_FA takes the romaji directly (no uroman/cutlet). Both aligners split Words with
qwen-asr's processor; its Japanese split (nagisa) keeps the romaji Words (152/152 … 330/332) except
on radwimps-feat-toaka-suzume, where it breaks "rururu" into letters (312 tokens for 219 Words),
so that song uses `--language English` (`_langEnglish`); the other 6 use Japanese (table below). Kumiko Noma –
Lilium (Latin) is kept out of the means (own column): ASR WER 1.0, and with perfect text it still
reaches only 0.03–0.24.

### Results

#### word_within_300ms, 84 dev References

| setup | aligner | input | songs | song mean | pooled within | unmatched (text) | matched > 300 ms (timing) | Japanese song mean | Lilium |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 s ASR text (current) | Qwen monotonic | Dry lead | 83 | 0.648 | 0.662 | 0.172 | 0.166 | 0.451 | 0.000 |
| 10 s ASR text (current) | Qwen monotonic | Lead | 83 | 0.628 | 0.642 | 0.172 | 0.186 | 0.437 | 0.000 |
| 10 s ASR text (current) | MMS_FA | Dry lead | 76 | 0.792 | 0.795 | 0.156 | 0.049 | – | 0.000 |
| 10 s ASR text (current) | MMS_FA | Lead | 76 | 0.795 | 0.797 | 0.156 | 0.047 | – | 0.000 |
| LRCLIB lines 20 s (current) | Qwen monotonic | Dry lead | 67 | 0.561 | 0.578 | 0.058 | 0.364 | 0.323 | – |
| LRCLIB lines 20 s (current) | Qwen monotonic | Lead | 67 | 0.546 | 0.563 | 0.058 | 0.379 | 0.323 | – |
| LRCLIB lines 20 s (current) | MMS_FA | Dry lead | 63 | 0.696 | 0.708 | 0.046 | 0.246 | – | – |
| LRCLIB lines 20 s (current) | MMS_FA | Lead | 63 | 0.703 | 0.714 | 0.046 | 0.239 | – | – |
| 2a chart text in 10 s windows | Qwen monotonic | Dry lead | 83 | 0.708 | 0.719 | 0.005 | 0.276 | 0.649 | 0.027 |
| 2a chart text in 10 s windows | Qwen monotonic | Lead | 83 | 0.684 | 0.695 | 0.005 | 0.300 | 0.620 | 0.054 |
| 2a chart text in 10 s windows | MMS_FA | Dry lead | 83 | 0.850 | 0.856 | 0.005 | 0.139 | 0.798 | 0.054 |
| 2a chart text in 10 s windows | MMS_FA | Lead | 83 | 0.851 | 0.857 | 0.005 | 0.138 | 0.796 | 0.162 |
| 2b chart lines 20 s (oracle, chart line times) | Qwen monotonic | Dry lead | 83 | 0.714 | 0.720 | 0.005 | 0.275 | 0.754 | 0.135 |
| 2b chart lines 20 s (oracle, chart line times) | Qwen monotonic | Lead | 83 | 0.700 | 0.707 | 0.005 | 0.288 | 0.741 | 0.108 |
| 2b chart lines 20 s (oracle, chart line times) | MMS_FA | Dry lead | 83 | 0.872 | 0.872 | 0.005 | 0.123 | 0.914 | 0.162 |
| 2b chart lines 20 s (oracle, chart line times) | MMS_FA | Lead | 83 | 0.878 | 0.877 | 0.005 | 0.118 | 0.913 | 0.243 |
| full song, one window | Qwen monotonic | Dry lead | 73 | 0.186 | 0.191 | 0.005 | 0.805 | 0.103 | 0.000 |
| full song, one window | Qwen monotonic | Lead | 73 | 0.188 | 0.197 | 0.005 | 0.798 | 0.055 | 0.000 |
| full song, one window | MMS_FA | Dry lead | 83 | 0.821 | 0.812 | 0.005 | 0.183 | 0.910 | 0.081 |
| full song, one window | MMS_FA | Lead | 83 | 0.821 | 0.816 | 0.005 | 0.179 | 0.909 | 0.135 |
| full song > 5 min, <= 240 s chunks | Qwen monotonic | Dry lead | 10 | 0.239 | 0.246 | 0.003 | 0.751 | 0.450 | – |
| full song > 5 min, <= 240 s chunks | Qwen monotonic | Lead | 10 | 0.203 | 0.211 | 0.003 | 0.786 | 0.220 | – |

#### Same songs, song mean

| comparison | aligner | input | songs | A | B | B − A |
| --- | --- | --- | --- | --- | --- | --- |
| text gain: 2a vs. 10 s ASR text | Qwen monotonic | Dry lead | 83 | 0.648 | 0.708 | +0.060 |
| text gain: 2a vs. 10 s ASR text | Qwen monotonic | Lead | 83 | 0.628 | 0.684 | +0.055 |
| text gain: 2a vs. 10 s ASR text | MMS_FA | Dry lead | 76 | 0.792 | 0.855 | +0.063 |
| text gain: 2a vs. 10 s ASR text | MMS_FA | Lead | 76 | 0.795 | 0.856 | +0.062 |
| placement cost: full song vs. 2a | Qwen monotonic | Dry lead | 73 | 0.710 | 0.186 | -0.524 |
| placement cost: full song vs. 2a | Qwen monotonic | Lead | 73 | 0.685 | 0.188 | -0.497 |
| placement cost: full song vs. 2a | MMS_FA | Dry lead | 83 | 0.850 | 0.821 | -0.030 |
| placement cost: full song vs. 2a | MMS_FA | Lead | 83 | 0.851 | 0.821 | -0.030 |
| chunks (> 5 min, Qwen) vs. 2a | Qwen monotonic | Dry lead | 10 | 0.692 | 0.239 | -0.454 |
| chunks (> 5 min, Qwen) vs. 2a | Qwen monotonic | Lead | 10 | 0.673 | 0.203 | -0.471 |
| correct line times: 2b vs. LRCLIB lines | Qwen monotonic | Dry lead | 67 | 0.561 | 0.711 | +0.150 |
| correct line times: 2b vs. LRCLIB lines | Qwen monotonic | Lead | 67 | 0.546 | 0.696 | +0.150 |
| correct line times: 2b vs. LRCLIB lines | MMS_FA | Dry lead | 63 | 0.696 | 0.863 | +0.167 |
| correct line times: 2b vs. LRCLIB lines | MMS_FA | Lead | 63 | 0.703 | 0.869 | +0.166 |

#### Same songs, song mean, non-Japanese only

| comparison | aligner | input | songs | A | B | B − A |
| --- | --- | --- | --- | --- | --- | --- |
| text gain: 2a vs. 10 s ASR text | Qwen monotonic | Dry lead | 76 | 0.667 | 0.714 | +0.047 |
| text gain: 2a vs. 10 s ASR text | Qwen monotonic | Lead | 76 | 0.646 | 0.690 | +0.044 |
| text gain: 2a vs. 10 s ASR text | MMS_FA | Dry lead | 76 | 0.792 | 0.855 | +0.063 |
| text gain: 2a vs. 10 s ASR text | MMS_FA | Lead | 76 | 0.795 | 0.856 | +0.062 |
| placement cost: full song vs. 2a | Qwen monotonic | Dry lead | 68 | 0.720 | 0.193 | -0.527 |
| placement cost: full song vs. 2a | Qwen monotonic | Lead | 68 | 0.696 | 0.198 | -0.497 |
| placement cost: full song vs. 2a | MMS_FA | Dry lead | 76 | 0.855 | 0.812 | -0.043 |
| placement cost: full song vs. 2a | MMS_FA | Lead | 76 | 0.856 | 0.813 | -0.043 |
| chunks (> 5 min, Qwen) vs. 2a | Qwen monotonic | Dry lead | 8 | 0.659 | 0.186 | -0.473 |
| chunks (> 5 min, Qwen) vs. 2a | Qwen monotonic | Lead | 8 | 0.639 | 0.199 | -0.440 |
| correct line times: 2b vs. LRCLIB lines | Qwen monotonic | Dry lead | 63 | 0.576 | 0.712 | +0.136 |
| correct line times: 2b vs. LRCLIB lines | Qwen monotonic | Lead | 63 | 0.561 | 0.698 | +0.137 |
| correct line times: 2b vs. LRCLIB lines | MMS_FA | Dry lead | 63 | 0.696 | 0.863 | +0.167 |
| correct line times: 2b vs. LRCLIB lines | MMS_FA | Lead | 63 | 0.703 | 0.869 | +0.166 |

#### --language of the Japanese charts

| Reference | --language |
| --- | --- |
| altima-i-ll-believe-tv | ref |
| miki-matsubara-mayonaka-no-door-stay-with-me | ref |
| radwimps-feat-toaka-suzume | English |
| radwimps-nandemo-nai-ya-movie-ver | ref |
| radwimps-sparkle | ref |
| shun-akiyama-baka-mitai | ref |
| wagakki-band-senbonzakura | ref |

### Text comparison (no alignment)

WER vs. the chart text (`eval/metrics.py` normalization) of the ASR text (`words/asr_10s.json`, all
windows) and of LRCLIB's synced lines (`words/lrclib.json`); for Japanese charts over morae (below).

<details><summary>Per song (84)</summary>

| Reference | ASR WER | LRCLIB WER |
| --- | --- | --- |
| adele-someone-like-you | 0.108 | 0.072 |
| against-the-current-legends-never-die | 0.123 | 0.148 |
| altima-i-ll-believe-tv | 0.604 (morae) | – |
| artemas-i-like-the-way-you-kiss-me | 0.169 | 0.091 |
| aurora-cure-for-me | 0.212 | 0.035 |
| billie-eilish-what-was-i-made-for | 0.083 | 0.000 |
| billy-talent-fallen-leaves | 0.186 | 0.010 |
| bridgit-mendler-hurricane | 0.175 | – |
| britney-spears-toxic | 0.704 | 0.073 |
| chappell-roan-the-subway | 0.202 | 0.188 |
| coldplay-viva-la-vida | 0.090 | 0.045 |
| conan-gray-never-ending-song | 0.165 | 0.006 |
| conan-gray-yours | 0.079 | 0.075 |
| david-guetta-sia-titanium | 0.137 | 0.042 |
| disneys-frozen-let-it-go-idina-menzel | 0.022 | – |
| ed-sheeran-i-see-fire | 0.287 | 0.066 |
| ed-sheeran-justin-bieber-i-dont-care | 0.160 | 0.089 |
| epic-the-musical-the-challenge | 0.062 | – |
| evanescence-bring-me-to-life | 0.347 | 0.279 |
| frank-sinatra-my-way | 0.021 | 0.017 |
| fun-carry-on | 0.231 | 0.223 |
| fun-janelle-monae-we-are-young | 0.046 | 0.006 |
| giant-rooks-watershed | 0.286 | 0.095 |
| gracie-abrams-thats-so-true | 0.129 | 0.052 |
| green-day-21-guns | 0.016 | 0.004 |
| hozier-too-sweet | 0.051 | 0.129 |
| imagine-dragons-believer | 0.317 | 0.031 |
| imagine-dragons-radioactive | 0.152 | 0.287 |
| imagine-dragons-warriors | 0.092 | 0.141 |
| israel-kamakawiwo-ole-over-the-rainbow-wonderful-world | 0.222 | – |
| jj-wasted-love-esc-2025-austria | 0.338 | – |
| john-legend-all-of-me | 0.024 | 0.009 |
| joji-slow-dancing-in-the-dark | 0.153 | 0.273 |
| kansas-carry-on-wayward-son | 0.420 | 0.004 |
| katy-perry-cozy-little-christmas | 0.202 | 0.474 |
| katy-perry-feat-skip-marley-chained-to-the-rhythm | 0.226 | 0.204 |
| katy-perry-hey-hey-hey | 0.175 | 0.191 |
| kda-ft-madison-beer-and-kim-petras-villain | 0.160 | – |
| kpop-demon-hunters-huntr-x-golden | 0.239 | – |
| kpop-demon-hunters-huntr-x-what-it-sounds-like | 0.116 | 0.061 |
| kumiko-noma-lilium-tv | 1.000 | – |
| lady-gaga-poker-face | 0.373 | 0.479 |
| limp-bizkit-behind-blue-eyes | 0.053 | 0.018 |
| little-big-hypnodancer | 0.641 | 0.172 |
| marina-and-the-diamonds-how-to-be-a-heartbreaker | 0.140 | 0.099 |
| marina-and-the-diamonds-primadonna | 0.127 | 0.010 |
| miki-matsubara-mayonaka-no-door-stay-with-me | 0.605 (morae) | 0.181 (morae) |
| miracle-of-sound-valhalla-calling | 0.393 | 0.122 |
| muse-falling-away-with-you | 0.122 | 0.041 |
| nemo-the-code-esc-2024-switzerland | 0.199 | – |
| neon-trees-everybody-talks | 0.123 | 0.104 |
| of-monsters-and-men-little-talks | 0.110 | 0.012 |
| olivia-rodrigo-drivers-license | 0.048 | 0.062 |
| olivia-rodrigo-drop-dead | 0.185 | 0.048 |
| olivia-rodrigo-robert-smith-whats-wrong-with-me | 0.202 | – |
| olivia-rodrigo-stupid-song | 0.115 | 0.094 |
| owl-city-fireflies | 0.052 | 0.110 |
| philipp-poisel-wie-soll-ein-mensch-das-ertragen | 0.354 | 0.111 |
| radwimps-feat-toaka-suzume | 0.208 (morae) | 0.055 (morae) |
| radwimps-nandemo-nai-ya-movie-ver | 0.395 (morae) | – |
| radwimps-sparkle | 0.263 (morae) | 0.577 (morae) |
| rag-n-bone-man-human | 0.035 | – |
| rihanna-s-m | 0.314 | 0.105 |
| sabaton-40-1 | 0.194 | 0.028 |
| sabrina-carpenter-bed-chem | 0.221 | 0.140 |
| sabrina-carpenter-manchild | 0.178 | 0.159 |
| shun-akiyama-baka-mitai | 0.516 (morae) | – |
| slimane-mon-amour-esc-2024-france | 0.255 | 0.110 |
| sombr-my-body-isnt-ready | 0.185 | 0.000 |
| sombr-undressed | 0.189 | 0.000 |
| survivor-eye-of-the-tiger | 0.193 | 0.050 |
| taylor-swift-the-fate-of-ophelia | 0.187 | – |
| taylor-swift-this-is-me-trying | 0.104 | 0.008 |
| the-greatest-showman-from-now-on | 0.389 | – |
| thirty-seconds-to-mars-this-is-war | 0.280 | 0.106 |
| tokio-hotel-automatic | 0.198 | 0.113 |
| tom-odell-another-love | 0.104 | 0.052 |
| tommy-cash-espresso-macchiato-esc-2025-estonia | 0.290 | – |
| tryhardninja-feat-captainsparklez-revenge-minecraft-creeper-song | 0.217 | 0.089 |
| twenty-ne-pilts-the-line | 0.009 | 0.014 |
| udo-jurgens-griechischer-wein | 0.050 | 0.025 |
| wagakki-band-senbonzakura | 0.381 (morae) | 0.149 (morae) |
| will-i-am-britney-spears-scream-and-shout | 0.202 | 0.152 |
| wiz-khalifa-ft-charlie-puth-see-you-again | 0.067 | 0.139 |
| **mean**, word WER (without Lilium and Japanese; ASR 76, LRCLIB 63 songs) | **0.185** | **0.098** |
| **mean**, mora error rate, Japanese (ASR 7, LRCLIB 4 songs) | **0.425** | **0.241** |

</details>

Word WER mean (without Lilium and the Japanese charts): **ASR 0.185** (76 songs), **LRCLIB 0.098**
(63 songs). Japanese charts (romaji) against romanized Japanese-script text, error rate over morae:
ASR 0.425 (7), LRCLIB 0.241 (4). English charts with one hallucinated CJK window in the ASR text
(britney-spears-toxic, conan-gray-never-ending-song, joji-slow-dancing-in-the-dark) count as word
WER; the CJK tokens are errors.

### Findings

- **2a vs. today's 10 s config, the text gain:** perfect text removes nearly all unmatched Words
  (0.156–0.172 → 0.005 pooled), but only 34–40 % of that comes back as Words within 300 ms:
  MMS_FA +0.063 song mean (0.792 → 0.855 on the same 76 songs), Qwen +0.060 on all 83 (+0.047
  without the Japanese songs, where it gains most: 0.451 → 0.649). The rest moves to "matched
  > 300 ms". Likely causes, not checked word by word: the Words the ASR missed are the harder ones
  to time as well, and the placement puts some of them into a neighbouring window.
- **Full song vs. 2a, what the windows cost or give:** MMS_FA on the whole song is 0.030 below 2a
  (0.821 vs. 0.850; −0.043 without Japanese), so the 10 s windows with their ASR anchors are worth
  a few points even with perfect text, and the placement costs less than it gives. For Japanese
  the full song is better (0.910 vs. 0.798): there the mora placement is the weak part. **Qwen
  collapses on a whole song** (0.186; 0.80 of the Words matched but > 300 ms) and on 240 s chunks
  (0.239 on the 10 long songs, vs. 0.692 in 2a): Qwen3-ForcedAligner needs short windows.
- **2b vs. the LRCLIB line windows, what correct line times would give:** +0.150 (Qwen) and +0.167
  (MMS_FA) on the songs with LRCLIB lines, to 0.711 / 0.863. Correct times plus correct text make
  line windows the best MMS_FA setup (0.872 / 0.878 on 83 songs) but only 0.013–0.019 above 2a on
  non-Japanese songs; LRCLIB's own line times (−20 … −58 s shifts, #26) are what loses today.
- **Does Qwen gain more than MMS_FA from perfect text? (input for #29)** No. Without the
  Japanese songs Qwen gains +0.047, MMS_FA +0.063, and the gap stays (2a: 0.714 vs. 0.855; 2b:
  0.710 vs. 0.868). Qwen's loss is timing, not text: pooled "matched > 300 ms" is 0.28–0.30 for
  Qwen and 0.12–0.14 for MMS_FA with perfect text. Better text does not make Qwen competitive.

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
