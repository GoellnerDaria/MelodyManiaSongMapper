# Voice Mapper

Turns a song's audio into an UltraStar chart for Melody Mania, and measures how close that chart comes to a hand-made one.

## Timing

**Beat**:
The UltraStar grid unit: a sixteenth note, 15 / BPM seconds long. Every position and length in a chart is a whole number of Beats.
_Avoid_: tick, step, sixteenth

**BPM**:
The value of a chart's `#BPM` header; a Beat is a quarter of one BPM period.
_Avoid_: tempo (when the header is meant)

**Tempo**:
The musical speed of the recording as heard, in pulses per minute. It is not assumed equal to BPM; it may differ by ×2 or ×0.5.
_Avoid_: BPM (when the felt speed is meant)

**Pulse**:
One musical beat (usually a quarter note) found in the audio by the beat tracker.
_Avoid_: beat (for tracker output)

**Downbeat**:
A Pulse that starts a bar.

**GAP**:
The time in milliseconds from the start of the audio to Beat 0 of the chart.
_Avoid_: offset, delay

## Chart

**Chart**:
An UltraStar text file plus its audio: headers, then one or more Tracks of Notes and Line breaks.
_Avoid_: map, song file, txt

**Track**:
One singer's part of a Chart, a sequence of Lines. A v1 Chart has exactly one Track; duet Charts have more.
_Avoid_: voice, player, part

**Note**:
One sung event in a Chart: start Beat, length in Beats, integer pitch, type and Syllable.
_Avoid_: event, tone

**Golden note**:
A Note of type `*` that scores extra.
_Avoid_: bonus note, star note

**Freestyle note**:
A Note of type `F` whose pitch is not scored.

**Rap note**:
A Note of type `R` (or `G`, golden rap) whose pitch is not scored but whose timing is.

**Syllable**:
The text a Note carries; the last Syllable of a word carries the trailing space.

**Continuation note**:
An extra Note on the same Syllable, written with `~` as its text.
_Avoid_: melisma note, tilde note

**Repair**:
A fallback step that gives a Syllable a Note when transcription left it without one: split, merge within the Word, create, or merge across Words.
_Avoid_: fix, patch

**Warning**:
A message in a Chart's report that points a human at a specific part of the Chart to check.
_Avoid_: error, issue, flag

**Line**:
A stretch of a Track between two Line breaks; shown on screen as one row of lyrics.
_Avoid_: phrase, sentence, row

**Line break**:
The `-` event that ends a Line at a given Beat.
_Avoid_: newline, separator

## Audio

**Vocal stem**:
All singing separated from the mix, lead and backing together.
_Avoid_: vocals (alone), acapella

**Lead**:
The main sung melody separated from the Vocal stem; the only voice Voice Mapper charts.
_Avoid_: main vocal, voice

**Backing**:
Everything in the Vocal stem that is not the Lead.

**Dry lead**:
The Lead with reverb removed; the input to note transcription and pitch tracking.

## Lyrics and notes in progress

**Word**:
A word of the final lyric text. Only Words get Notes; ad-libs the Lead sings outside that text are not charted.
_Avoid_: token

**Lyric line**:
A line of fetched or transcribed lyrics text. It may become one Line, several, or part of one.
_Avoid_: line (alone)

**Transcribed note**:
A note in seconds with a fractional MIDI pitch, as a note model outputs it before it is placed on Beats.
_Avoid_: note (alone), raw note

**Candidate**:
One note model's set of Transcribed notes for one word.

**Voted note**:
The Transcribed note kept after the Candidates for a word are compared.

## Evaluation

**Reference**:
One evaluation song: its audio, its Reference chart and its metadata.
_Avoid_: test song, sample

**Reference chart**:
A hand-made USDB Chart with GAP and BPM corrected against the Reference's own audio.
_Avoid_: ground truth, gold chart

**Estimate**:
Any system's Chart for a Reference, scored against the Reference chart.
_Avoid_: prediction, output

**Baseline**:
A system other than Voice Mapper (UltraSinger, Melody Mania's built-in AI) whose Estimates set the bar to beat.
