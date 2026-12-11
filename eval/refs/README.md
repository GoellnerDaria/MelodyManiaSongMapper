# Reference set

30–50 songs you own, each with a high-quality USDB chart (mixed tempo, ballads, rap, ≥ 5 German,
≥ 5 other non-English songs, 3 live recordings). See "Evaluation harness" in docs/voice-mapper-guide.md.

```text
eval/refs/<id>/
  chart.txt     # reference chart, GAP/BPM fixed against *this* audio
  meta.json     # {"artist": "...", "title": "...", "album": "...", "split": "dev" | "test"}
  audio.mp3     # gitignored; or set "audio": "/abs/path.mp3" in meta.json
```

Songs without `"split"` are assigned 70/30 dev/test by a hash of the id. Score `test` only at phase gates.
