`short.wav`: a ~20 s clip you own with lead vocals (cut from a dev Reference's audio). Every
`setup/<env>.sh` smoke test runs on it. It is supplied locally and never committed (see .gitignore);
point `[eval] fixture_audio` in `config.toml` elsewhere if you keep it outside the repo.
If the file is missing, smoke tests fail (exit 1) and say where to put a clip: a skipped smoke test must not pass the gate.
