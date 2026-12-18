# SingMelody weights run on openvpi/GAME code through our own wrapper

SingMelody's code repo (github.com/pymaster17/SingMelody) is gone: it returns 404, and there is no
archive or PyPI copy. Its weights survive on Hugging Face (`pymaster/SingMelody`,
`game-multilingual-singlestep-v1`, MIT). That checkpoint is a retrained openvpi/GAME: same
architecture, same Lightning `.ckpt` + `config.yaml` + `lang_map.json` bundle, and its state dict
matches GAME's model class. Only the config's class paths differ (`singmelody.game.upstream._modules.…`
instead of `modules.…`). So we run it with pinned openvpi/GAME code through a thin wrapper of our own
(config path rewrite, TextGrid → `align` CSV, `--nsteps 1`), in the same env as GAME-1.0-large.
That env is named `notes`. The s04 vote is between two checkpoints of one codebase, not two programs.

## Consequences

- SingMelody's single-step `t` is not published. It has to be found by a sweep on dev before the
  s04 vote is tuned. Until then the smoke test uses GAME's `align` default (`--t0 0`).
- Both Candidates share GAME's preprocessing and decoding, so a bug there hits both voters at once.
- Five stage envs instead of the guide's six.
