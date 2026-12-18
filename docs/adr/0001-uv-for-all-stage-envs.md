# uv for all stage envs, no conda

The guide builds four of the six stage envs with conda (Miniforge). We build all six with uv instead:
`envs/<name>/` venvs with the Python version the guide names, plus SingMelody's own uv project. uv
installs the Python versions itself, phase 0 (UltraSinger) already used uv only, and one tool means
one install path and one way to record what is installed. The guide's only hard need for conda is
MFA, the `--aligner mfa` fallback, which no phase 1 env contains.

## Consequences

- The MFA fallback has no env. Whoever needs it first adds a conda (or pixi) env just for MFA.
- Repos that ship only `requirements.txt` have no lockfile, so each setup script writes
  `setup/<env>.freeze.txt` after installing, as `setup/ultrasinger.sh` does.
