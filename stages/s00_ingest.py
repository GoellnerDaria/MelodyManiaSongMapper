"""s00 ingest (env: misc). Read tags, decode to 00_mix.wav (44.1 kHz stereo float32), song id = sha256(audio)[:12].

Spec: CLAUDE.md "Stage specs" / "Charting rules". Not implemented yet (roadmap phase 2).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vm.stage import StageContext, run_stage  # noqa: E402


def add_args(ap):
    ap.add_argument("--input", type=Path, required=True, help="source audio file")
    ap.add_argument("--artist")
    ap.add_argument("--title")
    ap.add_argument("--album")


def main(ctx: StageContext) -> None:
    raise NotImplementedError("s00 ingest: phase 2")


if __name__ == "__main__":
    sys.exit(run_stage("s00", main, add_args))
