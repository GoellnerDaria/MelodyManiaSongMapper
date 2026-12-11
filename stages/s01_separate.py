"""s01 separate (env: sep). Vocal ensemble -> 01_vocals/01_instrumental, karaoke split -> lead/backing, dereverb -> 01_lead_dry.

Spec: CLAUDE.md "Stage specs" / "Charting rules". Not implemented yet (roadmap phase 2).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vm.stage import StageContext, run_stage  # noqa: E402


def add_args(ap):
    ap.add_argument("--no-dereverb", dest="dereverb", action="store_false", default=None)


def main(ctx: StageContext) -> None:
    raise NotImplementedError("s01 separate: phase 2")


if __name__ == "__main__":
    sys.exit(run_stage("s01", main, add_args))
