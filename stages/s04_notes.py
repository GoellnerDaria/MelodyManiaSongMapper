"""s04 notes (env: notes). SingMelody notes per word + GAME align (game env subprocess), vote with s05 f0 -> 04_notes.json.

Spec: CLAUDE.md "Stage specs" / "Charting rules". Not implemented yet (roadmap phase 2).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vm.stage import StageContext, run_stage  # noqa: E402


def main(ctx: StageContext) -> None:
    raise NotImplementedError("s04 notes: phase 2")


if __name__ == "__main__":
    sys.exit(run_stage("s04", main))
