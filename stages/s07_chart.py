"""s07 chart (env: misc). Syllables, note->syllable, octave fix, key rounding, grid, clean, line breaks, note types -> 07_chart.json.

Spec: CLAUDE.md "Stage specs" / "Charting rules". Not implemented yet (roadmap phase 2).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vm.stage import StageContext, run_stage  # noqa: E402


def main(ctx: StageContext) -> None:
    raise NotImplementedError("s07 chart: phase 2")


if __name__ == "__main__":
    sys.exit(run_stage("s07", main))
