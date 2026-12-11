"""s08 write (env: misc). UltraStar writer (1.0.0 / 1.1.0) + audio copy + report.json.

Spec: CLAUDE.md "Stage specs" / "Charting rules". Not implemented yet (roadmap phase 2).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vm.stage import StageContext, run_stage  # noqa: E402


def add_args(ap):
    ap.add_argument("--format", choices=["1.0.0", "1.1.0"], default=None)


def main(ctx: StageContext) -> None:
    raise NotImplementedError("s08 write: phase 2")


if __name__ == "__main__":
    sys.exit(run_stage("s08", main, add_args))
