"""s03 align (env: asr). Qwen3-ForcedAligner words, HubertFA phones/breaths (hfa env subprocess) -> 03_words.json, 03_alignment.TextGrid.

Spec: CLAUDE.md "Stage specs" / "Charting rules". Not implemented yet (roadmap phase 2).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vm.stage import StageContext, run_stage  # noqa: E402


def add_args(ap):
    ap.add_argument("--aligner", choices=["qwen", "mfa"], default=None)


def main(ctx: StageContext) -> None:
    raise NotImplementedError("s03 align: phase 2")


if __name__ == "__main__":
    sys.exit(run_stage("s03", main, add_args))
