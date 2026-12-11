"""s05 pitch (env: misc). RMVPE (ONNX) + PESTO f0 on 01_lead_dry.wav, 10 ms hop -> 05_f0.npz.

Spec: CLAUDE.md "Stage specs" / "Charting rules". Not implemented yet (roadmap phase 2).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vm.stage import StageContext, run_stage  # noqa: E402


def main(ctx: StageContext) -> None:
    raise NotImplementedError("s05 pitch: phase 2")


if __name__ == "__main__":
    sys.exit(run_stage("s05", main))
