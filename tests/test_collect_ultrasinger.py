"""eval/collect_ultrasinger.py: UltraSinger writes pitch = MIDI - 48; the project uses MIDI - 60."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from collect_ultrasinger import to_project_pitch  # noqa: E402

US_CHART = """#VERSION:1.0.0
#TITLE:audio
#BPM:378.14
#GAP:14847
: 0 4 14 I'm 
* 4 2 12 some
F 6 2 -3 thing 
R 8 1 0 yo 
- 10
: 12 3 2 ~
E
"""


def test_pitches_move_down_one_octave_and_nothing_else_changes():
    assert to_project_pitch(US_CHART) == """#VERSION:1.0.0
#TITLE:audio
#BPM:378.14
#GAP:14847
: 0 4 2 I'm 
* 4 2 0 some
F 6 2 -15 thing 
R 8 1 -12 yo 
- 10
: 12 3 -10 ~
E
"""
