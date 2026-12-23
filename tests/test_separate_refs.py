"""Full-song separation runner (eval/separate_refs.py, #19): the parts without models."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

import separate_refs as sr  # noqa: E402


def test_missing_outputs_lists_only_absent_files(tmp_path):
    (tmp_path / "01_lead.wav").write_bytes(b"x")
    assert sr.missing_outputs(tmp_path, ["01_lead.wav", "01_lead_dry.wav"]) == ["01_lead_dry.wav"]
    assert sr.missing_outputs(tmp_path / "nope", ["a"]) == ["a"]


def test_summary_takes_peak_maxima_and_sums_runtime_and_audio_per_model():
    songs = [
        [{"model": "A", "torch_peak_mib": 100, "smi_peak_mib": 300, "runtime_s": 10.0, "audio_s": 200.0},
         {"model": "B", "torch_peak_mib": 50, "smi_peak_mib": 80, "runtime_s": 2.5, "audio_s": 200.0}],
        [{"model": "A", "torch_peak_mib": 120, "smi_peak_mib": 250, "runtime_s": 11.0, "audio_s": 210.5}],
    ]
    rows = sr.summarize(songs)
    assert rows == [
        {"model": "A", "torch_peak_mib": 120, "smi_peak_mib": 300, "runtime_s": 21.0, "audio_s": 410.5,
         "songs": 2},
        {"model": "B", "torch_peak_mib": 50, "smi_peak_mib": 80, "runtime_s": 2.5, "audio_s": 200.0,
         "songs": 1},
    ]


def test_lead_share_flag_is_set_below_the_s01_threshold_only():
    assert sr.lead_flag(0.49, 0.5) == "below lead_energy_warn"
    assert sr.lead_flag(0.5, 0.5) == ""
    assert sr.lead_flag(None, 0.5) == "no 01_karaoke.json"
