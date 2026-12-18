import pytest

from vm import smoke


def test_missing_fixture_fails_with_where_to_put_a_clip(tmp_path, capsys):
    cfg = tmp_path / "config.toml"
    cfg.write_text('[eval]\nfixture_audio = "eval/fixtures/short.wav"\n')
    with pytest.raises(SystemExit) as e:
        smoke.fixture(config=cfg, root=tmp_path)
    assert e.value.code == 1
    err = capsys.readouterr().err
    assert str(tmp_path / "eval/fixtures/short.wav") in err
    assert "20 s clip" in err


def test_present_fixture_is_returned(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text('[eval]\nfixture_audio = "clip.wav"\n')
    (tmp_path / "clip.wav").write_bytes(b"RIFF")
    assert smoke.fixture(config=cfg, root=tmp_path) == tmp_path / "clip.wav"


def test_record_vram_adds_then_replaces_row_per_model(tmp_path):
    doc = tmp_path / "VRAM.md"
    smoke.record_vram(doc, {"env": "sep", "model": "HyperACE v2 vocals", "torch_peak_mib": 5000,
                            "smi_peak_mib": 6200, "runtime_s": 12.5, "audio_s": 20.0,
                            "date": "2026-12-18"})
    smoke.record_vram(doc, {"env": "sep", "model": "Karaoke", "torch_peak_mib": 1,
                            "smi_peak_mib": 2, "runtime_s": 3.0, "audio_s": 20.0,
                            "date": "2026-12-18"})
    smoke.record_vram(doc, {"env": "sep", "model": "HyperACE v2 vocals", "torch_peak_mib": 4800,
                            "smi_peak_mib": 6000, "runtime_s": 11.0, "audio_s": 20.0,
                            "date": "2026-12-19"})
    rows = [l for l in doc.read_text().splitlines() if l.startswith("| sep")]
    assert rows == [
        "| sep | HyperACE v2 vocals | 4800 | 6000 | 11.0 | 20.0 | 2026-12-19 |",
        "| sep | Karaoke | 1 | 2 | 3.0 | 20.0 | 2026-12-18 |",
    ]
