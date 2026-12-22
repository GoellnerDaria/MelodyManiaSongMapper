import hashlib

import pytest

from vm import models

GOOD = b"checkpoint bytes"
GOOD_SHA = hashlib.sha256(GOOD).hexdigest()

PINS = f"""# Pins

## Downloads (setup/download_models.sh)

| Model | HF repo | Revision | File | Target | SHA-256 | License |
| --- | --- | --- | --- | --- | --- | --- |
| HyperACE v2 vocals | pcunwa/BS-Roformer-HyperACE | 5b1f8283 | `v2_voc/model.ckpt` | `sep/hyperace_v2_voc/model.ckpt` | {GOOD_SHA} | none stated |

## Other table

| A | B |
| --- | --- |
| x | y |
"""


def write_pins(tmp_path):
    p = tmp_path / "PINS.md"
    p.write_text(PINS)
    return p


def test_sync_downloads_missing_file_from_pinned_revision(tmp_path):
    urls = []

    def fetch(url, dest):
        urls.append(url)
        dest.write_bytes(GOOD)

    models.sync(write_pins(tmp_path), tmp_path / "m", fetch)
    assert urls == ["https://huggingface.co/pcunwa/BS-Roformer-HyperACE/resolve/5b1f8283/v2_voc/model.ckpt"]
    assert (tmp_path / "m/sep/hyperace_v2_voc/model.ckpt").read_bytes() == GOOD


def test_sync_skips_present_verified_file(tmp_path):
    target = tmp_path / "m/sep/hyperace_v2_voc/model.ckpt"
    target.parent.mkdir(parents=True)
    target.write_bytes(GOOD)

    def fetch(url, dest):
        raise AssertionError("must not download a verified file")

    models.sync(write_pins(tmp_path), tmp_path / "m", fetch)


def test_sync_fails_on_corrupted_present_file(tmp_path):
    target = tmp_path / "m/sep/hyperace_v2_voc/model.ckpt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"corrupted")
    with pytest.raises(models.ChecksumError, match="model.ckpt"):
        models.sync(write_pins(tmp_path), tmp_path / "m", lambda u, d: None)


def test_sync_rejects_bad_download_and_keeps_no_file(tmp_path):
    with pytest.raises(models.ChecksumError):
        models.sync(write_pins(tmp_path), tmp_path / "m", lambda u, d: d.write_bytes(b"truncated"))
    assert not (tmp_path / "m/sep/hyperace_v2_voc/model.ckpt").exists()


def test_model_env_points_caches_into_models_dir(monkeypatch, tmp_path):
    from vm import paths
    monkeypatch.setenv("VM_MODELS", str(tmp_path))
    env = paths.model_env()
    assert env == {"VM_MODELS": str(tmp_path), "HF_HOME": str(tmp_path / "hf"),
                   "TORCH_HOME": str(tmp_path / "torch")}


def test_a_row_with_a_direct_url_instead_of_an_hf_repo_is_fetched_from_that_url(tmp_path):
    url = "https://dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt"
    p = tmp_path / "PINS.md"
    p.write_text(PINS.replace("| HyperACE v2 vocals | pcunwa/BS-Roformer-HyperACE | 5b1f8283 | `v2_voc/model.ckpt` |",
                              f"| MMS_FA | {url} | - | `model.pt` |"))
    urls = []

    def fetch(u, dest):
        urls.append(u)
        dest.write_bytes(GOOD)

    models.sync(p, tmp_path / "m", fetch)
    assert urls == [url]
