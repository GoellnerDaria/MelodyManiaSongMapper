"""Pinned model downloads: the "Downloads" table of setup/PINS.md is the manifest.

Each row names one file of a Hugging Face repo at a revision SHA (or a direct URL, revision "-"),
its target under $VM_MODELS and its SHA-256. `sync` fetches missing files and verifies every file, present or new.
Stdlib only (runs from the root uv project via setup/download_models.sh).
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

DOWNLOADS_HEADING = "## Downloads"


class ChecksumError(RuntimeError):
    pass


@dataclass(frozen=True)
class Pin:
    model: str
    repo: str      # HF repo id, or a direct https:// URL of the file (then revision is "-")
    revision: str
    file: str      # path inside the HF repo
    target: str    # path under $VM_MODELS
    sha256: str
    license: str

    @property
    def url(self) -> str:
        if self.repo.startswith("https://"):
            return self.repo   # not on HF: the SHA-256 pins the file
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.file}"


def read_pins(pins_md: Path) -> list[Pin]:
    """Rows of the first table under the '## Downloads' heading."""
    pins, in_section = [], False
    for line in Path(pins_md).read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            if in_section:
                break
            in_section = line.startswith(DOWNLOADS_HEADING)
            continue
        if not in_section or not line.startswith("|"):
            continue
        cells = [c.strip().strip("`").strip() for c in line.strip().strip("|").split("|")]
        if cells[0] == "Model" or set(cells[0]) <= {"-", " "}:
            continue
        pins.append(Pin(*cells[:7]))
    return pins


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def http_fetch(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "voice-mapper-setup"})
    with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)


def sync(pins_md: Path, models_root: Path, fetch: Callable[[str, Path], None] = http_fetch,
         log: Callable[[str], None] = print) -> list[Path]:
    """Download missing pinned files, verify all. Raises ChecksumError on any mismatch."""
    done = []
    for pin in read_pins(pins_md):
        target = Path(models_root) / pin.target
        if target.exists():
            got = sha256(target)
            if got != pin.sha256:
                raise ChecksumError(f"{target}: SHA-256 {got} does not match the pin {pin.sha256} "
                                    f"in setup/PINS.md; delete the file and rerun")
            log(f"ok    {pin.target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            log(f"fetch {pin.url}")
            try:
                fetch(pin.url, part)
                got = sha256(part)
                if got != pin.sha256:
                    raise ChecksumError(f"{pin.url}: downloaded SHA-256 {got} does not match "
                                        f"the pin {pin.sha256} in setup/PINS.md")
            except BaseException:
                part.unlink(missing_ok=True)
                raise
            part.rename(target)
            log(f"ok    {pin.target}")
        done.append(target)
    return done


def main() -> int:
    from vm.paths import ROOT, models_dir
    try:
        sync(ROOT / "setup" / "PINS.md", models_dir())
    except ChecksumError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
