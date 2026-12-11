"""Logging to stderr and work/<id>/log.txt."""
from __future__ import annotations

import logging
from pathlib import Path

FMT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"


def get_logger(name: str, work: Path | None = None) -> logging.Logger:
    log = logging.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter(FMT, "%H:%M:%S"))
    log.addHandler(sh)
    if work is not None:
        work.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(work / "log.txt", encoding="utf-8")
        fh.setFormatter(logging.Formatter(FMT))
        log.addHandler(fh)
    log.propagate = False
    return log
