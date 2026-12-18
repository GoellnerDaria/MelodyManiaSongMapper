"""GPU meter for the smoke tests: torch allocator peak, sampled nvidia-smi peak, wall time.

Imported by setup/smoke/<env>.py (the script folder is on sys.path); needs torch, so it is not in vm/.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time


def _smi_used_mib(pid: int) -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    for ln in out.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) == 2 and parts[0] == str(pid) and parts[1].isdigit():
            return int(parts[1])
    return 0


class Peak:
    """Measure one model: torch allocator peak, sampled nvidia-smi peak and wall time.

        with Peak() as pk:
            ...load + infer...
        pk.torch_mib, pk.smi_mib, pk.runtime_s
    """

    def __init__(self, interval_s: float = 0.05):
        self.interval_s = interval_s
        self.torch_mib = self.smi_mib = 0
        self.runtime_s = 0.0
        self._stop = threading.Event()

    def _sample(self) -> None:
        pid = os.getpid()
        while not self._stop.is_set():
            used = _smi_used_mib(pid)
            if used:
                self.smi_mib = max(self.smi_mib, used)
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "Peak":
        import torch
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        import torch
        torch.cuda.synchronize()
        self.runtime_s = round(time.perf_counter() - self._t0, 1)
        self.torch_mib = round(torch.cuda.max_memory_allocated() / 2**20)
        self._stop.set()
        self._thread.join()
