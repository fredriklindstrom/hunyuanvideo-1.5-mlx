"""Per-stage measurements: wall time, MLX allocator peak, swap and pageout deltas (macOS), and optionally GPU
energy. Energy is read only if HY15_ENERGY_CMD names a command that prints JSON with a cumulative
"GPU Energy" value in joules; without it the energy fields are left out."""

from __future__ import annotations

import json
import os
import resource
import shlex
import subprocess
import time

ENERGY_CMD = os.environ.get("HY15_ENERGY_CMD", "").strip()


def swap_used_mb() -> float:
    out = subprocess.run(["/usr/sbin/sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    for part in out.split("  "):
        if part.strip().startswith("used"):
            v = part.split("=")[1].strip()
            return float(v.rstrip("MG")) * (1024 if v.endswith("G") else 1)
    return float("nan")


def pageouts() -> int:
    out = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith("Pageouts"):
            return int(line.split(":")[1].strip().rstrip("."))
    return -1


def gpu_joules():
    if not ENERGY_CMD:
        return None
    try:
        e = json.loads(subprocess.run(shlex.split(ENERGY_CMD), capture_output=True, text=True, timeout=5).stdout)
        return float(e["GPU Energy"])
    except Exception:
        return None


class Probe:
    def __init__(self, mx):
        self.mx = mx

    def __enter__(self):
        self.mx.synchronize()
        self.mx.reset_peak_memory()
        self.swap0, self.po0, self.e0 = swap_used_mb(), pageouts(), gpu_joules()
        self.wall0 = time.time()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.mx.synchronize()
        self.seconds = time.perf_counter() - self.t0
        e1 = gpu_joules()
        self.gpu_j = (e1 - self.e0) if (e1 is not None and self.e0 is not None) else None
        self.mlx_peak_gb = self.mx.get_peak_memory() / 1e9
        self.swap_delta_mb = swap_used_mb() - self.swap0
        self.pageouts = pageouts() - self.po0
        self.max_rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
        return False

    def as_dict(self, prefix: str) -> dict:
        d = {
            f"{prefix}_start_epoch": round(self.wall0, 1),
            f"{prefix}_s": round(self.seconds, 2),
            f"{prefix}_mlx_peak_gb": round(self.mlx_peak_gb, 2),
            f"{prefix}_swap_delta_mb": round(self.swap_delta_mb, 1),
            f"{prefix}_pageouts": self.pageouts,
            f"{prefix}_proc_max_rss_gb": round(self.max_rss_gb, 2),
        }
        if self.gpu_j is not None:
            d[f"{prefix}_gpu_j"] = round(self.gpu_j, 1)
            d[f"{prefix}_gpu_w_avg"] = round(self.gpu_j / max(self.seconds, 1e-9), 1)
        return d
