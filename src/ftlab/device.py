"""Machine detection and memory sampling on Apple Silicon.

MPS has no peak-memory counter (no `max_memory_allocated`), so `MemorySampler` samples
`torch.mps.current_allocated_memory()` (live tensors) and
`torch.mps.driver_allocated_memory()` (everything Metal holds for this process,
including the caching allocator's free blocks) at fixed points of every step and keeps
the maximum. Because the caching allocator keeps blocks it has used, the driver figure
after backward is a fair upper bound of the true peak inside forward and backward,
which a sample taken *between* ops cannot see directly.
"""
from __future__ import annotations

import platform
import subprocess
from dataclasses import dataclass, field

import psutil

GB = 2**30


def _sysctl(key: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def machine_info() -> dict:
    """Chip, RAM, Metal GPU limit, OS and library versions, recorded with every result."""
    mem = _sysctl("hw.memsize")
    total = int(mem) if mem else psutil.virtual_memory().total
    info = {
        "chip": _sysctl("machdep.cpu.brand_string") or platform.processor(),
        "model": _sysctl("hw.model"),
        "total_ram_gb": total / GB,
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        "gpu_limit_gb": None,
        "versions": library_versions(),
    }
    try:
        import torch

        if torch.backends.mps.is_available():
            info["gpu_limit_gb"] = torch.mps.recommended_max_memory() / GB
    except Exception:  # noqa: BLE001 - detection must never fail a run
        pass
    return info


def library_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for pkg in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "datasets", "metaflow"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def pick_device(smoke: bool) -> str:
    """Smoke runs stay on CPU; real runs need MPS (and say so rather than fall back)."""
    if smoke:
        return "cpu"
    import torch

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available; real runs measure the Apple GPU and will not fall back to CPU")
    return "mps"


def swap_used_gb() -> float:
    return psutil.swap_memory().used / GB


@dataclass
class MemorySampler:
    """Keeps the maximum of each memory counter over all `sample()` calls."""

    device: str
    peak_alloc_gb: float = 0.0
    peak_driver_gb: float = 0.0
    peak_rss_gb: float = 0.0
    by_phase: dict = field(default_factory=dict)

    def sample(self, phase: str) -> dict:
        snap = {"rss_gb": psutil.Process().memory_info().rss / GB}
        if self.device == "mps":
            import torch

            snap["alloc_gb"] = torch.mps.current_allocated_memory() / GB
            snap["driver_gb"] = torch.mps.driver_allocated_memory() / GB
            self.peak_alloc_gb = max(self.peak_alloc_gb, snap["alloc_gb"])
            self.peak_driver_gb = max(self.peak_driver_gb, snap["driver_gb"])
        self.peak_rss_gb = max(self.peak_rss_gb, snap["rss_gb"])
        prev = self.by_phase.get(phase, {})
        self.by_phase[phase] = {k: max(v, prev.get(k, 0.0)) for k, v in snap.items()}
        return snap


def empty_cache(device: str) -> None:
    import gc

    gc.collect()
    if device == "mps":
        import torch

        torch.mps.empty_cache()
