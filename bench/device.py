"""Device helpers: TPU (torch_tpu) > CUDA > CPU, sync before reading a clock, TorchTPU eager mode, env stamp.

Ported from llm-steering-tpu (batched_steering/device.py) and extended with CUDA.
"""
from __future__ import annotations

import os
import platform
import time

import torch


def tpu_available() -> bool:
    try:
        import torch_tpu  # noqa: F401
    except Exception:
        return False
    return True


def get_device(name: str | None = None) -> torch.device:
    """`name` > $BENCH_DEVICE > tpu if torch_tpu is installed > cuda if available > cpu."""
    name = name or os.environ.get("BENCH_DEVICE")
    if not name:
        name = "tpu" if tpu_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    if name == "tpu":
        import torch_tpu  # noqa: F401  (registers the "tpu" device)
    return torch.device(name)


def sync(device: torch.device | str | None = None) -> None:
    """Block until queued device work is done. TPU and CUDA run asynchronously: sync before and after timing."""
    kind = torch.device(device).type if device is not None else None
    if kind == "cpu":
        return
    try:
        torch.accelerator.synchronize()
    except Exception:
        if kind == "cuda":
            torch.cuda.synchronize()


def set_eager_mode(mode: str) -> str:
    """TorchTPU eager mode: "strict" (DEFER_NEVER, default) or "defer" (DEFER_AND_FUSE). Returns what was set."""
    if not tpu_available():
        return "n/a"
    import torch_tpu  # noqa: F401
    em = torch.tpu.EagerMode
    torch.tpu.set_eager_mode(em.DEFER_AND_FUSE if mode == "defer" else em.DEFER_NEVER)
    return mode


class Timer:
    """with Timer(device) as t: ...  -> t.seconds, synced on both ends."""

    def __init__(self, device=None):
        self.device = device
        self.seconds = float("nan")

    def __enter__(self):
        sync(self.device)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        sync(self.device)
        self.seconds = time.perf_counter() - self._t0
        return False


def env_stamp(device: torch.device | None = None) -> dict:
    """Versions and settings, saved next to every result."""
    import transformers

    stamp = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "device": str(device) if device is not None else None,
        "defer_and_fuse_env": os.environ.get("TORCH_TPU_DEFER_AND_FUSE", ""),
    }
    try:
        import torch_tpu

        stamp["torch_tpu"] = getattr(torch_tpu, "__version__", "?")
    except Exception:
        stamp["torch_tpu"] = None
    if device is not None and torch.device(device).type == "cuda":
        stamp["gpu"] = torch.cuda.get_device_name(0)
        stamp["cuda"] = torch.version.cuda
    return stamp
