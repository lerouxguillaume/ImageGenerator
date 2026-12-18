"""The device the engine computes on. Named by the app at the start
(--device), never assumed: nothing else in the package says "cuda", so that
another vendor's is one more branch here (roadmap_engine.md, "No vendor lock-in").
"""
from __future__ import annotations

from typing import Any

import torch

KINDS = ("cuda", "cpu")
_MIB = 1024 * 1024

# What torch raises when the card is full.
OutOfMemory = torch.OutOfMemoryError


class DeviceMissing(Exception):
    pass


def find(kind: str) -> torch.device:
    if kind == "cpu":
        return torch.device("cpu")
    if kind == "cuda":
        if not torch.cuda.is_available():
            raise DeviceMissing("No NVIDIA card that this torch can use was found "
                                f"(torch {torch.__version__}).")
        return torch.device("cuda")
    raise DeviceMissing(f"This engine does not know the device \"{kind}\".")


def describe(device: torch.device) -> dict[str, Any]:
    """For `ready`: what the app logs, and shows of the card."""
    if device.type == "cuda":
        _, total = torch.cuda.mem_get_info(device)
        return {"kind": "cuda", "name": torch.cuda.get_device_name(device),
                "memory_mb": total // _MIB, "runtime": f"CUDA {torch.version.cuda}"}
    return {"kind": device.type, "name": "the processor", "memory_mb": 0, "runtime": ""}


def empty_cache(device: torch.device) -> None:
    """Gives back to the system what torch keeps for its next allocations."""
    if device.type == "cuda":
        torch.cuda.empty_cache()


def memory(device: torch.device) -> dict[str, int]:
    """What the engine still holds of the card (without its own context, which
    torch cannot count), and what the card has free, in MiB."""
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        return {"reserved_mb": torch.cuda.memory_reserved(device) // _MIB,
                "free_mb": free // _MIB, "total_mb": total // _MIB}
    return {"reserved_mb": 0, "free_mb": 0, "total_mb": 0}


def start_peak(device: torch.device) -> None:
    """Counts the most the engine holds of the card from now on (peak_mb)."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_mb(device: torch.device) -> int:
    """The most the engine's tensors took of the card since start_peak, in MiB."""
    return torch.cuda.max_memory_allocated(device) // _MIB if device.type == "cuda" else 0


def half_precision(device: torch.device) -> bool:
    """Whether a part is run at the precision its model.json names. On the
    processor everything runs in fp32: fp16 there is slow, and wrong on some
    kernels."""
    return device.type != "cpu"
