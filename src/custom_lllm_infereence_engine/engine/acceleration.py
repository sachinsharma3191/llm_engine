"""Capability reporting for accelerated paths.

Every accelerated path has one status. ``require`` raises for any path that is
not usable here, so a request for an unsupported path fails loudly. It never
silently falls back to something slower or different.
"""

import os
from dataclasses import dataclass

import torch


class UnsupportedAccelerationError(RuntimeError):
    """The requested accelerated path is not available on this backend."""


@dataclass(frozen=True)
class Capability:
    status: str  # supported | behind_flag | not_adopted | unsupported
    note: str


def _cuda_or_mps() -> bool:
    return torch.cuda.is_available() or torch.backends.mps.is_available()


CAPABILITIES: dict[str, Capability] = {
    "sdpa_attention": Capability(
        "supported",
        "transformers' scaled_dot_product_attention is the default attention path",
    ),
    "speculative_decoding": Capability(
        "behind_flag", "enabled with ENGINE_SPECULATIVE=1; single-request path"
    ),
    "torch_compile": Capability(
        "not_adopted",
        "available in PyTorch, but no measured gain and no passing parity run yet",
    ),
    "packed_quantized_execution": Capability(
        "unsupported",
        "no backend here consumes packed low-bit weights natively; reconstruction-only results are not execution",
    ),
    "custom_gpu_kernels": Capability("unsupported", "deferred by roadmap policy"),
}


def status(name: str) -> str:
    if name not in CAPABILITIES:
        raise KeyError(f"unknown accelerated path {name!r}")
    return CAPABILITIES[name].status


def require(name: str) -> None:
    """Raise unless the path can run. ``behind_flag`` paths are usable once their flag is set."""
    capability = CAPABILITIES.get(name)
    if capability is None:
        raise KeyError(f"unknown accelerated path {name!r}")
    if capability.status in ("supported", "behind_flag"):
        return
    raise UnsupportedAccelerationError(
        f"{name} is {capability.status}: {capability.note}"
    )


def requested_from_env(environ=os.environ) -> list[str]:
    """Paths the operator asked for with ENGINE_ACCELERATION (comma-separated)."""
    raw = environ.get("ENGINE_ACCELERATION", "")
    return [name.strip() for name in raw.split(",") if name.strip()]


def enforce_requested(environ=os.environ) -> None:
    for name in requested_from_env(environ):
        require(name)


def report() -> dict:
    return {
        "backends": {
            "cuda": torch.cuda.is_available(),
            "mps": torch.backends.mps.is_available(),
        },
        "accelerator_present": _cuda_or_mps(),
        "paths": {
            name: {"status": cap.status, "note": cap.note}
            for name, cap in CAPABILITIES.items()
        },
    }
