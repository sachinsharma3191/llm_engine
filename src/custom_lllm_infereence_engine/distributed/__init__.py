"""Distributed inference: data parallel workers and a Gloo tensor-parallel reference.

``support_matrix()`` is the authoritative statement of what is implemented,
verified here, and pending hardware. Anything not listed as supported raises
``UnsupportedModeError`` rather than running silently.
"""

from dataclasses import dataclass


class UnsupportedModeError(NotImplementedError):
    """A parallelism mode that is staged, not implemented, or not qualified here."""


@dataclass(frozen=True)
class SupportEntry:
    feature: str
    status: str  # "verified-cpu", "pending-hardware", "staged", "unsupported"
    note: str


def support_matrix() -> tuple[SupportEntry, ...]:
    return (
        SupportEntry(
            "data_parallel_cpu_gloo",
            "verified-cpu",
            "Process workers, deterministic sharding, timeouts, crash isolation",
        ),
        SupportEntry(
            "tensor_parallel_llama_cpu_gloo",
            "verified-cpu",
            "Reference sharded forward for Llama-family models, no KV cache",
        ),
        SupportEntry(
            "tensor_parallel_cuda_multi_gpu",
            "pending-hardware",
            "Needs two NVIDIA GPUs on one host",
        ),
        SupportEntry(
            "tensor_parallel_rocm",
            "pending-hardware",
            "Needs an AMD ROCm build and GPUs",
        ),
        SupportEntry(
            "tensor_parallel_mps",
            "unsupported",
            "MPS exposes one device; no multi-device collective",
        ),
        SupportEntry(
            "pipeline_parallel", "staged", "Deferred until a concrete model needs it"
        ),
        SupportEntry(
            "expert_parallel",
            "staged",
            "Deferred until a mixture-of-experts model is in scope",
        ),
        SupportEntry(
            "distributed_cache", "staged", "Depends on the paged cache exchange design"
        ),
        SupportEntry(
            "multi_host", "pending-hardware", "Needs a second host and a shared network"
        ),
    )


def require_supported(feature: str) -> None:
    for entry in support_matrix():
        if entry.feature == feature:
            if entry.status.startswith("verified"):
                return
            raise UnsupportedModeError(f"{feature} is {entry.status}: {entry.note}")
    raise UnsupportedModeError(f"Unknown parallelism feature {feature!r}")
