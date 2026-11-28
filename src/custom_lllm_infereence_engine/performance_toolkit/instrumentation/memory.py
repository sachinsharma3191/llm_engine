"""Peak runtime memory, measured differently per backend.

Four different things get called "memory", and this module keeps them apart:

* **Logical tensor storage** — ``numel() * element_size()``. What a payload
  would cost to save or send. Reported by the quantization analysis, not here.
* **Allocator-managed memory** — what torch's caching allocator holds. Larger
  than the live tensors, because freed blocks are kept for reuse.
* **Process memory (RSS)** — everything the OS has resident for the process:
  the interpreter, torch itself, every library, and the tensors.
* **Device memory** — what the driver has reserved on an accelerator.

They are not addends. CPU RSS on an Apple Silicon machine already includes
the unified-memory pages MPS is using, so adding process RSS to MPS driver
memory double-counts the same bytes. Each profile therefore names one
``backend`` whose counters it reports, and anything from another backend is
context rather than part of the total.

Measured against sampled peaks
------------------------------
CUDA keeps its own high-water marks, so its peak is **measured**: exact, with
no polling. CPU and MPS expose only instantaneous values, so their peak is
**sampled** by a background thread. A sampled peak is a lower bound — a spike
shorter than the sampling interval is invisible, and ``peak_is_measured``
says which kind a profile holds.

Further limitations worth knowing when reading these numbers:

* The caching allocator does not return freed blocks to the OS, so a peak
  often reflects an earlier allocation rather than the one being measured.
  Call ``reset`` between cases if you need them independent.
* Accelerator work is asynchronous. A snapshot taken before the device has
  finished describes a state the device has not reached, so the profiler
  synchronizes before reading.
* RSS moves for reasons unrelated to the operation: garbage collection,
  imports, other threads. Small deltas on the CPU backend are noise.
"""

import threading
from dataclasses import dataclass
from enum import Enum
from time import perf_counter, sleep

import torch

from custom_lllm_infereence_engine.engine.model.device import DeviceManager

try:
    import psutil

    PROCESS = psutil.Process()

except ImportError:  # pragma: no cover - psutil is a project dependency
    psutil = None
    PROCESS = None

DEFAULT_SAMPLE_INTERVAL_SECONDS = 0.001

BYTES_PER_MIB = 1024**2


def safe_synchronize(device: torch.device) -> None:
    """Wait for the device, tolerating one the DeviceManager cannot handle."""

    try:
        DeviceManager.synchronize(device)

    except ValueError:
        return


class MemoryBackend(str, Enum):
    """Which counters a profile is reading."""

    CPU_RSS = "cpu_rss"
    MPS = "mps"
    CUDA = "cuda"


def backend_for(device: torch.device) -> MemoryBackend:

    if device.type == "cuda":
        return MemoryBackend.CUDA

    if device.type == "mps":
        return MemoryBackend.MPS

    return MemoryBackend.CPU_RSS


@dataclass(frozen=True)
class MemorySnapshot:
    """One reading. Fields that a backend cannot answer are None."""

    backend: MemoryBackend

    # Everything the OS holds resident for this process.
    process_rss_bytes: int | None = None

    # Live tensor bytes according to torch's allocator.
    allocated_bytes: int | None = None

    # What the allocator or driver has reserved, which exceeds the live bytes.
    reserved_bytes: int | None = None

    @property
    def primary_bytes(self) -> int:
        """The figure this backend's totals are built from.

        One value per snapshot, never a sum across backends.
        """

        if self.backend is MemoryBackend.CPU_RSS:
            return self.process_rss_bytes or 0

        return self.allocated_bytes or 0

    def as_dict(self) -> dict:
        return {
            "backend": self.backend.value,
            "process_rss_bytes": self.process_rss_bytes,
            "allocated_bytes": self.allocated_bytes,
            "reserved_bytes": self.reserved_bytes,
            "primary_bytes": self.primary_bytes,
        }


@dataclass(frozen=True)
class MemoryProfile:
    """Memory around one operation, on one backend."""

    backend: MemoryBackend
    methodology: str

    baseline: MemorySnapshot
    final: MemorySnapshot

    peak_bytes: int
    peak_reserved_bytes: int | None

    # True when the backend keeps its own high-water mark; False when the
    # peak was polled and is therefore a lower bound.
    peak_is_measured: bool

    sample_count: int
    sample_interval_seconds: float

    # Supplied by the caller from the quantization analysis, for comparison
    # against what the run actually cost.
    payload_bytes: int | None = None
    metadata_bytes: int | None = None

    @property
    def baseline_bytes(self) -> int:
        return self.baseline.primary_bytes

    @property
    def final_bytes(self) -> int:
        return self.final.primary_bytes

    @property
    def peak_increase_bytes(self) -> int:
        """Peak above where the run started. Never negative."""

        return max(0, self.peak_bytes - self.baseline_bytes)

    @property
    def retained_bytes(self) -> int:
        """What is still held after the run, above baseline."""

        return self.final_bytes - self.baseline_bytes

    @property
    def estimated_temporary_bytes(self) -> int | None:
        """Peak above baseline that the stored payload does not explain.

        Only defensible when the caller said what the payload costs, and only
        on an allocator-backed backend where the counters track tensors rather
        than the whole process. On CPU the figure would be swamped by
        interpreter and library noise, so it is not offered.
        """

        if self.payload_bytes is None:
            return None

        if self.backend is MemoryBackend.CPU_RSS:
            return None

        stored = self.payload_bytes + (self.metadata_bytes or 0)

        return max(0, self.peak_increase_bytes - stored)

    def as_dict(self) -> dict:
        return {
            "backend": self.backend.value,
            "methodology": self.methodology,
            "peak_is_measured": self.peak_is_measured,
            "sample_count": self.sample_count,
            "sample_interval_seconds": self.sample_interval_seconds,
            "baseline_bytes": self.baseline_bytes,
            "final_bytes": self.final_bytes,
            "peak_bytes": self.peak_bytes,
            "peak_reserved_bytes": self.peak_reserved_bytes,
            "peak_increase_bytes": self.peak_increase_bytes,
            "retained_bytes": self.retained_bytes,
            "payload_bytes": self.payload_bytes,
            "metadata_bytes": self.metadata_bytes,
            "estimated_temporary_bytes": self.estimated_temporary_bytes,
            "baseline": self.baseline.as_dict(),
            "final": self.final.as_dict(),
        }


class MemoryProfiler:
    """Reads memory counters around an operation, per backend."""

    def __init__(
        self,
        sample_interval_seconds: float = DEFAULT_SAMPLE_INTERVAL_SECONDS,
    ):

        if sample_interval_seconds <= 0:
            raise ValueError("sample_interval_seconds must be positive")

        self.sample_interval_seconds = sample_interval_seconds

    # ------------------------------------------------------------------
    # Snapshots
    # ------------------------------------------------------------------

    @staticmethod
    def snapshot(device: torch.device) -> MemorySnapshot:
        """Read every counter this backend offers, right now."""

        backend = backend_for(device)

        rss = (
            PROCESS.memory_info().rss if PROCESS is not None else None
        )

        if backend is MemoryBackend.CUDA:
            return MemorySnapshot(
                backend=backend,
                process_rss_bytes=rss,
                allocated_bytes=torch.cuda.memory_allocated(device),
                reserved_bytes=torch.cuda.memory_reserved(device),
            )

        if backend is MemoryBackend.MPS:
            return MemorySnapshot(
                backend=backend,
                process_rss_bytes=rss,
                allocated_bytes=torch.mps.current_allocated_memory(),
                reserved_bytes=torch.mps.driver_allocated_memory(),
            )

        return MemorySnapshot(backend=backend, process_rss_bytes=rss)

    @staticmethod
    def reset(device: torch.device) -> None:
        """Clear cached blocks and peak counters so a case starts clean."""

        backend = backend_for(device)

        if backend is MemoryBackend.CUDA:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        elif backend is MemoryBackend.MPS:
            torch.mps.empty_cache()

    @staticmethod
    def methodology_for(backend: MemoryBackend) -> str:

        if backend is MemoryBackend.CUDA:
            return (
                "torch.cuda max_memory_allocated/max_memory_reserved; "
                "exact high-water marks reset before the run"
            )

        if backend is MemoryBackend.MPS:
            return (
                "torch.mps current_allocated_memory/driver_allocated_memory; "
                "peak sampled by a polling thread, so a lower bound"
            )

        return (
            "psutil process RSS; peak sampled by a polling thread, so a "
            "lower bound, and it includes the interpreter and libraries"
        )

    # ------------------------------------------------------------------
    # Profiling
    # ------------------------------------------------------------------

    @torch.no_grad()
    def profile(
        self,
        operation,
        device: torch.device,
        payload_bytes: int | None = None,
        metadata_bytes: int | None = None,
        reset_first: bool = True,
    ) -> tuple[MemoryProfile, object]:
        """Run ``operation`` while watching memory.

        Returns (profile, result). The result is handed back rather than
        discarded so the caller controls when it is released, which is the
        difference between measuring a peak and measuring a leak.
        """

        if not callable(operation):
            raise TypeError("operation must be callable")

        backend = backend_for(device)

        if reset_first:
            self.reset(device)

        safe_synchronize(device)

        baseline = self.snapshot(device)

        if backend is MemoryBackend.CUDA:
            result, peak, peak_reserved, samples = self._profile_measured(
                operation, device
            )
        else:
            result, peak, peak_reserved, samples = self._profile_sampled(
                operation, device, baseline
            )

        safe_synchronize(device)

        final = self.snapshot(device)

        profile = MemoryProfile(
            backend=backend,
            methodology=self.methodology_for(backend),
            baseline=baseline,
            final=final,
            peak_bytes=peak,
            peak_reserved_bytes=peak_reserved,
            peak_is_measured=backend is MemoryBackend.CUDA,
            sample_count=samples,
            sample_interval_seconds=self.sample_interval_seconds,
            payload_bytes=payload_bytes,
            metadata_bytes=metadata_bytes,
        )

        return profile, result

    def _profile_measured(self, operation, device):
        """CUDA: the allocator already keeps the high-water marks."""

        torch.cuda.reset_peak_memory_stats(device)

        result = operation()

        safe_synchronize(device)

        return (
            result,
            torch.cuda.max_memory_allocated(device),
            torch.cuda.max_memory_reserved(device),
            0,
        )

    def _profile_sampled(self, operation, device, baseline):
        """CPU and MPS: poll, because neither exposes a peak counter."""

        state = {
            "peak": baseline.primary_bytes,
            "peak_reserved": baseline.reserved_bytes or 0,
            "samples": 0,
            "running": True,
        }

        def poll():
            while state["running"]:
                reading = self.snapshot(device)
                state["peak"] = max(state["peak"], reading.primary_bytes)
                state["peak_reserved"] = max(
                    state["peak_reserved"], reading.reserved_bytes or 0
                )
                state["samples"] += 1
                sleep(self.sample_interval_seconds)

        sampler = threading.Thread(target=poll, daemon=True)
        sampler.start()

        try:
            result = operation()
            safe_synchronize(device)

        finally:
            state["running"] = False
            sampler.join(timeout=1.0)

        # One reading after the operation, in case every poll landed before
        # the allocation it was meant to catch.
        reading = self.snapshot(device)
        state["peak"] = max(state["peak"], reading.primary_bytes)
        state["peak_reserved"] = max(
            state["peak_reserved"], reading.reserved_bytes or 0
        )

        reserved = (
            state["peak_reserved"]
            if baseline.reserved_bytes is not None
            else None
        )

        return result, state["peak"], reserved, state["samples"]

