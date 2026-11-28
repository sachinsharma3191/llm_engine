"""Latency profiling for any callable, on any backend.

Deliberately generic: it times a zero-argument callable and knows nothing
about quantization, so the same profiler can later measure model loading,
tokenization, prefill, decode, sampling or collective communication. What is
being timed, and what is excluded from the timed region, is the caller's
choice — a model download or a lazy import inside the callable would be
measured like anything else.

Percentile methodology
----------------------
Nearest-rank on the sorted samples, with no interpolation:

    index = ceil(percentile / 100 * n) - 1, clamped to [0, n - 1]

Every reported percentile is therefore a latency that was actually observed,
which is what you want when reasoning about a tail. Interpolating between two
samples would invent a measurement that never happened. With fewer samples
than the percentile can resolve — 10 iterations cannot distinguish P95 from
P99 — the same sample is returned for both, and ``iterations`` is reported so
that is visible rather than implied.

Bandwidth
---------
``effective_bandwidth_bytes_per_second`` is payload bytes divided by elapsed
time: how fast this operation moved the bytes the caller said it touched. It
is **not** a measurement of physical memory bandwidth, and it should not be
compared against a device's specified figure — it ignores cache traffic,
intermediate allocations and anything the kernel does beyond the payload.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from math import ceil
from statistics import fmean, median, stdev
from time import perf_counter

import torch

from custom_lllm_infereence_engine.engine.model.device import DeviceManager

DEFAULT_WARMUP_ITERATIONS = 3
DEFAULT_MEASURED_ITERATIONS = 10

MILLISECONDS_PER_SECOND = 1000.0

REPORTED_PERCENTILES = (50, 90, 95, 99)


def percentile(samples: list[float], rank: float) -> float:
    """Nearest-rank percentile of an unsorted sample list.

    See the module docstring for why there is no interpolation.
    """

    if not samples:
        raise ValueError("Cannot take a percentile of no samples")

    if not 0 < rank <= 100:
        raise ValueError(f"Percentile must be in (0, 100], got {rank}")

    ordered = sorted(samples)

    index = ceil(rank / 100 * len(ordered)) - 1

    return ordered[max(0, min(index, len(ordered) - 1))]


@dataclass(frozen=True)
class LatencyStatistics:
    """Timing for one operation, in milliseconds unless stated otherwise."""

    operation: str
    device: str

    iterations: int
    warmup_iterations: int

    # The very first call, before any warmup: includes lazy allocation, kernel
    # compilation and cache population that steady state never pays again.
    cold_start_ms: float

    minimum_ms: float
    maximum_ms: float
    mean_ms: float
    median_ms: float
    standard_deviation_ms: float

    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float

    total_ms: float

    # What the operation processed, when the caller said.
    items: int | None = None
    payload_bytes: int | None = None

    samples_ms: tuple[float, ...] = field(default_factory=tuple)

    # ------------------------------------------------------------------
    # Derived
    # ------------------------------------------------------------------

    @property
    def items_per_second(self) -> float | None:
        """Weights per second at the median latency, or None if unstated."""

        if self.items is None or self.median_ms <= 0:
            return None

        return self.items / (self.median_ms / MILLISECONDS_PER_SECOND)

    @property
    def effective_bandwidth_bytes_per_second(self) -> float | None:
        """Payload bytes moved per second. Not physical memory bandwidth."""

        if self.payload_bytes is None or self.median_ms <= 0:
            return None

        return self.payload_bytes / (
            self.median_ms / MILLISECONDS_PER_SECOND
        )

    @property
    def cold_start_overhead_ms(self) -> float:
        """How much more the first call cost than steady state."""

        return self.cold_start_ms - self.median_ms

    @property
    def is_steady(self) -> bool:
        """Whether the spread is small enough to read the median as typical."""

        if self.median_ms <= 0:
            return True

        return self.standard_deviation_ms / self.median_ms < 0.25

    def as_dict(self) -> dict:
        """Flat mapping for JSON and CSV reporting."""

        return {
            "operation": self.operation,
            "device": self.device,
            "iterations": self.iterations,
            "warmup_iterations": self.warmup_iterations,
            "cold_start_ms": self.cold_start_ms,
            "cold_start_overhead_ms": self.cold_start_overhead_ms,
            "minimum_ms": self.minimum_ms,
            "maximum_ms": self.maximum_ms,
            "mean_ms": self.mean_ms,
            "median_ms": self.median_ms,
            "standard_deviation_ms": self.standard_deviation_ms,
            "p50_ms": self.p50_ms,
            "p90_ms": self.p90_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "total_ms": self.total_ms,
            "items": self.items,
            "payload_bytes": self.payload_bytes,
            "items_per_second": self.items_per_second,
            "effective_bandwidth_bytes_per_second": (
                self.effective_bandwidth_bytes_per_second
            ),
            "is_steady": self.is_steady,
        }


class LatencyProfiler:
    """Times callables with warmup, repeats and device synchronization."""

    def __init__(
        self,
        warmup_iterations: int = DEFAULT_WARMUP_ITERATIONS,
        iterations: int = DEFAULT_MEASURED_ITERATIONS,
    ):

        if warmup_iterations < 0:
            raise ValueError("warmup_iterations cannot be negative")

        if iterations < 1:
            raise ValueError("iterations must be at least 1")

        self.warmup_iterations = warmup_iterations
        self.iterations = iterations

    # ------------------------------------------------------------------
    # Synchronization
    # ------------------------------------------------------------------

    @staticmethod
    def synchronize(device: torch.device) -> None:
        """Wait for the device, reusing the engine's own synchronization.

        A device the DeviceManager does not handle needs no wait here: CPU
        work is already complete when the call returns.
        """

        try:
            DeviceManager.synchronize(device)

        except ValueError:
            # DeviceManager rejects devices it has no policy for; nothing to
            # wait on for those, and a profiler should not fail over it.
            return

    # ------------------------------------------------------------------
    # Profiling
    # ------------------------------------------------------------------

    @torch.no_grad()
    def profile(
        self,
        operation: Callable[[], object],
        name: str,
        device: torch.device,
        items: int | None = None,
        payload_bytes: int | None = None,
    ) -> LatencyStatistics:
        """Time ``operation`` and summarize it.

        The first call is timed separately as cold start, then
        ``warmup_iterations`` calls are discarded, then ``iterations`` calls
        are measured. Each result is released immediately so a long run does
        not accumulate tensors.
        """

        if not callable(operation):
            raise TypeError("operation must be callable")

        # Cold start: measured before anything has warmed up.
        self.synchronize(device)

        cold_start = perf_counter()
        result = operation()
        self.synchronize(device)
        cold_start_ms = (perf_counter() - cold_start) * MILLISECONDS_PER_SECOND

        del result

        for _ in range(self.warmup_iterations):
            result = operation()
            self.synchronize(device)
            del result

        samples: list[float] = []

        for _ in range(self.iterations):

            # Synchronize before starting the clock so queued work from the
            # previous iteration is not charged to this one.
            self.synchronize(device)

            start = perf_counter()

            result = operation()

            self.synchronize(device)

            samples.append(
                (perf_counter() - start) * MILLISECONDS_PER_SECOND
            )

            del result

        return self._summarize(
            samples=samples,
            name=name,
            device=device,
            cold_start_ms=cold_start_ms,
            items=items,
            payload_bytes=payload_bytes,
        )

    def _summarize(
        self,
        samples: list[float],
        name: str,
        device: torch.device,
        cold_start_ms: float,
        items: int | None,
        payload_bytes: int | None,
    ) -> LatencyStatistics:

        return LatencyStatistics(
            operation=name,
            device=str(device),
            iterations=len(samples),
            warmup_iterations=self.warmup_iterations,
            cold_start_ms=cold_start_ms,
            minimum_ms=min(samples),
            maximum_ms=max(samples),
            mean_ms=fmean(samples),
            median_ms=median(samples),
            # stdev needs two points; a single sample has no spread.
            standard_deviation_ms=(
                stdev(samples) if len(samples) > 1 else 0.0
            ),
            p50_ms=percentile(samples, 50),
            p90_ms=percentile(samples, 90),
            p95_ms=percentile(samples, 95),
            p99_ms=percentile(samples, 99),
            total_ms=sum(samples),
            items=items,
            payload_bytes=payload_bytes,
            samples_ms=tuple(samples),
        )

    # ------------------------------------------------------------------
    # Quantization convenience
    # ------------------------------------------------------------------

    def profile_quantization(
        self,
        quantizer,
        weights: torch.Tensor,
    ) -> tuple[LatencyStatistics, LatencyStatistics]:
        """Time quantize and dequantize independently.

        Returns (quantization, dequantization). The payload is encoded once
        outside both timed regions so the dequantization measurement does not
        include encoding.
        """

        device = weights.device

        quantization = self.profile(
            lambda: quantizer.quantize(weights),
            name="quantize",
            device=device,
            items=weights.numel(),
            payload_bytes=weights.numel() * weights.element_size(),
        )

        quantized = quantizer.quantize(weights)

        dequantization = self.profile(
            lambda: quantizer.dequantize(quantized),
            name="dequantize",
            device=device,
            items=quantized.num_parameters,
            payload_bytes=quantized.data_memory_bytes,
        )

        return quantization, dequantization


def seed_everything(seed: int = 42) -> torch.Generator:
    """Deterministic inputs for a benchmark run.

    Returns a CPU generator for explicit use; the global seed is set too so
    anything that does not take a generator is reproducible as well.
    """

    torch.manual_seed(seed)

    generator = torch.Generator()
    generator.manual_seed(seed)

    return generator
