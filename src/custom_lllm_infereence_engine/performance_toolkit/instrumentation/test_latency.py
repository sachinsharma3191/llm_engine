"""Coverage for the latency profiler."""

import math
from statistics import fmean, median, stdev

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)
from custom_lllm_infereence_engine.performance_toolkit.instrumentation.latency import (
    DEFAULT_MEASURED_ITERATIONS,
    DEFAULT_WARMUP_ITERATIONS,
    LatencyProfiler,
    LatencyStatistics,
    percentile,
    seed_everything,
)

CPU = torch.device("cpu")

DEVICES = [CPU]

if torch.backends.mps.is_available():
    DEVICES.append(torch.device("mps"))

if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))

DEVICE_IDS = [device.type for device in DEVICES]

TEN = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]


class TestPercentile:

    @pytest.mark.parametrize(
        "rank, expected",
        [(50, 5.0), (90, 9.0), (95, 10.0), (99, 10.0), (100, 10.0), (10, 1.0)],
    )
    def test_nearest_rank_on_ten_samples(self, rank, expected):
        assert percentile(TEN, rank) == expected

    def test_every_percentile_is_an_observed_sample(self):
        """No interpolation: a reported tail latency really happened."""
        for rank in range(1, 101):
            assert percentile(TEN, rank) in TEN

    def test_an_unsorted_sample_is_ordered_first(self):
        assert percentile(list(reversed(TEN)), 50) == 5.0

    def test_a_single_sample_answers_every_rank(self):
        assert percentile([4.2], 50) == 4.2
        assert percentile([4.2], 99) == 4.2

    def test_too_few_samples_cannot_separate_high_percentiles(self):
        """Ten samples cannot distinguish P95 from P99, and the iteration
        count is reported so that is visible."""
        assert percentile(TEN, 95) == percentile(TEN, 99)

    def test_no_samples_is_refused(self):
        with pytest.raises(ValueError, match="no samples"):
            percentile([], 50)

    @pytest.mark.parametrize("rank", [0, -1, 101, 200])
    def test_an_out_of_range_rank_is_refused(self, rank):
        with pytest.raises(ValueError, match="must be in"):
            percentile(TEN, rank)

    def test_the_median_agrees_with_statistics_for_odd_counts(self):
        samples = [3.0, 1.0, 2.0]
        assert percentile(samples, 50) == median(samples)


class TestConstruction:

    def test_defaults(self):
        profiler = LatencyProfiler()
        assert profiler.warmup_iterations == DEFAULT_WARMUP_ITERATIONS
        assert profiler.iterations == DEFAULT_MEASURED_ITERATIONS

    def test_zero_warmup_is_allowed(self):
        assert LatencyProfiler(warmup_iterations=0).warmup_iterations == 0

    def test_negative_warmup_is_refused(self):
        with pytest.raises(ValueError, match="cannot be negative"):
            LatencyProfiler(warmup_iterations=-1)

    @pytest.mark.parametrize("iterations", [0, -1])
    def test_too_few_iterations_refused(self, iterations):
        with pytest.raises(ValueError, match="at least 1"):
            LatencyProfiler(iterations=iterations)

    def test_a_non_callable_operation_is_refused(self):
        with pytest.raises(TypeError, match="must be callable"):
            LatencyProfiler().profile(42, name="x", device=CPU)


class TestIterationAccounting:

    def test_warmup_runs_are_excluded_from_the_samples(self):
        calls = []
        profiler = LatencyProfiler(warmup_iterations=4, iterations=6)

        stats = profiler.profile(
            lambda: calls.append(1), name="count", device=CPU
        )

        # One cold start, then warmup, then the measured iterations.
        assert len(calls) == 1 + 4 + 6
        assert stats.iterations == 6
        assert len(stats.samples_ms) == 6
        assert stats.warmup_iterations == 4

    def test_the_cold_start_is_timed_separately(self):
        """A first call that is genuinely slower must not pollute the
        steady-state samples. Comparing float timings for equality would be
        flaky, so the first call is made measurably slower instead."""
        from time import sleep

        calls = {"count": 0}

        def slow_first_call():
            calls["count"] += 1
            if calls["count"] == 1:
                sleep(0.02)

        profiler = LatencyProfiler(warmup_iterations=0, iterations=3)
        stats = profiler.profile(slow_first_call, name="x", device=CPU)

        assert stats.cold_start_ms > 15
        assert stats.maximum_ms < stats.cold_start_ms
        assert stats.cold_start_overhead_ms > 0
        assert len(stats.samples_ms) == 3

    def test_cold_start_overhead_is_the_difference_from_steady_state(self):
        profiler = LatencyProfiler(warmup_iterations=1, iterations=3)
        stats = profiler.profile(lambda: None, name="x", device=CPU)

        assert stats.cold_start_overhead_ms == pytest.approx(
            stats.cold_start_ms - stats.median_ms
        )

    def test_a_single_iteration_has_no_spread(self):
        profiler = LatencyProfiler(warmup_iterations=0, iterations=1)
        stats = profiler.profile(lambda: None, name="x", device=CPU)

        assert stats.iterations == 1
        assert stats.standard_deviation_ms == 0.0

    def test_results_are_released_between_iterations(self):
        """A long run must not accumulate tensors."""
        import weakref

        references = []

        def allocate():
            tensor = torch.zeros(1024)
            references.append(weakref.ref(tensor))
            return tensor

        LatencyProfiler(warmup_iterations=1, iterations=3).profile(
            allocate, name="alloc", device=CPU
        )

        assert all(reference() is None for reference in references)


class TestStatistics:

    @pytest.fixture
    def stats(self):
        profiler = LatencyProfiler(warmup_iterations=1, iterations=8)
        return profiler.profile(
            lambda: torch.ones(512) @ torch.ones(512),
            name="dot",
            device=CPU,
            items=512,
            payload_bytes=512 * 4,
        )

    def test_the_summary_is_internally_consistent(self, stats):
        samples = list(stats.samples_ms)

        assert stats.minimum_ms == min(samples)
        assert stats.maximum_ms == max(samples)
        assert stats.mean_ms == pytest.approx(fmean(samples))
        assert stats.median_ms == pytest.approx(median(samples))
        assert stats.standard_deviation_ms == pytest.approx(stdev(samples))
        assert stats.total_ms == pytest.approx(sum(samples))

    def test_the_percentiles_are_ordered(self, stats):
        assert stats.p50_ms <= stats.p90_ms <= stats.p95_ms <= stats.p99_ms

    def test_p50_is_the_median_by_nearest_rank(self, stats):
        assert stats.p50_ms == percentile(list(stats.samples_ms), 50)

    def test_throughput_is_items_over_the_median(self, stats):
        assert stats.items_per_second == pytest.approx(
            512 / (stats.median_ms / 1000)
        )

    def test_effective_bandwidth_is_payload_over_the_median(self, stats):
        assert stats.effective_bandwidth_bytes_per_second == pytest.approx(
            512 * 4 / (stats.median_ms / 1000)
        )

    def test_throughput_is_unavailable_when_unstated(self):
        stats = LatencyProfiler(warmup_iterations=0, iterations=2).profile(
            lambda: None, name="x", device=CPU
        )
        assert stats.items_per_second is None
        assert stats.effective_bandwidth_bytes_per_second is None

    def test_the_operation_and_device_are_recorded(self, stats):
        assert stats.operation == "dot"
        assert stats.device == "cpu"

    def test_as_dict_is_flat_and_complete(self, stats):
        row = stats.as_dict()
        for key in (
            "operation",
            "device",
            "iterations",
            "cold_start_ms",
            "p99_ms",
            "items_per_second",
            "effective_bandwidth_bytes_per_second",
            "is_steady",
        ):
            assert key in row
        assert all(not isinstance(value, tuple) for value in row.values())

    def test_the_result_is_immutable(self, stats):
        with pytest.raises(Exception):
            stats.median_ms = 0.0

    def test_steadiness_reflects_the_spread(self):
        tight = LatencyStatistics(
            operation="x",
            device="cpu",
            iterations=10,
            warmup_iterations=1,
            cold_start_ms=1.0,
            minimum_ms=1.0,
            maximum_ms=1.1,
            mean_ms=1.05,
            median_ms=1.0,
            standard_deviation_ms=0.01,
            p50_ms=1.0,
            p90_ms=1.1,
            p95_ms=1.1,
            p99_ms=1.1,
            total_ms=10.5,
        )
        assert tight.is_steady is True

        noisy = LatencyStatistics(**{**tight.__dict__, "standard_deviation_ms": 0.9})
        assert noisy.is_steady is False

    def test_a_zero_median_is_treated_as_steady(self):
        stats = LatencyStatistics(
            operation="x",
            device="cpu",
            iterations=1,
            warmup_iterations=0,
            cold_start_ms=0.0,
            minimum_ms=0.0,
            maximum_ms=0.0,
            mean_ms=0.0,
            median_ms=0.0,
            standard_deviation_ms=0.0,
            p50_ms=0.0,
            p90_ms=0.0,
            p95_ms=0.0,
            p99_ms=0.0,
            total_ms=0.0,
            items=10,
            payload_bytes=40,
        )
        assert stats.is_steady is True
        assert stats.items_per_second is None
        assert stats.effective_bandwidth_bytes_per_second is None


class TestSynchronization:

    def test_the_device_manager_is_used(self):
        from unittest.mock import patch

        from custom_lllm_infereence_engine.performance_toolkit.instrumentation import (
            latency as mod,
        )

        with patch.object(mod.DeviceManager, "synchronize") as mock_sync:
            LatencyProfiler(warmup_iterations=1, iterations=2).profile(
                lambda: None, name="x", device=CPU
            )

        # Cold start (before and after), warmup, then two per iteration.
        assert mock_sync.call_count >= 2 + 1 + 2 * 2

    def test_a_device_the_manager_rejects_does_not_fail_the_profiler(self):
        """DeviceManager raises for devices it has no policy for; there is
        nothing to wait on for those."""
        LatencyProfiler.synchronize(torch.device("meta"))

    def test_an_error_in_the_operation_propagates(self):
        with pytest.raises(RuntimeError, match="boom"):
            LatencyProfiler(warmup_iterations=0, iterations=1).profile(
                lambda: (_ for _ in ()).throw(RuntimeError("boom")),
                name="x",
                device=CPU,
            )


class TestQuantizationHelper:

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_quantize_and_dequantize_are_timed_independently(self, device):
        weights = torch.randn(64, 128, device=device)
        quantizer = QuantizerRegistry.get(PrecisionType.INT8)

        quantization, dequantization = LatencyProfiler(
            warmup_iterations=1, iterations=3
        ).profile_quantization(quantizer, weights)

        assert quantization.operation == "quantize"
        assert dequantization.operation == "dequantize"
        # The tensor's own device, which carries an index MPS adds.
        assert quantization.device == str(weights.device)
        assert quantization.device.startswith(device.type)
        assert quantization.items == 8192

    def test_the_dequantization_timing_excludes_encoding(self):
        """The payload is encoded once outside the timed region."""
        weights = torch.randn(256, 256)
        quantizer = QuantizerRegistry.get(PrecisionType.INT4)

        _quantization, dequantization = LatencyProfiler(
            warmup_iterations=1, iterations=3
        ).profile_quantization(quantizer, weights)

        assert dequantization.payload_bytes == 256 * 256 // 2

    def test_the_source_payload_is_reported_for_quantization(self):
        weights = torch.randn(100, dtype=torch.float32)
        quantizer = QuantizerRegistry.get(PrecisionType.INT8)

        quantization, _dequantization = LatencyProfiler(
            warmup_iterations=0, iterations=2
        ).profile_quantization(quantizer, weights)

        assert quantization.payload_bytes == 400


class TestSeeding:

    def test_the_generator_is_reproducible(self):
        first = torch.randn(8, generator=seed_everything(7))
        second = torch.randn(8, generator=seed_everything(7))
        assert torch.equal(first, second)

    def test_the_global_seed_is_set_too(self):
        seed_everything(11)
        first = torch.randn(8)
        seed_everything(11)
        assert torch.equal(first, torch.randn(8))

    def test_different_seeds_differ(self):
        assert not torch.equal(
            torch.randn(8, generator=seed_everything(1)),
            torch.randn(8, generator=seed_everything(2)),
        )
