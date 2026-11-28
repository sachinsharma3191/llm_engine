"""Coverage for the backend-aware memory profiler."""

import pytest
import torch

from custom_lllm_infereence_engine.performance_toolkit.instrumentation.memory import (
    BYTES_PER_MIB,
    MemoryBackend,
    MemoryProfile,
    MemoryProfiler,
    MemorySnapshot,
    backend_for,
    safe_synchronize,
)

CPU = torch.device("cpu")

DEVICES = [CPU]

if torch.backends.mps.is_available():
    DEVICES.append(torch.device("mps"))

if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))

DEVICE_IDS = [device.type for device in DEVICES]


class TestBackendSelection:

    @pytest.mark.parametrize(
        "device_type, expected",
        [
            ("cpu", MemoryBackend.CPU_RSS),
            ("mps", MemoryBackend.MPS),
            ("cuda", MemoryBackend.CUDA),
            ("meta", MemoryBackend.CPU_RSS),
        ],
    )
    def test_each_device_picks_its_counters(self, device_type, expected):
        assert backend_for(torch.device(device_type)) is expected

    def test_the_backend_is_a_string_enum(self):
        assert MemoryBackend.CPU_RSS == "cpu_rss"

    def test_safe_synchronize_tolerates_an_unknown_device(self):
        safe_synchronize(torch.device("meta"))


class TestSnapshots:

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_a_snapshot_reads_what_the_backend_offers(self, device):
        snapshot = MemoryProfiler.snapshot(device)

        assert snapshot.backend is backend_for(device)
        assert snapshot.process_rss_bytes > 0

        if device.type == "cpu":
            assert snapshot.allocated_bytes is None
        else:
            assert snapshot.allocated_bytes is not None
            assert snapshot.reserved_bytes is not None

    def test_the_primary_figure_is_rss_on_cpu(self):
        snapshot = MemoryProfiler.snapshot(CPU)
        assert snapshot.primary_bytes == snapshot.process_rss_bytes

    def test_the_primary_figure_is_allocated_on_a_device(self):
        if not DEVICES[1:]:
            pytest.skip("needs an accelerator")

        snapshot = MemoryProfiler.snapshot(DEVICES[1])
        assert snapshot.primary_bytes == snapshot.allocated_bytes

    def test_a_missing_counter_reads_as_zero_not_an_error(self):
        snapshot = MemorySnapshot(backend=MemoryBackend.MPS)
        assert snapshot.primary_bytes == 0

    def test_as_dict_names_the_backend(self):
        row = MemoryProfiler.snapshot(CPU).as_dict()
        assert row["backend"] == "cpu_rss"
        assert "primary_bytes" in row

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_reset_is_safe_on_every_backend(self, device):
        MemoryProfiler.reset(device)

    def test_the_methodology_is_described_per_backend(self):
        for backend in MemoryBackend:
            text = MemoryProfiler.methodology_for(backend)
            assert len(text) > 20

    def test_the_sampled_backends_say_they_are_a_lower_bound(self):
        for backend in (MemoryBackend.CPU_RSS, MemoryBackend.MPS):
            assert "lower bound" in MemoryProfiler.methodology_for(backend)

    def test_the_cuda_methodology_says_it_is_exact(self):
        assert "exact" in MemoryProfiler.methodology_for(MemoryBackend.CUDA)


class TestProfiling:

    def test_a_non_callable_operation_is_refused(self):
        with pytest.raises(TypeError, match="must be callable"):
            MemoryProfiler().profile(42, CPU)

    @pytest.mark.parametrize("interval", [0, -0.1])
    def test_a_non_positive_interval_is_refused(self, interval):
        with pytest.raises(ValueError, match="must be positive"):
            MemoryProfiler(sample_interval_seconds=interval)

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_the_result_is_handed_back_not_discarded(self, device):
        """The caller decides when to release it, which is the difference
        between measuring a peak and measuring a leak."""
        profiler = MemoryProfiler()

        profile, result = profiler.profile(
            lambda: torch.zeros(1024, device=device), device
        )

        assert isinstance(result, torch.Tensor)
        assert result.numel() == 1024
        assert isinstance(profile, MemoryProfile)

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_the_profile_records_its_backend_and_methodology(self, device):
        profile, _result = MemoryProfiler().profile(lambda: None, device)

        assert profile.backend is backend_for(device)
        assert profile.methodology

    def test_cpu_and_mps_peaks_are_sampled_not_measured(self):
        for device in DEVICES:
            if device.type == "cuda":
                continue
            profile, _result = MemoryProfiler().profile(lambda: None, device)
            assert profile.peak_is_measured is False

    @pytest.mark.skipif(
        not torch.cuda.is_available(), reason="needs CUDA peak counters"
    )
    def test_cuda_peaks_are_measured(self):
        device = torch.device("cuda")
        profile, _result = MemoryProfiler().profile(lambda: None, device)
        assert profile.peak_is_measured is True
        assert profile.sample_count == 0

    def test_the_sampler_takes_readings_on_a_sampled_backend(self):
        from time import sleep

        profiler = MemoryProfiler(sample_interval_seconds=0.001)

        profile, _result = profiler.profile(lambda: sleep(0.05), CPU)

        assert profile.sample_count > 1
        assert profile.sample_interval_seconds == 0.001

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_an_allocation_raises_the_peak_above_the_baseline(self, device):
        if device.type == "cpu":
            pytest.skip("RSS cannot resolve a small tensor against the process")

        profiler = MemoryProfiler()

        profile, result = profiler.profile(
            lambda: torch.zeros(1024 * 1024, device=device), device
        )

        assert profile.peak_increase_bytes >= 4 * 1024 * 1024 * 0.9
        del result

    def test_the_peak_increase_is_never_negative(self):
        profiler = MemoryProfiler()
        profile, _result = profiler.profile(lambda: None, CPU)
        assert profile.peak_increase_bytes >= 0

    def test_an_error_in_the_operation_stops_the_sampler(self):
        """The polling thread must not outlive a failed operation."""
        import threading

        before = threading.active_count()

        with pytest.raises(RuntimeError, match="boom"):
            MemoryProfiler().profile(
                lambda: (_ for _ in ()).throw(RuntimeError("boom")), CPU
            )

        assert threading.active_count() <= before

    def test_reset_can_be_skipped(self):
        profile, _result = MemoryProfiler().profile(
            lambda: None, CPU, reset_first=False
        )
        assert profile.backend is MemoryBackend.CPU_RSS


class TestDerivedFigures:

    def snapshot(self, backend, primary, reserved=None):
        if backend is MemoryBackend.CPU_RSS:
            return MemorySnapshot(backend=backend, process_rss_bytes=primary)
        return MemorySnapshot(
            backend=backend,
            process_rss_bytes=1_000_000,
            allocated_bytes=primary,
            reserved_bytes=reserved,
        )

    def profile(self, backend, baseline, final, peak, payload=None, metadata=None):
        return MemoryProfile(
            backend=backend,
            methodology="test",
            baseline=self.snapshot(backend, baseline, 0),
            final=self.snapshot(backend, final, 0),
            peak_bytes=peak,
            peak_reserved_bytes=None,
            peak_is_measured=backend is MemoryBackend.CUDA,
            sample_count=5,
            sample_interval_seconds=0.001,
            payload_bytes=payload,
            metadata_bytes=metadata,
        )

    def test_peak_increase_is_above_baseline(self):
        profile = self.profile(MemoryBackend.MPS, 100, 150, 500)
        assert profile.peak_increase_bytes == 400

    def test_retained_memory_is_what_survives(self):
        profile = self.profile(MemoryBackend.MPS, 100, 150, 500)
        assert profile.retained_bytes == 50

    def test_retained_memory_can_be_negative_after_a_release(self):
        profile = self.profile(MemoryBackend.MPS, 200, 150, 500)
        assert profile.retained_bytes == -50

    def test_a_peak_below_baseline_does_not_go_negative(self):
        profile = self.profile(MemoryBackend.MPS, 500, 400, 450)
        assert profile.peak_increase_bytes == 0

    def test_temporary_memory_is_the_unexplained_remainder(self):
        profile = self.profile(
            MemoryBackend.MPS, 0, 100, 1000, payload=400, metadata=100
        )
        assert profile.estimated_temporary_bytes == 500

    def test_temporary_memory_needs_a_stated_payload(self):
        profile = self.profile(MemoryBackend.MPS, 0, 100, 1000)
        assert profile.estimated_temporary_bytes is None

    def test_temporary_memory_is_not_offered_on_cpu(self):
        """Process RSS is swamped by interpreter and library noise, so the
        remainder would not be attributable to the operation."""
        profile = self.profile(
            MemoryBackend.CPU_RSS, 0, 100, 1000, payload=400, metadata=100
        )
        assert profile.estimated_temporary_bytes is None

    def test_temporary_memory_never_goes_negative(self):
        profile = self.profile(
            MemoryBackend.MPS, 0, 100, 300, payload=400, metadata=100
        )
        assert profile.estimated_temporary_bytes == 0

    def test_as_dict_carries_both_snapshots(self):
        row = self.profile(MemoryBackend.MPS, 100, 150, 500).as_dict()
        assert row["baseline"]["backend"] == "mps"
        assert row["final"]["backend"] == "mps"
        assert row["peak_increase_bytes"] == 400

    def test_the_profile_is_immutable(self):
        profile = self.profile(MemoryBackend.MPS, 100, 150, 500)
        with pytest.raises(Exception):
            profile.peak_bytes = 0


class TestBackendsAreNotSummed:

    def test_a_profile_reports_one_backend_only(self):
        """CPU RSS on unified memory already contains the MPS pages, so the
        two must never be added. Each profile names one backend."""
        if not torch.backends.mps.is_available():
            pytest.skip("needs MPS")

        mps = torch.device("mps")

        profile, _result = MemoryProfiler().profile(
            lambda: torch.zeros(1024, device=mps), mps
        )

        assert profile.backend is MemoryBackend.MPS
        # RSS is present as context, but the totals come from the allocator.
        assert profile.baseline.process_rss_bytes is not None
        assert profile.baseline_bytes == profile.baseline.allocated_bytes
        assert profile.baseline_bytes != profile.baseline.process_rss_bytes

    def test_the_mib_constant(self):
        assert BYTES_PER_MIB == 1024 * 1024
