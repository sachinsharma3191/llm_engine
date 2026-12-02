"""Phase 10 acceptance: metric contract, drivers, parity, gates, reports and the CLI.

Metric arithmetic is checked against a hand-computed fake-clock trace. The drivers
run against the offline tiny model, and the HTTP driver runs against a real server
process.
"""

import json
import subprocess
import sys

import pytest

from custom_lllm_infereence_engine.engine.memory import KVCacheManager, KVCacheSpec
from custom_lllm_infereence_engine.engine.scheduler import (
    AdmissionPolicy,
    ContinuousBatchingScheduler,
)
from custom_lllm_infereence_engine.engine.tokenizer import (
    TokenizerConfig,
    TokenizerManager,
)
from custom_lllm_infereence_engine.performance_toolkit.goodput import SLO as GoodputSLO
from custom_lllm_infereence_engine.performance_toolkit.goodput import compute_metrics
from custom_lllm_infereence_engine.harness.tiny import (
    build_tiny_model,
    write_byte_tokenizer,
)
from custom_lllm_infereence_engine.observability import EventLog, Registry
from custom_lllm_infereence_engine.performance_toolkit.benchmarking import (
    PROFILES,
    SLO,
    Arrival,
    HttpDriver,
    InProcessDriver,
    Limit,
    RequestRecord,
    Workload,
    compute,
    parity_gate,
    performance_gates,
    run_checks,
    summarize,
)
from custom_lllm_infereence_engine.performance_toolkit.benchmarking.metrics import (
    ESTIMATOR,
)
from custom_lllm_infereence_engine.reliability import ReliableService, ServiceConfig
from custom_lllm_infereence_engine.performance_toolkit.reports import (
    SCHEMA_VERSION,
    build_report,
    validate_report,
    write_report,
)
from tests.e2e.conftest import Backend


def trace() -> list[RequestRecord]:
    """Three requests on a fake clock: a clean one, a single-token one, and a timeout."""
    clean = RequestRecord(
        "clean",
        arrival=0.0,
        outcome="completed",
        prompt_tokens=3,
        token_times=[0.5, 0.7, 1.0],
        finish=1.0,
        queue_wait=0.1,
        prefill=0.2,
        decode=0.8,
    )
    single = RequestRecord(
        "single",
        arrival=1.0,
        outcome="completed",
        prompt_tokens=2,
        token_times=[1.4],
        finish=1.4,
    )
    timed_out = RequestRecord(
        "late",
        arrival=1.5,
        outcome="timeout",
        prompt_tokens=2,
        token_times=[1.6],
        finish=2.5,
    )
    return [clean, single, timed_out]


class TestMetricContract:

    def test_ttft_tpot_itl_and_e2e_match_the_hand_computed_trace(self):
        clean, single, _ = trace()
        assert clean.ttft() == pytest.approx(0.5)
        assert clean.tpot() == pytest.approx(0.25)  # (1.0 - 0.5) / 2
        assert clean.itl() == pytest.approx([0.2, 0.3])
        assert clean.e2e() == pytest.approx(1.0)
        assert single.tpot() is None and single.itl() == []  # unavailable, never zero
        assert single.ttft() == pytest.approx(0.4)

    def test_the_window_excludes_warmup_and_counts_offered_and_completed(self):
        metrics = compute(
            trace(), start=0.0, warmup_seconds=0.5, steady_seconds=2.0, slo=SLO()
        )
        assert metrics["window"]["offered"] == 2  # arrivals at 1.0 and 1.5
        assert metrics["window"]["excluded_warmup"] == 1
        assert (
            metrics["outcomes"]["completed"] == 1
            and metrics["outcomes"]["timeout"] == 1
        )
        assert metrics["throughput"]["completed_rps"] == pytest.approx(0.5)
        assert metrics["throughput"]["offered_rps"] == pytest.approx(1.0)
        assert metrics["throughput"]["generated_tokens_per_s"] == pytest.approx(
            0.5
        )  # 1 token over 2 s

    def test_goodput_applies_the_slo_and_reports_attainment(self):
        tight = compute(
            trace(),
            start=0.0,
            warmup_seconds=0.0,
            steady_seconds=10.0,
            slo=SLO(ttft_ms=400.0),
        )
        loose = compute(
            trace(),
            start=0.0,
            warmup_seconds=0.0,
            steady_seconds=10.0,
            slo=SLO(ttft_ms=600.0),
        )
        # The 400 ms limit is inclusive, so the single-token request (exactly 400 ms) still meets it.
        assert tight["goodput"]["goodput_rps"] == pytest.approx(0.1)
        assert loose["goodput"]["goodput_rps"] == pytest.approx(0.2)
        assert loose["goodput"]["slo_attainment"] == pytest.approx(2 / 3)

    def test_the_goodput_package_exposes_the_same_rule(self):
        assert GoodputSLO is SLO
        assert compute_metrics is compute

    def test_distributions_report_count_estimator_and_small_sample_flag(self):
        summary = summarize([0.001 * value for value in range(1, 101)])
        assert summary["count"] == 100 and summary["estimator"] == ESTIMATOR
        assert (summary["p50"], summary["p90"], summary["p95"], summary["p99"]) == (
            50.0,
            90.0,
            95.0,
            99.0,
        )
        assert summary["small_sample"] is False
        assert summarize([0.5])["small_sample"] is True
        empty = summarize([])
        assert empty["count"] == 0 and empty["p50"] is None

    def test_a_completed_zero_token_request_has_no_latency_samples(self):
        empty = RequestRecord("none", arrival=0.0, outcome="completed", finish=0.3)
        metrics = compute(
            [empty],
            start=0.0,
            warmup_seconds=0.0,
            steady_seconds=1.0,
            slo=SLO(ttft_ms=1),
        )
        assert metrics["latency_ms"]["ttft"]["count"] == 0
        assert metrics["goodput"]["goodput_rps"] == pytest.approx(
            1.0
        )  # nothing violated

    def test_invalid_record_outcomes_are_rejected(self):
        with pytest.raises(ValueError):
            RequestRecord("x", arrival=0.0, outcome="mystery")


class TestWorkloadAndArrivals:

    def test_open_loop_poisson_is_deterministic_for_a_seed(self):
        arrival = Arrival(mode="open", rate_rps=10.0, pattern="poisson", seed=3)
        assert arrival.offsets(5) == Arrival(
            mode="open", rate_rps=10.0, pattern="poisson", seed=3
        ).offsets(5)
        assert arrival.offsets(5) != Arrival(
            mode="open", rate_rps=10.0, pattern="poisson", seed=4
        ).offsets(5)

    def test_constant_open_loop_spacing_matches_the_rate(self):
        assert Arrival(mode="open", rate_rps=4.0).offsets(3) == pytest.approx(
            [0.0, 0.25, 0.5]
        )

    @pytest.mark.parametrize(
        "make",
        [
            lambda: Arrival(mode="closed", concurrency=0),
            lambda: Arrival(mode="open", rate_rps=0.0),
            lambda: Arrival(mode="burst"),
            lambda: Workload(name="empty", prompts=(), max_tokens=1),
            lambda: Workload(name="zero", prompts=("a",), max_tokens=0),
        ],
    )
    def test_invalid_specifications_are_rejected(self, make):
        with pytest.raises(ValueError):
            make()

    def test_the_fingerprint_changes_with_any_measured_input(self):
        base = Workload(name="w", prompts=("a", "b"), max_tokens=4)
        assert (
            base.fingerprint()
            == Workload(name="w", prompts=("a", "b"), max_tokens=4).fingerprint()
        )
        assert (
            base.fingerprint()
            != Workload(name="w", prompts=("a", "c"), max_tokens=4).fingerprint()
        )
        assert (
            base.fingerprint()
            != Workload(name="w", prompts=("a", "b"), max_tokens=5).fingerprint()
        )


class TestGates:

    def metrics(self, ttft_p95=100.0, tps=50.0):
        return {
            "latency_ms": {"ttft": {"p95": ttft_p95, "count": 40}},
            "throughput": {"generated_tokens_per_s": tps, "completed_rps": 1.0},
            "goodput": {"goodput_rps": 1.0},
        }

    def baseline(self, hardware=None, repeats=3, fingerprint="f1"):
        return {
            "hardware": hardware
            or {"device": "cpu", "torch": "2.15.0", "platform": "p"},
            "run": {"repeats": repeats},
            "workloads": [
                {"name": "w", "fingerprint": fingerprint, "metrics": self.metrics()}
            ],
        }

    LIMITS = (
        Limit(workload="w", metric="ttft.p95", max_relative=1.1),
        Limit(workload="w", metric="generated_tokens_per_s", min_relative=0.9),
    )
    HARDWARE = {"device": "cpu", "torch": "2.15.0", "platform": "p"}

    def test_no_baseline_is_inconclusive_not_a_pass(self):
        gates = performance_gates(
            current={"w": [self.metrics()] * 3},
            baseline=None,
            limits=self.LIMITS,
            hardware=self.HARDWARE,
            min_repeats=3,
        )
        assert gates[0]["status"] == "inconclusive"

    def test_different_hardware_is_inconclusive(self):
        other = {"device": "mps", "torch": "2.15.0", "platform": "p"}
        gates = performance_gates(
            current={"w": [self.metrics()] * 3},
            baseline=self.baseline(other),
            limits=self.LIMITS,
            hardware=self.HARDWARE,
            min_repeats=3,
        )
        assert gates[0]["status"] == "inconclusive" and "hardware" in gates[0]["detail"]

    def test_too_few_repeats_is_inconclusive(self):
        gates = performance_gates(
            current={"w": [self.metrics()]},
            baseline=self.baseline(),
            limits=self.LIMITS,
            hardware=self.HARDWARE,
            min_repeats=3,
        )
        assert all(gate["status"] == "inconclusive" for gate in gates)

    def test_within_limits_passes_and_a_regression_fails(self):
        good = performance_gates(
            current={"w": [self.metrics(ttft_p95=105.0, tps=48.0)] * 3},
            baseline=self.baseline(),
            limits=self.LIMITS,
            hardware=self.HARDWARE,
            min_repeats=3,
        )
        assert [gate["status"] for gate in good] == ["pass", "pass"]
        slow = performance_gates(
            current={"w": [self.metrics(ttft_p95=150.0)] * 3},
            baseline=self.baseline(),
            limits=self.LIMITS,
            hardware=self.HARDWARE,
            min_repeats=3,
        )
        assert slow[0]["status"] == "fail"

    def test_the_median_over_repeats_is_what_is_compared(self):
        runs = [
            self.metrics(ttft_p95=100.0),
            self.metrics(ttft_p95=500.0),
            self.metrics(ttft_p95=104.0),
        ]
        gates = performance_gates(
            current={"w": runs},
            baseline=self.baseline(),
            limits=self.LIMITS[:1],
            hardware=self.HARDWARE,
            min_repeats=3,
        )
        assert gates[0]["status"] == "pass"

    def test_missing_workload_in_the_baseline_is_inconclusive(self):
        baseline = self.baseline()
        baseline["workloads"] = []
        gates = performance_gates(
            current={"w": [self.metrics()] * 3},
            baseline=baseline,
            limits=self.LIMITS,
            hardware=self.HARDWARE,
            min_repeats=3,
        )
        assert all(gate["status"] == "inconclusive" for gate in gates)

    def test_parity_gate_fails_on_any_failure_and_is_inconclusive_when_empty(self):
        assert (
            parity_gate(
                [{"name": "a", "status": "pass"}, {"name": "b", "status": "fail"}]
            )["status"]
            == "fail"
        )
        assert parity_gate([])["status"] == "inconclusive"
        assert parity_gate([{"name": "a", "status": "pass"}])["status"] == "pass"


class TestReports:

    def minimal(self):
        return build_report(
            run={"profile": "smoke"},
            hardware={"device": "cpu"},
            workloads=[
                {
                    "name": "w",
                    "fingerprint": "abc",
                    "metrics": compute(
                        trace(),
                        start=0.0,
                        warmup_seconds=0.0,
                        steady_seconds=3.0,
                        slo=SLO(),
                    ),
                }
            ],
            parity=[{"name": "p", "status": "pass", "detail": "ok"}],
            gates=[],
        )

    def test_a_built_report_is_schema_valid_and_versioned(self):
        report = self.minimal()
        assert report["schema_version"] == SCHEMA_VERSION
        assert report["verdict"] == "pass"
        assert validate_report(report) == []

    def test_verdicts_follow_the_worst_status(self):
        report = build_report(
            run={},
            hardware={},
            workloads=[],
            parity=[{"name": "p", "status": "pass"}],
            gates=[{"name": "g", "status": "inconclusive"}],
        )
        assert report["verdict"] == "inconclusive"
        failing = build_report(
            run={},
            hardware={},
            workloads=[],
            parity=[{"name": "p", "status": "fail"}],
            gates=[{"name": "g", "status": "inconclusive"}],
        )
        assert failing["verdict"] == "fail"

    def test_validation_names_what_is_wrong(self):
        broken = self.minimal()
        del broken["gates"]
        broken["schema_version"] = "9.9"
        problems = validate_report(broken)
        assert "missing gates" in problems
        assert any("unsupported schema_version" in problem for problem in problems)

    def test_writing_an_invalid_report_is_refused(self, tmp_path):
        broken = self.minimal()
        broken["verdict"] = "maybe"
        with pytest.raises(ValueError):
            write_report(tmp_path, broken)

    def test_json_round_trips_and_the_summary_is_written(self, tmp_path):
        json_path, md_path = write_report(tmp_path / "out", self.minimal())
        assert json.loads(json_path.read_text())["schema_version"] == SCHEMA_VERSION
        assert "Verdict: PASS" in md_path.read_text()


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    tokenizer = TokenizerManager(
        TokenizerConfig(
            str(write_byte_tokenizer(tmp_path_factory.mktemp("bench_tok"))),
            local_files_only=True,
        )
    )
    model = build_tiny_model(seed=0).eval()
    return model, tokenizer


def service_for(model, tokenizer, *, max_waiting=64, deadline=None):
    spec = KVCacheSpec.from_model_config(
        model.config, compute_dtype=next(model.parameters()).dtype, block_size=4
    )
    kv = KVCacheManager(spec, 256, device="cpu", model_key="bench@v1")
    scheduler = ContinuousBatchingScheduler(
        model,
        tokenizer,
        kv,
        policy=AdmissionPolicy(max_active_sequences=4, max_waiting=max_waiting),
    )
    service = ReliableService(
        scheduler,
        clock=__import__("time").perf_counter,
        config=ServiceConfig(default_deadline_seconds=deadline),
        registry=Registry(),
        log=EventLog(),
    )
    service.start()
    return service


class TestDrivers:

    def test_in_process_closed_loop_completes_every_request_with_engine_timings(
        self, tiny
    ):
        model, tokenizer = tiny
        workload = Workload(
            name="closed",
            prompts=("hi there", "second one", "third"),
            max_tokens=3,
            arrival=Arrival(mode="closed", concurrency=2),
        )
        start, records = InProcessDriver(service_for(model, tokenizer), tokenizer).run(
            workload
        )
        assert len(records) == 3 and all(
            record.outcome == "completed" for record in records
        )
        assert all(record.generated_tokens == 3 for record in records)
        assert all(
            record.ttft() is not None and record.tpot() is not None
            for record in records
        )
        assert all(
            record.queue_wait is not None and record.prefill is not None
            for record in records
        )

    def test_overload_is_counted_as_overloaded_and_the_rest_complete(self, tiny):
        model, tokenizer = tiny
        workload = Workload(
            name="burst",
            prompts=tuple(f"req {i}" for i in range(6)),
            max_tokens=2,
            arrival=Arrival(mode="open", rate_rps=10_000.0),
        )
        _, records = InProcessDriver(
            service_for(model, tokenizer, max_waiting=2), tokenizer
        ).run(workload)
        outcomes = sorted(record.outcome for record in records)
        assert outcomes.count("overloaded") >= 1
        assert outcomes.count("completed") >= 1
        assert len(records) == 6

    def test_deadlines_are_reported_as_timeouts(self, tiny):
        model, tokenizer = tiny
        workload = Workload(
            name="slow",
            prompts=("a long request",),
            max_tokens=60,
            arrival=Arrival(mode="closed", concurrency=1),
        )
        _, records = InProcessDriver(
            service_for(model, tokenizer, deadline=1e-6), tokenizer
        ).run(workload)
        assert records[0].outcome == "timeout"

    def test_the_http_driver_measures_a_real_server_including_429s(self):
        server = Backend(ENGINE_MAX_CONCURRENT="1")
        try:
            server.wait_until("/health/ready", 200)
            workload = Workload(
                name="http",
                prompts=tuple(f"http {i}" for i in range(4)),
                max_tokens=24,
                arrival=Arrival(mode="closed", concurrency=4),
            )
            _, records = HttpDriver(server.base).run(workload)
        finally:
            server.stop()
        outcomes = [record.outcome for record in records]
        assert len(records) == 4
        assert "overloaded" in outcomes and "completed" in outcomes
        completed = [record for record in records if record.outcome == "completed"]
        assert all(record.ttft() is not None for record in completed)


class TestParityAndProfiles:

    def test_every_smoke_parity_check_passes_on_the_tiny_model(self, tiny):
        model, tokenizer = tiny
        checks = run_checks(model, tokenizer, ["alpha", "beta gamma"], max_new_tokens=4)
        assert {check["name"] for check in checks} == {
            "paged_vs_dense_greedy_ids",
            "batched_vs_dense_greedy_ids",
            "disaggregated_vs_dense_greedy_ids",
            "cached_vs_reference_logits",
            "speculative_vs_dense_greedy_ids",
        }
        assert all(check["status"] == "pass" for check in checks), checks

    def test_profiles_are_defined_and_the_release_profile_demands_evidence(self):
        assert set(PROFILES) == {"smoke", "release"}
        assert PROFILES["smoke"].requires_baseline is False
        assert (
            PROFILES["release"].requires_baseline is True
            and PROFILES["release"].min_repeats >= 3
        )


class TestCommandLine:

    def run_cli(self, *args):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "custom_lllm_infereence_engine.performance_toolkit.benchmarking",
                *args,
            ],
            capture_output=True,
            text=True,
            timeout=600,
            env={
                "PYTHONDONTWRITEBYTECODE": "1",
                "HF_HUB_OFFLINE": "1",
                "PATH": __import__("os").environ["PATH"],
            },
        )

    def test_smoke_profile_writes_a_valid_report_and_exits_zero(self, tmp_path):
        result = self.run_cli(
            "--profile", "smoke", "--device", "cpu", "--output", str(tmp_path / "smoke")
        )
        assert result.returncode == 0, result.stderr[-2000:]
        report = json.loads((tmp_path / "smoke" / "results.json").read_text())
        assert validate_report(report) == [] and report["verdict"] == "pass"
        assert (tmp_path / "smoke" / "summary.md").exists()

    def test_release_profile_without_a_baseline_is_inconclusive_and_exits_three(
        self, tmp_path
    ):
        result = self.run_cli(
            "--profile",
            "release",
            "--output",
            str(tmp_path / "release"),
            "--repeats",
            "3",
        )
        assert result.returncode == 3, result.stderr[-2000:]
        report = json.loads((tmp_path / "release" / "results.json").read_text())
        assert report["verdict"] == "inconclusive"
        assert any(gate["status"] == "inconclusive" for gate in report["gates"])

    def test_bad_arguments_exit_with_usage_error(self, tmp_path):
        result = self.run_cli(
            "--profile", "smoke", "--repeats", "0", "--output", str(tmp_path / "x")
        )
        assert result.returncode == 2
