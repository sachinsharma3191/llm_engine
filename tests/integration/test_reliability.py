"""Phase 6 acceptance: deadlines, saturation, drain, restart, retries, health and metrics.

Everything runs on the seeded tiny model with a fake clock. Failures are
injected at the batch seam, so the scheduler's real failure path runs.
"""

import pytest
import torch

from custom_lllm_infereence_engine.control_plane import ControlPlane
from custom_lllm_infereence_engine.engine.memory import KVCacheManager, KVCacheSpec
from custom_lllm_infereence_engine.engine.runtime.engine import FinishReason
from custom_lllm_infereence_engine.engine.runtime.request import (
    InferenceRequest,
    SamplingParams,
)
from custom_lllm_infereence_engine.engine.scheduler import (
    AdmissionPolicy,
    ContinuousBatchingScheduler,
    QueueFullError,
)
from custom_lllm_infereence_engine.engine.tokenizer import (
    TokenizerConfig,
    TokenizerManager,
)
from custom_lllm_infereence_engine.observability import EventLog, MetricError, Registry
from custom_lllm_infereence_engine.reliability import (
    BreakerConfig,
    BreakerState,
    HealthState,
    NotAcceptingError,
    ReliableService,
    ServiceConfig,
    TransientError,
)
from tests.fixtures.tiny_lm import build_tiny_model, write_byte_tokenizer

BLOCK = 4


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    directory = write_byte_tokenizer(tmp_path_factory.mktemp("rel_tok"))
    return TokenizerManager(TokenizerConfig(str(directory), local_files_only=True))


@pytest.fixture
def model():
    return build_tiny_model(seed=0).eval()


def make_scheduler(model, tokenizer, *, num_blocks=64, clock=None, **policy):
    spec = KVCacheSpec.from_model_config(
        model.config, compute_dtype=torch.float32, block_size=BLOCK
    )
    kv = KVCacheManager(spec, num_blocks, device="cpu", model_key="tiny@rev0")
    return ContinuousBatchingScheduler(
        model,
        tokenizer,
        kv,
        policy=AdmissionPolicy(**policy) if policy else None,
        clock=clock or Clock(),
    )


def request(rid, prompt="hello there", max_new=6) -> InferenceRequest:
    return InferenceRequest(
        prompt=prompt,
        request_id=rid,
        sampling_params=SamplingParams(temperature=0.0, max_new_tokens=max_new),
    )


def make_service(model, tokenizer, clock, *, config=None, log=None, **policy):
    scheduler = make_scheduler(model, tokenizer, clock=clock, **policy)
    service = ReliableService(scheduler, clock=clock, config=config, log=log)
    service.start()
    return service


class TestDeadlines:

    def test_an_active_request_past_its_deadline_times_out_and_releases_blocks(
        self, model, tokenizer
    ):
        clock = Clock()
        service = make_service(model, tokenizer, clock)
        service.submit(request("slow", max_new=20), deadline_seconds=2.0)
        service.step()
        clock.advance(3.0)
        service.step()
        result = service._scheduler.results["slow"]
        assert result.finish_reason is FinishReason.TIMEOUT
        assert service._scheduler._kv.allocator.counts()["active"] == 0
        assert service.terminals.by_reason == {"timeout": 1}

    def test_a_queued_request_can_time_out_before_any_kv_is_used(
        self, model, tokenizer
    ):
        clock = Clock()
        service = make_service(model, tokenizer, clock, max_active_sequences=1)
        service.submit(request("first", max_new=8))
        service.submit(request("queued", max_new=2), deadline_seconds=1.0)
        service.step()
        clock.advance(5.0)
        service.run_until_idle()
        assert (
            service._scheduler.results["queued"].finish_reason is FinishReason.TIMEOUT
        )
        assert service._scheduler.results["queued"].generated_token_ids == ()
        assert service._scheduler.results["first"].finish_reason is FinishReason.LENGTH

    def test_the_default_deadline_applies_when_none_is_given(self, model, tokenizer):
        clock = Clock()
        service = make_service(
            model, tokenizer, clock, config=ServiceConfig(default_deadline_seconds=1.0)
        )
        service.submit(request("d", max_new=30))
        clock.advance(2.0)
        service.step()
        assert service._scheduler.results["d"].finish_reason is FinishReason.TIMEOUT


class TestSaturationAndReadiness:

    def test_a_full_queue_rejects_and_is_reported_not_ready(self, model, tokenizer):
        clock = Clock()
        service = make_service(model, tokenizer, clock, max_waiting=2)
        service.submit(request("a"))
        service.submit(request("b"))
        with pytest.raises(QueueFullError):
            service.submit(request("c"))
        health = service.health()
        assert health["ready"] is False and "queue_saturated" in health["reasons"]
        assert (
            'engine_rejected_total{reason="queue_full"} 1' in service.registry.render()
        )
        service.run_until_idle()
        assert service.health()["ready"] is True

    def test_readiness_follows_the_lifecycle(self, model, tokenizer):
        clock = Clock()
        scheduler = make_scheduler(model, tokenizer, clock=clock)
        service = ReliableService(scheduler, clock=clock)
        assert service.state is HealthState.STARTING and not service.health()["ready"]
        service.start()
        assert service.health()["ready"]
        service.drain()
        assert service.state is HealthState.STOPPED and not service.health()["ready"]
        service.resume()
        assert service.health()["ready"]

    def test_invalid_requests_are_counted_as_rejected(self, model, tokenizer):
        service = make_service(model, tokenizer, Clock())
        bad = InferenceRequest(
            prompt="x", request_id="bad", sampling_params=SamplingParams(top_p=0.0)
        )
        with pytest.raises(ValueError):
            service.submit(bad)
        assert 'engine_rejected_total{reason="invalid"} 1' in service.registry.render()


class TestDrainAndRestart:

    def test_drain_finishes_in_flight_work_then_refuses_new_work(
        self, model, tokenizer
    ):
        clock = Clock()
        service = make_service(model, tokenizer, clock)
        service.submit(request("x", max_new=4))
        service.submit(request("y", max_new=3))
        summary = service.drain()
        assert summary == {"state": "stopped", "in_flight": 0}
        assert service._scheduler.results["x"].finish_reason is FinishReason.LENGTH
        assert service._scheduler.results["y"].finish_reason is FinishReason.LENGTH
        with pytest.raises(NotAcceptingError):
            service.submit(request("late"))

    def test_drain_deadline_cancels_what_is_left(self, model, tokenizer):
        clock = Clock()

        class Ticking(Clock):
            def __call__(self):
                self.now += 1.0
                return self.now

        ticking = Ticking()
        service = make_service(
            model, tokenizer, ticking, config=ServiceConfig(drain_timeout_seconds=3.0)
        )
        service.submit(request("long", max_new=200))
        summary = service.drain()
        assert summary["in_flight"] == 0
        assert service._scheduler.results["long"].finish_reason is FinishReason.TIMEOUT
        assert service._scheduler._kv.allocator.counts()["active"] == 0

    def test_restart_cancels_in_flight_work_and_releases_every_block(
        self, model, tokenizer
    ):
        clock = Clock()
        service = make_service(model, tokenizer, clock)
        service.submit(request("r1", max_new=30))
        service.submit(request("r2", max_new=30))
        service.step()
        old_kv = service._scheduler._kv
        assert old_kv.allocator.counts()["active"] > 0
        service.restart(make_scheduler(model, tokenizer, clock=clock))
        assert old_kv.allocator.counts()["active"] == 0
        assert service._scheduler.results is not None
        assert service.state is HealthState.READY
        service.submit(request("after", max_new=2))
        service.run_until_idle()
        assert service._scheduler.results["after"].finish_reason is FinishReason.LENGTH


class TestRetries:

    def inject(self, monkeypatch, exc_for_call):
        from custom_lllm_infereence_engine.engine.scheduler import continuous_batching

        real = continuous_batching.run_batch
        calls = {"n": 0}

        def faulty(*args, **kwargs):
            calls["n"] += 1
            error = exc_for_call(calls["n"])
            if error is not None:
                raise error
            return real(*args, **kwargs)

        monkeypatch.setattr(continuous_batching, "run_batch", faulty)
        return calls

    def test_a_transient_failure_before_any_token_is_retried_and_completes(
        self, model, tokenizer, monkeypatch
    ):
        self.inject(
            monkeypatch, lambda n: TransientError("device busy") if n == 1 else None
        )
        service = make_service(
            model, tokenizer, Clock(), config=ServiceConfig(max_attempts=2)
        )
        service.submit(request("t", max_new=3))
        service.run_until_idle()
        assert service._scheduler.results["t"].finish_reason is FinishReason.LENGTH
        text = service.registry.render()
        assert 'engine_retries_total{reason="retried"} 1' in text
        assert service.terminals.by_reason == {"length": 1}

    def test_a_transient_failure_after_tokens_were_emitted_is_not_retried(
        self, model, tokenizer, monkeypatch
    ):
        self.inject(
            monkeypatch, lambda n: TransientError("late fault") if n == 2 else None
        )
        service = make_service(
            model, tokenizer, Clock(), config=ServiceConfig(max_attempts=3)
        )
        service.submit(request("late", max_new=6))
        service.run_until_idle()
        assert service._scheduler.results["late"].finish_reason is FinishReason.FAILED
        assert 'engine_retries_total{reason="retried"}' not in service.registry.render()
        assert service.terminals.by_reason == {"failed": 1}

    def test_a_permanent_failure_is_terminal_and_not_retried(
        self, model, tokenizer, monkeypatch
    ):
        calls = self.inject(
            monkeypatch, lambda n: RuntimeError("bad kernel") if n == 1 else None
        )
        service = make_service(
            model, tokenizer, Clock(), config=ServiceConfig(max_attempts=5)
        )
        service.submit(request("perm", max_new=4))
        service.run_until_idle()
        assert service._scheduler.results["perm"].finish_reason is FinishReason.FAILED
        assert calls["n"] == 1
        assert 'engine_errors_total{kind="permanent"} 1' in service.registry.render()


class TestHealthAndMetrics:

    def test_a_stalled_service_with_pending_work_is_not_live(self, model, tokenizer):
        clock = Clock()
        service = make_service(
            model, tokenizer, clock, config=ServiceConfig(stall_seconds=5.0)
        )
        service.submit(request("stuck"))
        clock.advance(10.0)
        health = service.health()
        assert health["live"] is False and health["live_reason"] == "stalled"
        service.step()
        assert service.health()["live"] is True

    def test_label_sets_stay_fixed_as_traffic_grows(self, model, tokenizer):
        clock = Clock()
        service = make_service(model, tokenizer, clock)
        for index in range(20):
            service.submit(request(f"many-{index}", max_new=2))
        service.run_until_idle()
        warm = service.registry.series_count()
        for index in range(20, 60):
            service.submit(request(f"many-{index}", max_new=2))
        service.run_until_idle()
        assert service.registry.series_count() == warm
        assert "many-" not in service.registry.render()

    def test_metric_labels_must_come_from_the_allowed_set(self):
        registry = Registry()
        counter = registry.counter("x_total", "test", ("outcome",))
        with pytest.raises(MetricError):
            counter.inc(outcome="user-supplied-request-id")
        with pytest.raises(MetricError):
            counter.inc(request="abc")
        with pytest.raises(MetricError):
            counter.inc(-1, outcome="completed")

    def test_latency_histogram_records_terminal_outcomes(self, model, tokenizer):
        clock = Clock()
        service = make_service(model, tokenizer, clock)
        service.submit(request("h", max_new=2))
        clock.advance(0.2)
        service.run_until_idle()
        assert (
            'engine_request_seconds_count{outcome="completed"} 1'
            in service.registry.render()
        )

    def test_control_plane_reports_status_and_metrics(self, model, tokenizer):
        clock = Clock()
        service = make_service(model, tokenizer, clock)
        plane = ControlPlane(service)
        service.submit(request("cp", max_new=2))
        service.run_until_idle()
        status = plane.status()
        assert status["ready"] is True and status["terminals"] == {"length": 1}
        assert "engine_requests_total" in plane.metrics()
        plane.drain()
        assert plane.status()["ready"] is False
        plane.resume()
        assert plane.status()["ready"] is True


class TestLogRedaction:

    def test_request_content_is_redacted_by_default(self, model, tokenizer):
        lines = []
        log = EventLog(sink=lines.append)
        clock = Clock()
        service = make_service(model, tokenizer, clock, log=log)
        service.submit(request("log-me", prompt="secret-phrase-xyz", max_new=2))
        service.run_until_idle()
        joined = "\n".join(lines)
        assert "secret-phrase-xyz" not in joined
        assert '"event": "accepted"' in joined and '"request_id": "log-me"' in joined

    def test_content_appears_only_when_explicitly_enabled(self, model, tokenizer):
        lines = []
        log = EventLog(sink=lines.append, log_content=True)
        service = make_service(model, tokenizer, Clock(), log=log)
        service.submit(request("log-open", prompt="visible-phrase", max_new=2))
        service.run_until_idle()
        assert "visible-phrase" in "\n".join(lines)

    def test_every_request_gets_exactly_one_terminal_event(self, model, tokenizer):
        lines = []
        service = make_service(
            model, tokenizer, Clock(), log=EventLog(sink=lines.append)
        )
        for index in range(5):
            service.submit(request(f"e{index}", max_new=2))
        service.cancel("e0")
        service.run_until_idle()
        terminal = [line for line in lines if '"event": "terminal"' in line]
        assert len(terminal) == 5
        assert sum(service.terminals.by_reason.values()) == 5


class TestLatencyMetrics:

    def test_ttft_and_tpot_are_recorded_for_a_completed_stream(self, model, tokenizer):
        service = make_service(model, tokenizer, Clock())
        service.submit(request("lat", max_new=4))
        service.run_until_idle()
        text = service.registry.render()
        assert "engine_ttft_seconds_count 1" in text
        assert "engine_tpot_seconds_count 1" in text


class TestBreakerDrill:
    """Simulated fault drill. Failures are injected at the batch seam and timed on a fake
    clock, so the numbers are simulated, not measured on real hardware."""

    def test_repeated_failures_open_the_breaker_and_recovery_closes_it(
        self, model, tokenizer, monkeypatch
    ):
        clock = Clock()
        TestRetries().inject(
            monkeypatch, lambda n: RuntimeError("injected fault") if n <= 3 else None
        )
        service = make_service(
            model,
            tokenizer,
            clock,
            config=ServiceConfig(
                breaker=BreakerConfig(failure_threshold=3, cooldown_seconds=10.0)
            ),
        )
        onset = clock()
        for index in range(3):
            service.submit(request(f"f{index}", max_new=3))
            service.run_until_idle()
        detected = clock()
        assert service.breaker_state is BreakerState.OPEN

        with pytest.raises(NotAcceptingError):
            service.submit(request("refused", max_new=3))
        health = service.health()
        assert health["ready"] is False and "breaker_open" in health["reasons"]
        assert 'engine_rejected_total{reason="breaker_open"} 1' in (
            service.registry.render()
        )

        clock.advance(10.0)
        service.submit(request("probe", max_new=3))
        service.run_until_idle()
        restored = clock()
        assert service.breaker_state is BreakerState.CLOSED
        assert service._scheduler.results["probe"].finish_reason is FinishReason.LENGTH

        text = service.registry.render()
        assert 'engine_breaker_state{state="closed"} 1' in text
        assert 'engine_breaker_transitions_total{state="open"} 1' in text
        assert 'engine_breaker_transitions_total{state="closed"} 1' in text
        # Simulated timings: the breaker opens on the failing request (detection at onset here),
        # and service is restored when the probe succeeds after the cooldown.
        assert detected - onset == 0.0
        assert restored - onset == 10.0
