"""Timing semantics of the engine-observed metrics, driven through the real service.

A ticking clock advances a fixed amount per scheduler step, so every expected value is
exact. The finish event can be held back for a fixed delay to show that TPOT is measured
to the last token, not to the terminal event.
"""

import pytest
import torch

from custom_lllm_infereence_engine.engine.memory import KVCacheManager, KVCacheSpec
from custom_lllm_infereence_engine.engine.runtime.request import (
    InferenceRequest,
    SamplingParams,
)
from custom_lllm_infereence_engine.engine.scheduler import (
    AdmissionPolicy,
    ContinuousBatchingScheduler,
    FinishEvent,
)
from custom_lllm_infereence_engine.engine.tokenizer import (
    TokenizerConfig,
    TokenizerManager,
)
from custom_lllm_infereence_engine.reliability import (
    ReliableService,
    ServiceConfig,
    SLOPolicy,
)
from tests.fixtures.tiny_lm import build_tiny_model, write_byte_tokenizer

BLOCK = 4
STEP = 1.0  # seconds of fake time per scheduler step


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class TickingScheduler:
    """Advances the fake clock once per step and can hold the finish event for a delay.

    The held finish is released on a later step, after the delay has passed on the clock.
    Token events are never held, so the last token is observed on time.
    """

    def __init__(self, inner, clock, finish_delay=0.0):
        self._inner = inner
        self._clock = clock
        self._delay = finish_delay
        self._held: list = []

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def step(self):
        self._clock.advance(STEP)
        if self._held:
            self._clock.advance(self._delay)
            released, self._held = self._held, []
            return released
        events = self._inner.step()
        finishes = [event for event in events if isinstance(event, FinishEvent)]
        if finishes and self._delay:
            self._held = finishes
            return [event for event in events if not isinstance(event, FinishEvent)]
        return events


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    directory = write_byte_tokenizer(tmp_path_factory.mktemp("timing_tok"))
    return TokenizerManager(TokenizerConfig(str(directory), local_files_only=True))


@pytest.fixture
def model():
    return build_tiny_model(seed=0).eval()


def make_service(model, tokenizer, clock, *, finish_delay=0.0, slo=None, **policy):
    spec = KVCacheSpec.from_model_config(
        model.config, compute_dtype=torch.float32, block_size=BLOCK
    )
    kv = KVCacheManager(spec, 64, device="cpu", model_key="tiny@rev0")
    scheduler = ContinuousBatchingScheduler(
        model,
        tokenizer,
        kv,
        policy=AdmissionPolicy(**policy) if policy else None,
        clock=clock,
    )
    wrapped = TickingScheduler(scheduler, clock, finish_delay=finish_delay)
    service = ReliableService(
        wrapped,
        clock=clock,
        config=ServiceConfig(slo=slo) if slo else None,
    )
    service.start()
    return service


def request(rid, max_new):
    return InferenceRequest(
        prompt="hello there",
        request_id=rid,
        sampling_params=SamplingParams(temperature=0.0, max_new_tokens=max_new),
    )


def run_to_terminal(service, *rids, limit=200):
    """Step until every named request has a terminal result and nothing is tracked."""
    for _ in range(limit):
        if not service._tracked and all(service.result(r) for r in rids):
            return
        service.step()
    raise AssertionError("requests did not reach a terminal state")


def histogram_sum(service, name, **labels):
    """Sum of observations. An empty histogram is 0.0, not an error."""
    metric = service.registry._metrics[name]
    return metric.sums.get(tuple(labels.values()), 0.0)


def histogram_count(service, name, **labels):
    """Observation count. An empty histogram is 0, so 'never observed' is testable."""
    metric = service.registry._metrics[name]
    row = metric.counts.get(tuple(labels.values()))
    return row[-1] if row else 0


class TestTokenTimestamps:

    def test_tpot_is_last_minus_first_token_over_gaps_not_the_finish(
        self, model, tokenizer
    ):
        clock = Clock()
        service = make_service(model, tokenizer, clock)
        service.submit(request("t", max_new=4))
        run_to_terminal(service, "t")
        # Four tokens, one per one-second step: first to last spans three seconds.
        assert histogram_count(service, "engine_tpot_seconds") == 1
        assert histogram_sum(service, "engine_tpot_seconds") == pytest.approx(1.0)
        # Each consecutive pair of tokens is one step apart.
        assert histogram_count(service, "engine_itl_seconds") == 3
        assert histogram_sum(service, "engine_itl_seconds") == pytest.approx(3.0)

    def test_a_delayed_finish_does_not_inflate_tpot_and_is_reported_separately(
        self, model, tokenizer
    ):
        clock = Clock()
        service = make_service(model, tokenizer, clock, finish_delay=5.0)
        service.submit(request("d", max_new=4))
        run_to_terminal(service, "d")
        assert histogram_sum(service, "engine_tpot_seconds") == pytest.approx(1.0)
        assert histogram_sum(service, "engine_itl_seconds") == pytest.approx(3.0)
        # The finish arrived 1s (the step that carried it) + 5s after the last token.
        assert histogram_count(service, "engine_finish_after_last_token_seconds") == 1
        assert histogram_sum(
            service, "engine_finish_after_last_token_seconds"
        ) == pytest.approx(6.0)

    def test_tpot_is_undefined_for_a_single_token(self, model, tokenizer):
        clock = Clock()
        service = make_service(model, tokenizer, clock)
        service.submit(request("one", max_new=1))
        run_to_terminal(service, "one")
        assert histogram_count(service, "engine_ttft_seconds") == 1
        assert histogram_count(service, "engine_tpot_seconds") == 0
        assert histogram_count(service, "engine_itl_seconds") == 0

    def test_ttft_runs_from_submission_to_the_first_token(self, model, tokenizer):
        clock = Clock()
        service = make_service(model, tokenizer, clock)
        service.submit(request("first", max_new=3))
        run_to_terminal(service, "first")
        # Admission and the first token both happen on the first step: one second.
        assert histogram_sum(service, "engine_ttft_seconds") == pytest.approx(1.0)

    def test_a_zero_output_request_has_no_ttft_and_keeps_its_outcome(
        self, model, tokenizer
    ):
        clock = Clock()
        service = make_service(model, tokenizer, clock)
        service.submit(request("empty", max_new=6))
        service.cancel("empty")
        assert histogram_count(service, "engine_ttft_seconds") == 0
        assert 'engine_requests_total{outcome="cancelled"} 1' in (
            service.registry.render()
        )


class TestQueueAndGoodput:

    def test_queue_delay_is_measured_from_submission_to_admission(
        self, model, tokenizer
    ):
        clock = Clock()
        # One running slot: the second request waits until the first finishes.
        service = make_service(
            model, tokenizer, clock, max_active_sequences=1
        )
        service.submit(request("a", max_new=2))
        service.submit(request("b", max_new=2))
        run_to_terminal(service, "a", "b")
        assert histogram_count(service, "engine_queue_delay_seconds") == 2
        # "a" is admitted in its first step, so its wait is zero. "b" waits through the
        # two steps "a" needs to finish, and admission is stamped at the start of the
        # step that admits it, so prefill time is not counted as queueing.
        assert histogram_sum(service, "engine_queue_delay_seconds") == pytest.approx(2.0)

    def test_goodput_counts_only_completions_within_the_latency_objective(
        self, model, tokenizer
    ):
        clock = Clock()
        slo = SLOPolicy(latency_threshold_seconds=2.5)
        service = make_service(model, tokenizer, clock, slo=slo)
        service.submit(request("fast", max_new=2))
        run_to_terminal(service, "fast")
        service.submit(request("slow", max_new=6))
        run_to_terminal(service, "slow")
        # "fast" finishes in about 2 steps (under 2.5s); "slow" takes longer.
        assert service.slo.goodput_requests == 1
        assert service.slo.latency_slow == 1
        assert "engine_good_requests_total 1" in service.registry.render()

    def test_generated_tokens_are_counted_once_each(self, model, tokenizer):
        clock = Clock()
        service = make_service(model, tokenizer, clock)
        service.submit(request("c", max_new=5))
        run_to_terminal(service, "c")
        generated = len(service.result("c").generated_token_ids)
        assert f"engine_generated_tokens_total {generated}" in service.registry.render()


class TestHealthyTrafficSLI:

    def test_healthy_traffic_with_no_failure_series_has_zero_burn(
        self, model, tokenizer
    ):
        clock = Clock()
        service = make_service(model, tokenizer, clock)
        for index in range(25):
            service.submit(request(f"ok{index}", max_new=2))
            run_to_terminal(service, f"ok{index}")
        report = service.slo.report()
        assert report["eligible"] == 25
        assert report["availability"] == 1.0
        assert report["availability_burn"] == 0.0
        assert report["availability_budget_remaining"] == 1.0
        text = service.registry.render()
        # The failure series was never created, so nothing reads it as a burn.
        assert 'outcome="failed"' not in text
        assert 'outcome="timeout"' not in text

    def test_no_eligible_traffic_leaves_the_burn_undefined(self, model, tokenizer):
        service = make_service(model, tokenizer, Clock())
        report = service.slo.report()
        assert report["eligible"] == 0
        assert report["availability"] is None
        assert report["availability_burn"] is None
        assert report["http_availability"] is None
        assert report["http_availability_burn"] is None

    def test_a_cancelled_request_is_excluded_from_availability(self, model, tokenizer):
        service = make_service(model, tokenizer, Clock())
        service.submit(request("gone", max_new=4))
        service.cancel("gone")
        report = service.slo.report()
        assert report["cancelled"] == 1
        assert report["eligible"] == 0
