"""Unit tests for the circuit breaker, SLO burn accounting and alert-rule consistency."""

from pathlib import Path

import pytest
import yaml

from custom_lllm_infereence_engine.observability import Registry
from custom_lllm_infereence_engine.reliability import (
    BreakerConfig,
    BreakerState,
    CircuitBreaker,
    ReliableService,
    SLOAccounting,
    SLOPolicy,
    burn_rate,
    budget_remaining,
)
from custom_lllm_infereence_engine.reliability import classify_http

ROOT = Path(__file__).resolve().parents[2]


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def make_breaker(threshold=3, cooldown=10.0):
    clock = Clock()
    seen = []
    breaker = CircuitBreaker(
        clock,
        BreakerConfig(failure_threshold=threshold, cooldown_seconds=cooldown),
        on_transition=seen.append,
    )
    return clock, breaker, seen


class TestCircuitBreaker:

    def test_consecutive_failures_open_it_and_a_success_resets_the_count(self):
        clock, breaker, seen = make_breaker(threshold=3)
        breaker.record_failure()
        breaker.record_failure()
        breaker.record_success()
        breaker.record_failure()
        breaker.record_failure()
        assert breaker.state is BreakerState.CLOSED
        breaker.record_failure()
        assert breaker.state is BreakerState.OPEN
        assert seen == [BreakerState.OPEN]

    def test_open_refuses_until_the_cooldown_has_passed(self):
        clock, breaker, _ = make_breaker(threshold=1, cooldown=10.0)
        breaker.record_failure()
        clock.advance(9.9)
        assert breaker.allow() is False
        clock.advance(0.1)
        assert breaker.allow() is True
        assert breaker.state is BreakerState.HALF_OPEN

    def test_half_open_admits_exactly_one_probe(self):
        clock, breaker, _ = make_breaker(threshold=1, cooldown=1.0)
        breaker.record_failure()
        clock.advance(1.0)
        assert breaker.allow() is True
        assert breaker.allow() is False

    def test_a_successful_probe_closes_the_breaker(self):
        clock, breaker, seen = make_breaker(threshold=1, cooldown=1.0)
        breaker.record_failure()
        clock.advance(1.0)
        breaker.allow()
        breaker.record_success()
        assert breaker.state is BreakerState.CLOSED
        assert breaker.allow() is True
        assert seen == [BreakerState.OPEN, BreakerState.HALF_OPEN, BreakerState.CLOSED]

    def test_a_failed_probe_opens_again_for_a_full_cooldown(self):
        clock, breaker, _ = make_breaker(threshold=1, cooldown=5.0)
        breaker.record_failure()
        clock.advance(5.0)
        breaker.allow()
        breaker.record_failure()
        assert breaker.state is BreakerState.OPEN
        clock.advance(4.9)
        assert breaker.allow() is False

    def test_a_neutral_outcome_frees_the_probe_without_changing_state(self):
        clock, breaker, _ = make_breaker(threshold=1, cooldown=1.0)
        breaker.record_failure()
        clock.advance(1.0)
        assert breaker.allow() is True
        breaker.record_neutral()
        assert breaker.state is BreakerState.HALF_OPEN
        assert breaker.allow() is True

    def test_invalid_configuration_is_refused(self):
        with pytest.raises(ValueError):
            BreakerConfig(failure_threshold=0)
        with pytest.raises(ValueError):
            BreakerConfig(cooldown_seconds=-1)


class TestBurnRate:

    def test_burn_rate_is_observed_bad_fraction_over_allowed_fraction(self):
        # 2 bad of 100 against 1% allowed is a burn rate of 2.
        assert burn_rate(2, 100, 0.01, min_events=20) == pytest.approx(2.0)

    def test_too_few_events_gives_no_burn_rate(self):
        assert burn_rate(1, 5, 0.01, min_events=20) is None

    def test_budget_remaining_reports_spent_and_overspent_budget(self):
        assert budget_remaining(0, 100, 0.01) == pytest.approx(1.0)
        assert budget_remaining(1, 100, 0.01) == pytest.approx(0.0)
        assert budget_remaining(3, 100, 0.01) < 0
        assert budget_remaining(0, 0, 0.01) == 1.0

    def test_policy_targets_must_be_fractions(self):
        with pytest.raises(ValueError):
            SLOPolicy(availability_target=1.0)
        with pytest.raises(ValueError):
            SLOPolicy(latency_threshold_seconds=0)


class TestSLOAccounting:

    def test_cancelled_and_shed_requests_stay_out_of_the_availability_sli(self):
        slo = SLOAccounting(SLOPolicy(min_events=1))
        slo.record_outcome("completed", 0.2)
        slo.record_outcome("cancelled")
        slo.record_outcome("rejected")
        slo.record_outcome("failed")
        report = slo.report()
        assert report["eligible"] == 2
        assert report["unavailable"] == 1
        assert report["cancelled"] == 1
        assert report["shed"] == 1
        assert report["availability"] == pytest.approx(0.5)

    def test_slow_completions_count_against_the_latency_objective(self):
        slo = SLOAccounting(SLOPolicy(latency_threshold_seconds=1.0, min_events=1))
        slo.record_outcome("completed", 0.5)
        slo.record_outcome("completed", 2.0)
        assert slo.latency_slow == 1
        assert slo.latency_eligible == 2

    def test_an_empty_window_reports_unknown_not_perfect(self):
        report = SLOAccounting().report()
        assert report["availability"] is None
        assert report["availability_burn"] is None

    def test_unknown_outcomes_are_refused(self):
        with pytest.raises(ValueError):
            SLOAccounting().record_outcome("exploded")


class TestAlertRuleConsistency:

    @staticmethod
    def _rules():
        return yaml.safe_load((ROOT / "deployment" / "monitoring" / "alerts.yml").read_text())

    def test_every_engine_metric_named_in_a_rule_is_exported(self):
        import re

        exposed = ReliableService(object(), clock=lambda: 0.0).registry.render()
        exported = set(re.findall(r"^# HELP (\S+)", exposed, re.MULTILINE))
        names = set()
        for group in self._rules()["groups"]:
            for rule in group["rules"]:
                names.update(re.findall(r"engine_[a-z_]+", rule["expr"]))
        for name in names:
            base = re.sub(r"_(bucket|count|sum)$", "", name)
            assert base in exported, f"alert references missing metric {name}"

    def test_burn_constants_match_the_slo_policy_defaults(self):
        policy = SLOPolicy()
        expressions = " ".join(
            rule["expr"]
            for group in self._rules()["groups"]
            for rule in group["rules"]
            if "expr" in rule
        )
        assert f"/ {policy.availability_allowed:.2f}" in expressions
        assert f"/ {policy.latency_allowed:.2f}" in expressions
        assert 'le="1"' in expressions

    def test_every_paired_burn_alert_uses_a_short_and_long_window(self):
        alerts = {
            rule["alert"]: rule["expr"]
            for group in self._rules()["groups"]
            for rule in group["rules"]
            if "alert" in rule
        }
        for name in (
            "EngineAvailabilityFastBurn",
            "EngineLatencyFastBurn",
        ):
            assert ":1h" in alerts[name] and ":5m" in alerts[name]
        for name in (
            "EngineAvailabilitySlowBurn",
            "EngineLatencySlowBurn",
        ):
            assert ":6h" in alerts[name] and ":30m" in alerts[name]
        assert "EngineBreakerOpen" in alerts


class TestRegistryLabelsForNewMetrics:

    def test_breaker_and_refusal_labels_are_bounded(self):
        registry = Registry()
        gauge = registry.gauge("g", "test", ("state",))
        gauge.set(1, state="half_open")
        with pytest.raises(Exception):
            gauge.set(1, state="request-42")


class TestHttpBoundarySLI:
    """Client-visible availability: which responses count and which are excluded."""

    @pytest.mark.parametrize(
        "reason, sli",
        [
            ("ok", "good"),
            ("overloaded", "bad"),
            ("breaker_open", "bad"),
            ("draining", "bad"),
            ("engine_error", "bad"),
            ("timeout", "bad"),
            ("partial_stream", "bad"),
            ("invalid", "excluded"),
            ("client_cancelled", "excluded"),
            ("never_heard_of_it", "bad"),
        ],
    )
    def test_each_reason_has_one_sli_class(self, reason, sli):
        assert classify_http(reason) == sli

    def test_healthy_responses_give_zero_burn_and_no_bad_series(self):
        accounting = SLOAccounting()
        for _ in range(30):
            accounting.record_http("ok")
        assert accounting.http_availability_burn() == 0.0
        assert accounting.report()["http_availability"] == 1.0

    def test_breaker_open_503s_count_against_client_availability(self):
        accounting = SLOAccounting()
        for _ in range(20):
            accounting.record_http("ok")
        accounting.record_http("breaker_open")
        # 1 bad of 21 eligible against 1% allowed: burn = (1/21) / 0.01.
        assert accounting.http_unavailable == 1
        assert accounting.http_availability_burn() == pytest.approx((1 / 21) / 0.01)

    def test_invalid_and_cancelled_requests_never_enter_the_sli(self):
        accounting = SLOAccounting()
        for _ in range(10):
            accounting.record_http("invalid")
            accounting.record_http("client_cancelled")
        report = accounting.report()
        assert report["http_eligible"] == 0
        assert report["http_excluded"] == 20
        assert report["http_availability"] is None
        assert report["http_availability_burn"] is None

    def test_engine_availability_is_reported_independently_of_http(self):
        accounting = SLOAccounting()
        accounting.record_outcome("completed", 0.1)
        accounting.record_http("overloaded")
        report = accounting.report()
        assert report["availability"] == 1.0
        assert report["http_availability"] == 0.0

    def test_goodput_needs_completion_and_the_latency_objective(self):
        accounting = SLOAccounting(SLOPolicy(latency_threshold_seconds=1.0))
        accounting.record_outcome("completed", 0.5)
        accounting.record_outcome("completed", 3.0)
        accounting.record_outcome("failed")
        accounting.record_outcome("timeout")
        assert accounting.goodput_requests == 1
