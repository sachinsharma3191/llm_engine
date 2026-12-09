"""Report arithmetic and insight rules. Pure functions: no model, no service."""

import pytest

from custom_lllm_infereence_engine.observability import Registry
from custom_lllm_infereence_engine.observability.reports import (
    REPORT_NAMES,
    counter_by_label,
    histogram_view,
    insights,
    quantile,
)

BUCKETS = (0.1, 0.5, 1.0)


class TestQuantile:

    def test_no_samples_has_no_quantile(self):
        assert quantile(BUCKETS, [0, 0, 0, 0], 0.5) is None

    def test_interpolates_inside_the_bucket_that_holds_the_target(self):
        # 4 observations: 2 <= 0.1, 4 <= 0.5, 4 <= 1.0, total 4. p50 lands at the 2nd sample.
        row = [2, 4, 4, 4]
        assert quantile(BUCKETS, row, 0.5) == pytest.approx(0.1)
        # p75 is halfway through the (0.1, 0.5] bucket's two samples: 0.1 + 0.4 * 0.5
        assert quantile(BUCKETS, row, 0.75) == pytest.approx(0.3)

    def test_overflow_reports_the_largest_finite_bound(self):
        row = [0, 0, 0, 3]
        assert quantile(BUCKETS, row, 0.95) == 1.0


class TestHistogramView:

    def test_sums_rows_across_labels_and_keeps_cumulative_buckets(self):
        registry = Registry()
        hist = registry.histogram("h", "help", BUCKETS, ("outcome",))
        hist.observe(0.05, outcome="completed")
        hist.observe(0.3, outcome="completed")
        hist.observe(2.0, outcome="failed")

        overall = histogram_view(hist)
        assert overall["count"] == 3
        assert overall["sum_seconds"] == pytest.approx(2.35)
        assert [b["count"] for b in overall["buckets"]] == [1, 2, 2]
        assert overall["above_max_bucket"] == 1

        only_failed = histogram_view(hist, keep=lambda labels: labels["outcome"] == "failed")
        assert only_failed["count"] == 1
        assert only_failed["mean_seconds"] == pytest.approx(2.0)

    def test_empty_histogram_has_null_mean_and_quantiles(self):
        hist = Registry().histogram("h", "help", BUCKETS)
        view = histogram_view(hist)
        assert view["count"] == 0
        assert view["mean_seconds"] is None
        assert all(value is None for value in view["quantiles"].values())


def test_counter_by_label_keeps_zero_keys_and_sums_per_value():
    registry = Registry()
    counter = registry.counter("c", "help", ("reason",))
    counter.inc(reason="queue_full")
    counter.inc(2, reason="queue_full")
    totals = counter_by_label(counter, "reason", ("queue_full", "invalid"))
    assert totals == {"queue_full": 3.0, "invalid": 0.0}


def test_every_report_name_is_listed_once():
    assert len(REPORT_NAMES) == len(set(REPORT_NAMES))
    assert REPORT_NAMES[0] == "overview"


def _data(**overrides):
    base = {
        "requests": {"attempted": 100, "finished": 100},
        "breaker": {"state": "closed"},
        "slo": {
            "availability_burn": 0.0,
            "availability_budget_remaining": 1.0,
            "latency_burn": 0.0,
            "latency_budget_remaining": 1.0,
        },
        "ttft": {"count": 50, "quantiles": {"p95": 0.2}},
        "rejections": {"total": 0, "by_reason": {"queue_full": 0}},
        "errors": {"failures": 0, "retries": 0},
        "capacity": {"kv": {"total": 100, "active": 10}},
    }
    base.update(overrides)
    return base


def _titles(found):
    return {item["title"]: item["severity"] for item in found}


def test_a_healthy_service_reports_ok():
    assert _titles(insights(_data())) == {"No problems detected": "ok"}


def test_no_traffic_is_informational_not_a_problem():
    found = insights(_data(requests={"attempted": 0, "finished": 0}))
    assert _titles(found) == {"No traffic yet": "info"}


def test_an_open_breaker_is_critical():
    found = insights(_data(breaker={"state": "open"}))
    assert _titles(found)["Circuit breaker is open"] == "critical"


def test_fast_budget_burn_is_critical_and_slow_burn_is_warning():
    fast = _titles(insights(_data(slo={**_data()["slo"], "availability_burn": 20.0})))
    assert fast["Availability budget is burning"] == "critical"
    slow = _titles(insights(_data(slo={**_data()["slo"], "latency_burn": 2.0})))
    assert slow["Latency budget is burning"] == "warning"


def test_slow_first_token_needs_enough_samples():
    slow = {"count": 50, "quantiles": {"p95": 2.0}}
    assert "First token is slow" in _titles(insights(_data(ttft=slow)))
    few = {"count": 3, "quantiles": {"p95": 2.0}}
    assert "First token is slow" not in _titles(insights(_data(ttft=few)))


def test_refusals_above_the_share_threshold_warn_and_below_are_info():
    heavy = _data(rejections={"total": 20, "by_reason": {"queue_full": 20}}, requests={"attempted": 100, "finished": 80})
    assert _titles(insights(heavy))["Requests are being refused"] == "warning"
    light = _data(rejections={"total": 1, "by_reason": {"queue_full": 1}})
    assert _titles(insights(light))["Some requests were refused"] == "info"


def test_a_nearly_full_kv_cache_warns():
    found = insights(_data(capacity={"kv": {"total": 100, "active": 95}}))
    assert _titles(found)["KV cache nearly full"] == "warning"
