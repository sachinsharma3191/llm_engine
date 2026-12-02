"""Metric computation from request records over one steady window.

Units: stored latencies are seconds internally and reported in milliseconds.
Distributions use the nearest-rank estimator (see instrumentation.latency). Every
summary carries its sample count and a small-sample flag, so a thin tail is never
read as a stable one.
"""

from custom_lllm_infereence_engine.performance_toolkit.instrumentation.latency import (
    percentile,
)

from .records import RequestRecord
from .slo import SLO

ESTIMATOR = "nearest-rank"
PERCENTILES = (50, 90, 95, 99)
SMALL_SAMPLE = 30


def summarize(samples_seconds: list[float]) -> dict:
    """Percentiles, mean and range in milliseconds, with the sample count."""
    values = [value * 1000.0 for value in samples_seconds]
    summary: dict = {
        "count": len(values),
        "unit": "ms",
        "estimator": ESTIMATOR,
        "small_sample": len(values) < SMALL_SAMPLE,
        "mean": None,
        "min": None,
        "max": None,
    }
    for rank in PERCENTILES:
        summary[f"p{rank}"] = percentile(values, rank) if values else None
    if values:
        summary["mean"] = sum(values) / len(values)
        summary["min"] = min(values)
        summary["max"] = max(values)
    return summary


def steady_window(
    records: list[RequestRecord],
    *,
    start: float,
    warmup_seconds: float,
    steady_seconds: float,
) -> list[RequestRecord]:
    """Records that arrived inside [start + warmup, start + warmup + steady)."""
    lo = start + warmup_seconds
    hi = lo + steady_seconds
    return [record for record in records if lo <= record.arrival < hi]


def compute(
    records: list[RequestRecord],
    *,
    start: float,
    warmup_seconds: float,
    steady_seconds: float,
    slo: SLO,
) -> dict:
    """Latency, throughput, goodput and outcome accounting for the steady window."""
    if steady_seconds <= 0:
        raise ValueError("steady_seconds must be positive")
    eligible = steady_window(
        records,
        start=start,
        warmup_seconds=warmup_seconds,
        steady_seconds=steady_seconds,
    )
    completed = [record for record in eligible if record.outcome == "completed"]
    outcomes: dict[str, int] = {}
    for record in eligible:
        outcomes[record.outcome] = outcomes.get(record.outcome, 0) + 1
    meeting = [record for record in completed if slo.meets(record)]
    itl = [gap for record in completed for gap in record.itl()]
    return {
        "window": {
            "start_offset_s": warmup_seconds,
            "steady_s": steady_seconds,
            "offered": len(eligible),
            "excluded_warmup": sum(
                1 for r in records if r.arrival < start + warmup_seconds
            ),
        },
        "outcomes": {name: outcomes.get(name, 0) for name in sorted(_all_outcomes())},
        "throughput": {
            "offered_rps": len(eligible) / steady_seconds,
            "completed_rps": len(completed) / steady_seconds,
            "prompt_tokens_per_s": sum(r.prompt_tokens for r in completed)
            / steady_seconds,
            "generated_tokens_per_s": sum(r.generated_tokens for r in completed)
            / steady_seconds,
        },
        "goodput": {
            "goodput_rps": len(meeting) / steady_seconds,
            "slo_attainment": (len(meeting) / len(eligible)) if eligible else None,
            "slo": slo.as_dict(),
        },
        "latency_ms": {
            "ttft": summarize([r.ttft() for r in completed if r.ttft() is not None]),
            "tpot": summarize([r.tpot() for r in completed if r.tpot() is not None]),
            "itl": summarize(itl),
            "e2e": summarize([r.e2e() for r in completed if r.e2e() is not None]),
            "queue_wait": summarize(
                [r.queue_wait for r in completed if r.queue_wait is not None]
            ),
            "prefill": summarize(
                [r.prefill for r in completed if r.prefill is not None]
            ),
            "decode": summarize([r.decode for r in completed if r.decode is not None]),
        },
    }


def _all_outcomes() -> frozenset[str]:
    from .records import OUTCOMES

    return OUTCOMES
