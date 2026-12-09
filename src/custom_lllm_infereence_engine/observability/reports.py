"""Operator reports computed from live registry samples and service state.

Pure arithmetic lives here: quantiles from cumulative buckets, histogram merges,
counter breakdowns and the insight rules. The serving layer calls ``build_report``
on the engine thread, so every value is one consistent read of the service.

Unknown values are ``None`` (rendered as a dash), never zero, so an empty window is
not mistaken for a healthy one.
"""

import time
from collections.abc import Callable

REPORT_NAMES: tuple[str, ...] = (
    "overview",
    "requests",
    "latency",
    "ttft",
    "tpot",
    "throughput",
    "rejections",
    "errors",
    "breaker",
    "slo",
    "capacity",
)

OUTCOMES = ("completed", "cancelled", "timeout", "failed")
REJECT_REASONS = ("queue_full", "breaker_open", "not_accepting", "invalid")
ERROR_KINDS = ("transient", "permanent", "transport", "worker")
# Kinds the engine actually produces today. "transport" and "worker" are reserved
# label values with no producer yet, so the UI shows them as not measured.
MEASURED_ERROR_KINDS = ("transient", "permanent")
BREAKER_STATES = ("closed", "open", "half_open")
QUANTILES = (("p50", 0.50), ("p90", 0.90), ("p95", 0.95), ("p99", 0.99))

# Insight thresholds. A burn of 1 spends the budget exactly over the SLO window.
BURN_WARNING = 2.0
BURN_CRITICAL = 14.4
SLOW_FIRST_TOKEN_SECONDS = 1.0
MIN_TTFT_SAMPLES = 10
REFUSAL_SHARE_WARNING = 0.05
KV_NEARLY_FULL = 0.90


def quantile(bounds, row, q: float):
    """Linear interpolation inside the bucket that holds the target rank.

    ``row`` holds cumulative counts per bound, then the total as its last entry.
    Ranks above the largest finite bound report that bound (the overflow bucket has no
    upper edge to interpolate toward).
    """
    total = row[-1]
    if total == 0:
        return None
    target = q * total
    previous_count = 0
    previous_bound = 0.0
    for index, bound in enumerate(bounds):
        count = row[index]
        if count >= target:
            in_bucket = count - previous_count
            fraction = (target - previous_count) / in_bucket if in_bucket else 1.0
            return previous_bound + (bound - previous_bound) * fraction
        previous_count = count
        previous_bound = bound
    return float(bounds[-1])


def histogram_view(hist, keep: Callable[[dict], bool] | None = None) -> dict:
    """Merge the rows of one histogram that match ``keep`` into a single view."""
    bounds = hist.buckets
    row = [0] * (len(bounds) + 1)
    total_seconds = 0.0
    for key, counts in hist.counts.items():
        labels = dict(zip(hist.labels, key))
        if keep is not None and not keep(labels):
            continue
        for index, value in enumerate(counts):
            row[index] += value
        total_seconds += hist.sums[key]
    count = row[-1]
    return {
        "count": count,
        "sum_seconds": total_seconds,
        "mean_seconds": (total_seconds / count) if count else None,
        "quantiles": {name: quantile(bounds, row, q) for name, q in QUANTILES},
        "buckets": [{"le": bound, "count": row[i]} for i, bound in enumerate(bounds)],
        "above_max_bucket": count - row[len(bounds) - 1],
    }


def counter_by_label(counter, label: str, values) -> dict[str, float]:
    """Sum a counter per value of one label. Every requested value appears, even at zero."""
    index = counter.labels.index(label)
    totals = {value: 0.0 for value in values}
    for key, amount in counter.samples.items():
        if key[index] in totals:
            totals[key[index]] += amount
    return totals


def _ints(values: dict[str, float]) -> dict[str, int]:
    return {name: int(value) for name, value in values.items()}


# ----------------------------------------------------------------------
# Sections: one builder per report. Each takes (service, stats) and returns a dict.
# ``stats`` is ``service.system_stats()``, read once per sample.
# ----------------------------------------------------------------------


def _requests(service, stats) -> dict:
    outcomes = counter_by_label(service.registry.get("engine_requests_total"), "outcome", OUTCOMES)
    refused = counter_by_label(service.registry.get("engine_rejected_total"), "reason", REJECT_REASONS)
    finished = int(sum(outcomes.values()))
    rejected = int(sum(refused.values()))
    completed = int(outcomes["completed"])
    return {
        "outcomes": {**_ints(outcomes), "rejected": rejected},
        "finished": finished,
        "attempted": finished + rejected,
        "completed_share": (completed / finished) if finished else None,
    }


def _latency(service, stats) -> dict:
    hist = service.registry.get("engine_request_seconds")
    return {
        "overall": histogram_view(hist),
        "by_outcome": {
            outcome: histogram_view(hist, keep=lambda labels, o=outcome: labels["outcome"] == o)
            for outcome in OUTCOMES
        },
    }


def _ttft(service, stats) -> dict:
    return histogram_view(service.registry.get("engine_ttft_seconds"))


def _tpot(service, stats) -> dict:
    return histogram_view(service.registry.get("engine_tpot_seconds"))


def _throughput(service, stats) -> dict:
    scheduler = stats["scheduler"]
    return {
        "tokens_total": scheduler["tokens_generated"],
        "prompt_tokens_total": int(
            sum(service.registry.get("engine_prompt_tokens_total").samples.values())
        ),
        "steps": scheduler["steps"],
        "admitted": scheduler["admitted"],
        "batch_size_mean": scheduler["batch_size_mean"],
        "batch_size_max": scheduler["batch_size_max"],
        "preemptions": scheduler["preemptions"],
    }


def _rejections(service, stats) -> dict:
    by_reason = counter_by_label(service.registry.get("engine_rejected_total"), "reason", REJECT_REASONS)
    return {"by_reason": _ints(by_reason), "total": int(sum(by_reason.values()))}


def _errors(service, stats) -> dict:
    kinds = counter_by_label(service.registry.get("engine_errors_total"), "kind", ERROR_KINDS)
    retries = sum(service.registry.get("engine_retries_total").samples.values())
    failures = counter_by_label(service.registry.get("engine_requests_total"), "outcome", OUTCOMES)["failed"]
    return {
        "by_kind": _ints(kinds),
        "measured_kinds": list(MEASURED_ERROR_KINDS),
        "retries": int(retries),
        "failures": int(failures),
    }


def _breaker(service, stats) -> dict:
    transitions = counter_by_label(
        service.registry.get("engine_breaker_transitions_total"), "state", BREAKER_STATES
    )
    return {
        "state": service.breaker_state.value,
        "transitions": _ints(transitions),
        "opened_count": int(transitions["open"]),
    }


def _slo(service, stats) -> dict:
    return service.slo.report()


def _capacity(service, stats) -> dict:
    kv = stats["kv"]
    return {
        "kv": {
            name: kv[name]
            for name in ("total", "active", "cached", "free", "block_size", "fragmentation")
        },
        "queue_depth": service.queue_depth(),
        "active_requests": service.active_requests(),
    }


BUILDERS: dict[str, Callable] = {
    "requests": _requests,
    "latency": _latency,
    "ttft": _ttft,
    "tpot": _tpot,
    "throughput": _throughput,
    "rejections": _rejections,
    "errors": _errors,
    "breaker": _breaker,
    "slo": _slo,
    "capacity": _capacity,
}


def collect(service) -> dict:
    """Every section, read once from the same service state."""
    stats = service.system_stats()
    return {name: build(service, stats) for name, build in BUILDERS.items()}


def insights(data: dict) -> list[dict]:
    """Plain-language findings from the section values. Quiet services get one ``ok`` line."""
    found: list[dict] = []

    def add(severity: str, title: str, detail: str) -> None:
        found.append({"severity": severity, "title": title, "detail": detail})

    if data["requests"]["attempted"] == 0:
        return [{"severity": "info", "title": "No traffic yet", "detail": "Send a request and the reports fill in."}]

    breaker = data["breaker"]["state"]
    if breaker == "open":
        add(
            "critical",
            "Circuit breaker is open",
            "Repeated engine failures are refusing new requests until the cooldown passes.",
        )
    elif breaker == "half_open":
        add("warning", "Circuit breaker is recovering", "The breaker is probing the engine with trial requests.")

    slo = data["slo"]
    for key, title in (("availability_burn", "Availability budget is burning"), ("latency_burn", "Latency budget is burning")):
        burn = slo.get(key)
        if burn is not None and burn >= BURN_WARNING:
            severity = "critical" if burn >= BURN_CRITICAL else "warning"
            add(severity, title, f"Spending the error budget {burn:.1f}× faster than the target allows.")

    ttft = data["ttft"]
    p95 = ttft["quantiles"]["p95"]
    if ttft["count"] >= MIN_TTFT_SAMPLES and p95 is not None and p95 >= SLOW_FIRST_TOKEN_SECONDS:
        add("warning", "First token is slow", f"p95 time to first token is {p95:.2f} s.")

    refused = data["rejections"]["total"]
    if refused:
        share = refused / data["requests"]["attempted"]
        if share >= REFUSAL_SHARE_WARNING:
            add("warning", "Requests are being refused", f"{share:.0%} of requests were refused at admission.")
        else:
            add("info", "Some requests were refused", f"{refused} refused at admission.")

    failures = data["errors"]["failures"]
    if failures > 0:
        add("warning", "Requests are failing", f"{failures} request(s) ended in an engine failure.")

    kv = data["capacity"]["kv"]
    if kv["total"] and kv["active"] / kv["total"] >= KV_NEARLY_FULL:
        add("warning", "KV cache nearly full", "Most KV blocks are pinned by live requests.")

    if not found:
        add("ok", "No problems detected", "Every checked signal is within its threshold.")
    return found


def _overview(sections: dict) -> dict:
    requests = sections["requests"]
    slo = sections["slo"]
    capacity = sections["capacity"]
    return {
        "headline": {
            "requests_finished": requests["finished"],
            "requests_attempted": requests["attempted"],
            "completed_share": requests["completed_share"],
            "tokens_total": sections["throughput"]["tokens_total"],
            "prompt_tokens_total": sections["throughput"]["prompt_tokens_total"],
            "latency_p95_seconds": sections["latency"]["overall"]["quantiles"]["p95"],
            "ttft_p95_seconds": sections["ttft"]["quantiles"]["p95"],
            "tpot_p50_seconds": sections["tpot"]["quantiles"]["p50"],
            "availability": slo["http_availability"],
            "availability_burn": slo["availability_burn"],
            "latency_burn": slo["latency_burn"],
            "breaker": sections["breaker"]["state"],
            "queue_depth": capacity["queue_depth"],
            "active_requests": capacity["active_requests"],
            "kv_active": capacity["kv"]["active"],
            "kv_total": capacity["kv"]["total"],
        },
        "insights": insights(sections),
    }


def build_report(service, name: str, model_id: str, now: float | None = None) -> dict:
    """One report, stamped with the model it describes and the time it was sampled.

    Raises KeyError for a name outside ``REPORT_NAMES``; callers check first.
    """
    if name not in REPORT_NAMES:
        raise KeyError(name)
    sections = collect(service)
    body = _overview(sections) if name == "overview" else sections[name]
    return {
        "report": name,
        "model": model_id,
        "sampled_at": time.time() if now is None else now,
        **body,
    }


def backend_sample(report: dict) -> dict:
    """The compact line written to the backend history file, from an overview report."""
    head = report["headline"]
    severities = [item["severity"] for item in report["insights"]]
    return {
        "t": report["sampled_at"],
        "layer": "backend",
        "model": report["model"],
        "finished": head["requests_finished"],
        "attempted": head["requests_attempted"],
        "tokens": head["tokens_total"],
        "prompt_tokens": head["prompt_tokens_total"],
        "queue": head["queue_depth"],
        "active": head["active_requests"],
        "kv_active": head["kv_active"],
        "kv_total": head["kv_total"],
        "breaker": head["breaker"],
        "availability": head["availability"],
        "burn_availability": head["availability_burn"],
        "burn_latency": head["latency_burn"],
        "latency_p95": head["latency_p95_seconds"],
        "ttft_p95": head["ttft_p95_seconds"],
        "tpot_p50": head["tpot_p50_seconds"],
        "critical": severities.count("critical"),
        "warning": severities.count("warning"),
    }
