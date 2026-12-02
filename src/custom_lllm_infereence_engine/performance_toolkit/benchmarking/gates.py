"""Release gates. Missing or mismatched evidence is inconclusive, and inconclusive fails a release.

A performance gate compares the median over repeats with a baseline. It also
requires that the baseline measured the same workload fingerprints on the same
hardware, with enough repeats. Anything else is inconclusive.
"""

import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class Limit:
    """One gate on one metric. Lower-is-better metrics use max limits; throughput uses min."""

    workload: str
    metric: str  # e.g. "ttft.p95", "generated_tokens_per_s"
    max_relative: float | None = None  # current <= baseline * max_relative
    min_relative: float | None = (
        None  # current >= baseline * min_relative (higher is better)
    )
    max_absolute: float | None = (
        None  # current <= max_absolute (same unit as the metric)
    )


def read_metric(metrics: dict, path: str) -> float | None:
    if path in ("generated_tokens_per_s", "completed_rps", "goodput_rps"):
        section = "throughput" if path != "goodput_rps" else "goodput"
        return metrics[section][path]
    family, _, stat = path.partition(".")
    return metrics["latency_ms"][family][stat]


def parity_gate(parity: list[dict]) -> dict:
    statuses = [entry["status"] for entry in parity]
    if not statuses:
        return {
            "name": "parity",
            "status": "inconclusive",
            "detail": "no parity checks ran",
        }
    if "fail" in statuses:
        status = "fail"
    elif "inconclusive" in statuses:
        status = "inconclusive"
    else:
        status = "pass"
    return {
        "name": "parity",
        "status": status,
        "detail": f"{statuses.count('pass')}/{len(statuses)} checks pass",
    }


def performance_gates(
    *,
    current: dict[str, list[dict]],
    baseline: dict | None,
    limits: tuple[Limit, ...],
    hardware: dict,
    min_repeats: int,
) -> list[dict]:
    """``current`` maps workload name to one metrics dict per repeat."""
    if baseline is None:
        return [
            {
                "name": "performance",
                "status": "inconclusive",
                "detail": "no baseline supplied",
            }
        ]
    if any(
        baseline.get("hardware", {}).get(key) != value
        for key, value in hardware.items()
        if key in ("device", "torch", "platform")
    ):
        return [
            {
                "name": "performance",
                "status": "inconclusive",
                "detail": "baseline was measured on different hardware or runtime",
            }
        ]
    gates = []
    for limit in limits:
        label = f"{limit.workload}:{limit.metric}"
        runs = current.get(limit.workload, [])
        base_workload = next(
            (w for w in baseline.get("workloads", []) if w["name"] == limit.workload),
            None,
        )
        if base_workload is None:
            gates.append(
                {
                    "name": label,
                    "status": "inconclusive",
                    "detail": "baseline lacks this workload",
                }
            )
            continue
        if (
            len(runs) < min_repeats
            or baseline.get("run", {}).get("repeats", 0) < min_repeats
        ):
            gates.append(
                {
                    "name": label,
                    "status": "inconclusive",
                    "detail": f"fewer than {min_repeats} repeats",
                }
            )
            continue
        current_values = [read_metric(run, limit.metric) for run in runs]
        base_value = read_metric(base_workload["metrics"], limit.metric)
        if base_value is None or any(value is None for value in current_values):
            gates.append(
                {
                    "name": label,
                    "status": "inconclusive",
                    "detail": "metric unavailable",
                }
            )
            continue
        value = statistics.median(current_values)
        verdicts = []
        if limit.max_relative is not None:
            verdicts.append(value <= base_value * limit.max_relative)
        if limit.min_relative is not None:
            verdicts.append(value >= base_value * limit.min_relative)
        if limit.max_absolute is not None:
            verdicts.append(value <= limit.max_absolute)
        status = "pass" if verdicts and all(verdicts) else "fail"
        gates.append(
            {
                "name": label,
                "status": status,
                "detail": f"median {value:.3f} vs baseline {base_value:.3f}",
            }
        )
    return gates
