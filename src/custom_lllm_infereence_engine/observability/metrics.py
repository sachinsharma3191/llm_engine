"""Minimal metrics registry with fixed, low-cardinality label sets.

Label names are declared with each metric, and label values must come from an
allowed set. Request IDs, prompts and other per-request values can never become
labels, so the number of series is bounded by configuration, not by traffic.
"""

import time
from dataclasses import dataclass, field

ALLOWED_VALUES: dict[str, frozenset[str]] = {
    "outcome": frozenset({"completed", "cancelled", "timeout", "failed", "rejected"}),
    "reason": frozenset(
        {
            "queue_full",
            "invalid",
            "not_accepting",
            "eos",
            "length",
            "cancelled",
            "timeout",
            "drain_timeout",
            "restarted",
            "error",
            "transient",
            "retried",
            "breaker_open",
            "ok",
            "overloaded",
            "draining",
            "engine_error",
            "partial_stream",
            "client_cancelled",
            "invalid",
            "switching_model",
            "upstream_unreachable",
            "upstream_stream_failed",
        }
    ),
    "sli": frozenset({"good", "bad", "excluded"}),
    "phase": frozenset({"prefill", "decode", "mixed"}),
    "export": frozenset({"sent", "dropped", "failed"}),
    "kind": frozenset({"transient", "permanent", "transport", "worker"}),
    "state": frozenset({"closed", "open", "half_open"}),
    # Gateway routes and response classes. Fixed sets, so a path never becomes a label.
    "route": frozenset(
        {
            "completions",
            "chat",
            "chat_end",
            "models",
            "catalog",
            "status",
            "metrics",
            "reports",
            "history",
            "health",
            "admin",
            "other",
        }
    ),
    "status_class": frozenset({"1xx", "2xx", "3xx", "4xx", "5xx"}),
}


class MetricError(ValueError):
    pass


def _check_labels(declared: tuple[str, ...], labels: dict[str, str]) -> tuple[str, ...]:
    if set(labels) != set(declared):
        raise MetricError(
            f"labels must be exactly {sorted(declared)}, got {sorted(labels)}"
        )
    for name, value in labels.items():
        allowed = ALLOWED_VALUES.get(name)
        if allowed is None or value not in allowed:
            raise MetricError(f"label {name}={value!r} is not in the allowed set")
    return tuple(labels[name] for name in declared)


@dataclass
class _Metric:
    name: str
    help: str
    labels: tuple[str, ...]
    samples: dict[tuple[str, ...], float] = field(default_factory=dict)


class Counter(_Metric):
    kind = "counter"

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        if amount < 0:
            raise MetricError("counters only go up")
        key = _check_labels(self.labels, labels)
        self.samples[key] = self.samples.get(key, 0.0) + amount


class Gauge(_Metric):
    kind = "gauge"

    def set(self, value: float, **labels: str) -> None:
        self.samples[_check_labels(self.labels, labels)] = float(value)


class Histogram:
    kind = "histogram"

    def __init__(
        self,
        name: str,
        help: str,
        buckets: tuple[float, ...],
        labels: tuple[str, ...] = (),
    ) -> None:
        if list(buckets) != sorted(buckets) or not buckets:
            raise MetricError("buckets must be non-empty and ascending")
        self.name = name
        self.help = help
        self.labels = labels
        self.buckets = buckets
        self.counts: dict[tuple[str, ...], list[int]] = {}
        self.sums: dict[tuple[str, ...], float] = {}
        # The latest exemplar per series and bucket: (value, labels, unix time).
        self.exemplars: dict[tuple[str, ...], dict[int, tuple[float, dict, float]]] = {}

    def observe(self, value: float, *, exemplar: dict[str, str] | None = None, **labels: str) -> None:
        key = _check_labels(self.labels, labels)
        row = self.counts.setdefault(key, [0] * (len(self.buckets) + 1))
        for index, bound in enumerate(self.buckets):
            if value <= bound:
                row[index] += 1
        row[-1] += 1
        self.sums[key] = self.sums.get(key, 0.0) + value
        if exemplar:
            bucket = next(
                (i for i, bound in enumerate(self.buckets) if value <= bound),
                len(self.buckets),
            )
            self.exemplars.setdefault(key, {})[bucket] = (value, dict(exemplar), time.time())

    @property
    def samples(self) -> dict:
        return self.counts


class Registry:

    def __init__(self) -> None:
        self._metrics: dict[str, object] = {}

    def _register(self, metric):
        if metric.name in self._metrics:
            raise MetricError(f"{metric.name} is already registered")
        self._metrics[metric.name] = metric
        return metric

    def counter(self, name: str, help: str, labels: tuple[str, ...] = ()) -> Counter:
        return self._register(Counter(name, help, labels))

    def gauge(self, name: str, help: str, labels: tuple[str, ...] = ()) -> Gauge:
        return self._register(Gauge(name, help, labels))

    def histogram(
        self,
        name: str,
        help: str,
        buckets: tuple[float, ...],
        labels: tuple[str, ...] = (),
    ) -> Histogram:
        return self._register(Histogram(name, help, buckets, labels))

    def get(self, name: str):
        """The registered metric with this name. Raises KeyError if it was never registered."""
        return self._metrics[name]

    def series_count(self) -> int:
        total = 0
        for metric in self._metrics.values():
            total += len(
                metric.counts if metric.kind == "histogram" else metric.samples
            )
        return total

    OPENMETRICS_CONTENT_TYPE = "application/openmetrics-text; version=1.0.0; charset=utf-8"
    TEXT_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

    def render(self, *, openmetrics: bool = False) -> str:
        """Prometheus text exposition, or OpenMetrics when a scraper asks for exemplars."""
        lines = []
        for metric in self._metrics.values():
            family = metric.name
            if openmetrics and metric.kind == "counter" and family.endswith("_total"):
                # OpenMetrics names the family without _total; the samples keep it.
                family = family[: -len("_total")]
            lines.append(f"# HELP {family} {metric.help}")
            lines.append(f"# TYPE {family} {metric.kind}")
            if metric.kind == "histogram":
                for key, row in sorted(metric.counts.items()):
                    base = dict(zip(metric.labels, key))
                    exemplars = metric.exemplars.get(key, {}) if openmetrics else {}
                    for index, bound in enumerate(metric.buckets):
                        lines.append(
                            _with_exemplar(
                                _line(
                                    f"{metric.name}_bucket",
                                    {**base, "le": _num(bound)},
                                    row[index],
                                ),
                                exemplars.get(index),
                            )
                        )
                    lines.append(
                        _with_exemplar(
                            _line(f"{metric.name}_bucket", {**base, "le": "+Inf"}, row[-1]),
                            exemplars.get(len(metric.buckets)),
                        )
                    )
                    lines.append(_line(f"{metric.name}_sum", base, metric.sums[key]))
                    lines.append(_line(f"{metric.name}_count", base, row[-1]))
            else:
                for key, value in sorted(metric.samples.items()):
                    lines.append(
                        _line(metric.name, dict(zip(metric.labels, key)), value)
                    )
        if openmetrics:
            lines.append("# EOF")
        return "\n".join(lines) + "\n"


def _num(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(value)


def _line(name: str, labels: dict, value) -> str:
    rendered = ",".join(f'{k}="{v}"' for k, v in labels.items())
    suffix = f"{{{rendered}}}" if rendered else ""
    number = _num(value) if isinstance(value, (int, float)) else str(value)
    return f"{name}{suffix} {number}"


def _with_exemplar(line: str, exemplar) -> str:
    """Append an OpenMetrics exemplar to a bucket line: ``# {labels} value timestamp``."""
    if exemplar is None:
        return line
    value, labels, stamp = exemplar
    pairs = ",".join(f'{k}="{v}"' for k, v in labels.items())
    return f"{line} # {{{pairs}}} {value!r} {stamp:.3f}"
