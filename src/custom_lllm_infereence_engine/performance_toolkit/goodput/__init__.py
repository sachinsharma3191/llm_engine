"""Goodput helpers. The rule and its arithmetic live in benchmarking.metrics and benchmarking.slo."""

from ..benchmarking.metrics import compute as compute_metrics
from ..benchmarking.slo import SLO

__all__ = ["SLO", "compute_metrics"]
