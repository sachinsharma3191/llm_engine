"""Q10.11: how quantization changes a model's output distribution.

Weight reconstruction error cannot establish model quality. A format can
reproduce every weight to within a thousandth and still reorder the top
tokens, because a logit is a sum over thousands of weights and the errors do
not have to cancel; equally, a format with visibly worse weight error can
leave the output ranking untouched. The only way to know is to run both
models on identical inputs and compare what comes out.

This module compares two logits tensors. It does not run models — that is
``model_evaluation`` — and it makes no claim about *why* two outputs differ.

Global against per-position
---------------------------
Every metric here exists in two forms and they are not interchangeable:

* A **global** metric treats all evaluated positions as one pooled
  population. Global RMSE is ``sqrt(sum(d^2) / n)`` over every element of
  every position.
* A **per-position** metric is computed within each position and then
  summarized across positions, giving a mean, median, P95 and maximum.

For MAE the two means coincide *mathematically*, because every position has
the same vocabulary width; in practice they differ in the last couple of
digits, because the global figure accumulates in float64 while the
per-position summary averages float32 per-position means. For RMSE, relative
L2 and cosine similarity they differ substantively: a single badly
reconstructed position dominates the global figures while barely moving the
median. Both are reported, labelled, and never silently substituted for one
another.

Accumulating a global RMSE as the mean of per-position RMSEs is wrong and is
the specific error this accumulator is shaped to avoid: squared-error sums
and element counts are accumulated, and the root is taken once at the end.

Streaming
---------
Qwen2.5-0.5B's vocabulary is 151,936 wide, so one float32 logits tensor for
128 positions is 74 MiB and a reference/candidate pair with log-probability
temporaries is several times that. Positions are therefore processed in
chunks and only scalars are accumulated. Per-position scalars *are* retained
by default, because exact percentiles need them — that is 8 bytes per
position against 600 KiB per position of logits, so the trade is heavily
favourable and is documented rather than assumed.

What chunking does and does not do: it bounds the *metric* computation's
temporaries. It does nothing about the logits tensor the model already
produced, which is allocated in full by the forward pass before this module
sees it.
"""

import math
from dataclasses import dataclass, field
from enum import Enum

import torch

from custom_lllm_infereence_engine.engine.evaluation import (
    distributions,
    positions as positions_module,
)
from custom_lllm_infereence_engine.engine.evaluation.positions import (
    PositionPlan,
    PositionSelection,
)
from custom_lllm_infereence_engine.performance_toolkit.instrumentation.latency import (
    percentile,
)

LN_2 = distributions.LN_2

# Default top-K values. 1 is included so overlap@1 can be checked against
# top-1 agreement, which must match by construction.
DEFAULT_TOP_K: tuple[int, ...] = (1, 5, 10, 20, 50)

# KL and JSD are non-negative in exact arithmetic. In floating point a pair
# of identical distributions can give a tiny negative, because the summands
# are differences of nearly equal logarithms. Anything within this bound is
# treated as zero and counted; anything beyond it is reported unchanged,
# because a materially negative divergence means something is wrong and
# clamping it would hide that.
ROUNDOFF_TOLERANCE = 1e-6


class DivergenceMetric(str, Enum):
    """The metrics that can be requested."""

    MAE = "mae"
    MAX_ABSOLUTE = "max_absolute"
    RMSE = "rmse"
    RELATIVE_L2 = "relative_l2"
    COSINE = "cosine_similarity"
    FORWARD_KL = "forward_kl"
    REVERSE_KL = "reverse_kl"
    JENSEN_SHANNON = "jensen_shannon"
    TOP1_AGREEMENT = "top1_agreement"
    TOPK_OVERLAP = "topk_overlap"


# The error metrics need no probabilities; the divergence ones do.
LOGIT_SPACE_METRICS = frozenset(
    {
        DivergenceMetric.MAE,
        DivergenceMetric.MAX_ABSOLUTE,
        DivergenceMetric.RMSE,
        DivergenceMetric.RELATIVE_L2,
        DivergenceMetric.COSINE,
    }
)

PROBABILITY_METRICS = frozenset(
    {
        DivergenceMetric.FORWARD_KL,
        DivergenceMetric.REVERSE_KL,
        DivergenceMetric.JENSEN_SHANNON,
    }
)

RANKING_METRICS = frozenset(
    {
        DivergenceMetric.TOP1_AGREEMENT,
        DivergenceMetric.TOPK_OVERLAP,
    }
)

ALL_METRICS = frozenset(DivergenceMetric)


@dataclass(frozen=True)
class LogitsDivergenceConfig:
    """What to compute, how precisely, and how much to keep."""

    metrics: frozenset = ALL_METRICS

    top_k: tuple[int, ...] = DEFAULT_TOP_K

    # Positions per chunk. None computes in one pass, which is fine for a
    # small tensor and inadvisable for a real one.
    chunk_size: int | None = 256

    # Dtype for the elementwise metric computation. None resolves from the
    # input: 16-bit is promoted to float32.
    metric_dtype: torch.dtype | None = None

    # Dtype for the running scalar sums. float64 where the device has it,
    # because a sum over 10^7 terms in float32 loses significance.
    accumulation_dtype: torch.dtype | None = None

    # Per-position scalars, needed for median and P95. Cheap.
    retain_per_position: bool = True

    # Top-1 and top-K token ids per position. Expensive; opt in.
    retain_token_ids: bool = False

    # sqrt(JSD), which is a metric in the mathematical sense where JSD is
    # not.
    jensen_shannon_distance: bool = False

    roundoff_tolerance: float = ROUNDOFF_TOLERANCE

    def __post_init__(self):

        object.__setattr__(
            self,
            "metrics",
            frozenset(DivergenceMetric(metric) for metric in self.metrics),
        )

        if not self.metrics:
            raise ValueError(
                "No metrics requested. Pass at least one DivergenceMetric."
            )

        top_k = tuple(self.top_k)

        for value in top_k:

            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(
                    f"top_k values must be integers, got {value!r}"
                )

            if value < 1:
                raise ValueError(
                    f"top_k values must be at least 1, got {value}"
                )

        object.__setattr__(self, "top_k", tuple(sorted(set(top_k))))

        if self.chunk_size is not None:

            if (
                not isinstance(self.chunk_size, int)
                or isinstance(self.chunk_size, bool)
                or self.chunk_size < 1
            ):
                raise ValueError(
                    f"chunk_size must be a positive integer or None, got "
                    f"{self.chunk_size!r}"
                )

        if self.roundoff_tolerance < 0:
            raise ValueError("roundoff_tolerance cannot be negative")

    @property
    def wants_probabilities(self) -> bool:
        return bool(self.metrics & PROBABILITY_METRICS)

    @property
    def wants_ranking(self) -> bool:
        return bool(self.metrics & RANKING_METRICS)

    @property
    def max_top_k(self) -> int:
        return max(self.top_k) if self.top_k else 1

    def wants(self, metric: DivergenceMetric) -> bool:
        return metric in self.metrics

    def as_dict(self) -> dict:
        return {
            "metrics": sorted(metric.value for metric in self.metrics),
            "top_k": list(self.top_k),
            "chunk_size": self.chunk_size,
            "metric_dtype": (
                str(self.metric_dtype) if self.metric_dtype else None
            ),
            "accumulation_dtype": (
                str(self.accumulation_dtype)
                if self.accumulation_dtype
                else None
            ),
            "retain_per_position": self.retain_per_position,
            "retain_token_ids": self.retain_token_ids,
            "jensen_shannon_distance": self.jensen_shannon_distance,
            "roundoff_tolerance": self.roundoff_tolerance,
        }


@dataclass(frozen=True)
class TokenPositionStatistics:
    """A per-position metric, summarized across positions.

    Percentiles are nearest-rank, using the engine's own ``percentile``, so
    every reported value was observed at some position rather than
    interpolated between two.
    """

    name: str
    count: int

    mean: float | None
    median: float | None
    p95: float | None
    minimum: float | None
    maximum: float | None

    # Positions where the metric was undefined, excluded from the summary
    # above rather than substituted with a number.
    undefined_count: int = 0

    @property
    def is_empty(self) -> bool:
        return self.count == 0

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "count": self.count,
            "mean": self.mean,
            "median": self.median,
            "p95": self.p95,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "undefined_count": self.undefined_count,
        }


def summarize_positions(
    name: str,
    values: torch.Tensor | None,
    undefined_count: int = 0,
) -> TokenPositionStatistics:
    """Summarize retained per-position scalars."""

    if values is None or values.numel() == 0:
        return TokenPositionStatistics(
            name=name,
            count=0,
            mean=None,
            median=None,
            p95=None,
            minimum=None,
            maximum=None,
            undefined_count=undefined_count,
        )

    finite = values[torch.isfinite(values)]

    samples = finite.detach().cpu().tolist()

    if not samples:
        return TokenPositionStatistics(
            name=name,
            count=0,
            mean=None,
            median=None,
            p95=None,
            minimum=None,
            maximum=None,
            undefined_count=undefined_count + int(values.numel()),
        )

    return TokenPositionStatistics(
        name=name,
        count=len(samples),
        mean=sum(samples) / len(samples),
        median=percentile(samples, 50.0),
        p95=percentile(samples, 95.0),
        minimum=min(samples),
        maximum=max(samples),
        undefined_count=undefined_count + int(values.numel()) - len(samples),
    )


# ---------------------------------------------------------------------------
# Streaming accumulator
# ---------------------------------------------------------------------------

class LogitsDivergenceAccumulator:
    """Running sums over evaluated positions.

    Holds scalars, never logits. Every global metric is derived from sums
    that are associative, so the result does not depend on the chunk size —
    which the tests assert rather than assume.
    """

    def __init__(
        self,
        config: LogitsDivergenceConfig,
        device: torch.device,
        accumulation_dtype: torch.dtype,
        batch_size: int,
        vocabulary_size: int,
    ):
        self.config = config
        self.device = device
        self.accumulation_dtype = accumulation_dtype
        self.batch_size = batch_size
        self.vocabulary_size = vocabulary_size

        zero = lambda: torch.zeros((), dtype=accumulation_dtype, device=device)
        per_sequence = lambda: torch.zeros(
            batch_size, dtype=accumulation_dtype, device=device
        )

        # --- logit-space sums -----------------------------------------
        self.absolute_sum = zero()
        self.squared_sum = zero()
        self.reference_squared_sum = zero()
        self.candidate_squared_sum = zero()
        self.dot_sum = zero()
        self.element_count = 0

        self.max_absolute = zero()

        self.absolute_sum_by_sequence = per_sequence()
        self.squared_sum_by_sequence = per_sequence()
        self.reference_squared_by_sequence = per_sequence()
        self.candidate_squared_by_sequence = per_sequence()
        self.dot_by_sequence = per_sequence()
        self.element_count_by_sequence = torch.zeros(
            batch_size, dtype=torch.long, device=device
        )

        # --- divergence sums ------------------------------------------
        self.forward_kl_sum = zero()
        self.reverse_kl_sum = zero()
        self.jensen_shannon_sum = zero()

        self.forward_kl_by_sequence = per_sequence()
        self.reverse_kl_by_sequence = per_sequence()
        self.jensen_shannon_by_sequence = per_sequence()

        # --- ranking counts -------------------------------------------
        self.top1_matches = 0

        self.topk_overlap_sum = {k: 0.0 for k in config.top_k}

        self.reference_top1_confidence_sum = zero()
        self.candidate_top1_confidence_sum = zero()
        self.candidate_at_reference_top1_sum = zero()
        self.reference_margin_sum = zero()

        # --- counters --------------------------------------------------
        self.position_count = 0

        self.cosine_undefined = 0
        self.relative_l2_undefined = 0

        self.roundoff_clamped = 0
        self.worst_negative_divergence = 0.0

        self.jensen_shannon_bound_violations = 0

        # --- retained per-position scalars ------------------------------
        self._retained: dict[str, list[torch.Tensor]] = {}

        self._token_ids: dict[str, list[torch.Tensor]] = {}

    # ------------------------------------------------------------------
    # Retention
    # ------------------------------------------------------------------

    def _retain(self, name: str, values: torch.Tensor) -> None:

        if not self.config.retain_per_position:
            return

        self._retained.setdefault(name, []).append(
            values.detach().to(self.accumulation_dtype)
        )

    def retained(self, name: str) -> torch.Tensor | None:

        chunks = self._retained.get(name)

        if not chunks:
            return None

        return torch.cat(chunks)

    def _retain_ids(self, name: str, values: torch.Tensor) -> None:

        if not self.config.retain_token_ids:
            return

        self._token_ids.setdefault(name, []).append(values.detach().cpu())

    def token_ids(self, name: str) -> list | None:

        chunks = self._token_ids.get(name)

        if not chunks:
            return None

        return torch.cat(chunks).tolist()

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    @torch.no_grad()
    def update(
        self,
        reference: torch.Tensor,
        candidate: torch.Tensor,
        sequence_index: torch.Tensor,
    ) -> None:
        """Fold one chunk of positions into the running sums.

        ``reference`` and ``candidate`` are ``[positions, vocabulary]`` in
        the metric dtype; ``sequence_index`` says which sequence each
        position belongs to, for per-sequence aggregation.
        """

        config = self.config

        count = reference.shape[0]

        if count == 0:
            return

        self.position_count += count

        accumulate = self.accumulation_dtype

        if config.metrics & LOGIT_SPACE_METRICS:
            self._update_logit_space(
                reference, candidate, sequence_index, accumulate
            )

        if config.wants_probabilities:
            self._update_divergences(
                reference, candidate, sequence_index, accumulate
            )

        if config.wants_ranking:
            self._update_ranking(reference, candidate, accumulate)

    def _update_logit_space(
        self, reference, candidate, sequence_index, accumulate
    ) -> None:

        difference = reference - candidate

        absolute = difference.abs()

        squared = difference * difference

        # Per-element sums, in the accumulation dtype so a long run does not
        # lose significance.
        self.absolute_sum += absolute.sum(dtype=accumulate)
        self.squared_sum += squared.sum(dtype=accumulate)

        self.reference_squared_sum += (reference * reference).sum(
            dtype=accumulate
        )
        self.candidate_squared_sum += (candidate * candidate).sum(
            dtype=accumulate
        )
        self.dot_sum += (reference * candidate).sum(dtype=accumulate)

        self.element_count += reference.numel()

        chunk_max = absolute.max().to(accumulate)

        self.max_absolute = torch.maximum(self.max_absolute, chunk_max)

        # Per-sequence sums.
        self.absolute_sum_by_sequence.index_add_(
            0, sequence_index, absolute.sum(dim=-1).to(accumulate)
        )
        self.squared_sum_by_sequence.index_add_(
            0, sequence_index, squared.sum(dim=-1).to(accumulate)
        )
        self.reference_squared_by_sequence.index_add_(
            0,
            sequence_index,
            (reference * reference).sum(dim=-1).to(accumulate),
        )
        self.candidate_squared_by_sequence.index_add_(
            0,
            sequence_index,
            (candidate * candidate).sum(dim=-1).to(accumulate),
        )
        self.dot_by_sequence.index_add_(
            0,
            sequence_index,
            (reference * candidate).sum(dim=-1).to(accumulate),
        )
        self.element_count_by_sequence.index_add_(
            0,
            sequence_index,
            torch.full_like(sequence_index, reference.shape[-1]),
        )

        # --- per-position scalars --------------------------------------
        width = reference.shape[-1]

        self._retain("mae", absolute.mean(dim=-1))

        self._retain("max_absolute", absolute.max(dim=-1).values)

        self._retain("rmse", squared.mean(dim=-1).sqrt())

        reference_norm = (reference * reference).sum(dim=-1).sqrt()
        candidate_norm = (candidate * candidate).sum(dim=-1).sqrt()
        difference_norm = squared.sum(dim=-1).sqrt()

        if self.config.wants(DivergenceMetric.RELATIVE_L2):

            relative = torch.where(
                reference_norm > 0,
                difference_norm / reference_norm,
                torch.where(
                    difference_norm > 0,
                    torch.full_like(reference_norm, float("inf")),
                    torch.zeros_like(reference_norm),
                ),
            )

            self.relative_l2_undefined += 0

            self._retain("relative_l2", relative)

        if self.config.wants(DivergenceMetric.COSINE):

            defined = (reference_norm > 0) & (candidate_norm > 0)

            cosine = torch.where(
                defined,
                self.dot_per_position(reference, candidate)
                / (reference_norm * candidate_norm).clamp_min(
                    torch.finfo(reference.dtype).tiny
                ),
                torch.full_like(reference_norm, float("nan")),
            )

            self.cosine_undefined += int((~defined).sum().item())

            self._retain("cosine_similarity", cosine)

    @staticmethod
    def dot_per_position(reference, candidate):
        return (reference * candidate).sum(dim=-1)

    def _update_divergences(
        self, reference, candidate, sequence_index, accumulate
    ) -> None:
        """KL and JSD, computed in log space over the full vocabulary.

        Every position is normalized across the whole vocabulary before any
        divergence is taken. Normalizing a vocabulary *chunk* independently
        would produce distributions that are not the model's, so the
        vocabulary axis is never split here.
        """

        config = self.config

        log_p = distributions.log_softmax(reference)
        log_q = distributions.log_softmax(candidate)

        probability_p = log_p.exp()
        probability_q = log_q.exp()

        if config.wants(DivergenceMetric.FORWARD_KL):

            forward = (probability_p * (log_p - log_q)).sum(dim=-1)

            forward = self._clamp_roundoff(forward)

            self.forward_kl_sum += forward.sum(dtype=accumulate)

            self.forward_kl_by_sequence.index_add_(
                0, sequence_index, forward.to(accumulate)
            )

            self._retain("forward_kl", forward)

        if config.wants(DivergenceMetric.REVERSE_KL):

            reverse = (probability_q * (log_q - log_p)).sum(dim=-1)

            reverse = self._clamp_roundoff(reverse)

            self.reverse_kl_sum += reverse.sum(dtype=accumulate)

            self.reverse_kl_by_sequence.index_add_(
                0, sequence_index, reverse.to(accumulate)
            )

            self._retain("reverse_kl", reverse)

        if config.wants(DivergenceMetric.JENSEN_SHANNON):

            log_m = distributions.log_midpoint(log_p, log_q)

            jensen = 0.5 * (probability_p * (log_p - log_m)).sum(dim=-1) + (
                0.5 * (probability_q * (log_q - log_m)).sum(dim=-1)
            )

            jensen = self._clamp_roundoff(jensen)

            over = (jensen > LN_2 + self.config.roundoff_tolerance).sum()

            self.jensen_shannon_bound_violations += int(over.item())

            self.jensen_shannon_sum += jensen.sum(dtype=accumulate)

            self.jensen_shannon_by_sequence.index_add_(
                0, sequence_index, jensen.to(accumulate)
            )

            self._retain("jensen_shannon", jensen)

    def _clamp_roundoff(self, values: torch.Tensor) -> torch.Tensor:
        """Zero a tiny negative divergence; leave a real one alone.

        KL and JSD are non-negative, and a pair of identical distributions
        produces a value on the order of the dtype's epsilon with either
        sign. Clamping everything to zero would also hide a materially
        negative value, which can only mean a bug, so only values within the
        tolerance are moved and the count is reported.
        """

        tolerance = self.config.roundoff_tolerance

        negative = values < 0

        if not bool(negative.any().item()):
            return values

        worst = float(values.min().item())

        self.worst_negative_divergence = min(
            self.worst_negative_divergence, worst
        )

        small = negative & (values > -tolerance)

        self.roundoff_clamped += int(small.sum().item())

        return torch.where(small, torch.zeros_like(values), values)

    def _update_ranking(self, reference, candidate, accumulate) -> None:
        """Top-1 agreement and top-K overlap, with deterministic ties.

        ``argsort(..., stable=True)`` rather than ``topk``: topk's index
        order for tied values is not specified and differs between backends,
        so a tie could change the reported agreement depending on the
        device. A stable descending sort keeps the original order among
        equals, which means the lower token id wins — a rule that is
        arbitrary but fixed, documented, and identical on CPU and MPS.
        """

        config = self.config

        width = reference.shape[-1]

        # The top-1/top-2 margin needs two columns even when the only
        # requested overlap is K = 1, so the sort is widened rather than
        # the margin silently skipped.
        wanted = config.max_top_k

        if config.wants(DivergenceMetric.TOP1_AGREEMENT) and width >= 2:
            wanted = max(wanted, 2)

        k = min(wanted, width)

        reference_order = torch.argsort(
            reference, dim=-1, descending=True, stable=True
        )[..., :k]

        candidate_order = torch.argsort(
            candidate, dim=-1, descending=True, stable=True
        )[..., :k]

        if config.wants(DivergenceMetric.TOP1_AGREEMENT):

            reference_top1 = reference_order[..., 0]
            candidate_top1 = candidate_order[..., 0]

            matches = reference_top1 == candidate_top1

            self.top1_matches += int(matches.sum().item())

            self._retain("top1_match", matches.to(reference.dtype))

            self._retain_ids("reference_top1", reference_top1)
            self._retain_ids("candidate_top1", candidate_top1)

            # Confidences, which say whether a disagreement was close.
            log_p = distributions.log_softmax(reference)
            log_q = distributions.log_softmax(candidate)

            reference_confidence = log_p.gather(
                -1, reference_top1.unsqueeze(-1)
            ).squeeze(-1).exp()

            candidate_confidence = log_q.gather(
                -1, candidate_top1.unsqueeze(-1)
            ).squeeze(-1).exp()

            candidate_at_reference = log_q.gather(
                -1, reference_top1.unsqueeze(-1)
            ).squeeze(-1).exp()

            self.reference_top1_confidence_sum += reference_confidence.sum(
                dtype=accumulate
            )
            self.candidate_top1_confidence_sum += candidate_confidence.sum(
                dtype=accumulate
            )
            self.candidate_at_reference_top1_sum += (
                candidate_at_reference.sum(dtype=accumulate)
            )

            self._retain("reference_top1_confidence", reference_confidence)
            self._retain("candidate_top1_confidence", candidate_confidence)
            self._retain(
                "candidate_at_reference_top1", candidate_at_reference
            )

            # The reference's own top-1 against top-2 logit margin: a small
            # margin means the ranking was never robust, so a disagreement
            # there says less about the format than a disagreement at a
            # confident position.
            if width >= 2 and reference_order.shape[-1] >= 2:

                top_two = reference.gather(-1, reference_order[..., :2])

                margin = top_two[..., 0] - top_two[..., 1]

                self.reference_margin_sum += margin.sum(dtype=accumulate)

                self._retain("reference_top1_margin", margin)

        if config.wants(DivergenceMetric.TOPK_OVERLAP):

            for requested in config.top_k:

                effective = min(requested, width)

                reference_set = reference_order[..., :effective]
                candidate_set = candidate_order[..., :effective]

                overlap = _row_intersection_size(
                    reference_set, candidate_set
                )

                fraction = overlap.to(reference.dtype) / effective

                self.topk_overlap_sum[requested] += float(
                    fraction.sum(dtype=accumulate).item()
                )

                self._retain(f"overlap_at_{requested}", fraction)

                if config.retain_token_ids:
                    self._retain_ids(
                        f"reference_top_{requested}", reference_set
                    )
                    self._retain_ids(
                        f"candidate_top_{requested}", candidate_set
                    )

    # ------------------------------------------------------------------
    # Derived global values
    # ------------------------------------------------------------------

    @property
    def global_mae(self) -> float | None:

        if not self.element_count:
            return None

        return float(self.absolute_sum.item()) / self.element_count

    @property
    def global_rmse(self) -> float | None:
        """sqrt(sum of squares / count), taken once at the end.

        Not the mean of per-position RMSEs, which would weight a position
        with a large error the same as one with a small error and is simply
        a different quantity.
        """

        if not self.element_count:
            return None

        return math.sqrt(float(self.squared_sum.item()) / self.element_count)

    @property
    def global_relative_l2(self) -> float | None:
        """norm(difference) / norm(reference) over all evaluated elements.

        Preserves the engine's Q10.4 convention: zero when both are zero,
        infinity when the reference is zero and the difference is not.
        """

        if not self.element_count:
            return None

        difference_norm = math.sqrt(float(self.squared_sum.item()))
        reference_norm = math.sqrt(float(self.reference_squared_sum.item()))

        if reference_norm == 0.0:
            return 0.0 if difference_norm == 0.0 else math.inf

        return difference_norm / reference_norm

    @property
    def global_cosine(self) -> float | None:
        """Cosine over the pooled vector of all evaluated positions.

        None when either pooled norm is zero, which is undefined rather than
        zero or one.
        """

        if not self.element_count:
            return None

        reference_norm = math.sqrt(float(self.reference_squared_sum.item()))
        candidate_norm = math.sqrt(float(self.candidate_squared_sum.item()))

        if reference_norm == 0.0 or candidate_norm == 0.0:
            return None

        return float(self.dot_sum.item()) / (reference_norm * candidate_norm)

    def _mean(self, total: torch.Tensor) -> float | None:

        if not self.position_count:
            return None

        return float(total.item()) / self.position_count

    @property
    def top1_agreement(self) -> float | None:

        if not self.position_count:
            return None

        return self.top1_matches / self.position_count

    def per_sequence(self) -> list[dict]:
        """One row per sequence that contributed a position."""

        counts = self.element_count_by_sequence.tolist()

        rows = []

        for index, element_count in enumerate(counts):

            if not element_count:
                continue

            squared = float(self.squared_sum_by_sequence[index].item())
            reference_squared = float(
                self.reference_squared_by_sequence[index].item()
            )
            candidate_squared = float(
                self.candidate_squared_by_sequence[index].item()
            )
            dot = float(self.dot_by_sequence[index].item())

            reference_norm = math.sqrt(reference_squared)
            candidate_norm = math.sqrt(candidate_squared)

            rows.append(
                {
                    "sequence": index,
                    "elements": element_count,
                    "mae": float(
                        self.absolute_sum_by_sequence[index].item()
                    )
                    / element_count,
                    "rmse": math.sqrt(squared / element_count),
                    "relative_l2": (
                        math.sqrt(squared) / reference_norm
                        if reference_norm > 0
                        else (0.0 if squared == 0 else math.inf)
                    ),
                    "cosine_similarity": (
                        dot / (reference_norm * candidate_norm)
                        if reference_norm > 0 and candidate_norm > 0
                        else None
                    ),
                    "forward_kl": float(
                        self.forward_kl_by_sequence[index].item()
                    ),
                    "reverse_kl": float(
                        self.reverse_kl_by_sequence[index].item()
                    ),
                    "jensen_shannon": float(
                        self.jensen_shannon_by_sequence[index].item()
                    ),
                }
            )

        return rows


def _row_intersection_size(
    first: torch.Tensor,
    second: torch.Tensor,
) -> torch.Tensor:
    """How many ids each row shares, without a Python loop or a K x K mask.

    Sorts one side and binary-searches the other: O(K log K) per row, with
    allocations linear in K. A broadcast equality comparison would be
    ``[positions, K, K]``, which at K = 50 and a few hundred positions is
    already larger than the logits chunk it was meant to avoid.

    Top-K ids are unique within a row, so each match is counted once.
    """

    if first.shape != second.shape:
        raise ValueError(
            f"Top-K sets must have the same shape, got {tuple(first.shape)} "
            f"and {tuple(second.shape)}"
        )

    width = first.shape[-1]

    ordered, _ = second.sort(dim=-1)

    insertion = torch.searchsorted(
        ordered.contiguous(), first.contiguous()
    ).clamp(max=width - 1)

    found = ordered.gather(-1, insertion) == first

    return found.sum(dim=-1)


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LogitsDivergenceResult:
    """Everything one comparison established.

    Global and per-position figures are separate fields with separate names
    throughout. ``global_rmse`` is the pooled root-mean-square over all
    elements; ``rmse_per_position.mean`` is the average of each position's
    own RMSE. They answer different questions and are never aliased.
    """

    # --- what was compared ------------------------------------------
    evaluated_positions: int
    excluded_positions: int
    total_positions: int
    vocabulary_size: int
    batch_size: int
    sequence_length: int

    position_selection: str

    input_dtype: str
    metric_dtype: str
    accumulation_dtype: str
    dtype_policy: str
    device: str

    # --- global logit-space metrics ---------------------------------
    global_mae: float | None
    max_absolute_error: float | None
    global_rmse: float | None
    global_relative_l2: float | None
    global_cosine_similarity: float | None

    # --- global divergences (means over positions) ------------------
    forward_kl_mean: float | None
    reverse_kl_mean: float | None
    jensen_shannon_mean: float | None
    jensen_shannon_distance: float | None

    # --- ranking -----------------------------------------------------
    top1_agreement: float | None
    top1_matching_positions: int
    top1_mismatching_positions: int

    reference_top1_confidence_mean: float | None
    candidate_top1_confidence_mean: float | None
    candidate_at_reference_top1_mean: float | None
    reference_top1_margin_mean: float | None

    topk_overlap: dict

    # --- per-position summaries -------------------------------------
    per_position: dict

    per_sequence: list

    # --- integrity ---------------------------------------------------
    cosine_undefined_positions: int
    relative_l2_infinite_positions: int
    roundoff_clamped_positions: int
    worst_negative_divergence: float
    jensen_shannon_bound_violations: int

    config: dict

    token_ids: dict = field(default_factory=dict)

    @property
    def aggregation_note(self) -> str:
        return (
            "Global metrics pool every element of every evaluated position: "
            "global_rmse is sqrt(sum of squared differences / element "
            "count), computed from accumulated sums rather than by averaging "
            "per-position RMSEs. Per-position metrics are computed within "
            "each position and then summarized, so per_position['rmse']"
            "['mean'] is a mean of roots and global_rmse is a root of a "
            "mean. For MAE the two coincide because every position has the "
            "same vocabulary width; for RMSE, relative L2 and cosine they "
            "do not."
        )

    @property
    def execution_note(self) -> str:
        return (
            "This compares two logits tensors. Where they came from a "
            "reconstructed-weight model, that is dequantized weights "
            "executing in a floating-point dtype, not native quantized "
            "inference: no backend here computes in a quantized format."
        )

    def as_dict(self) -> dict:
        return {
            "evaluated_positions": self.evaluated_positions,
            "excluded_positions": self.excluded_positions,
            "total_positions": self.total_positions,
            "vocabulary_size": self.vocabulary_size,
            "batch_size": self.batch_size,
            "sequence_length": self.sequence_length,
            "position_selection": self.position_selection,
            "input_dtype": self.input_dtype,
            "metric_dtype": self.metric_dtype,
            "accumulation_dtype": self.accumulation_dtype,
            "dtype_policy": self.dtype_policy,
            "device": self.device,
            "global_mae": self.global_mae,
            "max_absolute_error": self.max_absolute_error,
            "global_rmse": self.global_rmse,
            "global_relative_l2": self.global_relative_l2,
            "global_cosine_similarity": self.global_cosine_similarity,
            "forward_kl_mean": self.forward_kl_mean,
            "reverse_kl_mean": self.reverse_kl_mean,
            "jensen_shannon_mean": self.jensen_shannon_mean,
            "jensen_shannon_distance": self.jensen_shannon_distance,
            "top1_agreement": self.top1_agreement,
            "top1_agreement_percentage": (
                None
                if self.top1_agreement is None
                else self.top1_agreement * 100.0
            ),
            "top1_matching_positions": self.top1_matching_positions,
            "top1_mismatching_positions": self.top1_mismatching_positions,
            "reference_top1_confidence_mean": (
                self.reference_top1_confidence_mean
            ),
            "candidate_top1_confidence_mean": (
                self.candidate_top1_confidence_mean
            ),
            "candidate_at_reference_top1_mean": (
                self.candidate_at_reference_top1_mean
            ),
            "reference_top1_margin_mean": self.reference_top1_margin_mean,
            "topk_overlap": dict(self.topk_overlap),
            "per_position": {
                name: statistics.as_dict()
                for name, statistics in self.per_position.items()
            },
            "per_sequence": list(self.per_sequence),
            "cosine_undefined_positions": self.cosine_undefined_positions,
            "relative_l2_infinite_positions": (
                self.relative_l2_infinite_positions
            ),
            "roundoff_clamped_positions": self.roundoff_clamped_positions,
            "worst_negative_divergence": self.worst_negative_divergence,
            "jensen_shannon_bound_violations": (
                self.jensen_shannon_bound_violations
            ),
            "aggregation": self.aggregation_note,
            "execution": self.execution_note,
            "config": dict(self.config),
            "token_ids": dict(self.token_ids),
        }

    def summary(self) -> str:
        """One readable line per headline metric."""

        lines = [
            f"{self.evaluated_positions} positions of "
            f"{self.total_positions} evaluated "
            f"({self.position_selection}), vocabulary "
            f"{self.vocabulary_size}, {self.device}, "
            f"metrics in {self.metric_dtype}",
        ]

        def render(label, value, suffix=""):

            if value is None:
                lines.append(f"  {label}: undefined")
            else:
                lines.append(f"  {label}: {value:.6g}{suffix}")

        render("logits MAE (global)", self.global_mae)
        render("logits max absolute", self.max_absolute_error)
        render("logits RMSE (global)", self.global_rmse)
        render("logits relative L2 (global)", self.global_relative_l2)
        render("logits cosine (global)", self.global_cosine_similarity)
        render("forward KL (mean, nats)", self.forward_kl_mean)
        render("reverse KL (mean, nats)", self.reverse_kl_mean)
        render("Jensen-Shannon (mean, nats)", self.jensen_shannon_mean)

        if self.top1_agreement is not None:
            lines.append(
                f"  top-1 agreement: {self.top1_agreement * 100:.3f}% "
                f"({self.top1_matching_positions}/"
                f"{self.evaluated_positions})"
            )

        for k in sorted(self.topk_overlap):
            lines.append(
                f"  overlap@{k}: {self.topk_overlap[k] * 100:.3f}%"
            )

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------

class LogitsDivergenceAnalyzer:
    """Compares two logits tensors position by position."""

    def __init__(self, config: LogitsDivergenceConfig | None = None):

        self.config = config or LogitsDivergenceConfig()

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_pair(
        self,
        reference: torch.Tensor,
        candidate: torch.Tensor,
    ) -> None:

        distributions.validate_input_dtype(reference, "reference_logits")
        distributions.validate_input_dtype(candidate, "candidate_logits")

        distributions.require_same_device(
            reference, candidate, "reference_logits", "candidate_logits"
        )

        if reference.shape != candidate.shape:

            if (
                reference.ndim == candidate.ndim
                and reference.shape[-1] != candidate.shape[-1]
            ):
                raise ValueError(
                    f"Vocabulary sizes differ: reference has "
                    f"{reference.shape[-1]} and candidate has "
                    f"{candidate.shape[-1]}. Two models with different "
                    f"vocabularies cannot be compared position by position."
                )

            raise ValueError(
                f"Shapes differ: reference is {tuple(reference.shape)} and "
                f"candidate is {tuple(candidate.shape)}. The two models must "
                f"have been run on identical inputs."
            )

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------

    @torch.no_grad()
    def analyze(
        self,
        reference_logits: torch.Tensor,
        candidate_logits: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        evaluation_mask: torch.Tensor | None = None,
        selection: PositionSelection | str = PositionSelection.ALL_VALID,
    ) -> LogitsDivergenceResult:
        """Compare two logits tensors over the selected positions."""

        config = self.config

        self._validate_pair(reference_logits, candidate_logits)

        plan = positions_module.build_plan(
            reference_logits,
            attention_mask=attention_mask,
            evaluation_mask=evaluation_mask,
            selection=selection,
        )

        for k in config.top_k:

            if k > plan.vocabulary_size:
                raise ValueError(
                    f"top_k includes {k} but the vocabulary has only "
                    f"{plan.vocabulary_size} entries. An overlap over more "
                    f"ids than exist is not defined."
                )

        resolution = distributions.resolve_metric_dtype(
            reference_logits, config.metric_dtype
        )

        accumulation_dtype = self._accumulation_dtype(
            reference_logits.device, resolution.metric_dtype
        )

        accumulator = LogitsDivergenceAccumulator(
            config=config,
            device=reference_logits.device,
            accumulation_dtype=accumulation_dtype,
            batch_size=plan.batch_size,
            vocabulary_size=plan.vocabulary_size,
        )

        for index_slice in positions_module.chunk_slices(
            plan.evaluated_count, config.chunk_size
        ):

            reference_chunk = positions_module.gather_positions(
                reference_logits, plan, index_slice
            )

            candidate_chunk = positions_module.gather_positions(
                candidate_logits, plan, index_slice
            )

            distributions.assert_finite(
                reference_chunk, "reference_logits"
            )
            distributions.assert_finite(
                candidate_chunk, "candidate_logits"
            )

            reference_chunk = distributions.to_metric_dtype(
                reference_chunk, resolution.metric_dtype
            )
            candidate_chunk = distributions.to_metric_dtype(
                candidate_chunk, resolution.metric_dtype
            )

            accumulator.update(
                reference_chunk,
                candidate_chunk,
                plan.sequence_index[index_slice],
            )

            # Released explicitly: a chunk of 256 positions over a 151,936
            # vocabulary is 148 MiB in float32 once the log-probability
            # temporaries are counted, and holding two of them across an
            # iteration doubles the peak for no reason.
            del reference_chunk, candidate_chunk

        return self._finalize(plan, resolution, accumulation_dtype, accumulator)

    def _accumulation_dtype(
        self,
        device: torch.device,
        metric_dtype: torch.dtype,
    ) -> torch.dtype:
        """float64 for the running sums where the device has it.

        A sum of 10^7 squared differences in float32 loses significance:
        once the running total is large, each new term adds less than one
        unit in the last place. float64 removes that concern entirely and
        costs nothing, since only a handful of scalars are held. On Apple
        MPS there is no float64, so the sums stay in float32 and the result
        reports which was used.
        """

        if self.config.accumulation_dtype is not None:

            requested = self.config.accumulation_dtype

            if requested not in distributions.SUPPORTED_METRIC_DTYPES:
                raise ValueError(
                    f"accumulation_dtype {requested} is not supported; "
                    f"choose float32 or float64"
                )

            if requested is torch.float64 and not (
                distributions.device_supports_float64(device)
            ):
                raise ValueError(
                    f"float64 accumulation was requested but the "
                    f"{device.type} backend has no float64. Nothing is "
                    f"downgraded silently."
                )

            return requested

        if distributions.device_supports_float64(device):
            return torch.float64

        return metric_dtype

    def _finalize(
        self,
        plan: PositionPlan,
        resolution: distributions.DtypeResolution,
        accumulation_dtype: torch.dtype,
        accumulator: LogitsDivergenceAccumulator,
    ) -> LogitsDivergenceResult:

        config = self.config

        per_position: dict[str, TokenPositionStatistics] = {}

        for name in (
            "mae",
            "max_absolute",
            "rmse",
            "relative_l2",
            "cosine_similarity",
            "forward_kl",
            "reverse_kl",
            "jensen_shannon",
            "reference_top1_confidence",
            "candidate_top1_confidence",
            "candidate_at_reference_top1",
            "reference_top1_margin",
        ) + tuple(f"overlap_at_{k}" for k in config.top_k):

            retained = accumulator.retained(name)

            if retained is None:
                continue

            undefined = (
                accumulator.cosine_undefined
                if name == "cosine_similarity"
                else 0
            )

            per_position[name] = summarize_positions(
                name, retained, undefined_count=undefined
            )

        relative = accumulator.retained("relative_l2")

        infinite_positions = (
            int(torch.isinf(relative).sum().item())
            if relative is not None
            else 0
        )

        jensen_mean = (
            accumulator._mean(accumulator.jensen_shannon_sum)
            if config.wants(DivergenceMetric.JENSEN_SHANNON)
            else None
        )

        return LogitsDivergenceResult(
            evaluated_positions=plan.evaluated_count,
            excluded_positions=plan.excluded_count,
            total_positions=plan.total_positions,
            vocabulary_size=plan.vocabulary_size,
            batch_size=plan.batch_size,
            sequence_length=plan.sequence_length,
            position_selection=plan.selection.value,
            input_dtype=str(resolution.input_dtype),
            metric_dtype=str(resolution.metric_dtype),
            accumulation_dtype=str(accumulation_dtype),
            dtype_policy=resolution.policy.value,
            device=str(plan.device),
            global_mae=(
                accumulator.global_mae
                if config.wants(DivergenceMetric.MAE)
                else None
            ),
            max_absolute_error=(
                float(accumulator.max_absolute.item())
                if config.wants(DivergenceMetric.MAX_ABSOLUTE)
                and accumulator.element_count
                else None
            ),
            global_rmse=(
                accumulator.global_rmse
                if config.wants(DivergenceMetric.RMSE)
                else None
            ),
            global_relative_l2=(
                accumulator.global_relative_l2
                if config.wants(DivergenceMetric.RELATIVE_L2)
                else None
            ),
            global_cosine_similarity=(
                accumulator.global_cosine
                if config.wants(DivergenceMetric.COSINE)
                else None
            ),
            forward_kl_mean=(
                accumulator._mean(accumulator.forward_kl_sum)
                if config.wants(DivergenceMetric.FORWARD_KL)
                else None
            ),
            reverse_kl_mean=(
                accumulator._mean(accumulator.reverse_kl_sum)
                if config.wants(DivergenceMetric.REVERSE_KL)
                else None
            ),
            jensen_shannon_mean=jensen_mean,
            jensen_shannon_distance=(
                math.sqrt(jensen_mean)
                if config.jensen_shannon_distance
                and jensen_mean is not None
                and jensen_mean >= 0
                else None
            ),
            top1_agreement=(
                accumulator.top1_agreement
                if config.wants(DivergenceMetric.TOP1_AGREEMENT)
                else None
            ),
            top1_matching_positions=accumulator.top1_matches,
            top1_mismatching_positions=(
                plan.evaluated_count - accumulator.top1_matches
                if config.wants(DivergenceMetric.TOP1_AGREEMENT)
                else 0
            ),
            reference_top1_confidence_mean=(
                accumulator._mean(accumulator.reference_top1_confidence_sum)
                if config.wants(DivergenceMetric.TOP1_AGREEMENT)
                else None
            ),
            candidate_top1_confidence_mean=(
                accumulator._mean(accumulator.candidate_top1_confidence_sum)
                if config.wants(DivergenceMetric.TOP1_AGREEMENT)
                else None
            ),
            candidate_at_reference_top1_mean=(
                accumulator._mean(
                    accumulator.candidate_at_reference_top1_sum
                )
                if config.wants(DivergenceMetric.TOP1_AGREEMENT)
                else None
            ),
            reference_top1_margin_mean=(
                accumulator._mean(accumulator.reference_margin_sum)
                if config.wants(DivergenceMetric.TOP1_AGREEMENT)
                and plan.vocabulary_size >= 2
                else None
            ),
            topk_overlap=(
                {
                    k: accumulator.topk_overlap_sum[k] / plan.evaluated_count
                    for k in config.top_k
                }
                if config.wants(DivergenceMetric.TOPK_OVERLAP)
                and plan.evaluated_count
                else {}
            ),
            per_position=per_position,
            per_sequence=accumulator.per_sequence(),
            cosine_undefined_positions=accumulator.cosine_undefined,
            relative_l2_infinite_positions=infinite_positions,
            roundoff_clamped_positions=accumulator.roundoff_clamped,
            worst_negative_divergence=(
                accumulator.worst_negative_divergence
            ),
            jensen_shannon_bound_violations=(
                accumulator.jensen_shannon_bound_violations
            ),
            config=config.as_dict(),
            token_ids={
                name: accumulator.token_ids(name)
                for name in (
                    "reference_top1",
                    "candidate_top1",
                )
                if accumulator.token_ids(name) is not None
            },
        )
