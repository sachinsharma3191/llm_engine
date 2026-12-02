"""Q10.12: perplexity, and whether quantization hurts actual prediction.

Q10.11 asks whether two models agree with each other. This asks whether a
model agrees with *the text* — whether it still assigns high probability to
the token that actually came next. The two can diverge: a quantized model
can shadow the reference closely on every metric in Q10.11 and still predict
real tokens slightly worse, and it can disagree with the reference at
positions where both were wrong anyway.

Perplexity is the exponential of the mean negative log-likelihood of the
true next token:

    NLL_i = -log P(target_i) = logsumexp(logits_i) - logits_i[target_i]

    mean_nll = sum(NLL_i) / valid_token_count

    perplexity = exp(mean_nll)

It is a per-token geometric mean of the reciprocal probability: a perplexity
of 12 means the model was, on average, as uncertain as if choosing uniformly
among 12 tokens. Its minimum is 1 and it has no finite upper bound.

The errors this module is shaped to prevent
-------------------------------------------
**Averaging batch perplexities.** Corpus perplexity is
``exp(total_nll / total_tokens)``. The mean of per-batch perplexities is a
different and wrong number whenever batches have unequal token counts, and
it is wrong in the flattering direction when the hard batches are short. The
accumulator holds sums, never ratios.

**Shifting labels twice.** HuggingFace's causal models shift internally when
given ``labels``. A caller who shifts first and then passes ``labels`` scores
position *i* against token *i + 2*. The alignment is therefore an explicit
enum with no default that could be silently wrong: ``CAUSAL`` means
unshifted model outputs and input ids, ``ALIGNED`` means the caller has
already paired them.

**Counting a target that has no context, or no target at all.** The final
logit position predicts a token beyond the sequence and must not be scored;
the first token has no preceding context and is not a target. With padding,
a position is only valid when *both* it and the token it predicts are real,
which is why the mask is an intersection of two shifted attention masks.

**Deriving padding from token ids.** A pad token is frequently also the EOS
token, so inferring validity from ids would discard real EOS targets. Only
an explicit mask is trusted.
"""

import math
from dataclasses import dataclass, field
from enum import Enum

import torch

from custom_lllm_infereence_engine.engine.evaluation import (
    distributions,
    positions as positions_module,
)
from custom_lllm_infereence_engine.performance_toolkit.instrumentation.latency import (
    percentile,
)

LN_2 = distributions.LN_2

# exp() overflows float64 above this, so a mean NLL beyond it has no finite
# perplexity. Reported as infinite with the mean NLL preserved, rather than
# clamped to a number that would understate the degradation.
MAX_EXPONENT = 709.782712893384


class LogitsAlignment(str, Enum):
    """How the supplied logits relate to the supplied token ids.

    No default is offered by the functions that take it. Getting this wrong
    is silent — every number still computes — and the result is a perplexity
    for a scoring task nobody intended.
    """

    # Raw model output and raw input ids: logits[..., i, :] predicts
    # input_ids[..., i + 1]. The shift is applied here, once.
    CAUSAL = "causal"

    # The caller has already paired them: logits[..., i, :] predicts
    # targets[..., i]. Nothing is shifted.
    ALIGNED = "aligned"


@dataclass(frozen=True)
class TargetAlignment:
    """Logits paired with the tokens they are scored against."""

    # [positions, vocabulary] after flattening the selected positions.
    logits: torch.Tensor

    # [positions] token ids.
    targets: torch.Tensor

    # Which sequence each position came from.
    sequence_index: torch.Tensor

    batch_size: int
    scored_length: int
    vocabulary_size: int

    alignment: LogitsAlignment

    # Positions dropped because the position or its target was padding, or
    # because the caller masked them.
    excluded_count: int

    # Positions that exist in the input but can never be scored: the final
    # logit has no target, and the first token is not a target of anything.
    structurally_unscorable: int

    @property
    def valid_count(self) -> int:
        return int(self.targets.numel())

    def as_dict(self) -> dict:
        return {
            "alignment": self.alignment.value,
            "batch_size": self.batch_size,
            "scored_length": self.scored_length,
            "vocabulary_size": self.vocabulary_size,
            "valid_targets": self.valid_count,
            "excluded_targets": self.excluded_count,
            "structurally_unscorable": self.structurally_unscorable,
            "note": (
                "A causal alignment drops one position per sequence: the "
                "last logit predicts a token past the end of the input, and "
                "the first token is nobody's target."
            ),
        }


def prepare_targets(
    logits: torch.Tensor,
    alignment: LogitsAlignment | str,
    input_ids: torch.Tensor | None = None,
    targets: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    target_mask: torch.Tensor | None = None,
) -> TargetAlignment:
    """Pair logits with the tokens they predict, exactly once.

    ``CAUSAL`` takes ``input_ids`` and does the shift. ``ALIGNED`` takes
    ``targets`` and does not. Supplying ``input_ids`` with ``ALIGNED``, or
    ``targets`` with ``CAUSAL``, is refused rather than guessed at: those are
    the two mistakes that produce a plausible number for the wrong task.
    """

    alignment = LogitsAlignment(alignment)

    distributions.validate_input_dtype(logits, "logits")

    normalized, rank = positions_module.normalize_logits(logits)

    batch_size, sequence_length, vocabulary = normalized.shape

    device = normalized.device

    if alignment is LogitsAlignment.CAUSAL:

        if input_ids is None:
            raise ValueError(
                "CAUSAL alignment needs input_ids: the targets are the input "
                "ids shifted by one, and this function performs that shift."
            )

        if targets is not None:
            raise ValueError(
                "CAUSAL alignment takes input_ids, not targets. Passing "
                "already-shifted targets here would shift them a second "
                "time and score each position against the token two ahead. "
                "Use ALIGNED if the pairing is already done."
            )

        token_ids = _as_token_ids(input_ids, batch_size, sequence_length, device)

        if sequence_length < 2:
            raise ValueError(
                f"A causal alignment needs at least 2 positions to produce "
                f"one target; got sequence length {sequence_length}. A "
                f"single token has no next token to predict."
            )

        scored_logits = normalized[:, :-1, :]

        scored_targets = token_ids[:, 1:]

        valid = _causal_valid_mask(
            attention_mask, batch_size, sequence_length, device
        )

        structurally_unscorable = batch_size

    else:

        # Checked before the missing-targets case: someone who passed
        # input_ids here has made a specific, nameable mistake, and telling
        # them "needs targets" would send them looking for the wrong thing.
        if input_ids is not None:
            raise ValueError(
                "ALIGNED alignment takes targets, not input_ids. If the "
                "pairing has not been done, use CAUSAL and let this "
                "function shift once."
            )

        if targets is None:
            raise ValueError(
                "ALIGNED alignment needs targets: the token each logit "
                "position is scored against."
            )

        token_ids = _as_token_ids(
            targets, batch_size, sequence_length, device, name="targets"
        )

        scored_logits = normalized

        scored_targets = token_ids

        valid = (
            positions_module.validate_mask(
                attention_mask,
                batch_size,
                sequence_length,
                device,
                "attention_mask",
            )
            if attention_mask is not None
            else torch.ones(
                (batch_size, sequence_length), dtype=torch.bool, device=device
            )
        )

        structurally_unscorable = 0

    scored_length = scored_logits.shape[1]

    if target_mask is not None:

        chosen = positions_module.validate_mask(
            target_mask,
            batch_size,
            scored_length,
            device,
            "target_mask",
        )

        valid = valid & chosen

    _validate_target_ids(scored_targets, vocabulary)

    flat_valid = valid.reshape(-1)

    index = flat_valid.nonzero().flatten()

    if index.numel() == 0:
        raise ValueError(
            "No targets are valid. Every scored position was excluded by "
            "the attention mask, the target mask, or their intersection. "
            "Note that a causal alignment already drops one position per "
            "sequence."
        )

    flat_logits = scored_logits.reshape(-1, vocabulary)

    return TargetAlignment(
        logits=flat_logits.index_select(0, index),
        targets=scored_targets.reshape(-1).index_select(0, index),
        sequence_index=torch.div(
            index, scored_length, rounding_mode="floor"
        ),
        batch_size=batch_size,
        scored_length=scored_length,
        vocabulary_size=vocabulary,
        alignment=alignment,
        excluded_count=int(flat_valid.numel() - index.numel()),
        structurally_unscorable=structurally_unscorable,
    )


def _as_token_ids(
    tokens: torch.Tensor,
    batch_size: int,
    sequence_length: int,
    device: torch.device,
    name: str = "input_ids",
) -> torch.Tensor:

    if not isinstance(tokens, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tokens)}")

    if tokens.device != device:
        raise ValueError(
            f"{name} is on {tokens.device} but the logits are on {device}. "
            f"Nothing is moved implicitly."
        )

    if tokens.dtype not in (torch.int64, torch.int32, torch.int16):
        raise ValueError(
            f"{name} must be an integer dtype, got {tokens.dtype}. Token "
            f"ids are indices."
        )

    shaped = tokens.reshape(1, -1) if tokens.ndim == 1 else tokens

    if shaped.ndim != 2:
        raise ValueError(
            f"{name} has {tokens.ndim} dimensions; expected [sequence] or "
            f"[batch, sequence]."
        )

    if shaped.shape != (batch_size, sequence_length):
        raise ValueError(
            f"{name} has shape {tuple(shaped.shape)} but the logits imply "
            f"[{batch_size}, {sequence_length}]."
        )

    return shaped.long()


def _causal_valid_mask(
    attention_mask: torch.Tensor | None,
    batch_size: int,
    sequence_length: int,
    device: torch.device,
) -> torch.Tensor:
    """Positions whose logits *and* whose target are both real tokens.

    The intersection of the mask shifted both ways. A position whose own
    token is padding produced logits from a pad input; a position whose
    target is padding is being scored against a token that does not exist.
    Either one disqualifies it, and checking only one is a common and quiet
    error.
    """

    if attention_mask is None:
        return torch.ones(
            (batch_size, sequence_length - 1), dtype=torch.bool, device=device
        )

    mask = positions_module.validate_mask(
        attention_mask, batch_size, sequence_length, device, "attention_mask"
    )

    return mask[:, :-1] & mask[:, 1:]


def _validate_target_ids(targets: torch.Tensor, vocabulary: int) -> None:

    if targets.numel() == 0:
        return

    minimum = int(targets.min().item())
    maximum = int(targets.max().item())

    if minimum < 0 or maximum >= vocabulary:
        raise ValueError(
            f"Target token ids run from {minimum} to {maximum}, outside the "
            f"vocabulary [0, {vocabulary}). A target outside the vocabulary "
            f"cannot have a probability; this usually means the ids and the "
            f"logits came from different tokenizers or different models."
        )


# ---------------------------------------------------------------------------
# Per-token negative log-likelihood
# ---------------------------------------------------------------------------

@torch.no_grad()
def token_nll(
    logits: torch.Tensor,
    targets: torch.Tensor,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """-log P(target) for each position, stably and without probabilities.

    ``logsumexp(logits) - logits[target]``. No softmax is formed and no
    logarithm of a probability is taken, so nothing underflows: the result is
    finite for every finite logits row, however concentrated.

    Equivalent to ``cross_entropy(logits, targets, reduction="none")`` and to
    ``-log_softmax(logits).gather(target)``; the tests assert all three agree
    to the dtype's tolerance, which is the check that the stable form was not
    quietly traded for a convenient one.
    """

    resolution = (
        distributions.resolve_metric_dtype(logits, dtype)
        if dtype is None
        else None
    )

    working = dtype or (
        resolution.metric_dtype if resolution else torch.float32
    )

    values = distributions.to_metric_dtype(logits, working)

    normalizer = torch.logsumexp(values, dim=-1)

    chosen = values.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    return normalizer - chosen


@torch.no_grad()
def cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    dtype: torch.dtype | None = None,
    reduction: str = "none",
    ignore_index: int = -100,
) -> torch.Tensor:
    """Cross-entropy through torch, for the equivalence check and for reuse.

    Takes ``ignore_index`` so a caller holding a label tensor in the
    HuggingFace convention can use it directly. No one-hot tensor is ever
    built: a one-hot target over 151,936 entries would be 600 KiB per
    position and is unnecessary, since the gather does the same work.
    """

    if reduction not in ("none", "sum", "mean"):
        raise ValueError(
            f"reduction must be 'none', 'sum' or 'mean', got {reduction!r}"
        )

    working = dtype or distributions.resolve_metric_dtype(
        logits
    ).metric_dtype

    values = distributions.to_metric_dtype(logits, working)

    return torch.nn.functional.cross_entropy(
        values,
        targets,
        reduction=reduction,
        ignore_index=ignore_index,
    )


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TokenNLLStatistics:
    """The distribution of per-token losses, when they were retained."""

    count: int

    mean: float | None
    median: float | None
    p95: float | None
    p99: float | None
    minimum: float | None
    maximum: float | None

    def as_dict(self) -> dict:
        return {
            "count": self.count,
            "mean": self.mean,
            "median": self.median,
            "p95": self.p95,
            "p99": self.p99,
            "minimum": self.minimum,
            "maximum": self.maximum,
        }

    @staticmethod
    def of(values: torch.Tensor | None) -> "TokenNLLStatistics":

        if values is None or values.numel() == 0:
            return TokenNLLStatistics(0, None, None, None, None, None, None)

        samples = values.detach().cpu().double().tolist()

        return TokenNLLStatistics(
            count=len(samples),
            mean=sum(samples) / len(samples),
            median=percentile(samples, 50.0),
            p95=percentile(samples, 95.0),
            p99=percentile(samples, 99.0),
            minimum=min(samples),
            maximum=max(samples),
        )


def perplexity_of(mean_nll: float | None) -> float | None:
    """exp(mean NLL), or infinity when that overflows.

    The mean NLL is always preserved by the caller, so an infinite
    perplexity still carries the information: ``inf`` here means "worse than
    e**709", not "unknown". Clamping to a large finite number would make a
    catastrophic result look merely bad.
    """

    if mean_nll is None:
        return None

    if mean_nll != mean_nll:
        return float("nan")

    if mean_nll > MAX_EXPONENT:
        return float("inf")

    return math.exp(mean_nll)


@dataclass(frozen=True)
class PerplexityResult:
    """What one evaluation established."""

    total_nll: float
    valid_tokens: int
    excluded_tokens: int

    mean_nll: float | None
    perplexity: float | None

    # mean NLL is the log-perplexity by definition; named so a report can
    # quote the stable quantity rather than the exponentiated one.
    log_perplexity: float | None
    bits_per_token: float | None

    # exp(-mean_nll): the geometric mean probability of the true token, and
    # the reciprocal of perplexity. Distinct from the arithmetic mean
    # probability, which is a different and larger number.
    geometric_mean_probability: float | None
    arithmetic_mean_probability: float | None

    vocabulary_size: int
    metric_dtype: str
    accumulation_dtype: str
    device: str

    per_token: TokenNLLStatistics

    per_sequence: list = field(default_factory=list)
    per_document: list = field(default_factory=list)
    per_category: list = field(default_factory=list)

    # Target-token ranking diagnostics, when requested.
    target_top1_accuracy: float | None = None
    target_topk_accuracy: dict = field(default_factory=dict)
    mean_target_rank: float | None = None

    high_nll_positions: list = field(default_factory=list)

    overflowed: bool = False
    undefined_reason: str | None = None

    @property
    def is_defined(self) -> bool:
        return self.valid_tokens > 0 and self.mean_nll is not None

    @property
    def aggregation_note(self) -> str:
        return (
            "Token-weighted corpus perplexity: exp(total NLL / total valid "
            "tokens), accumulated as sums. This is not the mean of "
            "per-document perplexities, which is a macro average and is "
            "reported separately under per_document."
        )

    def as_dict(self) -> dict:
        return {
            "total_nll": self.total_nll,
            "valid_tokens": self.valid_tokens,
            "excluded_tokens": self.excluded_tokens,
            "mean_nll": self.mean_nll,
            "perplexity": _json_number(self.perplexity),
            "perplexity_status": _number_status(self.perplexity),
            "log_perplexity": self.log_perplexity,
            "bits_per_token": self.bits_per_token,
            "geometric_mean_probability": self.geometric_mean_probability,
            "arithmetic_mean_probability": self.arithmetic_mean_probability,
            "vocabulary_size": self.vocabulary_size,
            "metric_dtype": self.metric_dtype,
            "accumulation_dtype": self.accumulation_dtype,
            "device": self.device,
            "per_token": self.per_token.as_dict(),
            "per_sequence": list(self.per_sequence),
            "per_document": list(self.per_document),
            "per_category": list(self.per_category),
            "target_top1_accuracy": self.target_top1_accuracy,
            "target_topk_accuracy": dict(self.target_topk_accuracy),
            "mean_target_rank": self.mean_target_rank,
            "high_nll_positions": list(self.high_nll_positions),
            "overflowed": self.overflowed,
            "undefined_reason": self.undefined_reason,
            "aggregation": self.aggregation_note,
        }

    def summary(self) -> str:

        if not self.is_defined:
            return (
                f"undefined: {self.undefined_reason or 'no valid tokens'}"
            )

        lines = [
            f"{self.valid_tokens} valid targets "
            f"({self.excluded_tokens} excluded), vocabulary "
            f"{self.vocabulary_size}, {self.device}, "
            f"{self.metric_dtype} metrics",
            f"  mean NLL        : {self.mean_nll:.6f} nats",
            f"  perplexity      : "
            + (
                "infinite (mean NLL exceeds exp's range)"
                if self.overflowed
                else f"{self.perplexity:.6f}"
            ),
            f"  bits per token  : {self.bits_per_token:.6f}",
            "  geometric mean P: "
            + (
                "undefined"
                if self.geometric_mean_probability is None
                else f"{self.geometric_mean_probability:.6g}"
            ),
        ]

        if self.arithmetic_mean_probability is not None:
            lines.append(
                f"  arithmetic mean P: "
                f"{self.arithmetic_mean_probability:.6g} "
                f"(larger than the geometric mean, and not 1/perplexity)"
            )

        if self.target_top1_accuracy is not None:
            lines.append(
                f"  target top-1    : "
                f"{self.target_top1_accuracy * 100:.3f}%"
            )

        return "\n".join(lines)


def _json_number(value: float | None):
    """JSON cannot carry NaN or infinity, so they become null plus a status."""

    if value is None:
        return None

    if math.isnan(value) or math.isinf(value):
        return None

    return value


def _number_status(value: float | None) -> str:

    if value is None:
        return "undefined"

    if math.isnan(value):
        return "nan"

    if math.isinf(value):
        return "positive_infinity" if value > 0 else "negative_infinity"

    return "finite"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_TARGET_TOP_K: tuple[int, ...] = (1, 5, 10)


@dataclass(frozen=True)
class PerplexityConfig:
    """How to evaluate, how precisely, and what to keep."""

    # Positions per chunk of loss computation. Bounds the metric
    # temporaries; it does nothing about the logits the forward pass already
    # allocated.
    chunk_size: int | None = 512

    metric_dtype: torch.dtype | None = None

    # Running sums. float64 where available: a sum of millions of losses in
    # float32 stops growing once the total is large.
    accumulation_dtype: torch.dtype | None = None

    # Per-token scalars, for median and percentiles. 8 bytes per token.
    retain_per_token: bool = True

    # Target-token ranking. Needs a sort over the vocabulary per position,
    # so it is opt-in.
    compute_target_ranking: bool = False

    target_top_k: tuple[int, ...] = DEFAULT_TARGET_TOP_K

    # Positions whose NLL exceeds this are listed, for diagnosis. None
    # disables the listing.
    high_nll_threshold: float | None = None

    max_high_nll_listed: int = 50

    def __post_init__(self):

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

        for value in self.target_top_k:

            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError("target_top_k values must be integers")

            if value < 1:
                raise ValueError("target_top_k values must be at least 1")

        object.__setattr__(
            self, "target_top_k", tuple(sorted(set(self.target_top_k)))
        )

        if self.max_high_nll_listed < 0:
            raise ValueError("max_high_nll_listed cannot be negative")

    def as_dict(self) -> dict:
        return {
            "chunk_size": self.chunk_size,
            "metric_dtype": (
                str(self.metric_dtype) if self.metric_dtype else None
            ),
            "accumulation_dtype": (
                str(self.accumulation_dtype)
                if self.accumulation_dtype
                else None
            ),
            "retain_per_token": self.retain_per_token,
            "compute_target_ranking": self.compute_target_ranking,
            "target_top_k": list(self.target_top_k),
            "high_nll_threshold": self.high_nll_threshold,
        }


# ---------------------------------------------------------------------------
# Streaming accumulator
# ---------------------------------------------------------------------------

class PerplexityAccumulator:
    """Running NLL and token counts.

    Holds ``total_nll`` and ``total_tokens`` and derives everything from
    them. There is no per-batch perplexity anywhere in the state, because a
    corpus perplexity assembled from per-batch perplexities is wrong and the
    simplest way to never make that mistake is to not have the numbers.
    """

    def __init__(
        self,
        config: PerplexityConfig | None = None,
        accumulation_dtype: torch.dtype = torch.float64,
        device: torch.device | None = None,
    ):
        self.config = config or PerplexityConfig()
        self.accumulation_dtype = accumulation_dtype
        self.device = device or torch.device("cpu")

        self.reset()

    def reset(self) -> None:
        """Forget everything. The accumulator is reusable."""

        self.total_nll = 0.0
        self.total_tokens = 0
        self.excluded_tokens = 0

        self.probability_sum = 0.0

        self.target_top1_hits = 0
        self.target_topk_hits = {k: 0 for k in self.config.target_top_k}
        self.rank_sum = 0

        self.ranking_positions = 0

        self._per_token: list[torch.Tensor] = []

        self._by_sequence: dict[int, list] = {}
        self._by_document: dict[str, list] = {}
        self._by_category: dict[str, list] = {}

        self._high_nll: list[dict] = []

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    @torch.no_grad()
    def update(
        self,
        losses: torch.Tensor,
        sequence_index: torch.Tensor | None = None,
        document: str | None = None,
        category: str | None = None,
        offset: int = 0,
    ) -> None:
        """Fold a batch of per-token losses into the totals."""

        if losses.numel() == 0:
            return

        promoted = losses.detach().to(self.accumulation_dtype)

        self.total_nll += float(promoted.sum().item())
        self.total_tokens += int(promoted.numel())

        # exp(-nll) is the true token's probability. Summed so the
        # *arithmetic* mean probability can be reported alongside the
        # geometric one, which is what perplexity inverts.
        self.probability_sum += float((-promoted).exp().sum().item())

        if self.config.retain_per_token:
            self._per_token.append(promoted.cpu())

        if sequence_index is not None:

            for index, value in zip(
                sequence_index.detach().cpu().tolist(),
                promoted.cpu().tolist(),
            ):
                bucket = self._by_sequence.setdefault(int(index), [0.0, 0])
                bucket[0] += value
                bucket[1] += 1

        if document is not None:
            bucket = self._by_document.setdefault(document, [0.0, 0])
            bucket[0] += float(promoted.sum().item())
            bucket[1] += int(promoted.numel())

        if category is not None:
            bucket = self._by_category.setdefault(category, [0.0, 0])
            bucket[0] += float(promoted.sum().item())
            bucket[1] += int(promoted.numel())

        threshold = self.config.high_nll_threshold

        if threshold is not None and len(self._high_nll) < (
            self.config.max_high_nll_listed
        ):

            exceeded = (promoted > threshold).nonzero().flatten()

            for local in exceeded.cpu().tolist():

                if len(self._high_nll) >= self.config.max_high_nll_listed:
                    break

                self._high_nll.append(
                    {
                        "position": offset + int(local),
                        "nll": float(promoted[local].item()),
                        "probability": float(
                            math.exp(-promoted[local].item())
                        ),
                        "document": document,
                    }
                )

    @torch.no_grad()
    def update_ranking(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> None:
        """Where the true token ranked among the model's predictions.

        A separate method because it is the expensive part: it needs an
        ordering over the whole vocabulary, where the loss needs only a
        logsumexp and a gather. Ties are resolved by a stable descending
        sort, so the lower token id ranks first — the same rule the logits
        divergence module uses, for the same reason.
        """

        if logits.numel() == 0:
            return

        width = logits.shape[-1]

        order = torch.argsort(logits, dim=-1, descending=True, stable=True)

        position_of_target = (
            (order == targets.unsqueeze(-1)).float().argmax(dim=-1)
        )

        self.rank_sum += int(position_of_target.sum().item()) + int(
            position_of_target.numel()
        )

        self.ranking_positions += int(position_of_target.numel())

        self.target_top1_hits += int(
            (position_of_target == 0).sum().item()
        )

        for k in self.config.target_top_k:

            effective = min(k, width)

            self.target_topk_hits[k] += int(
                (position_of_target < effective).sum().item()
            )

    def merge(self, other: "PerplexityAccumulator") -> None:
        """Fold another accumulator in.

        Sums are additive, so merging is exact and order-independent: two
        workers' partial corpora combine into the same totals a single pass
        would have produced.
        """

        self.total_nll += other.total_nll
        self.total_tokens += other.total_tokens
        self.excluded_tokens += other.excluded_tokens
        self.probability_sum += other.probability_sum

        self.target_top1_hits += other.target_top1_hits
        self.rank_sum += other.rank_sum
        self.ranking_positions += other.ranking_positions

        for k, hits in other.target_topk_hits.items():
            self.target_topk_hits[k] = self.target_topk_hits.get(k, 0) + hits

        self._per_token.extend(other._per_token)

        for index, (total, count) in other._by_sequence.items():
            bucket = self._by_sequence.setdefault(index, [0.0, 0])
            bucket[0] += total
            bucket[1] += count

        for name, (total, count) in other._by_document.items():
            bucket = self._by_document.setdefault(name, [0.0, 0])
            bucket[0] += total
            bucket[1] += count

        for name, (total, count) in other._by_category.items():
            bucket = self._by_category.setdefault(name, [0.0, 0])
            bucket[0] += total
            bucket[1] += count

        self._high_nll.extend(other._high_nll)

    # ------------------------------------------------------------------
    # Derived
    # ------------------------------------------------------------------

    @property
    def mean_nll(self) -> float | None:

        if not self.total_tokens:
            return None

        return self.total_nll / self.total_tokens

    @property
    def perplexity(self) -> float | None:
        return perplexity_of(self.mean_nll)

    def _grouped(self, buckets: dict, label: str) -> list[dict]:
        """One row per group, each with its own token-weighted perplexity."""

        rows = []

        for key in sorted(buckets):

            total, count = buckets[key]

            mean = total / count if count else None

            rows.append(
                {
                    label: key,
                    "total_nll": total,
                    "valid_tokens": count,
                    "mean_nll": mean,
                    "perplexity": _json_number(perplexity_of(mean)),
                    "perplexity_status": _number_status(
                        perplexity_of(mean)
                    ),
                    "bits_per_token": (
                        mean / LN_2 if mean is not None else None
                    ),
                }
            )

        return rows

    def finalize(
        self,
        vocabulary_size: int,
        metric_dtype: str,
        device: str,
        excluded_tokens: int | None = None,
    ) -> PerplexityResult:
        """Turn the sums into a result."""

        mean = self.mean_nll

        value = perplexity_of(mean)

        retained = (
            torch.cat(self._per_token) if self._per_token else None
        )

        documents = self._grouped(self._by_document, "document")

        return PerplexityResult(
            total_nll=self.total_nll,
            valid_tokens=self.total_tokens,
            excluded_tokens=(
                self.excluded_tokens
                if excluded_tokens is None
                else excluded_tokens
            ),
            mean_nll=mean,
            perplexity=value,
            log_perplexity=mean,
            bits_per_token=(mean / LN_2 if mean is not None else None),
            geometric_mean_probability=(
                math.exp(-mean)
                if mean is not None and -mean <= MAX_EXPONENT
                else None
            ),
            arithmetic_mean_probability=(
                self.probability_sum / self.total_tokens
                if self.total_tokens
                else None
            ),
            vocabulary_size=vocabulary_size,
            metric_dtype=metric_dtype,
            accumulation_dtype=str(self.accumulation_dtype),
            device=device,
            per_token=TokenNLLStatistics.of(retained),
            per_sequence=self._grouped(self._by_sequence, "sequence"),
            per_document=documents,
            per_category=self._grouped(self._by_category, "category"),
            target_top1_accuracy=(
                self.target_top1_hits / self.ranking_positions
                if self.ranking_positions
                else None
            ),
            target_topk_accuracy=(
                {
                    k: hits / self.ranking_positions
                    for k, hits in self.target_topk_hits.items()
                }
                if self.ranking_positions
                else {}
            ),
            mean_target_rank=(
                self.rank_sum / self.ranking_positions
                if self.ranking_positions
                else None
            ),
            high_nll_positions=list(self._high_nll),
            overflowed=bool(
                value is not None and math.isinf(value)
            ),
            undefined_reason=(
                None
                if self.total_tokens
                else "no valid target tokens were scored"
            ),
        )

    @property
    def macro_average_document_perplexity(self) -> float | None:
        """The mean of per-document perplexities.

        Reported under its own name because it is *not* corpus perplexity,
        and conflating the two is the standard way to make a long-document
        corpus look easier than it is. A document of ten tokens counts as
        much as one of ten thousand here.
        """

        rows = self._grouped(self._by_document, "document")

        values = [
            row["perplexity"]
            for row in rows
            if row["perplexity"] is not None
        ]

        if not values:
            return None

        return sum(values) / len(values)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PerplexityComparisonResult:
    """Reference against candidate."""

    reference_perplexity: float | None
    candidate_perplexity: float | None

    reference_mean_nll: float | None
    candidate_mean_nll: float | None

    absolute_change: float | None
    relative_change_percent: float | None
    ratio: float | None

    delta_mean_nll: float | None
    delta_bits_per_token: float | None

    reference_tokens: int
    candidate_tokens: int

    comparable: bool
    note: str

    target_accuracy_change: float | None = None

    per_document: list = field(default_factory=list)
    per_category: list = field(default_factory=list)

    @property
    def direction(self) -> str:

        if self.delta_mean_nll is None:
            return "undefined"

        if abs(self.delta_mean_nll) < 1e-12:
            return "unchanged"

        return "worse" if self.delta_mean_nll > 0 else "better"

    def as_dict(self) -> dict:
        return {
            "reference_perplexity": _json_number(
                self.reference_perplexity
            ),
            "reference_perplexity_status": _number_status(
                self.reference_perplexity
            ),
            "candidate_perplexity": _json_number(
                self.candidate_perplexity
            ),
            "candidate_perplexity_status": _number_status(
                self.candidate_perplexity
            ),
            "reference_mean_nll": self.reference_mean_nll,
            "candidate_mean_nll": self.candidate_mean_nll,
            "absolute_change": _json_number(self.absolute_change),
            "relative_change_percent": _json_number(
                self.relative_change_percent
            ),
            "ratio": _json_number(self.ratio),
            "delta_mean_nll": self.delta_mean_nll,
            "delta_bits_per_token": self.delta_bits_per_token,
            "reference_tokens": self.reference_tokens,
            "candidate_tokens": self.candidate_tokens,
            "comparable": self.comparable,
            "direction": self.direction,
            "target_accuracy_change": self.target_accuracy_change,
            "per_document": list(self.per_document),
            "per_category": list(self.per_category),
            "note": self.note,
        }


def compare(
    reference: PerplexityResult,
    candidate: PerplexityResult,
) -> PerplexityComparisonResult:
    """Compare two evaluations.

    The ratio and the relative change are computed from the *difference of
    mean NLLs* rather than from the perplexities:

        ratio = exp(candidate_mean_nll - reference_mean_nll)
        relative change = 100 * expm1(delta)

    This is exact where the perplexity route is not. Dividing two
    exponentials loses precision when both are large, and both are infinite
    for a badly degraded candidate, in which case the quotient is NaN while
    the delta is perfectly well defined. ``expm1`` is used because for a
    small delta — the usual case, where quantization costs a fraction of a
    percent — ``exp(delta) - 1`` loses most of its significant digits.

    Quantization is not assumed to make perplexity worse. A candidate can
    score better, by chance or because rounding happened to help, and the
    sign is reported rather than described as degradation.
    """

    comparable = (
        reference.valid_tokens == candidate.valid_tokens
        and reference.valid_tokens > 0
        and reference.vocabulary_size == candidate.vocabulary_size
    )

    if reference.valid_tokens != candidate.valid_tokens:
        note = (
            f"The two evaluations scored different token counts "
            f"({reference.valid_tokens} and {candidate.valid_tokens}), so "
            f"they are not directly comparable: a perplexity difference "
            f"here could be a difference in what was scored rather than in "
            f"how well it was predicted. Use identical inputs, masks and "
            f"windows for both."
        )

    elif not reference.valid_tokens:
        note = "Neither evaluation scored any tokens."

    elif reference.vocabulary_size != candidate.vocabulary_size:
        note = (
            "The vocabularies differ, so the perplexities are over "
            "different prediction problems and cannot be compared."
        )

    else:
        note = (
            "Identical token counts and vocabulary: the comparison isolates "
            "prediction quality. Ratio and relative change are derived from "
            "the difference of mean NLLs, which stays exact when the "
            "perplexities overflow."
        )

    reference_mean = reference.mean_nll
    candidate_mean = candidate.mean_nll

    if reference_mean is None or candidate_mean is None:
        return PerplexityComparisonResult(
            reference_perplexity=reference.perplexity,
            candidate_perplexity=candidate.perplexity,
            reference_mean_nll=reference_mean,
            candidate_mean_nll=candidate_mean,
            absolute_change=None,
            relative_change_percent=None,
            ratio=None,
            delta_mean_nll=None,
            delta_bits_per_token=None,
            reference_tokens=reference.valid_tokens,
            candidate_tokens=candidate.valid_tokens,
            comparable=False,
            note=note + " One side has no mean NLL, so no change is defined.",
        )

    delta = candidate_mean - reference_mean

    ratio = (
        math.exp(delta)
        if delta <= MAX_EXPONENT
        else float("inf")
    )

    relative = (
        100.0 * math.expm1(delta)
        if delta <= MAX_EXPONENT
        else float("inf")
    )

    absolute = (
        candidate.perplexity - reference.perplexity
        if reference.perplexity is not None
        and candidate.perplexity is not None
        and math.isfinite(reference.perplexity)
        and math.isfinite(candidate.perplexity)
        else (
            float("inf")
            if candidate.perplexity is not None
            and math.isinf(candidate.perplexity)
            else None
        )
    )

    accuracy_change = (
        candidate.target_top1_accuracy - reference.target_top1_accuracy
        if reference.target_top1_accuracy is not None
        and candidate.target_top1_accuracy is not None
        else None
    )

    return PerplexityComparisonResult(
        reference_perplexity=reference.perplexity,
        candidate_perplexity=candidate.perplexity,
        reference_mean_nll=reference_mean,
        candidate_mean_nll=candidate_mean,
        absolute_change=absolute,
        relative_change_percent=relative,
        ratio=ratio,
        delta_mean_nll=delta,
        delta_bits_per_token=delta / LN_2,
        reference_tokens=reference.valid_tokens,
        candidate_tokens=candidate.valid_tokens,
        comparable=comparable,
        note=note,
        target_accuracy_change=accuracy_change,
        per_document=_compare_groups(
            reference.per_document, candidate.per_document, "document"
        ),
        per_category=_compare_groups(
            reference.per_category, candidate.per_category, "category"
        ),
    )


def _compare_groups(
    reference_rows: list,
    candidate_rows: list,
    label: str,
) -> list[dict]:

    candidate_by_key = {row[label]: row for row in candidate_rows}

    rows = []

    for reference_row in reference_rows:

        key = reference_row[label]

        candidate_row = candidate_by_key.get(key)

        if candidate_row is None:
            continue

        reference_mean = reference_row["mean_nll"]
        candidate_mean = candidate_row["mean_nll"]

        if reference_mean is None or candidate_mean is None:
            continue

        delta = candidate_mean - reference_mean

        rows.append(
            {
                label: key,
                "reference_perplexity": reference_row["perplexity"],
                "candidate_perplexity": candidate_row["perplexity"],
                "delta_mean_nll": delta,
                "ratio": (
                    math.exp(delta) if delta <= MAX_EXPONENT else None
                ),
                "relative_change_percent": (
                    100.0 * math.expm1(delta)
                    if delta <= MAX_EXPONENT
                    else None
                ),
                "valid_tokens": reference_row["valid_tokens"],
            }
        )

    return rows


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class PerplexityEvaluator:
    """Scores logits against target tokens, in chunks."""

    def __init__(self, config: PerplexityConfig | None = None):

        self.config = config or PerplexityConfig()

    def _accumulation_dtype(self, device: torch.device) -> torch.dtype:

        requested = self.config.accumulation_dtype

        if requested is not None:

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
                    f"{device.type} backend has no float64."
                )

            return requested

        if distributions.device_supports_float64(device):
            return torch.float64

        return torch.float32

    @torch.no_grad()
    def evaluate(
        self,
        logits: torch.Tensor,
        alignment: LogitsAlignment | str,
        input_ids: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        target_mask: torch.Tensor | None = None,
        document: str | None = None,
        category: str | None = None,
        accumulator: PerplexityAccumulator | None = None,
    ) -> PerplexityResult:
        """Score one batch and return the result.

        Passing an ``accumulator`` folds this batch into a running corpus
        total instead of finalizing a standalone result; the returned result
        then describes the corpus so far.
        """

        aligned = prepare_targets(
            logits,
            alignment,
            input_ids=input_ids,
            targets=targets,
            attention_mask=attention_mask,
            target_mask=target_mask,
        )

        resolution = distributions.resolve_metric_dtype(
            aligned.logits, self.config.metric_dtype
        )

        accumulation = self._accumulation_dtype(aligned.logits.device)

        own = accumulator is None

        running = accumulator or PerplexityAccumulator(
            config=self.config,
            accumulation_dtype=accumulation,
            device=aligned.logits.device,
        )

        if own:
            running.excluded_tokens += aligned.excluded_count

        count = aligned.valid_count

        for index_slice in positions_module.chunk_slices(
            count, self.config.chunk_size
        ):

            logits_chunk = aligned.logits[index_slice]
            targets_chunk = aligned.targets[index_slice]

            distributions.assert_finite(
                logits_chunk, "logits", "the scored positions"
            )

            losses = token_nll(
                logits_chunk, targets_chunk, resolution.metric_dtype
            )

            running.update(
                losses,
                sequence_index=aligned.sequence_index[index_slice],
                document=document,
                category=category,
                offset=index_slice.start,
            )

            if self.config.compute_target_ranking:
                running.update_ranking(
                    distributions.to_metric_dtype(
                        logits_chunk, resolution.metric_dtype
                    ),
                    targets_chunk,
                )

            del logits_chunk, targets_chunk, losses

        return running.finalize(
            vocabulary_size=aligned.vocabulary_size,
            metric_dtype=str(resolution.metric_dtype),
            device=str(aligned.logits.device),
            excluded_tokens=(
                aligned.excluded_count if own else None
            ),
        )
