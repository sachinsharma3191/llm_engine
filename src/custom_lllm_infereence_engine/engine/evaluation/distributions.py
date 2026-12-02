"""Numerically stable probability utilities over a vocabulary axis.

Shared by Q10.11 (logits divergence) and Q10.12 (perplexity), because both
reduce to the same two primitives: a stable log-softmax and a stable
log-sum-exp. Getting these wrong is the single easiest way to produce
plausible, wrong numbers over a 151,936-entry vocabulary.

What "stable" means here, concretely
------------------------------------
``log(softmax(x))`` is never computed. softmax underflows to zero for any
logit far below the maximum, and the logarithm of that is ``-inf``, which
then multiplies a zero probability in a KL sum and yields NaN.
``log_softmax`` computes ``x - logsumexp(x)`` and stays finite for every
finite input, so the KL summand is a finite product throughout.

No probability is ever clipped to an epsilon. Clipping would bound the
reported divergence by an arbitrary constant chosen for the convenience of
the implementation, which is exactly the kind of quiet floor that makes a
quantization format look better than it is. Where a quantity is genuinely
undefined it is reported as undefined.

dtype policy
------------
Metric computation never runs in a 16-bit dtype. float16 has about three
decimal digits and a maximum of 65,504; a vocabulary-sized sum of squared
logit differences overflows it, and a mean of 151,936 terms loses most of
its significance. So float16 and bfloat16 inputs are promoted to float32,
which is reported rather than silently applied. float64 is preserved when it
is asked for *and* the device supports it — which on Apple MPS it does not,
and that refusal is explicit rather than a silent downgrade.
"""

from dataclasses import dataclass
from enum import Enum

import torch

from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionManager,
    PrecisionType,
)

# Input dtypes a model's logits can plausibly arrive in.
SUPPORTED_INPUT_DTYPES: tuple[torch.dtype, ...] = (
    torch.float64,
    torch.float32,
    torch.float16,
    torch.bfloat16,
)

# Dtypes metrics may be accumulated in. Deliberately excludes the 16-bit
# types: see the module docstring.
SUPPORTED_METRIC_DTYPES: tuple[torch.dtype, ...] = (
    torch.float32,
    torch.float64,
)

# Promotion applied to a 16-bit input.
PROMOTED_DTYPE = torch.float32

# ln(2), for bits-per-token conversions and the Jensen-Shannon bound.
LN_2 = 0.6931471805599453


class DtypePolicy(str, Enum):
    """How the metric dtype was arrived at, reported with every result."""

    # The input dtype was already a supported metric dtype.
    AS_PROVIDED = "as_provided"

    # A 16-bit input was promoted to float32.
    PROMOTED = "promoted"

    # float64 was requested and the device supports it.
    PRESERVED_FLOAT64 = "preserved_float64"

    # float64 was requested but the device cannot provide it. This is an
    # error, not a downgrade; the value exists so the refusal can name it.
    FLOAT64_UNAVAILABLE = "float64_unavailable"


@dataclass(frozen=True)
class DtypeResolution:
    """The chosen metric dtype and why."""

    input_dtype: torch.dtype
    metric_dtype: torch.dtype
    policy: DtypePolicy
    device: str

    # The numerical ceiling of the chosen dtype, so a report can say what
    # would overflow rather than leaving it implicit.
    max_representable: float
    epsilon: float

    @property
    def was_promoted(self) -> bool:
        return self.policy is DtypePolicy.PROMOTED

    def as_dict(self) -> dict:
        return {
            "input_dtype": str(self.input_dtype),
            "metric_dtype": str(self.metric_dtype),
            "policy": self.policy.value,
            "device": self.device,
            "max_representable": self.max_representable,
            "epsilon": self.epsilon,
            "note": self.note,
        }

    @property
    def note(self) -> str:

        if self.policy is DtypePolicy.PROMOTED:
            return (
                f"{self.input_dtype} inputs were promoted to "
                f"{self.metric_dtype} for metric computation. A "
                f"vocabulary-sized reduction in {self.input_dtype} would "
                f"lose most of its significance and can overflow; the "
                f"promotion is lossless, since every 16-bit value is exactly "
                f"representable in float32."
            )

        if self.policy is DtypePolicy.PRESERVED_FLOAT64:
            return (
                "float64 was requested and this device supports it, so "
                "accumulation is in float64. Logits produced by a float32 "
                "model are exactly representable in float64, so this adds "
                "accumulation headroom rather than precision to the inputs."
            )

        return (
            f"Metrics computed in {self.metric_dtype}, the input's own "
            f"dtype."
        )


def validate_input_dtype(logits: torch.Tensor, name: str = "logits") -> None:
    """Refuse a dtype this module will not compute over.

    Integer and complex logits are a caller error rather than something to
    coerce: an integer logits tensor almost always means an argmax or a token
    id was passed by mistake, and silently converting it would produce
    confident nonsense.
    """

    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(logits)}")

    if logits.dtype not in SUPPORTED_INPUT_DTYPES:
        raise ValueError(
            f"{name} has dtype {logits.dtype}, which this evaluator does "
            f"not accept. Supported: "
            f"{', '.join(str(dtype) for dtype in SUPPORTED_INPUT_DTYPES)}. "
            f"An integer dtype here usually means token ids were passed "
            f"where logits were expected."
        )


def device_supports_float64(device: torch.device) -> bool:
    """Whether float64 is usable on this device, by the engine's own probe.

    Reuses ``PrecisionManager`` rather than hardcoding "MPS has no double":
    the engine already establishes this by probing, and a second opinion here
    could disagree with it.
    """

    return PrecisionManager.supports_conversion(device, PrecisionType.FP64)


def resolve_metric_dtype(
    logits: torch.Tensor,
    requested: torch.dtype | None = None,
) -> DtypeResolution:
    """Decide what dtype to compute metrics in.

    ``requested`` None means "use float32, or the input's dtype if it is
    already float32 or float64". Asking for float64 on a device without it is
    an error: silently computing in float32 instead would make a result
    labelled float64 a lie.
    """

    validate_input_dtype(logits)

    device = logits.device

    if requested is not None:

        if requested not in SUPPORTED_METRIC_DTYPES:
            raise ValueError(
                f"Metric dtype {requested} is not supported. Choose from "
                f"{', '.join(str(d) for d in SUPPORTED_METRIC_DTYPES)}. "
                f"A 16-bit accumulation dtype is refused rather than "
                f"offered: a vocabulary-sized reduction in float16 "
                f"overflows."
            )

        if requested is torch.float64 and not device_supports_float64(device):
            raise ValueError(
                f"float64 metric computation was requested but the "
                f"{device.type} backend does not support float64. Nothing "
                f"falls back to float32 silently, because a result labelled "
                f"float64 that was computed in float32 is worse than a "
                f"refusal. Either request float32, or move the logits to a "
                f"device with double precision."
            )

        metric_dtype = requested

        policy = (
            DtypePolicy.PRESERVED_FLOAT64
            if requested is torch.float64
            else (
                DtypePolicy.AS_PROVIDED
                if logits.dtype is requested
                else DtypePolicy.PROMOTED
            )
        )

    elif logits.dtype in SUPPORTED_METRIC_DTYPES:
        metric_dtype = logits.dtype
        policy = DtypePolicy.AS_PROVIDED

    else:
        metric_dtype = PROMOTED_DTYPE
        policy = DtypePolicy.PROMOTED

    info = torch.finfo(metric_dtype)

    return DtypeResolution(
        input_dtype=logits.dtype,
        metric_dtype=metric_dtype,
        policy=policy,
        device=str(device),
        max_representable=info.max,
        epsilon=info.eps,
    )


def require_same_device(
    first: torch.Tensor,
    second: torch.Tensor,
    first_name: str = "reference",
    second_name: str = "candidate",
) -> None:
    """Refuse a cross-device comparison rather than moving a tensor.

    Moving one silently would hide a real mistake — comparing a CPU
    reference against an MPS candidate is almost never intended — and would
    make the reported device wrong.
    """

    if first.device != second.device:
        raise ValueError(
            f"{first_name} is on {first.device} and {second_name} is on "
            f"{second.device}. Nothing is moved implicitly: a comparison "
            f"across devices is usually a mistake, and transferring would "
            f"also make the reported device and timings meaningless. Move "
            f"them to the same device first."
        )


def to_metric_dtype(
    logits: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Cast for metric computation, on the tensor's own device.

    ``.to(dtype)`` without a device argument, so nothing is transferred.
    Returns the input unchanged when it is already the right dtype, which
    keeps the common case allocation-free.
    """

    if logits.dtype is dtype:
        return logits

    return logits.to(dtype)


def assert_finite(
    logits: torch.Tensor,
    name: str = "logits",
    where: str = "the evaluated positions",
) -> None:
    """Refuse non-finite logits at positions that will be evaluated.

    NaN or infinity here is not a numerical subtlety to absorb: it means the
    forward pass produced garbage, and every metric downstream would be NaN
    or silently wrong. Non-finite values at *excluded* positions are not
    checked and are documented as ignored — a padded position's logits are
    whatever the model produced for a pad token and are never read.
    """

    if logits.numel() == 0:
        return

    finite = torch.isfinite(logits)

    if bool(finite.all().item()):
        return

    nan_count = int(torch.isnan(logits).sum().item())
    infinite_count = int(torch.isinf(logits).sum().item())

    raise ValueError(
        f"{name} contains {nan_count} NaN and {infinite_count} infinite "
        f"values at {where}. These are refused rather than masked: a "
        f"non-finite logit means the forward pass failed, and every metric "
        f"computed from it would be meaningless. Non-finite values at "
        f"excluded positions are ignored and not checked."
    )


# ---------------------------------------------------------------------------
# The primitives
# ---------------------------------------------------------------------------

def log_softmax(
    logits: torch.Tensor,
    dtype: torch.dtype | None = None,
    dim: int = -1,
) -> torch.Tensor:
    """Log-probabilities over the vocabulary axis.

    ``x - logsumexp(x)``, as implemented by torch, which subtracts the
    maximum internally. Never ``log(softmax(x))``: that underflows for logits
    far below the maximum and produces ``-inf`` where a large finite negative
    number is correct.
    """

    if dtype is not None:
        logits = to_metric_dtype(logits, dtype)

    return torch.nn.functional.log_softmax(logits, dim=dim)


def softmax(
    logits: torch.Tensor,
    dtype: torch.dtype | None = None,
    dim: int = -1,
) -> torch.Tensor:
    """Probabilities over the vocabulary axis.

    Provided for the diagnostics that genuinely need probabilities — a
    confidence, a correct-token probability. Metrics use ``log_softmax`` and
    work in log space throughout.
    """

    if dtype is not None:
        logits = to_metric_dtype(logits, dtype)

    return torch.softmax(logits, dim=dim)


def log_sum_exp(
    logits: torch.Tensor,
    dtype: torch.dtype | None = None,
    dim: int = -1,
) -> torch.Tensor:
    """The log normalizer, which is the partition function's logarithm.

    Used directly by the NLL path: ``-log P(target) = logsumexp(x) -
    x[target]`` needs no probability tensor at all, which matters when the
    vocabulary is 151,936 wide.
    """

    if dtype is not None:
        logits = to_metric_dtype(logits, dtype)

    return torch.logsumexp(logits, dim=dim)


def log_midpoint(
    log_p: torch.Tensor,
    log_q: torch.Tensor,
) -> torch.Tensor:
    """log((P + Q) / 2), computed in log space.

    ``logaddexp(log_p, log_q) - log 2``. Computing it as ``log((exp(log_p) +
    exp(log_q)) / 2)`` would exponentiate first and lose every probability
    that underflows, which over a large vocabulary is most of them.
    """

    return torch.logaddexp(log_p, log_q) - LN_2


def is_normalized(
    probabilities: torch.Tensor,
    dim: int = -1,
    tolerance: float = 1e-5,
) -> torch.Tensor:
    """Whether each distribution sums to one, within tolerance.

    For the probability-taking APIs: a caller who supplies probabilities
    rather than logits has to be checked, because an unnormalized input would
    produce a divergence that is not a divergence.
    """

    totals = probabilities.sum(dim=dim)

    return (totals - 1.0).abs() <= tolerance


def validate_probabilities(
    probabilities: torch.Tensor,
    name: str = "probabilities",
    dim: int = -1,
    tolerance: float = 1e-5,
) -> None:
    """Check a supplied probability distribution.

    Negative entries and unnormalized rows are both refused. Zero entries are
    *allowed*: a zero probability is a legitimate distribution value, and the
    log-space path handles it by never taking its logarithm in isolation.
    """

    validate_input_dtype(probabilities, name)

    if bool((probabilities < 0).any().item()):
        raise ValueError(
            f"{name} contains negative values, so it is not a probability "
            f"distribution."
        )

    normalized = is_normalized(probabilities, dim=dim, tolerance=tolerance)

    if not bool(normalized.all().item()):

        totals = probabilities.sum(dim=dim)

        worst = (totals - 1.0).abs().max().item()

        raise ValueError(
            f"{name} is not normalized along dimension {dim}: the worst row "
            f"sums to {totals.flatten()[int((totals - 1.0).abs().flatten().argmax())]:.6g}, "
            f"off by {worst:.6g}, above the tolerance of {tolerance:g}. "
            f"Supply logits instead if the values are unnormalized scores."
        )


def log_probabilities_from(
    values: torch.Tensor,
    are_logits: bool = True,
    dtype: torch.dtype | None = None,
    dim: int = -1,
    name: str = "values",
) -> torch.Tensor:
    """Log-probabilities from either logits or probabilities.

    The probability path takes ``log`` of the supplied values, which is
    ``-inf`` wherever a probability is exactly zero. That is mathematically
    correct and is why the logits path is preferred: a zero probability
    carries no information about the log-domain quantity the metrics need, so
    a caller who has probabilities has already lost precision the logits
    would have kept. The resulting ``-inf`` is handled by the metrics, which
    multiply it by its own zero probability and define that term as zero —
    the standard convention, applied explicitly rather than by clipping.
    """

    if are_logits:
        return log_softmax(values, dtype=dtype, dim=dim)

    validate_probabilities(values, name=name, dim=dim)

    if dtype is not None:
        values = to_metric_dtype(values, dtype)

    return torch.log(values)


def vocabulary_size(logits: torch.Tensor) -> int:
    """The size of the last axis, which is the vocabulary axis throughout."""

    if logits.ndim == 0:
        raise ValueError(
            "A scalar has no vocabulary axis. Logits must have at least one "
            "dimension, the last being the vocabulary."
        )

    return int(logits.shape[-1])
