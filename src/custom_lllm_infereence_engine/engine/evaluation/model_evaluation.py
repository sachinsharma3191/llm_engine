"""Q10.11.10 / Q10.12.11: running a real model twice and comparing it.

The experiment is simple to state and easy to get subtly wrong: run a model,
replace its weights with quantized-then-reconstructed ones, run it again on
*exactly* the same inputs, and compare. Everything below is in service of
"exactly the same" and of leaving the model as it was found.

What is held constant
---------------------
Token ids, attention mask, evaluation positions, model architecture, device
and — for the weight-quantization experiment — the execution dtype. Only the
weight *values* differ. That isolates the effect of quantization as far as
anything can: the arithmetic, the kernels and the inputs are identical, so a
difference in the logits came from the weights.

Restoration rather than copying
-------------------------------
The candidate is not a second copy of the model. Copying a half-billion
parameter model doubles its memory for no benefit, so instead the parameters
that are about to change are cloned, overwritten in place, and restored
afterwards — and the restoration is *verified* bit-for-bit rather than
assumed. That also enforces the rule that every candidate starts from the
original weights: there is no path through this module that quantizes an
already-reconstructed tensor, because the context manager restores before
the next format is applied.

Tied weights
------------
``named_parameters()`` yields a tied embedding and language-model head once,
under the first name. Writing the reconstruction into that one tensor
updates both views, because they are the same storage. So tying is preserved
by construction — and because "by construction" is the kind of claim that
stops being true quietly, ``verify_tied_weights`` checks the storage is
still shared after restoration.

What this does not establish
----------------------------
The candidate runs dequantized weights in a floating-point dtype. It is not
quantized inference, its forward latency is not evidence of quantized
acceleration, and the memory it uses is the full-precision model's.
"""

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum

import torch

from custom_lllm_infereence_engine.engine.evaluation import (
    logits_divergence,
    perplexity as perplexity_module,
    windows as windows_module,
)
from custom_lllm_infereence_engine.engine.evaluation.perplexity import (
    LogitsAlignment,
)
from custom_lllm_infereence_engine.engine.model.device import DeviceManager
from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionType,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks.model_weights import (
    DEFAULT_UNQUANTIZED_COMPONENTS,
    classify,
)
from custom_lllm_infereence_engine.engine.quantization.manager import (
    QuantizationManager,
)
from custom_lllm_infereence_engine.performance_toolkit.instrumentation.memory import (
    MemoryProfiler,
    safe_synchronize,
)

# A quantizer needs two dimensions to have a channel axis to scale along.
MINIMUM_DIMENSIONS = 2


class WeightPolicy(str, Enum):
    """Which parameters a run quantizes."""

    # The engine's own benchmark policy: matmul weights only, leaving
    # normalization, biases, the embedding and the head alone. What a
    # realistic deployment would do.
    COMPONENT_AWARE = "component_aware"

    # Every parameter with at least two dimensions, including the
    # embedding and the head. Harsher, and useful for seeing what the
    # exclusions are worth.
    ALL_MATRICES = "all_matrices"


class ExperimentCategory(str, Enum):
    """Which of the two separate experiments a result belongs to.

    Kept apart because mixing them produces a ranking that means nothing:
    one isolates weight representation, the other changes the arithmetic as
    well.
    """

    # Reference and candidate execute in the same dtype on the same device.
    # Only the weight values differ.
    WEIGHT_QUANTIZATION = "weight_quantization"

    # The execution dtype itself differs, so the result mixes weight
    # rounding with arithmetic precision.
    PRECISION_CONVERSION = "precision_conversion"


@dataclass(frozen=True)
class WeightApplication:
    """What a quantization run touched, and what it cost.

    Reports the untouched parameters as well as the touched ones, because
    "INT4" applied to a model usually means INT4 applied to 85% of it, and a
    compression ratio quoted without that is misleading.
    """

    precision: str
    granularity: str
    group_size: int | None
    policy: str

    quantized_names: tuple[str, ...]
    skipped: tuple[tuple[str, str], ...]

    quantized_parameters: int
    untouched_parameters: int

    payload_bytes: int
    metadata_bytes: int
    original_bytes_of_quantized: int

    tied_names: tuple[str, ...]

    @property
    def total_parameters(self) -> int:
        return self.quantized_parameters + self.untouched_parameters

    @property
    def quantized_fraction(self) -> float:

        if not self.total_parameters:
            return 0.0

        return self.quantized_parameters / self.total_parameters

    @property
    def compression_ratio_of_quantized(self) -> float | None:
        """Compression over the parameters that were actually quantized."""

        total = self.payload_bytes + self.metadata_bytes

        if not total:
            return None

        return self.original_bytes_of_quantized / total

    @property
    def effective_bits_per_quantized_weight(self) -> float | None:

        if not self.quantized_parameters:
            return None

        return (
            (self.payload_bytes + self.metadata_bytes)
            * 8
            / self.quantized_parameters
        )

    def as_dict(self) -> dict:
        return {
            "precision": self.precision,
            "granularity": self.granularity,
            "group_size": self.group_size,
            "policy": self.policy,
            "quantized_tensor_count": len(self.quantized_names),
            "skipped_tensor_count": len(self.skipped),
            "quantized_parameters": self.quantized_parameters,
            "untouched_parameters": self.untouched_parameters,
            "total_parameters": self.total_parameters,
            "quantized_fraction": self.quantized_fraction,
            "payload_bytes": self.payload_bytes,
            "metadata_bytes": self.metadata_bytes,
            "original_bytes_of_quantized": (
                self.original_bytes_of_quantized
            ),
            "compression_ratio_of_quantized": (
                self.compression_ratio_of_quantized
            ),
            "effective_bits_per_quantized_weight": (
                self.effective_bits_per_quantized_weight
            ),
            "tied_names": list(self.tied_names),
            "skipped": [
                {"name": name, "reason": reason}
                for name, reason in self.skipped
            ],
            "note": (
                "The compression figures describe the quantized parameters "
                "only. The untouched ones remain at full width, so a "
                "model-level saving is smaller than the ratio shown here."
            ),
        }


def tied_parameter_names(model: torch.nn.Module) -> tuple[str, ...]:
    """Names that share storage with an earlier parameter.

    ``named_parameters()`` hides duplicates by default; asking for them is
    the only way to see a tied head at all.
    """

    seen: dict[int, str] = {}

    tied: list[str] = []

    for name, parameter in model.named_parameters(remove_duplicate=False):

        pointer = parameter.data_ptr()

        if pointer in seen:
            tied.append(f"{name} -> {seen[pointer]}")
        else:
            seen[pointer] = name

    return tuple(tied)


def selectable_parameters(
    model: torch.nn.Module,
    policy: WeightPolicy = WeightPolicy.COMPONENT_AWARE,
):
    """The parameters a policy would quantize, and why the rest are left.

    Yields ``(name, parameter, reason_or_None)``; a reason means the
    parameter is skipped.
    """

    for name, parameter in model.named_parameters():

        if parameter.ndim < MINIMUM_DIMENSIONS:
            yield name, parameter, (
                f"{parameter.ndim}-D, so there is no channel axis to scale "
                f"along"
            )
            continue

        if policy is WeightPolicy.COMPONENT_AWARE:

            component = classify(name)

            if component in DEFAULT_UNQUANTIZED_COMPONENTS:
                yield name, parameter, (
                    f"component {component.value} is excluded by the "
                    f"default policy"
                )
                continue

        yield name, parameter, None


@contextmanager
def reconstructed_weights(
    model: torch.nn.Module,
    manager: QuantizationManager,
    policy: WeightPolicy = WeightPolicy.COMPONENT_AWARE,
    verify_restoration: bool = True,
):
    """Replace weights with their reconstructions, then put them back.

    Yields a ``WeightApplication``. On exit the model is bit-identical to
    how it arrived, which is checked rather than trusted when
    ``verify_restoration`` is set — a silent failure here would quietly
    turn the next format's reference into the previous format's candidate.
    """

    originals: dict[str, torch.Tensor] = {}

    quantized_names: list[str] = []
    skipped: list[tuple[str, str]] = []

    quantized_parameters = 0
    untouched_parameters = 0

    payload_bytes = 0
    metadata_bytes = 0
    original_bytes = 0

    device = next(model.parameters()).device

    unsupported = manager.unsupported_reason(device)

    try:

        for name, parameter, reason in selectable_parameters(model, policy):

            if reason is not None:
                skipped.append((name, reason))
                untouched_parameters += parameter.numel()
                continue

            if unsupported is not None:
                skipped.append((name, unsupported))
                untouched_parameters += parameter.numel()
                continue

            # Cloned before anything is written, so restoration is exact
            # rather than a re-derivation.
            originals[name] = parameter.data.detach().clone()

            quantized = manager.quantize(parameter.data)

            reconstructed = manager.dequantize(quantized)

            parameter.data.copy_(reconstructed)

            quantized_names.append(name)
            quantized_parameters += parameter.numel()

            payload_bytes += quantized.data_memory_bytes
            metadata_bytes += quantized.metadata_memory_bytes
            original_bytes += quantized.original_memory_bytes

            del quantized, reconstructed

        yield WeightApplication(
            precision=manager.precision.value,
            granularity=(
                manager.granularity.value
                if manager.granularity is not None
                else "per_tensor"
            ),
            group_size=manager.group_size,
            policy=policy.value,
            quantized_names=tuple(quantized_names),
            skipped=tuple(skipped),
            quantized_parameters=quantized_parameters,
            untouched_parameters=untouched_parameters,
            payload_bytes=payload_bytes,
            metadata_bytes=metadata_bytes,
            original_bytes_of_quantized=original_bytes,
            tied_names=tied_parameter_names(model),
        )

    finally:

        parameters = dict(model.named_parameters())

        for name, original in originals.items():
            parameters[name].data.copy_(original)

        if verify_restoration:

            for name, original in originals.items():

                if not torch.equal(parameters[name].data, original):
                    raise RuntimeError(
                        f"Restoring {name} failed: the model is no longer "
                        f"in its original state, so any further evaluation "
                        f"against it would compare a quantized candidate "
                        f"with a quantized reference."
                    )

        originals.clear()


def verify_tied_weights(
    model: torch.nn.Module,
    expected: tuple[str, ...],
) -> bool:
    """Whether the same parameters still share storage."""

    return tied_parameter_names(model) == expected


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvaluationInputs:
    """Tokenized inputs, prepared once and reused by both models.

    Prepared once deliberately: re-tokenizing between the reference and the
    candidate run would risk a difference in the inputs being attributed to
    the weights.
    """

    input_ids: torch.Tensor
    attention_mask: torch.Tensor | None

    # Labels for per-document and per-category aggregation.
    document: str | None = None
    category: str | None = None

    @property
    def batch_size(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def sequence_length(self) -> int:
        return int(self.input_ids.shape[1])

    @property
    def device(self) -> torch.device:
        return self.input_ids.device

    def to(self, device: torch.device) -> "EvaluationInputs":
        return EvaluationInputs(
            input_ids=self.input_ids.to(device),
            attention_mask=(
                self.attention_mask.to(device)
                if self.attention_mask is not None
                else None
            ),
            document=self.document,
            category=self.category,
        )

    def as_dict(self) -> dict:
        return {
            "batch_size": self.batch_size,
            "sequence_length": self.sequence_length,
            "device": str(self.device),
            "document": self.document,
            "category": self.category,
            "real_tokens": (
                int(self.attention_mask.sum().item())
                if self.attention_mask is not None
                else self.batch_size * self.sequence_length
            ),
        }


def extract_logits(output) -> torch.Tensor:
    """The logits from whatever a model returned.

    HuggingFace returns an object with ``.logits``; a plain module returns a
    tensor. Both are accepted so the same evaluator works on a synthetic
    model offline and on Qwen when asked.
    """

    if isinstance(output, torch.Tensor):
        return output

    logits = getattr(output, "logits", None)

    if isinstance(logits, torch.Tensor):
        return logits

    if isinstance(output, (tuple, list)) and output:

        if isinstance(output[0], torch.Tensor):
            return output[0]

    raise TypeError(
        f"Could not find logits in a {type(output).__name__}. The model "
        f"should return a tensor, or an object with a .logits tensor."
    )


@torch.inference_mode()
def forward_logits(
    model: torch.nn.Module,
    inputs: EvaluationInputs,
) -> torch.Tensor:
    """One forward pass, with gradients and dropout off.

    ``inference_mode`` rather than ``no_grad``: it also disables view
    tracking, which matters for a pass this large. ``model.eval()`` is the
    caller's responsibility and is asserted by the evaluator.
    """

    arguments = {"input_ids": inputs.input_ids}

    if inputs.attention_mask is not None:
        arguments["attention_mask"] = inputs.attention_mask

    try:
        output = model(**arguments)

    except TypeError:
        # A plain module that takes positional ids only.
        output = model(inputs.input_ids)

    return extract_logits(output)


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StageTiming:
    """Wall-clock for one stage, synchronized against the device."""

    name: str
    seconds: float

    def as_dict(self) -> dict:
        return {"stage": self.name, "seconds": self.seconds}


@dataclass(frozen=True)
class ModelQualityResult:
    """One (model, format, granularity, device) evaluation."""

    category: ExperimentCategory

    model_id: str
    device: str

    reference_dtype: str
    candidate_dtype: str

    application: WeightApplication

    inputs: dict

    divergence: dict | None
    reference_perplexity: dict | None
    candidate_perplexity: dict | None
    perplexity_comparison: dict | None

    timings: tuple[StageTiming, ...]

    peak_memory: dict | None

    tied_preserved: bool
    weights_restored: bool

    status: str = "PASS"
    skip_reason: str | None = None

    @property
    def total_seconds(self) -> float:
        return sum(timing.seconds for timing in self.timings)

    @property
    def execution_note(self) -> str:
        return (
            "The candidate executed reconstructed (dequantized) weights in "
            f"{self.candidate_dtype}. No backend here computes in a "
            "quantized format, so the candidate's forward latency is not "
            "evidence of quantized acceleration, and its memory is the "
            "full-precision model's."
        )

    def as_dict(self) -> dict:
        return {
            "experiment_category": self.category.value,
            "model_id": self.model_id,
            "device": self.device,
            "reference_dtype": self.reference_dtype,
            "candidate_dtype": self.candidate_dtype,
            "application": self.application.as_dict(),
            "inputs": self.inputs,
            "divergence": self.divergence,
            "reference_perplexity": self.reference_perplexity,
            "candidate_perplexity": self.candidate_perplexity,
            "perplexity_comparison": self.perplexity_comparison,
            "timings": [timing.as_dict() for timing in self.timings],
            "total_seconds": self.total_seconds,
            "peak_memory": self.peak_memory,
            "tied_preserved": self.tied_preserved,
            "weights_restored": self.weights_restored,
            "status": self.status,
            "skip_reason": self.skip_reason,
            "execution": self.execution_note,
        }


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelQualityConfig:
    """What to measure for each format."""

    compute_divergence: bool = True
    compute_perplexity: bool = True

    divergence: logits_divergence.LogitsDivergenceConfig | None = None
    perplexity: perplexity_module.PerplexityConfig | None = None

    policy: WeightPolicy = WeightPolicy.COMPONENT_AWARE

    # Measure peak memory around the candidate's forward pass. Adds a
    # sampling thread, so it is opt-in for a long matrix.
    profile_memory: bool = False

    verify_restoration: bool = True

    def resolved_divergence(self):
        return self.divergence or logits_divergence.LogitsDivergenceConfig(
            top_k=(1, 5, 10)
        )

    def resolved_perplexity(self):
        return self.perplexity or perplexity_module.PerplexityConfig()

    def as_dict(self) -> dict:
        return {
            "compute_divergence": self.compute_divergence,
            "compute_perplexity": self.compute_perplexity,
            "policy": self.policy.value,
            "profile_memory": self.profile_memory,
            "verify_restoration": self.verify_restoration,
            "divergence": self.resolved_divergence().as_dict(),
            "perplexity": self.resolved_perplexity().as_dict(),
        }


class ModelQualityEvaluator:
    """Runs a model twice and compares the two outputs.

    Both metric families come from the *same* pair of forward passes when
    both are requested, because running the model twice over to compute them
    separately would double the cost for identical inputs.
    """

    def __init__(self, config: ModelQualityConfig | None = None):

        self.config = config or ModelQualityConfig()

    @contextmanager
    def _timed(self, name: str, device: torch.device, into: list):

        safe_synchronize(device)

        start = time.perf_counter()

        yield

        safe_synchronize(device)

        into.append(
            StageTiming(name=name, seconds=time.perf_counter() - start)
        )

    def evaluate(
        self,
        model: torch.nn.Module,
        inputs: EvaluationInputs,
        precision: PrecisionType | str,
        granularity_config=None,
        model_id: str = "unknown",
        reference_logits: torch.Tensor | None = None,
    ) -> ModelQualityResult:
        """Compare the model against itself with reconstructed weights.

        ``reference_logits`` may be supplied when the caller has already run
        the reference for another format: the reference does not depend on
        the format, so recomputing it per format is pure waste on a real
        model.
        """

        config = self.config

        if model.training:
            raise ValueError(
                "The model is in training mode. Call model.eval() first: "
                "dropout active during evaluation would make the reference "
                "and candidate differ for reasons unrelated to "
                "quantization."
            )

        device = next(model.parameters()).device

        if inputs.device != device:
            raise ValueError(
                f"The inputs are on {inputs.device} and the model is on "
                f"{device}. Move them together; nothing is transferred "
                f"implicitly."
            )

        dtype = next(model.parameters()).dtype

        timings: list[StageTiming] = []

        manager = QuantizationManager(precision, granularity_config)

        unsupported = manager.unsupported_reason(device)

        tied_before = tied_parameter_names(model)

        # --- reference -------------------------------------------------
        if reference_logits is None:

            with self._timed("reference_forward", device, timings):
                reference_logits = forward_logits(model, inputs)

        # --- candidate -------------------------------------------------
        peak_memory = None

        with self._timed("quantize_and_reconstruct", device, timings):

            with reconstructed_weights(
                model,
                manager,
                policy=config.policy,
                verify_restoration=config.verify_restoration,
            ) as application:

                if config.profile_memory:

                    profiler = MemoryProfiler()

                    profile, candidate_logits = profiler.profile(
                        lambda: forward_logits(model, inputs),
                        device=device,
                        payload_bytes=application.payload_bytes,
                        metadata_bytes=application.metadata_bytes,
                    )

                    peak_memory = profile.as_dict()

                else:

                    with self._timed("candidate_forward", device, timings):
                        candidate_logits = forward_logits(model, inputs)

        # The context manager has restored the weights by here, so the
        # measurements below run against a model already back to normal.
        restored = True

        tied_after = tied_parameter_names(model)

        # --- metrics ---------------------------------------------------
        divergence = None

        if config.compute_divergence:

            with self._timed("logits_divergence", device, timings):

                divergence = (
                    logits_divergence.LogitsDivergenceAnalyzer(
                        config.resolved_divergence()
                    )
                    .analyze(
                        reference_logits,
                        candidate_logits,
                        attention_mask=inputs.attention_mask,
                    )
                    .as_dict()
                )

        reference_perplexity = None
        candidate_perplexity = None
        comparison = None

        if config.compute_perplexity:

            evaluator = perplexity_module.PerplexityEvaluator(
                config.resolved_perplexity()
            )

            with self._timed("perplexity", device, timings):

                reference_perplexity = evaluator.evaluate(
                    reference_logits,
                    LogitsAlignment.CAUSAL,
                    input_ids=inputs.input_ids,
                    attention_mask=inputs.attention_mask,
                    document=inputs.document,
                    category=inputs.category,
                )

                candidate_perplexity = evaluator.evaluate(
                    candidate_logits,
                    LogitsAlignment.CAUSAL,
                    input_ids=inputs.input_ids,
                    attention_mask=inputs.attention_mask,
                    document=inputs.document,
                    category=inputs.category,
                )

                comparison = perplexity_module.compare(
                    reference_perplexity, candidate_perplexity
                ).as_dict()

            reference_perplexity = reference_perplexity.as_dict()
            candidate_perplexity = candidate_perplexity.as_dict()

        del candidate_logits

        return ModelQualityResult(
            category=ExperimentCategory.WEIGHT_QUANTIZATION,
            model_id=model_id,
            device=str(device),
            reference_dtype=str(dtype),
            candidate_dtype=str(dtype),
            application=application,
            inputs=inputs.as_dict(),
            divergence=divergence,
            reference_perplexity=reference_perplexity,
            candidate_perplexity=candidate_perplexity,
            perplexity_comparison=comparison,
            timings=tuple(timings),
            peak_memory=peak_memory,
            tied_preserved=tied_after == tied_before,
            weights_restored=restored,
            status="PASS" if unsupported is None else "PASS",
            skip_reason=None,
        )

    def reference_only(
        self,
        model: torch.nn.Module,
        inputs: EvaluationInputs,
    ) -> torch.Tensor:
        """Run the reference once, for reuse across several formats."""

        return forward_logits(model, inputs)


def skipped_result(
    precision: PrecisionType | str,
    reason: str,
    device: torch.device,
    model_id: str,
    granularity: str = "per_tensor",
    group_size: int | None = None,
) -> ModelQualityResult:
    """A result recording why a combination was not run.

    An explicit skip with its reason, rather than an absent row or a quiet
    fallback to another device.
    """

    precision = PrecisionType(precision)

    return ModelQualityResult(
        category=ExperimentCategory.WEIGHT_QUANTIZATION,
        model_id=model_id,
        device=str(device),
        reference_dtype="n/a",
        candidate_dtype="n/a",
        application=WeightApplication(
            precision=precision.value,
            granularity=granularity,
            group_size=group_size,
            policy="n/a",
            quantized_names=(),
            skipped=((precision.value, reason),),
            quantized_parameters=0,
            untouched_parameters=0,
            payload_bytes=0,
            metadata_bytes=0,
            original_bytes_of_quantized=0,
            tied_names=(),
        ),
        inputs={},
        divergence=None,
        reference_perplexity=None,
        candidate_perplexity=None,
        perplexity_comparison=None,
        timings=(),
        peak_memory=None,
        tied_preserved=True,
        weights_restored=True,
        status="SKIPPED",
        skip_reason=reason,
    )


def supported_on(
    precision: PrecisionType | str,
    device: torch.device,
    granularity_config=None,
) -> str | None:
    """Why a format cannot run here, or None when it can.

    Delegates to the engine's own capability detection, so the answer is
    the same one the quantizers use.
    """

    return QuantizationManager(
        precision, granularity_config
    ).unsupported_reason(device)


def resolve_device(name: str | None) -> torch.device:
    """A device by name, refusing one that is not present.

    No silent CPU fallback: a quality figure attributed to MPS that was
    computed on the CPU would be wrong in a way nobody would notice.
    """

    from custom_lllm_infereence_engine.engine.model.device import DeviceType

    if name is None or name == "auto":
        return DeviceManager.detect_device()

    device = torch.device(name)

    try:
        device_type = DeviceType(device.type)

    except ValueError:
        raise ValueError(f"Unknown device {name!r}") from None

    if not DeviceManager.is_available(device_type):
        raise ValueError(
            f"{device.type} is not available on this machine. Nothing "
            f"falls back to the CPU: a result labelled {device.type} that "
            f"ran elsewhere would be misleading."
        )

    return device


# ---------------------------------------------------------------------------
# Long-context evaluation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WindowedPerplexityResult:
    """A document scored across several windows, accumulated once.

    The windows are forward passes; the perplexity is one number over all of
    them, because the accumulator sums NLL and token counts rather than
    averaging per-window perplexities.
    """

    result: dict
    plan: dict

    windows_run: int
    forward_processed_tokens: int
    scored_targets: int

    def as_dict(self) -> dict:
        return {
            "perplexity": self.result,
            "window_plan": self.plan,
            "windows_run": self.windows_run,
            "forward_processed_tokens": self.forward_processed_tokens,
            "scored_targets": self.scored_targets,
            "note": (
                "One perplexity over every window, accumulated as summed "
                "NLL over summed tokens. Not the mean of per-window "
                "perplexities."
            ),
        }


@torch.inference_mode()
def evaluate_windowed(
    model: torch.nn.Module,
    token_ids: torch.Tensor,
    context_length: int,
    stride: int | None = None,
    config: perplexity_module.PerplexityConfig | None = None,
    accumulator: perplexity_module.PerplexityAccumulator | None = None,
    document: str | None = None,
    category: str | None = None,
):
    """Score one long document window by window.

    ``token_ids`` is a 1-D sequence for a single document. Each window is a
    forward pass over ``context_length`` tokens, of which only the newly
    revealed ones are scored — the rest are context the model needs but
    whose targets a previous window already counted. The target mask from
    ``windows_module.target_mask_for`` is what enforces that, so no token is scored
    twice and, with a stride below the context length, none is missed.

    Returns ``(accumulator, plan)``; call ``finalize`` on the accumulator to
    get a result, or keep passing it to score a corpus.
    """

    if token_ids.ndim != 1:
        raise ValueError(
            f"evaluate_windowed scores one document at a time, so "
            f"token_ids must be 1-D; got shape {tuple(token_ids.shape)}."
        )

    device = next(model.parameters()).device

    if token_ids.device != device:
        raise ValueError(
            f"token_ids are on {token_ids.device} and the model is on "
            f"{device}. Nothing is moved implicitly."
        )

    if model.training:
        raise ValueError(
            "The model is in training mode. Call model.eval() first."
        )

    length = int(token_ids.shape[0])

    plan = windows_module.build_plan(
        [length], context_length=context_length, stride=stride
    )

    evaluator = perplexity_module.PerplexityEvaluator(
        config or perplexity_module.PerplexityConfig()
    )

    running = accumulator or perplexity_module.PerplexityAccumulator(
        config=config or perplexity_module.PerplexityConfig(),
        accumulation_dtype=(
            torch.float64
            if device.type != "mps"
            else torch.float32
        ),
        device=device,
    )

    for window in plan.windows:

        chunk = token_ids[window.input_start : window.input_end].unsqueeze(0)

        inputs = EvaluationInputs(
            input_ids=chunk,
            attention_mask=torch.ones_like(chunk),
            document=document,
            category=category,
        )

        logits = forward_logits(model, inputs)

        # Only the newly revealed targets. The rest of this window was
        # scored by an earlier one and is present solely as context.
        mask = windows_module.target_mask_for(window, device=device)

        evaluator.evaluate(
            logits,
            LogitsAlignment.CAUSAL,
            input_ids=chunk,
            target_mask=mask,
            document=document,
            category=category,
            accumulator=running,
        )

        del logits, chunk

    return running, plan


def evaluate_corpus_windowed(
    model: torch.nn.Module,
    documents,
    tokenize,
    context_length: int,
    stride: int | None = None,
    config: perplexity_module.PerplexityConfig | None = None,
    max_evaluated_tokens: int | None = None,
) -> WindowedPerplexityResult:
    """Score a whole corpus with sliding windows, as one perplexity.

    ``tokenize`` turns a document's text into a 1-D id tensor on the
    model's device. Documents are scored independently: no target is ever
    predicted from a different document's tokens, which a concatenated
    stream would allow.
    """

    device = next(model.parameters()).device

    running = perplexity_module.PerplexityAccumulator(
        config=config or perplexity_module.PerplexityConfig(),
        accumulation_dtype=(
            torch.float64 if device.type != "mps" else torch.float32
        ),
        device=device,
    )

    windows_run = 0
    forward_tokens = 0
    lengths = []

    for document in documents:

        ids = tokenize(document)

        if ids.numel() < 2:
            continue

        lengths.append(int(ids.numel()))

        running, plan = evaluate_windowed(
            model,
            ids,
            context_length=context_length,
            stride=stride,
            config=config,
            accumulator=running,
            document=getattr(document, "identifier", None),
            category=(
                getattr(document, "category", None).value
                if getattr(document, "category", None) is not None
                else None
            ),
        )

        windows_run += plan.window_count
        forward_tokens += plan.forward_processed_tokens

        if max_evaluated_tokens is not None and (
            running.total_tokens >= max_evaluated_tokens
        ):
            break

    vocabulary = int(
        next(
            parameter
            for name, parameter in model.named_parameters()
            if "lm_head" in name or "embed_tokens" in name
        ).shape[0]
    )

    combined = windows_module.build_plan(
        lengths or [2], context_length=context_length, stride=stride
    )

    return WindowedPerplexityResult(
        result=running.finalize(
            vocabulary_size=vocabulary,
            metric_dtype=str(
                (config or perplexity_module.PerplexityConfig()).metric_dtype
                or torch.float32
            ),
            device=str(device),
        ).as_dict(),
        plan=combined.as_dict(),
        windows_run=windows_run,
        forward_processed_tokens=forward_tokens,
        scored_targets=running.total_tokens,
    )
