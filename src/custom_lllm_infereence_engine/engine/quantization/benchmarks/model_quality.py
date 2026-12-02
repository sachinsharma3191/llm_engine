"""Shared machinery for the Q10.11 and Q10.12 benchmark drivers.

Both drivers run the same experiment — reference model against
reconstructed-weight candidate, on identical inputs — and differ only in
which metrics they foreground. So the matrix, the model handling, the
tokenization and the row assembly live here, and each driver is a thin
command around them.

Offline by default
------------------
``--model synthetic`` builds a small Qwen-shaped causal LM from a seed and
tokenizes the corpus by a fixed character hash. Neither is a language model
or a tokenizer in any useful sense: the model is untrained and the
"tokenizer" is a hash. They exist so the whole pipeline — quantize,
reconstruct, run, compare, report — is exercisable and testable with no
network, and the numbers they produce describe the pipeline rather than any
model's quality. Every report says so.

``--model Qwen/Qwen2.5-0.5B`` uses the engine's real loader and the model's
own tokenizer, and downloads roughly a gigabyte the first time. It is opt-in
for that reason.
"""

import hashlib
from dataclasses import dataclass

import torch
import torch.nn as nn

from custom_lllm_infereence_engine.engine.evaluation import corpus as corpus_module
from custom_lllm_infereence_engine.engine.evaluation.model_evaluation import (
    EvaluationInputs,
    ModelQualityConfig,
    ModelQualityEvaluator,
    WeightPolicy,
    resolve_device,
    skipped_result,
    supported_on,
)
from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)

SYNTHETIC = "synthetic"

DEFAULT_REAL_MODEL = "Qwen/Qwen2.5-0.5B"

# Small enough to run a full matrix in seconds, shaped like the real thing
# so the component policy and the tied head are exercised.
SYNTHETIC_HIDDEN = 64
SYNTHETIC_VOCAB = 512
SYNTHETIC_INTERMEDIATE = 128
SYNTHETIC_LAYERS = 2

# Untrained random weights produce enormous logits, which saturate softmax
# and make every divergence zero. Scaling the initialization down puts the
# logits in a range where the metrics actually move, which is what makes the
# synthetic run a useful smoke test rather than a row of zeros.
SYNTHETIC_SCALE = 0.3


class _SyntheticLayer(nn.Module):
    """A decoder layer with the parameter names the classifier expects."""

    def __init__(self):
        super().__init__()

        self.self_attn = nn.Module()

        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(
                self.self_attn,
                name,
                nn.Linear(SYNTHETIC_HIDDEN, SYNTHETIC_HIDDEN, bias=False),
            )

        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(
            SYNTHETIC_HIDDEN, SYNTHETIC_INTERMEDIATE, bias=False
        )
        self.mlp.up_proj = nn.Linear(
            SYNTHETIC_HIDDEN, SYNTHETIC_INTERMEDIATE, bias=False
        )
        self.mlp.down_proj = nn.Linear(
            SYNTHETIC_INTERMEDIATE, SYNTHETIC_HIDDEN, bias=False
        )

        self.input_layernorm = nn.LayerNorm(SYNTHETIC_HIDDEN)
        self.post_attention_layernorm = nn.LayerNorm(SYNTHETIC_HIDDEN)

    def forward(self, hidden):

        attended = self.input_layernorm(hidden)

        attended = self.self_attn.o_proj(
            self.self_attn.v_proj(attended)
            + self.self_attn.q_proj(attended)
            + self.self_attn.k_proj(attended)
        )

        hidden = hidden + attended

        projected = self.post_attention_layernorm(hidden)

        projected = self.mlp.down_proj(
            torch.nn.functional.silu(self.mlp.gate_proj(projected))
            * self.mlp.up_proj(projected)
        )

        return hidden + projected


class _SyntheticTrunk(nn.Module):

    def __init__(self, layers: int):
        super().__init__()

        self.embed_tokens = nn.Embedding(SYNTHETIC_VOCAB, SYNTHETIC_HIDDEN)

        self.layers = nn.ModuleList(
            _SyntheticLayer() for _ in range(layers)
        )

        self.norm = nn.LayerNorm(SYNTHETIC_HIDDEN)

    def forward(self, input_ids):

        hidden = self.embed_tokens(input_ids)

        for layer in self.layers:
            hidden = layer(hidden)

        return self.norm(hidden)


@dataclass(frozen=True)
class _SyntheticOutput:
    """What the synthetic model returns when handed labels."""

    logits: torch.Tensor
    loss: torch.Tensor


class SyntheticCausalLM(nn.Module):
    """An untrained Qwen-shaped causal LM, for exercising the pipeline.

    Not a language model. Its perplexity is close to the vocabulary size
    because it has learned nothing, and no quality conclusion should be
    drawn from it. What it does provide is a tied head, the real parameter
    naming, and a forward pass — enough to test that quantization,
    reconstruction, restoration and the metrics all work end to end without
    a download.
    """

    def __init__(self, layers: int = SYNTHETIC_LAYERS, tie: bool = True):
        super().__init__()

        self.model = _SyntheticTrunk(layers)

        self.lm_head = nn.Linear(
            SYNTHETIC_HIDDEN, SYNTHETIC_VOCAB, bias=False
        )

        if tie:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids, attention_mask=None, labels=None):
        """Logits, or a HuggingFace-shaped output when labels are given.

        The labels path exists so the cross-check against a model's own
        causal loss can run offline. It shifts the way HuggingFace shifts —
        ``logits[:, :-1]`` against ``labels[:, 1:]`` — and ignores -100, so a
        caller that gets the alignment wrong gets a wrong number here too,
        which is the point. The real check against transformers runs against
        Qwen in the opt-in tests.
        """

        logits = self.lm_head(self.model(input_ids))

        if labels is None:
            return logits

        loss = nn.functional.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.shape[-1]).float(),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
            reduction="mean",
        )

        return _SyntheticOutput(logits=logits, loss=loss)


def build_synthetic_model(
    seed: int = 0,
    layers: int = SYNTHETIC_LAYERS,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> SyntheticCausalLM:
    """A seeded synthetic model, scaled into a usable logit range."""

    torch.manual_seed(seed)

    model = SyntheticCausalLM(layers=layers)

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.mul_(SYNTHETIC_SCALE)

    model = model.to(dtype=dtype)

    if device is not None:
        model = model.to(device)

    return model.eval()


def synthetic_token_ids(text: str, length: int) -> list[int]:
    """Deterministic ids from text, for the synthetic model.

    A fixed hash per character, not a tokenizer: it has no vocabulary, no
    merges and no notion of a word. It is reproducible, which is the only
    property the synthetic pipeline needs from it.
    """

    digest = hashlib.sha256(text.encode("utf-8")).digest()

    ids: list[int] = []

    position = 0

    while len(ids) < length:

        if position >= len(digest):
            digest = hashlib.sha256(digest).digest()
            position = 0

        ids.append(digest[position] * 2 + (position % 2))
        position += 1

    return [value % SYNTHETIC_VOCAB for value in ids[:length]]


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def prepare_synthetic_inputs(
    documents,
    sequence_length: int,
    device: torch.device,
    batch_size: int = 1,
) -> list[EvaluationInputs]:
    """One batch per document, tokenized by the character hash."""

    prepared: list[EvaluationInputs] = []

    for document in documents:

        ids = synthetic_token_ids(document.text, sequence_length)

        tensor = torch.tensor(
            [ids] * batch_size, dtype=torch.long, device=device
        )

        prepared.append(
            EvaluationInputs(
                input_ids=tensor,
                attention_mask=torch.ones_like(tensor),
                document=document.identifier,
                category=document.category.value,
            )
        )

    return prepared


def prepare_real_inputs(
    documents,
    tokenizer,
    sequence_length: int,
    device: torch.device,
    batch_size: int = 1,
) -> list[EvaluationInputs]:
    """One batch per document, using the model's own tokenizer.

    Truncated to the requested length and padded only when shorter, with
    the attention mask recording which positions are real. Documents are
    kept separate rather than concatenated, so no target is predicted from
    a different document's text.

    ``batch_size`` above one repeats the document down the batch. That
    exercises batched masking and aggregation without changing the corpus:
    the token count scales, every row is identical, and the perplexity is
    the same as at batch size one. It is not more text.
    """

    prepared: list[EvaluationInputs] = []

    for document in documents:

        encoded = tokenizer(
            document.text,
            return_tensors="pt",
            truncation=True,
            max_length=sequence_length,
        )

        ids = encoded["input_ids"].to(device)

        mask = encoded.get("attention_mask")

        mask = (
            mask.to(device)
            if mask is not None
            else torch.ones_like(ids)
        )

        if ids.shape[1] < 2:
            # Nothing to predict from a single token.
            continue

        if batch_size > 1:
            ids = ids.repeat(batch_size, 1)
            mask = mask.repeat(batch_size, 1)

        prepared.append(
            EvaluationInputs(
                input_ids=ids,
                attention_mask=mask,
                document=document.identifier,
                category=document.category.value,
            )
        )

    return prepared


# ---------------------------------------------------------------------------
# The matrix
# ---------------------------------------------------------------------------

# Direct floating-point conversions. Granularity does not apply: there is no
# scale to carve up, so grouping them would be an artificial configuration
# that measures nothing.
DIRECT_FLOAT_PRECISIONS = (
    PrecisionType.FP64,
    PrecisionType.FP32,
    PrecisionType.FP16,
    PrecisionType.BF16,
)

SCALED_PRECISIONS = (
    PrecisionType.INT32,
    PrecisionType.INT16,
    PrecisionType.INT8,
    PrecisionType.UINT8,
    PrecisionType.INT4,
    PrecisionType.UINT4,
    PrecisionType.FP8_E4M3,
    PrecisionType.FP8_E5M2,
    PrecisionType.FP8_E4M3FNUZ,
    PrecisionType.FP8_E5M2FNUZ,
    PrecisionType.FP4_E2M1,
    PrecisionType.NF4,
)

GROUP_SIZES = (32, 64, 128, 256)

SMOKE_PRECISIONS = (
    PrecisionType.FP16,
    PrecisionType.INT8,
    PrecisionType.INT4,
    PrecisionType.NF4,
    PrecisionType.FP8_E4M3,
)


def granularity_cases(precision: PrecisionType, mode: str):
    """The (label, config) pairs to evaluate for one format.

    A direct float conversion gets exactly one case and no grouping: its
    "quantization" is a cast, and applying a group size to it would produce
    a configuration the engine rejects or, worse, silently ignores.
    """

    if precision in DIRECT_FLOAT_PRECISIONS or not (
        QuantizerRegistry.supports_granularity(precision)
    ):
        return [("direct", None)]

    # An explicit per-tensor config rather than None. Passing None selects
    # each format's *legacy* path, and for NF4 that path already blocks at
    # 64 internally — so a row labelled "per_tensor" would have been
    # block-64 in disguise, and identical to the group_64 row beside it.
    if mode == "smoke":
        return [("per_tensor", _tensor()), ("group_64", _group(64))]

    if mode == "standard":
        return [
            ("per_tensor", _tensor()),
            ("per_channel", _channel()),
            ("group_64", _group(64)),
            ("group_128", _group(128)),
        ]

    return (
        [("per_tensor", _tensor()), ("per_channel", _channel())]
        + [(f"group_{size}", _group(size)) for size in GROUP_SIZES]
    )


def _group(size: int) -> QuantizationConfig:
    return QuantizationConfig(
        granularity=QuantizationGranularity.PER_GROUP, group_size=size
    )


def _tensor() -> QuantizationConfig:
    return QuantizationConfig(
        granularity=QuantizationGranularity.PER_TENSOR
    )


def _channel() -> QuantizationConfig:
    return QuantizationConfig(
        granularity=QuantizationGranularity.PER_CHANNEL
    )


def matrix_for(mode: str):
    """The (precision, label, config) triples a mode evaluates."""

    if mode == "smoke":
        precisions = SMOKE_PRECISIONS

    elif mode == "standard":
        precisions = DIRECT_FLOAT_PRECISIONS + SCALED_PRECISIONS

    elif mode == "exhaustive":
        precisions = DIRECT_FLOAT_PRECISIONS + SCALED_PRECISIONS

    else:
        raise ValueError(
            f"Unknown mode {mode!r}; choose smoke, standard or exhaustive"
        )

    cases = []

    for precision in precisions:

        for label, config in granularity_cases(precision, mode):
            cases.append((precision, label, config))

    return cases


def devices_for(requested: str | None) -> list[torch.device]:
    """Devices to run on. A named one must exist; auto takes what is here."""

    if requested and requested != "auto":
        return [resolve_device(requested)]

    found = [torch.device("cpu")]

    if torch.backends.mps.is_available():
        found.append(torch.device("mps"))

    if torch.cuda.is_available():
        found.append(torch.device("cuda"))

    return found


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def load_model(
    model_id: str,
    device: torch.device,
    precision_name: str,
    revision: str | None = None,
):
    """The synthetic model, or the real one through the engine's loader.

    ``revision`` pins the model and its tokenizer to one commit. The resolved
    commit hash is reported where transformers exposes it, so a run states
    which weights produced its numbers even when the revision was left
    unpinned and the hub later moves.
    """

    if model_id == SYNTHETIC:

        if revision:
            raise ValueError(
                "The synthetic model has no revisions; drop --model-revision "
                "or name a real model."
            )

        return (
            build_synthetic_model(device=device),
            None,
            "synthetic, untrained; not a language model",
        )

    from custom_lllm_infereence_engine.engine.model.loader import ModelLoader

    loaded = ModelLoader.load(
        model_id, device, PrecisionType(precision_name), revision=revision
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)

    resolved = resolved_revision(loaded.model)

    return (
        loaded.model.eval(),
        tokenizer,
        (
            f"{model_id} via engine ModelLoader at {precision_name}"
            f", revision {revision or 'unpinned'}"
            f"{f' (resolved {resolved})' if resolved else ''}"
        ),
    )


def resolved_revision(model) -> str | None:
    """The commit transformers actually loaded, when it recorded one."""

    for holder in (model, getattr(model, "config", None)):

        value = getattr(holder, "_commit_hash", None)

        if isinstance(value, str) and value:
            return value

    return None


def filter_cases(cases, granularity: str | None = None, group_size=None):
    """Narrow a matrix to one granularity, one group size, or both.

    A filter that matches nothing raises rather than running an empty matrix
    and reporting a clean pass over zero cases.
    """

    selected = list(cases)

    if granularity:

        wanted = granularity.lower()

        if wanted == "per_group":
            selected = [
                case for case in selected if case[1].startswith("group_")
            ]

        else:
            selected = [case for case in selected if case[1] == wanted]

    if group_size is not None:
        selected = [
            case for case in selected if case[1] == f"group_{group_size}"
        ]

    if not selected:
        available = sorted({case[1] for case in cases})

        raise ValueError(
            f"No case matches granularity={granularity!r} "
            f"group_size={group_size!r}. This matrix offers: "
            f"{', '.join(available)}."
        )

    return selected


def limit_inputs(inputs_list, max_tokens: int | None):
    """Trim prepared batches to a target-token budget.

    Returns the batches and a note of what the budget cost, because a
    perplexity over a truncated corpus is not the perplexity over the whole
    one and the report has to say so. Counting is on scored targets —
    sequence length minus one per sequence — not on input tokens.
    """

    if max_tokens is None:
        return list(inputs_list), None

    if max_tokens < 1:
        raise ValueError(f"max_tokens must be at least 1, got {max_tokens}")

    kept = []
    budget = 0

    for inputs in inputs_list:

        targets = inputs.batch_size * max(inputs.sequence_length - 1, 0)

        if budget + targets > max_tokens and kept:
            break

        kept.append(inputs)
        budget += targets

        if budget >= max_tokens:
            break

    dropped = len(inputs_list) - len(kept)

    return kept, {
        "max_tokens": max_tokens,
        "batches_kept": len(kept),
        "batches_dropped": dropped,
        "approximate_targets": budget,
        "note": (
            "Whole batches only: a batch is kept or dropped, never cut in "
            "half, so the budget is an upper bound that is not met exactly. "
            "A perplexity from a truncated corpus describes the kept "
            "documents and is not comparable with one over the whole corpus."
        ) if dropped else "the whole corpus fits the budget",
    }


def evaluate_matrix(
    model,
    inputs_list,
    device: torch.device,
    mode: str,
    config: ModelQualityConfig,
    model_id: str,
    on_row=None,
    cases=None,
):
    """Run every supported case, recording a skip reason for the rest.

    The reference forward runs once per input batch and is reused across
    every format, because the reference does not depend on the format and
    recomputing it would dominate a real model's runtime.

    ``cases`` overrides the mode's matrix, for a run narrowed to one
    granularity or group size.
    """

    evaluator = ModelQualityEvaluator(config)

    cases = list(cases) if cases is not None else matrix_for(mode)

    results = []

    for inputs in inputs_list:

        reference = evaluator.reference_only(model, inputs)

        for precision, label, granularity in cases:

            reason = supported_on(precision, device, granularity)

            if reason is not None:

                results.append(
                    skipped_result(
                        precision,
                        reason,
                        device,
                        model_id,
                        granularity=label,
                    )
                )

                if on_row is not None:
                    on_row(results[-1], inputs, label)

                continue

            try:
                result = evaluator.evaluate(
                    model,
                    inputs,
                    precision,
                    granularity,
                    model_id=model_id,
                    reference_logits=reference,
                )

            except Exception as error:  # noqa: BLE001 - reported, not raised

                results.append(
                    skipped_result(
                        precision,
                        f"{type(error).__name__}: {error}",
                        device,
                        model_id,
                        granularity=label,
                    )
                )

                if on_row is not None:
                    on_row(results[-1], inputs, label)

                continue

            results.append(result)

            if on_row is not None:
                on_row(result, inputs, label)

        del reference

    return results


def environment_note(model_id: str, corpus) -> dict:
    """What the run was, stated so a reader cannot over-read it."""

    synthetic = model_id == SYNTHETIC

    return {
        "model_id": model_id,
        "model_kind": "synthetic" if synthetic else "pretrained",
        "corpus": corpus.as_dict(),
        "caveat": (
            "The model is untrained and the tokenizer is a character hash, "
            "so these numbers exercise the evaluation pipeline and say "
            "nothing about any model's quality."
            if synthetic
            else "A small hand-written corpus, not a language-model quality "
            "benchmark. Perplexities describe this text only."
        ),
        "execution": (
            "The candidate executes reconstructed (dequantized) weights in "
            "a floating-point dtype. No backend here computes in a "
            "quantized format, so no latency below is evidence of "
            "quantized acceleration."
        ),
    }


# ---------------------------------------------------------------------------
# Choosing what to measure on, and where the report goes
# ---------------------------------------------------------------------------

LOCAL_DATASETS = ("local", "smoke")


def select_corpus(arguments, mode: str | None = None):
    """The corpus a run measures, and the metadata that identifies it.

    Local by default, so a benchmark never reaches the network as a side
    effect. A standard corpus such as WikiText-2 needs both its name and
    ``--allow-dataset-download``; a local file is read with neither. Nothing
    is substituted when a requested dataset is unavailable — the run fails
    instead, because a perplexity attributed to WikiText-2 that was measured
    on something else is worse than no perplexity at all.
    """

    from custom_lllm_infereence_engine.engine.evaluation import (
        standard_corpus as standard,
    )

    name = getattr(arguments, "dataset", None) or "local"

    mode = mode or getattr(arguments, "mode", "smoke")

    max_documents = getattr(arguments, "max_documents", None)
    category = getattr(arguments, "category", None)

    metadata: dict = {"dataset": name}

    if name in LOCAL_DATASETS:

        if name == "smoke" or (name == "local" and mode == "smoke"):
            chosen = corpus_module.smoke_corpus()

        else:
            chosen = corpus_module.local_corpus()

            if max_documents:
                chosen = chosen.first(max_documents)

    elif name.startswith("jsonl:"):
        chosen = corpus_module.from_jsonl(
            name[len("jsonl:"):], max_documents=max_documents
        )

    elif name.startswith("text:"):
        chosen = corpus_module.from_text_file(
            name[len("text:"):], max_documents=max_documents
        )

    else:
        request = standard.StandardCorpusRequest(
            key=name,
            split=getattr(arguments, "dataset_split", None),
            revision=getattr(arguments, "dataset_revision", None),
            boundary=getattr(arguments, "dataset_boundary", None),
            max_documents=max_documents,
            allow_download=bool(
                getattr(arguments, "allow_dataset_download", False)
            ),
        )

        result = standard.load_standard_corpus(request)

        chosen = result.corpus
        metadata["standard_corpus"] = result.as_dict()

    if category:
        chosen = chosen.of_category(category)

    metadata["corpus"] = chosen.as_dict()

    return chosen, metadata


def write_reports(report, arguments) -> list[str]:
    """Write the JSON and CSV a run was asked for.

    ``--output-dir`` names both files after the report, which is what a
    matrix of runs wants; ``--json`` and ``--csv`` name one file each, which
    is what a single run wants. Both may be given.
    """

    from pathlib import Path

    written: list[str] = []

    directory = getattr(arguments, "output_dir", None)

    if directory:

        resolved = Path(directory).expanduser()
        resolved.mkdir(parents=True, exist_ok=True)

        for suffix, writer in (
            ("json", report.write_json),
            ("csv", report.write_csv),
        ):
            target = resolved / f"{report.name}-{report.profile}.{suffix}"
            writer(str(target))
            written.append(str(target))

    for attribute, writer in (
        ("json", report.write_json),
        ("csv", report.write_csv),
    ):
        path = getattr(arguments, attribute, None)

        if path:
            writer(path)
            written.append(path)

    return written
