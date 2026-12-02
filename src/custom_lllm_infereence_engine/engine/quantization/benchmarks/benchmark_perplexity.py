"""Q10.12.11: how quantization changes a model's next-token prediction.

    uv run python -m custom_lllm_infereence_engine.engine.quantization \
        .benchmarks.benchmark_perplexity --mode smoke

Offline by default against a synthetic model; ``--model Qwen/Qwen2.5-0.5B``
uses the real one and downloads about a gigabyte the first time.

Corpus perplexity here is token-weighted — exp(total NLL / total tokens)
accumulated across documents — and never the mean of per-document
perplexities, which is reported separately as the macro average because it
is a different and usually flattering number.

Rankings name their sort criterion. No perplexity increase is called
acceptable; that judgement belongs to whoever is deploying the model.
"""

import argparse
import sys

import torch

from custom_lllm_infereence_engine.engine.evaluation import perplexity as pp
from custom_lllm_infereence_engine.engine.evaluation.logits_divergence import (
    DivergenceMetric,
    LogitsDivergenceConfig,
)
from custom_lllm_infereence_engine.engine.evaluation.model_evaluation import (
    ModelQualityConfig,
    WeightPolicy,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks import (
    model_quality,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_logits_divergence import (
    case_label,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks.reporting import (
    BenchmarkReport,
    print_table,
)


def build_rows(results) -> list[dict]:

    rows = []

    for result in results:

        base = {
            "case": case_label(result.application),
            "precision": result.application.precision,
            "granularity": result.application.granularity,
            "group_size": result.application.group_size,
            "device": result.device,
            "model_id": result.model_id,
            "experiment": result.category.value,
            "reference_dtype": result.reference_dtype,
            "candidate_dtype": result.candidate_dtype,
        }

        if result.status == "SKIPPED":
            rows.append(
                {**base, "status": "SKIPPED", "reason": result.skip_reason}
            )
            continue

        reference = result.reference_perplexity or {}
        candidate = result.candidate_perplexity or {}
        comparison = result.perplexity_comparison or {}
        divergence = result.divergence or {}

        rows.append(
            {
                **base,
                "document": result.inputs.get("document"),
                "category": result.inputs.get("category"),
                "sequence_length": result.inputs.get("sequence_length"),
                "valid_targets": reference.get("valid_tokens"),
                "excluded_targets": reference.get("excluded_tokens"),
                "vocabulary_size": reference.get("vocabulary_size"),
                "quantized_parameters": (
                    result.application.quantized_parameters
                ),
                "untouched_parameters": (
                    result.application.untouched_parameters
                ),
                "payload_bytes": result.application.payload_bytes,
                "metadata_bytes": result.application.metadata_bytes,
                "compression_ratio": (
                    result.application.compression_ratio_of_quantized
                ),
                "effective_bits_per_weight": (
                    result.application.effective_bits_per_quantized_weight
                ),
                "reference_total_nll": reference.get("total_nll"),
                "candidate_total_nll": candidate.get("total_nll"),
                "reference_mean_nll": reference.get("mean_nll"),
                "candidate_mean_nll": candidate.get("mean_nll"),
                "reference_perplexity": reference.get("perplexity"),
                "reference_perplexity_status": reference.get(
                    "perplexity_status"
                ),
                "candidate_perplexity": candidate.get("perplexity"),
                "candidate_perplexity_status": candidate.get(
                    "perplexity_status"
                ),
                "perplexity_ratio": comparison.get("ratio"),
                "absolute_perplexity_change": comparison.get(
                    "absolute_change"
                ),
                "relative_perplexity_change_percent": comparison.get(
                    "relative_change_percent"
                ),
                "delta_mean_nll": comparison.get("delta_mean_nll"),
                "reference_bits_per_token": reference.get(
                    "bits_per_token"
                ),
                "candidate_bits_per_token": candidate.get(
                    "bits_per_token"
                ),
                "delta_bits_per_token": comparison.get(
                    "delta_bits_per_token"
                ),
                "comparable": comparison.get("comparable"),
                "direction": comparison.get("direction"),
                "target_top1_accuracy": candidate.get(
                    "target_top1_accuracy"
                ),
                "logits_mae": divergence.get("global_mae"),
                "forward_kl_mean": divergence.get("forward_kl_mean"),
                "top1_agreement": divergence.get("top1_agreement"),
                "tied_preserved": result.tied_preserved,
                "weights_restored": result.weights_restored,
                "total_seconds": result.total_seconds,
                "status": "PASS",
            }
        )

    return rows


def corpus_totals(rows) -> list[dict]:
    """Token-weighted corpus perplexity per case, summed over documents.

    The sums are accumulated and exponentiated once. Averaging the
    documents' perplexities would be a macro average, which is reported
    beside it rather than instead of it.
    """

    grouped: dict[tuple, dict] = {}

    for row in rows:

        key = (row["case"], row["device"])

        bucket = grouped.setdefault(
            key,
            {
                "case": row["case"],
                "device": row["device"],
                "documents": 0,
                "reference_nll": 0.0,
                "candidate_nll": 0.0,
                "tokens": 0,
                "document_perplexities": [],
                "effective_bits_per_weight": row[
                    "effective_bits_per_weight"
                ],
                "compression_ratio": row["compression_ratio"],
            },
        )

        bucket["documents"] += 1
        bucket["reference_nll"] += row["reference_total_nll"] or 0.0
        bucket["candidate_nll"] += row["candidate_total_nll"] or 0.0
        bucket["tokens"] += row["valid_targets"] or 0

        if row["candidate_perplexity"] is not None:
            bucket["document_perplexities"].append(
                row["candidate_perplexity"]
            )

    totals = []

    for bucket in grouped.values():

        tokens = bucket["tokens"]

        if not tokens:
            continue

        reference_mean = bucket["reference_nll"] / tokens
        candidate_mean = bucket["candidate_nll"] / tokens

        delta = candidate_mean - reference_mean

        import math

        perplexities = bucket["document_perplexities"]

        totals.append(
            {
                "case": bucket["case"],
                "device": bucket["device"],
                "documents": bucket["documents"],
                "tokens": tokens,
                "effective_bits_per_weight": bucket[
                    "effective_bits_per_weight"
                ],
                "compression_ratio": bucket["compression_ratio"],
                "reference_mean_nll": reference_mean,
                "candidate_mean_nll": candidate_mean,
                "reference_perplexity": pp.perplexity_of(reference_mean),
                "candidate_perplexity": pp.perplexity_of(candidate_mean),
                "delta_mean_nll": delta,
                "relative_change_percent": 100.0 * math.expm1(delta),
                "ratio": math.exp(delta),
                "bits_per_token_change": delta / pp.LN_2,
                "macro_average_document_perplexity": (
                    sum(perplexities) / len(perplexities)
                    if perplexities
                    else None
                ),
            }
        )

    return totals


def run_windowed(arguments) -> BenchmarkReport:
    """Long-context evaluation: one perplexity per format over all windows.

    A separate path because the question is different. The ordinary path
    scores a batch of short documents; this one scores documents longer
    than the model's context by sliding a window over them, and the
    accounting it has to report — how many targets were scored, how many
    were lost at boundaries, how many tokens were reprocessed — has no
    counterpart there.
    """

    from custom_lllm_infereence_engine.engine.evaluation.model_evaluation import (
        evaluate_corpus_windowed,
        reconstructed_weights,
    )
    from custom_lllm_infereence_engine.engine.quantization.manager import (
        QuantizationManager,
    )

    chosen, dataset_metadata = model_quality.select_corpus(
        arguments, "standard"
    )

    perplexity_config = pp.PerplexityConfig(
        chunk_size=arguments.chunk_size,
        compute_target_ranking=arguments.target_ranking,
    )

    report = BenchmarkReport(
        name="perplexity_windowed",
        profile=arguments.mode,
        seed=arguments.seed,
        settings={
            "model_id": arguments.model,
            "context_length": arguments.context_length,
            "stride": arguments.stride or arguments.context_length,
            "policy": arguments.policy,
            "aggregation": (
                "Token-weighted corpus perplexity accumulated over every "
                "window of every document. Not the mean of per-window or "
                "per-document perplexities."
            ),
            "model_revision": arguments.model_revision,
            **dataset_metadata,
            **model_quality.environment_note(arguments.model, chosen),
        },
    )

    for device in model_quality.devices_for(arguments.device):

        model, tokenizer, description = model_quality.load_model(
            arguments.model,
            device,
            arguments.reference_precision,
            revision=arguments.model_revision,
        )

        report.settings.setdefault("models", []).append(
            {"device": str(device), "description": description}
        )

        if tokenizer is None:

            def tokenize(document, device=device):
                return torch.tensor(
                    model_quality.synthetic_token_ids(
                        document.text, arguments.sequence_length
                    ),
                    dtype=torch.long,
                    device=device,
                )

        else:

            def tokenize(document, device=device, tokenizer=tokenizer):
                return tokenizer(
                    document.text, return_tensors="pt"
                )["input_ids"][0].to(device)

        reference = evaluate_corpus_windowed(
            model,
            chosen.documents,
            tokenize,
            context_length=arguments.context_length,
            stride=arguments.stride,
            config=perplexity_config,
        )

        for precision, label, granularity in model_quality.matrix_for(
            arguments.mode
        ):

            manager = QuantizationManager(precision, granularity)

            reason = manager.unsupported_reason(device)

            base = {
                "case": f"{precision.value}/{label}",
                "precision": precision.value,
                "granularity": label,
                "device": str(device),
                "model_id": arguments.model,
                "context_length": arguments.context_length,
                "stride": arguments.stride or arguments.context_length,
            }

            if reason is not None:
                report.add_skip(reason, **base)
                continue

            try:

                with reconstructed_weights(
                    model,
                    manager,
                    policy=WeightPolicy(arguments.policy),
                ) as application:

                    candidate = evaluate_corpus_windowed(
                        model,
                        chosen.documents,
                        tokenize,
                        context_length=arguments.context_length,
                        stride=arguments.stride,
                        config=perplexity_config,
                    )

            except Exception as error:  # noqa: BLE001 - reported
                report.add_skip(f"{type(error).__name__}: {error}", **base)
                continue

            reference_mean = reference.result["mean_nll"]
            candidate_mean = candidate.result["mean_nll"]

            import math

            delta = candidate_mean - reference_mean

            report.add_pass(
                **base,
                effective_bits_per_weight=(
                    application.effective_bits_per_quantized_weight
                ),
                compression_ratio=(
                    application.compression_ratio_of_quantized
                ),
                windows=candidate.windows_run,
                forward_processed_tokens=(
                    candidate.forward_processed_tokens
                ),
                scored_targets=candidate.scored_targets,
                eligible_targets=candidate.plan["eligible_target_count"],
                boundary_exclusions=candidate.plan["boundary_exclusions"],
                duplicate_scores=candidate.plan["duplicate_scores"],
                reprocessing_factor=candidate.plan["reprocessing_factor"],
                reference_mean_nll=reference_mean,
                candidate_mean_nll=candidate_mean,
                reference_perplexity=reference.result["perplexity"],
                candidate_perplexity=candidate.result["perplexity"],
                delta_mean_nll=delta,
                relative_change_percent=100.0 * math.expm1(delta),
                ratio=math.exp(delta),
            )

        del model

    return report


def print_windowed_summary(report: BenchmarkReport) -> None:

    rows = report.of_status("PASS")

    if not rows:
        print("\n(no successful cases)")
        return

    first = rows[0]

    print(
        f"\nWINDOW PLAN: context {first['context_length']}, stride "
        f"{first['stride']}, {first['windows']} windows, "
        f"{first['scored_targets']} of {first['eligible_targets']} "
        f"eligible targets scored, {first['boundary_exclusions']} lost at "
        f"boundaries, {first['duplicate_scores']} scored twice, "
        f"{first['reprocessing_factor']:.2f}x reprocessing"
    )

    print("\nLONG-CONTEXT PERPLEXITY, sorted by candidate perplexity")
    print_table(
        sorted(
            rows,
            key=lambda row: (
                row["candidate_perplexity"]
                if row["candidate_perplexity"] is not None
                else float("inf")
            ),
        ),
        [
            ("case", "case", ""),
            ("device", "device", ""),
            ("scored_targets", "targets", ","),
            ("effective_bits_per_weight", "bits/w", ".3f"),
            ("reference_perplexity", "ref PPL", ".4f"),
            ("candidate_perplexity", "cand PPL", ".4f"),
            ("relative_change_percent", "change %", "+.4f"),
        ],
    )


def run(arguments) -> BenchmarkReport:

    chosen, dataset_metadata = model_quality.select_corpus(
        arguments, arguments.mode
    )

    divergence_config = (
        LogitsDivergenceConfig(
            metrics={
                DivergenceMetric.MAE,
                DivergenceMetric.FORWARD_KL,
                DivergenceMetric.TOP1_AGREEMENT,
            },
            top_k=(1,),
            chunk_size=arguments.chunk_size,
        )
        if arguments.with_divergence
        else None
    )

    config = ModelQualityConfig(
        compute_divergence=arguments.with_divergence,
        compute_perplexity=True,
        divergence=divergence_config,
        perplexity=pp.PerplexityConfig(
            chunk_size=arguments.chunk_size,
            compute_target_ranking=arguments.target_ranking,
        ),
        policy=WeightPolicy(arguments.policy),
        profile_memory=arguments.profile_memory,
    )

    report = BenchmarkReport(
        name="perplexity",
        profile=arguments.mode,
        seed=arguments.seed,
        settings={
            "model_id": arguments.model,
            "sequence_length": arguments.sequence_length,
            "chunk_size": arguments.chunk_size,
            "policy": arguments.policy,
            "with_divergence": arguments.with_divergence,
            "target_ranking": arguments.target_ranking,
            "aggregation": (
                "Token-weighted corpus perplexity: exp(total NLL / total "
                "valid tokens), accumulated across documents as sums. The "
                "macro average of per-document perplexities is reported "
                "separately and is not the same quantity."
            ),
            "quality_config": config.as_dict(),
            "model_revision": arguments.model_revision,
            "batch_size": arguments.batch_size,
            "granularity_filter": arguments.granularity,
            "group_size_filter": arguments.group_size,
            "max_tokens": arguments.max_tokens,
            **dataset_metadata,
            **model_quality.environment_note(arguments.model, chosen),
        },
    )

    for device in model_quality.devices_for(arguments.device):

        model, tokenizer, description = model_quality.load_model(
            arguments.model,
            device,
            arguments.reference_precision,
            revision=arguments.model_revision,
        )

        report.settings.setdefault("models", []).append(
            {"device": str(device), "description": description}
        )

        inputs_list = (
            model_quality.prepare_synthetic_inputs(
                chosen.documents,
                arguments.sequence_length,
                device,
                batch_size=arguments.batch_size,
            )
            if tokenizer is None
            else model_quality.prepare_real_inputs(
                chosen.documents,
                tokenizer,
                arguments.sequence_length,
                device,
                batch_size=arguments.batch_size,
            )
        )

        inputs_list, budget = model_quality.limit_inputs(
            inputs_list, arguments.max_tokens
        )

        if budget is not None:
            report.settings["token_budget"] = budget

        results = model_quality.evaluate_matrix(
            model,
            inputs_list,
            device,
            arguments.mode,
            config,
            arguments.model,
            cases=model_quality.filter_cases(
                model_quality.matrix_for(arguments.mode),
                arguments.granularity,
                arguments.group_size,
            ),
        )

        for row in build_rows(results):

            if row["status"] == "SKIPPED":
                report.add_skip(row.pop("reason"), **row)
            else:
                report.add_pass(
                    **{k: v for k, v in row.items() if k != "status"}
                )

        del model

    return report


def print_summary(report: BenchmarkReport) -> None:

    rows = report.of_status("PASS")

    if not rows:
        print("\n(no successful cases)")
        return

    totals = corpus_totals(rows)

    print(
        "\nCORPUS PERPLEXITY, sorted by candidate perplexity "
        "(token-weighted; lower is better at predicting this text)"
    )
    print_table(
        sorted(
            totals,
            key=lambda row: (
                row["candidate_perplexity"]
                if row["candidate_perplexity"] is not None
                else float("inf")
            ),
        ),
        [
            ("case", "case", ""),
            ("device", "device", ""),
            ("tokens", "targets", ","),
            ("effective_bits_per_weight", "bits/w", ".3f"),
            ("reference_perplexity", "ref PPL", ".4f"),
            ("candidate_perplexity", "cand PPL", ".4f"),
            ("relative_change_percent", "change %", "+.4f"),
            ("ratio", "ratio", ".6f"),
        ],
    )

    print(
        "\nMEAN NLL (the stable quantity: exact where perplexity overflows)"
    )
    print_table(
        sorted(totals, key=lambda row: row["delta_mean_nll"]),
        [
            ("case", "case", ""),
            ("device", "device", ""),
            ("reference_mean_nll", "ref nats", ".6f"),
            ("candidate_mean_nll", "cand nats", ".6f"),
            ("delta_mean_nll", "delta", "+.6f"),
            ("bits_per_token_change", "delta bits", "+.6f"),
            ("macro_average_document_perplexity", "macro PPL", ".4f"),
        ],
    )

    print(
        "\nThe macro column averages per-document perplexities and is NOT "
        "the corpus perplexity beside it."
    )

    broken = [
        row
        for row in rows
        if not row.get("tied_preserved") or not row.get("weights_restored")
    ]

    print("\nINTEGRITY")

    if broken:
        print(f"  {len(broken)} case(s) FAILED the integrity check")
    else:
        print(
            f"  all {len(rows)} case(s): tied weights preserved, "
            f"original weights restored bit-exactly"
        )


def parse_arguments(argv):

    parser = argparse.ArgumentParser(
        description="Q10.12 perplexity under quantization"
    )

    parser.add_argument("--mode", default="smoke",
                        choices=("smoke", "standard", "exhaustive"))
    parser.add_argument("--model", default=model_quality.SYNTHETIC)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reference-precision", default="fp32")
    parser.add_argument("--sequence-length", type=int, default=32)
    parser.add_argument("--max-documents", type=int, default=None)
    parser.add_argument("--category", default=None)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument(
        "--context-length", type=int, default=None,
        help="score long documents in sliding windows of this many tokens",
    )
    parser.add_argument(
        "--stride", type=int, default=None,
        help="window advance; equal to the context length means "
             "non-overlapping, which loses one target per boundary",
    )
    parser.add_argument("--policy", default="component_aware",
                        choices=("component_aware", "all_matrices"))
    parser.add_argument("--with-divergence", action="store_true",
                        help="also compute Q10.11 metrics from the same passes")
    parser.add_argument("--target-ranking", action="store_true",
                        help="target-token accuracy; needs a vocabulary sort")
    parser.add_argument("--profile-memory", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", default=None)
    parser.add_argument("--csv", default=None)
    parser.add_argument(
        "--model-revision", default=None,
        help="pin the model to a commit, branch or tag so the report can "
             "say which weights produced its numbers",
    )
    parser.add_argument(
        "--batch-size", type=int, default=1,
        help="rows per batch; above one repeats each document down the "
             "batch, which exercises batched masking and is not more text",
    )
    parser.add_argument(
        "--granularity", default=None,
        help="narrow the matrix to per_tensor, per_channel or per_group",
    )
    parser.add_argument(
        "--group-size", type=int, default=None,
        help="narrow the matrix to one group size",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=None,
        help="target-token budget; whole batches only, and a truncated "
             "corpus is reported as such",
    )
    parser.add_argument(
        "--dataset", default="local",
        help="local, smoke, a standard corpus key (wikitext-2-raw, "
             "wikitext-103-raw), or jsonl:PATH / text:PATH",
    )
    parser.add_argument("--dataset-split", default=None)
    parser.add_argument("--dataset-revision", default=None)
    parser.add_argument(
        "--dataset-boundary", default=None,
        choices=("record", "blank_line", "heading", "stream"),
        help="how a standard corpus becomes documents; it changes which "
             "tokens are scored and is reported with the result",
    )
    parser.add_argument(
        "--allow-dataset-download", action="store_true",
        help="required before any standard corpus is fetched",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="write JSON and CSV named after the report into this directory",
    )

    return parser.parse_args(argv)


def main(argv=None):

    arguments = parse_arguments(argv if argv is not None else sys.argv[1:])

    print("#" * 118)
    print(
        f"Q10.12 PERPLEXITY | mode {arguments.mode} | model {arguments.model}"
    )
    print(
        "teacher-forced scoring of reconstructed weights; not inference "
        "throughput and not a quality benchmark"
    )

    if arguments.context_length is not None:
        print(
            f"sliding windows: context {arguments.context_length}, stride "
            f"{arguments.stride or arguments.context_length}"
        )
    print("#" * 118)

    windowed = arguments.context_length is not None

    report = run_windowed(arguments) if windowed else run(arguments)

    if windowed:
        print_windowed_summary(report)
    else:
        print_summary(report)

    report.print_totals()

    for written in model_quality.write_reports(report, arguments):
        print(f"\nwritten: {written}")

    if report.totals["failed"]:
        raise SystemExit(1)

    return report


if __name__ == "__main__":
    main()
