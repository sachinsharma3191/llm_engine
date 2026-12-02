"""Q10.11.10: how quantization changes a model's output distribution.

    uv run python -m custom_lllm_infereence_engine.engine.quantization \
        .benchmarks.benchmark_logits_divergence --mode smoke

Offline by default, against a synthetic model. ``--model Qwen/Qwen2.5-0.5B``
uses the real one and downloads about a gigabyte the first time.

Reading the output
------------------
Rows are sorted by the criterion named in the header, and the criterion is
named because the orderings disagree: a format can win on cosine similarity
and lose on top-1 agreement, which is the whole reason several metrics are
reported. No threshold here is called acceptable — what counts as tolerable
depends on the application, and inventing a number would lend it an
authority it has not earned.
"""

import argparse
import sys

import torch

from custom_lllm_infereence_engine.engine.evaluation.logits_divergence import (
    LogitsDivergenceConfig,
)
from custom_lllm_infereence_engine.engine.evaluation.model_evaluation import (
    ModelQualityConfig,
    WeightPolicy,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks import (
    model_quality,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks.reporting import (
    BenchmarkReport,
    print_table,
)

DEFAULT_TOP_K = (1, 5, 10)


def case_label(application) -> str:
    """A label that distinguishes every configuration in the matrix."""

    if application.group_size is None or (
        application.granularity != "per_group"
    ):
        return f"{application.precision}/{application.granularity}"

    return (
        f"{application.precision}/group_{application.group_size}"
    )


def build_rows(results, top_k) -> list[dict]:
    """One report row per evaluated case."""

    rows = []

    for result in results:

        base = {
            # The group size belongs in the label: without it group_64 and
            # group_128 collide and the summary averages two different
            # configurations together.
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
            rows.append({**base, "status": "SKIPPED", "reason": result.skip_reason})
            continue

        divergence = result.divergence or {}

        row = {
            **base,
            "document": result.inputs.get("document"),
            "category": result.inputs.get("category"),
            "batch_size": result.inputs.get("batch_size"),
            "sequence_length": result.inputs.get("sequence_length"),
            "evaluated_positions": divergence.get("evaluated_positions"),
            "vocabulary_size": divergence.get("vocabulary_size"),
            "quantized_parameters": result.application.quantized_parameters,
            "untouched_parameters": result.application.untouched_parameters,
            "quantized_fraction": result.application.quantized_fraction,
            "payload_bytes": result.application.payload_bytes,
            "metadata_bytes": result.application.metadata_bytes,
            "compression_ratio": (
                result.application.compression_ratio_of_quantized
            ),
            "effective_bits_per_weight": (
                result.application.effective_bits_per_quantized_weight
            ),
            "logits_mae": divergence.get("global_mae"),
            "max_absolute_error": divergence.get("max_absolute_error"),
            "logits_rmse": divergence.get("global_rmse"),
            "relative_l2": divergence.get("global_relative_l2"),
            "cosine_similarity": divergence.get("global_cosine_similarity"),
            "forward_kl_mean": divergence.get("forward_kl_mean"),
            "reverse_kl_mean": divergence.get("reverse_kl_mean"),
            "jensen_shannon_mean": divergence.get("jensen_shannon_mean"),
            "top1_agreement": divergence.get("top1_agreement"),
            "tied_preserved": result.tied_preserved,
            "weights_restored": result.weights_restored,
            "total_seconds": result.total_seconds,
            "status": "PASS",
        }

        for statistic in ("forward_kl", "reverse_kl", "jensen_shannon"):

            summary = (divergence.get("per_position") or {}).get(statistic)

            if summary:
                row[f"{statistic}_median"] = summary["median"]
                row[f"{statistic}_p95"] = summary["p95"]
                row[f"{statistic}_max"] = summary["maximum"]

        for value in top_k:
            row[f"overlap_at_{value}"] = (
                divergence.get("topk_overlap") or {}
            ).get(value)

        if result.peak_memory:
            row["peak_increase_bytes"] = result.peak_memory.get(
                "peak_increase_bytes"
            )
            row["peak_is_measured"] = result.peak_memory.get(
                "peak_is_measured"
            )

        rows.append(row)

    return rows


def run(arguments) -> BenchmarkReport:

    chosen, dataset_metadata = model_quality.select_corpus(
        arguments, arguments.mode
    )

    top_k = tuple(arguments.top_k)

    config = ModelQualityConfig(
        compute_divergence=True,
        compute_perplexity=False,
        divergence=LogitsDivergenceConfig(
            top_k=top_k,
            chunk_size=arguments.chunk_size,
        ),
        policy=WeightPolicy(arguments.policy),
        profile_memory=arguments.profile_memory,
    )

    report = BenchmarkReport(
        name="logits_divergence",
        profile=arguments.mode,
        seed=arguments.seed,
        settings={
            "model_id": arguments.model,
            "sequence_length": arguments.sequence_length,
            "top_k": list(top_k),
            "chunk_size": arguments.chunk_size,
            "policy": arguments.policy,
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

        for row in build_rows(results, top_k):

            if row["status"] == "SKIPPED":
                report.add_skip(row.pop("reason"), **row)
            else:
                report.add_pass(**{k: v for k, v in row.items() if k != "status"})

        del model

    return report


def print_summary(report: BenchmarkReport, top_k) -> None:

    rows = report.of_status("PASS")

    if not rows:
        print("\n(no successful cases)")
        return

    aggregated = _aggregate(rows, top_k)

    print("\nLOGITS DIVERGENCE, sorted by forward KL (lower is closer to the reference)")
    print_table(
        sorted(
            aggregated,
            key=lambda row: (
                row["forward_kl_mean"]
                if row["forward_kl_mean"] is not None
                else float("inf")
            ),
        ),
        [
            ("case", "case", ""),
            ("device", "device", ""),
            ("effective_bits_per_weight", "bits/w", ".3f"),
            ("logits_mae", "MAE", ".6f"),
            ("logits_rmse", "RMSE", ".6f"),
            ("relative_l2", "rel L2", ".6f"),
            ("cosine_similarity", "cosine", ".8f"),
        ],
    )

    print("\nDISTRIBUTION DIVERGENCE (nats) and RANKING")
    print_table(
        sorted(
            aggregated,
            key=lambda row: (
                -row["top1_agreement"]
                if row["top1_agreement"] is not None
                else 0.0
            ),
        ),
        [
            ("case", "case", ""),
            ("device", "device", ""),
            ("forward_kl_mean", "fwd KL", ".6f"),
            ("reverse_kl_mean", "rev KL", ".6f"),
            ("jensen_shannon_mean", "JSD", ".6f"),
            ("top1_agreement", "top-1", ".4f"),
        ]
        + [
            (f"overlap_at_{value}", f"@{value}", ".4f")
            for value in top_k
        ],
    )

    print("\nINTEGRITY (every case must preserve tying and restore weights)")

    broken = [
        row
        for row in rows
        if not row.get("tied_preserved") or not row.get("weights_restored")
    ]

    if broken:
        print(f"  {len(broken)} case(s) FAILED the integrity check")
    else:
        print(
            f"  all {len(rows)} case(s): tied weights preserved, "
            f"original weights restored bit-exactly"
        )


def _aggregate(rows, top_k) -> list[dict]:
    """Mean each metric across documents, keeping case and device apart."""

    grouped: dict[tuple, list] = {}

    for row in rows:
        grouped.setdefault((row["case"], row["device"]), []).append(row)

    numeric = [
        "effective_bits_per_weight",
        "logits_mae",
        "logits_rmse",
        "relative_l2",
        "cosine_similarity",
        "forward_kl_mean",
        "reverse_kl_mean",
        "jensen_shannon_mean",
        "top1_agreement",
    ] + [f"overlap_at_{value}" for value in top_k]

    aggregated = []

    for (case, device), members in grouped.items():

        row = {"case": case, "device": device, "documents": len(members)}

        for field in numeric:

            values = [
                member[field]
                for member in members
                if member.get(field) is not None
            ]

            row[field] = sum(values) / len(values) if values else None

        aggregated.append(row)

    return aggregated


def parse_arguments(argv):

    parser = argparse.ArgumentParser(
        description="Q10.11 logits divergence under quantization"
    )

    parser.add_argument("--mode", default="smoke",
                        choices=("smoke", "standard", "exhaustive"))
    parser.add_argument("--model", default=model_quality.SYNTHETIC,
                        help="'synthetic' (offline) or a HuggingFace id")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reference-precision", default="fp32")
    parser.add_argument("--sequence-length", type=int, default=32)
    parser.add_argument("--max-documents", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--top-k", type=int, nargs="+", default=list(DEFAULT_TOP_K))
    parser.add_argument("--policy", default="component_aware",
                        choices=("component_aware", "all_matrices"))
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
        help="position budget; whole batches only, and a truncated corpus "
             "is reported as such",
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
    )
    parser.add_argument(
        "--allow-dataset-download", action="store_true",
        help="required before any standard corpus is fetched",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="write JSON and CSV named after the report into this directory",
    )
    parser.add_argument("--category", default=None)

    return parser.parse_args(argv)


def main(argv=None):

    arguments = parse_arguments(argv if argv is not None else sys.argv[1:])

    print("#" * 118)
    print(
        f"Q10.11 LOGITS DIVERGENCE | mode {arguments.mode} | "
        f"model {arguments.model}"
    )
    print(
        "reconstructed-weight execution, not native quantized inference"
    )
    print("#" * 118)

    report = run(arguments)

    print_summary(report, tuple(arguments.top_k))
    report.print_totals()

    for written in model_quality.write_reports(report, arguments):
        print(f"\nwritten: {written}")

    if report.totals["failed"]:
        raise SystemExit(1)

    return report


if __name__ == "__main__":
    main()
