"""Run a profile, write the versioned report, and exit with the verdict.

Exit codes: 0 pass, 1 fail, 2 usage error, 3 inconclusive (missing evidence).
"""

import argparse
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

from custom_lllm_infereence_engine.engine.memory import KVCacheManager, KVCacheSpec
from custom_lllm_infereence_engine.engine.scheduler import (
    AdmissionPolicy,
    ContinuousBatchingScheduler,
)
from custom_lllm_infereence_engine.engine.tokenizer import (
    TokenizerConfig,
    TokenizerManager,
)
from custom_lllm_infereence_engine.harness.tiny import (
    build_tiny_model,
    write_byte_tokenizer,
)
from custom_lllm_infereence_engine.observability import EventLog, Registry
from custom_lllm_infereence_engine.reliability import ReliableService, ServiceConfig

from ..reports import build_report, write_report
from .driver import InProcessDriver
from .gates import parity_gate, performance_gates
from .metrics import compute
from .parity import run_checks
from .profiles import PROFILES

EXIT = {"pass": 0, "fail": 1, "inconclusive": 3}


def _git_revision() -> str:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
            ).stdout.strip()
            or "unknown"
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _peak_rss_bytes() -> int:
    """Peak resident set size of this process. macOS reports bytes, Linux reports kilobytes."""
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if platform.system() == "Darwin" else peak * 1024)


def _hardware(device: torch.device) -> dict:
    name = "cpu" if device.type == "cpu" else device.type
    return {
        "device": name,
        "device_name": platform.processor() or platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }


def _build_tiny(tmp: Path):
    tokenizer = TokenizerManager(
        TokenizerConfig(str(write_byte_tokenizer(tmp)), local_files_only=True)
    )
    model = build_tiny_model(seed=0).eval()
    return model, tokenizer, "tiny-harness@v1"


def _build_checkpoint(model_id: str, device: torch.device, dtype_name: str):
    from custom_lllm_infereence_engine.engine.model.loader import ModelLoader
    from custom_lllm_infereence_engine.engine.model.precision import PrecisionType

    precision = {
        "float32": PrecisionType.FP32,
        "float16": PrecisionType.FP16,
        "bfloat16": PrecisionType.BF16,
    }[dtype_name]
    loaded = ModelLoader.load(model_id, device, precision)
    tokenizer = TokenizerManager(TokenizerConfig(model_id, local_files_only=True))
    return (
        loaded.model.eval(),
        tokenizer,
        f"{model_id}@{loaded.config.__class__.__name__}",
    )


def _service_for(model, tokenizer, model_key: str) -> ReliableService:
    spec = KVCacheSpec.from_model_config(
        model.config, compute_dtype=next(model.parameters()).dtype, block_size=4
    )
    kv = KVCacheManager(
        spec, 512, device=next(model.parameters()).device, model_key=model_key
    )
    scheduler = ContinuousBatchingScheduler(
        model,
        tokenizer,
        kv,
        policy=AdmissionPolicy(max_active_sequences=8, max_waiting=256),
    )
    service = ReliableService(
        scheduler,
        clock=time.perf_counter,
        config=ServiceConfig(),
        registry=Registry(),
        log=EventLog(),
    )
    service.start()
    return service


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="benchmarking", description=__doc__)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="smoke")
    parser.add_argument(
        "--device", default="cpu", help="cpu, mps or cuda (checkpoint runs)"
    )
    parser.add_argument(
        "--dtype", default="float32", choices=["float32", "float16", "bfloat16"]
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="Hugging Face model id; omitted means the offline tiny model",
    )
    parser.add_argument(
        "--output",
        default="benchmark-results",
        help="directory for results.json and summary.md",
    )
    parser.add_argument(
        "--baseline", default=None, help="a prior results.json for release gates"
    )
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    profile = PROFILES[args.profile]
    device = torch.device(args.device)
    if args.model_id is None:
        scratch = Path(args.output) / ".tokenizer"
        model, tokenizer, model_key = _build_tiny(scratch)
        device = torch.device("cpu")
        model_label = "tiny-harness"
    else:
        model, tokenizer, model_key = _build_checkpoint(
            args.model_id, device, args.dtype
        )
        model_label = args.model_id

    parity = run_checks(
        model, tokenizer, list(profile.parity_prompts), profile.parity_new_tokens
    )
    workloads_report = []
    per_workload_runs: dict[str, list[dict]] = {}
    for workload in profile.workloads:
        for repeat in range(args.repeats):
            service = _service_for(model, tokenizer, model_key)
            driver = InProcessDriver(service, tokenizer)
            start, records = driver.run(workload)
            steady = workload.steady_seconds or max(
                (record.finish or start) for record in records
            ) - (start + workload.warmup_seconds)
            metrics = compute(
                records,
                start=start,
                warmup_seconds=workload.warmup_seconds,
                steady_seconds=max(steady, 1e-9),
                slo=workload.slo,
            )
            metrics["system"] = {
                **service.system_stats(),
                "peak_rss_bytes": _peak_rss_bytes(),
            }
            per_workload_runs.setdefault(workload.name, []).append(metrics)
            if repeat == 0:
                workloads_report.append(
                    {
                        "name": workload.name,
                        "fingerprint": workload.fingerprint(),
                        "definition": workload.describe(),
                        "metrics": metrics,
                    }
                )

    hardware = _hardware(device)
    baseline = None
    if args.baseline:
        import json

        baseline = json.loads(Path(args.baseline).read_text())
    gates = [parity_gate(parity)]
    gates += (
        performance_gates(
            current=per_workload_runs,
            baseline=baseline if profile.requires_baseline else None,
            limits=profile.limits,
            hardware=hardware,
            min_repeats=profile.min_repeats,
        )
        if profile.requires_baseline
        else []
    )

    report = build_report(
        run={
            "profile": profile.name,
            "model": model_label,
            "model_key": model_key,
            "repeats": args.repeats,
            "git_revision": _git_revision(),
            "description": profile.description,
        },
        hardware=hardware,
        workloads=workloads_report,
        parity=parity,
        gates=gates,
    )
    json_path, md_path = write_report(args.output, report)
    print(f"verdict: {report['verdict']}  ({json_path}, {md_path})")
    return EXIT[report["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
