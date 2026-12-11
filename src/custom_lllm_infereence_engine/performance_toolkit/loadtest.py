"""Load tests against a running engine: validated specs, a runner, and reports.

Built on the benchmarking workload, HTTP driver and metrics, so a load test reports the
same definitions (TTFT, TPOT, ITL, goodput) as the benchmark suite. Limits keep a test
from overwhelming the engine it is meant to measure.

    python -m custom_lllm_infereence_engine.performance_toolkit.loadtest \
        --url http://127.0.0.1:8001 --requests 40 --concurrency 4 --output var/loadtests/run1
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

from custom_lllm_infereence_engine.performance_toolkit.benchmarking.driver import HttpDriver
from custom_lllm_infereence_engine.performance_toolkit.benchmarking.metrics import compute
from custom_lllm_infereence_engine.performance_toolkit.benchmarking.slo import SLO
from custom_lllm_infereence_engine.performance_toolkit.benchmarking.workload import Arrival, Workload

SCHEMA_VERSION = 1
MAX_REQUESTS = 2000
MAX_CONCURRENCY = 64
MAX_RATE_RPS = 50.0
MAX_TOKENS = 256
MAX_PROMPT_CHARS = 4000
DEFAULT_PROMPT = "Explain what a KV cache is in one sentence."


class LoadTestError(ValueError):
    """The requested test is outside the limits, or the run cannot be reported."""


@dataclass(frozen=True)
class LoadTestSpec:
    name: str = "load test"
    mode: str = "closed"  # closed: fixed concurrency. open: offered rate.
    concurrency: int = 4
    rate_rps: float = 0.0
    requests: int = 20
    max_tokens: int = 16
    prompt: str = DEFAULT_PROMPT
    warmup_seconds: float = 0.0
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    e2e_ms: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if not self.name.strip() or len(self.name) > 120:
            raise LoadTestError("name must be 1 to 120 characters")
        if self.mode not in ("closed", "open"):
            raise LoadTestError("mode must be closed or open")
        if not 1 <= self.requests <= MAX_REQUESTS:
            raise LoadTestError(f"requests must be between 1 and {MAX_REQUESTS}")
        if self.mode == "closed" and not 1 <= self.concurrency <= MAX_CONCURRENCY:
            raise LoadTestError(f"concurrency must be between 1 and {MAX_CONCURRENCY}")
        if self.mode == "open" and not 0 < self.rate_rps <= MAX_RATE_RPS:
            raise LoadTestError(f"rate must be above 0 and at most {MAX_RATE_RPS} requests/s")
        if not 1 <= self.max_tokens <= MAX_TOKENS:
            raise LoadTestError(f"max_tokens must be between 1 and {MAX_TOKENS}")
        if not self.prompt.strip() or len(self.prompt) > MAX_PROMPT_CHARS:
            raise LoadTestError(f"prompt must be 1 to {MAX_PROMPT_CHARS} characters")
        if self.warmup_seconds < 0:
            raise LoadTestError("warmup_seconds cannot be negative")
        for label, value in (("ttft_ms", self.ttft_ms), ("tpot_ms", self.tpot_ms), ("e2e_ms", self.e2e_ms)):
            if value is not None and value <= 0:
                raise LoadTestError(f"{label} must be positive when set")

    @classmethod
    def from_dict(cls, data: dict) -> "LoadTestSpec":
        allowed = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - allowed
        if unknown:
            raise LoadTestError("unknown fields: " + ", ".join(sorted(unknown)))
        try:
            return cls(**data)
        except TypeError as exc:
            raise LoadTestError(str(exc)) from exc


def run(spec: LoadTestSpec, base_url: str, *, timeout_seconds: float = 900.0) -> dict:
    """Drive the engine with the spec and return the report (JSON-ready)."""
    arrival = (
        Arrival(mode="closed", concurrency=spec.concurrency)
        if spec.mode == "closed"
        else Arrival(mode="open", rate_rps=spec.rate_rps, pattern="constant", seed=spec.seed)
    )
    slo = SLO(ttft_ms=spec.ttft_ms, tpot_ms=spec.tpot_ms, e2e_ms=spec.e2e_ms)
    workload = Workload(
        name=spec.name,
        prompts=tuple(spec.prompt for _ in range(spec.requests)),
        max_tokens=spec.max_tokens,
        arrival=arrival,
        warmup_seconds=spec.warmup_seconds,
        slo=slo,
        seed=spec.seed,
    )
    started_at = dt.datetime.now(dt.UTC).isoformat()
    start, records = HttpDriver(base_url, timeout_seconds=timeout_seconds).run(workload)
    finished = [r.finish for r in records if r.finish is not None]
    elapsed = (max(finished) - start) if finished else 0.0
    # The steady window is what remains after warmup. It must be positive for rates.
    steady = max(elapsed - spec.warmup_seconds, 1e-3)
    result = compute(
        records,
        start=start,
        warmup_seconds=spec.warmup_seconds,
        steady_seconds=steady,
        slo=slo,
    )
    failures = {k: v for k, v in result["outcomes"].items() if k != "completed" and v}
    return {
        "schema_version": SCHEMA_VERSION,
        "name": spec.name,
        "started_at": started_at,
        "elapsed_s": round(elapsed, 4),
        "target": base_url.rstrip("/"),
        "spec": dataclasses.asdict(spec),
        "failures": failures,
        "result": result,
    }


def to_markdown(report: dict) -> str:
    result = report["result"]
    lat = result["latency_ms"]
    tp = result["throughput"]
    gp = result["goodput"]
    lines = [
        f"# Load test: {report['name']}",
        "",
        f"- started: {report['started_at']}",
        f"- target: {report['target']}",
        f"- mode: {report['spec']['mode']}, requests: {report['spec']['requests']}, "
        f"max_tokens: {report['spec']['max_tokens']}",
        f"- elapsed: {report['elapsed_s']} s",
        "",
        "## Throughput",
        f"- completed requests/s: {tp['completed_rps']:.3f}",
        f"- generated tokens/s: {tp['generated_tokens_per_s']:.2f}",
        f"- prompt tokens/s: {tp['prompt_tokens_per_s']:.2f}",
        "",
        "## Goodput",
        f"- goodput requests/s: {gp['goodput_rps']:.3f}",
        f"- SLO attainment: {_pct(gp['slo_attainment'])}",
        "",
        "## Latency (ms)",
        "| metric | n | p50 | p95 | p99 |",
        "|---|---|---|---|---|",
    ]
    for key in ("ttft", "tpot", "itl", "e2e", "queue_wait"):
        lines.append(_row(key, lat.get(key, {})))
    lines += ["", "## Failures"]
    if report["failures"]:
        lines += [f"- {k}: {v}" for k, v in report["failures"].items()]
    else:
        lines.append("- none")
    return "\n".join(lines) + "\n"


def _pct(value) -> str:
    return "unavailable" if value is None else f"{value * 100:.1f}%"


def _row(label: str, stats: dict) -> str:
    def cell(key):
        value = stats.get(key)
        return "unavailable" if value is None else f"{value:.1f}"
    return f"| {label} | {stats.get('count', 0)} | {cell('p50')} | {cell('p95')} | {cell('p99')} |"


def write_report(directory: str | Path, report: dict) -> tuple[Path, Path]:
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "loadtest.json"
    md_path = target / "summary.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    md_path.write_text(to_markdown(report))
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="loadtest", description=__doc__)
    parser.add_argument("--url", required=True, help="engine base URL, for example http://127.0.0.1:8001")
    parser.add_argument("--name", default="load test")
    parser.add_argument("--mode", choices=["closed", "open"], default="closed")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--rate", type=float, default=0.0, help="requests/s for open mode")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--warmup", type=float, default=0.0)
    parser.add_argument("--ttft-ms", type=float, default=None)
    parser.add_argument("--tpot-ms", type=float, default=None)
    parser.add_argument("--e2e-ms", type=float, default=None)
    parser.add_argument("--output", default="var/loadtests/latest", help="directory for loadtest.json and summary.md")
    args = parser.parse_args(argv)
    try:
        spec = LoadTestSpec(
            name=args.name, mode=args.mode, concurrency=args.concurrency, rate_rps=args.rate,
            requests=args.requests, max_tokens=args.max_tokens, prompt=args.prompt,
            warmup_seconds=args.warmup, ttft_ms=args.ttft_ms, tpot_ms=args.tpot_ms, e2e_ms=args.e2e_ms,
        )
    except LoadTestError as exc:
        parser.error(str(exc))
    report = run(spec, args.url)
    json_path, md_path = write_report(args.output, report)
    completed = report["result"]["outcomes"].get("completed", 0)
    print(f"completed {completed}/{spec.requests}  ({json_path}, {md_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
