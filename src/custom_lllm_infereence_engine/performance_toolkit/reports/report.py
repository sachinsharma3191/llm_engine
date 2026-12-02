"""Report construction, schema validation and rendering.

Schema 1.0 requires: schema_version, run (metadata), hardware, workloads (each with
a fingerprint and metrics), parity (each check with status), gates, and verdict.
A reader checks ``schema_version`` before trusting any other field.
"""

import json
import os
from pathlib import Path

SCHEMA_VERSION = "1.0"
REQUIRED = {
    "schema_version",
    "run",
    "hardware",
    "workloads",
    "parity",
    "gates",
    "verdict",
}
VERDICTS = {"pass", "fail", "inconclusive"}


def build_report(
    *,
    run: dict,
    hardware: dict,
    workloads: list[dict],
    parity: list[dict],
    gates: list[dict],
) -> dict:
    verdict = _verdict(parity, gates)
    return {
        "schema_version": SCHEMA_VERSION,
        "run": run,
        "hardware": hardware,
        "workloads": workloads,
        "parity": parity,
        "gates": gates,
        "verdict": verdict,
    }


def _verdict(parity: list[dict], gates: list[dict]) -> str:
    statuses = [entry["status"] for entry in parity] + [
        gate["status"] for gate in gates
    ]
    if "fail" in statuses:
        return "fail"
    if "inconclusive" in statuses:
        return "inconclusive"
    return "pass"


def validate_report(report: dict) -> list[str]:
    """Return a list of problems. An empty list means the report is schema-valid."""
    problems = [f"missing {key}" for key in sorted(REQUIRED - set(report))]
    if report.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"unsupported schema_version {report.get('schema_version')!r}")
    for workload in report.get("workloads", []):
        for key in ("name", "fingerprint", "metrics"):
            if key not in workload:
                problems.append(f"workload missing {key}")
    for entry in report.get("parity", []):
        if entry.get("status") not in ("pass", "fail", "inconclusive"):
            problems.append(f"parity check {entry.get('name')!r} has no status")
    if report.get("verdict") not in VERDICTS:
        problems.append("verdict must be pass, fail or inconclusive")
    return problems


def write_report(directory: str | os.PathLike, report: dict) -> tuple[Path, Path]:
    """Write ``results.json`` and ``summary.md``. Refuses to write an invalid report."""
    problems = validate_report(report)
    if problems:
        raise ValueError("invalid report: " + "; ".join(problems))
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "results.json"
    md_path = target / "summary.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    md_path.write_text(to_markdown(report))
    return json_path, md_path


def to_markdown(report: dict) -> str:
    lines = [
        f"# Benchmark report (schema {report.get('schema_version')})",
        "",
        f"**Verdict: {report.get('verdict', 'unknown').upper()}**",
        "",
        "## Hardware",
    ]
    for key, value in sorted(report.get("hardware", {}).items()):
        lines.append(f"- {key}: {value}")
    lines += ["", "## Parity"]
    for entry in report.get("parity", []):
        lines.append(
            f"- {entry['name']}: {entry['status']} ({entry.get('detail', '')})"
        )
    for workload in report.get("workloads", []):
        metrics = workload["metrics"]
        ttft = metrics["latency_ms"]["ttft"]
        lines += [
            "",
            f"## Workload `{workload['name']}`",
            f"- fingerprint: `{workload['fingerprint'][:16]}`",
            f"- offered: {metrics['window']['offered']}, outcomes: {metrics['outcomes']}",
            f"- completed rps: {metrics['throughput']['completed_rps']:.3f}, "
            f"generated tokens/s: {metrics['throughput']['generated_tokens_per_s']:.1f}",
            f"- goodput rps: {metrics['goodput']['goodput_rps']:.3f}",
            f"- TTFT ms: p50={_fmt(ttft['p50'])} p95={_fmt(ttft['p95'])} n={ttft['count']}"
            + (" (small sample)" if ttft["small_sample"] else ""),
        ]
    lines += ["", "## Gates"]
    for gate in report.get("gates", []):
        lines.append(f"- {gate['name']}: {gate['status']} — {gate.get('detail', '')}")
    return "\n".join(lines) + "\n"


def _fmt(value) -> str:
    return "n/a" if value is None else f"{value:.2f}"
