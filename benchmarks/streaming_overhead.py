"""Measure streaming latency direct to the model service and through the gateway.

Reports time to first token and the gap between tokens, for each path. The
difference is the relay cost of the main backend.

    python benchmarks/streaming_overhead.py --model-service http://localhost:8001 --gateway http://localhost:8000
"""

import argparse
import json
import statistics
import time

import httpx

PROMPT = "Explain, in two short sentences, why the sky looks blue."


def one_stream(base: str, max_tokens: int) -> tuple[float | None, list[float]]:
    body = {"prompt": PROMPT, "max_tokens": max_tokens, "stream": True, "temperature": 0}
    stamps: list[float] = []
    started = time.perf_counter()
    with httpx.stream("POST", f"{base}/v1/completions", json=body, timeout=600) as response:
        for line in response.iter_lines():
            if not line.startswith("data: ") or line[6:] == "[DONE]":
                continue
            if json.loads(line[6:])["choices"][0].get("text"):
                stamps.append(time.perf_counter())
    if not stamps:
        return None, []
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    return stamps[0] - started, gaps


def summarize(base: str, runs: int, max_tokens: int) -> dict:
    ttfts, gaps = [], []
    for _ in range(runs):
        ttft, run_gaps = one_stream(base, max_tokens)
        if ttft is not None:
            ttfts.append(ttft)
        gaps.extend(run_gaps)
    return {
        "runs": runs,
        "ttft_ms_median": round(statistics.median(ttfts) * 1000, 1) if ttfts else None,
        "itl_ms_median": round(statistics.median(gaps) * 1000, 2) if gaps else None,
        "itl_ms_p95": round(sorted(gaps)[int(0.95 * (len(gaps) - 1))] * 1000, 2) if gaps else None,
        "tokens_per_s": round(1 / statistics.median(gaps), 1) if gaps else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-service", default="http://localhost:8001")
    parser.add_argument("--gateway", default="http://localhost:8000")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=48)
    args = parser.parse_args()
    summary_direct = summarize(args.model_service, args.runs, args.max_tokens)
    summary_gateway = summarize(args.gateway, args.runs, args.max_tokens)
    report = {"direct_to_model_service": summary_direct, "through_gateway": summary_gateway}
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
