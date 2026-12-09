"""Client-observed streaming timing for the OpenAI-style completions endpoint.

Measures what a client sees: time to the first frame that carries text (client TTFT),
the gaps between consecutive text frames (SSE-frame ITL), and total stream time. These
are client-side observations and are labelled as such in the output. They include
network and parsing time, so compare them with the server's own histograms, not
replace them.

Usage:
    uv run --locked python benchmarks/sse_client_timing.py \
        --base http://127.0.0.1:8011 --runs 20 --max-tokens 64 --out raw.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

import httpx

PROMPT = "Explain paged attention in one paragraph."


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def one_run(client: httpx.Client, base: str, max_tokens: int, prompt: str) -> dict:
    body = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "stream": True,
        "temperature": 0.0,
    }
    start = time.perf_counter()
    text_frames: list[float] = []
    frames = 0
    with client.stream("POST", f"{base}/v1/completions", json=body) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[len("data: ") :]
            if payload == "[DONE]":
                break
            frames += 1
            event = json.loads(payload)
            if event.get("choices") and event["choices"][0].get("text"):
                text_frames.append(time.perf_counter())
    end = time.perf_counter()
    if not text_frames:
        return {"ok": False, "frames": frames, "total": end - start}
    gaps = [b - a for a, b in zip(text_frames, text_frames[1:])]
    return {
        "ok": True,
        "frames": frames,
        "text_frames": len(text_frames),
        "client_ttft": text_frames[0] - start,
        "client_frame_gaps": gaps,
        "total": end - start,
    }


def summarise(runs: list[dict]) -> dict:
    ok = [r for r in runs if r["ok"]]
    ttft = [r["client_ttft"] for r in ok]
    gaps = [g for r in ok for g in r["client_frame_gaps"]]
    return {
        "runs": len(runs),
        "runs_with_text": len(ok),
        "client_ttft_p50": percentile(ttft, 0.5),
        "client_ttft_p95": percentile(ttft, 0.95),
        "client_frame_gap_count": len(gaps),
        "client_frame_gap_mean": statistics.fmean(gaps) if gaps else None,
        "client_frame_gap_p95": percentile(gaps, 0.95),
        "total_p50": percentile([r["total"] for r in runs], 0.5),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="http://127.0.0.1:8011")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with httpx.Client(timeout=120) as client:
        for _ in range(args.warmup):
            one_run(client, args.base, args.max_tokens, PROMPT)
        runs = [
            one_run(client, args.base, args.max_tokens, PROMPT)
            for _ in range(args.runs)
        ]
    report = {
        "observer": "client (includes network and parsing)",
        "base": args.base,
        "prompt": PROMPT,
        "max_tokens": args.max_tokens,
        "warmup": args.warmup,
        "host": platform.platform(),
        "summary": summarise(runs),
        "runs": runs,
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
