"""Time model switches end to end through the gateway, and read the service's phase timings.

    python benchmarks/switch_timing.py --base http://localhost:8000 --token $ENGINE_ADMIN_TOKEN \
        --models Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-0.5B-Instruct --rounds 3
"""

import argparse
import json
import time

import httpx


def switch(client: httpx.Client, model_id: str) -> tuple[float, str]:
    started = time.perf_counter()
    job = client.post("/admin/models/load", json={"model_id": model_id}).json()
    while True:
        state = client.get(f"/admin/models/jobs/{job['job_id']}").json()
        if state["status"] != "running":
            return time.perf_counter() - started, state["status"]
        time.sleep(0.2)


def catalog_latency(client: httpx.Client, runs: int = 10) -> float:
    samples = []
    for _ in range(runs):
        started = time.perf_counter()
        client.get("/v1/catalog")
        samples.append(time.perf_counter() - started)
    samples.sort()
    return samples[len(samples) // 2] * 1000


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://localhost:8000")
    parser.add_argument("--token", required=True)
    parser.add_argument("--models", nargs=2, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    results = []
    with httpx.Client(base_url=args.base, headers={"x-admin-token": args.token}, timeout=600) as client:
        for round_index in range(args.rounds):
            for model_id in args.models:
                seconds, status = switch(client, model_id)
                results.append({"round": round_index, "model": model_id, "seconds": round(seconds, 2), "status": status})
                print(json.dumps(results[-1]), flush=True)
        median_catalog = catalog_latency(client)
    summary = {"switches": results, "catalog_median_ms": round(median_catalog, 1)}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
