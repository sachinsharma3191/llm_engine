# Phase 19 · Distributed KV cache and routing

Claude, implement this phase in the existing repository under the [master execution prompt](00_MASTER_EXECUTION_PROMPT.md). Check current code and tests before editing.

## Objective and audit evidence

Deliver the distributed kv cache and routing behavior specified below. Original Phases 2, 4 and 5. Evidence and tracked requirements: [A06](GAP_ANALYSIS.md#a06), [A12](GAP_ANALYSIS.md#a12), [A14](GAP_ANALYSIS.md#a14), [A17](GAP_ANALYSIS.md#a17), [A31](GAP_ANALYSIS.md#a31).

Reuse block/prefix identities and process-router timeout, liveness and duplicate handling. Audit documented request-ID hashing as the baseline.

## Dependencies

14, 17 identity contract and 18 worker contract

## Implementation and integration

- Define bounded shared KV metadata and remote lookup/fetch with lease owner, version, expiration, checksum and tenant/model/revision/adapter/tokenizer/layout/position identity. Wire cache-aware and load-aware routing to actual workers with score inputs for queue wait, usable cached prefix, transfer and compute cost. Retain deterministic fallback to recomputation with a reason. Bound directory, fanout, transfer and retries, expire stale metadata and reclaim on worker failure. Use authenticated identities and tenant boundaries from 21 when enabling shared tenancy. Provide machine-readable decisions with cache savings and cost.

## Verification and acceptance

Test cross-process prefix reuse and equivalent logits/tokens via HTTP, no stale/foreign hits, simultaneous fetch and eviction, lost worker, corruption, duplicate completion, partition and cleanup. Measure hit rates, routing quality, added latency and goodput with skewed workloads vs hash baseline. Validate multi-host reuse and failure on separate machines before qualifying it.

Run the existing applicable integration tests and add targeted cases for the new behavior. Discover any renamed paths, then record the commands actually used.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked pytest -q tests/integration/test_kv_cache.py tests/integration/test_distributed.py tests/integration/test_serving_api.py
```

Use the master offline, cached-model, API and frontend procedures as applicable. Record actual device/backend, fixture or checkpoint revision, effective execution mode and artifacts. Apply the [hardware matrix](HARDWARE_QUALIFICATION_MATRIX.md).

## Checkpoint and definition of done

Update [progress](IMPLEMENTATION_PROGRESS.md) with audit IDs, interfaces, changed paths, suite results, reproducible commands, telemetry, evidence class and any blockers. Mark applicable algorithm, unit, runtime, scheduler, config, HTTP, UI, integration, E2E and performance layers individually. Close the local phase when its acceptance checks pass and remaining hardware rows have owners, prerequisites and repeatable procedures. Keep those hardware rows open until verified.
