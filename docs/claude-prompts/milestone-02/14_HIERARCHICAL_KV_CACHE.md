# Phase 14 · Hierarchical KV cache

Claude, implement this phase in the existing repository under the [master execution prompt](00_MASTER_EXECUTION_PROMPT.md). Check current code and tests before editing.

## Objective and audit evidence

Deliver the hierarchical kv cache behavior specified below. Original Phases 2 and 6. Evidence and tracked requirements: [A03](GAP_ANALYSIS.md#a03), [A04](GAP_ANALYSIS.md#a04), [A05](GAP_ANALYSIS.md#a05), [A27](GAP_ANALYSIS.md#a27), [A32](GAP_ANALYSIS.md#a32).

Reuse engine/memory allocator, block tables, prefix index, copy-on-write, rollback and dense-gather oracle. Inspect current offloading and serving setup before extension.

## Dependencies

12

## Implementation and integration

- Replace unbounded host storage with explicit device, CPU and NVMe byte budgets, including in-flight transfers, scale/metadata overhead and reserved capacity. Provide bounded async prefetch, atomic promotion/demotion, eviction of eligible blocks, backoff and a deterministic overload/recompute policy. Specify block identity (model/revision, tokenizer, position/RoPE, dtype/layout, adapter and tenant namespace), version, pin/lease ownership and reference counts. Use bounded storage files, checksum/version checks, atomic publication and orphan cleanup. Handle disk full, corrupt/stale data, cancellation and concurrent restore or eviction.
- Implement scaled and packed KV reference codecs with specified axes, scale metadata, clipping and round-trip tolerances. Compare dtype casts, compression ratios and compute/transfer costs. Add a token-importance eviction demonstration with quality comparison. Implement block-indexed attention reference with stable blockwise softmax and causal/position masks, avoiding full dense reconstruction where supported. Keep explicit capability dispatch and dense fallback with effective-path metrics. Custom optimized kernels remain deferred.
- Wire tier budgets, spill path, prefetch and KV formats into ServingSettings, builder, allocator and actual decode/batching path. Report logical/allocated/tier bytes, hits, misses, evictions, churn, transfer p95, TTFT/TPOT and quality. Expose bounded cache events for the playground.

## Verification and acceptance

Exercise allocation exhaustion, partial blocks, prefix isolation, refcount and copy-on-write, budget ceilings under concurrency, disk failure, rollback and leak-free cancellation. Compare logits/token IDs to dense/no-cache with format-specific tolerances. Drive an HTTP run that provably uses configured tiers and codecs and benchmark cache sizes, block size/gather, overhead and quality. Record actual CPU/MPS/NVMe evidence and separate remote accelerator results.

Run the existing applicable integration tests and add targeted cases for the new behavior. Discover any renamed paths, then record the commands actually used.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked pytest -q tests/integration/test_kv_cache.py tests/integration/test_serving_api.py
```

Use the master offline, cached-model, API and frontend procedures as applicable. Record actual device/backend, fixture or checkpoint revision, effective execution mode and artifacts. Apply the [hardware matrix](HARDWARE_QUALIFICATION_MATRIX.md).

## Checkpoint and definition of done

Update [progress](IMPLEMENTATION_PROGRESS.md) with audit IDs, interfaces, changed paths, suite results, reproducible commands, telemetry, evidence class and any blockers. Mark applicable algorithm, unit, runtime, scheduler, config, HTTP, UI, integration, E2E and performance layers individually. Close the local phase when its acceptance checks pass and remaining hardware rows have owners, prerequisites and repeatable procedures. Keep those hardware rows open until verified.
