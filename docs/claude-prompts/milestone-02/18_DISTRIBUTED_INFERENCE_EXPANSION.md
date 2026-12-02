# Phase 18 · Distributed inference expansion

Claude, implement this phase in the existing repository under the [master execution prompt](00_MASTER_EXECUTION_PROMPT.md). Check current code and tests before editing.

## Objective and audit evidence

Deliver the distributed inference expansion behavior specified below. Original Phase 4. Evidence and tracked requirements: [A09](GAP_ANALYSIS.md#a09), [A10](GAP_ANALYSIS.md#a10), [A11](GAP_ANALYSIS.md#a11), [A19](GAP_ANALYSIS.md#a19), [A27](GAP_ANALYSIS.md#a27), [A31](GAP_ANALYSIS.md#a31).

Reuse Gloo sharded Llama full-forward, process worker lifecycle, data-parallel router and capability errors.

## Dependencies

12, 14 cache contract and 15 runtime admission

## Implementation and integration

- First implement per-rank KV-cached TP prefill and incremental decode, including position/cache layout, collectives and cancellation. Specify rank, shard, process-group and topology contracts. Add executable multi-process CPU references for pipeline stage transfer and microbatches, expert dispatch with load balancing/capacity control, context partition with numerically stable attention merge, and sequence partition with gather/reduce-scatter. Demonstrate AllReduce, AllGather, ReduceScatter and AllToAll with rank/shape contracts; label portable emulation where a collective is unavailable.
- Define topology-aware placement from explicit hardware inventory and communication cost. Measure compute, exposed and total communication time; introduce overlap with synchronization and compare against serialized operation. Wire supported distributed modes into the runtime/FastAPI backend selector with explicit unsupported-combination errors. Expose rank/topology/collective trace to Phase 23.

## Verification and acceptance

Use two-rank Gloo tests against a deterministic single-rank oracle including per-step cached logits/IDs, uneven splits or rejection, mismatched ranks, timeouts, rank death, no deadlock or leaked processes. Prove real HTTP distributed execution for supported modes. Run distributed scaling and per-rank peak memory sweeps. Qualify real NCCL on multiple physical GPUs, and multi-host separately, with topology and overlap traces. CPU references are separately labeled.

Run the existing applicable integration tests and add targeted cases for the new behavior. Discover any renamed paths, then record the commands actually used.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked pytest -q tests/integration/test_distributed.py tests/integration/test_serving_api.py
```

Use the master offline, cached-model, API and frontend procedures as applicable. Record actual device/backend, fixture or checkpoint revision, effective execution mode and artifacts. Apply the [hardware matrix](HARDWARE_QUALIFICATION_MATRIX.md).

## Checkpoint and definition of done

Update [progress](IMPLEMENTATION_PROGRESS.md) with audit IDs, interfaces, changed paths, suite results, reproducible commands, telemetry, evidence class and any blockers. Mark applicable algorithm, unit, runtime, scheduler, config, HTTP, UI, integration, E2E and performance layers individually. Close the local phase when its acceptance checks pass and remaining hardware rows have owners, prerequisites and repeatable procedures. Keep those hardware rows open until verified.
