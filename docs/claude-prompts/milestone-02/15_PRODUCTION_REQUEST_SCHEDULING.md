# Phase 15 · Production request scheduling

Claude, implement this phase in the existing repository under the [master execution prompt](00_MASTER_EXECUTION_PROMPT.md). Check current code and tests before editing.

## Objective and audit evidence

Deliver the production request scheduling behavior specified below. Original Phases 3, 6 and 7. Evidence and tracked requirements: [A07](GAP_ANALYSIS.md#a07), [A08](GAP_ANALYSIS.md#a08), [A20](GAP_ANALYSIS.md#a20), [A27](GAP_ANALYSIS.md#a27), [A32](GAP_ANALYSIS.md#a32).

Reuse continuous batcher, FIFO limits, chunked prefill, oldest-prefill progress, preemption and request-local RNG, deadlines and HTTP overload.

## Dependencies

12. Coordinate cache pressure with 14 and tenant contracts with 21.

## Implementation and integration

- Define predicted cost from prompt/output bounds and KV demand. Implement configurable priority and tenant-aware admission, token budgets, TTFT/TPOT-aware ordering, deadline feasibility and fairness via documented aging or deficit accounting. Define progress bounds under eligible load and distinguish overload drops from starvation. Keep reserve/release single-owner and cancellations idempotent across queue, prefill, decode and streaming.
- Bound stream queues in bytes/events, including cross-thread pending callbacks and any runtime command buffer that can grow with traffic. Use bounded delivery and a defined slow-reader timeout/cancel policy with an independent terminal path. Never stall unrelated rows or drop data while returning success. Wire settings to serving/runtime, expose scheduler metrics and sanitized queue timeline, and preserve stable status/finish reasons and disconnect behavior.

## Verification and acceptance

Use a fake clock for mixed long/short requests, sustained priority imbalance, tenant quotas, starvation bounds and deadline reclamation. Run real HTTP with stalled readers alongside fast streams and check memory ceilings, one terminal outcome, capacity recovery and no leaks. Measure fairness, admission accuracy, p95 TTFT/TPOT, goodput and saturation across concurrency on target CPU/MPS and later CUDA.

Run the existing applicable integration tests and add targeted cases for the new behavior. Discover any renamed paths, then record the commands actually used.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked pytest -q tests/integration/test_scheduler.py tests/integration/test_reliability.py tests/integration/test_serving_api.py
```

Use the master offline, cached-model, API and frontend procedures as applicable. Record actual device/backend, fixture or checkpoint revision, effective execution mode and artifacts. Apply the [hardware matrix](HARDWARE_QUALIFICATION_MATRIX.md).

## Checkpoint and definition of done

Update [progress](IMPLEMENTATION_PROGRESS.md) with audit IDs, interfaces, changed paths, suite results, reproducible commands, telemetry, evidence class and any blockers. Mark applicable algorithm, unit, runtime, scheduler, config, HTTP, UI, integration, E2E and performance layers individually. Close the local phase when its acceptance checks pass and remaining hardware rows have owners, prerequisites and repeatable procedures. Keep those hardware rows open until verified.
