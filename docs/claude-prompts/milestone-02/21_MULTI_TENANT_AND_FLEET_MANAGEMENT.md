# Phase 21 · Tenant and fleet management

Claude, implement this phase in the existing repository under the [master execution prompt](00_MASTER_EXECUTION_PROMPT.md). Check current code and tests before editing.

## Objective and audit evidence

Deliver the tenant and fleet management behavior specified below. Original Phases 6 and 9. Evidence and tracked requirements: [A07](GAP_ANALYSIS.md#a07), [A11](GAP_ANALYSIS.md#a11), [A15](GAP_ANALYSIS.md#a15), [A16](GAP_ANALYSIS.md#a16), [A17](GAP_ANALYSIS.md#a17), [A20](GAP_ANALYSIS.md#a20), [A24](GAP_ANALYSIS.md#a24), [A31](GAP_ANALYSIS.md#a31).

Keep control plane health/readiness, deadline handling, safe retry, fault reporting, metrics, drains and existing deployment assets.

## Dependencies

15, 17, 18. Qualify 19–20 tenant-aware deployments once those modes are enabled.

## Implementation and integration

- Resolve tenant identity from verified credentials and authorize model/adapter and admin actions. Scope queues, concurrency, token and cache quotas, routing metadata, logs and cache reuse by tenant. Propagate verified identity across workers, and keep metric labels bounded. Define lifecycle desired/current state and fenced rollout, health-gated warm-up, drain and rollback. Coordinate topology/device-aware placement and Kubernetes resource requests, autoscaling signals and accelerator affinity. Verify no unsafe retries after emission.
- Add production-path restart, injected reset and memory-pressure drills, inspect resource/liveness recovery and leak counters. Label simulated failures. Provide controlled actual hardware drill procedures including isolation, rollback and recovery evidence. Benchmark quota/fairness and production concurrency. Expose scoped operator telemetry to Phase 23.

## Verification and acceptance

Test unauthorized requests, cross-tenant KV/adapter access, noisy-neighbor pressure, quota and capacity recovery, bad revision rollout and rollback. Validate manifests and use a cluster for rolling rollout, scaling and rollback when available. Record simulated vs actual device reset and allocator pressure per backend, with recovery time and before/after resources.

Run the existing applicable integration tests and add targeted cases for the new behavior. Discover any renamed paths, then record the commands actually used.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked pytest -q tests/integration/test_reliability.py tests/integration/test_serving_api.py
```

Use the master offline, cached-model, API and frontend procedures as applicable. Record actual device/backend, fixture or checkpoint revision, effective execution mode and artifacts. Apply the [hardware matrix](HARDWARE_QUALIFICATION_MATRIX.md).

## Checkpoint and definition of done

Update [progress](IMPLEMENTATION_PROGRESS.md) with audit IDs, interfaces, changed paths, suite results, reproducible commands, telemetry, evidence class and any blockers. Mark applicable algorithm, unit, runtime, scheduler, config, HTTP, UI, integration, E2E and performance layers individually. Close the local phase when its acceptance checks pass and remaining hardware rows have owners, prerequisites and repeatable procedures. Keep those hardware rows open until verified.
