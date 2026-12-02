# Phase 20 · Production disaggregated inference

Claude, implement this phase in the existing repository under the [master execution prompt](00_MASTER_EXECUTION_PROMPT.md). Check current code and tests before editing.

## Objective and audit evidence

Deliver the production disaggregated inference behavior specified below. Original Phases 5 and 7. Evidence and tracked requirements: [A13](GAP_ANALYSIS.md#a13), [A14](GAP_ANALYSIS.md#a14), [A19](GAP_ANALYSIS.md#a19), [A31](GAP_ANALYSIS.md#a31).

Reuse disaggregated versioned safetensors packets, checksums, frame bounds, in-process/TCP loopback, leases, ACK idempotency and terminal cleanup.

## Dependencies

15, 18, 19

## Implementation and integration

- Implement independently registrable and scalable prefill/decode pools with discovery, health expiry and admission. Route by cache locality, readiness, transfer cost and available capacity. Wire selectable local/disaggregated execution into FastAPI settings/builder and runtime for JSON/SSE using the existing lifecycle. Version the handoff contract with immutable request/model/tokenizer/cache identity, cancellation, RNG, checksum, lease and bounded retry. Coordinate acknowledgement and ownership atomically with replay safety. Recover cross-process and cross-host on lost worker/transfer using a valid replica or recompute before output. After output begins preserve stream semantics and avoid token duplication, with explicit failure if exact safe resume lacks evidence.
- Publish stage and transfer latency, bandwidth, bytes, lease/retry outcomes and pool load. Introduce NCCL, RDMA and InfiniBand with labeled reference/simulation. Existing portable TCP is the fallback. Qualify native GPU/RDMA only when a supported transport and hardware are available.

## Verification and acceptance

Test real HTTP against distinct local worker processes for parity, scale pools independently, reject bad metadata, inject partial transfer, duplicate/reordered ACK, expired lease, disconnect, worker crash and restart. Check one terminal outcome and zero retained ownership. Repeat on two hosts and measure transport with documented network and host staging.

Run the existing applicable integration tests and add targeted cases for the new behavior. Discover any renamed paths, then record the commands actually used.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked pytest -q tests/integration/test_disaggregated.py tests/integration/test_serving_api.py
```

Use the master offline, cached-model, API and frontend procedures as applicable. Record actual device/backend, fixture or checkpoint revision, effective execution mode and artifacts. Apply the [hardware matrix](HARDWARE_QUALIFICATION_MATRIX.md).

## Checkpoint and definition of done

Update [progress](IMPLEMENTATION_PROGRESS.md) with audit IDs, interfaces, changed paths, suite results, reproducible commands, telemetry, evidence class and any blockers. Mark applicable algorithm, unit, runtime, scheduler, config, HTTP, UI, integration, E2E and performance layers individually. Close the local phase when its acceptance checks pass and remaining hardware rows have owners, prerequisites and repeatable procedures. Keep those hardware rows open until verified.
