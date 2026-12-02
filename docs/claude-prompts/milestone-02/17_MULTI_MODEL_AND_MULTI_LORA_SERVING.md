# Phase 17 · Multi-model and Multi-LoRA serving

Claude, implement this phase in the existing repository under the [master execution prompt](00_MASTER_EXECUTION_PROMPT.md). Check current code and tests before editing.

## Objective and audit evidence

Deliver the multi-model and multi-lora serving behavior specified below. Original Phases 6 and 7. Evidence and tracked requirements: [A16](GAP_ANALYSIS.md#a16), [A18](GAP_ANALYSIS.md#a18), [A19](GAP_ANALYSIS.md#a19).

Reuse model loader, builder, lifespan-owned runtime, discovery endpoint and response model reporting from 35bd79c. At audit time the accepted request model field was ignored.

## Dependencies

12 and 15. Use cache identity contract from 14.

## Implementation and integration

- Validate requested model IDs before admission for completion and chat. Preserve legacy default when omitted if supported by the existing API. Publish only accessible models and capabilities. Route known model ID and revision to the right executor/tokenizer; reject unknown or incompatible model/adapter combinations with stable errors. Support concurrent model registrations and real LoRA adapters with immutable identities, checked base compatibility, dynamic load/unload under a bounded budget and lease/pin semantics. Isolate model/tokenizer/revision/adapter cache identity and batching groups. Implement bounded load, warm-up, eviction, draining and failed-load recovery; in-flight work pins its revision.
- Define opt-in cost/quality-aware selection among eligible models with budgets and policy evidence while honoring explicitly requested IDs. Wire discovery/routing to existing proxy and console with actual selected model/adapter status.

## Verification and acceptance

Drive two real model identities and at least two deterministic adapters, validate actual distinct outputs or logits against direct references, test unknown IDs in both routes, concurrency, dynamic unload during generation, model warm-up/failure and cache isolation. Confirm existing single-model JSON/SSE, health and readiness behavior. Record CPU/MPS capability and later accelerator evidence.

Run the existing applicable integration tests and add targeted cases for the new behavior. Discover any renamed paths, then record the commands actually used.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked pytest -q tests/integration/test_serving_api.py tests/integration/test_reliability.py
```

Use the master offline, cached-model, API and frontend procedures as applicable. Record actual device/backend, fixture or checkpoint revision, effective execution mode and artifacts. Apply the [hardware matrix](HARDWARE_QUALIFICATION_MATRIX.md).

## Checkpoint and definition of done

Update [progress](IMPLEMENTATION_PROGRESS.md) with audit IDs, interfaces, changed paths, suite results, reproducible commands, telemetry, evidence class and any blockers. Mark applicable algorithm, unit, runtime, scheduler, config, HTTP, UI, integration, E2E and performance layers individually. Close the local phase when its acceptance checks pass and remaining hardware rows have owners, prerequisites and repeatable procedures. Keep those hardware rows open until verified.
