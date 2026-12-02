# Phase 13 · Grammar-constrained decoding

Claude, implement this phase in the existing repository under the [master execution prompt](00_MASTER_EXECUTION_PROMPT.md). Check current code and tests before editing.

## Objective and audit evidence

Deliver the grammar-constrained decoding behavior specified below. Original Phases 1, 7 and 11. Evidence and tracked requirements: [A01](GAP_ANALYSIS.md#a01), [A02](GAP_ANALYSIS.md#a02), [A19](GAP_ANALYSIS.md#a19), [A29](GAP_ANALYSIS.md#a29), [A32](GAP_ANALYSIS.md#a32).

Preserve cached and recompute generation, existing sampling seed semantics, EOS IDs/text behavior and tokenizer compatibility checks in engine/{tokenizer,sampling,runtime}.

## Dependencies

12

## Implementation and integration

- Search tracker, history and original roadmap for T5–T15. Recover definitions only when sourced. Record unresolved definitions and independently test encoding, masks/positions, chat templates where supported, special tokens, incremental Unicode and decode round-trips against supported pinned tokenizers. Cover existing seeded sampling and record per-device parity limits and the recompute path's reference complexity.
- Implement a bounded incremental grammar state and token mask for a documented JSON Schema subset. Map tokenizer byte sequences to parser transitions, including split UTF-8, escaped strings, numbers and partial tokens. Reject unsupported constructs at admission, cache schema compilation with bounds, allow EOS only in an accepting state and report exhausted mask or token budget explicitly. Specify grammar mask, logit bias, repetition penalties, top-k/top-p/temperature and stop matching order. Stop sequences must preserve valid structured output. Keep per-request state through batching, preemption, cancellation and rollback.
- Wire validated structured-generation and logits options through request schemas, local API completion/chat where supported, scheduler and the verified token sampler. Preserve existing SamplingParams field contract. Expose effective capabilities, consistent error payloads and structured/SSE support in the existing Next.js proxy and Phase 23 demo.

## Verification and acceptance

Exercise schema acceptance against an independent validator, impossible masks, invalid schema, Unicode and stops crossing token boundaries, EOS/length cases, mixed batched constrained and unconstrained rows, greedy and seeded parity, tiny and cached real-model tests, stream/nonstream agreement, cancellation and API compatibility on CPU and MPS when available.

Run the existing applicable integration tests and add targeted cases for the new behavior. Discover any renamed paths, then record the commands actually used.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked pytest -q tests/unit/tokenizer tests/integration/test_qwen_generation.py tests/integration/test_single_request_generation.py tests/integration/test_serving_api.py
```

Use the master offline, cached-model, API and frontend procedures as applicable. Record actual device/backend, fixture or checkpoint revision, effective execution mode and artifacts. Apply the [hardware matrix](HARDWARE_QUALIFICATION_MATRIX.md).

## Checkpoint and definition of done

Update [progress](IMPLEMENTATION_PROGRESS.md) with audit IDs, interfaces, changed paths, suite results, reproducible commands, telemetry, evidence class and any blockers. Mark applicable algorithm, unit, runtime, scheduler, config, HTTP, UI, integration, E2E and performance layers individually. Close the local phase when its acceptance checks pass and remaining hardware rows have owners, prerequisites and repeatable procedures. Keep those hardware rows open until verified.
