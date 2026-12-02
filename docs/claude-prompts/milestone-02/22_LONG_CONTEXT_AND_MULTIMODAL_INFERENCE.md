# Phase 22 · Long-context and multimodal inference

Claude, implement this phase in the existing repository under the [master execution prompt](00_MASTER_EXECUTION_PROMPT.md). Check current code and tests before editing.

## Objective and audit evidence

Deliver the long-context and multimodal inference behavior specified below. Original Phases 7 and 11. Evidence and tracked requirements: [A19](GAP_ANALYSIS.md#a19), [A29](GAP_ANALYSIS.md#a29).

Preserve context-budget checks, chunked prefill, existing text defaults and explicit model capabilities.

## Dependencies

13, 14, 15, 17

## Implementation and integration

- Implement an opt-in long-context runtime path on supported checkpoints with explicit position and memory contracts. Integrate block-aware KV, chunking, and supported sliding/window or sink retention policy. Teach RoPE scaling/extrapolation and attention sinks with position/quality comparisons. Respect checkpoint-specific RoPE metadata, prevent mismatched reuse and measure useful retrieval accuracy, TTFT/TPOT, peak memory and quality across lengths. Report any approximation separately.
- Integrate a supported pinned vision-language model and processor through model discovery, request validation, scheduler budgets and streaming serving. Define supported image types, dimensions, bytes and visual-token limits, ensure processing is bounded, and bind media/preprocessor identity into cache keys. Reject unsupported modalities and avoid unsolicited remote media fetch. Add UI capability-aware inputs and show position, context and memory traces.

## Verification and acceptance

Prove short-context parity, boundary validation, long-context retrieval and position correctness, cancellation and resource recovery. Test valid and malformed image inputs, processor parity, actual image-conditioned generation on a supported cached checkpoint, and text API compatibility. Fixtures can verify contracts while absent checkpoint/device keeps real multimodal qualification pending.

Run the existing applicable integration tests and add targeted cases for the new behavior. Discover any renamed paths, then record the commands actually used.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked pytest -q tests/integration/test_qwen_generation.py tests/integration/test_kv_cache.py tests/integration/test_serving_api.py
```

Use the master offline, cached-model, API and frontend procedures as applicable. Record actual device/backend, fixture or checkpoint revision, effective execution mode and artifacts. Apply the [hardware matrix](HARDWARE_QUALIFICATION_MATRIX.md).

## Checkpoint and definition of done

Update [progress](IMPLEMENTATION_PROGRESS.md) with audit IDs, interfaces, changed paths, suite results, reproducible commands, telemetry, evidence class and any blockers. Mark applicable algorithm, unit, runtime, scheduler, config, HTTP, UI, integration, E2E and performance layers individually. Close the local phase when its acceptance checks pass and remaining hardware rows have owners, prerequisites and repeatable procedures. Keep those hardware rows open until verified.
