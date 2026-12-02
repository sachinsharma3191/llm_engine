# Phase 16 · Speculative decoding serving

Claude, implement this phase in the existing repository under the [master execution prompt](00_MASTER_EXECUTION_PROMPT.md). Check current code and tests before editing.

## Objective and audit evidence

Deliver the speculative decoding serving behavior specified below. Original Phases 7, 10 and 11. Evidence and tracked requirements: [A19](GAP_ANALYSIS.md#a19), [A27](GAP_ANALYSIS.md#a27), [A28](GAP_ANALYSIS.md#a28).

Keep engine/speculative exact greedy/stochastic verification, dense rollback, RNG, opt-in behavior and acceleration registry. Standalone ENGINE_SPECULATIVE behavior is historical evidence.

## Dependencies

12, 14, 15. Use 13's constraints where compatible.

## Implementation and integration

- Integrate a configurable draft and target into continuous batching and FastAPI runtime, including mixed speculative and ordinary rows. Verify model/tokenizer compatibility and draft memory/budget; define explicit fallback/rejection for unsupported adapters, grammars, cache modes and execution backends. Use per-row proposal/verify/commit boundaries, accept with min(1,p/q), draw from normalized positive target-minus-draft residual on rejection, and restore draft/target KV to the committed prefix. Emit only committed tokens, cap draft work under load and keep request-local RNG. Handle cancellation, EOS, budget, preemption and draft failure before/after committed output.
- Expose acceptance, proposed/verified/wasted tokens, draft/verify time and effective mode in serving metrics and a sanitized playground trace. Introduce Medusa, EAGLE and multi-token prediction through a concise comparison or clearly labeled reference trace. A weak or perfect synthetic draft is a correctness fixture; use an actual draft checkpoint for real speedup evidence.

## Verification and acceptance

Prove target-only greedy parity and stochastic distribution correctness by enumeration plus seeded repeatability, forced rejections and mixed rows. Exercise real HTTP stream equivalence, cancellation, failure and cache rollback. Benchmark off/on with matched target and workload, real draft, HTTP concurrency and saturation, including tail latency, goodput and memory. Report slowdown when observed and enable acceleration only where evidence supports it.

Run the existing applicable integration tests and add targeted cases for the new behavior. Discover any renamed paths, then record the commands actually used.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked pytest -q tests/integration/test_speculative_decode.py tests/integration/test_serving_api.py tests/integration/test_inference_benchmark.py
```

Use the master offline, cached-model, API and frontend procedures as applicable. Record actual device/backend, fixture or checkpoint revision, effective execution mode and artifacts. Apply the [hardware matrix](HARDWARE_QUALIFICATION_MATRIX.md).

## Checkpoint and definition of done

Update [progress](IMPLEMENTATION_PROGRESS.md) with audit IDs, interfaces, changed paths, suite results, reproducible commands, telemetry, evidence class and any blockers. Mark applicable algorithm, unit, runtime, scheduler, config, HTTP, UI, integration, E2E and performance layers individually. Close the local phase when its acceptance checks pass and remaining hardware rows have owners, prerequisites and repeatable procedures. Keep those hardware rows open until verified.
