# Phase 1 · Core Inference Engine

Claude, implement this phase in `/Users/sachin/PycharmProjects/custom_lllm_infereence_engine`. Apply the [master execution prompt](00-master-execution.md) and audit the current worktree before editing. Preserve code that already meets these criteria.

## Existing status

`engine/runtime/request.py` already implements state transitions and timing. `engine/model/` implements device/precision selection, configuration, loader, warmup and memory estimation. `engine/tokenizer/` implements T1–T4 (configuration, vocabulary/embedding compatibility and special-token resolution). `engine/runtime/engine.py`, `executor/` and `sampling/` are stubs. Paths beginning with `engine/`, `distributed/`, or other Python package directories are relative to `src/custom_lllm_infereence_engine/`.

## Dependencies

None.

## Implementation gaps

Finish the generation-facing tokenizer path first: encode/decode, attention masks, batch and context-budget validation, EOS/PAD resolution and incremental text semantics. Reconcile tracker T5–T15 with real requirements before marking them complete. Use the existing loaded PyTorch/Hugging Face model for explicit forward, prefill, and one-token decode. Keep a full-recompute reference path. Implement greedy and request-local seeded temperature/top-k/top-p sampling, token budgets, EOS and terminal outcomes. Reuse existing request timing and state; keep model eval/inference mode.

## Acceptance tests

Compare identical input logits and greedy IDs against direct model execution and `generate` with identical settings. Test masks/positions, prompt versus generated IDs, EOS policy, invalid sampling, context overflow, deterministic seeded sampling, Unicode, cancellation and failure.

## Commands

`uv run pytest -q tests/unit/tokenizer tests/integration/tokenizer src/custom_lllm_infereence_engine/engine/model src/custom_lllm_infereence_engine/engine/runtime` New test paths and entry points are proposed deliverables. Reuse equivalent existing locations if present and report the actual commands. Run the full baseline from the master prompt before closing the phase.

## Checkpoints and hardware

Land tokenizer generation support, then deterministic single-request generation and cached-model parity across the required backend matrix. Validate native placement, cached decode, sampling, supported dtypes and numerical parity on each required backend. Tune inference mode, tensor placement and supported attention dispatch. Keep host transfers out of the token hot path where practical.
