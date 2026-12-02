# Phase 1 checkpoint · Core Inference Engine

Scope: [01-core-inference-engine.md](../01-core-inference-engine.md), under the [master execution prompt](../00-master-execution.md).
Baseline: HEAD `89a012f` with the existing dirty worktree preserved. Nothing was reset, cleaned, staged or committed.

## Status

| Item | Status | Evidence |
| --- | --- | --- |
| Tokenizer generation path (encode, masks, truncation, padding, batch and context-budget validation, EOS/PAD, incremental text) | Implemented | `tests/unit/tokenizer/test_generation.py` (26 passed) |
| Forward, cached prefill, one-token decode, full-recompute reference | Implemented | `tests/integration/test_single_request_generation.py::TestLogitsParity` |
| Greedy, request-local seeded temperature / top-k / top-p | Implemented | `engine/sampling/test_sampling.py` (24 passed), `TestSeededSampling` |
| Token budgets, EOS, length, cancellation, failure, terminal outcomes | Implemented | `TestStopPolicy`, `TestLifecycle`, `TestInvalidInput` |
| Greedy parity against `model.generate` (tiny model and real Qwen2.5-0.5B) | Passed on CPU and MPS | `TestGreedyParity`, `tests/integration/test_qwen_generation.py` |
| Left-padding mask and position parity | Passed on CPU and MPS | `test_left_padding_leaves_last_logits_unchanged` |
| CUDA parity | **Pending hardware verification** (no CUDA device on this host) | — |

**Phase 1 is closed on CPU and MPS. The CUDA gate stays open until the same tests run on an NVIDIA host.**

## Behaviour implemented or reused

- Reused: `RequestState` and its timing and transitions, `SpecialTokenManager` EOS and padding resolution, `ModelLoader` (the Qwen test loads through it), `ContextBudget`.
- New `engine/tokenizer/generation.py`: `encode_prompt`, `encode_batch`, `decode_tokens`, `IncrementalDecoder`. Exposed on `TokenizerManager` as `encode`, `encode_batch`, `decode`, `incremental_decoder`.
- New `engine/executor/`: `forward_cached`, `forward_reference`, `prefill`, `decode_step`, `positions_from_mask`. Uses transformers' own cache object (dense cache), which Phase 2 will replace.
- New `engine/sampling/`: `validate_sampling`, `make_generator`, `select_next_token`, plus temperature, top-k and top-p filters.
- New `engine/runtime/engine.py`: `GenerationEngine.generate(request, *, seed, mode, cancel_check)` returns `GenerationResult`. `ExecutionMode.CACHED` and `RECOMPUTE`. `FinishReason` is EOS, LENGTH, CANCELLED or FAILED.

Decisions:
- **EOS policy.** The EOS token is included in `generated_token_ids` (matching `model.generate`) and left out of `text`.
- **Seed.** `seed` is an argument to `generate`, not a `SamplingParams` field. `SamplingParams` has an exact-field test, and changing it would break that contract.
- **Invalid input raises** `ValueError`/`TypeError` before state is created. **Execution failure does not raise**: it returns a `FAILED` result whose `state.error` carries the message.
- **Sampling runs on CPU in float32.** This costs one vocabulary-sized host copy per token. It keeps seeded draws identical across devices. Moving filtering to the device is a later optimization that has to keep that property.
- Model is put in eval mode in the engine constructor.

## Changed paths

Modified: `engine/tokenizer/tokenizer_manager.py`, `engine/tokenizer/__init__.py`, `engine/sampling/{__init__,temperature,top_k,top_p,sampler}.py`, `engine/executor/{__init__,forward,prefill,decode}.py`, `engine/runtime/engine.py`.

New: `engine/tokenizer/generation.py`, `engine/sampling/test_sampling.py`, `tests/unit/tokenizer/test_generation.py`, `tests/integration/test_single_request_generation.py`, `tests/integration/test_qwen_generation.py`, `tests/fixtures/{__init__,tiny_lm}.py`.

## Commands actually run

```bash
# Baseline check before editing: 1098 passed, 14 skipped
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/unit/tokenizer tests/integration/tokenizer src/custom_lllm_infereence_engine/engine/model src/custom_lllm_infereence_engine/engine/runtime

# Full offline suite, final: 6272 passed, 33 skipped, 0 failed
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q -p no:cacheprovider

# Real cached checkpoints (MPS auto-detected): 25 passed
RUN_MODEL_TESTS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q -p no:cacheprovider -k 'loader_integration or RealModel or tokenizer_integration or qwen_generation'

# Real Qwen2.5-0.5B on the CPU numerical oracle: 3 passed
RUN_MODEL_TESTS=1 QWEN_TEST_DEVICE=cpu HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/integration/test_qwen_generation.py

# Formatting: black on the new and changed Phase 1 files
.venv/bin/black <changed files>
```

Targeted counts: sampling 24, tokenizer generation 26, single-request generation 2 × (devices: cpu, mps) across its tests, Qwen 3 per device.

## Hardware

- Host: Apple M4, macOS (darwin 25), PyTorch 2.15.0, transformers 5.24.1, Python 3.13.16.
- CPU: passed, the numerical oracle.
- MPS: passed (`torch.backends.mps.is_available() == True`).
- CUDA: not available here. **Pending hardware verification.** The device-parametrized tests add a `cuda` variant automatically when CUDA is present.

## Artifacts

No benchmark artifacts were produced in this phase. Phase 1 is a correctness phase.

## Open gaps

1. **CUDA gate** is open (see above).
2. **T5–T15 are not defined.** `docs/IMPLEMENTATION_TRACKER.md` lists "T5–T15: Pending, subsequent tokenizer phases" but nothing in the repo defines those items, so they cannot be reconciled to real requirements. The generation-facing requirements from the Phase 1 prompt are implemented and tested, as listed above. Someone needs to supply the T5–T15 definitions.
3. Batched **generation** is not implemented. `encode_batch` exists with padding and mask validation, but the engine only generates one request at a time. That belongs to Phase 3.
4. The **RECOMPUTE** path is O(n²) by design. It is the reference, not a performance path.
5. **Seeded sampling** is deterministic for a given seed and device, but its exact draws are not compared across devices. Seeded parity across CPU and MPS is not asserted.
6. Only the **dense cache** (transformers `DynamicCache`) is used. Phase 2 adds the owned cache contract.
7. ROCm and XPU are not probed.

## Next phase

Phase 2 (KV cache) depends on this phase's forward, decode and no-cache oracle, and those are in place. Phase 2 can start. Its own hardware gate is pending on the same CUDA host.
