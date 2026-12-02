# Phase 11 · Advanced Optimization

Claude, implement this phase in `/Users/sachin/PycharmProjects/custom_lllm_infereence_engine`. Apply the [master execution prompt](00-master-execution.md) and audit the current worktree before editing. Preserve code that already meets these criteria.

## Existing status

Existing quantizer/FP8 codecs, reconstruction and benchmark paths are substantial. Loader quantization describes policy but does not integrate persistent compressed weights into native execution. Paths beginning with `engine/`, `distributed/`, or other Python package directories are relative to `src/custom_lllm_infereence_engine/`.

## Dependencies

Phases 1–3 and Phase 10 release gates. Serving integration can follow proven local paths.

## Implementation gaps

Profile to pick an optimization. Start with PyTorch-level speculative decoding behind a feature flag: deterministic greedy verification, then exact stochastic acceptance/rejection with residual sampling if supported. Track draft waste, acceptance and speed. Evaluate optimized attention or compiled paths only if already supported by PyTorch and correctness gates. Integrate actual quantized execution only through a supported backend with demonstrated packed storage, operator consumption and capability reporting.

## Acceptance tests

Greedy target-only parity, exact small-distribution tests for stochastic decoding, reject/recover and EOS/length boundaries, KV rollback on cancellation, quality and matched workload regression. Verify a requested unsupported accelerated path fails clearly.

## Commands

`uv run pytest -q tests/integration/test_speculative_decode.py tests/evaluation` and rerun the Phase 10 baseline with the feature flag off/on. New test paths and entry points are proposed deliverables. Reuse equivalent existing locations if present and report the actual commands. Run the full baseline from the master prompt before closing the phase.

## Checkpoints and hardware

Reference speculation → correctness gates → measure and qualify acceleration per backend. Benchmark supported built-in attention dispatch, reduced precision, compilation, packed-weight execution and speculative decoding where applicable. Include CPU thread/vectorized PyTorch paths, NVIDIA CUDA and Apple MPS acceleration, and equivalent runtime-native paths on qualified ROCm/XPU targets. Keep only measured improvements with parity and memory evidence; document unsupported or regressing combinations and retain a tested same-device reference.

Custom GPU kernels and low-level tuning remain deferred. Use existing PyTorch and backend-native acceleration for this phase.
