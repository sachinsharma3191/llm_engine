# Phase 4 · Distributed Inference

Claude, implement this phase in `/Users/sachin/PycharmProjects/custom_lllm_infereence_engine`. Apply the [master execution prompt](00-master-execution.md) and audit the current worktree before editing. Preserve code that already meets these criteria.

## Existing status

`distributed/` subpackages are scaffolds. PyTorch reports distributed support in the audit runtime; process-group execution was not tested. Paths beginning with `engine/`, `distributed/`, or other Python package directories are relative to `src/custom_lllm_infereence_engine/`.

## Dependencies

Phases 1–3.

## Implementation gaps

Start with independent data-parallel workers and routing. Add init/teardown, bounded worker timeouts, rank-aware errors and deterministic sharding contracts. Add reference Gloo tensor-parallel execution for one supported tiny architecture. Stage pipeline/expert parallelism and distributed cache after concrete model needs; preserve explicit unsupported-mode reporting.

## Acceptance tests

Verify two ranks on CPU against single-rank logits/IDs, uneven shards or explicit rejection, timeout and rank failure without deadlock, shutdown and no duplicate results. Report speedup, per-rank memory and communication overhead on compatible hardware.

## Commands

`uv run pytest -q tests/integration/test_distributed.py` New test paths and entry points are proposed deliverables. Reuse equivalent existing locations if present and report the actual commands. Run the full baseline from the master prompt before closing the phase.

## Checkpoints and hardware

Two-process data parallel → partitioned tensor parity → measured scaling. Use existing PyTorch collectives and verify each advertised topology. Qualify CPU Gloo and NVIDIA CUDA multi-GPU collectives separately on supported builds. Qualify ROCm collectives if claiming AMD support. Run Apple MPS worker routing locally where feasible and document available topology and collective limits. Test at least two physical GPUs for any multi-GPU claim, and separate two-host evidence.
