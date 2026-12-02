# Phase 3 · Scheduling and Batching

Claude, implement this phase in `/Users/sachin/PycharmProjects/custom_lllm_infereence_engine`. Apply the [master execution prompt](00-master-execution.md) and audit the current worktree before editing. Preserve code that already meets these criteria.

## Existing status

`engine/scheduler/` is a stub tree; `RequestState` already defines waiting, prefill, decoding, preemption and terminal states. Paths beginning with `engine/`, `distributed/`, or other Python package directories are relative to `src/custom_lllm_infereence_engine/`.

## Dependencies

Phases 1–2.

## Implementation gaps

Introduce bounded admission and a deterministic iteration loop, then continuous batching with limits on active sequences and tokens per step. Account for mixed prompt lengths, positions and masks. Add chunked prefill, bounded fairness and a defined preemption/resume policy with KV rollback and no RNG reset. Single owner schedules and releases each request.

## Acceptance tests

Use fake clock and small real-model fixtures for batch vs single parity, arrival mid-decode, saturated queue, long/short fairness, request-local seeds, resource release, preemption progress and cancel at every stage.

## Commands

`uv run pytest -q tests/integration/test_scheduler.py` New test paths and entry points are proposed deliverables. Reuse equivalent existing locations if present and report the actual commands. Run the full baseline from the master prompt before closing the phase.

## Checkpoints and hardware

FIFO and backpressure → continuous batching → chunking and preemption → backend-specific tuning. Run mixed-length continuous batching, chunked prefill, cancellation and resource-release tests on each required backend. Tune token budgets and prefill chunk size by measured latency, goodput and memory on that backend.
