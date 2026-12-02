# Phase 6 · Production Reliability and Operations

Claude, implement this phase in `/Users/sachin/PycharmProjects/custom_lllm_infereence_engine`. Apply the [master execution prompt](00-master-execution.md) and audit the current worktree before editing. Preserve code that already meets these criteria.

## Existing status

`reliability/`, `observability/` and `control_plane/` are scaffolds; request state and toolkit memory/latency instrumentation exist. Paths beginning with `engine/`, `distributed/`, or other Python package directories are relative to `src/custom_lllm_infereence_engine/`.

## Dependencies

Phases 1–3. Add adapters for available Phase 4–5 paths.

## Implementation gaps

Add readiness and liveness state, bounded queues and deadlines, graceful drain, cancellation and restart behavior, structured logs and low-cardinality metrics. Track queue depth/wait, active requests, rejected/errors, cache occupancy, latency and worker/transport failures. Define retry boundaries and suppress request content in logs by default.

## Acceptance tests

Inject model/worker failures and delays with a fake clock. Verify deadlines, drain completion, saturation behavior, readiness transitions, stable metric labels, terminal event uniqueness and cleanup.

## Commands

`uv run pytest -q tests/integration/test_reliability.py` New test paths and entry points are proposed deliverables. Reuse equivalent existing locations if present and report the actual commands. Run the full baseline from the master prompt before closing the phase.

## Checkpoints and hardware

Local lifecycle → telemetry → fault and drain drills on the hardware matrix. Run readiness, overload, cancellation, cleanup and drain on every required backend. Check memory pressure and backend-specific error reporting. Test real worker recovery for each supported topology.
