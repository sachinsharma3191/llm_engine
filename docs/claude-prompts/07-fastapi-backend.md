# Phase 7 · FastAPI Backend

Claude, implement this phase in `/Users/sachin/PycharmProjects/custom_lllm_infereence_engine`. Apply the [master execution prompt](00-master-execution.md) and audit the current worktree before editing. Preserve code that already meets these criteria.

## Existing status

`learning_lab/main.py` is a separate FastAPI app with its own optional extra; `gateway/` and `router/` are scaffolds. Existing CLI entry point prints a greeting. Paths beginning with `engine/`, `distributed/`, or other Python package directories are relative to `src/custom_lllm_infereence_engine/`.

## Dependencies

Phases 1–3 and 6; distributed modes optional.

## Implementation gaps

Build a separate optional serving extra and app factory with lifespan-owned runtime. Support health/readiness, model discovery, validated completion and SSE streaming with stable finish reasons and errors. Add chat only for verified tokenizer templates. Set bounded timeouts, concurrency and payloads. Map overload/errors and cancel on disconnect. Keep API stack imports out of engine core.

## Acceptance tests

Test ASGI contract, validation, completion/stream equivalence, SSE ordering and final event, disconnect cleanup, readiness during startup and overload. Verify engine imports with serving extras absent.

## Commands

`uv run pytest -q tests/integration/test_serving_api.py` and document the actual `uv run uvicorn <module>:<app>` invocation. New test paths and entry points are proposed deliverables. Reuse equivalent existing locations if present and report the actual commands. Run the full baseline from the master prompt before closing the phase.

## Checkpoints and hardware

Fake engine contract → real model serving across the hardware matrix. Preserve existing Learning Lab routes and entry points. Run completion and streaming with a real tiny model on each required backend. Verify readiness exposes the effective device and dtype, and validate startup errors for unavailable or unsupported requests.
