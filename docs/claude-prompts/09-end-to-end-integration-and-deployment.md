# Phase 9 · End-to-End Integration and Deployment

Claude, implement this phase in `/Users/sachin/PycharmProjects/custom_lllm_infereence_engine`. Apply the [master execution prompt](00-master-execution.md) and audit the current worktree before editing. Preserve code that already meets these criteria.

## Existing status

`deployment/{docker,monitoring,kubernetes}` and `benchmarks/` contain placeholders. README was empty at audit. Paths beginning with `engine/`, `distributed/`, or other Python package directories are relative to `src/custom_lllm_infereence_engine/`.

## Dependencies

Phases 6–8; optional distributed profiles depend on 4–5.

## Implementation gaps

Document local startup and create reproducible backend/frontend/Docker Compose setup with pinned dependencies, readiness and explicit model/cache configuration. Provide a tiny offline harness, environment template, monitoring smoke and CI end-to-end gate. Stage Kubernetes only after Compose smoke with documented resource and probe settings.

## Acceptance tests

Fresh build/start, ready → generate → stream → cancel → drain, failed backend/readiness check and clean shutdown. Verify secrets stay out of images, port/config overrides, and persistence only where documented.

## Commands

`docker compose config`, `docker compose up --build -d --wait`, `uv run pytest -q tests/e2e`, `docker compose down` from the documented project directory. New test paths and entry points are proposed deliverables. Reuse equivalent existing locations if present and report the actual commands. Run the full baseline from the master prompt before closing the phase.

## Checkpoints and hardware

Local smoke → backend-specific deployment profiles → CI release gate. Provide CPU and NVIDIA CUDA deployment profiles and an Apple MPS native macOS launch path. Add separately documented runtime profiles for additional qualified targets. Run the same end-to-end checks for each advertised profile on suitable runners.
