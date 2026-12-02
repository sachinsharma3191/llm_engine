# Phase 8 · Next.js Frontend

Claude, implement this phase in `/Users/sachin/PycharmProjects/custom_lllm_infereence_engine`. Apply the [master execution prompt](00-master-execution.md) and audit the current worktree before editing. Preserve code that already meets these criteria.

## Existing status

No frontend manifest or tracked frontend source was found. The Python Learning Lab is a separate app. Paths beginning with `engine/`, `distributed/`, or other Python package directories are relative to `src/custom_lllm_infereence_engine/`.

## Dependencies

Phase 7 API and stream contract.

## Implementation gaps

Create a small TypeScript Next.js client in `frontend/` with model selection, prompt entry, generation controls, live token display, cancel and errors. Match the API contract, handle partial SSE frames and Unicode, and configure the backend URL by environment. Keep secrets server-side and render output as text.

## Acceptance tests

Test stream parsing, error/empty/loading states and cancellation, and exercise a browser generation flow against a controlled API fixture. Verify keyboard usage and production build.

## Commands

From `frontend/`, run `npm ci`, `npm run test` and `npm run build` after wiring those scripts. New test paths and entry points are proposed deliverables. Reuse equivalent existing locations if present and report the actual commands. Run the full baseline from the master prompt before closing the phase.

## Checkpoints and hardware

Typed mock flow → real streaming integration. Use repo-pinned Node and a lockfile. Reuse one client contract across backends. Smoke-test the same stream and cancellation behavior against the serving matrix; keep browser behavior independent of model placement.
