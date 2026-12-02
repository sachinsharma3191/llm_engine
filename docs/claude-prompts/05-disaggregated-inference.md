# Phase 5 · Disaggregated Inference

Claude, implement this phase in `/Users/sachin/PycharmProjects/custom_lllm_infereence_engine`. Apply the [master execution prompt](00-master-execution.md) and audit the current worktree before editing. Preserve code that already meets these criteria.

## Existing status

`disaggregated/{prefill,decode,kv_transport,coordination}` are scaffold packages. Paths beginning with `engine/`, `distributed/`, or other Python package directories are relative to `src/custom_lllm_infereence_engine/`.

## Dependencies

Phases 1–4, especially the KV ownership and worker contracts.

## Implementation gaps

Define a versioned prefill-to-decode handoff carrying model/tokenizer identity, dtype, shape, positions and request IDs. Implement an in-process reference, then bounded loopback transport with checksums, acknowledgement, idempotency, ownership transfer, leases and cancellation. Use safe tensor serialization. Avoid accelerator-specific transports in this phase.

## Acceptance tests

Check colocated parity, transfer byte and latency accounting, duplicate/reordered acknowledgement, truncated or mismatched metadata, expiry and failures on either side. Show cleanup and no duplicate token or terminal event.

## Commands

`uv run pytest -q tests/integration/test_disaggregated.py` New test paths and entry points are proposed deliverables. Reuse equivalent existing locations if present and report the actual commands. Run the full baseline from the master prompt before closing the phase.

## Checkpoints and hardware

Reference handoff → loopback → supported cross-host deployment and measured transfer. Verify colocated parity and device placement after KV reconstruction on every required backend. Report host staging and transfer bytes explicitly. Use backend-native transfer only where supported, and only after the portable transport passes.
