# Phase 2 · KV Cache Management

Claude, implement this phase in `/Users/sachin/PycharmProjects/custom_lllm_infereence_engine`. Apply the [master execution prompt](00-master-execution.md) and audit the current worktree before editing. Preserve code that already meets these criteria.

## Existing status

`engine/memory/` contains one-line stubs. Model memory estimation and instrumentation exist; quantization codecs do not provide runtime KV storage. Paths beginning with `engine/`, `distributed/`, or other Python package directories are relative to `src/custom_lllm_infereence_engine/`.

## Dependencies

Phase 1 forward/decode and no-cache oracle.

## Implementation gaps

Define a cache contract with layer/head shapes, positions, dtype/device and ownership. Start with dense reuse, then bounded reference blocks, block tables, paged gather and prefix reuse with revision/position/dtype keys, refcounts and copy-on-write for shared partial blocks. Implement eviction of unpinned blocks and atomic reserve/release. Gate offload and KV quantization behind explicit options and parity/quality evidence.

## Acceptance tests

Check per-step dense vs no-cache vs paged logits, block boundaries, prefix isolation, exhaustion and rollback, cancellation and zero leaked blocks; report logical bytes, allocated bytes, fragmentation, hits and evictions.

## Commands

`uv run pytest -q tests/integration/test_kv_cache.py` New test paths and entry points are proposed deliverables. Reuse equivalent existing locations if present and report the actual commands. Run the full baseline from the master prompt before closing the phase.

## Checkpoints and hardware

Dense parity → allocator invariants → prefix reuse → measured hardware-specific variants. Run dense and paged parity, ownership and leak tests on each required backend. Benchmark block sizing, device-native gathers and KV layouts. Gate reduced-precision KV storage and offload on capability, quality and measured results.
