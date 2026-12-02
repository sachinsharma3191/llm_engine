# Benchmark report (schema 1.0)

**Verdict: INCONCLUSIVE**

## Hardware
- device: mps
- device_name: arm
- platform: macOS-26.0.1-arm64-arm-64bit-Mach-O
- python: 3.13.16
- torch: 2.15.0

## Parity
- paged_vs_dense_greedy_ids: pass (3/3 prompts identical)
- batched_vs_dense_greedy_ids: pass (3/3 prompts identical)
- disaggregated_vs_dense_greedy_ids: pass (3/3 prompts identical)
- cached_vs_reference_logits: pass (max |Δlogit| 2.15e-05 vs 1e-04)
- speculative_vs_dense_greedy_ids: pass (3/3 prompts identical)

## Workload `closed-release`
- fingerprint: `3c62e92bfd65a7b4`
- offered: 48, outcomes: {'aborted': 0, 'cancelled': 0, 'completed': 48, 'failed': 0, 'overloaded': 0, 'timeout': 0}
- completed rps: 3.645, generated tokens/s: 105.7
- goodput rps: 3.645
- TTFT ms: p50=50.17 p95=282.32 n=48

## Gates
- parity: pass — 5/5 checks pass
- performance: inconclusive — no baseline supplied
