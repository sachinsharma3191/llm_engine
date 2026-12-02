# Phase 12 · Benchmark correctness and qualification

Claude, implement this phase in the existing repository under the [master execution prompt](00_MASTER_EXECUTION_PROMPT.md). Check current code and tests before editing.

## Objective and audit evidence

Deliver the benchmark correctness and qualification behavior specified below. Original Phase 10 and shared hardware requalification. Evidence and tracked requirements: [A20](GAP_ANALYSIS.md#a20), [A25](GAP_ANALYSIS.md#a25), [A26](GAP_ANALYSIS.md#a26), [A27](GAP_ANALYSIS.md#a27), [A31](GAP_ANALYSIS.md#a31).

Reuse performance_toolkit/benchmarking/{gates,cli,records,profiles,workload,metrics,driver}.py, existing parity checks and tests/integration/test_inference_benchmark.py. Preserve open/closed drivers, SSE timing, SLO accounting, and exit conventions.

## Dependencies

None. Finish gate repair and regression evidence before starting any later phase.

## Implementation and integration

- Reproduce the audit false pass with a synthetic baseline using a different model key, workload fingerprint and device name but matching broad device/Torch/platform and workload name. Assert each mismatch independently and through the release CLI. Current reports serialize repeat zero while the gate compares current median to the baseline's published sample. Construct an outlier-first fixture where this asymmetry changes the verdict.
- Define versioned evidence with immutable resolved checkpoint/tokenizer revision, workload fingerprint (including mode, arrivals, concurrency, lengths, seeds and generation options), device identity/count/topology, runtime/driver/software, effective dtype/backend, and all relevant serving configuration. Define explicit comparison keys and an allowlist for intentionally varied factors in experiments. Gate each side on complete, finite, compatible evidence. Reject name-only comparisons, malformed/duplicate records and legacy reports lacking repeat evidence with an explicit reason. Persist per-repeat metrics and sample counts, aggregate current and baseline identically using the stated median of repeat-level metrics, and show the same aggregate in JSON and Markdown. Keep tail percentiles per repeat distinct from pooled percentiles. Preserve exit 0 pass, 1 fail, 3 inconclusive at release entry; smoke remains a separate profile.
- After repair, build real-server JSON/SSE HTTP workloads: independently scheduled arrivals timed from intended launch, and closed-loop concurrency sweeps from idle through saturation with warmup and steady windows. Capture offered/achieved rates, outcomes including timeout/overload, TTFT, TPOT, ITL, E2E, phase/queue times, percentiles with counts, throughput, goodput, SLO attainment, and memory. Include slow readers and cancellation. Add reusable profiles and evidence hooks for cache/offload, scheduler fairness, distributed scaling/communication, speculative speedup, weight/KV quality and throughput, and cost per successful request/token with stated pricing assumptions. Later phases supply feature-specific runs. Preserve existing benchmark comparison inputs for Phase 23.

## Verification and acceptance

Exercise compatible pass and genuine regression fail, mismatch per identity field, absent/legacy baseline, missing metric/undersampling, repeat order changes and missing/failed parity. Compare rendered and JSON verdicts and repeat metadata. Measure actual HTTP concurrency and saturation against a pinned supported checkpoint and record exact server and driver commands. Local CPU/MPS correctness and measurements have device-specific evidence. An absent compatible baseline keeps release inconclusive.

Run the existing applicable integration tests and add targeted cases for the new behavior. Discover any renamed paths, then record the commands actually used.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked pytest -q tests/integration/test_inference_benchmark.py
```

Use the master offline, cached-model, API and frontend procedures as applicable. Record actual device/backend, fixture or checkpoint revision, effective execution mode and artifacts. Apply the [hardware matrix](HARDWARE_QUALIFICATION_MATRIX.md).

## Checkpoint and definition of done

Update [progress](IMPLEMENTATION_PROGRESS.md) with audit IDs, interfaces, changed paths, suite results, reproducible commands, telemetry, evidence class and any blockers. Mark applicable algorithm, unit, runtime, scheduler, config, HTTP, UI, integration, E2E and performance layers individually. Close the local phase when its acceptance checks pass and remaining hardware rows have owners, prerequisites and repeatable procedures. Keep those hardware rows open until verified.
