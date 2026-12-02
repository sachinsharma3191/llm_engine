# Phase 10 · Benchmarking and Inference Evaluation

Claude, implement this phase in `/Users/sachin/PycharmProjects/custom_lllm_infereence_engine`. Apply the [master execution prompt](00-master-execution.md) and audit the current worktree before editing. Preserve code that already meets these criteria.

## Existing status

`engine/evaluation/`, `tests/evaluation/` and quantization quality drivers already cover logits divergence, perplexity and corpus/windows. `RequestState`, `LatencyProfiler`, `percentile` and `MemoryProfiler` exist. `performance_toolkit/benchmarking`, `goodput` and report packages are scaffolds. Q10.13 end-to-end measurement is outstanding. Paths beginning with `engine/`, `distributed/`, or other Python package directories are relative to `src/custom_lllm_infereence_engine/`.

## Dependencies

Phases 1–3 for engine metrics, 4–5 for distributed and handoff measurement, 7–9 for HTTP/load runs. Speculative correctness gate precedes Phase 11 integration.

## Implementation gaps

Implement the runner and contracts below. Add configurable concurrency/arrival schedules, warmup, steady windows, abort/error accounting and reports. Reuse existing quality and instrumentation modules.

## Acceptance tests

Test exact metric values and eligible counts with fake clock traces, deterministic CPU parity, regression pass/fail behavior, timeout/overload accounting and schema compatibility.

## Commands

`uv run pytest -q tests/evaluation src/custom_lllm_infereence_engine/performance_toolkit/instrumentation tests/integration/test_inference_benchmark.py` and `uv run python -m custom_lllm_infereence_engine.performance_toolkit.benchmarking --profile smoke --device cpu` after wiring the CLI. New test paths and entry points are proposed deliverables. Reuse equivalent existing locations if present and report the actual commands. Run the full baseline from the master prompt before closing the phase.

## Checkpoints and hardware

Offline synthetic checks → model correctness → serving load → per-device release gates. Require matched reference/optimized workload pairs separately for CPU, CUDA, MPS and each additional qualified backend. Record p50/p95/p99, goodput, peak memory, quality, effective device and selected kernel/path. Compare like hardware, runtime and dtype; store artifact metadata and fail a required release gate with missing evidence.

## Metric and reporting contract

- **Latency.** Measure client TTFT from send to first generated token and keep engine TTFT from arrival to first token as a separately named metric. Per-request TPOT is (last minus first token time) divided by (generated tokens minus one). ITL is each consecutive token interval. Track total request, queue, prefill and decode durations separately. Use monotonic clock differences on the same host. Preserve zero/one-token cases with unavailable TPOT or ITL, and keep timeouts/failures visible. If SSE coalesces multiple tokens, use engine timestamps or label client measurements as chunk intervals.
- **Throughput and goodput.** Report offered/completed requests per second, prompt and generated tokens per second, and goodput as successful requests meeting the configured SLOs per observation second. Also report the fraction of all offered requests that meet SLOs, with the convention for unavailable metrics and measurement-window boundaries specified. Distinguish service from client-observed rates. Include errors, rejects, timeouts and cancellation counts.
- **Distributions.** Report p50/p90/p95/p99 with sample counts, units and estimator. Separate pooled token ITL from per-request TPOT. Preserve per-request samples or sufficiently detailed raw inputs. Flag small samples and record warmup exclusion.
- **Cache, memory and scheduling.** Measure KV bytes, capacity, utilization, prefix hits/misses and reused tokens, evictions, fragmentation, offload bytes, queue depth/wait, backlog, batch sizes/token composition, preemptions and scheduler step time. Record allocated/reserved/peak memory when supported and sampled RSS or MPS figures with measurement method.
- **Numerical parity and quantization quality.** Compare full, cached, paged, batched, distributed and disaggregated logits/greedy IDs where implemented with matched masks/positions and explicit dtype tolerances. Reuse corpus fingerprints, logits MAE/RMSE/KL/JS/top-k and NLL/perplexity. Report reference versus candidate, tokenizer/model revision, methodology and threshold. Label reconstructed-weight and native paths separately.
- **Speculative correctness.** Adopt target-only and tiny known-distribution fixtures, acceptance and rejection cases, residual sampling, cache rollback and EOS/length handling. Wire gates when Phase 11 lands. Until then report skipped with reason.
- **Distributed performance.** Record topology, ranks, model shards, per-rank memory, communication time/bytes and transfer time/bytes, single-rank baseline, speedup and efficiency. Distinguish CPU Gloo, multi-GPU and multi-host runs.
- **Load and regression.** Include closed-loop concurrency and open-loop offered rates, burst/saturation, short/long mixes, warm/cold prefixes, configurable SLO and pass thresholds. Store versioned JSON plus readable summaries, hardware/device/dtype/runtime settings, git revision, model/tokenizer revision, seed and workload fingerprint. Gate deterministic CPU correctness on every CI run. Gate release performance on matched runners for every required backend, multiple repeats, sufficient samples and explicit absolute/relative limits. Incompatible or missing required evidence must yield a clear inconclusive/failing gate, never a pass. Exit nonzero on failed required gates.

Keep this suite focused on inference engine and serving behavior. General RAG, agents, LLM-as-judge, golden-answer datasets and managed online evaluator workflows belong to a separate project.
