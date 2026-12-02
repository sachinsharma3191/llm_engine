# Master execution prompt for Claude

Implement the remaining inference-engine roadmap in `/Users/sachin/PycharmProjects/custom_lllm_infereence_engine`. Confirm `pwd -P` and `git rev-parse --show-toplevel` before making changes. The spelling of the path and import package is intentional. Follow applicable repository instructions and preserve the current staged, modified and untracked work. The audit saw in-progress tokenizer changes and untracked evaluation code and tests. Treat the working tree as the baseline. Do not reset, clean, stage unrelated work, or recreate working features.

## Reproduce the baseline

```bash
git status --short --branch
git diff --stat
git diff --cached --stat
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest -q -rs -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 RUN_MODEL_TESTS=1 .venv/bin/python -m pytest -q -p no:cacheprovider -k 'loader_integration or RealModel or tokenizer_integration'
```

Codex audited the dirty tree at HEAD `89a012f`. Default offline tests returned **5,764 passed, 59 skipped**. The selected cached-model run returned **21 passed, 1 skipped**. The runtime was macOS arm64, PyTorch 2.15.0, with CPU visible and MPS/CUDA unavailable inside the audit environment. The repository reports MPS results from prior runs. Probe your own execution environment. The cache contained Qwen/Qwen2.5-0.5B. Keep ordinary CI network-free and use tiny local fixtures. Use the cached model with offline flags when present, record its revision, and gate optional Hub access explicitly. Use Python 3.13+ and `uv.lock`; if the existing environment is absent, provision it with `uv sync --locked` when dependencies are available.

Read `docs/IMPLEMENTATION_TRACKER.md`, `docs/TEST_REPORT.md`, `docs/BENCHMARK_REPORT.md` and `docs/KNOWN_LIMITATIONS.md`. Reconcile reports with actual code and fresh test evidence. The tracker mixes historical runs and worktree snapshots. The existing Q10.11/Q10.12 quality work is a reusable baseline for roadmap Phase 10. Q10.13 end-to-end benchmarking still needs runtime integration.

## Execute in phase order

1. [Core Inference Engine](01-core-inference-engine.md)
2. [KV Cache Management](02-kv-cache-management.md)
3. [Scheduling and Batching](03-scheduling-and-batching.md)
4. [Distributed Inference](04-distributed-inference.md)
5. [Disaggregated Inference](05-disaggregated-inference.md)
6. [Production Reliability and Operations](06-production-reliability-and-operations.md)
7. [FastAPI Backend](07-fastapi-backend.md)
8. [Next.js Frontend](08-next-js-frontend.md)
9. [End-to-End Integration and Deployment](09-end-to-end-integration-and-deployment.md)
10. [Benchmarking and Inference Evaluation](10-benchmarking-and-inference-evaluation.md)
11. [Advanced Optimization](11-advanced-optimization.md)

Implement the smallest working vertical slice first (single request, dense cache, bounded scheduler). Earlier phases may capture the instrumentation required by Phase 10. Implement the supported backend paths alongside the reference path and record any pending hardware checks as release gates. Add regression tests at public entry points and preserve caller contracts. At each checkpoint record behavior implemented or reused, changed paths, commands actually run, pass/fail/skip counts, hardware, artifacts, open gaps and whether the next phase can start. Run targeted and full offline suites. Require repeatable acceptance evidence before marking a phase complete and rerun earlier gates when shared contracts change.

## Hardware support and acceleration

- Implement and qualify the full end-to-end inference path on **CPU, NVIDIA GPU via CUDA, and Apple GPU via MPS**. Include portable inference, cache, scheduler, serving and deployment tests on each. CPU is the numerical oracle and a first-class optimized target. A CPU pass alone does not close a hardware-dependent phase.
- Extend the same matrix to AMD GPUs via ROCm, Intel GPUs via XPU, or other backends when the chosen PyTorch build and target platform provide the required operators. Probe the actual build, device, dtype, operators, memory and collective support. Distinguish ROCm from NVIDIA CUDA even when both expose the `torch.cuda` API. Publish the qualification status per feature, device, dtype and topology. Portable single-device execution and multi-device/distributed support have separate entries.
- Honor explicit device selection, validate unsupported combinations before execution where possible, and report effective device, dtype and execution path. Permit fallback to a tested portable implementation on the same device. Changing devices requires explicit opt-in and must be recorded. Exercise both optimized and portable paths in parity tests.
- Profile prefill and decode separately. Prefer existing PyTorch/backend-native attention, kernels, compilation and supported dtype/quantized runtime paths. Tune batching, cache layout, thread count, synchronization and memory for each hardware class. Enable an optimization only when tests pass and repeated same-device measurements show it meets the declared latency, goodput and memory goals on representative workloads. Record a tested portable path for combinations without a qualifying acceleration.
- For each required backend, collect offline fixture results, cached-model parity, end-to-end smoke and Phase 10 benchmark artifacts. Record hardware model, OS, runtime build, selected execution path and reproducible commands. Missing access is **pending hardware verification**. Continue independent implementation and arrange the appropriate runner before claiming that backend is supported or that the hardware release gate has passed.
- Custom GPU kernels and low-level tuning remain deferred. This includes custom CUDA and Triton kernels. Keep general RAG, agent evaluation, LLM judges and managed evaluators outside this roadmap. Preserve the separate Learning Lab app.
