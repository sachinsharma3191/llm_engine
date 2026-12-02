# Milestone 02 · Claude master execution prompt

Implement supplementary Phases 12–23 in `/Users/sachin/PycharmProjects/custom_lllm_infereence_engine`. Confirm `pwd -P`, the repository root, applicable instructions and current Git status. Treat the live worktree as the baseline and preserve staged, modified and untracked work. The [original master](../00-master-execution.md), original phase prompts and [checkpoints](../checkpoints/phases-02-11.md) are the prior milestone record. Audit baseline is `35bd79c`. Reuse working paths and preserve default serving/API behavior except for explicitly required validation or changes.

## First gate

Execute [Phase 12](12_BENCHMARK_CORRECTNESS_AND_QUALIFICATION.md) first. Reproduce the false pass and repeat asymmetry with tests before fixing them. Prove incompatible evidence and missing comparable repeats yield inconclusive and its release exit code. Do not tune performance or start later phases until the gate has regression evidence. A locally repaired gate can unlock later work while a device release verdict remains inconclusive.

## Phase prompts

- [12 · Benchmark correctness and qualification](12_BENCHMARK_CORRECTNESS_AND_QUALIFICATION.md)
- [13 · Grammar-constrained decoding](13_GRAMMAR_CONSTRAINED_DECODING.md)
- [14 · Hierarchical KV cache](14_HIERARCHICAL_KV_CACHE.md)
- [15 · Production request scheduling](15_PRODUCTION_REQUEST_SCHEDULING.md)
- [16 · Speculative decoding serving](16_SPECULATIVE_DECODING_SERVING.md)
- [17 · Multi-model and Multi-LoRA serving](17_MULTI_MODEL_AND_MULTI_LORA_SERVING.md)
- [18 · Distributed inference expansion](18_DISTRIBUTED_INFERENCE_EXPANSION.md)
- [19 · Distributed KV cache and routing](19_DISTRIBUTED_KV_CACHE_AND_ROUTING.md)
- [20 · Production disaggregated inference](20_PRODUCTION_DISAGGREGATED_INFERENCE.md)
- [21 · Tenant and fleet management](21_MULTI_TENANT_AND_FLEET_MANAGEMENT.md)
- [22 · Long-context and multimodal inference](22_LONG_CONTEXT_AND_MULTIMODAL_INFERENCE.md)
- [23 · Learning playground and final qualification](23_LEARNING_PLAYGROUND_AND_FINAL_QUALIFICATION.md)

Use the [dependency graph](DEPENDENCY_GRAPH.md), [audit ledger](GAP_ANALYSIS.md), [syllabus matrix](SYLLABUS_COVERAGE_MATRIX.md), [progress](IMPLEMENTATION_PROGRESS.md) and [hardware matrix](HARDWARE_QUALIFICATION_MATRIX.md). Keep general RAG, agent and judge evaluation outside scope.

## Implementation contract

Build small vertical slices using existing runtime and API entry points. For each finding track algorithm, unit tests, runtime, scheduler, serving settings, FastAPI, frontend, integration, E2E and performance. Mark layers N/A with a reason. Features advertised for serving must be reachable through the configured real runtime and HTTP, with both normal and failure-path tests. Keep reference-only educational paths explicitly labeled and executable where practical. Retain default portable fallback and tested capability validation. Record selected model/revision, backend, device, dtype and dispatch; device changes require opt-in. Preserve bounded resources and single terminal outcomes across retries, cancellation and shutdown.

Use two evidence dimensions. Execution class is real engine, executable reference (including CPU/Gloo when applicable), simulated, or introduction. Qualification state is planned, integrated, serving verified, performance qualified, failed, hardware/environment blocked, or intentionally deferred. A real execution class alone does not establish performance. CPU/MPS, CUDA, ROCm and XPU and each topology have separate rows. Use existing supported backend kernels; custom GPU kernels remain deferred.

## Verification and handoff

Run targeted existing and new tests first. Run the full offline suite with `PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked pytest -q -rs -p no:cacheprovider`. Use the locked environment and optional serving extra as configured in the repo. Run real checkpoint suites explicitly with `RUN_MODEL_TESTS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked pytest -q tests/integration/test_qwen_generation.py` when the pinned snapshot exists. Keep ordinary CI offline and request access to external resources only as needed. Use the pinned frontend Node toolchain and lockfile, run frontend tests and a fresh production build, then exercise live browser and API paths. Aim for at least 95% meaningful coverage of new behavior where measurable and document untested branches and reasons. Archive reproducible commands, environment, sizes, seeds, timings, skip reasons and artifact paths per phase. Re-run earlier gates when shared contracts change. Update progress before switching phases.
