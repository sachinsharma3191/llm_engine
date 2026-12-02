# Phase 23 · Learning playground and final qualification

Claude, implement this phase in the existing repository under the [master execution prompt](00_MASTER_EXECUTION_PROMPT.md). Check current code and tests before editing.

## Objective and audit evidence

Deliver the learning playground and final qualification behavior specified below. Original Phases 1–11, especially 8–11. Evidence and tracked requirements: [A02](GAP_ANALYSIS.md#a02), [A21](GAP_ANALYSIS.md#a21), [A22](GAP_ANALYSIS.md#a22), [A23](GAP_ANALYSIS.md#a23), [A24](GAP_ANALYSIS.md#a24), [A26](GAP_ANALYSIS.md#a26), [A27](GAP_ANALYSIS.md#a27), [A30](GAP_ANALYSIS.md#a30), [A31](GAP_ANALYSIS.md#a31).

Extend existing frontend/app and frontend/lib state, server proxy, SSE and cancellation. Preserve the separate Learning Lab application.

## Dependencies

12 and evidence from 13–22. Begin UI scaffolding earlier against stable contracts.

## Implementation and integration

- Build interactive views with editable scenarios, observed results, source references and evidence labels. Cover tokens, attention, autoregression, prefill/decode, sampling, grammar, KV tables/prefix/refcounts/copy-on-write/eviction/offload, scheduling/preemption/SLOs, speculation, model/adapter selection, distributed ranks and collectives, disaggregated handoff, routing, long context/media, memory, latency, throughput, goodput, benchmark comparison and cost. Use actual serving APIs and bounded sanitized traces for real views. Label fixtures, simulations, reference execution and introductory material independently.
- Add FP8, FP4, INT8 and INT4 reference quantization comparisons with error/quality, effective memory and latency. Introduce GPTQ, AWQ and GGUF, distinguishing algorithm from container. Demonstrate roofline using attainable performance bounded by min(peak compute, bandwidth times arithmetic intensity), prefill/decode and compute- vs memory-bound regimes. Qualify native packed execution only with backend capability, profiler evidence of packed dispatch and shape/dtype, quality parity and repeated performance measures. Separate reconstructed-weight measurements and evaluate torch.compile only with measured gain. Custom kernels remain deferred.
- Use clean frontend build output, then run a browser against live FastAPI and a pinned real checkpoint. Verify model selection, visible text, streaming, cancellation and relevant new controls. Execute actual Docker backend/frontend builds and Compose startup, health, readiness and generation. Verify CI job execution and artifacts for the candidate commit. Validate Kubernetes manifests and, on available cluster, exercise rollout, HPA, placement and rollback. Qualify native CPU and MPS deployment, document commands for remote CUDA and complete Phase 12 performance release gates per supported target.

## Verification and acceptance

Capture browser test artifacts, fresh build and lockfile/toolchain evidence, Docker and Compose logs, CI run ID, rollout/rollback evidence, full offline and opt-in checkpoint test results, and release verdicts. Reconcile every syllabus and gap ID with a traceable acceptance artifact or exact blocker. Never infer real qualification from simulations, cached frontend builds, manifest checks or old benchmark artifacts.

Run the existing applicable integration tests and add targeted cases for the new behavior. Discover any renamed paths, then record the commands actually used.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --locked pytest -q tests/e2e/test_frontend_proxy.py tests/integration/test_serving_api.py tests/integration/test_inference_benchmark.py
```

Use the master offline, cached-model, API and frontend procedures as applicable. Record actual device/backend, fixture or checkpoint revision, effective execution mode and artifacts. Apply the [hardware matrix](HARDWARE_QUALIFICATION_MATRIX.md).

## Checkpoint and definition of done

Update [progress](IMPLEMENTATION_PROGRESS.md) with audit IDs, interfaces, changed paths, suite results, reproducible commands, telemetry, evidence class and any blockers. Mark applicable algorithm, unit, runtime, scheduler, config, HTTP, UI, integration, E2E and performance layers individually. Close the local phase when its acceptance checks pass and remaining hardware rows have owners, prerequisites and repeatable procedures. Keep those hardware rows open until verified.
