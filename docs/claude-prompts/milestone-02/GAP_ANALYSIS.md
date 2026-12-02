# Audit findings and gap analysis

Baseline `35bd79c`. Sources are the [independent read-only audit](chatgpt-conversation://01a23507-79ed-76e0-b532-ea12b0fed07f), [roadmap conversation](chatgpt-conversation://6b0e4526-2878-83e8-8c8f-0a51a984fbe3), [Phase 1 checkpoint](../checkpoints/phase-01-core-inference.md), [Phases 2–11 checkpoint](../checkpoints/phases-02-11.md), and [release summary](../checkpoints/benchmarks/release-mps-qwen2.5-0.5b/summary.md) with its [JSON](../checkpoints/benchmarks/release-mps-qwen2.5-0.5b/results.json). Phase numbers below refer to the original phases; links target supplementary prompts. The ledger preserves verified scope and records unresolved claims in the same row.

## Historical evidence

The checkpoints report 6,535 offline passes and 33 skips. Independent audit recorded 260 targeted Python passes plus 17 localhost-restricted cases that passed on focused rerun, 140 CPU/MPS passes, 39 frontend passes, and two proxy E2E passes with existing build output. Counts overlap. Checkpoint and rerun each showed 5/5 MPS parity checks and a release-inconclusive verdict. The reported throughput and TTFT observations were 105.7 tokens/s and 282.32 ms p95 at checkpoint, and 96.0 tokens/s and 67.76 ms p95 in the rerun sample. Neither establishes a performance change. The clean-build and real browser checks remain pending. Worktree at prompt authoring also has local CI, Compose, Dockerfile and serving prefetch work. Inspect and preserve it before implementing.

### A01

Original phase 1. T5–T15 undefined; tokenizer and cached/recompute generation verified.

Recover definitions with provenance or keep unresolved. Verify tokenizer and seed contracts against pinned models. Preserve recompute as oracle. Supplementary phase [13](13_GRAMMAR_CONSTRAINED_DECODING.md). Evidence environment: CPU/MPS.

### A02

Original phase 1. Grammar constraints missing; native packed weights unsupported.

JSON Schema via actual sampler and HTTP; native dispatch requires profiler and quality evidence. Supplementary phase [13](13_GRAMMAR_CONSTRAINED_DECODING.md), [23](23_LEARNING_PLAYGROUND_AND_FINAL_QUALIFICATION.md). Evidence environment: CPU/MPS; packed-capable accelerator.

### A03

Original phase 2. Dense gather each paged step despite verified allocator/prefix/COW.

Block-indexed reference parity and explicit dense fallback with effective-path reporting. Supplementary phase [14](14_HIERARCHICAL_KV_CACHE.md). Evidence environment: CPU/MPS; CUDA tuning.

### A04

Original phase 2. Unbounded CPU dictionary; no bounded NVMe; prefetch/compression/importance.

Exercise measured device, CPU and NVMe budgets with real spill/prefetch, codec and eviction demo. Supplementary phase [14](14_HIERARCHICAL_KV_CACHE.md). Evidence environment: CPU/MPS plus storage.

### A05

Original phase 2. Dtype cast only and serving does not expose offload/reduced KV.

Wire scaled/packed KV formats and budgets in serving, verify ownership and HTTP codec use. Supplementary phase [14](14_HIERARCHICAL_KV_CACHE.md). Evidence environment: CPU/MPS; native backend separately.

### A06

Original phase 2. Distributed KV absent.

Show bounded cross-process reuse and isolate keys and ownership. Supplementary phase [19](19_DISTRIBUTED_KV_CACHE_AND_ROUTING.md). Evidence environment: Local processes; multi-host separately.

### A07

Original phase 3. FIFO/chunking/preemption verified; missing TTFT/TPOT, predicted/tenant cost and priority.

API admission/scheduler demonstrate deadline recovery, fairness and starvation bounds. Supplementary phase [15](15_PRODUCTION_REQUEST_SCHEDULING.md), [21](21_MULTI_TENANT_AND_FLEET_MANAGEMENT.md). Evidence environment: CPU/MPS plus load generator.

### A08

Original phase 3. Admission is bounded but event queue unbounded.

Bound pending events and callbacks; slow-reader HTTP test keeps fast peers progressing. Supplementary phase [15](15_PRODUCTION_REQUEST_SCHEDULING.md). Evidence environment: CPU/MPS.

### A09

Original phase 4. CPU DP and full-forward Gloo TP verified; no KV-cached TP.

Per-rank cached token/logit parity, API dispatch, timeout and teardown. Supplementary phase [18](18_DISTRIBUTED_INFERENCE_EXPANSION.md). Evidence environment: CPU Gloo; CUDA/NCCL separately.

### A10

Original phase 4. PP/EP/context/sequence staged or missing.

Executable references, expert load balance and supported mode integration. Supplementary phase [18](18_DISTRIBUTED_INFERENCE_EXPANSION.md). Evidence environment: CPU Gloo; physical accelerators separately.

### A11

Original phase 4. Topology placement and communication overlap absent.

Topology-aware placement and collective timing/overlap, including AllReduce, AllGather, ReduceScatter and AllToAll. Supplementary phase [18](18_DISTRIBUTED_INFERENCE_EXPANSION.md), [21](21_MULTI_TENANT_AND_FLEET_MANAGEMENT.md). Evidence environment: CPU reference; real NCCL multi-GPU/multi-host separately.

### A12

Original phase 4. Hash routing lacks load or cache awareness.

Measure actual worker routing versus existing hash and force stale-cache recovery. Supplementary phase [19](19_DISTRIBUTED_KV_CACHE_AND_ROUTING.md). Evidence environment: Local processes; multi-host separately.

### A13

Original phase 5. Packets/leases/ACK/loopback verified; no independently scalable or discoverable pools.

Show independent scaling/discovery and HTTP local/disaggregated selector. Supplementary phase [20](20_PRODUCTION_DISAGGREGATED_INFERENCE.md). Evidence environment: Local processes; separate hosts for remote.

### A14

Original phase 5. No cache-aware and cross-host recovery; no native GPU/RDMA transport.

API worker and transfer loss/replay drills, transfer latency/bandwidth; RDMA/InfiniBand introduction, qualified transport only on real fabric. Supplementary phase [19](19_DISTRIBUTED_KV_CACHE_AND_ROUTING.md), [20](20_PRODUCTION_DISAGGREGATED_INFERENCE.md). Evidence environment: Local TCP; multi-host and RDMA separate.

### A15

Original phase 6. Local deadlines/drain/restart/retry/metrics verified; reset and pressure drills open.

Inject simulated and perform actual supported drills; check recovery and leaks. Supplementary phase [21](21_MULTI_TENANT_AND_FLEET_MANAGEMENT.md). Evidence environment: Local simulation; physical backend separately.

### A16

Original phase 6. One model; no Multi-LoRA or managed warm-up/eviction.

Bound serving registry and adapter lifecycle; HTTP concurrency and pinning tests. Supplementary phase [17](17_MULTI_MODEL_AND_MULTI_LORA_SERVING.md), [21](21_MULTI_TENANT_AND_FLEET_MANAGEMENT.md). Evidence environment: CPU/MPS.

### A17

Original phase 6. Tenant identity/isolation/KV reuse and fleet rollout/placement absent.

Cross-tenant denial and scoped quotas/cache, staged model rollback and placement. Supplementary phase [19](19_DISTRIBUTED_KV_CACHE_AND_ROUTING.md), [21](21_MULTI_TENANT_AND_FLEET_MANAGEMENT.md). Evidence environment: CPU local; accelerator cluster separately.

### A18

Original phase 7. Schema accepts model but admission ignores it; response reports loaded ID.

Validate before admission, route model/revision, expose actual discovery/capabilities. Supplementary phase [17](17_MULTI_MODEL_AND_MULTI_LORA_SERVING.md). Evidence environment: CPU/MPS.

### A19

Original phase 7. Single model JSON/SSE verified; structured/multimodal/advanced selectors absent.

Exercise each supported backend/capability through real JSON/SSE; preserve chat template requirement and engine import isolation. Supplementary phase [13](13_GRAMMAR_CONSTRAINED_DECODING.md), [16](16_SPECULATIVE_DECODING_SERVING.md), [17](17_MULTI_MODEL_AND_MULTI_LORA_SERVING.md), [18](18_DISTRIBUTED_INFERENCE_EXPANSION.md), [20](20_PRODUCTION_DISAGGREGATED_INFERENCE.md), [22](22_LONG_CONTEXT_AND_MULTIMODAL_INFERENCE.md). Evidence environment: Per execution mode.

### A20

Original phase 7. Production concurrency pending.

Real-server load sweeps verify rejection, recovery, bounded queues, SLO and saturation evidence. Supplementary phase [12](12_BENCHMARK_CORRECTNESS_AND_QUALIFICATION.md), [15](15_PRODUCTION_REQUEST_SCHEDULING.md), [21](21_MULTI_TENANT_AND_FLEET_MANAGEMENT.md). Evidence environment: Each target backend.

### A21

Original phase 8. Existing streaming console verified; performance/playground missing.

Extend existing console with live traces, benchmarks and labeled demos. Supplementary phase [23](23_LEARNING_PLAYGROUND_AND_FINAL_QUALIFICATION.md). Evidence environment: Browser and live backend.

### A22

Original phase 8. Proxy used existing compiled output and tiny fixture; fresh build and real checkpoint browser E2E unverified.

Build clean and run browser against pinned checkpoint through real proxy. Supplementary phase [23](23_LEARNING_PLAYGROUND_AND_FINAL_QUALIFICATION.md). Evidence environment: Browser, frontend toolchain, checkpoint.

### A23

Original phase 9. Assets and Compose config exist; image builds/pulls, Compose live startup and CI execution unverified.

Record image builds, running Compose generation and CI execution artifacts. Supplementary phase [23](23_LEARNING_PLAYGROUND_AND_FINAL_QUALIFICATION.md). Evidence environment: Docker registry/daemon and CI.

### A24

Original phase 9. Kubernetes rollout unverified, HPA/accelerator placement missing, CUDA deployment open.

Manifest validation, actual rollout/rollback/scale, CPU/MPS native and remote CUDA procedures. Supplementary phase [21](21_MULTI_TENANT_AND_FLEET_MANAGEMENT.md), [23](23_LEARNING_PLAYGROUND_AND_FINAL_QUALIFICATION.md). Evidence environment: Cluster and CUDA runner.

### A25

Original phase 10. False pass by model/fingerprint/device mismatch; first-repeat report vs current median.

Synthetic reproduction, incompatibilities inconclusive, symmetric aggregation and CLI regression tests. Supplementary phase [12](12_BENCHMARK_CORRECTNESS_AND_QUALIFICATION.md). Evidence environment: CPU fixture.

### A26

Original phase 10. MPS real-model parity reproduced but no compatible release baseline.

Archive matched repeated evidence or keep inconclusive. Compare identity, dtype and effective settings. Supplementary phase [12](12_BENCHMARK_CORRECTNESS_AND_QUALIFICATION.md), [23](23_LEARNING_PLAYGROUND_AND_FINAL_QUALIFICATION.md). Evidence environment: Per device, pinned checkpoint.

### A27

Original phase 10. Release uses a single in-process closed-loop workload; richer evaluation absent.

Open/closed HTTP saturation plus cache, fairness, distributed scaling, speculative, quantization and economic evidence. Supplementary phase [12](12_BENCHMARK_CORRECTNESS_AND_QUALIFICATION.md), [14](14_HIERARCHICAL_KV_CACHE.md), [15](15_PRODUCTION_REQUEST_SCHEDULING.md), [16](16_SPECULATIVE_DECODING_SERVING.md), [18](18_DISTRIBUTED_INFERENCE_EXPANSION.md), [23](23_LEARNING_PLAYGROUND_AND_FINAL_QUALIFICATION.md). Evidence environment: Per target backend/topology.

### A28

Original phase 11. Standalone exact speculation; missing continuous batcher/HTTP and speedup evidence.

Real draft/target through serving, stochastic/greedy proof, rollback/cancel and matched speed benchmark. Supplementary phase [16](16_SPECULATIVE_DECODING_SERVING.md). Evidence environment: CPU/MPS; accelerated target separately.

### A29

Original phase 11. No dedicated long-context, multimodal or constrained output; context budget/chunking exists.

Public-path capability validation and long-context/real image checkpoint evidence. Supplementary phase [13](13_GRAMMAR_CONSTRAINED_DECODING.md), [22](22_LONG_CONTEXT_AND_MULTIMODAL_INFERENCE.md). Evidence environment: Compatible checkpoints and memory.

### A30

Original phase 11. Native packed weights unsupported; custom kernels deferred and compile lacked measured gain.

Label reconstructed vs native; require packed dispatch and repeated gains for enablement. Supplementary phase [23](23_LEARNING_PLAYGROUND_AND_FINAL_QUALIFICATION.md). Evidence environment: Packed-capable backend.

### A31

Original phase 1–11. CUDA parity/performance, ROCm/XPU, multi-GPU and multi-host pending.

Record feature/device/topology gates independently; keep absent environments blocked. Supplementary phase [12](12_BENCHMARK_CORRECTNESS_AND_QUALIFICATION.md), [18](18_DISTRIBUTED_INFERENCE_EXPANSION.md), [19](19_DISTRIBUTED_KV_CACHE_AND_ROUTING.md), [20](20_PRODUCTION_DISAGGREGATED_INFERENCE.md), [21](21_MULTI_TENANT_AND_FLEET_MANAGEMENT.md), [23](23_LEARNING_PLAYGROUND_AND_FINAL_QUALIFICATION.md). Evidence environment: Remote accelerator or hosts.

### A32

Original phase 1,3. Phase 1 batch generation/dense-only gaps superseded by Phase 2/3 local evidence; cross-device seeded draws unasserted.

Preserve and rerun batched/paged coverage, report seeded parity scope. Supplementary phase [13](13_GRAMMAR_CONSTRAINED_DECODING.md), [14](14_HIERARCHICAL_KV_CACHE.md), [15](15_PRODUCTION_REQUEST_SCHEDULING.md). Evidence environment: CPU/MPS; CUDA separately.
