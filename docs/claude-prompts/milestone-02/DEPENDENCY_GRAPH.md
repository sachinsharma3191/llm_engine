# Dependency graph

Phase 12 gate repair precedes all implementation. Feature-specific benchmark evidence flows back into the common release contract and Phase 23. Independent branches may proceed once their prerequisites are verified. Phase 15 can start before Phase 14 ends with a stable pressure contract. Phase 21 can start on local serving while shared-tenant routing and handoff qualification wait for Phases 19–20.

```mermaid
flowchart TD
  P12["12 Benchmarks"] --> P13["13 Grammar"]
  P12 --> P14["14 KV tiers"]
  P12 --> P15["15 Scheduling"]
  P13 -. compatibility .-> P16["16 Speculative serving"]
  P14 --> P16
  P15 --> P16
  P14 --> P17["17 Model and adapters"]
  P15 --> P17
  P14 --> P18["18 Distributed modes"]
  P15 --> P18
  P17 --> P19["19 Distributed KV"]
  P18 --> P19
  P19 --> P20["20 Disaggregated HTTP"]
  P17 --> P21["21 Tenant and fleet"]
  P18 --> P21
  P20 -. deployment qualification .-> P21
  P13 --> P22["22 Long context and multimodal"]
  P14 --> P22
  P15 --> P22
  P17 --> P22
  P16 --> P23["23 Playground and release evidence"]
  P20 --> P23
  P21 --> P23
  P22 --> P23
```

Recommended order is [12](12_BENCHMARK_CORRECTNESS_AND_QUALIFICATION.md), then [13](13_GRAMMAR_CONSTRAINED_DECODING.md), [14](14_HIERARCHICAL_KV_CACHE.md) and [15](15_PRODUCTION_REQUEST_SCHEDULING.md), then [16](16_SPECULATIVE_DECODING_SERVING.md), [17](17_MULTI_MODEL_AND_MULTI_LORA_SERVING.md) and [18](18_DISTRIBUTED_INFERENCE_EXPANSION.md) as interfaces settle, followed by [19](19_DISTRIBUTED_KV_CACHE_AND_ROUTING.md) and [20](20_PRODUCTION_DISAGGREGATED_INFERENCE.md). Start [21](21_MULTI_TENANT_AND_FLEET_MANAGEMENT.md) and [22](22_LONG_CONTEXT_AND_MULTIMODAL_INFERENCE.md) when their prerequisites are ready. Start playground scaffolding against stable APIs and close [23](23_LEARNING_PLAYGROUND_AND_FINAL_QUALIFICATION.md) after collecting feature evidence. Use a single-tenant/authenticated boundary for early distributed smoke, then enable shared tenancy once Phase 21 isolation passes.
