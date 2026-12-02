# Implementation Tracker

Curriculum numbering is preserved and not renumbered.

**Last verified:** 2026-11-30

## Environment

| | |
| --- | --- |
| Python | 3.13.16 |
| PyTorch | 2.15.0 |
| Platform | macOS-26.0.1-arm64-arm-64bit-Mach-O (arm64) |
| CPU | available |
| Apple MPS | available |
| NVIDIA CUDA | **not available** |

Every CUDA cell below reads `PENDING`, never `VERIFIED`. CUDA code paths are
written and left **uncovered** — they are not excluded from coverage, and they
are never mocked and reported as hardware verification. The resulting 14
uncovered engine production statements are counted against the coverage
figure rather than hidden from it.

## Evidence commands

```bash
uv run pytest -q
# 6083 passed, 29 skipped in 8.09s   (6112 collected)

uv run pytest -v -rs
# every skip with its reason; 29 skips, all accounted for in TEST_REPORT.md

uv run pytest --cov=custom_lllm_infereence_engine --cov-branch --cov-report=term-missing
# whole package: 19,084 statements, 2,342 missed, 2,662 branches, 75 partial, 87% combined

uv run coverage report --omit='*/test_*.py'
# production only: 9,240 statements, 2,258 missed, 2,260 branches, 29 partial, 76% combined
# the package figure is held down by two things outside this work:
#   learning_lab/**                      2,999 statements, 2,104 missed (stopped task)
#   engine/tokenizer/tokenizer.py          140 statements,   140 missed (out of scope,
#                                                                       staged by hand)

uv run coverage report --include='*/engine/*' --omit='*/test_*.py,*/engine/tokenizer/*'
# engine production: 5,845 statements, 6 missed, 1,496 branches, 8 partial, 99% combined
#                    all 6 missed statements are CUDA-gated

uv run coverage report --include='*/engine/evaluation/*'
# Q10.11 + Q10.12 modules: 1,886 statements, 0 missed; 548 branches, 0 partial; 100%

RUN_MODEL_TESTS=1 uv run pytest -q -k "loader_integration or RealModel"
# 21 passed (real Qwen/Qwen2.5-0.5B): 13 loader, 8 evaluation

uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_quantization
# 96 tests, 93 successful, 3 skipped (FP64 on MPS), 0 failed
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_granularity
# 288 tests, 288 successful, 0 skipped, 0 failed
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_outliers --profile standard
# 100 tests, 100 successful, 0 skipped, 0 failed
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_model_weights --profile smoke
# 42 tests, 42 successful, 0 skipped, 0 failed
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_model_weights --profile standard
# 420 tests, 420 successful, 0 skipped, 0 failed
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_fp8_backends --profile standard
# 16 tests, 13 successful, 3 skipped (native backend on MPS), 0 failed
```

### CUDA verification, for when hardware is available

Nothing below has been run. The 14 uncovered engine production statements are
all reached by these commands on a machine with a CUDA device; they are
listed individually in TEST_REPORT.md.

```bash
# 1. Confirm the device is visible to this build.
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 2. The suite. The device-parametrized tests pick CUDA up automatically:
#    every test module builds its DEVICES list with
#    `if torch.cuda.is_available(): DEVICES.append(torch.device("cuda"))`.
uv run pytest -q
uv run pytest -q -rs            # the two CUDA-only skips should disappear
uv run pytest --cov=custom_lllm_infereence_engine --cov-branch --cov-report=term-missing
uv run coverage report --omit='*/test_*.py'

# 3. The statements that only CUDA reaches, by module:
#    performance_toolkit/instrumentation/memory.py  (8 statements)
uv run pytest -q src/custom_lllm_infereence_engine/performance_toolkit/instrumentation/test_memory.py
#      -> exercises the CUDA snapshot, reset_peak_memory_stats,
#         max_memory_allocated / max_memory_reserved and _profile_measured,
#         and un-skips test_memory.py:141 ("needs CUDA peak counters")

#    engine/model/loader.py:161  (torch.cuda.current_device index fallback)
uv run pytest -q src/custom_lllm_infereence_engine/engine/model/test_loader.py
#      -> load() with device=torch.device("cuda") and no index

#    the four benchmark drivers' CUDA lines
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_quantization
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_granularity
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_fp8_backends --device cuda
#      -> torch.cuda.empty_cache, torch.cuda.get_device_name, the CUDA
#         device append; the report's environment block gains cuda_device_name

# 4. What to check in the results, beyond "it passed":
#    - describe_support(precision, cuda) for every precision: FP8 is expected
#      to reach `computation` on sm_89+ and `conversion` below it.
#    - PrecisionManager.supports_computation(cuda, INT8/INT16/INT32).
#    - peak_is_measured is True on every CUDA memory profile, and
#      estimated_temporary_bytes is offered (it is withheld only on CPU).
#    - FP8 native vs software bytes: benchmark_fp8_backends --device cuda
#      must report matches_cpu_native_bytes True on every row.
#    - native_acceleration stays None. A CUDA device does not make it
#      answerable; PyTorch still exposes no way to ask.
```

## Status legend

`VERIFIED COMPLETE` · `IMPLEMENTED BUT UNVERIFIED` · `PARTIALLY IMPLEMENTED` ·
`NOT IMPLEMENTED` · `BLOCKED` · `DEFERRED`

A topic is only `VERIFIED COMPLETE` where the evidence above covers it.

## Summary

Counted by table row below; each row is one tracked item. The rule, stated so
the counts can be checked against the tables mechanically: every row of the
**topic** tables — Phase 1, Q1–Q8, Q9, Q10.1–Q10.6, Q10.7–Q10.10,
Q10.11–Q10.12 and the out-of-scope table — counts once, by its **Status**
column where it has one and by its **Implementation** column otherwise. The
*This sprint's tasks* table is listed separately below and is not counted
here: its rows are tasks, not curriculum topics.

| Status | Items |
| --- | --- |
| VERIFIED COMPLETE | 68 |
| VERIFIED T1–T4 | 1 (1.2.5, T5–T15 pending) |
| NOT IMPLEMENTED | 2 (1.2.6–1.2.7, out of scope) |
| DEFERRED | 11 (1.2.8 plus the ten out-of-scope topics) |
| PARTIALLY IMPLEMENTED | 0 |
| BLOCKED | 0 |
| **Total tracked** | **82** |

Two corrections to this section, both of which it had wrong before:

* It reported 43 VERIFIED COMPLETE against 59 tracked rows. Under the rule it
  states, the tables hold 68 and 82. The earlier revision had corrected an
  even older figure of 22 and was still not a row count.
* Q11 was counted as PARTIALLY IMPLEMENTED. Its row is in the out-of-scope
  table, whose Status column reads DEFERRED, so under the stated rule it
  counts as DEFERRED. Its Implementation column still reads
  `PARTIALLY IMPLEMENTED`, which is what is true of the code: the loader
  applies a policy and reports it but stores no compressed weights.

CUDA is `PENDING` on every row and is never `VERIFIED`. It is the only
hardware column in that state.

## This sprint's tasks

| Task | Status | Evidence |
| --- | --- | --- |
| 1. Repository cleanup | **VERIFIED COMPLETE** | `engine/model/memory.py` and `disaggregatoin/` deleted; both were 0 bytes; no source, test, config or export referenced either; `memory_estimator.py` and `disaggregated/` preserved |
| 2. Lossless-format test parametrization | **VERIFIED COMPLETE** | `analysis/test_analyzer.py`: 2 passing + 14 skipped → 7 passing + 0 skipped, plus a new test asserting the excluded narrowing pair is lossy |
| 3. Software FP8 codecs | **VERIFIED COMPLETE** | `engine/quantization/fp8/` (6 modules); 415 tests; bytes identical to native across all 256 codes, every representable value and every midpoint, on CPU and MPS; 39 of 39 MPS skips recovered |
| 4. Precision Manager support policy | **VERIFIED COMPLETE** | `engine/model/precision.py`: 6 explicit capability queries; INT16/INT32 refused for execution while storage, conversion and computation still report True |
| 5. RoPE configuration validation | **VERIFIED COMPLETE** | `engine/model/config.py`: `ValueError` for every invalid type and value; 37 tests in the rope_theta class |
| 6. CUDA verification | **BLOCKED** | No CUDA hardware on this machine. 14 engine production statements uncovered, listed in TEST_REPORT.md; verification commands above. Nothing mocked, nothing excluded from coverage to improve the figure. |
| 7. Documentation corrections | **VERIFIED COMPLETE** | All four reports revised; the nine specific claims are corrected in KNOWN_LIMITATIONS.md and BENCHMARK_REPORT.md |
| 8. Full verification | **VERIFIED COMPLETE** | All commands above executed; 6083 passed, 0 failed, 29 skipped; every benchmark 0 failed |
| 9. Persistent tracking | **VERIFIED COMPLETE** | This file, TEST_REPORT.md, BENCHMARK_REPORT.md, KNOWN_LIMITATIONS.md |

---

## Phase 1 — Engine foundations

| ID | Topic | Theory | Implementation | Unit | Integration | Benchmark | CPU | MPS | CUDA | Coverage | Source | Tests | Remaining |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.1 | Request lifecycle and state | Complete | VERIFIED COMPLETE | 181 passed | n/a | n/a | VERIFIED | n/a | n/a | 100% / 100% br | `engine/runtime/request.py` | `engine/runtime/test_request.py` | No scheduler consumes it yet (Phase 3) |
| 1.2.1 | Device Manager | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% / 100% br | `engine/model/device.py` | `engine/model/test_device.py` | — |
| 1.2.2 | Precision Manager | Complete | VERIFIED COMPLETE | 450 passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% / 100% br | `engine/model/precision.py`, `engine/quantization/capabilities.py` | `engine/model/test_precision.py`, `engine/quantization/test_capabilities.py` | Storage, conversion, computation, model execution, quantized execution and native acceleration are now six separate queries; INT16/INT32 refused for execution, still reported storable and computable; native acceleration is not answerable from PyTorch and returns None |
| 1.2.3 | Model Configuration | Complete | VERIFIED COMPLETE | 221 passed | passed | n/a | VERIFIED | n/a | n/a | 100% / 100% br | `engine/model/config.py` | `engine/model/test_config.py` | `rope_theta` now raises `ValueError` for every invalid type and value, bool included; `None` stays legal because the HuggingFace key is optional, and `rope_theta_value` raises for a caller that needs a number |
| 1.2.4 | Model Loader | Complete | VERIFIED COMPLETE | 43 passed | 13 passed on real Qwen2.5-0.5B | VERIFIED | VERIFIED | VERIFIED | PENDING | 97% / 93% br | `engine/model/loader.py` | `engine/model/test_loader.py`, `test_loader_integration.py` | One CUDA-only line (`current_device` index fallback) |
| 1.2.5 | Tokenizer Manager | T1–T4 complete | VERIFIED T1–T4 | 86 passed | 1 passed on cached Qwen2.5-0.5B | n/a | VERIFIED | n/a | n/a | 100% statements / 100% branches | `engine/tokenizer/` | `tests/unit/tokenizer/`, `tests/integration/tokenizer/` | T5–T15 pending |
| 1.2.6 | Memory Estimator | Pending | NOT IMPLEMENTED | missing | missing | n/a | PENDING | PENDING | PENDING | n/a (empty) | `engine/model/memory_estimator.py` (stub) | — | Out of scope |
| 1.2.7 | Model Warmup | Pending | NOT IMPLEMENTED | missing | missing | n/a | PENDING | PENDING | PENDING | n/a (empty) | `engine/model/warmup.py` (empty) | — | Out of scope |
| 1.2.8 | Final integration testing | Pending | DEFERRED | — | — | — | PENDING | PENDING | PENDING | — | — | — | Needs 1.2.5–1.2.7 |

---

## Q1–Q8 — Quantization algorithms

Shared template layer; sixteen formats; capability-gated per backend.

| ID | Topic | Theory | Implementation | Unit | Integration | Benchmark | CPU | MPS | CUDA | Coverage | Source | Tests | Remaining |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q1 | INT8 symmetric | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `quantizers/int8.py` + `common.py` | `quantizers/test_quantizers.py`, `test_common.py` | — |
| Q2 | UINT8 asymmetric | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `quantizers/uint8.py` | as above | — |
| Q3 | INT4 / UINT4 packed | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `quantizers/int4.py`, `uint4.py` | as above | — |
| Q4 | FP8 E4M3 | Complete | VERIFIED COMPLETE | 415 passed | passed | VERIFIED | VERIFIED (native) | VERIFIED (native, conversion only) | PENDING | 100% | `quantizers/fp8.py`, `fp8/` | `fp8/test_format.py`, `fp8/test_codec.py`, `quantizers/test_quantizers.py` | MPS converts natively but cannot compute in it |
| Q5 | FP8 E5M2 | Complete | VERIFIED COMPLETE | 415 passed | passed | VERIFIED | VERIFIED (native) | **VERIFIED (software)** | PENDING | 100% | `quantizers/fp8.py`, `fp8/` | as above | MPS has no kernel; the codec converts it, byte-identical to the CPU kernel. No FP8 arithmetic on either device |
| Q6 | FP8 FNUZ variants | Complete | VERIFIED COMPLETE | 415 passed | passed | VERIFIED | VERIFIED (native) | **VERIFIED (software)** | PENDING | 100% | `quantizers/fp8.py`, `fp8/` | as above | as Q5. Unsigned zero and the single NaN at 0x80 are implemented and asserted against the native kernel |
| — | FP8 format specifications | Complete | VERIFIED COMPLETE | 87 passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `fp8/format.py`, `fp8/storage.py` | `fp8/test_format.py` | All 256 codes of each of the four formats checked against torch's own meanings: 1,024 comparisons, derived from the bit layout rather than tabulated |
| — | FP8 conversion backends | Complete | VERIFIED COMPLETE | 328 passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% / 99% br | `fp8/native.py`, `fp8/software.py`, `fp8/codec.py` | `fp8/test_codec.py` | A float64 source is rounded twice, deliberately, to match the native kernel; the software encoder's peak memory is ~34x its payload on MPS |
| Q7 | FP4 E2M1 | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `quantizers/fp4.py` | as above | Software-emulated; torch exposes the dtype with no conversion kernel anywhere |
| Q8 | NF4 | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `quantizers/nf4.py` | as above | — |
| — | FP64/32/16/BF16 passthrough | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED (not FP64) | PENDING | 100% | `quantizers/fp{64,32,16}.py`, `bf16.py` | as above | MPS cannot hold float64 |
| — | INT16 / INT32 | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `quantizers/int16.py`, `int32.py` | as above | INT32 rounds in float32 on MPS (no float64 there) |
| — | `QuantizedTensor` | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `quantizers/tensor.py` | `quantizers/test_tensor.py` | — |
| — | Registry | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `registry.py` | `test_registry.py` | — |

---

## Q9 — Quantization granularity

| ID | Topic | Theory | Implementation | Unit | Integration | Benchmark | CPU | MPS | CUDA | Coverage | Source | Tests | Remaining |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q9.1 | Granularity fundamentals | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `config.py`, `granularity.py` | `test_granularity.py` | — |
| Q9.2 | Per-tensor | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `granularity.py` | `test_granularity.py` | — |
| Q9.3 | Per-channel | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `granularity.py` | `test_granularity.py` | — |
| Q9.4 | Group-wise | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `granularity.py` | `test_granularity.py` | — |
| Q9.5 | Group-size configuration | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `config.py` | `test_granularity.py` | 32/64/128/256 plus arbitrary positive sizes |
| Q9.6 | Scaling and broadcasting | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `scaling.py` | `test_scaling.py` | Asymmetric padding mask is redundant under the zero-inclusive policy |
| Q9.7 | Padding and scale precision | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `granularity.py`, `scaling.py` | `test_granularity.py`, `test_scaling.py` | — |
| Q9.8 | Quantizer integration | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `granular.py`, `registry.py` | `test_granular.py` | Direct-conversion floats reject a granularity explicitly |
| Q9.9 | Comprehensive testing | Complete | VERIFIED COMPLETE | 3982 in quantization | passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | — | `test_granular.py`, `test_granularity.py`, `test_scaling.py` | — |
| Q9.10 | Granularity benchmarking | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 99% | `benchmarks/benchmark_granularity.py` | `benchmarks/test_benchmark_granularity.py` | One CUDA-only line |

---

## Q10.1–Q10.6 — Error and memory analysis

| ID | Topic | Theory | Implementation | Unit | Integration | Benchmark | CPU | MPS | CUDA | Coverage | Source | Tests | Remaining |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q10.1 | Mean absolute error | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `analysis/error_metrics.py` | `analysis/test_error_metrics.py` | — |
| Q10.2 | Maximum absolute error | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | as above | as above | — |
| Q10.3 | MSE / RMSE | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | as above | as above | float64 unavailable on MPS; analysis there runs in float32 |
| Q10.4 | Relative L2 error | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | as above | as above | — |
| Q10.5 | Cosine similarity | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | as above | as above | Reported as `None` when undefined, not 0.0 |
| Q10.6 | Memory and compression | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `analysis/memory_metrics.py`, `analysis/analyzer.py`, `report.py` | `analysis/test_memory_metrics.py`, `test_analyzer.py` | Measures tensor payload and metadata, not process or allocator memory |

---

## Q10.7–Q10.10 — Performance and real model benchmarking

| ID | Topic | Theory | Implementation | Unit | Integration | Benchmark | CPU | MPS | CUDA | Coverage | Source | Tests | Remaining |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q10.7 | Latency profiling | Complete | VERIFIED COMPLETE | 48 passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `performance_toolkit/instrumentation/latency.py` | `.../test_latency.py` | Nearest-rank percentiles cannot separate P95 from P99 at 10 iterations |
| Q10.8 | Outlier sensitivity | Complete | VERIFIED COMPLETE | 49 passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `benchmarks/outlier_workloads.py`, `benchmark_outliers.py` | `benchmarks/test_outlier_workloads.py`, `test_benchmark_drivers.py` | Synthetic distributions only |
| Q10.9 | Peak runtime memory | Complete | VERIFIED COMPLETE | 42 passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 94% | `performance_toolkit/instrumentation/memory.py` | `.../test_memory.py` | Every peak measured on this machine is a **sampled lower bound** (`peak_is_measured` False); exact allocator high-water marks exist only on CUDA, whose counter paths are the 8 uncovered statements. Isolated-process CPU benchmarking not implemented |
| Q10.9 | Chunked quantization | Complete | VERIFIED COMPLETE | 85 passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `quantization/chunked.py` | `quantization/test_chunked.py` | Per-tensor is rejected rather than silently re-scoped. That is an implementation limitation, not a mathematical one: a two-pass global-absmax implementation would chunk it exactly, and is not built |
| Q10.10 | Real model weights | Complete | VERIFIED COMPLETE | 61 + 32 passed | 13 passed on real model | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `benchmarks/model_weights.py`, `benchmark_model_weights.py` | `benchmarks/test_model_weights.py`, `test_benchmark_drivers.py` | Real-model run is opt-in |
| — | Execution profiles | Complete | VERIFIED COMPLETE | 45 passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 100% | `benchmarks/profiles.py` | `benchmarks/test_profiles_and_reporting.py` | Exhaustive profile is documented, not auto-run |
| — | JSON / CSV / console reports | Complete | VERIFIED COMPLETE | passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 98% | `benchmarks/reporting.py` | as above | One CUDA-only line |
| — | FP8 native-vs-software benchmark | Complete | VERIFIED COMPLETE | 17 passed | passed | VERIFIED | VERIFIED | VERIFIED | PENDING | 98% | `benchmarks/benchmark_fp8_backends.py` | `benchmarks/test_benchmark_drivers.py` | Conversion latency, memory and error per backend. A row whose bytes differ from the native CPU conversion is reported FAILED, not fast. One CUDA-only line |

---

## Q10.11–Q10.12 — Model-level quantization quality

Added 2026-11-30. Both topics are implemented as a shared evaluation
package, `engine/evaluation/`, because they need the same primitives: a
stable log-softmax, a mask/position plan, and streaming accumulation over
positions.

```mermaid
flowchart TD
    subgraph inputs[Inputs]
        R[Reference logits]
        C[Candidate logits]
        T[Input ids + attention mask]
    end

    subgraph shared[engine/evaluation — shared primitives]
        D[distributions.py<br/>stable log-softmax, log-sum-exp,<br/>log-midpoint, dtype policy]
        P[positions.py<br/>mask validation, last-valid index,<br/>chunk slices]
    end

    subgraph q1011[Q10.11 logits divergence]
        LD[logits_divergence.py<br/>MAE / RMSE / rel-L2 / cosine<br/>forward+reverse KL, JSD<br/>top-1 agreement, top-K overlap]
        ACC1[LogitsDivergenceAccumulator<br/>sums, not ratios]
    end

    subgraph q1012[Q10.12 perplexity]
        PX[perplexity.py<br/>causal alignment, NLL,<br/>cross-entropy, comparison]
        W[windows.py<br/>sliding windows,<br/>duplicate/missing verification]
        ACC2[PerplexityAccumulator<br/>total NLL + token count]
    end

    subgraph reuse[Reused from the existing engine]
        EM[analysis.ErrorMetrics<br/>Q10.1–Q10.5 semantics]
        PM[model.PrecisionManager<br/>float64 capability probe]
        LP[instrumentation.percentile<br/>nearest-rank]
    end

    R --> LD
    C --> LD
    T --> PX
    R --> PX
    D --> LD
    D --> PX
    P --> LD
    P --> PX
    LD --> ACC1
    PX --> ACC2
    W --> PX
    EM -. reference for global metrics .-> LD
    PM --> D
    LP --> LD
    LP --> PX
```

### Coverage completion pass (2026-11-30)

All nine `engine/evaluation/` modules now stand at **100% statement and 100%
branch** coverage, and both benchmark CLIs at 100%. Reaching that took 300
new tests in four files, and turned up four things worth recording:

| Finding | Where | Disposition |
| --- | --- | --- |
| A `revision` parameter added to `ModelLoader.load` broke 24 existing tests, whose stubs took `model_id` only | `engine/model/loader.py`, `test_loader.py`, `test_config.py` | Fixed. Three new tests assert one revision reaches both the configuration read and the weight read; a pinned run must not pair one commit's config with another's tensors |
| An unreachable loop guard in `plan_document`, commented as protection against spinning on the final partial window | `evaluation/windows.py` | **Removed.** A sweep over every (length, context, stride) never triggered it, and it reduces algebraically to `stride <= 0`, which validation already rejects. Termination now stated in a comment |
| `vocabulary = None` followed by an always-true `if vocabulary is None` after a loop that never assigned it | `evaluation/model_evaluation.py` | **Removed.** The variable and the test are gone; the vocabulary is read directly |
| `evaluate_corpus_windowed` imported `windows` inside the function body, and `evaluate_windowed` imported it again | `evaluation/model_evaluation.py` | Hoisted to a module-level import; there is no circular dependency to avoid |

Two guards cannot be reached by any legitimate input and are tested by
deliberate fault injection, labelled as such in the tests: the
restoration-verification failure in `reconstructed_weights`, and the
per-case exception handler in `evaluate_matrix`. Both protect against a
silent failure that would make the next format's reference the previous
format's candidate.

One statement in `engine/evaluation/` remains at 0 coverage nowhere: the only
uncovered line in the whole quality stack is
`found.append(torch.device("cuda"))` in `benchmarks/model_quality.py`, which
no machine without a CUDA device can execute.

### Optional standard corpus (2026-11-30)

`evaluation/standard_corpus.py` was added so a perplexity can be quoted
against a corpus someone else can obtain. It is not used by any default run:

* `allow_download` defaults to False and the request is **refused** without
  it, so no benchmark and no test reaches the network as a side effect.
* Nothing is substituted. An absent `datasets` library, an unreadable split,
  a missing revision or a missing text column all raise. The local corpus is
  never used in place of a requested one, because a perplexity attributed to
  WikiText-2 that was measured on eighteen hand-written paragraphs is worse
  than no perplexity.
* The boundary rule is reported, not assumed. WikiText's raw test split is a
  stream of lines, so `RECORD`, `BLANK_LINE`, `HEADING` and `STREAM` each
  produce a different set of scored tokens — and a different digest, which is
  what makes two numbers comparable or not.

**No dataset was downloaded and no published-corpus perplexity is claimed
anywhere in these documents.**

### The finding worth recording

On Qwen2.5-0.5B, **per-tensor INT4 destroys the model**: top-1 agreement
with the reference is 0.0000, cosine similarity is −0.19, Jensen-Shannon
divergence is 0.6899 against its maximum of ln 2 = 0.6931, and perplexity
rises from 5.99 to 114 million. Group-64 INT4 — half a bit per weight more
— keeps 85.8% top-1 agreement and 7.67 perplexity.

Weight-level error does not predict that cliff. Per-tensor INT4's weight
reconstruction error is large but not qualitatively different from
group-64's; the model-level collapse is. This is the concrete case for
measuring quality at the model's output rather than at its weights, which
is what Q10.11 and Q10.12 exist to do.

Two results that contradict the obvious expectation, both recorded with
their sign rather than smoothed away: INT8 group-64 *improved* perplexity by
0.65%, and FP8 per-tensor beat FP8 group-64.

### Why each layer of evidence is insufficient on its own

**Weight reconstruction error does not establish model quality.** A logit is
a sum over thousands of weights, so weight errors can accumulate rather than
cancel, and a format with a small mean weight error can still reorder the top
tokens. The converse also happens: a visibly worse weight error can leave the
output ranking untouched because the errors were orthogonal to the directions
the model uses. Q10.1–Q10.6 measure the weights; they cannot tell you what
came out of the model.

**Logits divergence does not establish target prediction accuracy.** Q10.11
asks whether the candidate agrees with the *reference*, not whether either
agrees with the text. Two models can diverge most at positions where both are
wrong, and agree closely while both predict the real next token slightly
worse. That is what Q10.12 measures.

**Perplexity does not establish instruction-following, reasoning or coding
correctness.** It is the geometric mean of the probability assigned to the
actual next token over a corpus, which is a fluency measure. A model can
improve its perplexity and get worse at a task.

**Perplexities from different tokenizers or protocols are not comparable.**
The number depends on the tokenization, the context length, the stride, the
document boundary policy and which positions were scored. A corpus
fingerprint and the full window plan are therefore reported with every
figure.

**Reconstructed-weight execution is not native quantized inference.** The
candidate runs dequantized weights in a floating-point dtype. No backend here
computes in a quantized format, so no latency from this path is evidence of
quantized acceleration.

| ID | Topic | Implementation | Unit | Integration | CPU | MPS | CUDA | Coverage | Source | Tests | Remaining |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q10.11.1 | Logits MAE | VERIFIED COMPLETE | passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | `evaluation/logits_divergence.py` | `tests/evaluation/test_logits_divergence.py` | — |
| Q10.11.2 | Logits RMSE | VERIFIED COMPLETE | passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | as above | as above | Global RMSE accumulates squared sums; asserted not to be a mean of per-position RMSEs |
| Q10.11.3 | Logits relative L2 | VERIFIED COMPLETE | passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | as above | as above | Preserves Q10.4's zero/infinite conventions, asserted against `ErrorMetrics` |
| Q10.11.4 | Logits cosine similarity | VERIFIED COMPLETE | passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | as above | as above | Undefined reported as None and counted, never as 0 or 1 |
| Q10.11.5 | Stable softmax / log-softmax | VERIFIED COMPLETE | 54 passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | `evaluation/distributions.py` | `tests/evaluation/test_distributions.py` | float64 refused on MPS rather than downgraded |
| Q10.11.6 | KL divergence | VERIFIED COMPLETE | passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | `evaluation/logits_divergence.py` | `tests/evaluation/test_logits_divergence.py` | Roundoff clamped only within tolerance, and counted |
| Q10.11.7 | Jensen-Shannon divergence | VERIFIED COMPLETE | passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | as above | as above | Midpoint in log space; ln 2 bound asserted |
| Q10.11.8 | Top-1 agreement | VERIFIED COMPLETE | passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | as above | as above | Ties resolved by stable sort, lower id first, identical on CPU and MPS |
| Q10.11.9 | Top-K overlap | VERIFIED COMPLETE | passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | as above | as above | Row-wise searchsorted; no K² allocation; overlap@1 asserted equal to top-1 |
| Q10.11 | Unified analyzer | VERIFIED COMPLETE | 87 passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | as above | as above | Chunk-size invariance asserted across 7 chunk sizes |
| Q10.11.10 | Real model logits evaluation | VERIFIED COMPLETE | 89 passed | 8 passed on real Qwen2.5-0.5B | VERIFIED | VERIFIED | PENDING | 100% | `evaluation/model_evaluation.py`, `benchmarks/model_quality.py`, `benchmarks/benchmark_logits_divergence.py` | `tests/evaluation/test_model_evaluation.py` | Weights restored bit-exactly and tying preserved, checked per case |
| Q10.12.1 | Next-token alignment | VERIFIED COMPLETE | passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | `evaluation/perplexity.py` | `tests/evaluation/test_perplexity.py` | Double shifting refused by an explicit enum |
| Q10.12.2 | Negative log-likelihood | VERIFIED COMPLETE | passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | as above | as above | `logsumexp - target`; no probability tensor formed |
| Q10.12.3 | Cross-entropy | VERIFIED COMPLETE | passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | as above | as above | Three forms asserted equal to 1e-12; no one-hot tensor |
| Q10.12.4 | Perplexity | VERIFIED COMPLETE | passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | as above | as above | Overflow reported as infinite with the mean NLL preserved |
| Q10.12.5 | Interpretation and diagnostics | VERIFIED COMPLETE | passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | as above | as above | Geometric and arithmetic mean probability kept distinct; ranking opt-in |
| Q10.12.6 | Quantization quality comparison | VERIFIED COMPLETE | passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | as above | as above | Ratio from `exp(ΔNLL)`, relative change from `expm1`; improvement not assumed away |
| Q10.12.7 | Causal shifting and masking | VERIFIED COMPLETE | passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | as above | as above | Validity is the intersection of the mask shifted both ways |
| Q10.12.8 | Numerical stability | VERIFIED COMPLETE | passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | `evaluation/distributions.py` | `tests/evaluation/test_distributions.py` | 16-bit promoted, float64 preserved or refused |
| Q10.12.9 | Streaming aggregation | VERIFIED COMPLETE | passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | `evaluation/perplexity.py` | `tests/evaluation/test_perplexity.py` | Macro-average document perplexity named separately from corpus perplexity |
| Q10.12.10 | Sliding-window perplexity | VERIFIED COMPLETE | 56 passed | wired to a model and run | VERIFIED | VERIFIED | PENDING | 100% | `evaluation/windows.py`, `evaluation/model_evaluation.py` | `tests/evaluation/test_windows.py`, `test_model_evaluation.py` | Every overlapping stride reproduces the whole-context perplexity exactly; non-overlapping reports its boundary losses |
| Q10.12.11 | Real-model perplexity | VERIFIED COMPLETE | 89 passed | 8 passed on real Qwen2.5-0.5B | VERIFIED | VERIFIED | PENDING | 100% | `evaluation/model_evaluation.py`, `benchmarks/benchmark_perplexity.py` | `tests/evaluation/test_model_evaluation.py` | Reference perplexity identical across formats, proving restoration |
| — | Evaluation corpus | VERIFIED COMPLETE | 52 passed | n/a | VERIFIED | VERIFIED | PENDING | 100% | `evaluation/corpus.py` | `tests/evaluation/test_reporting_and_edges.py`, `test_validation_guards.py` | 18 documents, 10 categories, versioned and fingerprinted; JSONL and plain-text loaders for a caller's own corpus. No standard corpus is bundled or downloaded |
| — | Optional standard corpus | VERIFIED COMPLETE | 86 passed | not run: no dataset downloaded | VERIFIED | VERIFIED | PENDING | 100% | `evaluation/standard_corpus.py` | `tests/evaluation/test_standard_corpus.py` | WikiText-2 / WikiText-103 behind `allow_download=True`, four boundary rules, no substitution on failure, digest and `datasets` fingerprint recorded. Tested through an injected reader and a stub `datasets` module, so the suite never reaches the network |
| — | Benchmark drivers | VERIFIED COMPLETE | 123 passed | ran on CPU and MPS | VERIFIED | VERIFIED | PENDING | 100% / 100% / 99% | `benchmarks/benchmark_logits_divergence.py`, `benchmarks/benchmark_perplexity.py`, `benchmarks/model_quality.py` | `benchmarks/test_benchmark_quality_drivers.py`, `benchmarks/test_model_quality.py` | smoke / standard / exhaustive; JSON, CSV and console; explicit skip reasons; no silent CPU fallback. `model_quality.py`'s one uncovered statement is its CUDA device-discovery line |

---

## Out of scope this sprint — tracked, not implemented

| ID | Topic | Theory | Implementation | Status | Remaining |
| --- | --- | --- | --- | --- | --- |
| Q10.13 | End-to-end inference benchmarking | Pending | NOT IMPLEMENTED | DEFERRED | Needs prefill and decode |
| Q11 | Quantized model loader integration | Partial | PARTIALLY IMPLEMENTED | DEFERRED | The loader applies a policy and reports it but **stores no compressed weights**; needs persistent packed storage and a matmul that consumes it. `PrecisionManager.supports_quantized_model_execution` returns False for every precision and device by construction, so this is reported rather than inferred |
| Q12 | KV-cache quantization | Pending | NOT IMPLEMENTED | DEFERRED | Phase 2 |
| 1.3 | Forward pass and autoregressive execution | Pending | NOT IMPLEMENTED | DEFERRED | `engine/executor/` stubs exist |
| 1.4 | Sampling engine | Pending | NOT IMPLEMENTED | DEFERRED | `engine/sampling/` stubs exist |
| 2 | KV-cache management and paged attention | Pending | NOT IMPLEMENTED | DEFERRED | `engine/memory/` stubs exist |
| 3 | Continuous batching and scheduling | Pending | NOT IMPLEMENTED | DEFERRED | `engine/scheduler/` stubs exist |
| 4 | Distributed inference | Pending | NOT IMPLEMENTED | DEFERRED | `distributed/` stubs exist |
| 5 | Disaggregated prefill/decode | Pending | NOT IMPLEMENTED | DEFERRED | `disaggregated/` stubs exist |
| 6 | Production reliability and operations | Pending | NOT IMPLEMENTED | DEFERRED | `reliability/`, `observability/` stubs exist |

The stub packages contain only module docstrings and `__init__.py` files. They
report 100% coverage because they hold zero statements, which is not evidence
of implementation.

Two previously tracked dead items are gone: `engine/model/memory.py` (empty,
superseded by `memory_estimator.py`) and the misspelled `disaggregatoin/`
package were deleted this sprint. Neither was referenced by any source file,
test, configuration entry or package export, so there is no internal
compatibility implication. An external importer of
`custom_lllm_infereence_engine.engine.model.memory` or
`custom_lllm_infereence_engine.disaggregatoin` would now get an
`ImportError` — both were empty modules exporting nothing, so such an import
could only ever have succeeded vacuously.

## Phase 1.2.5 — Tokenizer Manager

| Task | Status | Module | Responsibility |
| --- | --- | --- | --- |
| T1 | Verified complete | `tokenizer_manager.py` | Load one Hugging Face backend and publish validated metadata. |
| T2 | Verified complete | `tokenizer_config.py` | Validate immutable loading and encoding options and context budgets. |
| T3 | Verified complete | `vocabulary.py` | Snapshot vocabulary metadata, perform exact lookup, and validate model embedding compatibility. |
| T4 | Verified complete | `special_tokens.py` | Discover special tokens and resolve generation EOS and padding. |
| T5–T15 | Undefined — not reconciled | `engine/tokenizer/generation.py` | No definitions exist in the repo. The generation-facing path (encode, masks, truncation, padding, batch and budget validation, incremental decode) is implemented and tested; see `docs/claude-prompts/checkpoints/phase-01-core-inference.md`. |

Import public types from `custom_lllm_infereence_engine.engine.tokenizer`.
`TokenizerManager` exposes `config`, `tokenizer_type`, `is_fast`,
`vocabulary_info`, `special_token_info`, and `valid_token_ids`. Use
`token_to_id`, `id_to_token`, `is_valid_token_id`, `validate_token_id`,
`validate_model_vocabulary`, `is_special_token`, `is_eos_token`, and
`validate_padding_available` for validation and lookup.

- The manager prefers fast tokenizers and disables remote code by default.
  It preserves pretrained padding and truncation sides unless overridden.
  Set `local_files_only=True` for offline initialization.
- `EncodingConfig` defaults to special tokens and attention masks enabled,
  with padding and truncation disabled. Maximum-length padding and enabled
  truncation require an explicit positive limit. `ContextBudget` enforces
  the minimum supplied model, engine, and meaningful tokenizer limits.
  Pass `ModelConfig.max_position_embeddings` and
  `SamplingParams.max_new_tokens` from their existing owners. Hugging Face's
  large tokenizer sentinel is ignored.
- Pass `ModelConfig.vocab_size` as the embedding dimension when available.
  Compatibility depends on the maximum assigned ID. It is unverified in
  the initial snapshot when the dimension is absent. A later
  `validate_model_vocabulary` call validates the supplied dimension.
  The optional output dimension is checked against special-token IDs.
- EOS precedence is engine, generation config, model config, and tokenizer.
  Metadata retains source definitions, differences, and the selected source.
  An empty EOS collection explicitly disables termination by EOS. An absent
  source lets resolution continue to the next source.
- `REQUIRE_EXISTING` allows startup without PAD and requires effective PAD
  before a padded operation. `USE_EOS_AS_PAD` keeps existing PAD or reuses
  the tokenizer EOS. If multiple candidates exist, set `pad_eos_token_id`
  to select a tokenizer or resolved EOS. `DISABLED` keeps pretrained PAD
  metadata and makes padding unavailable. PAD may share an ID with EOS.
- The backend accessor is read-only by contract. Modifying backend settings
  or vocabulary can invalidate cached metadata.
