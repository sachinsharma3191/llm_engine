# Test Report

**Last execution:** 2026-11-27 · Python 3.13.16 · PyTorch 2.15.0 ·
macOS arm64 · CPU + MPS available, **no CUDA**

## Commands

```bash
uv run pytest -q
uv run pytest -v -rs                                        # every skip, with its reason
uv run pytest --cov=custom_lllm_infereence_engine --cov-branch --cov-report=term-missing
uv run coverage report --omit='*/test_*.py'                 # production only
RUN_MODEL_TESTS=1 uv run pytest -q -k loader_integration    # opt-in, real model
```

## Latest results

| Metric | Value |
| --- | --- |
| Collected | 5096 |
| Passed | **5075** |
| Failed | **0** |
| Skipped | 21 |
| Duration | 6.48 s |

Opt-in real-model suite: **13 passed** against `Qwen/Qwen2.5-0.5B`.

### Coverage, stated as two separate measurements

`--cov-branch` reports statements and branches in one table, and the single
percentage at the bottom is the **combined** figure over both. The two are
listed apart here because they are not the same claim.

| Scope | Statements | Missed | Branches | Partial | Combined |
| --- | --- | --- | --- | --- | --- |
| Whole package (tests included) | 12,829 | 97 | 1,210 | 55 | **99%** |
| Production only (`--omit='*/test_*.py'`) | 3,655 | **13** | 818 | 9 | **99%** |

Production **statement** coverage is 3,642 / 3,655 = **99.6%**. Of the 818
production **branch** points, 9 are only partially exercised. The 99% above is
the combined figure coverage.py prints over both measures; where only one is
meant, these are the figures to quote.

## Change against the previous execution

| Metric | Previous | Latest | Change |
| --- | --- | --- | --- |
| Collected | 4,507 | 5,096 | +589 |
| Passed | 4,433 | 5,075 | +642 |
| Failed | 0 | 0 | — |
| Skipped | 74 | **21** | **−53** |
| Production statements missed | 12 | 13 | +1 (one new CUDA line) |
| Production modules below 100% | 5 | 6 | +1 (the new benchmark's CUDA line) |

### Where the 53 recovered skips went

| Count | Skip | Why it is gone |
| --- | --- | --- |
| 39 | MPS has no kernel for FP8 E5M2, E4M3FNUZ or E5M2FNUZ | The software codec converts them on MPS, so the formats are supported there and the tests run. **Verified recovered, not assumed:** the previous report called 39 "potentially recoverable" and all 39 were recovered. |
| 14 | `test_a_lossless_format_reports_no_error` parametrized over all 16 formats and applied to 2 | Re-parametrized over the (format, source dtype) pairs that are lossless by construction. It now runs 7 cases with no skips, and a new companion test asserts that the excluded `float64 -> FP32` pair really is lossy. |

No skip was removed by deleting a test, weakening an assertion or narrowing a
matrix: the lossless-format test went from 2 executing cases to 7, and the FP8
suite from 0 tests to 415.

## Tests by area

| Area | Tests |
| --- | --- |
| `engine/quantization` (all) | 3,982 |
| ` ├─ quantizers` | 1,151 |
| ` ├─ fp8` (new) | 415 |
| ` ├─ analysis` | 415 |
| ` └─ benchmarks` | 290 |
| `engine/model` | 841 |
| `engine/runtime` | 181 |
| `performance_toolkit` | 92 |

## Coverage by production module

Every production module is at 100% statement and branch coverage except the
six below. **Every uncovered statement in all six is CUDA-gated.**

| Module | Stmts | Miss | Branch | Partial | Combined | Uncovered |
| --- | --- | --- | --- | --- | --- | --- |
| `performance_toolkit/instrumentation/memory.py` | 145 | 8 | 32 | 3 | 94% | CUDA snapshot, `reset_peak_memory_stats`, `max_memory_allocated`, `_profile_measured` |
| `engine/model/loader.py` | 61 | 1 | 14 | 1 | 97% | `torch.cuda.current_device()` index fallback |
| `engine/quantization/benchmarks/benchmark_fp8_backends.py` | 133 | 1 | 36 | 2 | 98% | `devices.append(torch.device("cuda"))` |
| `engine/quantization/benchmarks/reporting.py` | 92 | 1 | 30 | 1 | 98% | `torch.cuda.get_device_name` |
| `engine/quantization/benchmarks/benchmark_quantization.py` | 157 | 1 | 34 | 1 | 99% | `torch.cuda.empty_cache` |
| `engine/quantization/benchmarks/benchmark_granularity.py` | 153 | 1 | 50 | 1 | 99% | `torch.cuda.empty_cache` |

**13 uncovered production statements, every one CUDA-gated.** The 84 other
missed statements are in test files, almost all of the form
`if torch.cuda.is_available(): DEVICES.append(...)`.

Nothing was added to a coverage exclusion list to raise these numbers. The
only `exclude_also` entry in `pyproject.toml` is `if __name__ == "__main__":`,
which was there before this sprint.

## Why the 21 skips

| Count | Reason | Recoverable? |
| --- | --- | --- |
| 13 | Opt-in real-model tests (`RUN_MODEL_TESTS=1`) | By design: they download ~1 GB. Run and passing — see above. |
| 6 | MPS cannot hold `float64` | **No.** Metal has no double precision; this is a hardware/API limit, not a missing kernel. |
| 1 | CUDA peak-memory counters | Needs CUDA hardware. |
| 1 | CPU RSS cannot resolve a tensor this small against the process | Measurement granularity, not a defect. See KNOWN_LIMITATIONS. |

Listed individually:

```
test_devices_and_memory.py:118   [5]  float64 on MPS
test_analyzer.py:517             [1]  float64 on MPS
test_memory.py:141               [1]  needs CUDA peak counters
test_memory.py:163               [1]  RSS cannot resolve a small tensor
test_loader_integration.py       [13] RUN_MODEL_TESTS=1
```

## New in this execution

| Suite | Tests | What it establishes |
| --- | --- | --- |
| `engine/quantization/fp8/test_format.py` | 87 | Each FP8 format's bit layout, derived independently and checked against all 256 of torch's own code meanings — 1,024 code/format comparisons. |
| `engine/quantization/fp8/test_codec.py` | 328 | Software conversion is **byte-identical** to the native kernel over every representable value, every midpoint between neighbours, both sides of every midpoint, subnormal and overflow boundaries, the specials, random tensors, every source dtype, non-contiguous and strided inputs, and all three granularities, on CPU and MPS. |
| `test_benchmark_drivers.py::TestFp8BackendDriver` | 17 | The native-vs-software benchmark, including that an encoder whose bytes differ from native is reported FAILED rather than fast. |
| `test_precision.py` capability classes | 75 | Storage, conversion, computation, model execution, quantized execution and native acceleration answered separately, with each refusal naming its cause. |
| `test_config.py` rope_theta | 37 | Strings, bytes, bools, complex, Decimal, Fraction, containers, NaN, ±inf, zero and negatives all raise `ValueError`. |

A single successful random round trip was **not** treated as evidence of
bit-exactness anywhere: every correctness claim about the software codec is a
`torch.equal` against the native kernel's bytes over an enumerated input set.

## Coverage honesty

The whole-package 99% includes roughly thirty stub modules holding **zero
statements** (`engine/executor/`, `engine/sampling/`, `engine/scheduler/`,
`engine/memory/`, `distributed/`, `disaggregated/`, `performance_toolkit/*`
other than `instrumentation`, `reliability/`, `observability/`, plus
`tokenizer.py`, `warmup.py`, `memory_estimator.py`). They report 100% because
there is nothing in them to execute. They are **not implemented** and are
marked so in the tracker.

`engine/model/memory.py` is no longer in that list: it was empty and has been
deleted, along with the misspelled `disaggregatoin/` package.
