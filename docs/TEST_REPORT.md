# Test Report

**Last execution:** 2026-11-30 · Python 3.13.16 · PyTorch 2.15.0 ·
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
| Collected | 6112 |
| Passed | **6083** |
| Failed | **0** |
| Skipped | 29 |
| Duration | 8.09 s |

Opt-in real-model suite: **21 passed** against `Qwen/Qwen2.5-0.5B`
(13 loader + 8 evaluation).

> **Measurement note.** A Tokenizer Manager is being written in the working
> tree concurrently with this work — `engine/tokenizer/` plus
> `tests/unit/tokenizer/` and `tests/integration/tokenizer/`, 87 tests, all
> passing. It is out of scope for both briefs and is not counted in any
> figure in this document. Every number here was measured with
>
> ```bash
> uv run pytest -q --ignore=tests/unit/tokenizer --ignore=tests/integration/tokenizer
> ```
>
> so the counts stay reproducible while that work continues. Including it,
> the suite currently reads 6,169 passed and 30 skipped.

### Coverage, stated as two separate measurements

`--cov-branch` reports statements and branches in one table, and the single
percentage at the bottom is the **combined** figure over both. The two are
listed apart here because they are not the same claim.

| Scope | Statements | Missed | Branches | Partial | Combined |
| --- | --- | --- | --- | --- | --- |
| Whole package (tests included) | 19,084 | 2,342 | 2,662 | 75 | **87%** |
| Production only (`--omit='*/test_*.py'`) | 9,240 | 2,258 | 2,260 | 29 | **76%** |
| Engine production only | 5,985 | 146 | 1,552 | 8 | **97%** |
| Engine production, less the unimplemented tokenizer | 5,845 | **6** | 1,496 | 8 | **99%** |

The package figures are held down by two things that are not this work:
`learning_lab/` (2,999 statements at 31%, from the stopped Learning Lab task)
and `engine/tokenizer/tokenizer.py` (140 statements at 0%, a module the brief
places out of scope). Excluding only those, engine production code misses
**6 statements out of 5,845** and 8 of 1,496 branch points.

All six missed statements are CUDA-only lines on a machine with no CUDA
device; they are listed under *Hardware-unavailable lines* below.

## Q10.11 / Q10.12 execution (2026-11-30)

```bash
uv run pytest -q
# 6083 passed, 29 skipped in 8.09s   (6112 collected)

uv run pytest -q tests/evaluation
# 637 passed, 8 skipped (the real-model tests, opt-in)

RUN_MODEL_TESTS=1 uv run pytest -q -k "loader_integration or RealModel"
# 21 passed against Qwen/Qwen2.5-0.5B

uv run coverage report --include='*/engine/evaluation/*'
# 1,886 statements, 0 missed; 548 branches, 0 partial; 100% combined
```

| Metric | Before Q10.11/Q10.12 | After | Change |
| --- | --- | --- | --- |
| Collected | 5,341 | 6,112 | +771 |
| Passed | 5,320 | **6,083** | +763 |
| Failed | 0 | **0** | — |
| Skipped | 21 | 29 | +8 (opt-in real-model evaluation) |

The baseline itself needed three fixes first. `tests/learning_lab/` had three
failing tests on arrival, and two were genuine defects in the Learning Lab's
derivation adapter rather than wrong expectations:

* an encode of infinity into a saturating format reported `value: None`
  instead of the 448 it actually produces;
* a float64 input was rounded once where the engine's codec rounds twice
  (narrowing to float32 first), so the derivation disagreed with the
  implementation it claims to explain;
* the third was a test literal asserting `"8192 elements"` against a summary
  that formats the count as `"8,192 elements"`.

A fourth surfaced while fixing those: making the encode verification real
rather than hardcoded exposed that FP4 E2M1 was claiming to encode NaN as
NaN, when E2M1 has no NaN encoding at all. It now says so.

### New module coverage, by measure

| Module | Stmts | Miss | Branch | Partial | Combined |
| --- | --- | --- | --- | --- | --- |
| `evaluation/distributions.py` | 110 | 0 | 40 | 0 | **100%** |
| `evaluation/positions.py` | 117 | 0 | 50 | 0 | **100%** |
| `evaluation/logits_divergence.py` | 463 | 0 | 108 | 0 | **100%** |
| `evaluation/perplexity.py` | 421 | 0 | 138 | 0 | **100%** |
| `evaluation/windows.py` | 160 | 0 | 52 | 0 | **100%** |
| `evaluation/corpus.py` | 122 | 0 | 36 | 0 | **100%** |
| `evaluation/standard_corpus.py` | 168 | 0 | 52 | 0 | **100%** |
| `evaluation/model_evaluation.py` | 325 | 0 | 72 | 0 | **100%** |
| **Total** | **1,886** | **0** | **548** | **0** | **100%** |

Statement coverage is 1,886 / 1,886 and branch coverage 548 / 548. Both are
stated separately because `--cov-branch` prints one combined percentage and
they are not the same claim.

The drivers that run these modules:

| Module | Stmts | Miss | Branch | Partial | Combined |
| --- | --- | --- | --- | --- | --- |
| `benchmarks/benchmark_logits_divergence.py` | 123 | 0 | 36 | 0 | **100%** |
| `benchmarks/benchmark_perplexity.py` | 174 | 0 | 42 | 0 | **100%** |
| `benchmarks/model_quality.py` | 263 | 1 | 104 | 2 | **99%** |

`model_quality.py`'s one missed statement is
`found.append(torch.device("cuda"))` in `devices_for`, with the matching
partial branch on the MPS test beside it. Neither can run here: there is no
CUDA device, and MPS *is* present, so its negative branch cannot be taken.

### Reaching 100%: what the tests had to be

Getting from 95% to 100% was not a matter of adding assertions to existing
tests. It took **300 new tests in four files**, and four of the paths they
reach had to be reached deliberately:

* **The refusals.** Most of the gap was validation that nothing ordinary
  trips: a mask on the wrong device, a non-tensor where a tensor belongs, an
  unsupported accumulation dtype, a filter that matches no case. These are
  tested in `tests/evaluation/test_validation_guards.py`, one test per
  refusal, each asserting the message names the mistake.
* **The undefined results.** An evaluation that scored nothing must report
  *undefined*, not 0.0 — 0.0 is also what a perfect candidate scores. Where
  the public API refuses an empty input outright, the result object is built
  directly, because a future caller can assemble one and its summary must
  not format `None`.
* **Fault injection, twice, labelled as such.** The restoration-failure
  guard in `reconstructed_weights` and the per-case failure handler in
  `evaluate_matrix` cannot be reached by any legitimate input; they are
  reached by making `torch.equal` return False and by making the evaluator
  raise. Both tests say in a comment that this is injection and why the path
  matters.
* **Two unreachable branches, removed rather than papered over.** See
  *Dead code found by the coverage work* below.

### Dead code found by the coverage work

Two branches could not be covered because nothing can reach them. Both were
removed rather than left as permanently-red lines or excluded from the
measurement:

* `windows.plan_document` ended its loop with a second guard,
  `if start + context_length <= scored_up_to: break`, commented as
  protection against spinning on the final partial window. A sweep over
  every `(length, context_length, stride)` with context 2–8 and length 2–29
  never triggered it, and it cannot trigger: `scored_up_to` is at most the
  previous window's `end`, so the test reduces to `stride <= 0`, which
  validation already rejects. Termination comes from the `end >= length`
  break above it, which is now stated in a comment where the guard was.
* `model_evaluation.evaluate_corpus_windowed` initialised `vocabulary = None`
  and then asked `if vocabulary is None` after a loop that never assigned
  it. The test was always true and its alternative unreachable. The variable
  and the test are gone; the vocabulary is read directly.

A third finding was a genuine regression rather than dead code: `loader.py`
had gained a `revision` parameter whose `ModelConfigLoader.load(...,
revision=...)` call broke 24 existing `test_loader.py` tests, because their
monkeypatched stubs took `model_id` only. The stubs now accept and record
the revision, and three new tests assert that one revision reaches both the
configuration read and the weight read — a pinned run must not pair one
commit's config with another's tensors.

### A note on the package-level figure

Whole-package coverage reads 87% and production-only 76%, against 99% before
the Learning Lab landed. None of that is attributable to Q10.11 or Q10.12:

| Scope | Stmts | Miss | Combined |
| --- | --- | --- | --- |
| Engine production, less the unimplemented tokenizer | 5,845 | **6** | **99%** |
| `engine/tokenizer/tokenizer.py` (out of scope) | 140 | 140 | **0%** |
| `learning_lab/` | 2,999 | 2,104 | **31%** |

The Learning Lab's FastAPI layer, adapters and curriculum were committed in
`89a012f` with only a partial test suite, and that is where the missing
coverage is. The engine's own production code misses six statements, all of
them CUDA-only.

### Real-model integration

```bash
RUN_MODEL_TESTS=1 uv run pytest -q -k "loader_integration or RealModel"
# 21 passed (13 loader + 8 evaluation) against Qwen/Qwen2.5-0.5B
```

The 8 evaluation tests verify, on the real model: a tied head is detected
and preserved; an identical model diverges not at all; INT8, INT4, NF4 and
FP8 reconstructed weights degrade without producing NaN; the reference
perplexity is identical across formats, which is what proves the weights
were restored; and every parameter is bit-identical afterwards.

### What was not executed

**No CUDA testing was performed** — this machine has no CUDA device, and the
device-parametrized tests simply do not include it. Everything else in both
briefs was run: 637 offline evaluation tests, 8 opt-in real-model tests, and
five benchmark invocations across CPU and MPS.

**No dataset was downloaded.** `standard_corpus.py` can read WikiText-2 or
WikiText-103, and nothing in the suite does: `allow_download` defaults to
False, the tests drive the reader through an injected function or a stub
`datasets` module, and the three failure messages (library absent, split
unreadable, text column missing) are asserted rather than assumed. No
perplexity in any document here is attributed to a published dataset.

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

### Hardware-unavailable lines

Every engine production module is at 100% statement and branch coverage
except the seven below, plus two files that are not engine code and are
accounted for separately. **Every uncovered statement in all seven is
CUDA-gated.**

| Module | Stmts | Miss | Branch | Partial | Combined | Uncovered |
| --- | --- | --- | --- | --- | --- | --- |
| `performance_toolkit/instrumentation/memory.py` | 145 | 8 | 32 | 3 | 94% | CUDA snapshot, `reset_peak_memory_stats`, `max_memory_allocated`, `_profile_measured` |
| `engine/model/loader.py` | 61 | 1 | 14 | 1 | 97% | `torch.cuda.current_device()` index fallback |
| `engine/quantization/benchmarks/benchmark_fp8_backends.py` | 133 | 1 | 36 | 2 | 98% | `devices.append(torch.device("cuda"))` |
| `engine/quantization/benchmarks/reporting.py` | 92 | 1 | 30 | 1 | 98% | `torch.cuda.get_device_name` |
| `engine/quantization/benchmarks/benchmark_quantization.py` | 157 | 1 | 34 | 1 | 99% | `torch.cuda.empty_cache` |
| `engine/quantization/benchmarks/benchmark_granularity.py` | 153 | 1 | 50 | 1 | 99% | `torch.cuda.empty_cache` |
| `engine/quantization/benchmarks/model_quality.py` | 263 | 1 | 104 | 2 | 99% | `found.append(torch.device("cuda"))` |

**14 uncovered engine production statements, every one CUDA-gated.** The MPS
partial branches beside them are the mirror image of the same problem: MPS
*is* present on this machine, so the negative side of
`if torch.backends.mps.is_available()` cannot be taken here either.

Two files outside that count:

| File | Stmts | Miss | Why |
| --- | --- | --- | --- |
| `engine/tokenizer/tokenizer.py` | 140 | 140 | A staged, untested draft of the Tokenizer Manager, which both briefs place out of scope. Not written or modified by this work and left exactly as found. |
| `learning_lab/**` | 2,999 | 2,104 | The stopped Learning Lab task; see the note above. |

Nothing was added to a coverage exclusion list to raise these numbers. The
only `exclude_also` entry in `pyproject.toml` is `if __name__ == "__main__":`,
which was there before this sprint. No test was skipped, weakened or given a
trivial assertion to move a percentage.

## Why the 29 skips

| Count | Reason | Recoverable? |
| --- | --- | --- |
| 21 | Opt-in real-model tests (`RUN_MODEL_TESTS=1`) | By design: they download ~1 GB. Run and passing — 26 of them, see above. |
| 6 | MPS cannot hold `float64` | **No.** Metal has no double precision; this is a hardware/API limit, not a missing kernel. |
| 1 | CUDA peak-memory counters | Needs CUDA hardware. |
| 1 | CPU RSS cannot resolve a tensor this small against the process | Measurement granularity, not a defect. See KNOWN_LIMITATIONS. |

Listed individually, as `pytest -q -rs` prints them:

```
test_devices_and_memory.py       [5]  float64 on MPS
test_analyzer.py                 [1]  float64 on MPS
test_memory.py                   [1]  needs CUDA peak counters
test_memory.py                   [1]  RSS cannot resolve a small tensor
test_loader_integration.py       [13] RUN_MODEL_TESTS=1
tests/evaluation/test_model_evaluation.py  [8] RUN_MODEL_TESTS=1
```

No skip is a workaround for a failing test. The two `float64 on MPS` groups
skip because Metal has no double precision, which the modules under test
*refuse* rather than silently downgrade — the refusal itself is tested on
CPU.

## New in this execution

| Suite | Tests | What it establishes |
| --- | --- | --- |
| `tests/evaluation/test_distributions.py` | 54 | Stable softmax, log-softmax, log-sum-exp and the log midpoint; dtype promotion, float64 preservation and the refusal to downgrade. |
| `tests/evaluation/test_positions.py` | 49 | Position selection, attention and evaluation masks, left and right padding, the last-valid index, chunk slicing. |
| `tests/evaluation/test_logits_divergence.py` | 87 | Every Q10.11 metric against independently computed values, chunk-size invariance, accumulator merging, undefined-metric reporting. |
| `tests/evaluation/test_perplexity.py` | 81 | NLL, cross-entropy, perplexity, bits per token, causal alignment, streaming corpus aggregation, reference-versus-candidate comparison. |
| `tests/evaluation/test_windows.py` | 56 | Sliding-window planning, duplicate and missing-target accounting, boundary policies, irregular final windows. |
| `tests/evaluation/test_reporting_and_edges.py` | 52 | The local corpus and its digest, the JSON-safety of NaN and infinity, and the edges both metric families share. |
| `tests/evaluation/test_model_evaluation.py` | 89 | The reference-versus-reconstructed workflow, tied weights, bit-exact restoration, windowed evaluation; 8 opt-in against Qwen. |
| `tests/evaluation/test_standard_corpus.py` | 86 | WikiText support with **no download**: the four boundary rules, the selection limits, the opt-in refusal, and all three `datasets` failure messages through a stub module. |
| `tests/evaluation/test_validation_guards.py` | 91 | Every refusal, every undefined result, and the two fault-injected guards. |
| `benchmarks/test_model_quality.py` | 88 | The driver's selection logic: the matrix, the granularity filters, the token budget, corpus resolution, report writing, the real-model branch with the download stubbed. |
| `benchmarks/test_benchmark_quality_drivers.py` | 35 | Both CLIs end to end on the synthetic model, including skipped cases, a failing case, an empty report and a non-zero exit. |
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

`tokenizer.py` has also left that list, but not because of this work: a
partial Tokenizer Manager has been staged into `engine/tokenizer/` by hand
and now holds 140 unexercised statements. It is out of scope for both briefs
and was left untouched; it is counted separately in
*Hardware-unavailable lines* above so it cannot be mistaken for a gap in
Q10.11 or Q10.12.

## Phase 1.2.5 — Tokenizer Manager T1–T4

| Check | Result |
| --- | --- |
| Baseline regression | 5,678 passed, 58 skipped |
| Tokenizer unit tests | 86 passed |
| Qwen2.5-0.5B tokenizer/config integration | 1 passed with normal Hub settings and 1 passed with forced offline settings against the cached snapshot |
| Quiet regression | 5,764 passed, 59 skipped |
| Verbose regression with skip reasons | 5,764 passed, 59 skipped |
| Whole-package coverage run | 5,764 passed, 59 skipped |
| Tokenizer production statement coverage | 366 of 366 statements, 100% |
| Tokenizer production branch coverage | 116 of 116 branches, 100% |
| Whole-package statement coverage | 87.88% |
| Whole-package branch coverage | 80.60% |

The extra default skip is the opt-in tokenizer integration. Enable it with
`RUN_MODEL_TESTS=1 uv run pytest -q tests/integration/tokenizer`. A cached
run also works with `HF_HUB_OFFLINE=1`. The test loads the tokenizer, model
configuration, and generation configuration, then verifies a local-files-only
reload. The test does not load weights.

The snapshot reported 151,643 base entries, 151,665 total entries, and 22
registered added tokens. The largest assigned ID was 151,664, which fit the
model dimension of 151,936. The assertions derive these values from the
tokenizer and configuration. No benchmark suites were run for this phase.
