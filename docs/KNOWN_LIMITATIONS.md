# Known Limitations

Last reviewed 2026-11-30, against PyTorch 2.15.0 on macOS arm64.

## Capability, not performance

**There is no quantized matrix multiplication anywhere in this engine.** Every
format is a *storage* representation: weights are encoded, kept, and decoded
back to a wide float before any arithmetic. **No measurement in any benchmark
in this repository demonstrates faster inference, because none of them runs
inference.** Every latency figure reported anywhere here is the cost of a
conversion kernel over a weight tensor. A faster encode does not make a model
run faster.

The software-emulated paths are *slower* than the native ones wherever both
exist, because they do in tensor operations what a kernel does in one pass.
That is the expected outcome and the reason to measure it: on a device with
no kernel, the alternative is not having the format.

Capability is reported per precision and device, at these levels:

| Level | Meaning |
| --- | --- |
| native storage | a tensor of the format's own dtype can exist on the device |
| encoded storage | the `uint8` encoding can exist on the device — true everywhere |
| native conversion | the backend has its own conversion kernels |
| software conversion | this package can convert without those kernels |
| computation | arithmetic actually runs in the dtype, by probe |
| model execution | a model's weights can be held and run in the format |
| native acceleration | **not determinable** |

PyTorch exposes no way to ask whether an operation is dispatched to dedicated
hardware units or emulated over a wider type, so `native_acceleration` is
always reported as `None`. A successful computation probe says the maths runs,
not that it runs fast, and **software conversion support is never reported as
computation support**: a format converted by the software codec reports
`computation: False` on that device.

Measured consequence: FP8 E4M3 on MPS converts natively but reports
`computation: False` — storable and convertible, not computable. The other
three FP8 variants on MPS convert in software and likewise report
`computation: False`. On CPU all four reach `computation`.

## Backend gaps

| Precision | CPU | MPS | Cause |
| --- | --- | --- | --- |
| FP64 | computation | **unsupported** | Metal has no double precision. Not a missing kernel and not fixable in software: there is no 64-bit float on the device at all. |
| FP8 E4M3 | computation (native) | conversion, native | no MPS matmul kernel for the dtype |
| FP8 E5M2 | computation (native) | conversion, **software** | `RuntimeError: Undefined type Float8_e5m2`; the codec converts it instead |
| FP8 E4M3FNUZ / E5M2FNUZ | computation (native) | conversion, **software** | as above |
| FP4 E2M1 | conversion (software) | conversion (software) | torch exposes the dtype with no conversion kernel on either backend |
| INT4 / UINT4 / NF4 | conversion (software) | conversion (software) | no backend does 4-bit arithmetic |

The three MPS FP8 gaps are closed as of this sprint: `engine/quantization/fp8/`
encodes and decodes all four formats from their bit layouts, producing bytes
identical to the native kernel's. The same format is therefore `native` on CPU
and `emulated` on MPS within one process, which
`Fp8Codec.support(device).backend` reports.

**CUDA is entirely unverified.** No CUDA device exists on the development
machine. CUDA code paths are written and left uncovered — never mocked and
reported as hardware verification. The 14 uncovered production statements are
listed in TEST_REPORT.md, and IMPLEMENTATION_TRACKER.md carries the commands
to verify them on CUDA hardware.

## FP8 software conversion

**A float64 source is rounded twice.** The codec narrows float64 to float32
before the nearest-value search, which is what this build's native conversion
also does. A float64 value within 2⁻²⁴ relative of an FP8 midpoint therefore
lands on that midpoint in float32 and is resolved as a tie, where rounding
once would have given the lower neighbour. This is deliberate: matching the
kernel keeps the output independent of whether the device has one, which
matters more than the last bit of a format carrying at most four significant
bits. It is asserted in the tests rather than left to be discovered.

**The software encoder's peak memory is far above its payload.** Measured on
MPS over a 1024x1024 float32 tensor: payload 1,048,576 bytes, peak increase
35,651,840 bytes, of which 34,603,264 is attributable to temporaries — the
`bucketize` result and the comparison tensors, several of them int64 at one
element per weight. The native kernel's peak increase for the same tensor was
1,048,576 bytes. For a weight matrix large enough for that to matter, use
`ChunkedQuantization`, which caps the working set at a few channels.

**Cold start is large on the software path on MPS.** Measured 32.5 ms against
a 3.0 ms steady-state median for the first E4M3 encode, which includes
building and transferring the lookup tables as well as Metal kernel
compilation. Tables are cached per (format, device, dtype) and shared across
instances, so the cost is paid once per process.

**Conversion only.** The codec does not make FP8 arithmetic available. The
payload is decoded to float32 to be used.

## Memory measurement

**Sampled peaks and exact counters are different kinds of number.** CPU and
MPS expose no peak counter, so the profiler polls on a background thread at
1 ms and reports a **lower bound** — any spike shorter than the interval is
invisible. CUDA keeps true high-water marks, so its peak is **exact**.
`peak_is_measured` on every profile says which kind it holds; it is `False`
for every figure measured on this machine, so every peak quoted in these
documents is a sampled lower bound.

**Backend figures are not addends, and CPU RSS is not a superset.** Each
profile names one backend and reports that backend's counters; anything from
another backend is context. On Apple Silicon unified memory, process RSS and
MPS driver memory overlap, so adding them double-counts — but it does not
follow that RSS *contains* all MPS driver allocations. Driver-side and
wired allocations need not appear in the process's resident set, and nothing
here establishes that they do. The two are reported separately and never
combined.

**CPU RSS cannot resolve small tensors.** Quantizing a 4 MiB tensor moved
measured RSS by 0.031 MiB against a 230 MiB process — noise. Allocator-backed
backends are far more informative at this scale.

**`estimated_temporary_bytes` is withheld on CPU** because process RSS is
swamped by interpreter and library activity, so the remainder would not be
attributable to the operation.

**Allocator caching distorts sequential measurements.** Freed blocks are kept
for reuse, so a peak often reflects an earlier allocation. Call
`MemoryProfiler.reset` between cases that must be independent. This is visible
in the FP8 benchmark's CPU rows, where peak increase varies between 32,768 and
1,081,344 bytes for identical work.

**Payload accounting and runtime memory are separate measurements.**
`MemoryMetrics` reports logical tensor payload and metadata bytes;
`MemoryProfiler` reports what the run cost at runtime. Neither reports peak
process memory as a model-level figure.

## Latency measurement

**Percentiles are nearest-rank with no interpolation**, so every reported
value was observed. With 10 iterations, P95 and P99 return the same sample;
`iterations` is reported so that is visible rather than implied.

**Effective payload bandwidth is defined as the payload bytes the caller
declared, divided by the median elapsed time.** For an encode, the declared
payload is the *input* tensor's bytes; for a decode, the *encoded payload's*
bytes. It is therefore a throughput figure for one named quantity, not
physical memory traffic: it ignores the other side of the conversion, cache
traffic, intermediate allocations and anything else the kernel touches. It
must not be compared against a device's specified memory bandwidth, and the
encode and decode figures for the same case are not measuring the same bytes.

**Cold start is large on MPS.** Measured 64.3 ms against a 4.9 ms
steady-state median for an INT4 group-64 quantize, and 32.5 ms against 3.0 ms
for the first FP8 software encode. This is why cold start is timed
separately.

**MPS is slower than CPU for these workloads, and the cause is not
established.** Measured: INT4 group-64 over 1M weights, 0.789 ms on CPU
against 4.880 ms on MPS; native FP8 E4M3 encode over 1M weights, 0.147 ms on
CPU against 0.488 ms on MPS. These are elementwise and `bucketize` kernels on
modest tensors, and the usual explanation is that per-kernel launch and
dispatch overhead dominates at this size — but that is a **hypothesis, not a
measurement**. Nothing in this repository profiles kernel launches, counts
dispatches or varies tensor size to separate launch overhead from bandwidth
or occupancy effects. Confirming it needs a device-level profiler (Metal
System Trace) and a size sweep, neither of which has been run.

Note the one case that runs the other way: the FP8 **software** encode is
faster on MPS (3.03 ms) than on CPU (4.94 ms), which is what would be expected
if the software path is arithmetic-bound rather than launch-bound. That is
consistent with the hypothesis without establishing it.

## Numerical limitations

**float64 is unavailable on MPS**, so error analysis there computes in float32
and INT32 quantization rounds in float32. INT32's code range reaches 2³¹ while
float32 counts integers exactly only to 2²⁴, so INT32 on MPS carries extra
error that CPU does not.

**Reconstruction is bit-identical across backends; the *metrics* over it are
not.** The FP8 benchmark shows relative L2 of 5.2843% on CPU and 5.2844% on
MPS for byte-identical payloads: the difference is float32 reduction order in
the metric itself, not in the quantization. Where exactness matters, the tests
assert `torch.equal` on the reconstructions rather than comparing metrics.

**Subnormal thresholds are per format, and scaling moves them.** The
thresholds below are the formats' own, before any scale is applied:

| Format | Smallest subnormal | Smallest normal | Max finite |
| --- | --- | --- | --- |
| FP8 E4M3 | 2⁻⁹ ≈ 1.95e-3 | 2⁻⁶ ≈ 1.56e-2 | 448 |
| FP8 E5M2 | 2⁻¹⁶ ≈ 1.53e-5 | 2⁻¹⁴ ≈ 6.10e-5 | 57,344 |
| FP8 E4M3FNUZ | 2⁻¹⁰ ≈ 9.77e-4 | 2⁻⁷ ≈ 7.81e-3 | 240 |
| FP8 E5M2FNUZ | 2⁻¹⁷ ≈ 7.63e-6 | 2⁻¹⁵ ≈ 3.05e-5 | 57,344 |
| FP4 E2M1 | 0.5 | 1.0 | 6 |

These are not interchangeable: E5M2's subnormal threshold is eight orders of
magnitude below E4M3's, and the FNUZ bias shifts each one down by a factor of
two. What actually flushes to zero in a quantizer is the threshold *divided by
the group's scale*, so it depends on the granularity and on the group's
largest magnitude, not on the format alone. A weight below half the scaled
smallest subnormal rounds to the zero code and contributes nothing
downstream; the outlier benchmark reports how many weights that happens to.

**A genuinely unrepresentable MSE returns infinity.** The error metrics scale
both vectors by their common peak before squaring, which removes spurious
overflow, but a true result beyond the compute dtype is reported as `inf`
rather than silently wrapped.

## Quantization semantics

**Per-tensor quantization is not chunked by this implementation, which is an
implementation limitation rather than a mathematical impossibility.** A
per-tensor scale is defined over the whole tensor, so computing one scale per
chunk would be per-chunk quantization under another name — and that is what
`ChunkedQuantization` refuses to do. It does **not** follow that per-tensor
cannot be done in bounded memory: a two-pass implementation would find the
global absmax in one streaming pass and encode in a second with that single
scale, giving a result bit-identical to the whole-tensor path at a cost of
reading the weights twice. That is not implemented here, and
`rejection_reason()` returns the reason for the refusal, not a proof of
impossibility.

Per-channel and per-group scales are already local to a channel, so splitting
on channel boundaries leaves every scale, zero point and code
bit-identical — which `is_equivalent()` asserts rather than assumes.

**Padding is charged for.** A channel width that does not divide the group
size is zero-padded, and the padded elements are counted in the payload. On a
`(1024, 1001)` tensor at group 32 that is 23,552 padded elements and
bits-per-weight rises from 9.000 to 9.207.

**The asymmetric padding mask is redundant** under the zero-inclusive range
policy: padding is zero and the range is already clamped to include zero, so
masking changes nothing. It is kept because it would matter if the policy
changed, at the cost of two small index tensors per call.

## Model-level evaluation (Q10.11, Q10.12)

**The real-model measurements are small.** 248 scored target tokens of
hand-written text across 4 documents at sequence length 64. That is enough
to separate a format that destroys the model from one that does not — and
per-tensor INT4 destroys it — but nowhere near enough to rank two formats
that differ by a percent. The −0.65% perplexity *improvement* from INT8
group-64 is well inside that noise and should be read as "no measurable
change", not as an improvement.

**The bundled corpus is not a quality benchmark.** It is 18 hand-written
documents over ten categories, versioned and fingerprinted so a regression
is detectable. A real quality claim needs a standard corpus orders of
magnitude larger, which `from_jsonl` and `from_text_file` accept but which
nothing here downloads or bundles.

**A published corpus can be read, and has not been.** `standard_corpus.py`
reads WikiText-2 or WikiText-103 through the `datasets` library, which is an
optional dependency. Three things about it are worth stating plainly:

* **Nothing in this repository has run it against the real dataset.** Every
  test drives it through an injected reader or a stub `datasets` module, and
  `allow_download` defaults to False, so no figure anywhere in these
  documents is attributed to a published corpus.
* **The boundary rule is part of the protocol, not a presentation choice.**
  WikiText's raw test split is a stream of lines. `RECORD` yields thousands
  of one-line fragments, `HEADING` yields articles, `STREAM` yields one
  document and scores the most tokens because only one first token goes
  unscored. These produce materially different perplexities from the same
  split, which is why the rule and a SHA-256 digest over the exact scored
  text travel with every result.
* **A matching dataset name does not make two perplexities comparable.** The
  tokenizer, the context length, the stride, the selection limits and the
  boundary rule all change which tokens are scored. Published WikiText
  perplexities should not be compared against anything produced here unless
  all of those match.

**NF4 ignores a per-tensor request through its legacy path.** Passing
`config=None` to the NF4 quantizer selects its own block-64 path, so a row
labelled "per-tensor" built that way is block-64 in disguise and matches the
group-64 row beside it. The benchmark drivers therefore pass an explicit
per-tensor config rather than None. Anyone calling the quantizer directly
should know that `None` is not per-tensor for NF4.

**Granularity does not transfer across format families.** Group-64 beats
per-tensor for the integer formats by a wide margin; for FP8 on this model
it was *worse* (+1.94% against +0.13%), because FP8 carries its own exponent
so a single scale wastes little while grouping adds per-group scale
rounding. A group size chosen for INT4 should not be assumed good for FP8.

**Reconstructed-weight execution is not quantized inference.** The candidate
model holds dequantized weights in a floating-point dtype. No backend here computes in a quantized format, so no
latency measured on that path is evidence of INT4 or FP8 acceleration, and
the reports must not be read that way.

**Metric chunking does not reduce the forward pass's peak memory.** Two
different things are being bounded and only one of them is. Chunking bounds
the *metric* temporaries: a 256-position chunk over a 151,936 vocabulary is
148 MiB of log-probability intermediates instead of the whole tensor's worth.
It does nothing about the logits tensor itself, which the model allocates in
full before the analyzer is called — 74 MiB for 128 positions in float32, and
1,187 MiB for 2,048. Reducing *that* needs either a model API that returns
only the required positions or a smaller evaluation batch, neither of which
this work provides.

**Per-position scalars are retained by default.** Exact percentiles need
them. The cost is 8 bytes per position against roughly 600 KiB per position
of logits, so the trade is heavily favourable, but it is a retention and it
scales with the number of positions: a million evaluated positions is 8 MB
of retained scalars. `retain_per_position=False` and
`retain_per_token=False` switch it off, at the cost of median and P95.

**float64 accumulation is unavailable on MPS, and is refused rather than
downgraded.** A sum of ten million squared logit differences in float32 stops
growing once the running total is large enough that each new term is below
one unit in the last place. On CPU the sums are float64 and this does not
arise; on MPS there is no float64 at all, so the sums are float32 and the
result says so in `accumulation_dtype`. Asking for float64 on MPS raises,
because a result labelled float64 that was computed in float32 is worse than
an error.

**16-bit metric computation is refused outright.** float16's maximum is
65,504 and a vocabulary-sized sum of squared differences exceeds it, so
float16 and bfloat16 inputs are promoted to float32. The promotion is
lossless and is reported in `dtype_policy`, but it means a metric computed
from bfloat16 logits is not a bfloat16 measurement.

**KL and JSD roundoff is clamped only within a tolerance.** Identical
distributions produce a value on the order of the dtype's epsilon with either
sign. Values within 1e-6 of zero are zeroed and counted in
`roundoff_clamped_positions`; anything materially negative is reported
unchanged, because it can only mean a defect and clamping it would hide one.

**Non-finite logits are refused at evaluated positions and ignored at
excluded ones.** A padded position's logits are whatever the model produced
for a pad token and are never read, so they are not checked. At an evaluated
position a NaN means the forward pass failed and every downstream metric
would be meaningless, so it raises.

**Non-overlapping windows do not score every token.** Each window boundary
loses one eligible target: the first token of a block has no predecessor
inside it. `WindowPlan.verify()` counts them as
`missing_eligible_targets`, and a non-overlapping evaluation that claimed
full coverage would be wrong. Overlapping mode with any stride below the
context length scores every eligible target exactly once, which is asserted
rather than assumed — at the cost of reprocessing, reported as
`reprocessing_factor`.

**Packed documents need attention isolation, not just target masking.**
`BoundaryPolicy.CONTINUOUS_STREAM` concatenates documents and is correct
only when cross-document prediction is genuinely wanted. Masking the
boundary *targets* would still let a document attend to the previous one's
tokens; preventing that needs a block-diagonal attention mask, which this
work does not implement. The default is `INDEPENDENT`, which evaluates each
document separately.

**Perplexity is not comparable across tokenizers or protocols.** The number
depends on the tokenization, the context length, the stride, the boundary
policy and which positions were scored. `corpus_fingerprint` and the full
window plan are reported so two figures can be checked for comparability
before being compared; `compare()` marks a comparison incomparable when the
token counts differ.

**Perplexity measures fluency, not capability.** It is the geometric mean of
the probability assigned to the actual next token. A model can improve its
perplexity and get worse at instruction-following, reasoning or code. Nothing
here establishes task performance.

**No universal thresholds are offered.** There is no KL, JSD, top-1 or
perplexity-degradation figure in this repository that is called acceptable.
What counts as tolerable depends on the application, and inventing a number
would give it an authority it has not earned.

**Tie-breaking is deterministic but arbitrary.** `torch.topk`'s index order
for tied logits is unspecified and differs between backends, so rankings use
a stable descending sort, which means the lower token id wins. That is a
fixed, documented rule rather than a principled one: with genuinely tied
logits there is no correct answer, only a reproducible one.

**CUDA is unverified for this work, as for the rest of the engine.** The
evaluation modules are device-parametrized and will include CUDA when a CUDA
device is present. None was, so no CUDA claim is made.

## Scope

**Q11 is not implemented.** `ModelLoader` accepts a quantization policy and
reports what it cost, but stores **no compressed weights**: `write_back=True`
reconstructs each weight at full width (simulation, no memory saved) and
`write_back=False` returns payloads that nothing in this engine can execute
from. `stores_compressed_weights` on the report says which happened, and
`PrecisionManager.supports_quantized_model_execution` returns `False` for
every precision and device by construction, so no caller has to infer it.

**INT16 and INT32 are not model execution precisions.** Both have a native
dtype and working integer arithmetic on every backend here, and both are
reported as storable, convertible and computable. They are refused by the
model loader because an integer weight is a code that means nothing without
the scale stored beside it: running a model directly in int32 would multiply
codes by activations. They remain available through the Quantization Manager,
which keeps the scale with the codes. `model_execution_rejection()` says this
in the error the loader raises.

**`rope_theta` accepts `None`.** The key is optional in a HuggingFace config,
and `None` means "this config declares no base" — a legitimate state for a
loaded config. Every *present* value must be a finite positive `int` or
`float`; strings, bytes, bools, complex numbers, `Decimal`, `Fraction`,
containers, NaN, ±inf, zero and negatives all raise `ValueError`. Code that
needs a number calls `rope_theta_value`, which raises rather than returning
`None`.

**Real-model tests and benchmarks are opt-in.** They download roughly 1 GB.
The exhaustive benchmark profile is documented but never launched
automatically.

## Phase 1.2.5 — Tokenizer Manager limits

- T1–T4 cover loading, configuration, vocabulary, and special-token metadata.
  T5–T15 remain pending. Model and request integration, sequence operations,
  sampling masks, and generation termination are deferred.
- The backend accessor is for integrations that treat the tokenizer as
  read-only. Changing the backend vocabulary or special-token settings can
  invalidate cached metadata. Frozen configuration does not make the backend
  thread-safe.
- Exact token lookup retains one vocabulary map plus a set of assigned IDs.
  Embedding dimensions can include unused or padded indices. Future sampling
  code must account for both the output dimension and assigned tokenizer IDs.
- EOS-as-PAD is recorded in metadata during initialization. When PAD and EOS
  share an ID, future attention masks must use sequence positions to preserve
  genuine EOS positions.
