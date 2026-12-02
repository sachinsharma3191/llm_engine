# Benchmark Report

**Last execution:** 2026-11-30 · PyTorch 2.15.0 · macOS arm64 ·
CPU + Apple MPS · **no CUDA hardware**

Every number below was measured by running the command shown. Nothing is
estimated or carried over from another machine.

**None of these benchmarks runs inference.** Every latency figure is the cost
of a conversion kernel over a weight tensor, and no format here is executed
in: a payload is decoded back to float32 before it is used. A faster encode
does not make a model faster, and no number in this report should be read as
measured inference acceleration. What the accuracy tables show is the error a
format imposes on the weights; what the latency tables show is what encoding
and decoding them costs.

## Commands

```bash
# Q1-Q8 format comparison
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_quantization

# Q9 granularity comparison
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_granularity
#   --large  --dtypes fp32,fp16,bf16

# Q10.8 outlier sensitivity
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_outliers --profile standard

# Q10.10 real model weights
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_model_weights --profile standard

# FP8 native against software conversion, every device present
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_fp8_backends --profile standard

# Exhaustive profiles — documented, not launched automatically
... benchmark_outliers --profile exhaustive
... benchmark_model_weights --profile exhaustive        # all 24 layers
... benchmark_granularity --large --dtypes fp32,fp16,bf16
```

## Case totals

| Benchmark | Profile | Total | Successful | Skipped | Failed |
| --- | --- | --- | --- | --- | --- |
| `benchmark_quantization` | — | 96 | **93** | **3** | **0** |
| `benchmark_granularity` | default | 288 | 288 | 0 | **0** |
| `benchmark_granularity` | `--large --dtypes fp32,fp16,bf16` | 1296 | 1296 | 0 | **0** |
| `benchmark_outliers` | smoke | 12 | 12 | 0 | **0** |
| `benchmark_outliers` | standard | 100 | 100 | 0 | **0** |
| `benchmark_model_weights` | smoke | 42 | 42 | 0 | **0** |
| `benchmark_model_weights` | standard | 420 | 420 | 0 | **0** |
| `benchmark_fp8_backends` | standard | 16 | 13 | 3 | **0** |

`benchmark_quantization` previously reported 12 skips: FP64 plus the three FP8
variants MPS could not convert, across three source dtypes. The software FP8
codec removed 9 of them. The remaining 3 are FP64 on MPS, which cannot be
fixed in software — Metal has no double precision.

`benchmark_fp8_backends` runs each of the four formats through both backends
on both devices. Its 3 skips are the native backend on MPS for the three
formats with no MPS kernel: there is nothing to measure, and the software row
for each of those formats passed.

## 1. Quantization accuracy — CPU, float32, 1024x1024

| Format | MAE | Max error | MSE | RMSE | Relative L2 % | Cosine |
| --- | --- | --- | --- | --- | --- | --- |
| fp64 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.000000 | 1.00000000 |
| fp32 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 0.000000 | 1.00000000 |
| int32 | 0.00000001 | 0.00000024 | 0.00000000 | 0.00000003 | 0.000003 | 1.00000000 |
| int16 | 0.00003685 | 0.00007391 | 0.00000000 | 0.00004255 | 0.004255 | 1.00000000 |
| fp16 | 0.00014035 | 0.00193357 | 0.00000004 | 0.00020746 | 0.020743 | 1.00000000 |
| bf16 | 0.00112322 | 0.01534462 | 0.00000276 | 0.00166024 | 0.165998 | 1.00000000 |
| uint8 | 0.00925305 | 0.01850820 | 0.00011418 | 0.01068540 | 1.068383 | 1.00000000 |
| int8 | 0.00950914 | 0.01901661 | 0.00012057 | 0.01098029 | 1.097868 | 0.99994528 |
| fp8_e4m3 | 0.01799048 | 0.24833965 | 0.00070639 | 0.02657809 | 2.657363 | 0.99964368 |
| fp8_e5m2 | 0.03581592 | 0.49894857 | 0.00279182 | 0.05283768 | 5.282891 | 0.99861336 |
| nf4 | 0.07279319 | 0.58500028 | 0.00847311 | 0.09204949 | 9.203584 | 0.99577445 |
| fp4_e2m1 | 0.11075591 | 0.80454439 | 0.01760381 | 0.13267933 | 13.265978 | 0.99127644 |
| uint4 | 0.15746740 | 0.31463447 | 0.03304690 | 0.18178807 | 18.176168 | 0.98388922 |
| int4 | 0.17249161 | 0.34501597 | 0.03968041 | 0.19919944 | 19.917056 | 0.98063058 |

NF4 beats linear INT4 by 2.2x at the same 4-bit width, which is the point of
its normal-quantile codebook.

## 2. Granularity — 1024x1024, mixed-magnitude channels, CPU

INT4, varying only the scaling strategy:

| Granularity | Scales | bits/weight | Ratio | Metadata % | Relative L2 % |
| --- | --- | --- | --- | --- | --- |
| per-tensor | 1 | 4.000 | 8.00x | 0.00 | 19.008 |
| per-channel | 1,024 | 4.031 | 7.94x | 0.78 | 14.256 |
| group 256 | 4,096 | 4.125 | 7.76x | 3.03 | 12.574 |
| group 128 | 8,192 | 4.250 | 7.53x | 5.88 | 11.688 |
| group 64 | 16,384 | 4.500 | 7.11x | 11.11 | 10.751 |
| group 32 | 32,768 | 5.000 | 6.40x | 20.00 | 9.680 |

Error cut against per-tensor, by format (best granularity was group 32 in
every case):

| Format | per-tensor L2 % | best L2 % | error cut | bits/weight cost |
| --- | --- | --- | --- | --- |
| int8 | 1.686 | 0.532 | **3.17x** | +1.000 |
| uint4 | 17.050 | 8.075 | 2.11x | +2.000 |
| int4 | 19.008 | 9.680 | 1.96x | +1.000 |
| nf4 | 12.553 | 8.670 | 1.45x | +1.000 |
| fp4_e2m1 | 13.018 | 10.075 | 1.29x | +1.000 |
| fp8_e4m3 | 2.646 | 2.396 | 1.10x | +1.000 |

At 4096x4096 (16.7M weights) the same comparison gives INT8 a 3.33x cut and
INT4 a 2.23x cut. CPU and MPS agree to five decimal places.

## 3. Outlier sensitivity — the headline finding

INT4 per-tensor, 1024x1024, overall relative L2 against outlier magnitude:

| Workload | overall L2 % | non-outlier L2 % | collapsed % |
| --- | --- | --- | --- |
| normal, no outliers | 19.92 | 19.92 | 26.99 |
| normal, 0.1% at 10x | 94.99 | 99.77 | 99.80 |
| normal, 1% at 10x | **70.95** | 99.77 | 99.12 |
| normal, 1% at 100x | **20.56** | **100.00** | 99.25 |

**Overall relative L2 is not monotonic in outlier magnitude.** It rises to
95%, then *falls* to 71% and then to 20.6% — about what a clean tensor
measures — because the outliers dominate the norm it is divided by. Meanwhile
the ordinary weights go monotonically to 100% error, with 99.25% of nonzero
weights reconstructed as exactly zero. A report showing only overall error
would read this catastrophe as acceptable.

100x / 1% outliers, by granularity:

| Format / granularity | overall L2 % | outlier L2 % | non-outlier L2 % | collapsed % |
| --- | --- | --- | --- | --- |
| int8 / per-tensor | 8.678 | 1.008 | 88.577 | 91.51 |
| int8 / group 64 | 1.700 | 0.157 | **17.396** | 13.06 |
| int4 / per-tensor | 20.562 | 18.200 | **100.000** | 99.25 |
| int4 / group 64 | 6.917 | 2.870 | 64.731 | 50.79 |

Heavy-tailed weights with **no injected outliers at all**:

| Format / granularity | relative L2 % | cosine | collapsed % |
| --- | --- | --- | --- |
| int4 / per-tensor | 94.99 | 0.324 | 99.99 |
| int4 / group 64 | 17.64 | 0.985 | 32.19 |
| nf4 / per-tensor | 92.65 | 0.391 | 99.95 |
| nf4 / group 64 | 12.01 | 0.993 | 20.33 |

The distribution alone breaks per-tensor 4-bit quantization; cosine 0.32 means
the reconstruction barely points the same way as the original.

## 4. Latency — INT4 group 64, 1M weights, 3 warmup + 20 measured

| Device | Op | cold | min | median | P90 | P95 | P99 | sd | throughput |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CPU | quantize | 1.969 | 0.779 | **0.789** | 0.804 | 0.804 | 0.822 | 0.010 | 1329 M w/s, 5.32 GB/s payload |
| CPU | dequantize | 0.887 | 0.483 | **0.496** | 0.554 | 0.555 | 0.559 | 0.026 | 2113 M w/s |
| MPS | quantize | **64.302** | 4.228 | **4.880** | 5.614 | 5.740 | 5.794 | 0.466 | 215 M w/s, 0.86 GB/s payload |
| MPS | dequantize | 3.014 | 1.096 | **1.636** | 1.759 | 1.817 | 2.700 | 0.291 | 641 M w/s |

All times in milliseconds. Two measured findings: MPS cold start is **13x**
its steady-state median, and **CPU is about 6x faster than MPS** for this
workload. The workload is elementwise plus `bucketize` on a modest tensor,
and the usual explanation for such a gap is that per-kernel launch overhead
dominates — but that is a hypothesis, not something measured here. No kernel
launches were profiled and no size sweep was run.

Percentiles are nearest-rank, so each is an observed sample. The payload
throughput figures are **the payload bytes the caller declared, divided by
the median elapsed time** — the input tensor's bytes for an encode, the
encoded payload's bytes for a decode. They are not physical memory bandwidth
and must not be compared against a device's specified figure; the encode and
decode figures for one case are not measuring the same bytes.

## 5. Peak runtime memory — same workload

| Device | Backend | Baseline | Peak | Increase | Peak kind | Temporary estimate |
| --- | --- | --- | --- | --- | --- | --- |
| CPU | `cpu_rss` | 230.77 MiB | 230.80 MiB | 0.031 MiB | sampled | not offered |
| MPS | `mps` | 4.56 MiB | 5.12 MiB | 0.562 MiB | sampled | 0.00 MiB |

Both rows are **sampled** peaks, polled at 1 ms on a background thread, so
both are lower bounds; `peak_is_measured` is `False`. Only CUDA exposes true
allocator high-water marks, and no figure in this report is one.

CPU RSS cannot resolve a sub-megabyte allocation against a 230 MiB process —
that 0.031 MiB is noise, which is why the temporary estimate is withheld on
CPU. Quantizing a larger tensor is far more legible: the 4.36M-parameter
`mlp.down_proj` showed a **17 MiB** peak increase on MPS for an 8.3 MiB fp16
tensor, roughly 2x, from the grouped copy.

## 6. Real model weights — Qwen/Qwen2.5-0.5B, FP16 source

Discovered dynamically, nothing hardcoded:

```
24 transformer layers, 291 parameter tensors, 13 component types
tied: lm_head.weight -> model.embed_tokens.weight
630,167,424 parameters including tied / 494,032,768 unique
136,134,656 parameters not double-counted
```

Layer 0 query projection, 896x896:

| Format / granularity | bits/w | Ratio | Relative L2 % | Cosine | quant ms | deq ms |
| --- | --- | --- | --- | --- | --- | --- |
| int8 / group 64 | 8.500 | 1.88 | **0.680** | 0.999977 | 1.219 | 0.417 |
| int8 / group 128 | 8.250 | 1.94 | 0.768 | 0.999971 | 1.226 | 0.426 |
| int8 / per-channel | 8.036 | 1.99 | 1.025 | 0.999947 | 1.247 | 0.418 |
| int8 / per-tensor | 8.000 | 2.00 | 4.193 | 0.999122 | 1.182 | 0.334 |
| uint4 / group 64 | 5.000 | 3.20 | 9.948 | 0.995085 | 1.645 | 0.818 |
| int4 / group 64 | 4.500 | 3.56 | 12.328 | 0.992503 | 1.555 | 0.793 |
| int4 / per-channel | 4.036 | 3.96 | 18.487 | 0.983328 | 1.573 | 0.794 |
| int4 / per-tensor | 4.000 | 4.00 | **58.344** | 0.835123 | 1.319 | 0.741 |

By mean relative L2 across the selected weights, per-tensor INT4 ranged from
42.6% (value projection) to **92.8%** (output projection) — real attention
weights have outlier channels, and the output projection is worst. Group-64
brings every projection into the 11-12% band.

Compression ratios are against the **FP16** source, so INT8 shows 2.00x rather
than the 4.00x it would show against FP32.

## 7. FP8 — native against software conversion

1024x1024 float32, 3 warmup + 10 measured, all four formats on both devices.
`benchmark_fp8_backends --profile standard`. Every passing row's encoded bytes
were compared against this build's native CPU conversion and matched exactly;
a row whose bytes differed would be reported `FAILED`, not fast.

| Case | Payload | encode median | encode cold | decode median |
| --- | --- | --- | --- | --- |
| fp8_e4m3 / native / cpu | `float8_e4m3fn` | **0.147** | 0.157 | 0.126 |
| fp8_e4m3 / software / cpu | `uint8` | 4.940 | 6.121 | 0.270 |
| fp8_e4m3 / native / mps | `float8_e4m3fn` | **0.488** | 0.522 | 0.526 |
| fp8_e4m3 / software / mps | `uint8` | 3.030 | **32.524** | 0.475 |
| fp8_e5m2 / native / cpu | `float8_e5m2` | **0.108** | 0.110 | 0.088 |
| fp8_e5m2 / software / cpu | `uint8` | 4.850 | 5.365 | 0.235 |
| fp8_e5m2 / software / mps | `uint8` | 3.316 | 5.477 | 1.049 |
| fp8_e4m3fnuz / native / cpu | `float8_e4m3fnuz` | **0.158** | 0.163 | 0.180 |
| fp8_e4m3fnuz / software / cpu | `uint8` | 5.425 | 5.794 | 0.235 |
| fp8_e4m3fnuz / software / mps | `uint8` | 3.031 | 9.645 | 0.479 |
| fp8_e5m2fnuz / native / cpu | `float8_e5m2fnuz` | **0.156** | 0.157 | 0.179 |
| fp8_e5m2fnuz / software / cpu | `uint8` | 5.995 | 6.499 | 0.236 |
| fp8_e5m2fnuz / software / mps | `uint8` | 3.038 | 9.640 | 0.470 |

All times in milliseconds. Where both backends exist, the cost of emulation:

| Case | native | software | software / native |
| --- | --- | --- | --- |
| fp8_e4m3 / cpu | 0.147 | 4.940 | **33.7x** |
| fp8_e4m3 / mps | 0.488 | 3.030 | **6.5x** |
| fp8_e5m2 / cpu | 0.108 | 4.850 | 44.8x |
| fp8_e4m3fnuz / cpu | 0.158 | 5.425 | 34.6x |
| fp8_e5m2fnuz / cpu | 0.156 | 5.995 | 38.2x |

Reading these numbers:

* **A kernel beats emulation by 7x to 45x, as it should.** The software path
  does a bucketize and several comparisons per weight where the kernel does
  one conversion. Where a native path exists it is used; the codec is the
  reason the format exists at all on a device without one.
* **The three MPS rows with no native counterpart are the point of the
  work.** E5M2, E4M3FNUZ and E5M2FNUZ on MPS were previously `SKIPPED` with
  `RuntimeError: Undefined type`. They now encode in 3.0–3.3 ms and decode in
  0.47–1.05 ms, producing bytes identical to the CPU kernel's.
* **The software encode is faster on MPS than on CPU** (3.03 ms against
  4.94 ms for E4M3), while the native encode is slower on MPS than on CPU.
  That is consistent with the software path being arithmetic-bound and the
  native one launch-bound, but neither has been profiled — see
  KNOWN_LIMITATIONS.
* **Decoding is cheap on both paths** because it is one gather from a
  256-entry table: 0.24–0.27 ms on CPU against 0.09–0.18 ms native.
* **Cold start on the software MPS path is 32.5 ms for the first format
  touched** (table construction, transfer and Metal kernel compilation) and
  5.5–9.6 ms for the rest, against 3.0 ms steady state. Tables are cached per
  (format, device, dtype) and shared across instances.

Memory, same workload:

| Case | Payload | Peak increase | Temporary estimate |
| --- | --- | --- | --- |
| fp8_e4m3 / native / mps | 1,048,576 B | 1,048,576 B | 0 B |
| fp8_e4m3 / software / mps | 1,048,576 B | **35,651,840 B** | 34,603,264 B |
| fp8_e5m2 / software / mps | 1,048,576 B | 35,651,840 B | 34,603,264 B |
| fp8_e4m3 / native / cpu | 1,048,576 B | 1,064,960 B | withheld (CPU RSS) |
| fp8_e4m3 / software / cpu | 1,048,576 B | 1,048,576 B | withheld (CPU RSS) |

The software encoder's peak on MPS is **34x its payload**: the bucketize
result and the comparison tensors, several of them int64 at one element per
weight. Every peak here is a **sampled lower bound**, not an allocator
high-water mark — `peak_is_measured` is `False` for all of them, since only
CUDA exposes exact counters. For a weight matrix large enough for that
multiple to matter, `ChunkedQuantization` caps the working set at a few
channels.

Reconstruction, for the same payloads:

| Format | MAE | Max | RMSE | Relative L2 % |
| --- | --- | --- | --- | --- |
| fp8_e4m3 | 0.179857 | 1.999710 | 0.265093 | 2.6505 |
| fp8_e5m2 | 0.358981 | 3.999077 | 0.528518 | 5.2843 |
| fp8_e4m3fnuz | 0.179856 | 1.999710 | 0.265093 | 2.6505 |
| fp8_e5m2fnuz | 0.358981 | 3.999077 | 0.528518 | 5.2843 |

Identical across backends, because the payloads are byte-identical. The MPS
rows report relative L2 of 5.2844% against the CPU's 5.2843% for E5M2: that
is float32 reduction order in the *metric*, not a difference in the
quantization. The tests assert `torch.equal` on the reconstructions rather
than comparing metrics.

## 8. CPU against MPS

Accuracy is identical to five decimal places on both backends for every
format that runs on both — the software paths are device-independent. Latency
is not: CPU is faster for every *native* workload measured here, and MPS
carries a large cold-start penalty. The one exception runs the other way: the
FP8 software encode is faster on MPS than on CPU.

The explanation usually offered for the native gap is that per-kernel launch
and dispatch overhead dominates at these tensor sizes. That is a hypothesis
and is labelled as one: nothing here profiles kernel launches or sweeps
tensor size to separate launch overhead from bandwidth effects.

MPS cannot run FP64 at all; those cases are reported `SKIPPED` with the
backend's own error text, never worked around. The FP8 variants MPS has no
kernel for are no longer skipped — they are converted in software and
reported with `backend: emulated`.

## 9. Model-level quality (Q10.11, Q10.12)

```bash
# offline, synthetic model, no download
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_logits_divergence --mode standard --max-documents 3
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_perplexity --mode smoke --with-divergence

# the real model
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_logits_divergence --mode smoke --model Qwen/Qwen2.5-0.5B --device cpu --sequence-length 64 --max-documents 2
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_perplexity --mode smoke --model Qwen/Qwen2.5-0.5B --device cpu --sequence-length 64 --max-documents 2 --with-divergence

# long context
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_perplexity --mode smoke --context-length 32 --stride 16 --sequence-length 96
```

| Benchmark | Model | Total | Pass | Skip | Fail |
| --- | --- | --- | --- | --- | --- |
| `benchmark_logits_divergence --mode standard` | synthetic, CPU + MPS | 312 | 309 | 3 | **0** |
| `benchmark_logits_divergence --mode smoke` | Qwen2.5-0.5B, CPU | 36 | 36 | 0 | **0** |
| `benchmark_perplexity --mode smoke --with-divergence` | Qwen2.5-0.5B, CPU | 36 | 36 | 0 | **0** |
| `benchmark_perplexity --mode smoke` | Qwen2.5-0.5B, MPS | 36 | 36 | 0 | **0** |
| `benchmark_perplexity --context-length 32 --stride 16` | synthetic, CPU | 9 | 9 | 0 | **0** |

The 3 skips are FP64 on MPS, carrying the backend's own error text. Every
one of the 309 synthetic cases and all 36 real-model cases preserved the
tied embedding/head relationship and restored the original weights
bit-exactly, which the drivers check per case rather than once.

### 9.1 Qwen2.5-0.5B — logits divergence

Corpus `local-v1` (fingerprint `4f0393ff7134a350…`), 2 documents, sequence
length 64, FP32 reference on CPU. 357,826,560 of 494,032,768 parameters
quantized (72.4%) under the component-aware policy; the embedding, the tied
head, the norms and the biases are left at full width.

| Format / granularity | bits/w | logits MAE | cosine | forward KL | JSD | top-1 | @5 | @10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fp16 | 16.000 | 0.000000 | 1.00000000 | 0.000000 | 0.000000 | **1.0000** | 1.0000 | 1.0000 |
| int8 / group 64 | 8.500 | 0.057363 | 0.99962320 | 0.001480 | 0.000365 | 0.9880 | 0.9817 | 0.9760 |
| fp8_e4m3 / group 64 | 8.500 | 0.180444 | 0.99468205 | 0.024150 | 0.005354 | 0.9565 | 0.9393 | 0.9301 |
| fp8_e4m3 / per-tensor | 8.000 | 0.298979 | 0.98908829 | 0.071105 | 0.011611 | 0.9214 | 0.8736 | 0.8908 |
| int8 / per-tensor | 8.000 | 0.501541 | 0.97623261 | 0.126128 | 0.019297 | 0.9133 | 0.8411 | 0.8512 |
| nf4 / group 64 | 4.500 | 0.682712 | 0.95985528 | 0.258322 | 0.033858 | 0.8703 | 0.7979 | 0.7899 |
| int4 / group 64 | 4.500 | 0.840376 | 0.94459825 | 0.275351 | 0.046913 | 0.8576 | 0.7340 | 0.7141 |
| **int4 / per-tensor** | 4.000 | **4.198613** | **−0.19057940** | **16.947471** | **0.689943** | **0.0000** | 0.0000 | 0.0000 |

**Per-tensor INT4 destroys this model.** Top-1 agreement is zero — not low,
zero — cosine similarity is *negative*, and the Jensen-Shannon divergence is
0.6899 against a theoretical maximum of ln 2 = 0.6931. The candidate's output
distribution is very nearly as far from the reference's as two distributions
can be. Group-64 INT4, at half a bit more per weight, keeps 85.8% top-1
agreement. This is the clearest demonstration in the repository of what
granularity buys.

### 9.2 Qwen2.5-0.5B — perplexity

Same corpus and model; 248 scored target tokens across 4 documents.
Token-weighted corpus perplexity, reference **5.9881** (mean NLL 1.789773).

| Format / granularity | bits/w | candidate PPL | change | Δ mean NLL |
| --- | --- | --- | --- | --- |
| **int8 / group 64** | 8.500 | **5.9494** | **−0.65%** | −0.006475 |
| fp16 | 16.000 | 5.9881 | +0.0001% | +0.000001 |
| fp8_e4m3 / per-tensor | 8.000 | 5.9957 | +0.13% | +0.001270 |
| fp8_e4m3 / group 64 | 8.500 | 6.1045 | +1.94% | +0.019255 |
| int8 / per-tensor | 8.000 | 6.6109 | +10.40% | +0.098941 |
| nf4 / group 64 | 4.500 | 7.0488 | +17.71% | +0.163088 |
| int4 / group 64 | 4.500 | 7.6722 | +28.12% | +0.247833 |
| nf4 / per-tensor | 4.093 | 2,179,786.89 | +36,401,915% | +12.80 |
| int4 / per-tensor | 4.000 | 114,064,428.38 | +1,904,853,571% | +16.762501 |

Three things worth reading carefully:

* **INT8 group-64 made perplexity slightly *better*.** −0.65% on 248 tokens.
  Quantization is not assumed to degrade quality anywhere in this code, and
  this is why: rounding can help by chance, and on a corpus this small the
  effect is well within noise. It is reported with its sign rather than
  described as degradation.
* **FP8 per-tensor beat FP8 group-64** (+0.13% against +1.94%). FP8 carries
  its own exponent, so a single scale wastes little, while grouping adds
  per-group scale rounding. The ordering that holds for integer formats does
  not transfer.
* **The two four-bit per-tensor rows are catastrophic**, and the mean NLL
  column is the one to use: a perplexity of 114 million is unwieldy and
  would overflow at a slightly larger error, whereas Δ mean NLL = 16.76 stays
  exact and comparable.

### 9.3 Cross-backend agreement, on the real model

The same evaluation on MPS agrees with CPU to four decimal places on every
case:

| Format | CPU change | MPS change |
| --- | --- | --- |
| int8 / group 64 | −0.6454% | −0.6454% |
| fp8_e4m3 / group 64 | +1.9442% | +1.9440% |
| int8 / per-tensor | +10.4001% | +10.4000% |
| int4 / group 64 | +28.1246% | +28.1242% |

### 9.4 Sliding-window evaluation

A 60-token document scored whole, against the same document in windows:

| Context | Stride | Windows | Scored / eligible | Forward tokens | Reprocessing | Perplexity |
| --- | --- | --- | --- | --- | --- | --- |
| 60 | 60 | 1 | 59 / 59 | 60 | 1.00x | 959.8108 |
| 32 | 16 | 3 | 59 / 59 | 92 | 1.53x | **959.8108** |
| 32 | 8 | 5 | 59 / 59 | 156 | 2.60x | **959.8108** |
| 16 | 4 | 12 | 59 / 59 | 192 | 3.20x | **959.8108** |
| 32 | 32 | 2 | 58 / 59 | 60 | 1.00x | 972.4869 |

Every overlapping configuration reproduces the whole-context perplexity
*exactly*, which is the strongest available check that each target is scored
once and with sufficient context. The non-overlapping row differs and
reports its one lost boundary target — the documented cost of processing
each token once.

### 9.5 What these numbers are not

* Not inference acceleration. The candidate executes reconstructed
  (dequantized) weights in FP32; no backend here computes in a quantized
  format. The candidate forward pass is not faster and is not meant to be.
* Not a language-model quality benchmark. 248 target tokens of hand-written
  text is a regression fixture. A real quality claim needs a standard corpus
  orders of magnitude larger.
* Not comparable to perplexities from elsewhere. Different tokenizer,
  context length, scored-position policy or corpus gives a different number;
  the corpus fingerprint and window plan are reported so comparability can be
  checked before two figures are compared.
* No threshold here is called acceptable. Whether +28% perplexity is
  tolerable depends entirely on the application.

### 9.6 Deferred: published-corpus perplexity

`engine/evaluation/standard_corpus.py` can read WikiText-2 or WikiText-103,
and **no run here has used it.** `allow_download` defaults to False, every
test drives it through an injected reader or a stub `datasets` module, and no
perplexity in this report is attributed to a published dataset.

When that run happens it needs, recorded with the figure: the dataset,
configuration, split and revision; the boundary rule; the `datasets` library
version and its own dataset fingerprint; the selection limits; the SHA-256
digest over the exact scored text; and the context length and stride. The
module reports all of them, because two runs quoting different digests are
not comparable whatever the dataset name says.

## 10. CUDA

**Not measured.** No CUDA device is available. CUDA code paths exist, are
**counted against** the coverage figure rather than excluded from it — 14
engine production statements, listed individually in TEST_REPORT.md — and are
never mocked and reported as hardware results.
