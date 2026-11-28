# Quantization

Weight quantization for the inference engine: 16 precision formats behind one
interface, with hardware capability detection so an unsupported backend is
reported rather than discovered through a crash.

```python
from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.registry import QuantizerRegistry

quantizer = QuantizerRegistry.get(PrecisionType.INT8)

quantized = quantizer.quantize(weights)        # -> QuantizedTensor
reconstructed = quantizer.dequantize(quantized)  # -> torch.Tensor
```

`reconstructed` always returns with the original shape, dtype and device.

## Supported formats

| Format | Bits | Storage | Scale | Zero point | Implementation |
| --- | --- | --- | --- | --- | --- |
| `fp64` | 64 | `torch.float64` | — | — | native |
| `fp32` | 32 | `torch.float32` | — | — | native |
| `fp16` | 16 | `torch.float16` | — | — | native |
| `bf16` | 16 | `torch.bfloat16` | — | — | native |
| `fp8_e4m3` | 8 | `torch.float8_e4m3fn` | — | — | native |
| `fp8_e5m2` | 8 | `torch.float8_e5m2` | — | — | native |
| `fp8_e4m3fnuz` | 8 | `torch.float8_e4m3fnuz` | — | — | native |
| `fp8_e5m2fnuz` | 8 | `torch.float8_e5m2fnuz` | — | — | native |
| `fp4_e2m1` | 4 | packed `uint8` | per tensor | — | **emulated** |
| `int32` | 32 | `torch.int32` | per tensor | — | native |
| `int16` | 16 | `torch.int16` | per tensor | — | native |
| `int8` | 8 | `torch.int8` | per tensor | — | native |
| `int4` | 4 | packed `uint8` | per tensor | — | **emulated** |
| `uint8` | 8 | `torch.uint8` | per tensor | yes | native |
| `uint4` | 4 | packed `uint8` | per tensor | yes | **emulated** |
| `nf4` | 4 | packed `uint8` | per block | — | **emulated** |

"native" means the payload lives in a real torch dtype and the backend does
the conversion. "emulated" means this package encodes and packs the values
itself, because no backend ships a usable 4-bit storage dtype. Emulated
formats are a memory representation, not a faster kernel — see
[Performance](#performance).

## Algorithms

**Direct cast** (`fp64`, `fp32`, `fp16`, `bf16`, all `fp8`) stores the value in
a narrower float. There is no scale, so the format's own exponent range bounds
what it can hold: `float8_e4m3`'s smallest subnormal is about `2e-3`, so
weights below that flush to zero. `bfloat16` keeps `float32`'s exponent and
loses mantissa bits instead.

**Symmetric integer** (`int8`, `int16`, `int32`, `int4`) maps `[-absmax,
absmax]` onto `[-qmax, qmax]` with `qmax = 2^(bits-1) - 1`:

```
scale = absmax / qmax
q     = clamp(round(w / scale), -qmax, qmax)
w'    = q * scale
```

Zero maps to zero exactly, which is what makes it symmetric. An all-zero
tensor would divide by zero, so the scale falls back to 1.

**Affine integer** (`uint8`, `uint4`) maps the observed range onto
`[0, 2^bits - 1]` with a zero point:

```
scale      = (max - min) / qmax
zero_point = clamp(round(-min / scale), 0, qmax)
q          = clamp(round(w / scale) + zero_point, 0, qmax)
w'         = (q - zero_point) * scale
```

The observed range is first extended to include zero (`min = min(min, 0)`,
`max = max(max, 0)`). Without that, data which never crosses zero — all-positive
activations, say — pushes the zero point outside `[0, qmax]`, where it clamps
and the offset is lost entirely. This matches PyTorch's and TFLite's
convention. The cost is resolution spent on the unused part of the range.

**FP4 E2M1** encodes 1 sign, 2 exponent and 1 mantissa bit:

```
code = sign << 3 | exponent << 1 | mantissa

exponent 0, mantissa 0 -> ±0        (zero)
exponent 0, mantissa 1 -> ±0.5      (subnormal)
exponent e, mantissa m -> ±2^(e-1) × (1 + m/2)
```

giving the 15 distinct values `±{0, 0.5, 1, 1.5, 2, 3, 4, 6}` across 16 codes
(`+0` and `-0` coincide). A per-tensor scale maps the largest magnitude onto
`6`, values snap to the nearest representable one, and two codes share each
byte. Because the spacing is exponential, FP4 resolves small weights better
than linear INT4 and large ones worse.

**NF4** is the QLoRA NormalFloat codebook: 16 levels at the quantiles of a
standard normal rather than at uniform intervals, which suits weights that are
approximately Gaussian. Quantization is block-wise — each block of
`block_size` values (default 64) is normalized by its own absolute maximum and
keeps its own scale, so one outlier cannot flatten the whole tensor. Indices
are packed two per byte.

On `randn(1024, 1024)` the ordering is what the theory predicts:

| Format | Relative L2 | Compression |
| --- | --- | --- |
| `nf4` | 9.20 % | 7.11× |
| `fp4_e2m1` | 13.27 % | 8.00× |
| `uint4` | 18.18 % | 8.00× |
| `int4` | 19.92 % | 8.00× |

## Quantization granularity

By default every scaled format uses one scale for the whole tensor, which is
what the sections above describe. A `QuantizationConfig` asks for a finer
partition instead:

```python
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig, QuantizationGranularity,
)

config = QuantizationConfig(
    granularity=QuantizationGranularity.PER_GROUP,
    channel_axis=0,
    group_size=128,
    scale_dtype=torch.float32,
)

quantizer = QuantizerRegistry.get(PrecisionType.INT4, config)
```

Omitting the config leaves behaviour byte-for-byte as it was, including NF4's
own 64-element blocking.

**The partition.** `channel_axis` names the dimension whose entries are
scaled independently; it is moved to the front and everything else is
flattened behind it. Negative axes count from the end. Groups never cross a
channel boundary. For a `(1024, 1024)` weight:

| Granularity | Grouped shape | Scales |
| --- | --- | --- |
| per-tensor | `(1, 1048576)` | 1 |
| per-channel, axis 0 | `(1024, 1024)` | 1024 |
| group 128 | `(8192, 128)` | 8192 |
| group 32 | `(32768, 32)` | 32768 |

A 1-D tensor is treated as a single channel: one scale per element would cost
more than the weights themselves, and padding each element out to a full group
would multiply the payload.

**Padding.** A channel width that is not a multiple of the group size is
zero-padded to the next multiple. `(2, 10)` at group 4 becomes `(6, 4)`: three
groups per channel, 2 pad slots each, 20 logical elements stored as 24. The
`GranularityLayout` on the `QuantizedTensor` records the original shape, the
channel axis, the counts and the padding, so `dequantize` slices the padding
off and returns the original shape exactly. Padding is zero, which cannot
raise a symmetric group's peak, and the asymmetric path masks it out of the
per-group min and max.

Group padding is separate from the odd-nibble padding 4-bit packing may need:
the payload is `(padded_numel + 1) // 2` bytes.

**Broadcasting.** Scales and zero points are `(groups, 1)` against a
`(groups, group_size)` payload, so normalization and reconstruction are single
broadcast expressions. No scale matrix is ever materialized, there are no
Python loops over groups, and the scale guards use `torch.where` rather than
`.item()` so the encode path never synchronizes the device.

**What it costs and buys.** Finer groups mean more scales. Measured on
`(1024, 1024)` with channels at mixed magnitudes, INT4:

| Granularity | Scales | bits/weight | Ratio | Relative L2 |
| --- | --- | --- | --- | --- |
| per-tensor | 1 | 4.000 | 8.00× | 19.01 % |
| per-channel | 1024 | 4.031 | 7.94× | 14.26 % |
| group 128 | 8192 | 4.250 | 7.53× | 11.69 % |
| group 32 | 32768 | 5.000 | 6.40× | 9.68 % |

`scale_dtype` can be `float16` or `bfloat16` to halve that metadata. A scale
too large for the chosen dtype is reported rather than stored as infinity, and
one too small is clamped up to the smallest normal rather than flushed to
zero.

**Which formats accept it.** Every format with a scale: `int4`, `int8`,
`int16`, `int32`, `uint4`, `uint8`, all four `fp8` variants, `fp4_e2m1` and
`nf4`. The direct conversion formats (`fp64`, `fp32`, `fp16`, `bf16`) store
the value itself and have no scale to vary, so asking them for a granularity
raises rather than being silently ignored.

## Applying a policy to a model

```python
from custom_lllm_infereence_engine.engine.quantization.manager import (
    QuantizationManager,
)

manager = QuantizationManager(PrecisionType.INT4, config)
report = manager.quantize_module(model, write_back=False)
```

`quantize_module` touches parameters of 2 or more dimensions, skipping biases
and norm scales with a recorded reason. `write_back=True` replaces each weight
with its reconstruction, which **simulates** the accuracy cost and saves no
memory; `write_back=False` returns the payloads for the caller to keep, which
is a real saving but cannot yet be executed from, because nothing here
provides a packed-weight kernel. `report.stores_compressed_weights` says
which happened. `ModelLoader.load` accepts the same manager as an optional
`quantization=` argument and attaches the report to `LoadedModel.quantization`.

## Packed 4-bit storage

`int4`, `uint4`, `fp4_e2m1` and `nf4` store two values per byte in a `uint8`
tensor — `ceil(n / 2)` bytes for `n` values, not one byte each.

Signed INT4 uses `[-8, 7]`, written as 4-bit two's complement: values are
masked with `0x0F` on the way in and sign-extended on the way out. Unsigned
INT4 and the two codebook formats use `[0, 15]` directly. INT4's representable
range is `[-7, 7]` in practice, since the symmetric scale is built from
`qmax = 7`.

An odd element count pads with one zero nibble; `dequantize` slices back to
`num_parameters`, so the padding never reaches the caller. NF4 pads to a whole
block instead, so its payload is `ceil(n / block_size) × block_size / 2`
bytes — the padding cost is reported rather than hidden.

## Memory accounting

`QuantizedTensor` measures what is actually allocated:

| Property | Meaning |
| --- | --- |
| `data_memory_bytes` | `data.numel() * data.element_size()` |
| `metadata_memory_bytes` | scale + zero point + codebook, when present |
| `total_memory_bytes` | payload + metadata |
| `original_memory_bytes` | `num_parameters × original dtype width` |
| `compression_ratio` | original ÷ total, `0.0` when nothing is stored |
| `memory_reduction_percentage` | `(1 − total ÷ original) × 100` |
| `num_parameters` | `original_shape.numel()` |
| `device` | where the payload lives |

Every figure comes from the tensors held, so a 4-bit format cannot claim
4 bits while storing bytes, and padding is counted. Metadata is counted in
full, including the 64-byte codebook that NF4 and FP4 materialize — which is
why NF4 shows 7.11× rather than 8× on a 1M-parameter tensor, and why it falls
below 4× on a tensor of a few hundred values. Both zero-size cases return
`0.0` instead of dividing by zero.

Quantizing an empty tensor raises `ValueError`; it is a caller error rather
than something to guess at.

## Device compatibility

A dtype existing in `torch` does not mean a backend can use it. This build
defines `torch.float64` and `torch.float8_e5m2` while MPS implements neither:

```python
from custom_lllm_infereence_engine.engine.quantization.capabilities import (
    QuantizationCapabilities,
)

QuantizationCapabilities.is_supported(PrecisionType.FP64, torch.device("mps"))
# False

QuantizationCapabilities.get_unsupported_reason(PrecisionType.FP64, torch.device("mps"))
# "torch.float64 is not implemented on the mps backend (TypeError: Cannot
#  convert a MPS Tensor to float64 dtype ...)"
```

Support is established by probing: two elements are allocated on the device,
converted to the candidate dtype and converted back, which is exactly what the
storage path does. Results are cached per `(device type, dtype)`. Only failures
naming a missing backend implementation count as unsupported — anything else
propagates, so an implementation bug is never reported as absent hardware.

Measured on this machine (Apple Silicon, torch 2.15):

| | CPU | MPS |
| --- | --- | --- |
| `fp32`, `fp16`, `bf16` | yes | yes |
| `fp64` | yes | **no** — MPS has no float64 |
| `fp8_e4m3` | yes | yes |
| `fp8_e5m2`, both `fnuz` | yes | **no** — undefined on MPS |
| `int8`, `int16`, `int32`, `uint8` | yes | yes |
| `int4`, `uint4`, `nf4`, `fp4_e2m1` | yes | yes (software) |

`torch.float4_e2m1fn_x2` exists but has no conversion kernel on either
backend, which is why FP4 is implemented in software. The software formats
need only `uint8` and `int16`, so they run anywhere.

Nothing is moved between devices implicitly. The payload and all its metadata
stay where the weights were.

## Performance

Quantization and dequantization are timed separately, with warmup and a median
over repeats, and the device is synchronized around each measurement.

The hot paths are fully vectorized: no Python loops over elements, no repeated
allocations (device lookup tables are built once per device and shared across
instances), and no `.item()` calls, which would synchronize the device on every
call. The scale guards use `torch.where` for that reason.

**A smaller representation is not automatically faster.** These quantizers
reduce memory; whether that speeds up inference depends on kernels that
consume the packed format, which this package does not provide. The emulated
formats cost *more* time than the native ones — on CPU at 1M parameters, INT8
quantizes in ~0.21 ms against ~0.40 ms for INT4 and ~0.79 ms for NF4, since
packing is extra work. No claim of faster inference is made here, and the
benchmark measures only quantize/dequantize, not matmul throughput.

## Running the benchmark

```bash
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_quantization
```

All 16 formats across `float32`, `float16` and `bfloat16` on every available
device (CPU, plus CUDA and MPS when present). Each case reports quantization
and dequantization latency, payload / metadata / total memory, compression
ratio and reduction, MAE, max error, RMSE and relative L2 error.

Each case ends as `PASS`, `SKIPPED` with the reason the backend cannot run it,
or `FAILED` for an actual implementation error. Capability is checked before
execution, so an unsupported format never counts as a failure, and a failure in
one format does not stop the rest. Exit status is non-zero only if something
genuinely failed.

Current result on this machine: **96 tests, 84 successful, 12 skipped, 0
failed** — the 12 skips are the four formats MPS cannot run, across the three
source dtypes.

The granularity comparison is a separate, focused benchmark that holds the
format fixed and varies only the scaling strategy:

```bash
uv run python -m custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_granularity
```

`--large` adds `(4096, 4096)`; `--dtypes fp32,fp16,bf16` widens the source
dtypes. The full run is **1296 tests, 1296 successful, 0 skipped, 0 failed**.

## Tests

```bash
uv run pytest src/custom_lllm_infereence_engine/engine/quantization -q
```

Covers shape preservation (scalar through 3-D, odd counts, empty), numerical
behaviour across input distributions, device correctness on every available
backend, per-format memory accounting, and round-trip accuracy against
tolerances derived from each format's mantissa width or step size rather than
from observed output.

## Adding a format

1. Add the member to `PrecisionType` in `engine/model/precision.py`
   (`value`, `bits`, `dtype_name` or `None`).
2. Subclass `TemplateQuantizer` in `quantizers/`, implementing `_quantize`.
   Only override `dequantize` if the inverse is not
   `(data − zero_point) × scale`. A format whose encoding does not fit that
   shape at all can subclass `BaseQuantizer` and write both methods itself.
3. Set `implementation = EMULATED` and `storage_dtype_names` if the payload is
   not held in the precision's own dtype.
4. Register it in `registry.py`.
5. Add it to the tolerance and payload-width tables in
   `quantizers/test_devices_and_memory.py`; the parametrized suites pick it up
   from `PrecisionType` automatically.

## Class layout

`BaseQuantizer(ABC)` is the contract — a `precision` plus abstract `quantize`
and `dequantize` — and every quantizer in the package is an instance of it.

`TemplateQuantizer(BaseQuantizer)` implements that contract once around a
single `_quantize` hook, so input validation, shape and dtype bookkeeping and
`QuantizedTensor` assembly are written in one place rather than in all sixteen
formats. The thirteen concrete classes extend it and supply only their own
encoding; `int4`, `uint4`, `nf4` and `fp4_e2m1` additionally override
`dequantize`, because unpacking nibbles is not `(data − zero_point) × scale`.

Shared helpers for symmetric and affine scaling and for 4-bit packing live in
`quantizers/common.py`.
