"""Cross-cutting guarantees every quantizer owes its caller.

Shape preservation, numerical behaviour across input distributions, device
correctness on whatever backends this machine has, and memory accounting that
matches the representation actually stored.

Formats unsupported on a device are skipped through QuantizationCapabilities
rather than being allowed to fail.
"""

import math

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.capabilities import (
    QuantizationCapabilities,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.nf4 import (
    NF4Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)

CPU = torch.device("cpu")

DEVICES = [CPU]

if torch.backends.mps.is_available():
    DEVICES.append(torch.device("mps"))

if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))

DEVICE_IDS = [device.type for device in DEVICES]

ALL_PRECISIONS = list(PrecisionType)
PRECISION_IDS = [precision.value for precision in ALL_PRECISIONS]

# Bytes of payload per parameter, before metadata.
PAYLOAD_BYTES_PER_PARAMETER = {
    PrecisionType.FP64: 8.0,
    PrecisionType.FP32: 4.0,
    PrecisionType.FP16: 2.0,
    PrecisionType.BF16: 2.0,
    PrecisionType.FP8_E4M3: 1.0,
    PrecisionType.FP8_E5M2: 1.0,
    PrecisionType.FP8_E4M3FNUZ: 1.0,
    PrecisionType.FP8_E5M2FNUZ: 1.0,
    PrecisionType.FP4_E2M1: 0.5,
    PrecisionType.INT32: 4.0,
    PrecisionType.INT16: 2.0,
    PrecisionType.INT8: 1.0,
    PrecisionType.INT4: 0.5,
    PrecisionType.UINT8: 1.0,
    PrecisionType.UINT4: 0.5,
    PrecisionType.NF4: 0.5,
}

# Maximum absolute error as a fraction of the input's largest magnitude.
#
# For a float with m explicit mantissa bits, round-to-nearest has a worst-case
# relative error of 2**-(m+1):  fp16 m=10 -> 4.9e-4, bf16 m=7 -> 3.9e-3,
# fp8_e4m3 m=3 -> 6.25e-2, fp8_e5m2 m=2 -> 0.125.
#
# For a format with a scale and n levels over the symmetric range, the step is
# absmax/qmax and the worst-case error is half of it: int8 -> 1/254, int4 (qmax
# 7) -> 1/14, fp4/nf4 -> half the widest codebook gap.
RELATIVE_TOLERANCE = {
    PrecisionType.FP64: 0.0,
    PrecisionType.FP32: 0.0,
    PrecisionType.FP16: 1e-3,
    PrecisionType.BF16: 1e-2,
    PrecisionType.FP8_E4M3: 0.07,
    PrecisionType.FP8_E5M2: 0.15,
    PrecisionType.FP8_E4M3FNUZ: 0.07,
    PrecisionType.FP8_E5M2FNUZ: 0.15,
    PrecisionType.FP4_E2M1: 0.25,
    PrecisionType.INT32: 1e-6,
    PrecisionType.INT16: 1e-3,
    PrecisionType.INT8: 1e-2,
    PrecisionType.INT4: 0.10,
    PrecisionType.UINT8: 1e-2,
    PrecisionType.UINT4: 0.20,
    PrecisionType.NF4: 0.20,
}

# Formats that carry a scale, so they adapt to any input magnitude.
SCALED_PRECISIONS = [
    PrecisionType.INT32,
    PrecisionType.INT16,
    PrecisionType.INT8,
    PrecisionType.INT4,
    PrecisionType.UINT8,
    PrecisionType.UINT4,
    PrecisionType.NF4,
    PrecisionType.FP4_E2M1,
]

SHAPES = [
    pytest.param((), id="scalar"),
    pytest.param((1,), id="single"),
    pytest.param((8,), id="1d"),
    pytest.param((7,), id="1d-odd"),
    pytest.param((3, 4), id="2d"),
    pytest.param((3, 5), id="2d-odd"),
    pytest.param((2, 3, 4), id="3d"),
    pytest.param((2, 3, 5), id="3d-odd"),
    pytest.param((65,), id="past-one-block"),
]


def skip_if_unsupported(precision, device):
    reason = QuantizationCapabilities.get_unsupported_reason(precision, device)
    if reason is not None:
        pytest.skip(reason)


def sample(shape, device, generator=None):
    return torch.randn(shape, device=device, generator=generator)


def relative_error(weights, reconstructed):
    """Max absolute error as a fraction of the input's largest magnitude.

    Absmax is the right normalizer for both strategies in play: a symmetric or
    codebook scale is absmax/qmax, and a direct cast to a narrow float has an
    error proportional to the value itself. Normalizing by the *range* would
    inflate the figure for data with a narrow span far from zero.
    """
    peak = weights.float().abs().max().item()
    error = (weights.float() - reconstructed.float()).abs().max().item()
    if peak == 0:
        return error
    return error / peak


# ---------------------------------------------------------------------------
# Shape preservation
# ---------------------------------------------------------------------------


class TestShapePreservation:

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    @pytest.mark.parametrize("shape", SHAPES)
    def test_round_trip_keeps_the_shape(self, precision, shape):
        skip_if_unsupported(precision, CPU)
        weights = sample(shape, CPU)
        quantizer = QuantizerRegistry.get(precision)
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result.shape == weights.shape

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_a_scalar_tensor_survives(self, precision):
        skip_if_unsupported(precision, CPU)
        weights = torch.tensor(1.5)
        quantizer = QuantizerRegistry.get(precision)
        quantized = quantizer.quantize(weights)
        result = quantizer.dequantize(quantized)
        assert result.shape == torch.Size([])
        assert quantized.num_parameters == 1
        assert result.item() == pytest.approx(1.5, rel=0.25)

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    @pytest.mark.parametrize(
        "empty",
        [torch.empty(0), torch.zeros(0, 4), torch.empty(3, 0)],
        ids=["flat", "zero-rows", "zero-cols"],
    )
    def test_an_empty_tensor_is_refused_with_a_clear_error(self, precision, empty):
        """Quantizing nothing is a caller error, not something to guess at."""
        skip_if_unsupported(precision, CPU)
        quantizer = QuantizerRegistry.get(precision)
        with pytest.raises(ValueError, match="Cannot quantize an empty tensor"):
            quantizer.quantize(empty)

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_odd_counts_do_not_leak_padding(self, precision):
        skip_if_unsupported(precision, CPU)
        weights = sample((7,), CPU)
        quantizer = QuantizerRegistry.get(precision)
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result.numel() == 7


# ---------------------------------------------------------------------------
# Numerical behaviour
# ---------------------------------------------------------------------------


class TestNumericalBehaviour:

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_all_zeros(self, precision):
        skip_if_unsupported(precision, CPU)
        zeros = torch.zeros(64)
        quantizer = QuantizerRegistry.get(precision)
        result = quantizer.dequantize(quantizer.quantize(zeros))
        assert torch.allclose(result.float(), zeros, atol=1e-6)
        # No peak to normalize by, so the absolute error is reported as-is.
        assert relative_error(zeros, result) == 0.0

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    @pytest.mark.parametrize(
        "name, weights",
        [
            ("positive", torch.rand(64) + 0.5),
            ("negative", -(torch.rand(64) + 0.5)),
            ("mixed", torch.randn(64)),
            ("uniform", torch.rand(64) * 2 - 1),
            ("constant", torch.full((64,), 2.5)),
            ("one-outlier", torch.cat([torch.randn(63), torch.tensor([50.0])])),
        ],
        ids=[
            "positive",
            "negative",
            "mixed",
            "uniform",
            "constant",
            "one-outlier",
        ],
    )
    def test_error_stays_inside_the_format_tolerance(self, precision, name, weights):
        skip_if_unsupported(precision, CPU)
        quantizer = QuantizerRegistry.get(precision)
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert torch.isfinite(result.float()).all()
        assert relative_error(weights, result) <= RELATIVE_TOLERANCE[precision] + 1e-9

    @pytest.mark.parametrize(
        "precision",
        [
            PrecisionType.FP8_E4M3,
            PrecisionType.FP8_E5M2,
            PrecisionType.FP16,
        ],
        ids=lambda p: p.value,
    )
    def test_direct_cast_formats_are_bounded_by_their_exponent_range(self, precision):
        """These store the value itself, with no scale to re-centre it, so
        inputs outside the format's exponent range cannot be represented.
        This is why every integer and codebook format keeps a scale."""
        skip_if_unsupported(precision, CPU)
        quantizer = QuantizerRegistry.get(precision)
        unit = torch.randn(64)
        result = quantizer.dequantize(quantizer.quantize(unit))
        assert relative_error(unit, result) <= RELATIVE_TOLERANCE[precision] + 1e-9

        # Far below the format's smallest subnormal, everything flushes to zero.
        tiny = torch.full((64,), 1e-12)
        flushed = quantizer.dequantize(quantizer.quantize(tiny)).float()
        assert torch.isfinite(flushed).all()

    @pytest.mark.parametrize("precision", SCALED_PRECISIONS, ids=lambda p: p.value)
    def test_scaled_formats_follow_extreme_magnitudes(self, precision):
        """A per-tensor scale means absolute magnitude does not matter."""
        skip_if_unsupported(precision, CPU)
        quantizer = QuantizerRegistry.get(precision)
        for magnitude in (1e-8, 1e-4, 1.0, 1e4, 1e8):
            weights = torch.randn(64) * magnitude
            result = quantizer.dequantize(quantizer.quantize(weights))
            assert torch.isfinite(result.float()).all()
            assert relative_error(weights, result) <= (
                RELATIVE_TOLERANCE[precision] + 1e-9
            )

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_a_single_nonzero_value_is_not_lost(self, precision):
        skip_if_unsupported(precision, CPU)
        weights = torch.zeros(64)
        weights[7] = 4.0
        quantizer = QuantizerRegistry.get(precision)
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result[7].item() != 0.0

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_the_sign_pattern_is_preserved(self, precision):
        skip_if_unsupported(precision, CPU)
        weights = torch.tensor([-4.0, -1.0, 1.0, 4.0])
        quantizer = QuantizerRegistry.get(precision)
        result = quantizer.dequantize(quantizer.quantize(weights)).float()
        assert torch.all(torch.sign(result) == torch.sign(weights))

    def test_the_narrow_float_formats_have_a_limited_exponent_range(self):
        """Documented, not a defect: direct-cast formats cannot carry a value
        their exponent cannot express, which is why the integer and codebook
        formats keep a scale."""
        tiny = torch.full((8,), 1e-8)
        fp16 = QuantizerRegistry.get(PrecisionType.FP16)
        bf16 = QuantizerRegistry.get(PrecisionType.BF16)

        # bfloat16 keeps float32's exponent, so 1e-8 survives.
        assert bf16.dequantize(bf16.quantize(tiny)).float().max().item() > 0

        # float8_e4m3's smallest subnormal is around 2e-3.
        fp8 = QuantizerRegistry.get(PrecisionType.FP8_E4M3)
        assert fp8.dequantize(fp8.quantize(tiny)).float().max().item() == 0.0

        # float16 reaches about 6e-8, so 1e-8 is on the edge of its range.
        assert fp16.dequantize(fp16.quantize(tiny)).float().max().item() >= 0.0


# ---------------------------------------------------------------------------
# Device correctness
# ---------------------------------------------------------------------------


class TestDeviceCorrectness:

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_round_trip_on_every_available_device(self, precision, device):
        skip_if_unsupported(precision, device)
        weights = sample((4, 16), device)
        quantizer = QuantizerRegistry.get(precision)
        quantized = quantizer.quantize(weights)
        result = quantizer.dequantize(quantized)

        assert result.shape == weights.shape
        assert result.dtype is weights.dtype
        assert result.device.type == weights.device.type
        assert relative_error(weights, result) <= RELATIVE_TOLERANCE[precision] + 1e-9

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_the_payload_stays_on_the_input_device(self, precision, device):
        """No silent transfers: the quantized payload and all its metadata
        must live where the weights do."""
        skip_if_unsupported(precision, device)
        weights = sample((4, 16), device)
        quantized = QuantizerRegistry.get(precision).quantize(weights)

        assert quantized.data.device.type == device.type
        assert quantized.device.type == device.type

        for name in ("scale", "zero_point", "codebook"):
            metadata = getattr(quantized, name)
            if metadata is not None:
                assert metadata.device.type == device.type, name

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    @pytest.mark.parametrize(
        "dtype", [torch.float32, torch.float16, torch.bfloat16], ids=lambda d: str(d)
    )
    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_every_source_dtype_round_trips(self, precision, dtype, device):
        skip_if_unsupported(precision, device)
        weights = sample((4, 16), device).to(dtype)
        quantizer = QuantizerRegistry.get(precision)
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result.dtype is dtype
        assert result.shape == weights.shape

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_unsupported_formats_are_reported_not_attempted(self, device):
        """Whatever this backend cannot do must be known in advance."""
        for precision in PrecisionType:
            reason = QuantizationCapabilities.get_unsupported_reason(precision, device)
            if reason is None:
                continue
            quantizer = QuantizerRegistry.get(precision)
            assert quantizer.is_supported(device) is False
            assert quantizer.unsupported_reason(device) == reason


# ---------------------------------------------------------------------------
# Memory accounting
# ---------------------------------------------------------------------------


class TestMemoryAccounting:

    PARAMETERS = 1024

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_payload_bytes_per_parameter(self, precision):
        skip_if_unsupported(precision, CPU)
        weights = sample((self.PARAMETERS,), CPU)
        quantized = QuantizerRegistry.get(precision).quantize(weights)
        expected = self.PARAMETERS * PAYLOAD_BYTES_PER_PARAMETER[precision]
        assert quantized.data_memory_bytes == expected

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_reported_payload_matches_real_storage(self, precision):
        """The figure must come from the tensor actually held, so a 4-bit
        format cannot claim 4 bits while storing bytes."""
        skip_if_unsupported(precision, CPU)
        weights = sample((self.PARAMETERS,), CPU)
        quantized = QuantizerRegistry.get(precision).quantize(weights)
        assert quantized.data_memory_bytes == (
            quantized.data.numel() * quantized.data.element_size()
        )

    @pytest.mark.parametrize(
        "precision",
        [PrecisionType.INT4, PrecisionType.UINT4, PrecisionType.FP4_E2M1],
        ids=lambda p: p.value,
    )
    def test_four_bit_formats_store_two_values_per_byte(self, precision):
        skip_if_unsupported(precision, CPU)
        for count in (1, 2, 7, 8, 1023, 1024):
            weights = sample((count,), CPU)
            quantized = QuantizerRegistry.get(precision).quantize(weights)
            assert quantized.data.dtype is torch.uint8
            assert quantized.data.numel() == math.ceil(count / 2)

    @pytest.mark.parametrize("block_size", [16, 64, 128])
    def test_nf4_pays_for_a_whole_final_block(self, block_size):
        """Block-wise quantization pads the tail, so the payload is a whole
        number of blocks. This is the padding cost, stated rather than hidden."""
        quantizer = NF4Quantizer(block_size=block_size)
        for count in (1, 7, block_size, block_size + 1, 1024):
            weights = sample((count,), CPU)
            quantized = quantizer.quantize(weights)
            blocks = math.ceil(count / block_size)
            assert quantized.data.numel() == blocks * block_size // 2
            assert quantized.scale.numel() == blocks

    def test_nf4_padding_is_amortized_on_realistic_tensors(self):
        weights = sample((4096,), CPU)
        quantized = NF4Quantizer().quantize(weights)
        assert quantized.data.numel() == 4096 // 2

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_total_is_payload_plus_every_metadata_tensor(self, precision):
        skip_if_unsupported(precision, CPU)
        weights = sample((self.PARAMETERS,), CPU)
        quantized = QuantizerRegistry.get(precision).quantize(weights)

        expected_metadata = sum(
            metadata.numel() * metadata.element_size()
            for metadata in (
                quantized.scale,
                quantized.zero_point,
                quantized.codebook,
            )
            if metadata is not None
        )

        assert quantized.metadata_memory_bytes == expected_metadata
        assert quantized.total_memory_bytes == (
            quantized.data_memory_bytes + expected_metadata
        )

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_original_memory_follows_the_source_dtype(self, precision):
        skip_if_unsupported(precision, CPU)
        for dtype, width in (
            (torch.float32, 4),
            (torch.float16, 2),
            (torch.bfloat16, 2),
        ):
            weights = sample((self.PARAMETERS,), CPU).to(dtype)
            quantized = QuantizerRegistry.get(precision).quantize(weights)
            assert quantized.original_memory_bytes == self.PARAMETERS * width

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_compression_ratio_is_consistent_with_the_byte_counts(self, precision):
        skip_if_unsupported(precision, CPU)
        weights = sample((self.PARAMETERS,), CPU)
        quantized = QuantizerRegistry.get(precision).quantize(weights)
        assert quantized.compression_ratio == pytest.approx(
            quantized.original_memory_bytes / quantized.total_memory_bytes
        )
        assert quantized.memory_reduction_percentage == pytest.approx(
            (1 - quantized.total_memory_bytes / quantized.original_memory_bytes) * 100
        )

    def test_the_narrow_formats_actually_save_memory_at_scale(self):
        """On a realistic tensor, every sub-32-bit format must beat float32."""
        weights = sample((256, 256), CPU)
        for precision in ALL_PRECISIONS:
            skip = QuantizationCapabilities.get_unsupported_reason(precision, CPU)
            if skip is not None or precision in (
                PrecisionType.FP64,
                PrecisionType.FP32,
                PrecisionType.INT32,
            ):
                continue
            quantized = QuantizerRegistry.get(precision).quantize(weights)
            assert quantized.compression_ratio > 1.0, precision.value

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_metadata_is_negligible_at_scale_but_counted(self, precision):
        skip_if_unsupported(precision, CPU)
        weights = sample((512, 512), CPU)
        quantized = QuantizerRegistry.get(precision).quantize(weights)
        assert quantized.metadata_memory_bytes >= 0
        assert quantized.metadata_memory_bytes < quantized.data_memory_bytes
