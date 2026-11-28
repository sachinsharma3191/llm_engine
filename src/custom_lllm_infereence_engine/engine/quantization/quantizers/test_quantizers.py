"""100% statement + branch coverage for the concrete quantizers.

Covers bf16, fp16, fp32, fp64, fp4, fp8, int4, int8, int16, int32, nf4,
uint4 and uint8.
"""

import math

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.capabilities import (
    QuantizationCapabilities,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.bf16 import (
    BF16Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.fp4 import (
    FP4Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.fp8 import (
    FP8Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.fp16 import (
    FP16Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.fp32 import (
    FP32Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.fp64 import (
    FP64Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.int4 import (
    INT4Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.int8 import (
    INT8Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.int16 import (
    INT16Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.int32 import (
    INT32Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.nf4 import (
    NF4Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.tensor import (
    QuantizedTensor,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.uint4 import (
    UINT4Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.uint8 import (
    UINT8Quantizer,
)

FP8_PRECISIONS = [
    PrecisionType.FP8_E4M3,
    PrecisionType.FP8_E5M2,
    PrecisionType.FP8_E4M3FNUZ,
    PrecisionType.FP8_E5M2FNUZ,
]

# factory, precision, stored dtype, max absolute reconstruction error
LOSSLESS = [
    (FP64Quantizer, PrecisionType.FP64, torch.float64, 0.0),
    (FP32Quantizer, PrecisionType.FP32, torch.float32, 0.0),
]

LOSSY = [
    (FP16Quantizer, PrecisionType.FP16, torch.float16, 0.01),
    (BF16Quantizer, PrecisionType.BF16, torch.bfloat16, 0.05),
    (INT32Quantizer, PrecisionType.INT32, torch.int32, 0.001),
    (INT16Quantizer, PrecisionType.INT16, torch.int16, 0.001),
    (INT8Quantizer, PrecisionType.INT8, torch.int8, 0.05),
    (UINT8Quantizer, PrecisionType.UINT8, torch.uint8, 0.05),
    (INT4Quantizer, PrecisionType.INT4, torch.uint8, 0.5),
    (UINT4Quantizer, PrecisionType.UINT4, torch.uint8, 0.5),
    (NF4Quantizer, PrecisionType.NF4, torch.uint8, 0.5),
]

ALL_WORKING = LOSSLESS + LOSSY

IDS = [factory.__name__ for factory, *_ in ALL_WORKING]


@pytest.fixture
def weights():
    torch.manual_seed(0)
    return torch.randn(8, 16)


class TestEveryQuantizer:

    @pytest.mark.parametrize("factory, precision, dtype, tol", ALL_WORKING, ids=IDS)
    def test_declares_its_precision(self, factory, precision, dtype, tol):
        assert factory().precision is precision

    @pytest.mark.parametrize("factory, precision, dtype, tol", ALL_WORKING, ids=IDS)
    def test_stores_the_expected_dtype(self, factory, precision, dtype, tol, weights):
        assert factory().quantize(weights).data.dtype is dtype

    @pytest.mark.parametrize("factory, precision, dtype, tol", ALL_WORKING, ids=IDS)
    def test_round_trip_preserves_shape_and_dtype(
        self, factory, precision, dtype, tol, weights
    ):
        quantizer = factory()
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result.shape == weights.shape
        assert result.dtype is weights.dtype

    @pytest.mark.parametrize("factory, precision, dtype, tol", ALL_WORKING, ids=IDS)
    def test_round_trip_error_is_bounded(self, factory, precision, dtype, tol, weights):
        quantizer = factory()
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert (weights - result.float()).abs().max().item() <= tol

    @pytest.mark.parametrize("factory, precision, dtype, tol", ALL_WORKING, ids=IDS)
    def test_round_trip_is_finite(self, factory, precision, dtype, tol, weights):
        quantizer = factory()
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert torch.isfinite(result.float()).all()

    @pytest.mark.parametrize("factory, precision, dtype, tol", ALL_WORKING, ids=IDS)
    @pytest.mark.parametrize(
        "shape", [(1,), (2,), (7,), (3, 5), (64,), (65,), (2, 3, 4), (1, 1)]
    )
    def test_handles_awkward_shapes(self, factory, precision, dtype, tol, shape):
        torch.manual_seed(1)
        tensor = torch.randn(*shape)
        quantizer = factory()
        result = quantizer.dequantize(quantizer.quantize(tensor))
        assert result.shape == tensor.shape

    @pytest.mark.parametrize("factory, precision, dtype, tol", ALL_WORKING, ids=IDS)
    def test_all_zero_input_round_trips(self, factory, precision, dtype, tol):
        zeros = torch.zeros(3, 5)
        quantizer = factory()
        result = quantizer.dequantize(quantizer.quantize(zeros))
        assert torch.allclose(result.float(), zeros, atol=1e-5)

    @pytest.mark.parametrize("factory, precision, dtype, tol", ALL_WORKING, ids=IDS)
    def test_constant_input_round_trips(self, factory, precision, dtype, tol):
        constant = torch.full((16,), 2.0)
        quantizer = factory()
        result = quantizer.dequantize(quantizer.quantize(constant))
        assert torch.allclose(result.float(), constant, atol=0.1)

    @pytest.mark.parametrize("factory, precision, dtype, tol", ALL_WORKING, ids=IDS)
    def test_inherits_the_input_guards(self, factory, precision, dtype, tol):
        quantizer = factory()
        with pytest.raises(TypeError):
            quantizer.quantize([1.0, 2.0])
        with pytest.raises(ValueError):
            quantizer.quantize(torch.empty(0))

    @pytest.mark.parametrize("factory, precision, dtype, tol", ALL_WORKING, ids=IDS)
    def test_evaluate_reports_the_precision(
        self, factory, precision, dtype, tol, weights
    ):
        quantizer = factory()
        report = quantizer.evaluate(weights, quantizer.quantize(weights))
        assert report["precision"] == precision.value
        assert report["max_error"] <= tol

    @pytest.mark.parametrize(
        "factory, precision, dtype, tol", LOSSLESS, ids=["fp64", "fp32"]
    )
    def test_lossless_formats_reconstruct_exactly(
        self, factory, precision, dtype, tol, weights
    ):
        quantizer = factory()
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert torch.equal(result, weights)


class TestPassthroughQuantizers:

    @pytest.mark.parametrize(
        "factory, dtype",
        [
            (FP64Quantizer, torch.float64),
            (FP32Quantizer, torch.float32),
            (FP16Quantizer, torch.float16),
            (BF16Quantizer, torch.bfloat16),
        ],
    )
    def test_no_scale_or_zero_point_is_stored(self, factory, dtype, weights):
        quantized = factory().quantize(weights)
        assert quantized.scale is None
        assert quantized.zero_point is None
        assert quantized.metadata_memory_bytes == 0

    def test_a_same_dtype_cast_aliases_rather_than_copies(self, weights):
        """Deliberate: FP32Quantizer on a float32 input has nothing to convert,
        and torch returns the same tensor. It avoids a pointless copy, but the
        payload is a view, so mutating the source also changes it."""
        quantized = FP32Quantizer().quantize(weights)
        assert quantized.data.data_ptr() == weights.data_ptr()

    def test_a_differing_dtype_cast_allocates(self, weights):
        quantized = FP16Quantizer().quantize(weights)
        assert quantized.data.data_ptr() != weights.data_ptr()

    def test_fp64_expands_a_float32_input(self, weights):
        assert FP64Quantizer().quantize(weights).compression_ratio == 0.5

    def test_fp32_is_a_no_op_in_memory(self, weights):
        assert FP32Quantizer().quantize(weights).compression_ratio == 1.0

    @pytest.mark.parametrize("factory", [FP16Quantizer, BF16Quantizer])
    def test_sixteen_bit_formats_halve_the_payload(self, factory, weights):
        assert factory().quantize(weights).compression_ratio == 2.0

    def test_bf16_trades_precision_for_range(self, weights):
        """bfloat16 keeps float32's exponent, so large values survive."""
        large = torch.tensor([1e30])
        result = BF16Quantizer().dequantize(BF16Quantizer().quantize(large))
        assert torch.isfinite(result).all()

    def test_fp16_overflows_where_bf16_does_not(self):
        large = torch.tensor([1e30])
        result = FP16Quantizer().dequantize(FP16Quantizer().quantize(large))
        assert torch.isinf(result).all()

    def test_fp64_preserves_a_float64_source_exactly(self):
        """FP64 overrides the template's float32 encoding dtype.

        Every other format encodes from float32, which is ample for codes
        that are integers or 8-bit floats. FP64 stores something wider, so
        encoding from float32 would narrow the source on the way in and the
        format could not be lossless. 1/3 is not representable in either
        width, so it detects the narrowing.
        """
        weights = torch.tensor([1 / 3], dtype=torch.float64)
        quantizer = FP64Quantizer()
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result.dtype is torch.float64
        assert result.item() == weights.item()
        assert torch.equal(result, weights)

    def test_fp64_declares_float64_as_its_encoding_dtype(self):
        assert FP64Quantizer()._encoding_dtype(
            torch.zeros(1, dtype=torch.float32)
        ) is torch.float64

    def test_every_other_format_still_encodes_from_float32(self):
        """The override is FP64's alone; nothing else widens."""
        for factory in (FP32Quantizer, FP16Quantizer, BF16Quantizer, INT8Quantizer):
            assert factory()._encoding_dtype(
                torch.zeros(1, dtype=torch.float64)
            ) is torch.float32

    def test_fp32_still_narrows_a_float64_source(self):
        """The counterpart: FP32 is lossless from float32, not from float64."""
        weights = torch.tensor([1 / 3], dtype=torch.float64)
        quantizer = FP32Quantizer()
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result.dtype is torch.float64
        assert result.item() != weights.item()
        assert result.item() == pytest.approx(weights.item(), abs=1e-7)


class TestSymmetricIntegerQuantizers:

    @pytest.mark.parametrize(
        "factory, dtype",
        [
            (INT8Quantizer, torch.int8),
            (INT16Quantizer, torch.int16),
            (INT32Quantizer, torch.int32),
        ],
    )
    def test_a_scale_but_no_zero_point(self, factory, dtype, weights):
        quantized = factory().quantize(weights)
        assert quantized.scale is not None
        assert quantized.zero_point is None
        assert quantized.data.dtype is dtype

    @pytest.mark.parametrize(
        "factory, bits",
        [(INT8Quantizer, 8), (INT16Quantizer, 16), (INT32Quantizer, 32)],
    )
    def test_values_fit_the_signed_width(self, factory, bits, weights):
        qmax = 2 ** (bits - 1) - 1
        data = factory().quantize(weights).data
        assert data.min().item() >= -qmax
        assert data.max().item() <= qmax

    def test_wider_integers_are_more_accurate(self, weights):
        def error(factory):
            quantizer = factory()
            result = quantizer.dequantize(quantizer.quantize(weights))
            return (weights - result).abs().max().item()

        assert error(INT16Quantizer) < error(INT8Quantizer)

    def test_int8_quarters_a_float32_payload(self, weights):
        quantized = INT8Quantizer().quantize(weights)
        assert quantized.data_memory_bytes == weights.numel()
        assert quantized.compression_ratio > 3.5

    def test_the_scale_is_a_scalar(self, weights):
        assert INT8Quantizer().quantize(weights).scale.numel() == 1

    def test_symmetry_is_preserved(self):
        """Negating the input negates the reconstruction."""
        weights = torch.randn(32)
        quantizer = INT8Quantizer()
        positive = quantizer.dequantize(quantizer.quantize(weights))
        negative = quantizer.dequantize(quantizer.quantize(-weights))
        assert torch.allclose(positive, -negative, atol=1e-6)


class TestUint8Quantizer:

    def test_stores_a_scale_and_a_zero_point(self, weights):
        quantized = UINT8Quantizer().quantize(weights)
        assert quantized.scale is not None
        assert quantized.zero_point is not None

    def test_values_fit_the_unsigned_byte(self, weights):
        data = UINT8Quantizer().quantize(weights).data
        assert data.min().item() >= 0
        assert data.max().item() <= 255

    def test_reconstruction_is_accurate(self, weights):
        """Regression: this reconstructed garbage while dequantize() added the
        zero point instead of subtracting it."""
        quantizer = UINT8Quantizer()
        result = quantizer.dequantize(quantizer.quantize(weights))
        span = (weights.max() - weights.min()).item()
        assert (weights - result).abs().max().item() < span / 100

    def test_handles_an_all_positive_range(self):
        """The range is extended down to zero, so resolution is spent on the
        unused gap; the error still stays within half a quantization step."""
        weights = torch.rand(64) + 5.0
        quantizer = UINT8Quantizer()
        quantized = quantizer.quantize(weights)
        result = quantizer.dequantize(quantized)
        half_step = quantized.scale.item() / 2
        assert (weights - result).abs().max().item() <= half_step + 1e-6

    def test_an_offset_range_is_no_longer_collapsed(self):
        """Regression: every value used to clamp to one end of the range."""
        weights = torch.rand(64) + 5.0
        quantizer = UINT8Quantizer()
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result.min().item() > 4.0
        assert result.max().item() < 7.0

    def test_handles_an_all_negative_range(self):
        weights = -torch.rand(64) - 5.0
        quantizer = UINT8Quantizer()
        quantized = quantizer.quantize(weights)
        result = quantizer.dequantize(quantized)
        half_step = quantized.scale.item() / 2
        assert (weights - result).abs().max().item() <= half_step + 1e-6


class TestPackedFourBitQuantizers:

    @pytest.mark.parametrize("factory", [INT4Quantizer, UINT4Quantizer, NF4Quantizer])
    def test_payload_is_packed_bytes(self, factory, weights):
        quantized = factory().quantize(weights)
        assert quantized.data.dtype is torch.uint8
        assert quantized.data.numel() == math.ceil(weights.numel() / 2)

    @pytest.mark.parametrize("factory", [INT4Quantizer, UINT4Quantizer, NF4Quantizer])
    def test_compression_beats_four_to_one(self, factory):
        """On a tensor large enough to amortize the fixed codebook cost."""
        weights = torch.randn(4096)
        assert factory().quantize(weights).compression_ratio > 4.0

    def test_the_nf4_codebook_dominates_tiny_tensors(self, weights):
        """128 parameters: 64 payload bytes against 64 codebook bytes."""
        quantized = NF4Quantizer().quantize(weights)
        assert quantized.compression_ratio < 4.0
        assert quantized.metadata_memory_bytes > quantized.data_memory_bytes / 2

    @pytest.mark.parametrize("factory", [INT4Quantizer, UINT4Quantizer, NF4Quantizer])
    def test_an_odd_element_count_round_trips(self, factory):
        weights = torch.randn(3, 5)
        quantizer = factory()
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result.shape == (3, 5)

    def test_int4_discards_the_padding_on_the_way_back(self):
        weights = torch.randn(7)
        quantizer = INT4Quantizer()
        quantized = quantizer.quantize(weights)
        assert quantized.data.numel() == 4
        assert quantizer.dequantize(quantized).numel() == 7

    def test_int4_values_span_the_signed_nibble(self):
        weights = torch.linspace(-1.0, 1.0, 64)
        quantizer = INT4Quantizer()
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert (weights - result).abs().max().item() < 0.1

    def test_uint4_subtracts_its_zero_point(self):
        weights = torch.rand(64) + 10.0
        quantizer = UINT4Quantizer()
        quantized = quantizer.quantize(weights)
        assert quantized.zero_point is not None
        result = quantizer.dequantize(quantized)
        half_step = quantized.scale.item() / 2
        assert (weights - result).abs().max().item() <= half_step + 1e-6

    def test_int4_keeps_no_zero_point(self, weights):
        assert INT4Quantizer().quantize(weights).zero_point is None


class TestNf4Quantizer:

    def test_default_block_size(self):
        assert NF4Quantizer().block_size == 64

    def test_custom_block_size(self):
        assert NF4Quantizer(block_size=16).block_size == 16

    @pytest.mark.parametrize("block_size", [0, -1, -64])
    def test_non_positive_block_size_rejected(self, block_size):
        with pytest.raises(ValueError, match="block_size must be positive"):
            NF4Quantizer(block_size=block_size)

    def test_the_codebook_is_a_sorted_sixteen_entry_table(self):
        codebook = NF4Quantizer.CODEBOOK
        assert len(codebook) == 16
        assert codebook == sorted(codebook)
        assert codebook[0] == -1.0
        assert codebook[-1] == 1.0
        assert 0.0 in codebook

    def test_one_scale_per_block_when_aligned(self):
        quantized = NF4Quantizer(block_size=4).quantize(torch.randn(8))
        assert quantized.scale.numel() == 2

    def test_an_unaligned_tensor_is_padded_into_a_whole_block(self):
        quantized = NF4Quantizer(block_size=4).quantize(torch.randn(7))
        assert quantized.scale.numel() == 2

    @pytest.mark.parametrize(
        "count, block_size, blocks",
        [(64, 64, 1), (65, 64, 2), (10, 64, 1), (128, 64, 2), (8, 4, 2)],
    )
    def test_block_count(self, count, block_size, blocks):
        quantized = NF4Quantizer(block_size=block_size).quantize(torch.randn(count))
        assert quantized.scale.numel() == blocks

    def test_padding_does_not_leak_into_the_result(self):
        weights = torch.randn(7)
        quantizer = NF4Quantizer(block_size=4)
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result.numel() == 7

    def test_a_constant_block_is_reconstructed_exactly(self):
        """The codebook contains 1.0, so a block whose values all equal its
        own peak needs no interpolation."""
        weights = torch.full((4,), 2.0)
        quantizer = NF4Quantizer(block_size=4)
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert torch.allclose(result, weights, atol=1e-6)

    def test_an_all_zero_block_avoids_dividing_by_its_scale(self):
        weights = torch.zeros(8)
        quantizer = NF4Quantizer(block_size=4)
        quantized = quantizer.quantize(weights)
        assert torch.all(quantized.scale == 1.0)
        result = quantizer.dequantize(quantized)
        assert torch.isfinite(result).all()
        assert torch.allclose(result, weights)

    def test_mixed_zero_and_nonzero_blocks(self):
        weights = torch.cat([torch.zeros(4), torch.full((4,), 3.0)])
        quantizer = NF4Quantizer(block_size=4)
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert torch.allclose(result, weights, atol=1e-5)

    def test_per_block_scales_beat_a_single_global_scale(self):
        """One tiny block next to one huge block is where blockwise wins."""
        weights = torch.cat([torch.randn(64) * 0.001, torch.randn(64) * 100.0])
        blockwise = NF4Quantizer(block_size=64)
        global_scale = NF4Quantizer(block_size=128)

        def error(quantizer):
            result = quantizer.dequantize(quantizer.quantize(weights))
            return (weights[:64] - result[:64]).abs().max().item()

        assert error(blockwise) < error(global_scale)

    def test_metadata_grows_with_the_block_count(self, weights):
        fine = NF4Quantizer(block_size=16).quantize(weights)
        coarse = NF4Quantizer(block_size=64).quantize(weights)
        assert fine.metadata_memory_bytes > coarse.metadata_memory_bytes
        assert fine.compression_ratio < coarse.compression_ratio

    def test_a_block_size_larger_than_the_tensor(self):
        weights = torch.randn(10)
        quantizer = NF4Quantizer(block_size=256)
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result.shape == (10,)

    def test_two_dimensional_input(self):
        weights = torch.randn(8, 8)
        quantizer = NF4Quantizer(block_size=16)
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result.shape == (8, 8)

    def test_decoding_does_not_depend_on_the_decoder_block_size(self):
        """Regression: dequantize() read self.block_size, so a tensor packed
        by one instance was mis-decoded by a differently configured one. The
        block size is recoverable from the payload and the scale count."""
        weights = torch.randn(100)
        packed = NF4Quantizer(block_size=16).quantize(weights)

        by_default = NF4Quantizer().dequantize(packed)
        by_match = NF4Quantizer(block_size=16).dequantize(packed)

        assert torch.equal(by_default, by_match)
        assert by_default.shape == weights.shape

    def test_the_codebook_table_is_shared_between_instances(self):
        """The registry returns a fresh quantizer per call, so the device
        tables must not be rebuilt per instance."""
        device = torch.device("cpu")
        assert NF4Quantizer().codebook(device) is NF4Quantizer(block_size=16).codebook(
            device
        )

    def test_keeps_no_zero_point(self, weights):
        assert NF4Quantizer().quantize(weights).zero_point is None

    def test_the_codebook_is_not_uniformly_spaced(self):
        """The defining property: NF4 is normal-quantile spaced, so it must not
        be a linear ramp. Linear INT4 levels would be equally spaced."""
        levels = NF4Quantizer.CODEBOOK
        gaps = [b - a for a, b in zip(levels, levels[1:])]

        assert max(gaps) > 2 * min(gaps)

        # Dense near zero, sparse at the tails, which is where the normal
        # distribution puts its mass.
        middle = gaps[len(gaps) // 2]
        assert middle < gaps[0]
        assert middle < gaps[-1]

    def test_the_codebook_is_symmetric_in_its_extremes(self):
        assert NF4Quantizer.CODEBOOK[0] == -NF4Quantizer.CODEBOOK[-1]

    def test_beats_uniform_int4_on_normal_data(self):
        """NF4's codebook is tuned for normally distributed weights."""
        torch.manual_seed(0)
        weights = torch.randn(1024)

        def mean_error(quantizer):
            result = quantizer.dequantize(quantizer.quantize(weights))
            return (weights - result).abs().mean().item()

        assert mean_error(NF4Quantizer(block_size=64)) < mean_error(INT4Quantizer())


class TestFp8Quantizer:

    @pytest.mark.parametrize("precision", FP8_PRECISIONS)
    def test_accepts_every_fp8_variant(self, precision):
        assert FP8Quantizer(precision).precision is precision

    def test_defaults_to_e4m3(self):
        assert FP8Quantizer().precision is PrecisionType.FP8_E4M3

    @pytest.mark.parametrize(
        "precision",
        [
            PrecisionType.FP32,
            PrecisionType.FP16,
            PrecisionType.INT8,
            PrecisionType.NF4,
            PrecisionType.FP4_E2M1,
        ],
    )
    def test_rejects_a_non_fp8_precision(self, precision):
        with pytest.raises(ValueError, match="Invalid FP8 precision"):
            FP8Quantizer(precision)

    def test_rejection_message_names_the_precision(self):
        """Mixin enums format as PrecisionType.FP32, not as their value."""
        with pytest.raises(ValueError) as exc:
            FP8Quantizer(PrecisionType.FP32)
        assert "FP32" in str(exc.value)

    @pytest.mark.parametrize("precision", FP8_PRECISIONS)
    def test_stores_the_matching_torch_dtype(self, precision, weights):
        quantized = FP8Quantizer(precision).quantize(weights)
        assert quantized.data.dtype is precision.dtype

    @pytest.mark.parametrize("precision", FP8_PRECISIONS)
    def test_round_trip(self, precision, weights):
        quantizer = FP8Quantizer(precision)
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result.shape == weights.shape
        assert (weights - result).abs().max().item() < 0.5

    @pytest.mark.parametrize("precision", FP8_PRECISIONS)
    def test_quarters_the_payload(self, precision, weights):
        assert FP8Quantizer(precision).quantize(weights).compression_ratio == 4.0

    def test_no_scale_or_zero_point(self, weights):
        quantized = FP8Quantizer().quantize(weights)
        assert quantized.scale is None
        assert quantized.zero_point is None

    def test_e4m3_is_more_precise_than_e5m2(self, weights):
        def error(precision):
            quantizer = FP8Quantizer(precision)
            result = quantizer.dequantize(quantizer.quantize(weights))
            return (weights - result).abs().max().item()

        assert error(PrecisionType.FP8_E4M3) < error(PrecisionType.FP8_E5M2)

    def test_a_torch_build_without_the_dtype_falls_back_to_software(
        self, monkeypatch, weights
    ):
        """A build with no FP8 dtype is no longer a failure.

        It used to raise: the quantizer could only cast into the native
        dtype. The software codec derives the format from its bit layout
        rather than from torch, so the only thing a missing dtype changes is
        which representation the payload comes back in.
        """
        reference = FP8Quantizer(PrecisionType.FP8_E4M3).quantize(weights)

        # What a build without FP8 actually looks like: the dtype is simply
        # not an attribute of torch.
        monkeypatch.delattr(torch, "float8_e4m3fn")
        QuantizationCapabilities.clear_cache()

        quantizer = FP8Quantizer(PrecisionType.FP8_E4M3)
        quantized = quantizer.quantize(weights)

        assert quantized.data.dtype is torch.uint8
        assert quantizer.implementation_for(weights.device) == "emulated"

        # The same bytes the native kernel produced, not merely similar
        # values.
        assert torch.equal(quantized.data, reference.data.view(torch.uint8))

    def test_the_software_fallback_reconstructs_identically(
        self, monkeypatch, weights
    ):
        native = FP8Quantizer(PrecisionType.FP8_E5M2)
        expected = native.dequantize(native.quantize(weights))

        monkeypatch.delattr(torch, "float8_e5m2")
        QuantizationCapabilities.clear_cache()

        emulated = FP8Quantizer(PrecisionType.FP8_E5M2)
        result = emulated.dequantize(emulated.quantize(weights))

        assert torch.equal(result, expected)


def e2m1_from_bits(code: int) -> float:
    """E2M1 decoded straight from its bit layout, independently of the table.

    1 sign bit, 2 exponent bits, 1 mantissa bit; exponent 0 is the subnormal
    range and the exponent bias is 1.
    """
    sign = -1.0 if code & 0b1000 else 1.0
    exponent = (code >> 1) & 0b11
    mantissa = code & 0b1

    if exponent == 0:
        return sign * 0.5 * mantissa

    return sign * (2.0 ** (exponent - 1)) * (1.0 + 0.5 * mantissa)


class TestFp4Codebook:

    def test_decode_table_matches_the_e2m1_bit_layout(self):
        for code in range(16):
            assert FP4Quantizer.DECODE[code] == pytest.approx(e2m1_from_bits(code))

    def test_the_sixteen_codes_cover_fifteen_distinct_values(self):
        assert len(FP4Quantizer.DECODE) == 16
        assert len(set(FP4Quantizer.DECODE)) == 15  # +0 and -0 coincide

    def test_representable_magnitudes(self):
        magnitudes = sorted({abs(v) for v in FP4Quantizer.DECODE})
        assert magnitudes == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

    def test_the_encoding_table_is_ascending_and_consistent(self):
        assert FP4Quantizer.VALUES == sorted(FP4Quantizer.VALUES)
        assert len(FP4Quantizer.VALUES) == len(FP4Quantizer.CODES) == 15
        for value, code in zip(FP4Quantizer.VALUES, FP4Quantizer.CODES):
            assert FP4Quantizer.DECODE[code] == pytest.approx(value)

    def test_max_magnitude_matches_the_table(self):
        assert FP4Quantizer.MAX_MAGNITUDE == max(FP4Quantizer.DECODE)


class TestFp4Quantizer:

    def test_declares_its_precision(self):
        assert FP4Quantizer().precision is PrecisionType.FP4_E2M1

    def test_is_software_emulated(self):
        assert FP4Quantizer().implementation == "emulated"

    def test_requires_only_the_packing_dtypes(self):
        assert FP4Quantizer().required_dtypes() == ("uint8", "int16")

    def test_payload_is_packed_two_codes_per_byte(self, weights):
        quantized = FP4Quantizer().quantize(weights)
        assert quantized.data.dtype is torch.uint8
        assert quantized.data.numel() == math.ceil(weights.numel() / 2)

    def test_stores_the_decode_table_as_metadata(self, weights):
        quantized = FP4Quantizer().quantize(weights)
        assert quantized.codebook is not None
        assert quantized.codebook.numel() == 16
        assert quantized.metadata_memory_bytes >= 16 * 4

    def test_round_trip_preserves_shape_and_dtype(self, weights):
        quantizer = FP4Quantizer()
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result.shape == weights.shape
        assert result.dtype is weights.dtype

    def test_exactly_representable_values_survive(self):
        """With a scale of 1 the codebook values must round-trip exactly."""
        weights = torch.tensor(FP4Quantizer.VALUES, dtype=torch.float32)
        quantizer = FP4Quantizer()
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert torch.allclose(result, weights, atol=1e-6)

    def test_the_scale_maps_the_peak_onto_six(self):
        weights = torch.tensor([-12.0, 3.0])
        quantized = FP4Quantizer().quantize(weights)
        assert quantized.scale.item() == pytest.approx(12.0 / 6.0)

    def test_the_peak_is_reconstructed(self):
        weights = torch.tensor([-12.0, 3.0, 0.0])
        quantizer = FP4Quantizer()
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result[0].item() == pytest.approx(-12.0)

    def test_values_snap_to_the_nearest_code(self):
        """2.6 sits between 2 and 3, nearer 3 once scaled."""
        weights = torch.tensor([6.0, 2.6])
        quantizer = FP4Quantizer()
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result[1].item() == pytest.approx(3.0)

    def test_keeps_no_zero_point(self, weights):
        assert FP4Quantizer().quantize(weights).zero_point is None

    def test_an_odd_element_count_round_trips(self):
        weights = torch.randn(3, 5)
        quantizer = FP4Quantizer()
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result.shape == (3, 5)

    def test_all_zero_input_round_trips(self):
        zeros = torch.zeros(16)
        quantizer = FP4Quantizer()
        result = quantizer.dequantize(quantizer.quantize(zeros))
        assert torch.allclose(result, zeros)

    def test_the_lookup_tables_are_built_once_per_device(self):
        quantizer = FP4Quantizer()
        first = quantizer.codebook(torch.device("cpu"))
        second = quantizer.codebook(torch.device("cpu"))
        assert first is second

    def test_beats_nothing_but_stays_within_the_codebook_spacing(self, weights):
        """The widest gap in the scaled codebook is 2 units, so the error
        cannot exceed one unit times the scale."""
        quantizer = FP4Quantizer()
        quantized = quantizer.quantize(weights)
        result = quantizer.dequantize(quantized)
        assert (weights - result).abs().max().item() <= quantized.scale.item() * 1.0

    def test_the_input_guards_still_run(self):
        quantizer = FP4Quantizer()
        with pytest.raises(TypeError):
            quantizer.quantize([1.0])
        with pytest.raises(ValueError):
            quantizer.quantize(torch.empty(0))

    def test_decoding_without_a_scale_returns_raw_codebook_values(self):
        """A hand-built tensor with no scale decodes to the codebook itself."""
        quantizer = FP4Quantizer()
        quantized = QuantizedTensor(
            data=torch.tensor([0x21], dtype=torch.uint8),  # codes 1 then 2
            scale=None,
            precision=PrecisionType.FP4_E2M1,
            original_shape=torch.Size([2]),
            original_dtype=torch.float32,
        )
        result = quantizer.dequantize(quantized)
        assert result.tolist() == [0.5, 1.0]

    def test_dequantize_restores_shape_and_dtype_from_a_built_tensor(self):
        quantizer = FP4Quantizer()
        weights = torch.randn(3, 4, dtype=torch.float16)
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result.shape == (3, 4)
        assert result.dtype is torch.float16
