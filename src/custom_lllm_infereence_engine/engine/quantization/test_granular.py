"""Coverage for the granularity integration across every scaled format.

These are the end-to-end Q9 guarantees: a config reaches the quantizer, the
payload is genuinely packed, the metadata is accounted for, the original
layout comes back, and omitting the config changes nothing.
"""

import math

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.capabilities import (
    QuantizationCapabilities,
)
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.engine.quantization.granularity import (
    GranularityManager,
)
from custom_lllm_infereence_engine.engine.quantization.granular import (
    GranularQuantizer,
    ScalingMode,
)
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)

PER_TENSOR = QuantizationGranularity.PER_TENSOR
PER_CHANNEL = QuantizationGranularity.PER_CHANNEL
PER_GROUP = QuantizationGranularity.PER_GROUP

# Formats that carry a scale and therefore accept a granularity.
GRANULAR_PRECISIONS = [
    PrecisionType.FP8_E4M3,
    PrecisionType.FP8_E5M2,
    PrecisionType.FP8_E4M3FNUZ,
    PrecisionType.FP8_E5M2FNUZ,
    PrecisionType.FP4_E2M1,
    PrecisionType.INT32,
    PrecisionType.INT16,
    PrecisionType.INT8,
    PrecisionType.INT4,
    PrecisionType.UINT8,
    PrecisionType.UINT4,
    PrecisionType.NF4,
]

# Direct conversion formats: the value is the payload, there is no scale.
DIRECT_PRECISIONS = [
    PrecisionType.FP64,
    PrecisionType.FP32,
    PrecisionType.FP16,
    PrecisionType.BF16,
]

PACKED_PRECISIONS = [
    PrecisionType.INT4,
    PrecisionType.UINT4,
    PrecisionType.FP4_E2M1,
    PrecisionType.NF4,
]

ASYMMETRIC_PRECISIONS = [PrecisionType.UINT8, PrecisionType.UINT4]

GRANULAR_IDS = [p.value for p in GRANULAR_PRECISIONS]

# Max absolute error as a fraction of the input's largest magnitude, from each
# format's step size or mantissa width.
TOLERANCE = {
    PrecisionType.FP8_E4M3: 0.07,
    PrecisionType.FP8_E5M2: 0.15,
    PrecisionType.FP8_E4M3FNUZ: 0.07,
    PrecisionType.FP8_E5M2FNUZ: 0.15,
    PrecisionType.FP4_E2M1: 0.25,
    PrecisionType.INT32: 1e-5,
    PrecisionType.INT16: 1e-3,
    PrecisionType.INT8: 1e-2,
    PrecisionType.INT4: 0.10,
    PrecisionType.UINT8: 1e-2,
    PrecisionType.UINT4: 0.20,
    PrecisionType.NF4: 0.20,
}

STANDARD_GROUP_SIZES = [32, 64, 128, 256]

DEVICES = [torch.device("cpu")]

if torch.backends.mps.is_available():
    DEVICES.append(torch.device("mps"))

if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))

DEVICE_IDS = [device.type for device in DEVICES]


def skip_if_unsupported(precision, device):
    reason = QuantizationCapabilities.get_unsupported_reason(precision, device)
    if reason is not None:
        pytest.skip(reason)


def relative_error(weights, reconstructed):
    peak = weights.float().abs().max().item()
    error = (weights.float() - reconstructed.float()).abs().max().item()
    return error if peak == 0 else error / peak


def relative_l2(weights, reconstructed):
    norm = torch.linalg.vector_norm(weights.float())
    if norm == 0:
        return 0.0
    error = torch.linalg.vector_norm(weights.float() - reconstructed.float())
    return (error / norm).item()


def configs():
    return [
        ("per_tensor", QuantizationConfig(granularity=PER_TENSOR)),
        ("per_channel", QuantizationConfig(granularity=PER_CHANNEL)),
        ("group_32", QuantizationConfig(granularity=PER_GROUP, group_size=32)),
        ("group_64", QuantizationConfig(granularity=PER_GROUP, group_size=64)),
        ("group_128", QuantizationConfig(granularity=PER_GROUP, group_size=128)),
        ("group_256", QuantizationConfig(granularity=PER_GROUP, group_size=256)),
    ]


CONFIG_CASES = [pytest.param(config, id=name) for name, config in configs()]


@pytest.fixture
def weights():
    torch.manual_seed(0)
    return torch.randn(64, 128)


@pytest.fixture
def outlier_weights():
    """Channels at wildly different magnitudes: what granularity is for."""
    torch.manual_seed(0)
    tensor = torch.randn(64, 128)
    tensor[::8] *= 200.0
    tensor[3, 7] = 500.0
    return tensor


# ---------------------------------------------------------------------------
# Backward compatibility
# ---------------------------------------------------------------------------

class TestBackwardCompatibility:

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_no_config_leaves_no_layout(self, precision, weights):
        """The pre-Q9 path is identified by the absence of layout metadata."""
        quantized = QuantizerRegistry.get(precision).quantize(weights)
        assert quantized.layout is None

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_no_config_round_trips_as_before(self, precision, weights):
        quantizer = QuantizerRegistry.get(precision)
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result.shape == weights.shape
        assert result.dtype is weights.dtype
        assert relative_error(weights, result) <= TOLERANCE[precision] + 1e-9

    @pytest.mark.parametrize(
        "precision",
        [p for p in GRANULAR_PRECISIONS if p is not PrecisionType.NF4],
        ids=[p.value for p in GRANULAR_PRECISIONS if p is not PrecisionType.NF4],
    )
    def test_the_legacy_scale_is_per_tensor(self, precision, weights):
        quantized = QuantizerRegistry.get(precision).quantize(weights)
        if quantized.scale is not None:
            assert quantized.scale.numel() == 1

    def test_nf4_keeps_its_own_block_scaling_by_default(self, weights):
        """NF4's legacy path blocks by block_size, not by the shared layer."""
        quantized = QuantizerRegistry.get(PrecisionType.NF4).quantize(weights)
        assert quantized.layout is None
        assert quantized.scale.numel() == weights.numel() // 64

    def test_nf4_default_block_size_is_unchanged(self):
        from custom_lllm_infereence_engine.engine.quantization.quantizers.nf4 import (
            NF4Quantizer,
        )

        assert NF4Quantizer().block_size == 64

    @pytest.mark.parametrize("precision", DIRECT_PRECISIONS, ids=lambda p: p.value)
    def test_direct_formats_are_untouched(self, precision, weights):
        quantizer = QuantizerRegistry.get(precision)
        quantized = quantizer.quantize(weights)
        assert quantized.layout is None
        assert quantized.scale is None
        assert quantized.zero_point is None


# ---------------------------------------------------------------------------
# Configuration routing
# ---------------------------------------------------------------------------

class TestConfigurationRouting:

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_a_config_reaches_the_quantizer(self, precision):
        config = QuantizationConfig(granularity=PER_GROUP, group_size=64)
        quantizer = QuantizerRegistry.get(precision, config)
        assert quantizer.config is config
        assert quantizer.granularity is PER_GROUP

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_every_scaled_format_is_granularity_capable(self, precision):
        assert QuantizerRegistry.supports_granularity(precision) is True
        assert isinstance(QuantizerRegistry.get(precision), GranularQuantizer)

    @pytest.mark.parametrize("precision", DIRECT_PRECISIONS, ids=lambda p: p.value)
    def test_direct_formats_reject_a_granularity(self, precision):
        config = QuantizationConfig(granularity=PER_GROUP, group_size=64)
        with pytest.raises(ValueError, match="direct conversion format"):
            QuantizerRegistry.get(precision, config)

    @pytest.mark.parametrize("precision", DIRECT_PRECISIONS, ids=lambda p: p.value)
    def test_direct_formats_are_not_granularity_capable(self, precision):
        assert QuantizerRegistry.supports_granularity(precision) is False

    def test_the_granularity_property_is_none_on_the_legacy_path(self):
        assert QuantizerRegistry.get(PrecisionType.INT8).granularity is None

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_every_format_declares_a_scaling_mode(self, precision):
        quantizer = QuantizerRegistry.get(precision)
        assert isinstance(quantizer.scaling_mode, ScalingMode)

    @pytest.mark.parametrize("precision", ASYMMETRIC_PRECISIONS, ids=lambda p: p.value)
    def test_the_unsigned_formats_are_asymmetric(self, precision):
        quantizer = QuantizerRegistry.get(precision)
        assert quantizer.scaling_mode is ScalingMode.ASYMMETRIC
        assert quantizer.quant_min == 0


# ---------------------------------------------------------------------------
# Round trips
# ---------------------------------------------------------------------------

class TestRoundTrip:

    @pytest.mark.parametrize("config", CONFIG_CASES)
    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_shape_dtype_and_error(self, precision, config, weights):
        quantizer = QuantizerRegistry.get(precision, config)
        quantized = quantizer.quantize(weights)
        result = quantizer.dequantize(quantized)

        assert result.shape == weights.shape
        assert result.dtype is weights.dtype
        assert torch.isfinite(result.float()).all()
        assert relative_error(weights, result) <= TOLERANCE[precision] + 1e-9

    @pytest.mark.parametrize("config", CONFIG_CASES)
    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_the_scale_count_matches_the_group_count(
        self, precision, config, weights
    ):
        quantized = QuantizerRegistry.get(precision, config).quantize(weights)
        assert quantized.scale.numel() == quantized.layout.num_groups
        assert quantized.scale.shape == (quantized.layout.num_groups, 1)

    @pytest.mark.parametrize("precision", ASYMMETRIC_PRECISIONS, ids=lambda p: p.value)
    @pytest.mark.parametrize("config", CONFIG_CASES)
    def test_the_zero_point_count_matches_too(self, precision, config, weights):
        quantized = QuantizerRegistry.get(precision, config).quantize(weights)
        assert quantized.zero_point.numel() == quantized.layout.num_groups

    @pytest.mark.parametrize(
        "precision",
        [p for p in GRANULAR_PRECISIONS if p not in ASYMMETRIC_PRECISIONS],
        ids=[p.value for p in GRANULAR_PRECISIONS if p not in ASYMMETRIC_PRECISIONS],
    )
    def test_symmetric_formats_keep_no_zero_point(self, precision, weights):
        config = QuantizationConfig(granularity=PER_GROUP, group_size=64)
        quantized = QuantizerRegistry.get(precision, config).quantize(weights)
        assert quantized.zero_point is None

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    @pytest.mark.parametrize(
        "shape", [(1,), (7,), (3, 5), (2, 3, 4), (2, 3, 5), (65,), (16, 16)]
    )
    def test_awkward_shapes_restore_exactly(self, precision, shape):
        torch.manual_seed(1)
        tensor = torch.randn(shape)
        config = QuantizationConfig(granularity=PER_GROUP, group_size=32)
        quantizer = QuantizerRegistry.get(precision, config)
        result = quantizer.dequantize(quantizer.quantize(tensor))
        assert result.shape == tensor.shape

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_a_scalar_needs_per_tensor(self, precision):
        scalar = torch.tensor(1.5)
        per_tensor = QuantizationConfig(granularity=PER_TENSOR)
        quantizer = QuantizerRegistry.get(precision, per_tensor)
        result = quantizer.dequantize(quantizer.quantize(scalar))
        assert result.shape == torch.Size([])

        grouped = QuantizationConfig(granularity=PER_GROUP, group_size=32)
        with pytest.raises(ValueError, match="Scalar tensors require per-tensor"):
            QuantizerRegistry.get(precision, grouped).quantize(scalar)

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_an_empty_tensor_is_refused(self, precision):
        config = QuantizationConfig(granularity=PER_GROUP, group_size=32)
        with pytest.raises(ValueError, match="Cannot quantize an empty tensor"):
            QuantizerRegistry.get(precision, config).quantize(torch.empty(0))

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_a_noncontiguous_tensor_round_trips(self, precision):
        torch.manual_seed(2)
        tensor = torch.randn(32, 24).t()
        assert not tensor.is_contiguous()
        config = QuantizationConfig(granularity=PER_GROUP, group_size=32)
        quantizer = QuantizerRegistry.get(precision, config)
        result = quantizer.dequantize(quantizer.quantize(tensor))
        assert result.shape == tensor.shape
        assert relative_error(tensor, result) <= TOLERANCE[precision] + 1e-9

    @pytest.mark.parametrize("axis", [0, 1, -1, -2])
    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_every_channel_axis_round_trips(self, precision, axis, weights):
        config = QuantizationConfig(
            granularity=PER_GROUP, channel_axis=axis, group_size=32
        )
        quantizer = QuantizerRegistry.get(precision, config)
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result.shape == weights.shape
        assert relative_error(weights, result) <= TOLERANCE[precision] + 1e-9


# ---------------------------------------------------------------------------
# Numerical edge cases
# ---------------------------------------------------------------------------

class TestNumericalEdges:

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_all_zero_groups(self, precision):
        zeros = torch.zeros(8, 64)
        config = QuantizationConfig(granularity=PER_GROUP, group_size=32)
        quantizer = QuantizerRegistry.get(precision, config)
        result = quantizer.dequantize(quantizer.quantize(zeros))
        assert torch.allclose(result.float(), zeros, atol=1e-6)

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    @pytest.mark.parametrize("value", [2.5, -2.5])
    def test_constant_groups(self, precision, value):
        constant = torch.full((8, 64), value)
        config = QuantizationConfig(granularity=PER_GROUP, group_size=32)
        quantizer = QuantizerRegistry.get(precision, config)
        result = quantizer.dequantize(quantizer.quantize(constant))
        assert relative_error(constant, result) <= TOLERANCE[precision] + 1e-9

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_a_group_that_is_only_zeros_beside_live_groups(self, precision):
        tensor = torch.randn(4, 64)
        tensor[1] = 0.0
        config = QuantizationConfig(granularity=PER_GROUP, group_size=32)
        quantizer = QuantizerRegistry.get(precision, config)
        result = quantizer.dequantize(quantizer.quantize(tensor))
        assert torch.allclose(result[1].float(), torch.zeros(64), atol=1e-6)

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    @pytest.mark.parametrize("magnitude", [1e-8, 1e-3, 1.0, 1e3, 1e8])
    def test_extreme_but_finite_magnitudes(self, precision, magnitude):
        """A per-group scale adapts, so absolute magnitude should not matter."""
        torch.manual_seed(3)
        tensor = torch.randn(8, 64) * magnitude
        config = QuantizationConfig(granularity=PER_GROUP, group_size=32)
        quantizer = QuantizerRegistry.get(precision, config)
        result = quantizer.dequantize(quantizer.quantize(tensor))
        assert torch.isfinite(result.float()).all()
        assert relative_error(tensor, result) <= TOLERANCE[precision] + 1e-9

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    @pytest.mark.parametrize(
        "value", [float("nan"), float("inf"), float("-inf")]
    )
    def test_nonfinite_input_is_refused(self, precision, value):
        tensor = torch.randn(4, 32)
        tensor[2, 5] = value
        config = QuantizationConfig(granularity=PER_GROUP, group_size=16)
        with pytest.raises(ValueError, match="NaN or infinity"):
            QuantizerRegistry.get(precision, config).quantize(tensor)

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_positive_only_and_negative_only_groups(self, precision):
        torch.manual_seed(4)
        positive = torch.rand(8, 64) + 1.0
        negative = -positive

        config = QuantizationConfig(granularity=PER_GROUP, group_size=32)
        quantizer = QuantizerRegistry.get(precision, config)

        for tensor in (positive, negative):
            result = quantizer.dequantize(quantizer.quantize(tensor))
            assert relative_error(tensor, result) <= TOLERANCE[precision] + 1e-9

    def test_int32_rounds_in_a_wide_enough_dtype(self):
        """float32 counts integers exactly only to 2**24, far below INT32's
        range, so the shared layer promotes the arithmetic."""
        quantizer = QuantizerRegistry.get(
            PrecisionType.INT32,
            QuantizationConfig(granularity=PER_GROUP, group_size=32),
        )
        assert quantizer._compute_dtype(torch.zeros(1, 1)) is torch.float64

        torch.manual_seed(5)
        tensor = torch.randn(8, 64)
        result = quantizer.dequantize(quantizer.quantize(tensor))
        assert relative_l2(tensor, result) < 1e-7

    def test_a_narrow_code_range_stays_in_float32(self):
        quantizer = QuantizerRegistry.get(
            PrecisionType.INT8,
            QuantizationConfig(granularity=PER_GROUP, group_size=32),
        )
        assert quantizer._compute_dtype(torch.zeros(1, 1)) is torch.float32


# ---------------------------------------------------------------------------
# Scale storage
# ---------------------------------------------------------------------------

class TestScaleStorage:

    @pytest.mark.parametrize(
        "scale_dtype", [torch.float32, torch.float16, torch.bfloat16]
    )
    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_the_scale_is_stored_in_the_requested_dtype(
        self, precision, scale_dtype, weights
    ):
        config = QuantizationConfig(
            granularity=PER_GROUP, group_size=64, scale_dtype=scale_dtype
        )
        quantized = QuantizerRegistry.get(precision, config).quantize(weights)
        assert quantized.scale.dtype is scale_dtype

    @pytest.mark.parametrize(
        "scale_dtype", [torch.float32, torch.float16, torch.bfloat16]
    )
    def test_a_narrow_scale_dtype_still_reconstructs(self, scale_dtype, weights):
        config = QuantizationConfig(
            granularity=PER_GROUP, group_size=64, scale_dtype=scale_dtype
        )
        quantizer = QuantizerRegistry.get(PrecisionType.INT8, config)
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert relative_error(weights, result) <= 0.02

    def test_a_narrow_scale_dtype_halves_the_metadata(self, weights):
        def metadata(scale_dtype):
            config = QuantizationConfig(
                granularity=PER_GROUP, group_size=64, scale_dtype=scale_dtype
            )
            return (
                QuantizerRegistry.get(PrecisionType.INT8, config)
                .quantize(weights)
                .metadata_memory_bytes
            )

        assert metadata(torch.float16) * 2 == metadata(torch.float32)

    def test_an_unstorable_scale_is_reported(self):
        """float16 cannot hold a scale this large."""
        tensor = torch.full((2, 64), 3.0e38)
        config = QuantizationConfig(
            granularity=PER_GROUP, group_size=32, scale_dtype=torch.float16
        )
        quantizer = QuantizerRegistry.get(PrecisionType.INT8, config)
        with pytest.raises(ValueError, match="cannot be represented"):
            quantizer.quantize(tensor)


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------

class TestPacking:

    @pytest.mark.parametrize("precision", PACKED_PRECISIONS, ids=lambda p: p.value)
    @pytest.mark.parametrize("config", CONFIG_CASES)
    def test_two_codes_share_every_byte(self, precision, config, weights):
        quantized = QuantizerRegistry.get(precision, config).quantize(weights)
        expected = (quantized.layout.padded_numel + 1) // 2
        assert quantized.data.dtype is torch.uint8
        assert quantized.data.numel() == expected

    @pytest.mark.parametrize("precision", PACKED_PRECISIONS, ids=lambda p: p.value)
    @pytest.mark.parametrize("count", [1, 2, 7, 8, 31, 33, 1023])
    def test_odd_counts_pack_and_unpack(self, precision, count):
        torch.manual_seed(6)
        tensor = torch.randn(count)
        config = QuantizationConfig(granularity=PER_GROUP, group_size=32)
        quantizer = QuantizerRegistry.get(precision, config)
        quantized = quantizer.quantize(tensor)

        assert quantized.data.numel() == (quantized.layout.padded_numel + 1) // 2

        result = quantizer.dequantize(quantized)
        assert result.numel() == count

    @pytest.mark.parametrize("precision", PACKED_PRECISIONS, ids=lambda p: p.value)
    def test_group_padding_is_separate_from_nibble_padding(self, precision):
        """(2, 10) at group 4 pads 2 slots per channel to 24 elements, which
        is even, so no extra nibble is needed."""
        config = QuantizationConfig(granularity=PER_GROUP, group_size=4)
        quantizer = QuantizerRegistry.get(precision, config)
        quantized = quantizer.quantize(torch.randn(2, 10))

        assert quantized.layout.padded_numel == 24
        assert quantized.padding_elements == 4
        assert quantized.data.numel() == 12

        assert quantizer.dequantize(quantized).shape == (2, 10)

    @pytest.mark.parametrize("precision", PACKED_PRECISIONS, ids=lambda p: p.value)
    def test_an_odd_padded_count_needs_one_extra_nibble(self, precision):
        config = QuantizationConfig(granularity=PER_GROUP, group_size=3)
        quantizer = QuantizerRegistry.get(precision, config)
        quantized = quantizer.quantize(torch.randn(1, 5))

        assert quantized.layout.padded_numel == 6
        assert quantized.data.numel() == 3

    @pytest.mark.parametrize("precision", PACKED_PRECISIONS, ids=lambda p: p.value)
    def test_padding_never_reaches_the_caller(self, precision):
        config = QuantizationConfig(granularity=PER_GROUP, group_size=32)
        quantizer = QuantizerRegistry.get(precision, config)
        tensor = torch.randn(3, 10)
        result = quantizer.dequantize(quantizer.quantize(tensor))
        assert result.shape == (3, 10)
        assert result.numel() == 30

    @pytest.mark.parametrize("precision", PACKED_PRECISIONS, ids=lambda p: p.value)
    def test_the_payload_reports_four_bits_per_weight(self, precision):
        """1024 weights at group 32 divides evenly, so no padding inflates it."""
        config = QuantizationConfig(granularity=PER_GROUP, group_size=32)
        quantized = QuantizerRegistry.get(precision, config).quantize(
            torch.randn(8, 128)
        )
        assert quantized.layout.padded_numel == 1024
        assert quantized.data_memory_bytes == 512

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_the_expected_payload_matches_what_is_stored(self, precision, weights):
        config = QuantizationConfig(granularity=PER_GROUP, group_size=64)
        quantizer = QuantizerRegistry.get(precision, config)
        quantized = quantizer.quantize(weights)
        assert (
            quantizer.expected_payload_bytes(quantized.layout)
            == quantized.data_memory_bytes
        )


# ---------------------------------------------------------------------------
# Memory accounting
# ---------------------------------------------------------------------------

class TestMemoryAccounting:

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    @pytest.mark.parametrize("config", CONFIG_CASES)
    def test_metadata_counts_every_tensor(self, precision, config, weights):
        quantized = QuantizerRegistry.get(precision, config).quantize(weights)

        expected = sum(
            tensor.numel() * tensor.element_size()
            for tensor in (
                quantized.scale,
                quantized.zero_point,
                quantized.codebook,
            )
            if tensor is not None
        )

        assert quantized.metadata_memory_bytes == expected
        assert quantized.total_memory_bytes == (
            quantized.data_memory_bytes + expected
        )

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_padding_is_included_in_the_payload(self, precision):
        """A padded layout stores more codes than there are weights, and the
        accounting says so rather than hiding it."""
        config = QuantizationConfig(granularity=PER_GROUP, group_size=32)
        quantized = QuantizerRegistry.get(precision, config).quantize(
            torch.randn(3, 10)
        )
        assert quantized.padding_elements > 0
        assert quantized.padded_num_parameters > quantized.num_parameters
        assert quantized.data_memory_bytes == (
            QuantizerRegistry.get(precision, config).expected_payload_bytes(
                quantized.layout
            )
        )

    @pytest.mark.parametrize("group_size", STANDARD_GROUP_SIZES)
    def test_finer_groups_cost_more_metadata(self, group_size, weights):
        def total(size):
            config = QuantizationConfig(granularity=PER_GROUP, group_size=size)
            return (
                QuantizerRegistry.get(PrecisionType.INT4, config)
                .quantize(weights)
                .metadata_memory_bytes
            )

        assert total(group_size) >= total(256)

    def test_effective_bits_per_weight_rises_as_groups_shrink(self):
        """Measured on channels wide enough that every group size divides
        them: a group wider than the channel pads instead, which costs more,
        not less."""
        wide = torch.randn(16, 512)

        def bits(size):
            config = QuantizationConfig(granularity=PER_GROUP, group_size=size)
            quantized = QuantizerRegistry.get(PrecisionType.INT4, config).quantize(
                wide
            )
            return quantized.total_memory_bytes * 8 / quantized.num_parameters

        assert bits(32) > bits(64) > bits(128) > bits(256)
        # 4 bits of payload plus one float32 scale per group.
        assert bits(32) == pytest.approx(4 + 32 / 32, rel=1e-6)
        assert bits(128) == pytest.approx(4 + 32 / 128, rel=1e-6)

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_the_compression_ratio_is_consistent(self, precision, weights):
        config = QuantizationConfig(granularity=PER_GROUP, group_size=128)
        quantized = QuantizerRegistry.get(precision, config).quantize(weights)
        assert quantized.compression_ratio == pytest.approx(
            quantized.original_memory_bytes / quantized.total_memory_bytes
        )

    def test_the_group_count_is_exposed(self, weights):
        config = QuantizationConfig(granularity=PER_GROUP, group_size=32)
        quantized = QuantizerRegistry.get(PrecisionType.INT8, config).quantize(
            weights
        )
        assert quantized.num_groups == 64 * (128 // 32)

    def test_a_legacy_payload_reports_one_group(self, weights):
        quantized = QuantizerRegistry.get(PrecisionType.INT8).quantize(weights)
        assert quantized.num_groups == 1
        assert quantized.padding_elements == 0


# ---------------------------------------------------------------------------
# Accuracy against granularity
# ---------------------------------------------------------------------------

class TestAccuracyImprovement:

    @pytest.mark.parametrize(
        "precision",
        [
            PrecisionType.INT8,
            PrecisionType.INT4,
            PrecisionType.UINT4,
            PrecisionType.NF4,
            PrecisionType.FP4_E2M1,
        ],
        ids=lambda p: p.value,
    )
    def test_finer_scaling_beats_per_tensor_on_outliers(
        self, precision, outlier_weights
    ):
        """The point of granularity: one huge channel must not set the scale
        for every other channel."""

        def error(config):
            quantizer = QuantizerRegistry.get(precision, config)
            result = quantizer.dequantize(quantizer.quantize(outlier_weights))
            return relative_l2(outlier_weights, result)

        per_tensor = error(QuantizationConfig(granularity=PER_TENSOR))
        per_channel = error(QuantizationConfig(granularity=PER_CHANNEL))
        grouped = error(
            QuantizationConfig(granularity=PER_GROUP, group_size=32)
        )

        assert per_channel < per_tensor
        assert grouped < per_tensor

    def test_group_scaling_is_not_promised_to_be_monotonic(
        self, outlier_weights
    ):
        """Finer groups usually help, but nothing here asserts that every
        smaller group size strictly beats the next for every tensor."""

        def error(size):
            config = QuantizationConfig(granularity=PER_GROUP, group_size=size)
            quantizer = QuantizerRegistry.get(PrecisionType.INT8, config)
            result = quantizer.dequantize(quantizer.quantize(outlier_weights))
            return relative_l2(outlier_weights, result)

        errors = [error(size) for size in STANDARD_GROUP_SIZES]
        assert all(value > 0 for value in errors)
        assert min(errors) <= errors[-1]

    def test_per_channel_matches_a_group_the_width_of_the_channel(
        self, outlier_weights
    ):
        """128 elements per channel at group 128 is the same partition."""

        def error(config):
            quantizer = QuantizerRegistry.get(PrecisionType.INT8, config)
            result = quantizer.dequantize(quantizer.quantize(outlier_weights))
            return relative_l2(outlier_weights, result)

        assert error(QuantizationConfig(granularity=PER_CHANNEL)) == pytest.approx(
            error(QuantizationConfig(granularity=PER_GROUP, group_size=128))
        )


# ---------------------------------------------------------------------------
# Metadata validation
# ---------------------------------------------------------------------------

class TestMetadataValidation:

    def test_a_scale_count_that_contradicts_the_layout_is_refused(self, weights):
        import dataclasses

        config = QuantizationConfig(granularity=PER_GROUP, group_size=32)
        quantizer = QuantizerRegistry.get(PrecisionType.INT8, config)
        quantized = quantizer.quantize(weights)

        broken = dataclasses.replace(quantized, scale=quantized.scale[:4])

        with pytest.raises(ValueError, match="Scale count does not match"):
            quantizer.dequantize(broken)

    def test_an_asymmetric_payload_without_a_zero_point_is_refused(self, weights):
        import dataclasses

        config = QuantizationConfig(granularity=PER_GROUP, group_size=32)
        quantizer = QuantizerRegistry.get(PrecisionType.UINT8, config)
        quantized = quantizer.quantize(weights)

        broken = dataclasses.replace(quantized, zero_point=None)

        with pytest.raises(ValueError, match="requires a zero point"):
            quantizer.dequantize(broken)

    def test_a_codebook_format_without_its_hooks_is_reported(self):
        """A format declaring CODEBOOK must supply the encode/decode pair."""

        class Incomplete(GranularQuantizer):
            scaling_mode = ScalingMode.CODEBOOK
            codebook_max = 1.0

            def __init__(self):
                super().__init__(
                    PrecisionType.NF4,
                    QuantizationConfig(granularity=PER_TENSOR),
                )

            def _quantize(self, weights):
                raise AssertionError("not reached")

        with pytest.raises(NotImplementedError, match="_encode_codes"):
            Incomplete().quantize(torch.randn(4, 8))


# ---------------------------------------------------------------------------
# Devices
# ---------------------------------------------------------------------------

class TestDevices:

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    @pytest.mark.parametrize("config", CONFIG_CASES)
    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_round_trip_on_every_device(self, precision, config, device):
        skip_if_unsupported(precision, device)

        torch.manual_seed(7)
        tensor = torch.randn(32, 128, device=device)

        quantizer = QuantizerRegistry.get(precision, config)
        quantized = quantizer.quantize(tensor)
        result = quantizer.dequantize(quantized)

        assert result.shape == tensor.shape
        assert result.dtype is tensor.dtype
        assert result.device.type == device.type
        assert relative_error(tensor, result) <= TOLERANCE[precision] + 1e-9

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_payload_and_metadata_stay_on_the_device(self, precision, device):
        skip_if_unsupported(precision, device)

        config = QuantizationConfig(granularity=PER_GROUP, group_size=32)
        tensor = torch.randn(16, 64, device=device)
        quantized = QuantizerRegistry.get(precision, config).quantize(tensor)

        assert quantized.data.device.type == device.type

        for name in ("scale", "zero_point", "codebook"):
            metadata = getattr(quantized, name)
            if metadata is not None:
                assert metadata.device.type == device.type, name

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    @pytest.mark.parametrize(
        "dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str
    )
    def test_every_source_dtype_round_trips(self, dtype, device):
        skip_if_unsupported(PrecisionType.INT8, device)

        config = QuantizationConfig(granularity=PER_GROUP, group_size=32)
        tensor = torch.randn(16, 64, device=device).to(dtype)

        quantizer = QuantizerRegistry.get(PrecisionType.INT8, config)
        result = quantizer.dequantize(quantizer.quantize(tensor))

        assert result.dtype is dtype
        assert result.shape == tensor.shape


# ---------------------------------------------------------------------------
# The FLOAT-mode hooks
# ---------------------------------------------------------------------------

class TestFloatModeHooks:
    """A FLOAT format that does not supply a codec takes the default path.

    FP8 is the only FLOAT format in the package and it overrides both hooks,
    so the defaults are exercised through a local format here rather than
    left untested.
    """

    def _format(self, **overrides):

        def _quantize(self, weights):
            raise AssertionError("the legacy path is not under test here")

        attributes = {
            "scaling_mode": ScalingMode.FLOAT,
            "float_storage_dtype": torch.float16,
            "_quantize": _quantize,
            **overrides,
        }

        return type("LocalFloat", (GranularQuantizer,), attributes)

    def test_the_default_encoder_casts_to_the_declared_dtype(self):
        quantizer = self._format()(
            PrecisionType.FP16,
            QuantizationConfig(granularity=PER_CHANNEL),
        )

        quantized = quantizer.quantize(torch.randn(4, 32))

        assert quantized.data.dtype is torch.float16

    def test_the_default_decoder_widens_the_payload(self):
        quantizer = self._format()(
            PrecisionType.FP16,
            QuantizationConfig(granularity=PER_CHANNEL),
        )

        weights = torch.randn(4, 32)

        result = quantizer.dequantize(quantizer.quantize(weights))

        assert result.shape == weights.shape
        assert result.dtype is weights.dtype

    def test_the_scaling_ceiling_falls_back_to_finfo(self):
        """Without a declared range, the dtype's own maximum is used."""
        quantizer = self._format()(
            PrecisionType.FP16,
            QuantizationConfig(granularity=PER_CHANNEL),
        )

        assert quantizer.float_range_max is None
        assert quantizer._scaling_ceiling() == float(
            torch.finfo(torch.float16).max
        )

    def test_a_declared_range_takes_precedence_over_finfo(self):
        quantizer = self._format(float_range_max=448.0)(
            PrecisionType.FP16,
            QuantizationConfig(granularity=PER_CHANNEL),
        )

        assert quantizer._scaling_ceiling() == 448.0

    def test_payload_bytes_without_a_dtype_is_reported(self):
        quantizer = self._format(float_storage_dtype=None)(
            PrecisionType.FP16,
            QuantizationConfig(granularity=PER_CHANNEL),
        )

        layout = GranularityManager.prepare(
            torch.randn(4, 32), quantizer.config
        )[1]

        with pytest.raises(RuntimeError, match="declares no payload dtype"):
            quantizer.expected_payload_bytes(layout)
