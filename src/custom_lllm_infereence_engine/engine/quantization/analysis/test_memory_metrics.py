"""Coverage for analysis.memory_metrics.

The specification's worked example is checked byte for byte, then repeated
across every source dtype and every target format.
"""

import math

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.analysis.memory_metrics import (
    MemoryMetrics,
    logical_bytes,
    storage_bytes,
)
from custom_lllm_infereence_engine.engine.quantization.capabilities import (
    QuantizationCapabilities,
)
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.tensor import (
    QuantizedTensor,
)
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)

PER_TENSOR = QuantizationGranularity.PER_TENSOR
PER_CHANNEL = QuantizationGranularity.PER_CHANNEL
PER_GROUP = QuantizationGranularity.PER_GROUP

CPU = torch.device("cpu")

# Payload bytes per weight for every format, before metadata.
PAYLOAD_BYTES = {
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

ALL_PRECISIONS = list(PrecisionType)
PRECISION_IDS = [precision.value for precision in ALL_PRECISIONS]

GRANULAR_PRECISIONS = [
    precision
    for precision in ALL_PRECISIONS
    if QuantizerRegistry.supports_granularity(precision)
]
GRANULAR_IDS = [precision.value for precision in GRANULAR_PRECISIONS]

SOURCE_DTYPES = [
    (torch.float32, 4),
    (torch.float16, 2),
    (torch.bfloat16, 2),
    (torch.float64, 8),
]


def grouped(group_size=64, scale_dtype=torch.float32):
    return QuantizationConfig(
        granularity=PER_GROUP,
        group_size=group_size,
        scale_dtype=scale_dtype,
    )


def measure(precision, config=None, shape=(8, 128), dtype=torch.float32):
    torch.manual_seed(0)
    weights = torch.randn(shape, dtype=dtype)
    quantized = QuantizerRegistry.get(precision, config).quantize(weights)
    return MemoryMetrics.from_quantized(quantized)


# ---------------------------------------------------------------------------
# The specification's worked example
# ---------------------------------------------------------------------------

class TestWorkedExample:
    """1024 FP32 weights, packed INT4, group 64, FP32 scales."""

    @pytest.fixture
    def metrics(self):
        return measure(PrecisionType.INT4, grouped(64))

    def test_number_of_weights(self, metrics):
        assert metrics.number_of_weights == 1024

    def test_original_memory(self, metrics):
        assert metrics.original_memory_bytes == 4096

    def test_quantized_data_memory(self, metrics):
        """512 bytes: genuinely two 4-bit codes per byte."""
        assert metrics.quantized_data_memory_bytes == 512

    def test_scale_memory(self, metrics):
        """16 groups of 64, one float32 scale each."""
        assert metrics.scale_memory_bytes == 64

    def test_no_zero_point_for_a_symmetric_format(self, metrics):
        assert metrics.zero_point_memory_bytes == 0

    def test_no_additional_metadata_for_int4(self, metrics):
        assert metrics.additional_metadata_memory_bytes == 0

    def test_total_metadata(self, metrics):
        assert metrics.total_metadata_memory_bytes == 64

    def test_total_quantized_memory(self, metrics):
        assert metrics.total_quantized_memory_bytes == 576

    def test_compression_ratio(self, metrics):
        assert metrics.compression_ratio == pytest.approx(4096 / 576)

    def test_memory_reduction_percentage(self, metrics):
        assert metrics.memory_reduction_percentage == pytest.approx(85.9375)

    def test_effective_bits_per_weight(self, metrics):
        assert metrics.effective_bits_per_weight == pytest.approx(4.5)

    def test_metadata_overhead_percentage(self, metrics):
        assert metrics.metadata_overhead_percentage == pytest.approx(
            64 / 576 * 100
        )

    def test_the_precisions_are_named(self, metrics):
        assert metrics.original_precision == "float32"
        assert metrics.quantized_precision == "int4"


# ---------------------------------------------------------------------------
# The same example across source dtypes
# ---------------------------------------------------------------------------

class TestSourceDtypes:

    @pytest.mark.parametrize("dtype, width", SOURCE_DTYPES, ids=lambda value: str(value))
    def test_original_memory_follows_the_source_dtype(self, dtype, width):
        metrics = measure(PrecisionType.INT4, grouped(64), dtype=dtype)
        assert metrics.original_memory_bytes == 1024 * width

    @pytest.mark.parametrize("dtype, width", SOURCE_DTYPES, ids=lambda value: str(value))
    def test_the_payload_does_not_depend_on_the_source_dtype(self, dtype, width):
        metrics = measure(PrecisionType.INT4, grouped(64), dtype=dtype)
        assert metrics.quantized_data_memory_bytes == 512
        assert metrics.total_quantized_memory_bytes == 576

    @pytest.mark.parametrize("dtype, width", SOURCE_DTYPES, ids=lambda value: str(value))
    def test_effective_bits_per_weight_is_source_independent(self, dtype, width):
        metrics = measure(PrecisionType.INT4, grouped(64), dtype=dtype)
        assert metrics.effective_bits_per_weight == pytest.approx(4.5)

    @pytest.mark.parametrize(
        "dtype, expected_ratio, expected_reduction",
        [
            (torch.float32, 4096 / 576, 85.9375),
            (torch.float16, 2048 / 576, 71.875),
            (torch.bfloat16, 2048 / 576, 71.875),
            (torch.float64, 8192 / 576, 92.96875),
        ],
        ids=["fp32", "fp16", "bf16", "fp64"],
    )
    def test_compression_against_each_source(
        self, dtype, expected_ratio, expected_reduction
    ):
        metrics = measure(PrecisionType.INT4, grouped(64), dtype=dtype)
        assert metrics.compression_ratio == pytest.approx(expected_ratio)
        assert metrics.memory_reduction_percentage == pytest.approx(
            expected_reduction
        )

    @pytest.mark.parametrize("dtype, width", SOURCE_DTYPES, ids=lambda value: str(value))
    def test_the_source_precision_is_named(self, dtype, width):
        metrics = measure(PrecisionType.INT4, grouped(64), dtype=dtype)
        assert metrics.original_precision == str(dtype).removeprefix("torch.")

    def test_an_fp8_source_is_accepted(self):
        """FP8 is a floating-point dtype, so it can be the original."""
        quantized = QuantizedTensor(
            data=torch.zeros(512, dtype=torch.uint8),
            scale=torch.ones(16),
            precision=PrecisionType.INT4,
            original_shape=torch.Size([1024]),
            original_dtype=torch.float8_e4m3fn,
        )
        metrics = MemoryMetrics.from_quantized(quantized)
        assert metrics.original_memory_bytes == 1024
        assert metrics.original_precision == "float8_e4m3fn"
        # One byte in, half a byte plus scales out: barely a saving.
        assert metrics.memory_reduction_percentage < 50


# ---------------------------------------------------------------------------
# Every target format
# ---------------------------------------------------------------------------

class TestEveryFormat:

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_payload_bytes_per_weight(self, precision):
        metrics = measure(precision)
        expected = 1024 * PAYLOAD_BYTES[precision]
        assert metrics.quantized_data_memory_bytes == expected

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_the_totals_are_consistent(self, precision):
        metrics = measure(precision)

        assert metrics.total_metadata_memory_bytes == (
            metrics.scale_memory_bytes
            + metrics.zero_point_memory_bytes
            + metrics.additional_metadata_memory_bytes
        )
        assert metrics.total_quantized_memory_bytes == (
            metrics.quantized_data_memory_bytes
            + metrics.total_metadata_memory_bytes
        )

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_every_formula_agrees_with_its_definition(self, precision):
        metrics = measure(precision)

        assert metrics.compression_ratio == pytest.approx(
            metrics.original_memory_bytes / metrics.total_quantized_memory_bytes
        )
        assert metrics.memory_reduction_percentage == pytest.approx(
            (
                1
                - metrics.total_quantized_memory_bytes
                / metrics.original_memory_bytes
            )
            * 100
        )
        assert metrics.effective_bits_per_weight == pytest.approx(
            metrics.total_quantized_memory_bytes * 8 / metrics.number_of_weights
        )
        assert metrics.metadata_overhead_percentage == pytest.approx(
            metrics.total_metadata_memory_bytes
            / metrics.total_quantized_memory_bytes
            * 100
        )

    @pytest.mark.parametrize("precision", ALL_PRECISIONS, ids=PRECISION_IDS)
    def test_the_target_precision_is_named(self, precision):
        assert measure(precision).quantized_precision == precision.value

    def test_fp64_from_fp32_reports_a_negative_reduction(self):
        """Widening is not compression, and the figure says so."""
        metrics = measure(PrecisionType.FP64)
        assert metrics.memory_reduction_percentage == pytest.approx(-100.0)
        assert metrics.compression_ratio == pytest.approx(0.5)
        assert metrics.saves_memory is False

    def test_fp32_from_fp32_is_break_even(self):
        metrics = measure(PrecisionType.FP32)
        assert metrics.compression_ratio == pytest.approx(1.0)
        assert metrics.memory_reduction_percentage == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "precision",
        [
            PrecisionType.FP8_E4M3,
            PrecisionType.FP8_E5M2,
            PrecisionType.FP8_E4M3FNUZ,
            PrecisionType.FP8_E5M2FNUZ,
        ],
        ids=lambda p: p.value,
    )
    def test_the_fp8_series_is_one_byte_per_weight_with_no_metadata(
        self, precision
    ):
        metrics = measure(precision)
        assert metrics.quantized_data_memory_bytes == 1024
        assert metrics.total_metadata_memory_bytes == 0
        assert metrics.effective_bits_per_weight == pytest.approx(8.0)
        assert metrics.metadata_overhead_percentage == 0.0

    @pytest.mark.parametrize(
        "precision, bits",
        [
            (PrecisionType.INT32, 32),
            (PrecisionType.INT16, 16),
            (PrecisionType.INT8, 8),
        ],
        ids=["int32", "int16", "int8"],
    )
    def test_the_signed_integer_series_on_the_legacy_path(self, precision, bits):
        """One per-tensor scale adds 4 bytes over the whole tensor."""
        metrics = measure(precision)
        assert metrics.quantized_data_memory_bytes == 1024 * bits // 8
        assert metrics.scale_memory_bytes == 4
        assert metrics.zero_point_memory_bytes == 0

    @pytest.mark.parametrize(
        "precision", [PrecisionType.UINT8, PrecisionType.UINT4], ids=lambda p: p.value
    )
    def test_the_unsigned_series_stores_a_zero_point(self, precision):
        metrics = measure(precision)
        assert metrics.zero_point_memory_bytes > 0

    @pytest.mark.parametrize(
        "precision", [PrecisionType.NF4, PrecisionType.FP4_E2M1], ids=lambda p: p.value
    )
    def test_the_codebook_formats_report_their_table(self, precision):
        metrics = measure(precision)
        assert metrics.additional_metadata_memory_bytes == 64


# ---------------------------------------------------------------------------
# Granularity
# ---------------------------------------------------------------------------

class TestGranularity:

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_per_tensor_keeps_one_scale(self, precision):
        metrics = measure(
            precision, QuantizationConfig(granularity=PER_TENSOR)
        )
        assert metrics.number_of_groups == 1
        assert metrics.scale_memory_bytes == 4

    @pytest.mark.parametrize("precision", GRANULAR_PRECISIONS, ids=GRANULAR_IDS)
    def test_per_channel_keeps_one_scale_per_channel(self, precision):
        metrics = measure(
            precision, QuantizationConfig(granularity=PER_CHANNEL)
        )
        assert metrics.number_of_groups == 8
        assert metrics.scale_memory_bytes == 32

    @pytest.mark.parametrize("group_size", [32, 64, 128, 256])
    def test_group_size_sets_the_scale_count(self, group_size):
        metrics = measure(PrecisionType.INT4, grouped(group_size))
        expected_groups = 8 * math.ceil(128 / group_size)
        assert metrics.number_of_groups == expected_groups
        assert metrics.scale_memory_bytes == expected_groups * 4

    @pytest.mark.parametrize(
        "group_size, expected_bits",
        [(32, 5.0), (64, 4.5), (128, 4.25)],
    )
    def test_finer_groups_cost_more_bits_per_weight(
        self, group_size, expected_bits
    ):
        metrics = measure(PrecisionType.INT4, grouped(group_size))
        assert metrics.effective_bits_per_weight == pytest.approx(expected_bits)

    @pytest.mark.parametrize(
        "scale_dtype, width",
        [(torch.float32, 4), (torch.float16, 2), (torch.bfloat16, 2)],
        ids=["fp32", "fp16", "bf16"],
    )
    def test_scale_precision_changes_the_metadata(self, scale_dtype, width):
        metrics = measure(
            PrecisionType.INT4, grouped(64, scale_dtype=scale_dtype)
        )
        assert metrics.scale_memory_bytes == 16 * width

    def test_a_narrow_scale_dtype_lowers_the_overhead(self):
        wide = measure(PrecisionType.INT4, grouped(32, torch.float32))
        narrow = measure(PrecisionType.INT4, grouped(32, torch.float16))
        assert narrow.metadata_overhead_percentage < (
            wide.metadata_overhead_percentage
        )
        assert narrow.effective_bits_per_weight < wide.effective_bits_per_weight

    def test_asymmetric_metadata_is_counted_separately(self):
        metrics = measure(PrecisionType.UINT4, grouped(64))
        assert metrics.scale_memory_bytes == 64
        assert metrics.zero_point_memory_bytes == 64
        assert metrics.total_metadata_memory_bytes == 128

    def test_a_zero_point_is_not_double_counted(self):
        metrics = measure(PrecisionType.UINT4, grouped(64))
        assert metrics.total_metadata_memory_bytes == (
            metrics.scale_memory_bytes + metrics.zero_point_memory_bytes
        )
        assert metrics.total_quantized_memory_bytes == 512 + 128


# ---------------------------------------------------------------------------
# Padding and odd counts
# ---------------------------------------------------------------------------

class TestPaddingAndOddCounts:

    def test_padding_is_reported_and_charged_for(self):
        """A channel width that does not divide inflates the real payload."""
        metrics = measure(PrecisionType.INT4, grouped(32), shape=(3, 10))

        assert metrics.padding_elements > 0
        assert metrics.number_of_weights == 30
        # 3 channels padded to 32 each: 96 codes in 48 bytes.
        assert metrics.quantized_data_memory_bytes == 48
        assert metrics.effective_bits_per_weight > 4

    def test_padding_can_destroy_the_saving_entirely(self):
        metrics = measure(PrecisionType.INT4, grouped(256), shape=(8, 10))
        assert metrics.padding_elements == 8 * 246
        assert metrics.saves_memory is False

    @pytest.mark.parametrize("count", [1, 2, 7, 33, 1023])
    def test_odd_packed_counts_round_up_to_a_whole_byte(self, count):
        torch.manual_seed(0)
        weights = torch.randn(count)
        quantized = QuantizerRegistry.get(
            PrecisionType.INT4, QuantizationConfig(granularity=PER_TENSOR)
        ).quantize(weights)

        metrics = MemoryMetrics.from_quantized(quantized)

        assert metrics.quantized_data_memory_bytes == (count + 1) // 2
        assert metrics.number_of_weights == count

    def test_an_odd_count_on_the_legacy_path(self):
        torch.manual_seed(0)
        quantized = QuantizerRegistry.get(PrecisionType.INT4).quantize(
            torch.randn(1001)
        )
        metrics = MemoryMetrics.from_quantized(quantized)
        assert metrics.quantized_data_memory_bytes == 501
        assert metrics.number_of_weights == 1001

    def test_a_single_weight(self):
        quantized = QuantizerRegistry.get(PrecisionType.INT8).quantize(
            torch.tensor([1.5])
        )
        metrics = MemoryMetrics.from_quantized(quantized)
        assert metrics.number_of_weights == 1
        assert metrics.quantized_data_memory_bytes == 1
        # One byte of payload plus a four-byte scale for one weight.
        assert metrics.effective_bits_per_weight == pytest.approx(40.0)
        assert metrics.saves_memory is False


# ---------------------------------------------------------------------------
# When metadata wins
# ---------------------------------------------------------------------------

class TestMetadataDominance:

    def test_a_scale_per_weight_eliminates_the_saving(self):
        """INT8 with group 1: one byte of payload and four of scale."""
        metrics = measure(PrecisionType.INT8, grouped(1))

        assert metrics.quantized_data_memory_bytes == 1024
        assert metrics.scale_memory_bytes == 4096
        assert metrics.total_quantized_memory_bytes == 5120
        assert metrics.compression_ratio == pytest.approx(0.8)
        assert metrics.memory_reduction_percentage == pytest.approx(-25.0)
        assert metrics.saves_memory is False
        assert metrics.metadata_cancels_the_saving is True
        assert metrics.effective_bits_per_weight == pytest.approx(40.0)

    def test_the_payload_alone_would_have_saved_memory(self):
        metrics = measure(PrecisionType.INT8, grouped(1))
        assert metrics.quantized_data_memory_bytes < (
            metrics.original_memory_bytes
        )

    def test_metadata_overhead_dominates(self):
        metrics = measure(PrecisionType.INT8, grouped(1))
        assert metrics.metadata_overhead_percentage > 50

    def test_a_coarse_group_does_not_cancel_the_saving(self):
        metrics = measure(PrecisionType.INT8, grouped(128))
        assert metrics.saves_memory is True
        assert metrics.metadata_cancels_the_saving is False

    def test_widening_is_not_metadata_dominance(self):
        """FP64 fails to save because its payload is larger, not because of
        metadata, and the two causes are distinguished."""
        metrics = measure(PrecisionType.FP64)
        assert metrics.saves_memory is False
        assert metrics.metadata_cancels_the_saving is False


# ---------------------------------------------------------------------------
# Logical against allocated storage
# ---------------------------------------------------------------------------

class TestStorageAccounting:

    def test_logical_bytes_counts_elements(self):
        assert logical_bytes(torch.zeros(10, dtype=torch.uint8)) == 10
        assert logical_bytes(torch.zeros(10, dtype=torch.float32)) == 40
        assert logical_bytes(None) == 0

    def test_storage_bytes_counts_the_buffer(self):
        assert storage_bytes(torch.zeros(10, dtype=torch.uint8)) == 10
        assert storage_bytes(None) == 0

    def test_a_view_reserves_more_than_it_uses(self):
        buffer = torch.zeros(1000, dtype=torch.uint8)
        view = buffer[:512]
        assert logical_bytes(view) == 512
        assert storage_bytes(view) == 1000

    def test_an_ordinary_payload_does_not_share_storage(self):
        metrics = measure(PrecisionType.INT4, grouped(64))
        assert metrics.shares_storage is False
        assert metrics.quantized_data_storage_bytes == (
            metrics.quantized_data_memory_bytes
        )

    def test_a_shared_payload_is_flagged(self):
        """The headline figures stay logical; the flag says the buffer is
        larger than the payload that was measured."""
        buffer = torch.zeros(1000, dtype=torch.uint8)

        quantized = QuantizedTensor(
            data=buffer[:512],
            scale=torch.ones(16),
            precision=PrecisionType.INT4,
            original_shape=torch.Size([1024]),
            original_dtype=torch.float32,
        )

        metrics = MemoryMetrics.from_quantized(quantized)

        assert metrics.quantized_data_memory_bytes == 512
        assert metrics.quantized_data_storage_bytes == 1000
        assert metrics.shares_storage is True
        # Comparisons still use the logical payload.
        assert metrics.total_quantized_memory_bytes == 576


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class TestValidation:

    @pytest.mark.parametrize("value", [None, 1.0, torch.ones(4), "quantized"])
    def test_a_non_quantized_tensor_is_refused(self, value):
        with pytest.raises(TypeError, match="must be a QuantizedTensor"):
            MemoryMetrics.from_quantized(value)

    @pytest.mark.parametrize(
        "dtype", [torch.int8, torch.uint8, torch.int32, torch.bool]
    )
    def test_a_non_floating_original_is_refused(self, dtype):
        """An already-encoded source would make every ratio meaningless, so
        requantization analysis is rejected rather than guessed at."""
        quantized = QuantizedTensor(
            data=torch.zeros(512, dtype=torch.uint8),
            scale=torch.ones(16),
            precision=PrecisionType.INT4,
            original_shape=torch.Size([1024]),
            original_dtype=dtype,
        )
        with pytest.raises(ValueError, match="requantization"):
            MemoryMetrics.from_quantized(quantized)

    def test_the_rejection_names_the_dtype(self):
        quantized = QuantizedTensor(
            data=torch.zeros(4, dtype=torch.uint8),
            scale=None,
            precision=PrecisionType.INT4,
            original_shape=torch.Size([8]),
            original_dtype=torch.int8,
        )
        with pytest.raises(ValueError) as exc:
            MemoryMetrics.from_quantized(quantized)
        assert "int8" in str(exc.value)

    def test_a_zero_weight_tensor_divides_by_nothing(self):
        quantized = QuantizedTensor(
            data=torch.zeros(0, dtype=torch.uint8),
            scale=None,
            precision=PrecisionType.INT4,
            original_shape=torch.Size([0]),
            original_dtype=torch.float32,
        )
        metrics = MemoryMetrics.from_quantized(quantized)

        assert metrics.number_of_weights == 0
        assert metrics.compression_ratio == 0.0
        assert metrics.memory_reduction_percentage == 0.0
        assert metrics.effective_bits_per_weight == 0.0
        assert metrics.metadata_overhead_percentage == 0.0

    def test_the_result_is_immutable(self):
        metrics = measure(PrecisionType.INT8)
        with pytest.raises(Exception):
            metrics.compression_ratio = 1.0
