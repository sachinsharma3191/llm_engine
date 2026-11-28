"""100% statement + branch coverage for quantizers.tensor."""

from dataclasses import FrozenInstanceError, fields

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.quantizers.tensor import (
    QuantizedTensor,
)


def make_tensor(
    data=None,
    scale=None,
    zero_point=None,
    codebook=None,
    precision=PrecisionType.INT8,
    original_shape=None,
    original_dtype=torch.float32,
) -> QuantizedTensor:
    if data is None:
        data = torch.ones(8, dtype=torch.int8)
    return QuantizedTensor(
        data=data,
        scale=scale,
        precision=precision,
        original_shape=original_shape if original_shape is not None else data.shape,
        original_dtype=original_dtype,
        zero_point=zero_point,
        codebook=codebook,
    )


class TestShape:

    def test_field_order_and_default(self):
        assert [f.name for f in fields(QuantizedTensor)] == [
            "data",
            "scale",
            "precision",
            "original_shape",
            "original_dtype",
            "zero_point",
            "layout",
            "codebook",
        ]
        assert make_tensor().zero_point is None
        assert make_tensor().layout is None
        assert make_tensor().codebook is None

    def test_first_five_fields_are_required(self):
        with pytest.raises(TypeError):
            QuantizedTensor()
        with pytest.raises(TypeError):
            QuantizedTensor(
                data=torch.ones(1), scale=None, precision=PrecisionType.INT8
            )

    def test_frozen(self):
        quantized = make_tensor()
        with pytest.raises(FrozenInstanceError):
            quantized.scale = torch.ones(())

    def test_is_hashable(self):
        assert isinstance(hash(make_tensor()), int)

    def test_equality_is_unusable_on_multi_element_tensors(self):
        """Documents a sharp edge: the generated __eq__ compares tensor fields,
        so == raises instead of returning a bool."""
        with pytest.raises(RuntimeError, match="more than one value is ambiguous"):
            make_tensor() == make_tensor()

    def test_accepts_a_shape_that_differs_from_the_data_shape(self):
        """Packed formats store fewer elements than the original tensor."""
        quantized = make_tensor(
            data=torch.ones(8, dtype=torch.uint8),
            original_shape=torch.Size([4, 4]),
        )
        assert quantized.num_parameters == 16
        assert quantized.data.numel() == 8


class TestNumParameters:

    @pytest.mark.parametrize(
        "shape, expected",
        [
            (torch.Size([4]), 4),
            (torch.Size([4, 4]), 16),
            (torch.Size([2, 3, 4]), 24),
            (torch.Size([1]), 1),
            (torch.Size([0]), 0),
        ],
    )
    def test_counts_the_original_elements(self, shape, expected):
        assert make_tensor(original_shape=shape).num_parameters == expected


class TestDevice:

    def test_reports_the_data_device(self):
        quantized = make_tensor(data=torch.ones(4, device="cpu"))
        assert quantized.device == torch.device("cpu")
        assert isinstance(quantized.device, torch.device)

    def test_follows_the_data_not_the_scale(self):
        quantized = make_tensor(data=torch.ones(4, device="cpu"), scale=torch.ones(()))
        assert quantized.device.type == "cpu"


class TestDataMemory:

    @pytest.mark.parametrize(
        "dtype, expected",
        [
            (torch.int8, 8),
            (torch.uint8, 8),
            (torch.float16, 16),
            (torch.float32, 32),
            (torch.float64, 64),
        ],
    )
    def test_elements_times_element_size(self, dtype, expected):
        data = torch.ones(8, dtype=dtype)
        assert make_tensor(data=data).data_memory_bytes == expected

    def test_zero_for_an_empty_payload(self):
        assert make_tensor(data=torch.empty(0)).data_memory_bytes == 0


class TestMetadataMemory:

    def test_zero_without_scale_or_zero_point(self):
        assert make_tensor().metadata_memory_bytes == 0

    def test_counts_the_scale_alone(self):
        quantized = make_tensor(scale=torch.ones((), dtype=torch.float32))
        assert quantized.metadata_memory_bytes == 4

    def test_counts_the_zero_point_alone(self):
        quantized = make_tensor(zero_point=torch.ones((), dtype=torch.float32))
        assert quantized.metadata_memory_bytes == 4

    def test_counts_a_codebook(self):
        quantized = make_tensor(codebook=torch.zeros(16, dtype=torch.float32))
        assert quantized.metadata_memory_bytes == 64

    def test_counts_scale_zero_point_and_codebook_together(self):
        quantized = make_tensor(
            scale=torch.ones((), dtype=torch.float32),
            zero_point=torch.ones((), dtype=torch.float32),
            codebook=torch.zeros(16, dtype=torch.float32),
        )
        assert quantized.metadata_memory_bytes == 4 + 4 + 64

    def test_counts_both(self):
        quantized = make_tensor(
            scale=torch.ones((), dtype=torch.float32),
            zero_point=torch.ones((), dtype=torch.float32),
        )
        assert quantized.metadata_memory_bytes == 8

    def test_counts_per_block_scales(self):
        quantized = make_tensor(scale=torch.ones(10, dtype=torch.float32))
        assert quantized.metadata_memory_bytes == 40

    def test_respects_the_metadata_dtype(self):
        quantized = make_tensor(scale=torch.ones((), dtype=torch.float64))
        assert quantized.metadata_memory_bytes == 8


class TestTotalMemory:

    def test_sums_data_and_metadata(self):
        quantized = make_tensor(
            data=torch.ones(8, dtype=torch.int8),
            scale=torch.ones((), dtype=torch.float32),
            zero_point=torch.ones((), dtype=torch.float32),
        )
        assert quantized.total_memory_bytes == 8 + 8

    def test_equals_data_memory_without_metadata(self):
        quantized = make_tensor()
        assert quantized.total_memory_bytes == quantized.data_memory_bytes

    def test_zero_when_everything_is_empty(self):
        assert make_tensor(data=torch.empty(0)).total_memory_bytes == 0


class TestOriginalMemory:

    @pytest.mark.parametrize(
        "dtype, width",
        [
            (torch.float64, 8),
            (torch.float32, 4),
            (torch.float16, 2),
            (torch.bfloat16, 2),
            (torch.int8, 1),
        ],
    )
    def test_parameters_times_original_width(self, dtype, width):
        quantized = make_tensor(original_shape=torch.Size([4, 4]), original_dtype=dtype)
        assert quantized.original_memory_bytes == 16 * width

    def test_zero_for_no_parameters(self):
        quantized = make_tensor(original_shape=torch.Size([0]))
        assert quantized.original_memory_bytes == 0

    def test_independent_of_the_stored_payload(self):
        quantized = make_tensor(
            data=torch.ones(8, dtype=torch.uint8),
            original_shape=torch.Size([16]),
            original_dtype=torch.float32,
        )
        assert quantized.original_memory_bytes == 64


class TestCompressionRatio:

    def test_four_to_one_for_int8_from_float32(self):
        quantized = make_tensor(
            data=torch.ones(16, dtype=torch.int8),
            original_shape=torch.Size([16]),
            original_dtype=torch.float32,
        )
        assert quantized.compression_ratio == 4.0

    def test_metadata_dilutes_the_ratio(self):
        quantized = make_tensor(
            data=torch.ones(16, dtype=torch.int8),
            scale=torch.ones((), dtype=torch.float32),
            original_shape=torch.Size([16]),
            original_dtype=torch.float32,
        )
        assert quantized.compression_ratio == 64 / 20

    def test_one_when_nothing_is_saved(self):
        quantized = make_tensor(
            data=torch.ones(16, dtype=torch.float32),
            original_shape=torch.Size([16]),
            original_dtype=torch.float32,
        )
        assert quantized.compression_ratio == 1.0

    def test_below_one_when_the_payload_grew(self):
        quantized = make_tensor(
            data=torch.ones(16, dtype=torch.float64),
            original_shape=torch.Size([16]),
            original_dtype=torch.float32,
        )
        assert quantized.compression_ratio == 0.5

    def test_zero_when_no_memory_is_used(self):
        quantized = make_tensor(data=torch.empty(0), original_shape=torch.Size([0]))
        assert quantized.total_memory_bytes == 0
        assert quantized.compression_ratio == 0.0

    def test_returns_a_float(self):
        assert isinstance(make_tensor().compression_ratio, float)


class TestMemoryReductionPercentage:

    def test_seventy_five_percent_for_int8_from_float32(self):
        quantized = make_tensor(
            data=torch.ones(16, dtype=torch.int8),
            original_shape=torch.Size([16]),
            original_dtype=torch.float32,
        )
        assert quantized.memory_reduction_percentage == 75.0

    def test_zero_percent_when_nothing_is_saved(self):
        quantized = make_tensor(
            data=torch.ones(16, dtype=torch.float32),
            original_shape=torch.Size([16]),
            original_dtype=torch.float32,
        )
        assert quantized.memory_reduction_percentage == 0.0

    def test_negative_when_the_payload_grew(self):
        quantized = make_tensor(
            data=torch.ones(16, dtype=torch.float64),
            original_shape=torch.Size([16]),
            original_dtype=torch.float32,
        )
        assert quantized.memory_reduction_percentage == -100.0

    def test_zero_when_there_were_no_parameters(self):
        quantized = make_tensor(data=torch.empty(0), original_shape=torch.Size([0]))
        assert quantized.original_memory_bytes == 0
        assert quantized.memory_reduction_percentage == 0.0

    def test_agrees_with_the_compression_ratio(self):
        quantized = make_tensor(
            data=torch.ones(16, dtype=torch.int8),
            original_shape=torch.Size([16]),
            original_dtype=torch.float32,
        )
        expected = (1 - 1 / quantized.compression_ratio) * 100
        assert quantized.memory_reduction_percentage == pytest.approx(expected)
