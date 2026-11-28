"""Coverage for chunked quantization.

The guarantee that matters: chunking a channel-local scale changes nothing,
and chunking a per-tensor scale is refused rather than silently redefined.
"""

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.chunked import (
    DEFAULT_CHUNK_CHANNELS,
    ChunkedQuantization,
    ChunkedQuantizedTensor,
)
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.engine.quantization.registry import (
    QuantizerRegistry,
)

PER_TENSOR = QuantizationGranularity.PER_TENSOR
PER_CHANNEL = QuantizationGranularity.PER_CHANNEL
PER_GROUP = QuantizationGranularity.PER_GROUP

CHUNKABLE_PRECISIONS = [
    PrecisionType.INT8,
    PrecisionType.INT4,
    PrecisionType.UINT4,
    PrecisionType.NF4,
    PrecisionType.FP8_E4M3,
]

DEVICES = [torch.device("cpu")]

if torch.backends.mps.is_available():
    DEVICES.append(torch.device("mps"))

DEVICE_IDS = [device.type for device in DEVICES]


def per_channel():
    return QuantizationConfig(granularity=PER_CHANNEL)


def per_group(size=64):
    return QuantizationConfig(granularity=PER_GROUP, group_size=size)


@pytest.fixture
def weights():
    torch.manual_seed(0)
    return torch.randn(128, 256)


class TestSupport:

    def test_channel_local_scales_can_be_chunked(self):
        assert ChunkedQuantization.supports(per_channel()) is True
        assert ChunkedQuantization.supports(per_group()) is True
        assert ChunkedQuantization.rejection_reason(per_channel()) is None

    def test_per_tensor_cannot_be_chunked(self):
        config = QuantizationConfig(granularity=PER_TENSOR)
        assert ChunkedQuantization.supports(config) is False
        reason = ChunkedQuantization.rejection_reason(config)
        assert "spans the whole tensor" in reason

    def test_the_legacy_path_cannot_be_chunked(self):
        assert ChunkedQuantization.supports(None) is False
        assert "granularity config" in ChunkedQuantization.rejection_reason(None)

    def test_the_default_chunk_width(self):
        assert DEFAULT_CHUNK_CHANNELS == 64


class TestRejection:

    def test_quantizing_per_tensor_in_chunks_is_refused(self, weights):
        quantizer = QuantizerRegistry.get(
            PrecisionType.INT8, QuantizationConfig(granularity=PER_TENSOR)
        )
        with pytest.raises(ValueError, match="cannot be chunked"):
            ChunkedQuantization.quantize(quantizer, weights, 32)

    def test_the_legacy_quantizer_is_refused(self, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8)
        with pytest.raises(ValueError, match="granularity config"):
            ChunkedQuantization.quantize(quantizer, weights, 32)

    @pytest.mark.parametrize("width", [0, -1])
    def test_a_non_positive_chunk_width_is_refused(self, weights, width):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8, per_group())
        with pytest.raises(ValueError, match="at least 1"):
            ChunkedQuantization.quantize(quantizer, weights, width)

    def test_a_scalar_has_no_channels(self):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8, per_group())
        with pytest.raises(ValueError, match="no channels"):
            ChunkedQuantization.quantize(quantizer, torch.tensor(1.0), 4)


class TestEquivalence:

    @pytest.mark.parametrize("precision", CHUNKABLE_PRECISIONS, ids=lambda p: p.value)
    @pytest.mark.parametrize("chunk", [1, 16, 64, 100, 128, 256])
    def test_per_group_chunking_is_bit_exact(self, precision, chunk, weights):
        quantizer = QuantizerRegistry.get(precision, per_group(64))
        assert ChunkedQuantization.is_equivalent(quantizer, weights, chunk)

    @pytest.mark.parametrize("precision", CHUNKABLE_PRECISIONS, ids=lambda p: p.value)
    @pytest.mark.parametrize("chunk", [1, 16, 64, 128])
    def test_per_channel_chunking_is_bit_exact(self, precision, chunk, weights):
        quantizer = QuantizerRegistry.get(precision, per_channel())
        assert ChunkedQuantization.is_equivalent(quantizer, weights, chunk)

    @pytest.mark.parametrize("group_size", [32, 64, 128, 256])
    def test_every_group_size_is_bit_exact(self, group_size, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT4, per_group(group_size))
        assert ChunkedQuantization.is_equivalent(quantizer, weights, 32)

    def test_a_chunk_wider_than_the_tensor_is_one_chunk(self, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8, per_group())
        chunked = ChunkedQuantization.quantize(quantizer, weights, 10_000)
        assert chunked.num_chunks == 1
        assert ChunkedQuantization.is_equivalent(quantizer, weights, 10_000)

    def test_an_uneven_chunk_width_still_covers_everything(self, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8, per_group())
        chunked = ChunkedQuantization.quantize(quantizer, weights, 50)
        # 128 channels in chunks of 50: 50, 50, 28.
        assert chunked.num_chunks == 3
        assert ChunkedQuantization.is_equivalent(quantizer, weights, 50)

    @pytest.mark.parametrize("axis", [0, 1, -1, -2])
    def test_every_channel_axis_is_bit_exact(self, axis, weights):
        config = QuantizationConfig(
            granularity=PER_GROUP, channel_axis=axis, group_size=32
        )
        quantizer = QuantizerRegistry.get(PrecisionType.INT8, config)
        assert ChunkedQuantization.is_equivalent(quantizer, weights, 16)

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_chunking_is_bit_exact_on_every_device(self, device):
        torch.manual_seed(1)
        tensor = torch.randn(64, 128, device=device)
        quantizer = QuantizerRegistry.get(PrecisionType.INT4, per_group(32))
        assert ChunkedQuantization.is_equivalent(quantizer, tensor, 16)

    def test_a_three_dimensional_tensor(self):
        torch.manual_seed(2)
        tensor = torch.randn(16, 8, 32)
        quantizer = QuantizerRegistry.get(PrecisionType.INT8, per_group(32))
        assert ChunkedQuantization.is_equivalent(quantizer, tensor, 4)

    def test_an_irregular_shape_with_padding(self):
        torch.manual_seed(3)
        tensor = torch.randn(10, 100)
        quantizer = QuantizerRegistry.get(PrecisionType.INT4, per_group(32))
        assert ChunkedQuantization.is_equivalent(quantizer, tensor, 3)


class TestStructure:

    def test_the_chunks_and_shape_are_recorded(self, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8, per_group())
        chunked = ChunkedQuantization.quantize(quantizer, weights, 32)

        assert isinstance(chunked, ChunkedQuantizedTensor)
        assert chunked.num_chunks == 4
        assert chunked.original_shape == torch.Size([128, 256])
        assert chunked.original_dtype is torch.float32
        assert chunked.channel_axis == 0
        assert chunked.chunk_channels == 32
        assert chunked.num_parameters == 32768

    def test_memory_is_the_sum_of_the_chunks(self, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT4, per_group())
        chunked = ChunkedQuantization.quantize(quantizer, weights, 32)

        assert chunked.data_memory_bytes == sum(
            chunk.data_memory_bytes for chunk in chunked.chunks
        )
        assert chunked.metadata_memory_bytes == sum(
            chunk.metadata_memory_bytes for chunk in chunked.chunks
        )
        assert chunked.total_memory_bytes == (
            chunked.data_memory_bytes + chunked.metadata_memory_bytes
        )

    def test_chunking_does_not_change_the_total_storage(self, weights):
        """Channel-local scales mean the same number of scales either way."""
        quantizer = QuantizerRegistry.get(PrecisionType.INT4, per_group(64))

        whole = quantizer.quantize(weights)
        chunked = ChunkedQuantization.quantize(quantizer, weights, 32)

        assert chunked.total_memory_bytes == whole.total_memory_bytes
        assert chunked.num_groups == whole.num_groups

    def test_the_compression_ratio_matches_the_whole_tensor(self, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT4, per_group(64))
        whole = quantizer.quantize(weights)
        chunked = ChunkedQuantization.quantize(quantizer, weights, 32)
        assert chunked.compression_ratio == pytest.approx(
            whole.compression_ratio
        )

    def test_padding_is_summed_across_chunks(self):
        torch.manual_seed(4)
        tensor = torch.randn(8, 100)
        quantizer = QuantizerRegistry.get(PrecisionType.INT4, per_group(32))
        chunked = ChunkedQuantization.quantize(quantizer, tensor, 2)
        assert chunked.padding_elements == 8 * 28

    def test_the_original_byte_count_follows_the_source_dtype(self, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8, per_group())
        chunked = ChunkedQuantization.quantize(
            quantizer, weights.to(torch.float16), 32
        )
        assert chunked.original_memory_bytes == 32768 * 2

    def test_a_zero_byte_payload_does_not_divide_by_zero(self):
        empty = ChunkedQuantizedTensor(
            chunks=(),
            original_shape=torch.Size([0]),
            original_dtype=torch.float32,
            channel_axis=0,
            chunk_channels=1,
        )
        assert empty.compression_ratio == 0.0
        assert empty.total_memory_bytes == 0

    def test_the_result_is_immutable(self, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8, per_group())
        chunked = ChunkedQuantization.quantize(quantizer, weights, 32)
        with pytest.raises(Exception):
            chunked.chunk_channels = 1


class TestReassembly:

    def test_the_shape_is_restored(self, weights):
        quantizer = QuantizerRegistry.get(PrecisionType.INT8, per_group())
        chunked = ChunkedQuantization.quantize(quantizer, weights, 32)
        restored = ChunkedQuantization.dequantize(quantizer, chunked)
        assert restored.shape == weights.shape
        assert restored.dtype is weights.dtype

    def test_a_corrupted_layout_is_detected(self, weights):
        import dataclasses

        quantizer = QuantizerRegistry.get(PrecisionType.INT8, per_group())
        chunked = ChunkedQuantization.quantize(quantizer, weights, 32)

        broken = dataclasses.replace(
            chunked, original_shape=torch.Size([64, 256])
        )

        with pytest.raises(ValueError, match="does not match the original"):
            ChunkedQuantization.dequantize(quantizer, broken)

    def test_reassembly_preserves_the_device(self):
        if not DEVICES[1:]:
            pytest.skip("needs an accelerator")

        device = DEVICES[1]
        tensor = torch.randn(32, 64, device=device)
        quantizer = QuantizerRegistry.get(PrecisionType.INT8, per_group(32))

        chunked = ChunkedQuantization.quantize(quantizer, tensor, 8)
        restored = ChunkedQuantization.dequantize(quantizer, chunked)

        assert restored.device.type == device.type

    def test_the_source_tensor_is_not_modified(self, weights):
        before = weights.clone()
        quantizer = QuantizerRegistry.get(PrecisionType.INT8, per_group())
        ChunkedQuantization.quantize(quantizer, weights, 32)
        assert torch.equal(weights, before)
