"""Coverage for quantization.config and quantization.granularity.

The central property is that ``prepare`` followed by ``restore`` is the
identity for every shape, axis and group size — padding included.
"""

import pytest
import torch

from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.engine.quantization.granularity import (
    GranularityLayout,
    GranularityManager,
)

PER_TENSOR = QuantizationGranularity.PER_TENSOR
PER_CHANNEL = QuantizationGranularity.PER_CHANNEL
PER_GROUP = QuantizationGranularity.PER_GROUP

STANDARD_GROUP_SIZES = [32, 64, 128, 256]

DEVICES = [torch.device("cpu")]

if torch.backends.mps.is_available():
    DEVICES.append(torch.device("mps"))

if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))

DEVICE_IDS = [device.type for device in DEVICES]


def per_tensor():
    return QuantizationConfig(granularity=PER_TENSOR)


def per_channel(axis=0):
    return QuantizationConfig(granularity=PER_CHANNEL, channel_axis=axis)


def per_group(group_size, axis=0):
    return QuantizationConfig(
        granularity=PER_GROUP,
        channel_axis=axis,
        group_size=group_size,
    )


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class TestQuantizationGranularity:

    def test_is_a_str_enum(self):
        assert issubclass(QuantizationGranularity, str)
        assert PER_TENSOR == "per_tensor"

    def test_the_three_modes(self):
        assert [mode.value for mode in QuantizationGranularity] == [
            "per_tensor",
            "per_channel",
            "per_group",
        ]

    def test_unknown_mode_rejected(self):
        with pytest.raises(ValueError):
            QuantizationGranularity("per_block")


class TestQuantizationConfig:

    def test_defaults_are_per_tensor_with_a_group_size_of_128(self):
        config = QuantizationConfig()
        assert config.granularity is PER_TENSOR
        assert config.channel_axis == 0
        assert config.group_size == 128
        assert config.scale_dtype is torch.float32

    def test_a_string_granularity_is_coerced(self):
        config = QuantizationConfig(granularity="per_group")
        assert config.granularity is PER_GROUP

    def test_frozen(self):
        config = QuantizationConfig()
        with pytest.raises(Exception):
            config.group_size = 64

    @pytest.mark.parametrize("group_size", STANDARD_GROUP_SIZES)
    def test_the_standard_group_sizes_are_accepted(self, group_size):
        assert QuantizationConfig(group_size=group_size).group_size == group_size

    @pytest.mark.parametrize("group_size", [1, 2, 3, 7, 17, 512, 4096])
    def test_other_positive_group_sizes_are_accepted(self, group_size):
        assert QuantizationConfig(group_size=group_size).group_size == group_size

    @pytest.mark.parametrize("group_size", [0, -1, -64])
    def test_non_positive_group_sizes_rejected(self, group_size):
        with pytest.raises(ValueError, match="group_size must be a positive integer"):
            QuantizationConfig(group_size=group_size)

    @pytest.mark.parametrize("group_size", [64.0, "64", None, True])
    def test_non_integer_group_sizes_rejected(self, group_size):
        with pytest.raises(ValueError, match="group_size must be a positive integer"):
            QuantizationConfig(group_size=group_size)

    @pytest.mark.parametrize("axis", [0, 1, 2, -1, -2, -3])
    def test_positive_and_negative_axes_are_accepted(self, axis):
        assert QuantizationConfig(channel_axis=axis).channel_axis == axis

    @pytest.mark.parametrize("axis", [0.0, "0", None, True])
    def test_non_integer_axes_rejected(self, axis):
        with pytest.raises(ValueError, match="channel_axis must be an integer"):
            QuantizationConfig(channel_axis=axis)

    @pytest.mark.parametrize(
        "dtype", [torch.float32, torch.float16, torch.bfloat16]
    )
    def test_supported_scale_dtypes(self, dtype):
        assert QuantizationConfig(scale_dtype=dtype).scale_dtype is dtype

    @pytest.mark.parametrize(
        "dtype", [torch.float64, torch.int8, torch.uint8, torch.float8_e4m3fn]
    )
    def test_unsupported_scale_dtypes_rejected(self, dtype):
        with pytest.raises(ValueError, match="Unsupported scale dtype"):
            QuantizationConfig(scale_dtype=dtype)


# ---------------------------------------------------------------------------
# Layout metadata
# ---------------------------------------------------------------------------

class TestGranularityLayout:

    def test_derived_counts(self):
        layout = GranularityLayout(
            original_shape=(2, 10),
            transformed_shape=(2, 10),
            granularity=PER_GROUP,
            channel_axis=0,
            channels=2,
            elements_per_channel=10,
            groups_per_channel=3,
            elements_per_group=4,
            padding_per_channel=2,
        )
        assert layout.num_groups == 6
        assert layout.original_numel == 20
        assert layout.padded_numel == 24
        assert layout.total_padding == 4

    def test_no_padding_means_equal_counts(self):
        layout = GranularityLayout(
            original_shape=(4, 8),
            transformed_shape=(4, 8),
            granularity=PER_GROUP,
            channel_axis=0,
            channels=4,
            elements_per_channel=8,
            groups_per_channel=2,
            elements_per_group=4,
            padding_per_channel=0,
        )
        assert layout.total_padding == 0
        assert layout.padded_numel == layout.original_numel


# ---------------------------------------------------------------------------
# Per-tensor
# ---------------------------------------------------------------------------

class TestPerTensor:

    @pytest.mark.parametrize(
        "shape", [(), (1,), (7,), (3, 5), (2, 3, 4), (2, 3, 4, 5)]
    )
    def test_collapses_to_a_single_group(self, shape):
        tensor = torch.randn(shape)
        grouped, layout = GranularityManager.prepare(tensor, per_tensor())
        assert grouped.shape == (1, tensor.numel())
        assert layout.num_groups == 1
        assert layout.total_padding == 0

    def test_the_brief_example(self):
        grouped, _ = GranularityManager.prepare(torch.zeros(1024, 1024), per_tensor())
        assert tuple(grouped.shape) == (1, 1048576)

    def test_a_scalar_is_allowed(self):
        grouped, layout = GranularityManager.prepare(torch.tensor(1.5), per_tensor())
        assert grouped.shape == (1, 1)
        assert layout.original_shape == ()

    @pytest.mark.parametrize(
        "shape", [(), (7,), (3, 5), (2, 3, 4)]
    )
    def test_restore_is_the_inverse(self, shape):
        tensor = torch.randn(shape)
        grouped, layout = GranularityManager.prepare(tensor, per_tensor())
        assert torch.equal(GranularityManager.restore(grouped, layout), tensor)


# ---------------------------------------------------------------------------
# Per-channel
# ---------------------------------------------------------------------------

class TestPerChannel:

    def test_the_brief_example(self):
        grouped, _ = GranularityManager.prepare(
            torch.zeros(1024, 1024), per_channel(0)
        )
        assert tuple(grouped.shape) == (1024, 1024)

    @pytest.mark.parametrize(
        "shape, axis, expected",
        [
            ((4, 8), 0, (4, 8)),
            ((4, 8), 1, (8, 4)),
            ((4, 8), -1, (8, 4)),
            ((4, 8), -2, (4, 8)),
            ((2, 3, 4), 0, (2, 12)),
            ((2, 3, 4), 1, (3, 8)),
            ((2, 3, 4), 2, (4, 6)),
            ((2, 3, 4), -1, (4, 6)),
        ],
    )
    def test_channel_axis_selects_the_leading_dimension(self, shape, axis, expected):
        grouped, layout = GranularityManager.prepare(
            torch.randn(shape), per_channel(axis)
        )
        assert tuple(grouped.shape) == expected
        assert layout.channels == expected[0]
        assert layout.elements_per_channel == expected[1]

    @pytest.mark.parametrize("axis", [0, 1, -1, -2])
    def test_restore_is_the_inverse(self, axis):
        tensor = torch.randn(4, 8)
        grouped, layout = GranularityManager.prepare(tensor, per_channel(axis))
        assert torch.equal(GranularityManager.restore(grouped, layout), tensor)

    @pytest.mark.parametrize("axis", [0, 1, 2, -1])
    def test_restore_is_the_inverse_for_three_dimensions(self, axis):
        tensor = torch.randn(2, 3, 4)
        grouped, layout = GranularityManager.prepare(tensor, per_channel(axis))
        assert torch.equal(GranularityManager.restore(grouped, layout), tensor)

    def test_each_row_holds_exactly_one_channel(self):
        """Channel i must contribute all of row i and nothing else."""
        tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        grouped, _ = GranularityManager.prepare(tensor, per_channel(0))
        for channel in range(3):
            assert torch.equal(grouped[channel], tensor[channel])

    def test_a_transposed_axis_gathers_columns(self):
        tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        grouped, _ = GranularityManager.prepare(tensor, per_channel(1))
        for channel in range(4):
            assert torch.equal(grouped[channel], tensor[:, channel])

    def test_a_scalar_cannot_be_split_by_channel(self):
        with pytest.raises(ValueError, match="Scalar tensors require per-tensor"):
            GranularityManager.prepare(torch.tensor(1.0), per_channel(0))

    @pytest.mark.parametrize("axis", [2, 3, -3, -4])
    def test_an_out_of_range_axis_is_rejected(self, axis):
        with pytest.raises(ValueError, match="Invalid channel axis"):
            GranularityManager.prepare(torch.randn(4, 8), per_channel(axis))

    def test_a_one_dimensional_tensor_is_a_single_channel(self):
        """A vector has nothing to group along, so per-channel on it is the
        same partition as per-tensor. One scale per element would cost more
        than the weights themselves."""
        grouped, layout = GranularityManager.prepare(torch.randn(6), per_channel(0))
        assert tuple(grouped.shape) == (1, 6)
        assert layout.channels == 1
        assert layout.elements_per_channel == 6

    def test_a_vector_groups_along_itself(self):
        grouped, layout = GranularityManager.prepare(torch.randn(100), per_group(32))
        assert tuple(grouped.shape) == (4, 32)
        assert layout.groups_per_channel == 4
        assert layout.padding_per_channel == 28


# ---------------------------------------------------------------------------
# Per-group
# ---------------------------------------------------------------------------

class TestPerGroup:

    @pytest.mark.parametrize(
        "group_size, expected",
        [(128, (8192, 128)), (64, (16384, 64)), (256, (4096, 256)), (32, (32768, 32))],
    )
    def test_the_brief_examples(self, group_size, expected):
        grouped, _ = GranularityManager.prepare(
            torch.zeros(1024, 1024), per_group(group_size)
        )
        assert tuple(grouped.shape) == expected

    @pytest.mark.parametrize("group_size", STANDARD_GROUP_SIZES)
    def test_standard_group_sizes_divide_evenly(self, group_size):
        tensor = torch.randn(8, 1024)
        grouped, layout = GranularityManager.prepare(tensor, per_group(group_size))
        assert grouped.shape[1] == group_size
        assert layout.padding_per_channel == 0
        assert layout.num_groups == 8 * (1024 // group_size)

    def test_the_padding_example_from_the_brief(self):
        grouped, layout = GranularityManager.prepare(
            torch.randn(2, 10), per_group(4)
        )
        assert tuple(grouped.shape) == (6, 4)
        assert layout.groups_per_channel == 3
        assert layout.padding_per_channel == 2
        assert layout.original_numel == 20
        assert layout.padded_numel == 24

    def test_padding_is_zero_filled(self):
        tensor = torch.full((2, 10), 5.0)
        grouped, layout = GranularityManager.prepare(tensor, per_group(4))
        # Last group of each channel: two real values then two pad slots.
        assert grouped[2].tolist() == [5.0, 5.0, 0.0, 0.0]
        assert grouped[5].tolist() == [5.0, 5.0, 0.0, 0.0]

    def test_groups_never_cross_a_channel_boundary(self):
        """Each channel is a distinct constant, so a group that straddled two
        channels would contain two different values."""
        channels = 6
        tensor = torch.arange(1, channels + 1, dtype=torch.float32).reshape(-1, 1)
        tensor = tensor.repeat(1, 10)

        grouped, layout = GranularityManager.prepare(tensor, per_group(4))

        for index in range(layout.num_groups):
            group = grouped[index]
            non_padding = group[group != 0]
            assert non_padding.unique().numel() == 1

    @pytest.mark.parametrize("group_size", [1, 3, 7, 17])
    def test_arbitrary_group_sizes(self, group_size):
        tensor = torch.randn(3, 10)
        grouped, layout = GranularityManager.prepare(tensor, per_group(group_size))
        assert grouped.shape[1] == group_size
        assert torch.equal(GranularityManager.restore(grouped, layout), tensor)

    def test_a_group_larger_than_the_channel_becomes_one_padded_group(self):
        tensor = torch.randn(3, 10)
        grouped, layout = GranularityManager.prepare(tensor, per_group(256))
        assert tuple(grouped.shape) == (3, 256)
        assert layout.groups_per_channel == 1
        assert layout.padding_per_channel == 246
        assert torch.equal(GranularityManager.restore(grouped, layout), tensor)

    @pytest.mark.parametrize("group_size", [1, 2, 3, 4, 7, 32, 64, 128, 256])
    @pytest.mark.parametrize(
        "shape", [(7,), (3, 5), (2, 3, 4), (2, 3, 5), (1, 1), (16, 16)]
    )
    def test_restore_is_the_inverse_for_every_combination(self, shape, group_size):
        tensor = torch.randn(shape)
        grouped, layout = GranularityManager.prepare(tensor, per_group(group_size))
        assert torch.equal(GranularityManager.restore(grouped, layout), tensor)

    @pytest.mark.parametrize("axis", [0, 1, -1, -2])
    def test_restore_is_the_inverse_for_every_axis(self, axis):
        tensor = torch.randn(5, 9)
        grouped, layout = GranularityManager.prepare(tensor, per_group(4, axis))
        assert torch.equal(GranularityManager.restore(grouped, layout), tensor)

    def test_a_scalar_cannot_be_grouped(self):
        with pytest.raises(ValueError, match="Scalar tensors require per-tensor"):
            GranularityManager.prepare(torch.tensor(1.0), per_group(4))


# ---------------------------------------------------------------------------
# Awkward inputs
# ---------------------------------------------------------------------------

class TestAwkwardInputs:

    @pytest.mark.parametrize(
        "config", [per_tensor(), per_channel(0), per_group(4)], ids=["tensor", "channel", "group"]
    )
    def test_an_empty_tensor_is_refused(self, config):
        with pytest.raises(ValueError, match="Cannot quantize an empty tensor"):
            GranularityManager.prepare(torch.empty(0), config)

    @pytest.mark.parametrize(
        "config", [per_tensor(), per_channel(0), per_group(4)], ids=["tensor", "channel", "group"]
    )
    def test_a_noncontiguous_tensor_round_trips(self, config):
        tensor = torch.randn(8, 6).t()
        assert not tensor.is_contiguous()
        grouped, layout = GranularityManager.prepare(tensor, config)
        assert torch.equal(GranularityManager.restore(grouped, layout), tensor)

    def test_a_noncontiguous_slice_round_trips(self):
        base = torch.randn(8, 12)
        tensor = base[:, ::2]
        assert not tensor.is_contiguous()
        grouped, layout = GranularityManager.prepare(tensor, per_group(4))
        assert torch.equal(GranularityManager.restore(grouped, layout), tensor)

    def test_an_expanded_view_round_trips(self):
        tensor = torch.randn(1, 6).expand(4, 6)
        grouped, layout = GranularityManager.prepare(tensor, per_group(4))
        assert torch.equal(GranularityManager.restore(grouped, layout), tensor)

    def test_restore_rejects_a_mismatched_payload(self):
        tensor = torch.randn(4, 8)
        _grouped, layout = GranularityManager.prepare(tensor, per_group(4))
        with pytest.raises(ValueError, match="does not match layout"):
            GranularityManager.restore(torch.randn(3, 4), layout)

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    @pytest.mark.parametrize(
        "config", [per_tensor(), per_channel(0), per_group(32)], ids=["tensor", "channel", "group"]
    )
    def test_the_layout_stays_on_its_device(self, config, device):
        tensor = torch.randn(4, 64, device=device)
        grouped, layout = GranularityManager.prepare(tensor, config)
        assert grouped.device.type == device.type
        restored = GranularityManager.restore(grouped, layout)
        assert restored.device.type == device.type
        assert torch.equal(restored, tensor)

    def test_preparing_does_not_modify_the_input(self):
        tensor = torch.randn(4, 10)
        before = tensor.clone()
        GranularityManager.prepare(tensor, per_group(4))
        assert torch.equal(tensor, before)
