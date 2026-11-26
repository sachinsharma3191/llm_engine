"""100% statement + branch coverage for engine.model.precision.

Run:
    pytest -q src/custom_lllm_infereence_engine/engine/model/test_precision.py
    pytest -q --cov=custom_lllm_infereence_engine.engine.model.precision \
              --cov-branch --cov-report=term-missing

Every torch hardware probe is mocked, so the suite gives identical results on
a CUDA box, an Apple Silicon Mac and a CPU-only CI runner.
"""

from contextlib import contextmanager
from dataclasses import FrozenInstanceError, fields
from unittest.mock import patch

import pytest
import torch

from custom_lllm_infereence_engine.engine.model import precision as mod
from custom_lllm_infereence_engine.engine.model.device import DeviceType
from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionInfo,
    PrecisionManager,
    PrecisionType,
    device_precision_mapping,
    precision_mapping,
)

CPU = torch.device("cpu")
MPS = torch.device("mps")
CUDA = torch.device("cuda")
CUDA0 = torch.device("cuda:0")
CUDA1 = torch.device("cuda:1")

# A real torch device outside DeviceType, used to reach the enum-coercion error.
UNSUPPORTED_DEVICE = torch.device("meta")

EXPECTED_DTYPES = {
    PrecisionType.FP32: torch.float32,
    PrecisionType.FP16: torch.float16,
    PrecisionType.BF16: torch.bfloat16,
}

EXPECTED_WIDTHS = {
    PrecisionType.FP32: 4,
    PrecisionType.FP16: 2,
    PrecisionType.BF16: 2,
}


@contextmanager
def host(cuda: bool = False, mps: bool = False):
    """A machine with the given accelerators present."""
    with patch("torch.cuda.is_available", return_value=cuda), patch(
        "torch.backends.mps.is_available", return_value=mps
    ):
        yield


@contextmanager
def cuda_host(
    device_count: int = 1,
    current_device: int = 0,
    capability: tuple[int, int] = (8, 0),
):
    """A CUDA machine whose topology and compute capability are fixed."""
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.backends.mps.is_available", return_value=False
    ), patch("torch.cuda.device_count", return_value=device_count), patch(
        "torch.cuda.current_device", return_value=current_device
    ) as mock_current, patch(
        "torch.cuda.get_device_capability", return_value=capability
    ) as mock_capability:
        yield mock_current, mock_capability


# ---------------------------------------------------------------------------
# PrecisionType
# ---------------------------------------------------------------------------


class TestPrecisionType:

    def test_is_a_str_enum(self):
        assert issubclass(PrecisionType, str)
        assert PrecisionType.FP32 == "fp32"
        assert "fp32" == PrecisionType.FP32

    @pytest.mark.parametrize(
        "member, value",
        [
            (PrecisionType.FP32, "fp32"),
            (PrecisionType.FP16, "fp16"),
            (PrecisionType.BF16, "bf16"),
        ],
    )
    def test_member_values(self, member, value):
        assert member.value == value
        assert PrecisionType(value) is member

    def test_exhaustive_membership(self):
        assert [m.value for m in PrecisionType] == ["fp32", "fp16", "bf16"]

    def test_unknown_value_rejected(self):
        with pytest.raises(ValueError, match="not a valid PrecisionType"):
            PrecisionType("fp8")

    def test_hashes_like_its_value(self):
        """Why plain strings work as precision_mapping keys."""
        assert hash(PrecisionType.FP32) == hash("fp32")


# ---------------------------------------------------------------------------
# PrecisionInfo
# ---------------------------------------------------------------------------


class TestPrecisionInfo:

    def test_fields(self):
        assert [f.name for f in fields(PrecisionInfo)] == [
            "precision_type",
            "dtype",
        ]

    def test_construction(self):
        info = PrecisionInfo(PrecisionType.FP16, torch.float16)
        assert info.precision_type is PrecisionType.FP16
        assert info.dtype is torch.float16

    def test_both_fields_are_required(self):
        with pytest.raises(TypeError):
            PrecisionInfo()
        with pytest.raises(TypeError):
            PrecisionInfo(PrecisionType.FP32)

    def test_frozen(self):
        info = PrecisionInfo(PrecisionType.FP32, torch.float32)
        with pytest.raises(FrozenInstanceError):
            info.dtype = torch.float16

    def test_value_equality_and_hashable(self):
        a = PrecisionInfo(PrecisionType.FP32, torch.float32)
        b = PrecisionInfo(PrecisionType.FP32, torch.float32)
        c = PrecisionInfo(PrecisionType.FP16, torch.float16)
        assert a == b
        assert a != c
        assert len({a, b}) == 1

    @pytest.mark.parametrize(
        "dtype, width",
        [
            (torch.float32, 4),
            (torch.float16, 2),
            (torch.bfloat16, 2),
            (torch.float64, 8),
            (torch.int8, 1),
            (torch.bool, 1),
        ],
    )
    def test_get_bytes_per_parameter(self, dtype, width):
        assert PrecisionInfo.get_bytes_per_parameter(dtype) == width

    def test_get_bytes_per_parameter_callable_from_an_instance(self):
        info = precision_mapping[PrecisionType.FP16]
        assert info.get_bytes_per_parameter(info.dtype) == 2

    def test_get_bytes_per_parameter_rejects_a_non_dtype(self):
        with pytest.raises(TypeError):
            PrecisionInfo.get_bytes_per_parameter("fp32")


# ---------------------------------------------------------------------------
# Module-level mappings
# ---------------------------------------------------------------------------


class TestPrecisionMapping:

    def test_covers_every_precision(self):
        assert set(precision_mapping) == set(PrecisionType)

    @pytest.mark.parametrize("member", list(PrecisionType))
    def test_entry_is_self_consistent(self, member):
        info = precision_mapping[member]
        assert info.precision_type is member
        assert info.dtype is EXPECTED_DTYPES[member]

    @pytest.mark.parametrize("member", list(PrecisionType))
    def test_entry_width(self, member):
        info = precision_mapping[member]
        assert (
            PrecisionInfo.get_bytes_per_parameter(info.dtype) == EXPECTED_WIDTHS[member]
        )

    def test_half_precisions_are_narrower_than_fp32(self):
        fp32 = PrecisionInfo.get_bytes_per_parameter(torch.float32)
        for member in (PrecisionType.FP16, PrecisionType.BF16):
            info = precision_mapping[member]
            assert PrecisionInfo.get_bytes_per_parameter(info.dtype) < fp32


class TestDevicePrecisionMapping:

    def test_covers_only_the_statically_policed_devices(self):
        assert set(device_precision_mapping) == {DeviceType.CPU, DeviceType.MPS}

    def test_cuda_is_evaluated_dynamically(self):
        assert DeviceType.CUDA not in device_precision_mapping

    @pytest.mark.parametrize("device_type", [DeviceType.CPU, DeviceType.MPS])
    def test_every_precision_has_a_policy(self, device_type):
        assert set(device_precision_mapping[device_type]) == set(PrecisionType)

    def test_cpu_allows_everything(self):
        assert all(device_precision_mapping[DeviceType.CPU].values())

    def test_mps_excludes_bf16_only(self):
        policy = device_precision_mapping[DeviceType.MPS]
        assert policy[PrecisionType.FP32] is True
        assert policy[PrecisionType.FP16] is True
        assert policy[PrecisionType.BF16] is False


# ---------------------------------------------------------------------------
# PrecisionManager.get_precision_info
# ---------------------------------------------------------------------------


class TestGetPrecisionInfo:

    @pytest.mark.parametrize("member", list(PrecisionType))
    def test_returns_the_shared_mapping_entry(self, member):
        assert PrecisionManager.get_precision_info(member) is precision_mapping[member]

    @pytest.mark.parametrize("value", ["fp32", "fp16", "bf16"])
    def test_accepts_the_raw_string_value(self, value):
        info = PrecisionManager.get_precision_info(value)
        assert info is precision_mapping[PrecisionType(value)]

    def test_unknown_precision_raises(self):
        with pytest.raises(ValueError, match="Unsupported precision"):
            PrecisionManager.get_precision_info("fp8")

    def test_error_message_names_the_precision(self):
        with pytest.raises(ValueError) as exc:
            PrecisionManager.get_precision_info("int4")
        assert "int4" in str(exc.value)

    def test_none_raises(self):
        with pytest.raises(ValueError, match="Unsupported precision"):
            PrecisionManager.get_precision_info(None)


# ---------------------------------------------------------------------------
# PrecisionManager.get_dtype
# ---------------------------------------------------------------------------


class TestGetDtype:

    @pytest.mark.parametrize("member", list(PrecisionType))
    def test_returns_the_torch_dtype(self, member):
        assert PrecisionManager.get_dtype(member) is EXPECTED_DTYPES[member]

    def test_accepts_the_raw_string_value(self):
        assert PrecisionManager.get_dtype("bf16") is torch.bfloat16

    def test_agrees_with_get_precision_info(self):
        for member in PrecisionType:
            assert (
                PrecisionManager.get_dtype(member)
                is PrecisionManager.get_precision_info(member).dtype
            )

    def test_unknown_precision_raises(self):
        with pytest.raises(ValueError, match="Unsupported precision"):
            PrecisionManager.get_dtype("fp8")


# ---------------------------------------------------------------------------
# PrecisionManager.is_supported
# ---------------------------------------------------------------------------


class TestIsSupportedValidation:

    def test_device_outside_device_type_raises(self):
        with pytest.raises(ValueError, match="not a valid DeviceType"):
            PrecisionManager.is_supported(UNSUPPORTED_DEVICE, PrecisionType.FP32)

    def test_unknown_precision_raises(self):
        with host():
            with pytest.raises(ValueError, match="Unsupported precision"):
                PrecisionManager.is_supported(CPU, "fp8")

    def test_device_is_validated_before_precision(self):
        with pytest.raises(ValueError, match="not a valid DeviceType"):
            PrecisionManager.is_supported(UNSUPPORTED_DEVICE, "fp8")


class TestIsSupportedCpu:

    @pytest.mark.parametrize("member", list(PrecisionType))
    def test_cpu_supports_everything(self, member):
        with host():
            assert PrecisionManager.is_supported(CPU, member) is True

    def test_cpu_support_is_independent_of_accelerators(self):
        with host(cuda=True, mps=True):
            assert PrecisionManager.is_supported(CPU, PrecisionType.BF16) is True

    def test_returns_false_when_the_device_is_unavailable(self):
        """The DeviceManager.is_available() guard, which CPU can never trip."""
        with patch.object(mod.DeviceManager, "is_available", return_value=False):
            assert PrecisionManager.is_supported(CPU, PrecisionType.FP32) is False

    def test_falls_through_to_false_without_a_static_policy(self, monkeypatch):
        """Reaches the final `return False`: a non-CUDA device that the static
        policy table does not cover."""
        monkeypatch.delitem(mod.device_precision_mapping, DeviceType.CPU)
        with host():
            assert PrecisionManager.is_supported(CPU, PrecisionType.FP32) is False


class TestIsSupportedMps:

    @pytest.mark.parametrize(
        "member, expected",
        [
            (PrecisionType.FP32, True),
            (PrecisionType.FP16, True),
            (PrecisionType.BF16, False),
        ],
    )
    def test_static_policy(self, member, expected):
        with host(mps=True):
            assert PrecisionManager.is_supported(MPS, member) is expected

    @pytest.mark.parametrize("member", list(PrecisionType))
    def test_everything_is_false_when_mps_is_absent(self, member):
        with host(mps=False):
            assert PrecisionManager.is_supported(MPS, member) is False


class TestIsSupportedCuda:

    @pytest.mark.parametrize("member", list(PrecisionType))
    def test_everything_is_false_when_cuda_is_absent(self, member):
        with host(cuda=False):
            assert PrecisionManager.is_supported(CUDA0, member) is False

    def test_fp32_needs_no_capability_check(self):
        with cuda_host(capability=(6, 1)) as (_, mock_capability):
            assert PrecisionManager.is_supported(CUDA0, PrecisionType.FP32) is True
        mock_capability.assert_not_called()

    @pytest.mark.parametrize(
        "capability, expected",
        [((6, 1), False), ((7, 0), True), ((7, 5), True), ((9, 0), True)],
    )
    def test_fp16_requires_capability_7_0(self, capability, expected):
        with cuda_host(capability=capability):
            assert PrecisionManager.is_supported(CUDA0, PrecisionType.FP16) is expected

    @pytest.mark.parametrize(
        "capability, expected",
        [((6, 1), False), ((7, 5), False), ((8, 0), True), ((9, 0), True)],
    )
    def test_bf16_requires_capability_8_0(self, capability, expected):
        with cuda_host(capability=capability):
            assert PrecisionManager.is_supported(CUDA0, PrecisionType.BF16) is expected

    def test_capability_is_read_for_the_resolved_index(self):
        with cuda_host(device_count=4, capability=(8, 0)) as (_, mock_capability):
            assert PrecisionManager.is_supported(CUDA1, PrecisionType.BF16) is True
        mock_capability.assert_called_once_with(1)

    def test_explicit_index_skips_current_device(self):
        with cuda_host(device_count=2) as (mock_current, _):
            PrecisionManager.is_supported(CUDA1, PrecisionType.BF16)
        mock_current.assert_not_called()

    def test_index_zero_is_not_treated_as_missing(self):
        with cuda_host(device_count=1) as (mock_current, mock_capability):
            assert PrecisionManager.is_supported(CUDA0, PrecisionType.BF16) is True
        mock_current.assert_not_called()
        mock_capability.assert_called_once_with(0)

    def test_missing_index_falls_back_to_current_device(self):
        with cuda_host(device_count=4, current_device=2) as (
            mock_current,
            mock_capability,
        ):
            assert PrecisionManager.is_supported(CUDA, PrecisionType.BF16) is True
        mock_current.assert_called_once_with()
        mock_capability.assert_called_once_with(2)

    def test_index_equal_to_device_count_is_rejected(self):
        with cuda_host(device_count=1) as (_, mock_capability):
            assert PrecisionManager.is_supported(CUDA1, PrecisionType.FP32) is False
        mock_capability.assert_not_called()

    def test_index_above_device_count_is_rejected(self):
        with cuda_host(device_count=1):
            assert (
                PrecisionManager.is_supported(
                    torch.device("cuda:7"), PrecisionType.FP16
                )
                is False
            )

    def test_negative_index_is_rejected(self):
        with cuda_host(device_count=2, current_device=-1):
            assert PrecisionManager.is_supported(CUDA, PrecisionType.FP32) is False

    def test_no_visible_devices_is_rejected(self):
        with cuda_host(device_count=0):
            assert PrecisionManager.is_supported(CUDA0, PrecisionType.FP32) is False

    def test_a_precision_outside_the_capability_policy_is_rejected(self, monkeypatch):
        """Reaches the final `return False` from inside the CUDA branch: a
        registered precision that none of the capability rules name."""
        monkeypatch.setitem(
            mod.precision_mapping, "fp8", PrecisionInfo("fp8", torch.float32)
        )
        with cuda_host(capability=(9, 0)):
            assert PrecisionManager.is_supported(CUDA0, "fp8") is False


# ---------------------------------------------------------------------------
# PrecisionManager.select_precision
# ---------------------------------------------------------------------------


class TestSelectPrecision:

    @pytest.mark.parametrize("member", list(PrecisionType))
    def test_returns_the_requested_member_when_supported(self, member):
        with host():
            assert PrecisionManager.select_precision(CPU, member) is member

    @pytest.mark.parametrize("value", ["fp32", "fp16", "bf16"])
    def test_coerces_a_raw_string_to_the_enum(self, value):
        with host():
            selected = PrecisionManager.select_precision(CPU, value)
        assert isinstance(selected, PrecisionType)
        assert selected is PrecisionType(value)

    def test_unknown_precision_value_raises(self):
        with host():
            with pytest.raises(ValueError, match="not a valid PrecisionType"):
                PrecisionManager.select_precision(CPU, "fp8")

    def test_unsupported_precision_raises(self):
        with host(mps=True):
            with pytest.raises(ValueError, match="is not supported on"):
                PrecisionManager.select_precision(MPS, PrecisionType.BF16)

    def test_error_message_names_the_precision_and_device(self):
        with host(mps=True):
            with pytest.raises(ValueError) as exc:
                PrecisionManager.select_precision(MPS, PrecisionType.BF16)
        message = str(exc.value)
        assert "bf16" in message
        assert "mps" in message

    def test_unavailable_hardware_raises(self):
        with host(cuda=False):
            with pytest.raises(ValueError, match="is not supported on"):
                PrecisionManager.select_precision(CUDA0, PrecisionType.FP32)

    def test_insufficient_cuda_capability_raises(self):
        with cuda_host(capability=(7, 5)):
            with pytest.raises(ValueError, match="is not supported on"):
                PrecisionManager.select_precision(CUDA0, PrecisionType.BF16)

    def test_sufficient_cuda_capability_is_accepted(self):
        with cuda_host(capability=(8, 0)):
            assert (
                PrecisionManager.select_precision(CUDA0, PrecisionType.BF16)
                is PrecisionType.BF16
            )

    def test_device_outside_device_type_raises(self):
        with pytest.raises(ValueError, match="not a valid DeviceType"):
            PrecisionManager.select_precision(UNSUPPORTED_DEVICE, PrecisionType.FP32)


# ---------------------------------------------------------------------------
# PrecisionManager.estimate_weight_memory
# ---------------------------------------------------------------------------


class TestEstimateWeightMemory:

    @pytest.mark.parametrize("member", list(PrecisionType))
    def test_zero_parameters(self, member):
        assert PrecisionManager.estimate_weight_memory(0, member) == 0

    @pytest.mark.parametrize("member", list(PrecisionType))
    def test_width_times_count(self, member):
        count = 1_000_000
        expected = EXPECTED_WIDTHS[member] * count
        assert PrecisionManager.estimate_weight_memory(count, member) == expected

    def test_seven_billion_parameters_in_fp16(self):
        assert (
            PrecisionManager.estimate_weight_memory(7_000_000_000, PrecisionType.FP16)
            == 14_000_000_000
        )

    def test_fp32_is_twice_fp16(self):
        count = 1_234_567
        fp32 = PrecisionManager.estimate_weight_memory(count, PrecisionType.FP32)
        fp16 = PrecisionManager.estimate_weight_memory(count, PrecisionType.FP16)
        assert fp32 == 2 * fp16

    def test_bf16_matches_fp16(self):
        count = 999
        assert PrecisionManager.estimate_weight_memory(
            count, PrecisionType.BF16
        ) == PrecisionManager.estimate_weight_memory(count, PrecisionType.FP16)

    def test_scales_linearly(self):
        one = PrecisionManager.estimate_weight_memory(1, PrecisionType.FP32)
        many = PrecisionManager.estimate_weight_memory(1000, PrecisionType.FP32)
        assert many == one * 1000

    def test_accepts_the_raw_string_value(self):
        assert PrecisionManager.estimate_weight_memory(10, "fp32") == 40

    def test_returns_an_int(self):
        result = PrecisionManager.estimate_weight_memory(3, PrecisionType.BF16)
        assert isinstance(result, int)
        assert result == 6

    def test_negative_count_raises(self):
        with pytest.raises(ValueError, match="Parameter count cannot be negative"):
            PrecisionManager.estimate_weight_memory(-1, PrecisionType.FP32)

    def test_count_is_validated_before_precision(self):
        with pytest.raises(ValueError, match="Parameter count cannot be negative"):
            PrecisionManager.estimate_weight_memory(-1, "fp8")

    def test_unknown_precision_raises(self):
        with pytest.raises(ValueError, match="Unsupported precision"):
            PrecisionManager.estimate_weight_memory(10, "fp8")


# ---------------------------------------------------------------------------
# End-to-end flows
# ---------------------------------------------------------------------------


class TestEndToEnd:

    def test_cpu_only_host(self):
        with host():
            selected = PrecisionManager.select_precision(CPU, "fp32")
        assert PrecisionManager.get_dtype(selected) is torch.float32
        assert PrecisionManager.estimate_weight_memory(1_000, selected) == 4_000

    def test_apple_silicon_host_falls_back_from_bf16(self):
        with host(mps=True):
            assert PrecisionManager.is_supported(MPS, PrecisionType.BF16) is False
            selected = PrecisionManager.select_precision(MPS, PrecisionType.FP16)
        assert selected is PrecisionType.FP16
        assert PrecisionManager.get_dtype(selected) is torch.float16

    def test_ampere_class_cuda_host_prefers_bf16(self):
        with cuda_host(capability=(8, 0)):
            selected = PrecisionManager.select_precision(CUDA, PrecisionType.BF16)
        assert selected is PrecisionType.BF16
        assert PrecisionManager.get_dtype(selected) is torch.bfloat16
        assert (
            PrecisionManager.estimate_weight_memory(7_000_000_000, selected)
            == 14_000_000_000
        )

    def test_volta_class_cuda_host_tops_out_at_fp16(self):
        with cuda_host(capability=(7, 0)):
            assert PrecisionManager.is_supported(CUDA, PrecisionType.BF16) is False
            assert PrecisionManager.is_supported(CUDA, PrecisionType.FP16) is True
            assert (
                PrecisionManager.select_precision(CUDA, PrecisionType.FP16)
                is PrecisionType.FP16
            )

    def test_pascal_class_cuda_host_tops_out_at_fp32(self):
        with cuda_host(capability=(6, 1)):
            assert PrecisionManager.is_supported(CUDA, PrecisionType.FP16) is False
            assert PrecisionManager.is_supported(CUDA, PrecisionType.BF16) is False
            assert (
                PrecisionManager.select_precision(CUDA, PrecisionType.FP32)
                is PrecisionType.FP32
            )

    @pytest.mark.parametrize("member", list(PrecisionType))
    def test_every_supported_precision_can_be_sized(self, member):
        with host():
            selected = PrecisionManager.select_precision(CPU, member)
        dtype = PrecisionManager.get_dtype(selected)
        width = PrecisionInfo.get_bytes_per_parameter(dtype)
        assert PrecisionManager.estimate_weight_memory(100, selected) == width * 100
