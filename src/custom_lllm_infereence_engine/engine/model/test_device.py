"""100% statement + branch coverage for engine.model.device.

Run:
    pytest -q src/custom_lllm_infereence_engine/engine/model/test_device.py
    pytest -q --cov=custom_lllm_infereence_engine.engine.model.device \
              --cov-branch --cov-report=term-missing

Every torch probe is mocked, so the suite gives identical results on a CUDA
box, an Apple Silicon Mac and a CPU-only CI runner.
"""

from dataclasses import FrozenInstanceError, fields
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.device import (
    DeviceInfo,
    DeviceManager,
    DeviceType,
)

# A real torch device outside the three the manager handles, used to reach the
# "unsupported device" paths without faking torch.device.
UNSUPPORTED_DEVICE = torch.device("meta")


def fake_cuda_properties(
    name: str = "NVIDIA A100-SXM4-40GB",
    total_memory: int = 42_949_672_960,
) -> SimpleNamespace:
    """Stand-in for torch.cuda.get_device_properties()'s return value."""
    return SimpleNamespace(name=name, total_memory=total_memory)


# ---------------------------------------------------------------------------
# DeviceType
# ---------------------------------------------------------------------------


class TestDeviceType:

    def test_is_a_str_enum(self):
        assert issubclass(DeviceType, str)
        assert DeviceType.CUDA == "cuda"
        assert "cuda" == DeviceType.CUDA

    @pytest.mark.parametrize(
        "member, value",
        [
            (DeviceType.CPU, "cpu"),
            (DeviceType.MPS, "mps"),
            (DeviceType.CUDA, "cuda"),
        ],
    )
    def test_member_values(self, member, value):
        assert member.value == value
        assert DeviceType(value) is member

    def test_exhaustive_membership(self):
        assert [m.value for m in DeviceType] == ["cpu", "mps", "cuda"]

    def test_values_match_torch_device_types(self):
        for member in DeviceType:
            assert torch.device(member.value).type == member.value

    def test_unknown_value_rejected(self):
        with pytest.raises(ValueError):
            DeviceType("xpu")


# ---------------------------------------------------------------------------
# DeviceInfo
# ---------------------------------------------------------------------------


class TestDeviceInfo:

    def test_required_fields_and_defaults(self):
        info = DeviceInfo(device_type=DeviceType.CPU, device_name="CPU")
        assert info.device_type is DeviceType.CPU
        assert info.device_name == "CPU"
        assert info.device_index is None
        assert info.total_memory_bytes is None

    def test_all_fields_set(self):
        info = DeviceInfo(
            device_type=DeviceType.CUDA,
            device_name="NVIDIA H100",
            device_index=2,
            total_memory_bytes=85_899_345_920,
        )
        assert info.device_index == 2
        assert info.total_memory_bytes == 85_899_345_920

    def test_device_type_is_required(self):
        with pytest.raises(TypeError):
            DeviceInfo()

    def test_device_name_is_required(self):
        with pytest.raises(TypeError):
            DeviceInfo(device_type=DeviceType.CPU)

    def test_field_order(self):
        assert [f.name for f in fields(DeviceInfo)] == [
            "device_type",
            "device_name",
            "device_index",
            "total_memory_bytes",
        ]
        assert DeviceInfo(DeviceType.MPS, "Apple Metal GPU", 0, None) == DeviceInfo(
            device_type=DeviceType.MPS,
            device_name="Apple Metal GPU",
            device_index=0,
            total_memory_bytes=None,
        )

    def test_frozen(self):
        info = DeviceInfo(device_type=DeviceType.CPU, device_name="CPU")
        with pytest.raises(FrozenInstanceError):
            info.device_name = "other"
        with pytest.raises(FrozenInstanceError):
            info.device_index = 1

    def test_value_equality_and_hashable(self):
        a = DeviceInfo(device_type=DeviceType.CPU, device_name="CPU")
        b = DeviceInfo(device_type=DeviceType.CPU, device_name="CPU")
        c = DeviceInfo(device_type=DeviceType.CPU, device_name="CPU", device_index=0)
        assert a == b
        assert a != c
        assert len({a, b}) == 1


# ---------------------------------------------------------------------------
# DeviceManager.detect_device
# ---------------------------------------------------------------------------


class TestDeviceDetection:

    @patch("torch.cuda.is_available", return_value=True)
    @patch("torch.backends.mps.is_available", return_value=False)
    def test_cuda_detection(self, mock_mps, mock_cuda):
        device = DeviceManager.detect_device()
        assert device.type == "cuda"

    @patch("torch.cuda.is_available", return_value=False)
    @patch("torch.backends.mps.is_available", return_value=True)
    def test_mps_detection(self, mock_mps, mock_cuda):
        device = DeviceManager.detect_device()
        assert device.type == "mps"

    @patch("torch.cuda.is_available", return_value=False)
    @patch("torch.backends.mps.is_available", return_value=False)
    def test_cpu_fallback(self, mock_mps, mock_cuda):
        device = DeviceManager.detect_device()
        assert device.type == "cpu"

    @patch("torch.cuda.is_available", return_value=True)
    @patch("torch.backends.mps.is_available", return_value=True)
    def test_cuda_priority(self, mock_mps, mock_cuda):
        assert DeviceManager.detect_device().type == "cuda"

    @patch("torch.cuda.is_available", return_value=True)
    @patch("torch.backends.mps.is_available", return_value=True)
    def test_mps_not_probed_when_cuda_wins(self, mock_mps, mock_cuda):
        DeviceManager.detect_device()
        mock_cuda.assert_called_once_with()
        mock_mps.assert_not_called()

    @patch("torch.cuda.is_available", return_value=False)
    @patch("torch.backends.mps.is_available", return_value=False)
    def test_returns_a_torch_device_without_an_index(self, mock_mps, mock_cuda):
        device = DeviceManager.detect_device()
        assert isinstance(device, torch.device)
        assert device.index is None

    @patch("torch.cuda.is_available", return_value=False)
    @patch("torch.backends.mps.is_available", return_value=True)
    def test_result_compares_equal_to_the_enum_member(self, mock_mps, mock_cuda):
        assert DeviceManager.detect_device().type == DeviceType.MPS


# ---------------------------------------------------------------------------
# DeviceManager.is_available
# ---------------------------------------------------------------------------


class TestIsAvailable:

    @pytest.mark.parametrize("available", [True, False])
    def test_cuda_delegates_to_torch(self, available):
        with patch("torch.cuda.is_available", return_value=available) as mock_cuda:
            assert DeviceManager.is_available(DeviceType.CUDA) is available
        mock_cuda.assert_called_once_with()

    @pytest.mark.parametrize("available", [True, False])
    def test_mps_delegates_to_torch(self, available):
        with patch(
            "torch.backends.mps.is_available", return_value=available
        ) as mock_mps:
            assert DeviceManager.is_available(DeviceType.MPS) is available
        mock_mps.assert_called_once_with()

    def test_cpu_is_always_available(self):
        with (
            patch("torch.cuda.is_available", return_value=False) as mock_cuda,
            patch("torch.backends.mps.is_available", return_value=False) as mock_mps,
        ):
            assert DeviceManager.is_available(DeviceType.CPU) is True
        mock_cuda.assert_not_called()
        mock_mps.assert_not_called()

    def test_cpu_does_not_depend_on_accelerators(self):
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.backends.mps.is_available", return_value=True),
        ):
            assert DeviceManager.is_available(DeviceType.CPU) is True

    def test_accepts_the_raw_string_value(self):
        """DeviceType is a str enum, so plain strings compare equal."""
        with patch("torch.cuda.is_available", return_value=True):
            assert DeviceManager.is_available("cuda") is True

    def test_unrecognised_device_type_returns_none(self):
        """Documents a gap: is_available() is annotated `-> bool` but its three
        `if` branches have no `else`, so anything outside DeviceType falls off
        the end and yields a falsy None instead of False."""
        assert DeviceManager.is_available("xpu") is None

    @pytest.mark.parametrize("member", list(DeviceType))
    def test_never_returns_none_for_a_real_enum_member(self, member):
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.backends.mps.is_available", return_value=False),
        ):
            assert DeviceManager.is_available(member) is not None


# ---------------------------------------------------------------------------
# DeviceManager.get_device_info
# ---------------------------------------------------------------------------


class TestGetDeviceInfo:

    def test_cuda_with_an_explicit_index(self):
        properties = fake_cuda_properties()
        with (
            patch(
                "torch.cuda.get_device_properties", return_value=properties
            ) as mock_props,
            patch("torch.cuda.current_device") as mock_current,
        ):
            info = DeviceManager.get_device_info(torch.device("cuda:1"))

        assert info == DeviceInfo(
            device_type=DeviceType.CUDA,
            device_name="NVIDIA A100-SXM4-40GB",
            device_index=1,
            total_memory_bytes=42_949_672_960,
        )
        mock_props.assert_called_once_with(1)
        mock_current.assert_not_called()

    def test_cuda_index_zero_is_not_treated_as_missing(self):
        with (
            patch(
                "torch.cuda.get_device_properties", return_value=fake_cuda_properties()
            ) as mock_props,
            patch("torch.cuda.current_device") as mock_current,
        ):
            info = DeviceManager.get_device_info(torch.device("cuda:0"))

        assert info.device_index == 0
        mock_props.assert_called_once_with(0)
        mock_current.assert_not_called()

    def test_cuda_without_an_index_falls_back_to_current_device(self):
        with (
            patch(
                "torch.cuda.get_device_properties", return_value=fake_cuda_properties()
            ) as mock_props,
            patch("torch.cuda.current_device", return_value=3) as mock_current,
        ):
            info = DeviceManager.get_device_info(torch.device("cuda"))

        assert info.device_index == 3
        mock_current.assert_called_once_with()
        mock_props.assert_called_once_with(3)

    def test_cuda_reads_name_and_memory_from_properties(self):
        properties = fake_cuda_properties(name="Tesla T4", total_memory=16_106_127_360)
        with (
            patch("torch.cuda.get_device_properties", return_value=properties),
            patch("torch.cuda.current_device", return_value=0),
        ):
            info = DeviceManager.get_device_info(torch.device("cuda"))

        assert info.device_name == "Tesla T4"
        assert info.total_memory_bytes == 16_106_127_360

    def test_mps(self):
        info = DeviceManager.get_device_info(torch.device("mps"))
        assert info == DeviceInfo(
            device_type=DeviceType.MPS,
            device_name="Apple Metal GPU",
            device_index=0,
            total_memory_bytes=None,
        )

    def test_mps_ignores_any_index_on_the_device(self):
        info = DeviceManager.get_device_info(torch.device("mps:0"))
        assert info.device_index == 0

    def test_cpu(self):
        info = DeviceManager.get_device_info(torch.device("cpu"))
        assert info == DeviceInfo(
            device_type=DeviceType.CPU,
            device_name="CPU",
            device_index=None,
            total_memory_bytes=None,
        )

    def test_unsupported_device_raises(self):
        with pytest.raises(ValueError, match="Unsupported device"):
            DeviceManager.get_device_info(UNSUPPORTED_DEVICE)

    def test_unsupported_device_message_names_the_device(self):
        with pytest.raises(ValueError) as exc:
            DeviceManager.get_device_info(UNSUPPORTED_DEVICE)
        assert "meta" in str(exc.value)

    def test_accelerator_lookups_are_not_touched_for_cpu(self):
        with (
            patch("torch.cuda.get_device_properties") as mock_props,
            patch("torch.cuda.current_device") as mock_current,
        ):
            DeviceManager.get_device_info(torch.device("cpu"))
        mock_props.assert_not_called()
        mock_current.assert_not_called()

    def test_returns_a_frozen_dataclass(self):
        info = DeviceManager.get_device_info(torch.device("cpu"))
        assert isinstance(info, DeviceInfo)
        with pytest.raises(FrozenInstanceError):
            info.device_name = "mutated"


# ---------------------------------------------------------------------------
# DeviceManager.synchronize
# ---------------------------------------------------------------------------


class TestSynchronize:

    def test_cuda_delegates_with_the_device(self):
        device = torch.device("cuda:1")
        with (
            patch("torch.cuda.synchronize") as mock_cuda,
            patch("torch.mps.synchronize") as mock_mps,
        ):
            assert DeviceManager.synchronize(device) is None
        mock_cuda.assert_called_once_with(device)
        mock_mps.assert_not_called()

    def test_mps_delegates_without_arguments(self):
        with (
            patch("torch.cuda.synchronize") as mock_cuda,
            patch("torch.mps.synchronize") as mock_mps,
        ):
            assert DeviceManager.synchronize(torch.device("mps")) is None
        mock_mps.assert_called_once_with()
        mock_cuda.assert_not_called()

    def test_cpu_is_a_noop(self):
        with (
            patch("torch.cuda.synchronize") as mock_cuda,
            patch("torch.mps.synchronize") as mock_mps,
        ):
            assert DeviceManager.synchronize(torch.device("cpu")) is None
        mock_cuda.assert_not_called()
        mock_mps.assert_not_called()

    def test_unsupported_device_raises(self):
        with (
            patch("torch.cuda.synchronize") as mock_cuda,
            patch("torch.mps.synchronize") as mock_mps,
        ):
            with pytest.raises(ValueError, match="Unsupported device"):
                DeviceManager.synchronize(UNSUPPORTED_DEVICE)
        mock_cuda.assert_not_called()
        mock_mps.assert_not_called()

    def test_unsupported_device_message_names_the_device(self):
        with pytest.raises(ValueError) as exc:
            DeviceManager.synchronize(UNSUPPORTED_DEVICE)
        assert "meta" in str(exc.value)

    def test_is_idempotent_for_cpu(self):
        device = torch.device("cpu")
        for _ in range(3):
            assert DeviceManager.synchronize(device) is None


# ---------------------------------------------------------------------------
# End-to-end flows
# ---------------------------------------------------------------------------


class TestEndToEnd:

    @patch("torch.cuda.is_available", return_value=False)
    @patch("torch.backends.mps.is_available", return_value=False)
    def test_cpu_only_host(self, mock_mps, mock_cuda):
        device = DeviceManager.detect_device()
        info = DeviceManager.get_device_info(device)

        assert DeviceManager.is_available(DeviceType.CPU) is True
        assert DeviceManager.is_available(DeviceType.CUDA) is False
        assert DeviceManager.is_available(DeviceType.MPS) is False
        assert info.device_type is DeviceType.CPU
        assert info.device_name == "CPU"
        assert DeviceManager.synchronize(device) is None

    @patch("torch.cuda.is_available", return_value=False)
    @patch("torch.backends.mps.is_available", return_value=True)
    def test_apple_silicon_host(self, mock_mps, mock_cuda):
        device = DeviceManager.detect_device()
        info = DeviceManager.get_device_info(device)

        assert device.type == "mps"
        assert info.device_type is DeviceType.MPS
        assert info.total_memory_bytes is None

        with patch("torch.mps.synchronize") as mock_sync:
            DeviceManager.synchronize(device)
        mock_sync.assert_called_once_with()

    @patch("torch.cuda.is_available", return_value=True)
    @patch("torch.backends.mps.is_available", return_value=False)
    def test_cuda_host(self, mock_mps, mock_cuda):
        device = DeviceManager.detect_device()

        with (
            patch(
                "torch.cuda.get_device_properties", return_value=fake_cuda_properties()
            ),
            patch("torch.cuda.current_device", return_value=0),
        ):
            info = DeviceManager.get_device_info(device)

        assert info.device_type is DeviceType.CUDA
        assert info.device_index == 0
        assert info.total_memory_bytes == 42_949_672_960

        with patch("torch.cuda.synchronize") as mock_sync:
            DeviceManager.synchronize(device)
        mock_sync.assert_called_once_with(device)

    @pytest.mark.parametrize("member", list(DeviceType))
    def test_every_enum_member_round_trips_through_get_device_info(self, member):
        with (
            patch(
                "torch.cuda.get_device_properties", return_value=fake_cuda_properties()
            ),
            patch("torch.cuda.current_device", return_value=0),
        ):
            info = DeviceManager.get_device_info(torch.device(member.value))
        assert info.device_type is member

    def test_detected_device_is_always_one_the_manager_can_describe(self):
        for cuda, mps in [(True, True), (True, False), (False, True), (False, False)]:
            with (
                patch("torch.cuda.is_available", return_value=cuda),
                patch("torch.backends.mps.is_available", return_value=mps),
            ):
                device = DeviceManager.detect_device()
            with (
                patch(
                    "torch.cuda.get_device_properties",
                    return_value=fake_cuda_properties(),
                ),
                patch("torch.cuda.current_device", return_value=0),
            ):
                info = DeviceManager.get_device_info(device)
            assert info.device_type.value == device.type
