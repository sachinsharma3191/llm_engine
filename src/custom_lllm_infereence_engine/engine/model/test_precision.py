"""100% statement + branch coverage for engine.model.precision.

Run:
    pytest -q src/custom_lllm_infereence_engine/engine/model/test_precision.py
    pytest -q --cov=custom_lllm_infereence_engine.engine.model.precision \
              --cov-branch --cov-report=term-missing

Hardware probes are either run on CPU (16x16 matmuls, microseconds) or mocked,
so results are identical on a CUDA box, an Apple Silicon Mac and CPU-only CI.
PrecisionManager._support_cache is class-level state, so it is cleared around
every test.
"""

from dataclasses import FrozenInstanceError, fields
from unittest.mock import patch

import pytest
import torch

from custom_lllm_infereence_engine.engine.model import precision as mod
from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionInfo,
    PrecisionManager,
    PrecisionType,
)

CPU = torch.device("cpu")
CPU_INDEXED = torch.device("cpu", 0)
MPS = torch.device("mps")
CUDA = torch.device("cuda")
CUDA0 = torch.device("cuda", 0)

# A real torch device outside DeviceType.
UNSUPPORTED_DEVICE = torch.device("meta")

# value, bits, dtype_name, dtype, requires_quantization, specialized_backend
MEMBERS = [
    (PrecisionType.FP64, "fp64", 64, "float64", torch.float64, False, False),
    (PrecisionType.FP32, "fp32", 32, "float32", torch.float32, False, False),
    (PrecisionType.FP16, "fp16", 16, "float16", torch.float16, False, False),
    (PrecisionType.BF16, "bf16", 16, "bfloat16", torch.bfloat16, False, False),
    (
        PrecisionType.FP8_E4M3,
        "fp8_e4m3",
        8,
        "float8_e4m3fn",
        torch.float8_e4m3fn,
        False,
        True,
    ),
    (
        PrecisionType.FP8_E5M2,
        "fp8_e5m2",
        8,
        "float8_e5m2",
        torch.float8_e5m2,
        False,
        True,
    ),
    (
        PrecisionType.FP8_E4M3FNUZ,
        "fp8_e4m3fnuz",
        8,
        "float8_e4m3fnuz",
        torch.float8_e4m3fnuz,
        False,
        True,
    ),
    (
        PrecisionType.FP8_E5M2FNUZ,
        "fp8_e5m2fnuz",
        8,
        "float8_e5m2fnuz",
        torch.float8_e5m2fnuz,
        False,
        True,
    ),
    (
        PrecisionType.FP4_E2M1,
        "fp4_e2m1",
        4,
        "float4_e2m1fn_x2",
        torch.float4_e2m1fn_x2,
        True,
        True,
    ),
    (PrecisionType.INT16, "int16", 16, "int16", torch.int16, True, False),
    (PrecisionType.INT32, "int32", 32, "int32", torch.int32, True, False),
    (PrecisionType.INT8, "int8", 8, "int8", torch.int8, True, True),
    (PrecisionType.INT4, "int4", 4, None, None, True, True),
    (PrecisionType.UINT8, "uint8", 8, "uint8", torch.uint8, True, True),
    (PrecisionType.UINT4, "uint4", 4, None, None, True, True),
    (PrecisionType.NF4, "nf4", 4, None, None, True, True),
]

# Precisions with a native dtype wider than 8 bits. Being storable and
# computable is not the same as being runnable: the two integer members of
# this list are refused as execution precisions, which is what
# EXECUTION_PRECISIONS below is for.
WIDE_PRECISIONS = [
    PrecisionType.FP64,
    PrecisionType.FP32,
    PrecisionType.FP16,
    PrecisionType.BF16,
    PrecisionType.INT16,
    PrecisionType.INT32,
]

# The only precisions is_supported() / supports_model_execution() accept: a
# native dtype, wider than 8 bits, and not a quantized format. An integer
# weight is a code that means nothing without the scale stored beside it, so
# int16 and int32 are reachable through the Quantization Manager rather than
# as a precision a model runs in.
EXECUTION_PRECISIONS = [
    PrecisionType.FP64,
    PrecisionType.FP32,
    PrecisionType.FP16,
    PrecisionType.BF16,
]

# Wide, natively supported, and still refused for execution.
INTEGER_STORAGE_PRECISIONS = [
    PrecisionType.INT16,
    PrecisionType.INT32,
]

DTYPELESS_PRECISIONS = [
    PrecisionType.INT4,
    PrecisionType.UINT4,
    PrecisionType.NF4,
]

NARROW_PRECISIONS = [member for member, *_ in MEMBERS if member not in WIDE_PRECISIONS]

# Everything the loader refuses: the narrow formats plus the wide integers.
NON_EXECUTION_PRECISIONS = [
    member for member, *_ in MEMBERS if member not in EXECUTION_PRECISIONS
]

REAL_ONES = torch.ones


@pytest.fixture(autouse=True)
def clear_support_cache():
    PrecisionManager.clear_cache()
    yield
    PrecisionManager.clear_cache()


def ones_ignoring(*ignored):
    """torch.ones that silently drops the given keyword arguments."""

    def factory(*args, **kwargs):
        for key in ignored:
            kwargs.pop(key, None)
        return REAL_ONES(*args, **kwargs)

    return factory


def zeros_instead(*args, **kwargs):
    return torch.zeros(*args, **kwargs)


# ---------------------------------------------------------------------------
# PrecisionType - members
# ---------------------------------------------------------------------------


class TestPrecisionTypeMembers:

    def test_is_a_str_enum(self):
        assert issubclass(PrecisionType, str)
        assert PrecisionType.FP32 == "fp32"
        assert "fp32" == PrecisionType.FP32

    def test_member_count(self):
        assert len(list(PrecisionType)) == len(MEMBERS)

    def test_declaration_order(self):
        assert list(PrecisionType) == [member for member, *_ in MEMBERS]

    @pytest.mark.parametrize(
        "member, value, bits, dtype_name", [row[:4] for row in MEMBERS]
    )
    def test_new_populates_value_bits_and_dtype_name(
        self, member, value, bits, dtype_name
    ):
        assert member.value == value
        assert member.bits == bits
        assert member.dtype_name == dtype_name

    @pytest.mark.parametrize("member, value", [(row[0], row[1]) for row in MEMBERS])
    def test_lookup_by_value(self, member, value):
        assert PrecisionType(value) is member

    def test_values_are_unique(self):
        values = [member.value for member in PrecisionType]
        assert len(values) == len(set(values))

    def test_string_content_is_the_value_not_the_name(self):
        assert str.__str__(PrecisionType.FP8_E4M3) == "fp8_e4m3"

    @pytest.mark.parametrize("value", ["fp128", "", "FP32", "int2", "float32"])
    def test_unknown_value_rejected(self, value):
        with pytest.raises(ValueError, match="not a valid PrecisionType"):
            PrecisionType(value)

    def test_bits_are_powers_of_two(self):
        assert {member.bits for member in PrecisionType} == {4, 8, 16, 32, 64}


# ---------------------------------------------------------------------------
# PrecisionType.dtype
# ---------------------------------------------------------------------------


class TestPrecisionTypeDtype:

    @pytest.mark.parametrize("member, dtype", [(row[0], row[4]) for row in MEMBERS])
    def test_resolves_to_the_torch_dtype(self, member, dtype):
        assert member.dtype is dtype

    @pytest.mark.parametrize("member", DTYPELESS_PRECISIONS)
    def test_none_when_no_dtype_name_is_configured(self, member):
        assert member.dtype_name is None
        assert member.dtype is None

    def test_none_when_torch_lacks_the_named_dtype(self, monkeypatch):
        """getattr's default arm: a dtype_name torch does not export."""
        monkeypatch.setattr(PrecisionType.FP32, "dtype_name", "float_does_not_exist")
        assert PrecisionType.FP32.dtype is None

    def test_a_non_dtype_attribute_is_returned_unchecked(self, monkeypatch):
        """Documents a gap: the property never verifies that what it found on
        torch is actually a torch.dtype."""
        monkeypatch.setattr(PrecisionType.FP32, "dtype_name", "nn")
        assert PrecisionType.FP32.dtype is torch.nn

    def test_every_resolved_dtype_is_a_torch_dtype(self):
        for member in PrecisionType:
            if member.dtype is not None:
                assert isinstance(member.dtype, torch.dtype)


# ---------------------------------------------------------------------------
# PrecisionType - derived properties
# ---------------------------------------------------------------------------


class TestPrecisionTypeBytesPerParameter:

    @pytest.mark.parametrize(
        "member, expected",
        [(row[0], row[2] / 8) for row in MEMBERS],
    )
    def test_bits_divided_by_eight(self, member, expected):
        assert member.bytes_per_parameter == expected

    def test_sub_byte_precisions_are_fractional(self):
        assert PrecisionType.INT4.bytes_per_parameter == 0.5
        assert PrecisionType.NF4.bytes_per_parameter == 0.5

    def test_returns_a_float(self):
        assert isinstance(PrecisionType.FP32.bytes_per_parameter, float)
        assert PrecisionType.FP32.bytes_per_parameter == 4.0


class TestRequiresQuantization:

    @pytest.mark.parametrize("member, expected", [(row[0], row[5]) for row in MEMBERS])
    def test_table(self, member, expected):
        assert member.requires_quantization is expected

    @pytest.mark.parametrize(
        "member",
        [
            PrecisionType.INT8,
            PrecisionType.INT4,
            PrecisionType.UINT8,
            PrecisionType.UINT4,
            PrecisionType.NF4,
        ],
    )
    def test_integer_and_nf_prefixes_match(self, member):
        assert member.requires_quantization is True

    def test_fp4_matches_on_bit_width_not_prefix(self):
        """The prefix test fails for "fp4_e2m1"; the bits == 4 arm catches it."""
        assert PrecisionType.FP4_E2M1.value.startswith(("int", "uint", "nf")) is False
        assert PrecisionType.FP4_E2M1.requires_quantization is True

    @pytest.mark.parametrize(
        "member",
        [
            PrecisionType.FP64,
            PrecisionType.FP32,
            PrecisionType.FP16,
            PrecisionType.BF16,
            PrecisionType.FP8_E4M3,
            PrecisionType.FP8_E5M2,
        ],
    )
    def test_float_formats_above_four_bits_do_not(self, member):
        assert member.requires_quantization is False


class TestRequiresSpecializedBackend:

    @pytest.mark.parametrize("member, expected", [(row[0], row[6]) for row in MEMBERS])
    def test_table(self, member, expected):
        assert member.requires_specialized_backend is expected

    def test_boundary_is_eight_bits_inclusive(self):
        assert PrecisionType.INT8.bits == 8
        assert PrecisionType.INT8.requires_specialized_backend is True
        assert PrecisionType.FP16.bits == 16
        assert PrecisionType.FP16.requires_specialized_backend is False

    def test_matches_the_wide_precision_set(self):
        wide = [m for m in PrecisionType if not m.requires_specialized_backend]
        assert wide == WIDE_PRECISIONS


# ---------------------------------------------------------------------------
# PrecisionInfo
# ---------------------------------------------------------------------------


class TestPrecisionInfo:

    def test_field_order_and_defaults(self):
        assert [f.name for f in fields(PrecisionInfo)] == [
            "precision_type",
            "dtype",
            "bits",
            "requires_quantization",
            "requires_specialized_backend",
            "supports_direct_model_execution",
        ]
        info = PrecisionInfo(PrecisionType.FP32, torch.float32, 32)
        assert info.requires_quantization is False
        assert info.requires_specialized_backend is False
        assert info.supports_direct_model_execution is False

    def test_first_three_fields_are_required(self):
        with pytest.raises(TypeError):
            PrecisionInfo()
        with pytest.raises(TypeError):
            PrecisionInfo(PrecisionType.FP32, torch.float32)

    def test_accepts_a_null_dtype(self):
        info = PrecisionInfo(PrecisionType.NF4, None, 4)
        assert info.dtype is None

    def test_frozen(self):
        info = PrecisionInfo(PrecisionType.FP32, torch.float32, 32)
        with pytest.raises(FrozenInstanceError):
            info.bits = 16

    def test_value_equality_and_hashable(self):
        a = PrecisionInfo(PrecisionType.FP32, torch.float32, 32)
        b = PrecisionInfo(PrecisionType.FP32, torch.float32, 32)
        c = PrecisionInfo(PrecisionType.FP16, torch.float16, 16)
        assert a == b
        assert a != c
        assert len({a, b}) == 1

    @pytest.mark.parametrize(
        "bits, expected", [(64, 8.0), (32, 4.0), (16, 2.0), (8, 1.0), (4, 0.5)]
    )
    def test_bytes_per_parameter_property(self, bits, expected):
        info = PrecisionInfo(PrecisionType.FP32, torch.float32, bits)
        assert info.bytes_per_parameter == expected

    @pytest.mark.parametrize(
        "dtype, width",
        [
            (torch.float64, 8),
            (torch.float32, 4),
            (torch.float16, 2),
            (torch.bfloat16, 2),
            (torch.int8, 1),
            (torch.uint8, 1),
            (torch.bool, 1),
        ],
    )
    def test_get_bytes_per_parameter(self, dtype, width):
        assert PrecisionInfo.get_bytes_per_parameter(dtype) == width

    def test_get_bytes_per_parameter_is_callable_from_an_instance(self):
        info = PrecisionInfo(PrecisionType.FP16, torch.float16, 16)
        assert info.get_bytes_per_parameter(info.dtype) == 2

    def test_get_bytes_per_parameter_rejects_a_non_dtype(self):
        with pytest.raises(TypeError):
            PrecisionInfo.get_bytes_per_parameter("fp32")


# ---------------------------------------------------------------------------
# PrecisionManager.get_precision_info
# ---------------------------------------------------------------------------


class TestGetPrecisionInfo:

    @pytest.mark.parametrize("row", MEMBERS, ids=[row[1] for row in MEMBERS])
    def test_mirrors_the_enum_member(self, row):
        member, _value, bits, _name, dtype, quantized, specialized = row
        info = PrecisionManager.get_precision_info(member)
        assert info == PrecisionInfo(
            precision_type=member,
            dtype=dtype,
            bits=bits,
            requires_quantization=quantized,
            requires_specialized_backend=specialized,
            supports_direct_model_execution=member in EXECUTION_PRECISIONS,
        )

    @pytest.mark.parametrize("value", ["fp32", "bf16", "int4"])
    def test_coerces_a_raw_string(self, value):
        info = PrecisionManager.get_precision_info(value)
        assert info.precision_type is PrecisionType(value)

    def test_unknown_precision_rejected(self):
        with pytest.raises(ValueError, match="not a valid PrecisionType"):
            PrecisionManager.get_precision_info("fp128")

    def test_none_rejected(self):
        with pytest.raises(ValueError, match="not a valid PrecisionType"):
            PrecisionManager.get_precision_info(None)

    def test_builds_a_fresh_instance_each_call(self):
        first = PrecisionManager.get_precision_info(PrecisionType.FP32)
        second = PrecisionManager.get_precision_info(PrecisionType.FP32)
        assert first == second
        assert first is not second

    @pytest.mark.parametrize("member", DTYPELESS_PRECISIONS)
    def test_dtypeless_precisions_report_no_dtype(self, member):
        assert PrecisionManager.get_precision_info(member).dtype is None

    def test_bytes_per_parameter_agrees_with_the_member(self):
        for member in PrecisionType:
            info = PrecisionManager.get_precision_info(member)
            assert info.bytes_per_parameter == member.bytes_per_parameter


# ---------------------------------------------------------------------------
# PrecisionManager.get_dtype
# ---------------------------------------------------------------------------


class TestGetDtype:

    @pytest.mark.parametrize(
        "member, dtype",
        [(row[0], row[4]) for row in MEMBERS if row[4] is not None],
        ids=[row[1] for row in MEMBERS if row[4] is not None],
    )
    def test_returns_the_torch_dtype(self, member, dtype):
        assert PrecisionManager.get_dtype(member) is dtype

    def test_coerces_a_raw_string(self):
        assert PrecisionManager.get_dtype("bf16") is torch.bfloat16

    @pytest.mark.parametrize("member", DTYPELESS_PRECISIONS)
    def test_dtypeless_precision_raises(self, member):
        with pytest.raises(ValueError, match="has no configured native PyTorch dtype"):
            PrecisionManager.get_dtype(member)

    def test_error_message_names_the_precision(self):
        with pytest.raises(ValueError) as exc:
            PrecisionManager.get_dtype(PrecisionType.NF4)
        assert "nf4" in str(exc.value)

    def test_unknown_precision_raises(self):
        with pytest.raises(ValueError, match="not a valid PrecisionType"):
            PrecisionManager.get_dtype("fp128")

    def test_a_dtype_name_torch_lacks_also_raises(self, monkeypatch):
        monkeypatch.setattr(PrecisionType.FP32, "dtype_name", "float_absent")
        with pytest.raises(ValueError, match="has no configured native PyTorch dtype"):
            PrecisionManager.get_dtype(PrecisionType.FP32)


# ---------------------------------------------------------------------------
# PrecisionManager.normalize_device
# ---------------------------------------------------------------------------


class TestNormalizeDevice:

    def test_cpu(self):
        assert PrecisionManager.normalize_device(CPU) == CPU

    def test_cpu_index_is_dropped(self):
        normalized = PrecisionManager.normalize_device(CPU_INDEXED)
        assert normalized == CPU
        assert normalized.index is None

    def test_mps_without_an_index_is_pinned_to_zero(self):
        normalized = PrecisionManager.normalize_device(MPS)
        assert normalized == torch.device("mps", 0)
        assert normalized.index == 0

    def test_mps_zero_is_accepted(self):
        assert PrecisionManager.normalize_device(
            torch.device("mps", 0)
        ) == torch.device("mps", 0)

    def test_mps_nonzero_index_rejected(self):
        with pytest.raises(ValueError, match="Invalid MPS device index: 1"):
            PrecisionManager.normalize_device(torch.device("mps", 1))

    def test_cuda_explicit_index_in_range(self):
        with (
            patch("torch.cuda.device_count", return_value=4),
            patch("torch.cuda.current_device") as mock_current,
        ):
            normalized = PrecisionManager.normalize_device(torch.device("cuda", 2))
        assert normalized == torch.device("cuda", 2)
        mock_current.assert_not_called()

    def test_cuda_index_zero_is_not_treated_as_missing(self):
        with (
            patch("torch.cuda.device_count", return_value=1),
            patch("torch.cuda.current_device") as mock_current,
        ):
            assert PrecisionManager.normalize_device(CUDA0) == torch.device("cuda", 0)
        mock_current.assert_not_called()

    def test_cuda_without_an_index_uses_current_device(self):
        with (
            patch("torch.cuda.device_count", return_value=4),
            patch("torch.cuda.current_device", return_value=3) as mock_current,
        ):
            normalized = PrecisionManager.normalize_device(CUDA)
        assert normalized == torch.device("cuda", 3)
        mock_current.assert_called_once_with()

    def test_cuda_index_equal_to_device_count_rejected(self):
        with patch("torch.cuda.device_count", return_value=1):
            with pytest.raises(ValueError, match="Invalid CUDA device index: 1"):
                PrecisionManager.normalize_device(torch.device("cuda", 1))

    def test_cuda_index_above_device_count_rejected(self):
        with patch("torch.cuda.device_count", return_value=2):
            with pytest.raises(ValueError, match="Invalid CUDA device index: 9"):
                PrecisionManager.normalize_device(torch.device("cuda", 9))

    def test_cuda_negative_current_device_rejected(self):
        with (
            patch("torch.cuda.device_count", return_value=2),
            patch("torch.cuda.current_device", return_value=-1),
        ):
            with pytest.raises(ValueError, match="Invalid CUDA device index: -1"):
                PrecisionManager.normalize_device(CUDA)

    def test_cuda_with_no_visible_devices_rejected(self):
        with patch("torch.cuda.device_count", return_value=0):
            with pytest.raises(ValueError, match="Invalid CUDA device index"):
                PrecisionManager.normalize_device(CUDA0)

    def test_unsupported_device_rejected(self):
        with pytest.raises(ValueError, match="Unsupported device"):
            PrecisionManager.normalize_device(UNSUPPORTED_DEVICE)

    def test_unsupported_device_message_names_the_device(self):
        with pytest.raises(ValueError) as exc:
            PrecisionManager.normalize_device(UNSUPPORTED_DEVICE)
        assert "meta" in str(exc.value)

    def test_availability_is_not_consulted(self):
        """normalize_device only validates shape, never whether the hardware
        is actually present."""
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.cuda.device_count", return_value=1),
        ):
            assert PrecisionManager.normalize_device(CUDA0) == torch.device("cuda", 0)

    def test_returns_torch_devices(self):
        for device in (CPU, MPS):
            assert isinstance(PrecisionManager.normalize_device(device), torch.device)


# ---------------------------------------------------------------------------
# PrecisionManager.probe_precision
# ---------------------------------------------------------------------------


class TestProbePrecision:

    @pytest.mark.parametrize("member", WIDE_PRECISIONS)
    def test_native_float_formats_pass_on_cpu(self, member):
        assert PrecisionManager.probe_precision(CPU, member) is True

    @pytest.mark.parametrize(
        "member",
        [
            PrecisionType.FP8_E4M3,
            PrecisionType.FP8_E5M2,
            PrecisionType.FP8_E4M3FNUZ,
            PrecisionType.FP8_E5M2FNUZ,
            PrecisionType.INT8,
            PrecisionType.UINT8,
        ],
    )
    def test_eight_bit_formats_also_compute_on_cpu(self, member):
        """The probe is a pure capability test; is_supported() still refuses
        these because they need a specialized backend."""
        assert PrecisionManager.probe_precision(CPU, member) is True
        assert PrecisionManager.is_supported(CPU, member) is False

    def test_fp4_is_not_implemented_on_cpu(self):
        assert PrecisionManager.probe_precision(CPU, PrecisionType.FP4_E2M1) is False

    @pytest.mark.parametrize("member", DTYPELESS_PRECISIONS)
    def test_dtypeless_precision_short_circuits(self, member):
        with patch("torch.ones") as mock_ones:
            assert PrecisionManager.probe_precision(CPU, member) is False
        mock_ones.assert_not_called()

    def test_coerces_a_raw_string(self):
        assert PrecisionManager.probe_precision(CPU, "fp32") is True

    def test_unknown_precision_raises(self):
        with pytest.raises(ValueError, match="not a valid PrecisionType"):
            PrecisionManager.probe_precision(CPU, "fp128")

    def test_rejects_a_dtype_mismatch(self):
        with patch("torch.ones", side_effect=ones_ignoring("dtype")):
            assert PrecisionManager.probe_precision(CPU, PrecisionType.FP16) is False

    def test_rejects_a_device_type_mismatch(self):
        with (
            patch("torch.ones", side_effect=ones_ignoring("device")),
            patch.object(mod.DeviceManager, "synchronize"),
        ):
            assert PrecisionManager.probe_precision(MPS, PrecisionType.FP32) is False

    def test_rejects_a_device_index_mismatch(self):
        """A cpu:0 request yields a tensor whose device index is None."""
        assert (
            PrecisionManager.probe_precision(CPU_INDEXED, PrecisionType.FP32) is False
        )

    def test_rejects_a_wrong_numerical_result(self):
        with patch("torch.ones", side_effect=zeros_instead):
            assert PrecisionManager.probe_precision(CPU, PrecisionType.FP32) is False

    def test_out_of_memory_is_re_raised(self):
        with patch("torch.ones", side_effect=torch.OutOfMemoryError("oom")):
            with pytest.raises(torch.OutOfMemoryError):
                PrecisionManager.probe_precision(CPU, PrecisionType.FP32)

    @pytest.mark.parametrize(
        "error",
        [
            RuntimeError("no kernel"),
            TypeError("bad dtype"),
            NotImplementedError("not implemented"),
        ],
        ids=["runtime", "type", "not-implemented"],
    )
    def test_expected_failures_return_false(self, error):
        with patch("torch.ones", side_effect=error):
            assert PrecisionManager.probe_precision(CPU, PrecisionType.FP32) is False

    def test_unexpected_exceptions_propagate(self):
        """ValueError is not in the handled tuple."""
        with patch("torch.ones", side_effect=ValueError("surprise")):
            with pytest.raises(ValueError, match="surprise"):
                PrecisionManager.probe_precision(CPU, PrecisionType.FP32)

    def test_an_unsynchronizable_device_propagates(self):
        """Documents a sharp edge: tensors allocate on meta, then
        DeviceManager.synchronize() rejects the device with a ValueError that
        the probe does not handle."""
        with pytest.raises(ValueError, match="Unsupported device"):
            PrecisionManager.probe_precision(UNSUPPORTED_DEVICE, PrecisionType.FP32)

    def test_synchronizes_the_device(self):
        with patch.object(mod.DeviceManager, "synchronize") as mock_sync:
            PrecisionManager.probe_precision(CPU, PrecisionType.FP32)
        mock_sync.assert_called_once_with(CPU)

    def test_does_not_touch_the_cache(self):
        PrecisionManager.probe_precision(CPU, PrecisionType.FP32)
        assert PrecisionManager._support_cache == {}

    def test_returns_a_plain_bool(self):
        result = PrecisionManager.probe_precision(CPU, PrecisionType.FP32)
        assert type(result) is bool


# ---------------------------------------------------------------------------
# PrecisionManager.is_supported
# ---------------------------------------------------------------------------


class TestIsSupported:

    @pytest.mark.parametrize("member", EXECUTION_PRECISIONS)
    def test_the_wide_float_precisions_are_supported_on_cpu(self, member):
        assert PrecisionManager.is_supported(CPU, member) is True

    @pytest.mark.parametrize("member", NARROW_PRECISIONS)
    def test_narrow_precisions_are_refused(self, member):
        assert PrecisionManager.is_supported(CPU, member) is False

    @pytest.mark.parametrize("member", INTEGER_STORAGE_PRECISIONS)
    def test_wide_integer_precisions_are_refused_for_execution(self, member):
        """int16 and int32 convert and compute here, and still are not
        execution precisions: an integer weight is a code, and the scale
        that gives it meaning lives with the Quantization Manager."""
        assert PrecisionManager.is_supported(CPU, member) is False
        assert PrecisionManager.supports_model_execution(CPU, member) is False

    @pytest.mark.parametrize("member", INTEGER_STORAGE_PRECISIONS)
    def test_integer_storage_and_arithmetic_are_still_reported(self, member):
        """Refusing execution withdraws no backend capability."""
        assert PrecisionManager.supports_storage(CPU, member) is True
        assert PrecisionManager.supports_conversion(CPU, member) is True
        assert PrecisionManager.supports_computation(CPU, member) is True

    @pytest.mark.parametrize("member", INTEGER_STORAGE_PRECISIONS)
    def test_the_refusal_names_quantization_as_the_route(self, member):
        reason = PrecisionManager.model_execution_rejection(CPU, member)
        assert reason is not None
        assert "Quantization Manager" in reason

    @pytest.mark.parametrize("member", DTYPELESS_PRECISIONS)
    def test_dtypeless_precisions_are_refused_without_probing(self, member):
        with patch.object(PrecisionManager, "probe_precision") as mock_probe:
            assert PrecisionManager.is_supported(CPU, member) is False
        mock_probe.assert_not_called()

    def test_specialized_backends_are_refused_without_probing(self):
        with patch.object(PrecisionManager, "probe_precision") as mock_probe:
            assert PrecisionManager.is_supported(CPU, PrecisionType.INT8) is False
        mock_probe.assert_not_called()

    def test_unavailable_hardware_is_refused_without_probing(self):
        with (
            patch.object(mod.DeviceManager, "is_available", return_value=False),
            patch.object(PrecisionManager, "probe_precision") as mock_probe,
        ):
            assert PrecisionManager.is_supported(CPU, PrecisionType.FP32) is False
        mock_probe.assert_not_called()

    def test_unavailable_mps_is_refused(self):
        with patch("torch.backends.mps.is_available", return_value=False):
            assert PrecisionManager.is_supported(MPS, PrecisionType.FP32) is False

    def test_unavailable_cuda_is_refused(self):
        with patch("torch.cuda.is_available", return_value=False):
            assert PrecisionManager.is_supported(CUDA0, PrecisionType.FP32) is False

    def test_a_device_normalize_rejects_is_refused_without_probing(self):
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.device_count", return_value=0),
            patch.object(PrecisionManager, "probe_precision") as mock_probe,
        ):
            assert PrecisionManager.is_supported(CUDA0, PrecisionType.FP32) is False
        mock_probe.assert_not_called()

    def test_device_outside_device_type_raises(self):
        with pytest.raises(ValueError, match="not a valid DeviceType"):
            PrecisionManager.is_supported(UNSUPPORTED_DEVICE, PrecisionType.FP32)

    def test_unknown_precision_raises(self):
        with pytest.raises(ValueError, match="not a valid PrecisionType"):
            PrecisionManager.is_supported(CPU, "fp128")

    def test_coerces_a_raw_string(self):
        assert PrecisionManager.is_supported(CPU, "fp32") is True

    def test_result_is_cached_per_device_and_precision(self):
        with patch.object(
            PrecisionManager, "probe_precision", return_value=True
        ) as mock_probe:
            assert PrecisionManager.is_supported(CPU, PrecisionType.FP32) is True
            assert PrecisionManager.is_supported(CPU, PrecisionType.FP32) is True
        mock_probe.assert_called_once_with(CPU, PrecisionType.FP32)

    def test_a_negative_result_is_cached_too(self):
        with patch.object(
            PrecisionManager, "probe_precision", return_value=False
        ) as mock_probe:
            assert PrecisionManager.is_supported(CPU, PrecisionType.FP32) is False
            assert PrecisionManager.is_supported(CPU, PrecisionType.FP32) is False
        assert mock_probe.call_count == 1

    def test_cache_key_uses_the_normalized_device(self):
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.device_count", return_value=1),
            patch("torch.cuda.current_device", return_value=0),
            patch.object(
                PrecisionManager, "probe_precision", return_value=True
            ) as mock_probe,
        ):
            assert PrecisionManager.is_supported(CUDA, PrecisionType.FP32) is True
            assert PrecisionManager.is_supported(CUDA0, PrecisionType.FP32) is True
        assert mock_probe.call_count == 1
        assert list(PrecisionManager._support_cache) == [("cuda:0", PrecisionType.FP32)]

    def test_precisions_are_cached_separately(self):
        with patch.object(
            PrecisionManager, "probe_precision", return_value=True
        ) as mock_probe:
            PrecisionManager.is_supported(CPU, PrecisionType.FP32)
            PrecisionManager.is_supported(CPU, PrecisionType.FP16)
        assert mock_probe.call_count == 2
        assert len(PrecisionManager._support_cache) == 2

    def test_cache_is_keyed_on_the_device_string(self):
        PrecisionManager.is_supported(CPU, PrecisionType.FP32)
        assert PrecisionManager._support_cache == {("cpu", PrecisionType.FP32): True}

    def test_a_cleared_cache_probes_again(self):
        with patch.object(
            PrecisionManager, "probe_precision", return_value=True
        ) as mock_probe:
            PrecisionManager.is_supported(CPU, PrecisionType.FP32)
            PrecisionManager.clear_cache()
            PrecisionManager.is_supported(CPU, PrecisionType.FP32)
        assert mock_probe.call_count == 2

    def test_out_of_memory_from_the_probe_propagates(self):
        with patch.object(
            PrecisionManager,
            "probe_precision",
            side_effect=torch.OutOfMemoryError("oom"),
        ):
            with pytest.raises(torch.OutOfMemoryError):
                PrecisionManager.is_supported(CPU, PrecisionType.FP32)
        assert PrecisionManager._support_cache == {}


# ---------------------------------------------------------------------------
# PrecisionManager.select_precision
# ---------------------------------------------------------------------------


class TestSelectPrecision:

    @pytest.mark.parametrize("member", EXECUTION_PRECISIONS)
    def test_returns_a_supported_precision(self, member):
        assert PrecisionManager.select_precision(CPU, member) is member

    @pytest.mark.parametrize("member", INTEGER_STORAGE_PRECISIONS)
    def test_a_wide_integer_precision_is_rejected_with_a_reason(self, member):
        with pytest.raises(ValueError) as exc:
            PrecisionManager.select_precision(CPU, member)
        assert "is not supported by the current" in str(exc.value)
        assert "Quantization Manager" in str(exc.value)

    def test_coerces_a_raw_string_to_the_enum(self):
        selected = PrecisionManager.select_precision(CPU, "bf16")
        assert selected is PrecisionType.BF16
        assert isinstance(selected, PrecisionType)

    def test_unknown_precision_value_raises(self):
        with pytest.raises(ValueError, match="not a valid PrecisionType"):
            PrecisionManager.select_precision(CPU, "fp128")

    @pytest.mark.parametrize("member", NARROW_PRECISIONS)
    def test_unsupported_precision_raises(self, member):
        with pytest.raises(ValueError, match="is not supported by the current"):
            PrecisionManager.select_precision(CPU, member)

    def test_error_message_names_the_precision_and_device(self):
        with pytest.raises(ValueError) as exc:
            PrecisionManager.select_precision(CPU, PrecisionType.NF4)
        message = str(exc.value)
        assert "nf4" in message
        assert "cpu" in message
        assert "model loader" in message

    def test_unavailable_hardware_raises(self):
        with patch("torch.cuda.is_available", return_value=False):
            with pytest.raises(ValueError, match="is not supported by the current"):
                PrecisionManager.select_precision(CUDA0, PrecisionType.FP32)

    def test_device_outside_device_type_raises(self):
        with pytest.raises(ValueError, match="not a valid DeviceType"):
            PrecisionManager.select_precision(UNSUPPORTED_DEVICE, PrecisionType.FP32)


# ---------------------------------------------------------------------------
# PrecisionManager.estimate_weight_memory
# ---------------------------------------------------------------------------


class TestEstimateWeightMemory:

    @pytest.mark.parametrize("value", [1.0, 0.5, "8", None, [8], True, False])
    def test_non_int_count_rejected(self, value):
        with pytest.raises(ValueError, match="Parameter count must be an integer"):
            PrecisionManager.estimate_weight_memory(value, PrecisionType.FP32)

    @pytest.mark.parametrize("value", [-1, -8, -1_000_000])
    def test_negative_count_rejected(self, value):
        with pytest.raises(ValueError, match="Parameter count cannot be negative"):
            PrecisionManager.estimate_weight_memory(value, PrecisionType.FP32)

    def test_type_is_checked_before_sign(self):
        with pytest.raises(ValueError, match="must be an integer"):
            PrecisionManager.estimate_weight_memory(-1.0, PrecisionType.FP32)

    def test_count_is_validated_before_precision(self):
        with pytest.raises(ValueError, match="Parameter count cannot be negative"):
            PrecisionManager.estimate_weight_memory(-1, "fp128")

    @pytest.mark.parametrize("member", list(PrecisionType))
    def test_zero_parameters(self, member):
        assert PrecisionManager.estimate_weight_memory(0, member) == 0

    @pytest.mark.parametrize(
        "member, expected",
        [
            (PrecisionType.FP64, 8_000),
            (PrecisionType.FP32, 4_000),
            (PrecisionType.FP16, 2_000),
            (PrecisionType.BF16, 2_000),
            (PrecisionType.FP8_E4M3, 1_000),
            (PrecisionType.INT8, 1_000),
            (PrecisionType.INT4, 500),
            (PrecisionType.NF4, 500),
        ],
    )
    def test_width_times_count(self, member, expected):
        assert PrecisionManager.estimate_weight_memory(1_000, member) == expected

    @pytest.mark.parametrize(
        "count, expected", [(1, 1), (2, 1), (3, 2), (4, 2), (7, 4), (8, 4)]
    )
    def test_sub_byte_precision_rounds_up(self, count, expected):
        assert (
            PrecisionManager.estimate_weight_memory(count, PrecisionType.INT4)
            == expected
        )

    def test_byte_aligned_precision_needs_no_rounding(self):
        for count in range(1, 9):
            assert (
                PrecisionManager.estimate_weight_memory(count, PrecisionType.FP32)
                == count * 4
            )

    def test_seven_billion_parameters_in_fp16(self):
        assert (
            PrecisionManager.estimate_weight_memory(7_000_000_000, PrecisionType.FP16)
            == 14_000_000_000
        )

    def test_fp32_is_twice_fp16(self):
        count = 1_234_567
        assert PrecisionManager.estimate_weight_memory(
            count, PrecisionType.FP32
        ) == 2 * PrecisionManager.estimate_weight_memory(count, PrecisionType.FP16)

    def test_coerces_a_raw_string(self):
        assert PrecisionManager.estimate_weight_memory(10, "fp32") == 40

    def test_unknown_precision_raises(self):
        with pytest.raises(ValueError, match="not a valid PrecisionType"):
            PrecisionManager.estimate_weight_memory(10, "fp128")

    def test_returns_an_int(self):
        result = PrecisionManager.estimate_weight_memory(3, PrecisionType.NF4)
        assert type(result) is int
        assert result == 2

    def test_does_not_require_a_native_dtype(self):
        """Sizing works for quantized formats torch cannot represent."""
        assert (
            PrecisionManager.estimate_weight_memory(1_000, PrecisionType.UINT4) == 500
        )


# ---------------------------------------------------------------------------
# PrecisionManager.get_supported_precisions
# ---------------------------------------------------------------------------


class TestGetSupportedPrecisions:

    def test_cpu_supports_the_wide_float_formats(self):
        assert PrecisionManager.get_supported_precisions(CPU) == (
            EXECUTION_PRECISIONS
        )

    def test_the_listing_excludes_the_wide_integer_formats(self):
        listed = PrecisionManager.get_supported_precisions(CPU)
        for member in INTEGER_STORAGE_PRECISIONS:
            assert member not in listed

    def test_result_follows_enum_declaration_order(self):
        with patch.object(PrecisionManager, "is_supported", return_value=True):
            assert PrecisionManager.get_supported_precisions(CPU) == list(PrecisionType)

    def test_empty_when_nothing_is_supported(self):
        with patch.object(PrecisionManager, "is_supported", return_value=False):
            assert PrecisionManager.get_supported_precisions(CPU) == []

    def test_unavailable_hardware_yields_nothing(self):
        with patch.object(mod.DeviceManager, "is_available", return_value=False):
            assert PrecisionManager.get_supported_precisions(CPU) == []

    def test_every_precision_is_consulted(self):
        with patch.object(
            PrecisionManager, "is_supported", return_value=False
        ) as mock_supported:
            PrecisionManager.get_supported_precisions(CPU)
        assert mock_supported.call_count == len(list(PrecisionType))

    def test_returns_precision_type_members(self):
        for member in PrecisionManager.get_supported_precisions(CPU):
            assert isinstance(member, PrecisionType)

    def test_each_result_is_selectable(self):
        for member in PrecisionManager.get_supported_precisions(CPU):
            assert PrecisionManager.select_precision(CPU, member) is member

    def test_device_outside_device_type_raises(self):
        with pytest.raises(ValueError, match="not a valid DeviceType"):
            PrecisionManager.get_supported_precisions(UNSUPPORTED_DEVICE)


# ---------------------------------------------------------------------------
# PrecisionManager.discover_dtypes
# ---------------------------------------------------------------------------


class TestDiscoverDtypes:

    def test_returns_a_name_to_dtype_mapping(self):
        discovered = PrecisionManager.discover_dtypes()
        assert isinstance(discovered, dict)
        assert discovered["float32"] is torch.float32
        assert discovered["bfloat16"] is torch.bfloat16

    def test_every_value_is_a_dtype(self):
        assert all(
            isinstance(value, torch.dtype)
            for value in PrecisionManager.discover_dtypes().values()
        )

    def test_every_key_resolves_on_torch(self):
        for name, dtype in PrecisionManager.discover_dtypes().items():
            assert getattr(torch, name) is dtype

    def test_non_dtype_attributes_are_excluded(self):
        discovered = PrecisionManager.discover_dtypes()
        for name in ("nn", "ones", "Tensor", "__version__"):
            assert name not in discovered

    def test_covers_every_configured_dtype_name(self):
        discovered = PrecisionManager.discover_dtypes()
        for member in PrecisionType:
            if member.dtype is not None:
                assert member.dtype_name in discovered

    def test_is_not_empty(self):
        assert len(PrecisionManager.discover_dtypes()) > 5

    def test_builds_a_fresh_dict_each_call(self):
        first = PrecisionManager.discover_dtypes()
        first["injected"] = torch.float32
        assert "injected" not in PrecisionManager.discover_dtypes()


# ---------------------------------------------------------------------------
# PrecisionManager.clear_cache
# ---------------------------------------------------------------------------


class TestClearCache:

    def test_empties_a_populated_cache(self):
        PrecisionManager.is_supported(CPU, PrecisionType.FP32)
        assert PrecisionManager._support_cache
        assert PrecisionManager.clear_cache() is None
        assert PrecisionManager._support_cache == {}

    def test_is_idempotent(self):
        PrecisionManager.clear_cache()
        PrecisionManager.clear_cache()
        assert PrecisionManager._support_cache == {}

    def test_keeps_the_same_dict_object(self):
        cache = PrecisionManager._support_cache
        PrecisionManager.is_supported(CPU, PrecisionType.FP32)
        PrecisionManager.clear_cache()
        assert PrecisionManager._support_cache is cache


# ---------------------------------------------------------------------------
# End-to-end flows
# ---------------------------------------------------------------------------


class TestEndToEnd:

    def test_cpu_inference_setup(self):
        selected = PrecisionManager.select_precision(CPU, "bf16")
        dtype = PrecisionManager.get_dtype(selected)
        info = PrecisionManager.get_precision_info(selected)

        assert dtype is torch.bfloat16
        assert info.bits == 16
        assert info.requires_quantization is False
        assert info.requires_specialized_backend is False
        assert (
            PrecisionManager.estimate_weight_memory(500_000_000, selected)
            == 1_000_000_000
        )

    def test_quantized_formats_are_sizable_but_not_selectable(self):
        assert PrecisionManager.estimate_weight_memory(1_000, PrecisionType.NF4) == 500
        with pytest.raises(ValueError, match="is not supported by the current"):
            PrecisionManager.select_precision(CPU, PrecisionType.NF4)
        with pytest.raises(ValueError, match="no configured native PyTorch dtype"):
            PrecisionManager.get_dtype(PrecisionType.NF4)

    def test_discovery_and_support_disagree_for_eight_bit_formats(self):
        """torch exposes the dtype and the probe computes with it, but the
        engine still declines it pending a specialized backend."""
        assert "float8_e4m3fn" in PrecisionManager.discover_dtypes()
        assert PrecisionManager.probe_precision(CPU, PrecisionType.FP8_E4M3) is True
        assert PrecisionManager.is_supported(CPU, PrecisionType.FP8_E4M3) is False

    def test_the_widest_supported_precision_is_fp64_on_cpu(self):
        supported = PrecisionManager.get_supported_precisions(CPU)
        widest = max(supported, key=lambda member: member.bits)
        assert widest is PrecisionType.FP64

    def test_caching_makes_repeated_queries_free(self):
        PrecisionManager.clear_cache()
        PrecisionManager.get_supported_precisions(CPU)
        populated = dict(PrecisionManager._support_cache)

        with patch.object(PrecisionManager, "probe_precision") as mock_probe:
            PrecisionManager.get_supported_precisions(CPU)
        mock_probe.assert_not_called()
        assert PrecisionManager._support_cache == populated

    def test_mps_flow_with_a_mocked_probe(self):
        with (
            patch("torch.backends.mps.is_available", return_value=True),
            patch.object(PrecisionManager, "probe_precision", return_value=True),
        ):
            assert PrecisionManager.is_supported(MPS, PrecisionType.FP16) is True
            assert (
                PrecisionManager.select_precision(MPS, PrecisionType.FP16)
                is PrecisionType.FP16
            )
        assert ("mps:0", PrecisionType.FP16) in PrecisionManager._support_cache

    def test_cuda_flow_with_a_mocked_probe(self):
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.device_count", return_value=2),
            patch("torch.cuda.current_device", return_value=1),
            patch.object(PrecisionManager, "probe_precision", return_value=True),
        ):
            assert PrecisionManager.is_supported(CUDA, PrecisionType.BF16) is True
        assert ("cuda:1", PrecisionType.BF16) in PrecisionManager._support_cache


# ---------------------------------------------------------------------------
# The explicit capability queries
# ---------------------------------------------------------------------------


class TestIsFloatingPoint:

    @pytest.mark.parametrize(
        "member",
        [
            PrecisionType.FP64,
            PrecisionType.FP32,
            PrecisionType.FP16,
            PrecisionType.BF16,
            PrecisionType.FP8_E4M3,
            PrecisionType.FP8_E5M2,
            PrecisionType.FP8_E4M3FNUZ,
            PrecisionType.FP8_E5M2FNUZ,
            PrecisionType.FP4_E2M1,
        ],
        ids=lambda member: member.value,
    )
    def test_the_float_formats(self, member):
        assert member.is_floating_point is True

    @pytest.mark.parametrize(
        "member",
        [
            PrecisionType.INT16,
            PrecisionType.INT32,
            PrecisionType.INT8,
            PrecisionType.INT4,
            PrecisionType.UINT8,
            PrecisionType.UINT4,
        ],
        ids=lambda member: member.value,
    )
    def test_the_integer_formats(self, member):
        assert member.is_floating_point is False

    def test_nf4_is_a_codebook_not_a_float_layout(self):
        """NF4's codes index a table of quantiles; they have no exponent."""
        assert PrecisionType.NF4.is_floating_point is False


class TestSupportsStorage:

    @pytest.mark.parametrize(
        "member",
        [PrecisionType.INT4, PrecisionType.UINT4, PrecisionType.NF4],
        ids=lambda member: member.value,
    )
    def test_a_precision_without_a_dtype_cannot_be_stored(self, member):
        assert PrecisionManager.supports_storage(CPU, member) is False

    def test_unavailable_hardware_cannot_store(self):
        with patch.object(mod.DeviceManager, "is_available", return_value=False):
            assert (
                PrecisionManager.supports_storage(CPU, PrecisionType.FP32)
                is False
            )

    def test_an_allocation_failure_reports_unsupported(self, monkeypatch):
        def explode(*args, **kwargs):
            raise RuntimeError("no kernel for this dtype")

        monkeypatch.setattr(mod.torch, "zeros", explode)

        assert (
            PrecisionManager.supports_storage(CPU, PrecisionType.FP32) is False
        )

    def test_float64_cannot_be_stored_on_mps(self):
        if not torch.backends.mps.is_available():
            return

        assert (
            PrecisionManager.supports_storage(MPS, PrecisionType.FP64) is False
        )


class TestSupportsConversion:

    def test_the_wide_floats_convert_on_cpu(self):
        for member in EXECUTION_PRECISIONS:
            assert PrecisionManager.supports_conversion(CPU, member) is True

    def test_a_precision_without_a_dtype_does_not_convert(self):
        assert (
            PrecisionManager.supports_conversion(CPU, PrecisionType.NF4)
            is False
        )

    def test_unavailable_hardware_does_not_convert(self):
        with patch.object(mod.DeviceManager, "is_available", return_value=False):
            assert (
                PrecisionManager.supports_conversion(CPU, PrecisionType.FP32)
                is False
            )

    def test_a_conversion_failure_reports_unsupported(self, monkeypatch):
        def explode(*args, **kwargs):
            raise TypeError("cannot convert")

        monkeypatch.setattr(mod.torch, "zeros", explode)

        assert (
            PrecisionManager.supports_conversion(CPU, PrecisionType.FP32)
            is False
        )

    def test_fp4_has_no_native_conversion_anywhere(self):
        """The format the package encodes in software; torch ships no kernel."""
        assert (
            PrecisionManager.supports_conversion(CPU, PrecisionType.FP4_E2M1)
            is False
        )


class TestSupportsComputation:

    def test_the_wide_floats_compute_on_cpu(self):
        for member in EXECUTION_PRECISIONS:
            assert PrecisionManager.supports_computation(CPU, member) is True

    @pytest.mark.parametrize(
        "member", INTEGER_STORAGE_PRECISIONS, ids=lambda member: member.value
    )
    def test_integer_arithmetic_is_still_reported(self, member):
        assert PrecisionManager.supports_computation(CPU, member) is True

    def test_a_precision_without_a_dtype_does_not_compute(self):
        assert (
            PrecisionManager.supports_computation(CPU, PrecisionType.INT4)
            is False
        )

    def test_unavailable_hardware_does_not_compute(self):
        with patch.object(mod.DeviceManager, "is_available", return_value=False):
            assert (
                PrecisionManager.supports_computation(CPU, PrecisionType.FP32)
                is False
            )

    def test_an_unnormalizable_device_does_not_compute(self):
        """A CUDA index that does not exist is refused, not probed."""
        with patch.object(mod.DeviceManager, "is_available", return_value=True):
            with patch.object(
                PrecisionManager,
                "normalize_device",
                side_effect=ValueError("Invalid CUDA device index: 9"),
            ):
                assert (
                    PrecisionManager.supports_computation(
                        CPU, PrecisionType.FP32
                    )
                    is False
                )

    def test_the_result_is_cached(self):
        PrecisionManager.clear_cache()

        with patch.object(
            PrecisionManager, "probe_precision", return_value=True
        ) as probe:
            PrecisionManager.supports_computation(CPU, PrecisionType.FP32)
            PrecisionManager.supports_computation(CPU, PrecisionType.FP32)

        assert probe.call_count == 1


class TestQuantizedExecutionAndAcceleration:

    @pytest.mark.parametrize("member", list(PrecisionType), ids=lambda m: m.value)
    def test_no_precision_can_be_executed_quantized(self, member):
        """By construction: the engine reconstructs weights to run them."""
        assert (
            PrecisionManager.supports_quantized_model_execution(CPU, member)
            is False
        )

    @pytest.mark.parametrize("member", list(PrecisionType), ids=lambda m: m.value)
    def test_native_acceleration_is_never_claimed(self, member):
        assert PrecisionManager.native_acceleration(CPU, member) is None

    def test_both_coerce_a_raw_string(self):
        assert (
            PrecisionManager.supports_quantized_model_execution(CPU, "fp32")
            is False
        )
        assert PrecisionManager.native_acceleration(CPU, "fp32") is None

    def test_both_refuse_an_unknown_precision(self):
        with pytest.raises(ValueError):
            PrecisionManager.supports_quantized_model_execution(CPU, "fp128")

        with pytest.raises(ValueError):
            PrecisionManager.native_acceleration(CPU, "fp128")


class TestModelExecutionRejection:

    def test_an_accepted_precision_has_no_reason(self):
        assert (
            PrecisionManager.model_execution_rejection(CPU, PrecisionType.FP32)
            is None
        )

    def test_unavailable_hardware_is_named(self):
        with patch.object(mod.DeviceManager, "is_available", return_value=False):
            reason = PrecisionManager.model_execution_rejection(
                CPU, PrecisionType.FP32
            )

        assert reason == "the cpu backend is not available"

    def test_a_dtypeless_precision_is_named(self):
        reason = PrecisionManager.model_execution_rejection(
            CPU, PrecisionType.NF4
        )

        assert "no native PyTorch dtype" in reason

    def test_a_specialized_backend_is_named(self):
        reason = PrecisionManager.model_execution_rejection(
            CPU, PrecisionType.FP8_E4M3
        )

        assert "specialized execution backend" in reason

    def test_an_unnormalizable_device_is_reported(self):
        with patch.object(
            PrecisionManager,
            "normalize_device",
            side_effect=ValueError("Invalid CUDA device index: 9"),
        ):
            reason = PrecisionManager.model_execution_rejection(
                CPU, PrecisionType.FP32
            )

        assert reason == "Invalid CUDA device index: 9"

    def test_a_failing_computation_probe_is_reported(self):
        with patch.object(
            PrecisionManager, "supports_computation", return_value=False
        ):
            reason = PrecisionManager.model_execution_rejection(
                CPU, PrecisionType.FP32
            )

        assert reason == "the cpu backend cannot compute in fp32"

    def test_the_reasons_are_distinct_per_cause(self):
        """Each refusal says which of the several rules applied."""
        reasons = {
            PrecisionManager.model_execution_rejection(CPU, member)
            for member in (
                PrecisionType.NF4,
                PrecisionType.INT32,
                PrecisionType.FP8_E4M3,
            )
        }

        assert len(reasons) == 3
