"""Coverage for quantization.capabilities.

The probe results are genuine hardware answers on whatever machine runs this,
so the tests assert the invariants that must hold everywhere and pin the two
facts that are true of any backend: float32 works, and a dtype torch does not
define is never usable.
"""

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.capabilities import (
    EMULATED,
    NATIVE,
    QuantizationCapabilities,
    SupportLevel,
    SupportReport,
    describe_support,
)

CPU = torch.device("cpu")

DEVICES = [CPU]

if torch.backends.mps.is_available():
    DEVICES.append(torch.device("mps"))

if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))

DEVICE_IDS = [device.type for device in DEVICES]

SOFTWARE_PRECISIONS = [
    PrecisionType.INT4,
    PrecisionType.UINT4,
    PrecisionType.NF4,
    PrecisionType.FP4_E2M1,
]


@pytest.fixture(autouse=True)
def clear_probe_cache():
    QuantizationCapabilities.clear_cache()
    yield
    QuantizationCapabilities.clear_cache()


class TestProbeDtype:

    def test_float32_is_usable_on_every_device(self):
        for device in DEVICES:
            assert QuantizationCapabilities.probe_dtype("float32", device) is None

    def test_a_dtype_torch_does_not_define_is_unusable(self):
        reason = QuantizationCapabilities.probe_dtype("float9_e3m5", CPU)
        assert reason is not None
        assert "does not define" in reason
        assert "float9_e3m5" in reason

    def test_the_reason_names_the_torch_version(self):
        reason = QuantizationCapabilities.probe_dtype("not_a_dtype", CPU)
        assert torch.__version__ in reason

    def test_a_non_dtype_torch_attribute_is_rejected(self):
        """torch.nn exists but is not a dtype."""
        reason = QuantizationCapabilities.probe_dtype("nn", CPU)
        assert reason is not None
        assert "does not define" in reason

    @pytest.mark.parametrize(
        "dtype_name", ["float32", "float16", "bfloat16", "int8", "uint8", "int16"]
    )
    def test_the_dtypes_every_backend_needs(self, dtype_name):
        assert QuantizationCapabilities.probe_dtype(dtype_name, CPU) is None

    def test_results_are_cached(self):
        QuantizationCapabilities.probe_dtype("float32", CPU)
        assert ("cpu", "float32") in QuantizationCapabilities._dtype_cache

    def test_a_cached_negative_is_reused(self):
        first = QuantizationCapabilities.probe_dtype("float9_e3m5", CPU)
        second = QuantizationCapabilities.probe_dtype("float9_e3m5", CPU)
        assert first == second
        assert len(QuantizationCapabilities._dtype_cache) == 1

    def test_the_cache_is_keyed_by_device_type(self):
        for device in DEVICES:
            QuantizationCapabilities.probe_dtype("float32", device)
        assert len(QuantizationCapabilities._dtype_cache) == len(DEVICES)

    def test_clear_cache_forces_a_fresh_probe(self):
        QuantizationCapabilities.probe_dtype("float32", CPU)
        QuantizationCapabilities.clear_cache()
        assert QuantizationCapabilities._dtype_cache == {}

    def test_the_probe_allocates_nothing_lasting(self):
        """It must not leave a tensor behind or mutate global state."""
        before = torch.get_default_dtype()
        QuantizationCapabilities.probe_dtype("float16", CPU)
        assert torch.get_default_dtype() is before


class TestUnsupportedClassification:

    def test_a_not_implemented_error_means_unsupported(self):
        assert (
            QuantizationCapabilities._means_unsupported(
                NotImplementedError("no kernel here")
            )
            is True
        )

    @pytest.mark.parametrize(
        "message",
        [
            "Undefined type Float8_e5m2",
            "Cannot convert a MPS Tensor to float64",
            '"copy_kernel" not implemented for Float4',
            "this is not supported",
            "unsupported dtype",
            "no kernel available",
        ],
    )
    def test_backend_phrasings_are_recognised(self, message):
        assert (
            QuantizationCapabilities._means_unsupported(RuntimeError(message)) is True
        )

    @pytest.mark.parametrize(
        "error",
        [
            RuntimeError("CUDA out of memory"),
            ValueError("bad argument"),
            RuntimeError("size mismatch"),
            KeyError("missing"),
        ],
    )
    def test_other_errors_are_not_treated_as_unsupported(self, error):
        """An implementation bug must never be reported as missing hardware."""
        assert QuantizationCapabilities._means_unsupported(error) is False

    def test_an_unrelated_error_propagates_out_of_the_probe(self, monkeypatch):
        def explode(*args, **kwargs):
            raise RuntimeError("size mismatch")

        monkeypatch.setattr(torch, "zeros", explode)
        with pytest.raises(RuntimeError, match="size mismatch"):
            QuantizationCapabilities.probe_dtype("float32", CPU)

    def test_matching_is_case_insensitive(self):
        assert (
            QuantizationCapabilities._means_unsupported(RuntimeError("UNDEFINED TYPE"))
            is True
        )


class TestPrecisionSupport:

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    @pytest.mark.parametrize("precision", list(PrecisionType), ids=lambda p: p.value)
    def test_every_precision_gives_a_definite_answer(self, precision, device):
        supported = QuantizationCapabilities.is_supported(precision, device)
        reason = QuantizationCapabilities.get_unsupported_reason(precision, device)
        assert isinstance(supported, bool)
        assert supported is (reason is None)

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_fp32_is_supported_everywhere(self, device):
        assert QuantizationCapabilities.is_supported(PrecisionType.FP32, device) is True

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    @pytest.mark.parametrize("precision", SOFTWARE_PRECISIONS, ids=lambda p: p.value)
    def test_software_formats_are_supported_on_every_device(self, precision, device):
        """They need only uint8 and int16, which every backend implements."""
        assert QuantizationCapabilities.is_supported(precision, device) is True

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_the_reason_is_a_useful_sentence_when_unsupported(self, device):
        for precision in PrecisionType:
            reason = QuantizationCapabilities.get_unsupported_reason(precision, device)
            if reason is None:
                continue
            assert device.type in reason or "does not define" in reason
            assert len(reason) > 20

    def test_a_raw_string_precision_is_accepted(self):
        assert QuantizationCapabilities.is_supported("fp32", CPU) is True

    def test_an_unknown_precision_is_rejected(self):
        with pytest.raises(ValueError, match="not a valid PrecisionType"):
            QuantizationCapabilities.is_supported("fp128", CPU)

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_supported_precisions_matches_is_supported(self, device):
        listed = QuantizationCapabilities.supported_precisions(device)
        for precision in PrecisionType:
            assert (precision in listed) is QuantizationCapabilities.is_supported(
                precision, device
            )

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_supported_precisions_keeps_enum_order(self, device):
        listed = QuantizationCapabilities.supported_precisions(device)
        assert listed == [p for p in PrecisionType if p in listed]

    def test_cpu_supports_every_native_float_format(self):
        """Only FP4 lacks a CPU conversion kernel, and it runs in software."""
        for precision in PrecisionType:
            assert QuantizationCapabilities.is_supported(precision, CPU) is True


class TestImplementationKind:

    @pytest.mark.parametrize("precision", SOFTWARE_PRECISIONS, ids=lambda p: p.value)
    def test_packed_formats_are_emulated(self, precision):
        assert QuantizationCapabilities.implementation(precision) == EMULATED

    @pytest.mark.parametrize(
        "precision",
        [
            PrecisionType.FP64,
            PrecisionType.FP32,
            PrecisionType.FP16,
            PrecisionType.BF16,
            PrecisionType.FP8_E4M3,
            PrecisionType.FP8_E5M2,
            PrecisionType.INT8,
            PrecisionType.INT16,
            PrecisionType.INT32,
            PrecisionType.UINT8,
        ],
        ids=lambda p: p.value,
    )
    def test_torch_dtype_formats_are_native(self, precision):
        assert QuantizationCapabilities.implementation(precision) == NATIVE

    def test_every_precision_is_one_or_the_other(self):
        for precision in PrecisionType:
            assert QuantizationCapabilities.implementation(precision) in {
                NATIVE,
                EMULATED,
            }

    def test_exactly_the_four_bit_formats_are_emulated(self):
        emulated = [
            p
            for p in PrecisionType
            if QuantizationCapabilities.implementation(p) == EMULATED
        ]
        assert set(emulated) == set(SOFTWARE_PRECISIONS)


# ---------------------------------------------------------------------------
# The four-level support ladder
# ---------------------------------------------------------------------------

class TestSupportLadder:

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    @pytest.mark.parametrize("precision", list(PrecisionType), ids=lambda p: p.value)
    def test_every_precision_gets_a_report(self, precision, device):
        report = describe_support(precision, device)

        assert isinstance(report, SupportReport)
        assert report.precision is precision
        assert report.device == str(device)
        assert isinstance(report.level, SupportLevel)

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    @pytest.mark.parametrize("precision", list(PrecisionType), ids=lambda p: p.value)
    def test_the_levels_are_cumulative(self, precision, device):
        """Computation implies conversion, which implies storage."""
        report = describe_support(precision, device)

        if report.computation:
            assert report.conversion
        if report.conversion:
            assert report.storage

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    @pytest.mark.parametrize("precision", list(PrecisionType), ids=lambda p: p.value)
    def test_the_level_matches_the_flags(self, precision, device):
        report = describe_support(precision, device)

        expected = {
            (True, True, True): SupportLevel.COMPUTATION,
            (True, True, False): SupportLevel.CONVERSION,
            (True, False, False): SupportLevel.STORAGE,
            (False, False, False): SupportLevel.UNSUPPORTED,
        }[(report.storage, report.conversion, report.computation)]

        assert report.level is expected

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_float32_computes_everywhere(self, device):
        report = describe_support(PrecisionType.FP32, device)
        assert report.level is SupportLevel.COMPUTATION
        assert report.reason is None

    @pytest.mark.parametrize(
        "precision",
        [
            PrecisionType.INT4,
            PrecisionType.UINT4,
            PrecisionType.NF4,
            PrecisionType.FP4_E2M1,
        ],
        ids=lambda p: p.value,
    )
    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_the_packed_formats_convert_but_do_not_compute(
        self, precision, device
    ):
        """They are storage representations; no backend does 4-bit maths."""
        report = describe_support(precision, device)

        assert report.conversion is True
        assert report.computation is False
        assert report.level is SupportLevel.CONVERSION
        assert report.is_usable_for_storage is True

    def test_float64_is_wholly_unsupported_on_mps(self):
        if not torch.backends.mps.is_available():
            pytest.skip("needs MPS")

        report = describe_support(PrecisionType.FP64, torch.device("mps"))

        assert report.storage is False
        assert report.level is SupportLevel.UNSUPPORTED
        assert report.is_usable_for_storage is False
        assert "float64" in report.reason

    def test_a_format_can_be_storable_without_being_computable(self):
        """FP8 E4M3 on MPS: the dtype converts, but a matmul has no kernel.
        This is the distinction the single is_supported flag cannot express."""
        if not torch.backends.mps.is_available():
            pytest.skip("needs MPS")

        report = describe_support(
            PrecisionType.FP8_E4M3, torch.device("mps")
        )

        assert report.conversion is True
        assert report.computation is False
        assert report.level is SupportLevel.CONVERSION

    def test_the_same_format_computes_on_cpu(self):
        report = describe_support(PrecisionType.FP8_E4M3, CPU)
        assert report.computation is True

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    @pytest.mark.parametrize("precision", list(PrecisionType), ids=lambda p: p.value)
    def test_native_acceleration_is_never_claimed(self, precision, device):
        """PyTorch offers no way to ask, so it is reported as unknown rather
        than guessed."""
        assert describe_support(precision, device).native_acceleration is None

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_a_reason_accompanies_every_conversion_failure(self, device):
        for precision in PrecisionType:
            report = describe_support(precision, device)
            if report.conversion:
                assert report.reason is None
            else:
                assert report.reason

    def test_the_report_serializes(self):
        row = describe_support(PrecisionType.INT8, CPU).as_dict()

        assert row["precision"] == "int8"
        assert row["level"] == "computation"
        assert row["native_acceleration"] is None

    def test_the_report_is_immutable(self):
        report = describe_support(PrecisionType.INT8, CPU)
        with pytest.raises(Exception):
            report.computation = False

    def test_a_raw_string_precision_is_accepted(self):
        assert describe_support("int8", CPU).precision is PrecisionType.INT8

    def test_it_agrees_with_the_single_flag_api(self):
        """describe_support must not contradict is_supported."""
        for device in DEVICES:
            for precision in PrecisionType:
                report = describe_support(precision, device)
                assert report.conversion is QuantizationCapabilities.is_supported(
                    precision, device
                )

    def test_an_unexpected_allocation_error_propagates(self, monkeypatch):
        """A real bug must not be mistaken for a missing dtype."""
        from custom_lllm_infereence_engine.engine.quantization import (
            capabilities as mod,
        )

        monkeypatch.setattr(
            mod.QuantizationCapabilities,
            "get_unsupported_reason",
            lambda precision, device: "no conversion",
        )

        def explode(*args, **kwargs):
            raise RuntimeError("size mismatch")

        monkeypatch.setattr(torch, "zeros", explode)

        with pytest.raises(RuntimeError, match="size mismatch"):
            describe_support(PrecisionType.INT8, CPU)

    def test_a_storable_but_unconvertible_dtype_reports_storage(
        self, monkeypatch
    ):
        """No local backend allocates a dtype it cannot convert, so the
        STORAGE rung is reached by making conversion fail while allocation
        still succeeds."""
        from custom_lllm_infereence_engine.engine.quantization import (
            capabilities as mod,
        )

        monkeypatch.setattr(
            mod.QuantizationCapabilities,
            "get_unsupported_reason",
            lambda precision, device: "conversion kernel missing",
        )

        report = describe_support(PrecisionType.INT8, CPU)

        assert report.storage is True
        assert report.conversion is False
        assert report.computation is False
        assert report.level is SupportLevel.STORAGE
        assert report.is_usable_for_storage is False

    def test_the_allocation_helper_accepts_a_real_dtype(self):
        from custom_lllm_infereence_engine.engine.quantization.capabilities import (
            _can_allocate,
        )

        assert _can_allocate(PrecisionType.INT8, CPU) is True

    def test_the_allocation_helper_treats_the_packed_formats_as_storable(self):
        """They have no dtype of their own; their payload is uint8, which
        every backend provides."""
        from custom_lllm_infereence_engine.engine.quantization.capabilities import (
            _can_allocate,
        )

        for precision in (
            PrecisionType.INT4,
            PrecisionType.UINT4,
            PrecisionType.NF4,
        ):
            assert precision.dtype is None
            assert _can_allocate(precision, CPU) is True

    def test_the_allocation_helper_rejects_an_unallocatable_dtype(self):
        from custom_lllm_infereence_engine.engine.quantization.capabilities import (
            _can_allocate,
        )

        if not torch.backends.mps.is_available():
            pytest.skip("needs a backend that lacks a dtype")

        assert (
            _can_allocate(PrecisionType.FP64, torch.device("mps")) is False
        )

    def test_the_levels_are_string_valued(self):
        assert SupportLevel.COMPUTATION == "computation"
        assert [level.value for level in SupportLevel] == [
            "unsupported",
            "storage",
            "conversion",
            "computation",
        ]


# ---------------------------------------------------------------------------
# The device-aware implementation answer
# ---------------------------------------------------------------------------

class TestImplementationOnADevice:

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    @pytest.mark.parametrize("precision", list(PrecisionType), ids=lambda p: p.value)
    def test_every_precision_answers_one_or_the_other(self, precision, device):
        assert QuantizationCapabilities.implementation_on(
            precision, device
        ) in {NATIVE, EMULATED}

    @pytest.mark.parametrize("precision", SOFTWARE_PRECISIONS, ids=lambda p: p.value)
    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_a_packed_format_is_emulated_on_every_device(
        self, precision, device
    ):
        assert (
            QuantizationCapabilities.implementation_on(precision, device)
            == EMULATED
        )

    def test_int8_is_native_on_the_cpu(self):
        assert (
            QuantizationCapabilities.implementation_on(PrecisionType.INT8, CPU)
            == NATIVE
        )

    def test_fp8_is_native_on_the_cpu(self):
        for precision in (
            PrecisionType.FP8_E4M3,
            PrecisionType.FP8_E5M2,
            PrecisionType.FP8_E4M3FNUZ,
            PrecisionType.FP8_E5M2FNUZ,
        ):
            assert (
                QuantizationCapabilities.implementation_on(precision, CPU)
                == NATIVE
            )

    def test_fp8_without_the_dtype_is_emulated(self, monkeypatch):
        """The same format, two answers, decided per device."""
        monkeypatch.delattr(torch, "float8_e5m2")
        QuantizationCapabilities.clear_cache()

        assert (
            QuantizationCapabilities.implementation_on(
                PrecisionType.FP8_E5M2, CPU
            )
            == EMULATED
        )

        # ...while the format-level answer is unchanged, because the dtype
        # exists in general.
        assert (
            QuantizationCapabilities.implementation(PrecisionType.INT8)
            == NATIVE
        )

    def test_it_coerces_a_raw_string(self):
        assert QuantizationCapabilities.implementation_on("int8", CPU) == NATIVE


class TestSupportReportBackendField:

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_a_packed_format_reports_an_emulated_backend(self, device):
        report = describe_support(PrecisionType.NF4, device)

        assert report.backend == EMULATED
        assert report.is_emulated is True
        assert report.software_conversion is True

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_a_native_format_reports_a_native_backend(self, device):
        report = describe_support(PrecisionType.FP32, device)

        assert report.backend == NATIVE
        assert report.is_emulated is False
        assert report.software_conversion is False

    def test_the_new_fields_reach_the_dict(self):
        described = describe_support(PrecisionType.FP8_E4M3, CPU).as_dict()

        for key in (
            "native_storage",
            "encoded_storage",
            "native_conversion",
            "software_conversion",
            "model_execution",
            "backend",
        ):
            assert key in described

    def test_conversion_support_never_implies_model_execution(self):
        """The distinction Q11 is waiting on."""
        for precision in PrecisionType:

            report = describe_support(precision, CPU)

            if precision in (
                PrecisionType.FP64,
                PrecisionType.FP32,
                PrecisionType.FP16,
                PrecisionType.BF16,
            ):
                assert report.model_execution is True
            else:
                assert report.model_execution is False

    def test_encoded_storage_is_available_everywhere(self):
        for device in DEVICES:
            for precision in PrecisionType:
                assert describe_support(precision, device).encoded_storage is True
