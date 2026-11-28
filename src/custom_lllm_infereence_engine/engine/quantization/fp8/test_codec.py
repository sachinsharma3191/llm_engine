"""The two FP8 conversion backends, and the codec that chooses between them.

The standard of correctness here is **byte identity with the native
conversion**, not approximate agreement. A round trip that happens to land
close is not evidence: a codec that rounded the wrong way at every midpoint
would still pass a random round-trip test with a small tolerance. So the
comparisons below are over

* all 256 codes, decoded;
* every representable value, encoded;
* every midpoint between neighbouring representable values, which is where
  round-to-nearest-even is the only thing separating two answers;
* both sides of every midpoint;
* the subnormal boundaries, the overflow boundary, and the specials;

and they assert ``torch.equal`` on the resulting bytes.

Where a format has no native conversion on a device, the software path's
bytes are compared against the native path's bytes **on the CPU**, which is
how the three MPS-unsupported variants are verified at all.
"""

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
from custom_lllm_infereence_engine.engine.quantization.quantizers.fp8 import (
    FP8Quantizer,
)

from .codec import NATIVE, SOFTWARE, Fp8Codec, Fp8Support
from .format import E4M3, E4M3FNUZ, E5M2, E5M2FNUZ, FP8_FORMATS
from .native import NativeFp8Backend
from .software import SoftwareFp8Backend
from .storage import (
    ENCODED_DTYPE,
    Fp8Storage,
    classify,
    payload_bytes,
    raw_bytes,
)

FORMATS = [E4M3, E5M2, E4M3FNUZ, E5M2FNUZ]
FORMAT_IDS = [fmt.precision.value for fmt in FORMATS]

FP8_PRECISIONS = [fmt.precision for fmt in FORMATS]

CPU = torch.device("cpu")

DEVICES = [CPU]

if torch.backends.mps.is_available():
    DEVICES.append(torch.device("mps"))

if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))

DEVICE_IDS = [device.type for device in DEVICES]

SOURCE_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
SOURCE_DTYPE_IDS = ["float32", "float16", "bfloat16"]

GRANULARITIES = [
    QuantizationGranularity.PER_TENSOR,
    QuantizationGranularity.PER_CHANNEL,
    QuantizationGranularity.PER_GROUP,
]
GRANULARITY_IDS = [granularity.value for granularity in GRANULARITIES]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def clear_caches():
    """The dtype probe and the table cache are both process-wide."""

    QuantizationCapabilities.clear_cache()
    SoftwareFp8Backend.clear_cache()

    yield

    QuantizationCapabilities.clear_cache()
    SoftwareFp8Backend.clear_cache()


def native_codes(values: torch.Tensor, fmt) -> torch.Tensor:
    """What this build's own conversion produces, as bytes."""

    dtype = getattr(torch, fmt.dtype_name)

    return values.to(dtype).view(ENCODED_DTYPE)


def exhaustive_probe(fmt) -> torch.Tensor:
    """Every value where the two backends could plausibly disagree.

    The representable values themselves, every midpoint between neighbours,
    both sides of every midpoint, and the specials. Both signs throughout.
    """

    magnitudes = fmt.magnitude_table()

    values = sorted({value for value in magnitudes} | {
        -value for value in magnitudes
    })

    midpoints = [
        (low + high) / 2 for low, high in zip(values, values[1:])
    ]

    nudged_down = [point * (1 - 2**-20) for point in midpoints]
    nudged_up = [point * (1 + 2**-20) for point in midpoints]

    specials = [
        0.0,
        -0.0,
        float("inf"),
        -float("inf"),
        float("nan"),
        1e30,
        -1e30,
        1e-30,
        -1e-30,
        fmt.max_finite,
        -fmt.max_finite,
        fmt.overflow_threshold,
        -fmt.overflow_threshold,
        fmt.smallest_subnormal,
        fmt.smallest_subnormal / 2,
        fmt.smallest_subnormal / 2 - 2**-40,
        fmt.smallest_normal,
    ]

    return torch.tensor(
        values + midpoints + nudged_down + nudged_up + specials,
        dtype=torch.float32,
    )


def equal_bytes(left: torch.Tensor, right: torch.Tensor) -> bool:
    return torch.equal(left.cpu(), right.cpu())


# ---------------------------------------------------------------------------
# The software backend against the native one
# ---------------------------------------------------------------------------

class TestSoftwareMatchesNativeExactly:

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_all_256_codes_decode_identically(self, fmt):
        codes = torch.arange(256, dtype=ENCODED_DTYPE)

        dtype = getattr(torch, fmt.dtype_name)

        expected = codes.view(dtype).float()
        actual = SoftwareFp8Backend(fmt).decode(codes)

        # NaN != NaN, so the comparison is split rather than loosened.
        finite = ~torch.isnan(expected)

        assert torch.equal(actual[finite], expected[finite])
        assert torch.equal(torch.isnan(actual), torch.isnan(expected))
        assert torch.equal(torch.isinf(actual), torch.isinf(expected))

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_signed_zero_survives_decoding(self, fmt):
        decoded = SoftwareFp8Backend(fmt).decode(
            torch.tensor([0x00, 0x80], dtype=ENCODED_DTYPE)
        )

        assert torch.signbit(decoded[0]).item() is False

        if fmt.has_signed_zero:
            assert decoded[1].item() == 0.0
            assert torch.signbit(decoded[1]).item() is True
        else:
            # 0x80 is this format's NaN, not its negative zero.
            assert torch.isnan(decoded[1]).item() is True

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_every_representable_value_encodes_identically(self, fmt):
        magnitudes = fmt.magnitude_table()

        values = torch.tensor(
            [value for value in magnitudes] + [-value for value in magnitudes],
            dtype=torch.float32,
        )

        assert equal_bytes(
            SoftwareFp8Backend(fmt).encode(values),
            native_codes(values, fmt),
        )

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_every_midpoint_rounds_identically(self, fmt):
        """Round-to-nearest-even, at every tie the format has.

        The one place a plausible-looking encoder goes wrong, because a tie
        is where "nearest" stops deciding.
        """
        magnitudes = fmt.magnitude_table()

        values = sorted({v for v in magnitudes} | {-v for v in magnitudes})

        midpoints = torch.tensor(
            [(low + high) / 2 for low, high in zip(values, values[1:])],
            dtype=torch.float32,
        )

        assert midpoints.numel() > 100

        assert equal_bytes(
            SoftwareFp8Backend(fmt).encode(midpoints),
            native_codes(midpoints, fmt),
        )

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_ties_go_to_the_even_code(self, fmt):
        """Stated directly, not just as agreement with torch."""
        magnitudes = fmt.magnitude_table()

        for code in range(len(magnitudes) - 1):

            midpoint = (magnitudes[code] + magnitudes[code + 1]) / 2

            encoded = SoftwareFp8Backend(fmt).encode(
                torch.tensor([midpoint], dtype=torch.float32)
            )

            expected = code if code % 2 == 0 else code + 1

            assert encoded.item() == expected, (code, midpoint)

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_the_exhaustive_probe_matches(self, fmt):
        values = exhaustive_probe(fmt)

        assert equal_bytes(
            SoftwareFp8Backend(fmt).encode(values),
            native_codes(values, fmt),
        )

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    @pytest.mark.parametrize("seed", [0, 1, 7])
    def test_deterministic_random_tensors_match(self, fmt, seed):
        generator = torch.Generator().manual_seed(seed)

        values = torch.cat(
            [
                torch.randn(4096, generator=generator),
                torch.randn(4096, generator=generator) * 1000,
                torch.randn(4096, generator=generator) * 1e-6,
            ]
        )

        assert equal_bytes(
            SoftwareFp8Backend(fmt).encode(values),
            native_codes(values, fmt),
        )

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    @pytest.mark.parametrize(
        "dtype", SOURCE_DTYPES, ids=SOURCE_DTYPE_IDS
    )
    def test_every_source_dtype_matches(self, fmt, dtype):
        generator = torch.Generator().manual_seed(3)

        values = (torch.randn(2048, generator=generator) * 20).to(dtype)

        assert equal_bytes(
            SoftwareFp8Backend(fmt).encode(values),
            native_codes(values, fmt),
        )

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_a_float64_source_rounds_as_the_native_kernel_does(self, fmt):
        """float64 is narrowed to float32 first, which rounds it twice.

        Deliberate, and the one place the software path could have been
        *more* accurate than the native one. A float64 value a hair below a
        midpoint lands exactly on that midpoint in float32, and is then
        resolved as a tie. Rounding once would give the lower neighbour
        instead.

        Matching the kernel was chosen over that marginal accuracy: a
        quantizer whose output depended on whether the device had an FP8
        kernel would be a worse thing to own, and the difference only exists
        within 2**-24 relative of a midpoint in a format with four
        significant bits.
        """
        magnitudes = fmt.magnitude_table()

        midpoints = [
            (low + high) / 2 for low, high in zip(magnitudes, magnitudes[1:])
        ]

        just_below = torch.tensor(
            [point - point * 2**-40 for point in midpoints],
            dtype=torch.float64,
        )

        encoded = SoftwareFp8Backend(fmt).encode(just_below)

        assert equal_bytes(encoded, native_codes(just_below, fmt))

        # The double rounding, stated: an odd index is resolved as a tie to
        # its even neighbour rather than rounded down.
        for index, code in enumerate(encoded.tolist()):
            if index % 2 == 1:
                assert code == index + 1

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_a_float64_source_is_otherwise_encoded_identically(self, fmt):
        """Away from the midpoints, the narrowing changes nothing."""
        generator = torch.Generator().manual_seed(21)

        values = torch.randn(2048, generator=generator, dtype=torch.float64) * 20

        assert equal_bytes(
            SoftwareFp8Backend(fmt).encode(values),
            native_codes(values, fmt),
        )

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_the_working_dtype_is_float32_for_every_source(self, fmt):
        """One working dtype, so no device or source dtype rounds differently."""
        backend = SoftwareFp8Backend(fmt)

        reference = backend.encode(
            torch.tensor([1.1, -2.7, 0.03], dtype=torch.float32)
        )

        for dtype in (torch.float64, torch.float32):
            assert torch.equal(
                backend.encode(
                    torch.tensor([1.1, -2.7, 0.03], dtype=torch.float32).to(dtype)
                ),
                reference,
            )

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_a_noncontiguous_input_matches(self, fmt):
        generator = torch.Generator().manual_seed(11)

        base = torch.randn(64, 32, generator=generator) * 10

        view = base.t()

        assert view.is_contiguous() is False

        encoded = SoftwareFp8Backend(fmt).encode(view)

        assert encoded.shape == view.shape
        assert equal_bytes(encoded, native_codes(view, fmt))

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_a_strided_slice_matches(self, fmt):
        generator = torch.Generator().manual_seed(12)

        base = torch.randn(256, generator=generator) * 10

        every_third = base[::3]

        assert equal_bytes(
            SoftwareFp8Backend(fmt).encode(every_third),
            native_codes(every_third, fmt),
        )

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_shape_and_device_are_preserved(self, fmt):
        values = torch.randn(3, 4, 5)

        encoded = SoftwareFp8Backend(fmt).encode(values)

        assert encoded.shape == values.shape
        assert encoded.device == values.device
        assert encoded.dtype is ENCODED_DTYPE


class TestOverflowAndUnderflow:

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_below_the_threshold_saturates_to_max_finite(self, fmt):
        """Just under the boundary, every format gives its largest value."""
        below = fmt.overflow_threshold * (1 - 2**-20)

        values = torch.tensor([below, -below], dtype=torch.float32)

        decoded = SoftwareFp8Backend(fmt).decode(
            SoftwareFp8Backend(fmt).encode(values)
        )

        assert decoded[0].item() == fmt.max_finite
        assert decoded[1].item() == -fmt.max_finite

    def test_e4m3_saturates_rather_than_overflowing(self):
        """Even infinity encodes as 448: this format has nowhere else to go."""
        values = torch.tensor(
            [480.0, 1e30, float("inf"), -float("inf")],
            dtype=torch.float32,
        )

        backend = SoftwareFp8Backend(E4M3)

        decoded = backend.decode(backend.encode(values))

        assert decoded.tolist() == [448.0, 448.0, 448.0, -448.0]
        assert equal_bytes(backend.encode(values), native_codes(values, E4M3))

    def test_e5m2_overflows_to_infinity_at_the_midpoint(self):
        values = torch.tensor(
            [61439.0, 61440.0, 1e30, float("inf")],
            dtype=torch.float32,
        )

        backend = SoftwareFp8Backend(E5M2)

        decoded = backend.decode(backend.encode(values))

        assert decoded[0].item() == 57344.0
        assert decoded[1].item() == float("inf")
        assert decoded[2].item() == float("inf")
        assert decoded[3].item() == float("inf")

    @pytest.mark.parametrize(
        ("fmt", "threshold"), [(E4M3FNUZ, 248.0), (E5M2FNUZ, 61440.0)],
        ids=["e4m3fnuz", "e5m2fnuz"],
    )
    def test_an_fnuz_format_overflows_to_nan(self, fmt, threshold):
        """No infinity to reach, so the boundary produces NaN instead."""
        values = torch.tensor(
            [threshold * (1 - 2**-20), threshold, -threshold, float("inf")],
            dtype=torch.float32,
        )

        backend = SoftwareFp8Backend(fmt)

        encoded = backend.encode(values)
        decoded = backend.decode(encoded)

        assert decoded[0].item() == fmt.max_finite
        assert torch.isnan(decoded[1:]).all().item() is True
        assert encoded[1].item() == 0x80
        assert encoded[2].item() == 0x80
        assert equal_bytes(encoded, native_codes(values, fmt))

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_underflow_rounds_to_zero(self, fmt):
        """Below half the smallest subnormal there is nothing else to be."""
        values = torch.tensor(
            [fmt.smallest_subnormal / 4, -fmt.smallest_subnormal / 4, 1e-40],
            dtype=torch.float32,
        )

        backend = SoftwareFp8Backend(fmt)

        encoded = backend.encode(values)

        assert backend.decode(encoded).abs().sum().item() == 0.0
        assert equal_bytes(encoded, native_codes(values, fmt))

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_the_subnormal_tie_rounds_to_zero(self, fmt):
        """Exactly half the smallest subnormal: zero's code is even."""
        half = fmt.smallest_subnormal / 2

        values = torch.tensor([half, -half], dtype=torch.float32)

        encoded = SoftwareFp8Backend(fmt).encode(values)

        assert encoded[0].item() == 0x00
        assert equal_bytes(encoded, native_codes(values, fmt))

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_the_smallest_subnormal_survives(self, fmt):
        values = torch.tensor(
            [fmt.smallest_subnormal, -fmt.smallest_subnormal],
            dtype=torch.float32,
        )

        backend = SoftwareFp8Backend(fmt)

        decoded = backend.decode(backend.encode(values))

        assert decoded[0].item() == fmt.smallest_subnormal

        if fmt.has_signed_zero:
            assert decoded[1].item() == -fmt.smallest_subnormal

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_every_subnormal_round_trips_exactly(self, fmt):
        step = fmt.smallest_subnormal

        values = torch.tensor(
            [step * k for k in range(1, fmt.mantissa_divisor)],
            dtype=torch.float32,
        )

        backend = SoftwareFp8Backend(fmt)

        assert torch.equal(backend.decode(backend.encode(values)), values)


class TestZeroAndNan:

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_nan_encodes_to_the_format_s_nan_code(self, fmt):
        values = torch.tensor([float("nan")], dtype=torch.float32)

        encoded = SoftwareFp8Backend(fmt).encode(values)

        assert encoded.item() == fmt.nan_code
        assert equal_bytes(encoded, native_codes(values, fmt))

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_a_negative_nan_follows_the_format(self, fmt):
        negative_nan = torch.tensor([0xFFC00000], dtype=torch.int64).to(
            torch.int32
        ).view(torch.float32)

        encoded = SoftwareFp8Backend(fmt).encode(negative_nan)

        if fmt.nan_is_signed:
            assert encoded.item() == fmt.nan_code | 0x80
        else:
            assert encoded.item() == 0x80

        assert equal_bytes(encoded, native_codes(negative_nan, fmt))

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_positive_and_negative_zero(self, fmt):
        values = torch.tensor([0.0, -0.0], dtype=torch.float32)

        encoded = SoftwareFp8Backend(fmt).encode(values)

        assert encoded[0].item() == 0x00

        if fmt.has_signed_zero:
            assert encoded[1].item() == 0x80
        else:
            # 0x80 is NaN here, so -0.0 has to become 0x00.
            assert encoded[1].item() == 0x00

        assert equal_bytes(encoded, native_codes(values, fmt))

    @pytest.mark.parametrize("fmt", [E4M3FNUZ, E5M2FNUZ], ids=["e4m3", "e5m2"])
    def test_an_fnuz_format_never_emits_a_signed_zero(self, fmt):
        """A tiny negative must not become NaN by acquiring the sign bit."""
        values = torch.tensor(
            [-1e-30, -0.0, -fmt.smallest_subnormal / 4],
            dtype=torch.float32,
        )

        encoded = SoftwareFp8Backend(fmt).encode(values)

        assert encoded.tolist() == [0x00, 0x00, 0x00]
        assert torch.isnan(SoftwareFp8Backend(fmt).decode(encoded)).any().item() is False

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_a_tensor_without_nan_skips_the_nan_path(self, fmt):
        """The common case: no NaN mask is applied at all."""
        values = torch.randn(32)

        encoded = SoftwareFp8Backend(fmt).encode(values)

        assert equal_bytes(encoded, native_codes(values, fmt))


# ---------------------------------------------------------------------------
# Devices
# ---------------------------------------------------------------------------

class TestAcrossDevices:

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_the_software_path_gives_the_same_bytes_on_every_device(
        self, fmt, device
    ):
        """How a format with no kernel on this device is verified at all.

        The software bytes produced on the device are compared against the
        CPU's native conversion, so a backend that has no FP8 kernel is
        still held to the kernel's answer.
        """
        values = exhaustive_probe(fmt)

        encoded = SoftwareFp8Backend(fmt).encode(values.to(device))

        assert encoded.device.type == device.type

        assert equal_bytes(encoded, native_codes(values, fmt))

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_the_codec_picks_a_backend_and_round_trips(self, fmt, device):
        codec = Fp8Codec(fmt.precision)

        values = exhaustive_probe(fmt).to(device)

        encoded = codec.encode(values)

        assert encoded.device.type == device.type

        assert equal_bytes(
            codec.raw_codes(encoded),
            native_codes(exhaustive_probe(fmt), fmt),
        )

        decoded = codec.decode(encoded)

        assert decoded.device.type == device.type
        assert decoded.shape == values.shape

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_the_input_is_never_moved_off_its_device(self, fmt, device):
        """No silent CPU fallback: the tables come to the data."""
        codec = Fp8Codec(fmt.precision)

        values = torch.randn(128, device=device)

        assert codec.encode(values).device.type == device.type
        assert codec.decode(codec.encode(values)).device.type == device.type

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_native_and_software_agree_where_both_are_available(
        self, fmt, device
    ):
        codec = Fp8Codec(fmt.precision)

        if not codec.native.is_available(device):
            # Nothing to compare on this device; the software path is
            # checked against the CPU's native conversion above.
            return

        values = exhaustive_probe(fmt).to(device)

        assert equal_bytes(
            raw_bytes(codec.native.encode(values)),
            codec.software.encode(values),
        )


# ---------------------------------------------------------------------------
# Backend selection and capability reporting
# ---------------------------------------------------------------------------

class TestBackendSelection:

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    def test_the_cpu_uses_its_native_kernels(self, precision):
        codec = Fp8Codec(precision)

        assert codec.backend_name(CPU) == NATIVE
        assert codec.storage_for(CPU) is Fp8Storage.NATIVE_DTYPE
        assert codec.storage_dtype_for(CPU) is precision.dtype

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    def test_software_is_chosen_when_the_dtype_is_absent(
        self, precision, monkeypatch
    ):
        codec = Fp8Codec(precision)

        monkeypatch.delattr(torch, codec.format.dtype_name)
        QuantizationCapabilities.clear_cache()

        assert codec.backend_name(CPU) == SOFTWARE
        assert codec.storage_for(CPU) is Fp8Storage.ENCODED_UINT8
        assert codec.storage_dtype_for(CPU) is ENCODED_DTYPE

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    def test_the_native_backend_reports_why_it_is_unavailable(
        self, precision, monkeypatch
    ):
        codec = Fp8Codec(precision)

        monkeypatch.delattr(torch, codec.format.dtype_name)
        QuantizationCapabilities.clear_cache()

        reason = codec.native.unavailable_reason(CPU)

        assert reason is not None
        assert codec.format.dtype_name in reason
        assert torch.__version__ in reason

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    def test_encoding_natively_without_the_dtype_raises(
        self, precision, monkeypatch
    ):
        """The native backend says so rather than silently producing nothing."""
        codec = Fp8Codec(precision)

        monkeypatch.delattr(torch, codec.format.dtype_name)

        with pytest.raises(RuntimeError, match="does not define"):
            codec.native.encode(torch.randn(4))

    def test_a_non_fp8_precision_is_refused(self):
        with pytest.raises(ValueError, match="is not an FP8 format"):
            Fp8Codec(PrecisionType.INT8)

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    def test_the_software_backend_is_available_everywhere(self, precision):
        codec = Fp8Codec(precision)

        for device in DEVICES:
            assert codec.software.is_available(device) is True
            assert codec.software.unavailable_reason(device) is None

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    def test_forcing_software_works_where_native_is_available(self, precision):
        codec = Fp8Codec(precision)

        values = torch.randn(256) * 30

        assert equal_bytes(
            codec.encode_in_software(values),
            raw_bytes(codec.encode(values)),
        )

    def test_encoding_rejects_a_non_tensor(self):
        with pytest.raises(TypeError, match="must be a torch.Tensor"):
            Fp8Codec(PrecisionType.FP8_E4M3).software.encode([1.0, 2.0])

    def test_decoding_rejects_the_wrong_payload_dtype(self):
        codec = Fp8Codec(PrecisionType.FP8_E4M3)

        with pytest.raises(TypeError, match="software FP8 payload"):
            codec.software.decode(torch.zeros(4, dtype=torch.int8))


class TestSupportReporting:

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_the_levels_are_reported_separately(self, precision, device):
        support = Fp8Codec(precision).support(device)

        assert isinstance(support, Fp8Support)
        assert support.encoded_storage is True
        assert support.software_conversion is True
        assert support.usable is True
        assert support.native_acceleration is None

        # Conversion support never implies execution support.
        assert support.model_execution is False

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    def test_the_cpu_reports_native_conversion_and_computation(self, precision):
        support = Fp8Codec(precision).support(CPU)

        assert support.native_conversion is True
        assert support.native_storage is True
        assert support.computation is True
        assert support.backend == NATIVE
        assert support.is_emulated is False
        assert support.reason is None

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    def test_without_the_dtype_the_report_names_software(
        self, precision, monkeypatch
    ):
        codec = Fp8Codec(precision)

        monkeypatch.delattr(torch, codec.format.dtype_name)
        QuantizationCapabilities.clear_cache()

        support = codec.support(CPU)

        assert support.native_conversion is False
        assert support.native_storage is False
        assert support.software_conversion is True
        assert support.computation is False
        assert support.backend == SOFTWARE
        assert support.is_emulated is True
        assert support.usable is True
        assert support.reason is not None

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_as_dict_is_json_shaped(self, precision, device):
        described = Fp8Codec(precision).support(device).as_dict()

        assert described["precision"] == precision.value
        assert described["device"] == str(device)
        assert described["native_acceleration"] is None

        for key, value in described.items():
            assert isinstance(value, (str, bool, type(None))), key

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_software_conversion_is_not_reported_as_computation(self, device):
        """The claim the whole split exists to prevent."""
        for precision in FP8_PRECISIONS:

            support = Fp8Codec(precision).support(device)

            if support.is_emulated:
                assert support.computation is False


# ---------------------------------------------------------------------------
# Storage representations
# ---------------------------------------------------------------------------

class TestStorage:

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_a_native_payload_is_classified_as_native(self, fmt):
        payload = torch.randn(8).to(getattr(torch, fmt.dtype_name))

        assert classify(payload) is Fp8Storage.NATIVE_DTYPE

    def test_an_encoded_payload_is_classified_as_encoded(self):
        assert classify(torch.zeros(8, dtype=torch.uint8)) is (
            Fp8Storage.ENCODED_UINT8
        )

    @pytest.mark.parametrize(
        "dtype", [torch.int8, torch.int16, torch.float32, torch.float16]
    )
    def test_anything_else_is_refused(self, dtype):
        with pytest.raises(TypeError, match="neither an FP8 dtype"):
            classify(torch.zeros(4, dtype=dtype))

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_raw_bytes_reinterprets_rather_than_converts(self, fmt):
        values = torch.tensor([2.0, -2.0, 0.0], dtype=torch.float32)

        native = values.to(getattr(torch, fmt.dtype_name))

        assert torch.equal(
            raw_bytes(native),
            SoftwareFp8Backend(fmt).encode(values),
        )

    def test_raw_bytes_passes_an_encoded_payload_through(self):
        payload = torch.tensor([1, 2, 3], dtype=torch.uint8)

        assert raw_bytes(payload) is payload

    def test_payload_bytes_is_one_per_value(self):
        assert payload_bytes(0) == 0
        assert payload_bytes(1024) == 1024

    def test_payload_bytes_refuses_a_negative_count(self):
        with pytest.raises(ValueError, match="cannot be negative"):
            payload_bytes(-1)


# ---------------------------------------------------------------------------
# Table caching
# ---------------------------------------------------------------------------

class TestTableCaching:

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_tables_are_built_once_per_device_and_dtype(self, fmt):
        backend = SoftwareFp8Backend(fmt)

        first = backend._tables(CPU, torch.float32)
        second = backend._tables(CPU, torch.float32)

        assert first[0] is second[0]
        assert first[1] is second[1]

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_the_cache_key_separates_work_dtypes(self, fmt):
        """Encoding only ever asks for float32, but the key is not confused
        if something else does."""
        backend = SoftwareFp8Backend(fmt)

        assert (
            backend._tables(CPU, torch.float32)[0]
            is not backend._tables(CPU, torch.float64)[0]
        )

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_encoding_only_builds_the_float32_table(self, fmt):
        SoftwareFp8Backend.clear_cache()

        SoftwareFp8Backend(fmt).encode(torch.randn(16, dtype=torch.float64))

        keys = list(SoftwareFp8Backend._TABLES)

        assert keys == [(fmt.precision.value, "cpu", "torch.float32")]

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_the_cache_is_shared_between_instances(self, fmt):
        """The registry hands out a fresh quantizer per call."""
        first = SoftwareFp8Backend(fmt)._tables(CPU, torch.float32)
        second = SoftwareFp8Backend(fmt)._tables(CPU, torch.float32)

        assert first[0] is second[0]

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_clearing_the_cache_rebuilds(self, fmt):
        backend = SoftwareFp8Backend(fmt)

        first = backend._tables(CPU, torch.float32)[0]

        SoftwareFp8Backend.clear_cache()

        assert backend._tables(CPU, torch.float32)[0] is not first

    @pytest.mark.parametrize("fmt", FORMATS, ids=FORMAT_IDS)
    def test_the_table_is_small(self, fmt):
        """Bounded memory: no N x 256 anything."""
        backend = SoftwareFp8Backend(fmt)

        assert backend.magnitudes().numel() <= 129
        assert backend.decode_values().numel() == 256

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_tables_live_on_the_device_they_are_used_on(self, device):
        backend = SoftwareFp8Backend(E5M2)

        assert backend.magnitudes(device).device.type == device.type
        assert backend.decode_values(device).device.type == device.type


# ---------------------------------------------------------------------------
# Through the quantizer, at every granularity
# ---------------------------------------------------------------------------

class TestQuantizerIntegration:

    @pytest.fixture
    def weights(self):
        generator = torch.Generator().manual_seed(5)

        return torch.randn(16, 128, generator=generator) * 3

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_the_legacy_path_round_trips(self, precision, device, weights):
        source = weights.to(device)

        quantizer = FP8Quantizer(precision)

        quantized = quantizer.quantize(source)
        result = quantizer.dequantize(quantized)

        assert result.shape == source.shape
        assert result.dtype is source.dtype
        assert result.device.type == device.type
        assert quantized.compression_ratio == pytest.approx(4.0)

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    @pytest.mark.parametrize(
        "granularity", GRANULARITIES, ids=GRANULARITY_IDS
    )
    def test_every_granularity_round_trips(
        self, precision, device, granularity, weights
    ):
        source = weights.to(device)

        config = QuantizationConfig(granularity=granularity, group_size=32)

        quantizer = FP8Quantizer(precision, config)

        quantized = quantizer.quantize(source)
        result = quantizer.dequantize(quantized)

        assert result.shape == source.shape
        assert quantized.layout is not None
        assert quantized.compression_ratio > 3.0

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    @pytest.mark.parametrize(
        "granularity", GRANULARITIES, ids=GRANULARITY_IDS
    )
    def test_an_emulated_device_reconstructs_identically_to_the_cpu(
        self, precision, granularity, weights
    ):
        """The claim that matters for using these formats on this machine.

        Same weights, same configuration, one device converting natively and
        one in software: the reconstructions must be equal, not close.
        """
        config = QuantizationConfig(granularity=granularity, group_size=32)

        reference = FP8Quantizer(precision, config)

        expected = reference.dequantize(reference.quantize(weights))

        for device in DEVICES[1:]:

            quantizer = FP8Quantizer(precision, config)

            source = weights.to(device)

            result = quantizer.dequantize(quantizer.quantize(source))

            assert torch.equal(result.cpu(), expected)

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    def test_the_payload_is_one_byte_per_weight_either_way(
        self, precision, weights
    ):
        native = FP8Quantizer(precision).quantize(weights)

        assert native.data_memory_bytes == weights.numel()

        for device in DEVICES[1:]:

            payload = FP8Quantizer(precision).quantize(weights.to(device))

            assert payload.data_memory_bytes == weights.numel()

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_the_quantizer_reports_which_backend_it_used(
        self, precision, device
    ):
        quantizer = FP8Quantizer(precision)

        assert quantizer.implementation_for(device) in {"native", "emulated"}
        assert quantizer.has_software_conversion is True
        assert quantizer.support(device).precision is precision

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    def test_storage_needs_only_uint8(self, precision):
        quantizer = FP8Quantizer(precision)

        assert quantizer.required_dtypes() == ("uint8",)

        for device in DEVICES:
            assert quantizer.is_supported(device) is True

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    @pytest.mark.parametrize(
        "dtype", SOURCE_DTYPES, ids=SOURCE_DTYPE_IDS
    )
    def test_every_source_dtype_survives_the_round_trip(
        self, precision, dtype, weights
    ):
        source = weights.to(dtype)

        quantizer = FP8Quantizer(precision)

        result = quantizer.dequantize(quantizer.quantize(source))

        assert result.dtype is dtype

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    def test_a_noncontiguous_input_round_trips(self, precision, weights):
        source = weights.t()

        assert source.is_contiguous() is False

        quantizer = FP8Quantizer(precision)

        result = quantizer.dequantize(quantizer.quantize(source))

        assert result.shape == source.shape

    def test_an_invalid_precision_is_refused(self):
        with pytest.raises(ValueError, match="Invalid FP8 precision"):
            FP8Quantizer(PrecisionType.INT8)

    @pytest.mark.parametrize("precision", FP8_PRECISIONS, ids=lambda p: p.value)
    def test_exactly_representable_weights_survive_unscaled(self, precision):
        """With a scale of one, the format's own values must be exact."""
        fmt = FP8_FORMATS[precision]

        magnitudes = fmt.magnitude_table()

        # Scaled so absmax maps onto max_finite, i.e. a scale of exactly 1.
        values = torch.tensor(
            [value for value in magnitudes if value <= fmt.max_finite],
            dtype=torch.float32,
        )

        quantizer = FP8Quantizer(precision)

        result = quantizer.dequantize(quantizer.quantize(values))

        assert torch.equal(result, values)


class TestAllocationProbe:
    """``_can_allocate`` separates "no kernel" from "something is wrong"."""

    def test_an_unrelated_error_is_not_mistaken_for_absent_support(
        self, monkeypatch
    ):
        """A bug in the harness must not be reported as missing hardware."""
        from . import codec as codec_module

        def explode(*args, **kwargs):
            raise RuntimeError("size mismatch in the test harness")

        monkeypatch.setattr(codec_module.torch, "zeros", explode)

        with pytest.raises(RuntimeError, match="size mismatch"):
            codec_module._can_allocate(torch.float8_e4m3fn, CPU)

    def test_it_is_only_consulted_when_native_conversion_failed(
        self, monkeypatch
    ):
        """Where the kernel works, the dtype plainly allocates.

        ``support`` short-circuits rather than allocating a second tensor to
        learn what it already knows.
        """
        from . import codec as codec_module

        calls = []

        monkeypatch.setattr(
            codec_module,
            "_can_allocate",
            lambda dtype, device: calls.append(dtype) or True,
        )

        Fp8Codec(PrecisionType.FP8_E4M3).support(CPU)

        assert calls == []

    def test_a_missing_kernel_is_reported_as_unsupported(self, monkeypatch):
        from . import codec as codec_module

        def explode(*args, **kwargs):
            raise RuntimeError("Undefined type Float8_e4m3fn")

        monkeypatch.setattr(codec_module.torch, "zeros", explode)
        monkeypatch.setattr(
            codec_module.Fp8Codec,
            "support",
            codec_module.Fp8Codec.support,
        )

        assert codec_module._can_allocate(torch.float8_e4m3fn, CPU) is False

    def test_a_precision_without_a_dtype_cannot_be_allocated(self):
        from . import codec as codec_module

        assert codec_module._can_allocate(None, CPU) is False

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_a_dtype_the_device_has_can_be_allocated(self, device):
        """The affirmative answer, which no local backend reaches through
        ``support`` -- a device here either converts a dtype or cannot hold
        it either -- but which a backend that allocated without converting
        would."""
        from . import codec as codec_module

        assert codec_module._can_allocate(torch.float32, device) is True
