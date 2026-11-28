"""The floating-point module's adapter over the engine.

Assembles three kinds of fact about a format and keeps their provenance
distinct, because they are not equally certain:

* **Definitional** — field widths, bias, the largest finite value. Properties
  of the format, true on any machine. From ``formats``.
* **Measured** — whether *this* device can store, convert or compute in the
  format. Properties of the hardware and the PyTorch build, established by
  the engine probing the device. From ``PrecisionManager`` and
  ``QuantizationCapabilities``.
* **Unknowable** — whether an operation reached dedicated hardware. Always
  reported as unknown, because PyTorch exposes no way to ask.

Nothing here converts anything. Where a value has to be encoded, the engine's
codec does it.
"""

from dataclasses import dataclass

import torch

from custom_lllm_infereence_engine.engine.model.device import DeviceManager
from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionManager,
    PrecisionType,
)
from custom_lllm_infereence_engine.engine.quantization.capabilities import (
    QuantizationCapabilities,
    describe_support,
)
from custom_lllm_infereence_engine.engine.quantization.fp8 import Fp8Codec
from custom_lllm_infereence_engine.learning_lab.adapters import (
    derivations,
    numbers,
)
from custom_lllm_infereence_engine.learning_lab.adapters.formats import (
    ALL_FORMAT_ORDER,
    FLOAT_FORMAT_ORDER,
    CodebookFormat,
    FloatFormat,
    any_format,
    codebook_format,
    codebook_formats,
    float_format,
    float_formats,
    is_float_format,
)

# How many representable values may be listed in full. The 8-bit and 4-bit
# formats can be enumerated; the wide ones cannot, and saying so is more
# useful than truncating 2**64 values.
ENUMERABLE_BIT_WIDTH = 8


def available_formats() -> list[dict]:
    """Every format the module covers, with just enough to render a list."""

    listed = []

    for precision in ALL_FORMAT_ORDER:

        spec = any_format(precision)

        listed.append(
            {
                "precision": spec.precision.value,
                "label": spec.label,
                "family": spec.family.value,
                "total_bits": spec.total_bits,
                "is_float_layout": is_float_format(precision),
                "max_finite": numbers.number(spec.max_finite).as_dict(),
                "enumerable": spec.total_bits <= ENUMERABLE_BIT_WIDTH,
            }
        )

    return listed


# ---------------------------------------------------------------------------
# Describing one format
# ---------------------------------------------------------------------------

def describe(precision, device: torch.device | None = None) -> dict:
    """Everything the module knows about one format on one device."""

    spec = any_format(precision)

    device = device or torch.device("cpu")

    described = {
        "specification": spec.as_dict(),
        "device": str(device),
        "capability": capability(spec.precision, device),
    }

    if isinstance(spec, CodebookFormat):
        described["codebook"] = _codebook_detail(spec)
        described["derivations"] = []
        return described

    described["values"] = _key_values(spec)
    described["specials"] = special_values(spec)
    described["spacing"] = spacing_table(spec)
    described["derivations"] = derivations.available_topics()

    if spec.total_bits <= ENUMERABLE_BIT_WIDTH:
        described["representable"] = representable_values(spec)

    return described


def _key_values(spec: FloatFormat) -> dict:
    """The handful of values a lesson refers to constantly."""

    return {
        "max_finite": numbers.number(spec.max_finite).as_dict(),
        "smallest_normal": numbers.number(spec.smallest_normal).as_dict(),
        "smallest_subnormal": numbers.number(
            spec.smallest_subnormal
        ).as_dict(),
        "max_significand": {
            "fraction": str(spec.max_significand),
            "decimal": numbers.exact_decimal(float(spec.max_significand)),
        },
        "overflow_threshold": numbers.number(
            derivations._overflow_threshold(spec)
        ).as_dict(),
        "epsilon": numbers.number(2.0**-spec.mantissa_bits).as_dict(),
        "epsilon_explanation": (
            f"The gap between 1 and the next representable value is "
            f"2^-{spec.mantissa_bits}. It is the format's relative "
            f"resolution, and half of it bounds the relative error of "
            f"rounding any value in the normal range."
        ),
    }


def _codebook_detail(spec: CodebookFormat) -> dict:

    return {
        "entries": [
            {
                "code": code,
                "bits": format(code, f"0{spec.total_bits}b"),
                "value": numbers.number(value).as_dict(),
            }
            for code, value in enumerate(spec.values)
        ],
        "is_symmetric": spec.is_symmetric,
        "explanation": (
            "NF4's sixteen codes are the quantiles of a standard normal "
            "distribution, so the values cluster near zero where normally "
            "distributed weights cluster. The table is asymmetric: there are "
            "eight negative entries, a zero, and seven positive ones."
        ),
    }


# ---------------------------------------------------------------------------
# Capability, from the engine
# ---------------------------------------------------------------------------

def capability(precision, device: torch.device | None = None) -> dict:
    """What this device can do with this format, as the engine reports it.

    Every field here is the engine's answer, obtained by probing. Nothing is
    inferred from the format's width.
    """

    precision = PrecisionType(precision)

    device = device or torch.device("cpu")

    support = describe_support(precision, device)

    reported = {
        "device": str(device),
        "level": support.level.value,
        "native_storage": support.native_storage,
        "encoded_storage": support.encoded_storage,
        "native_conversion": support.native_conversion,
        "software_conversion": support.software_conversion,
        "conversion": support.conversion,
        "computation": support.computation,
        "model_execution": support.model_execution,
        "quantized_model_execution": (
            PrecisionManager.supports_quantized_model_execution(
                device, precision
            )
        ),
        "native_acceleration": support.native_acceleration,
        "backend": support.backend,
        "reason": support.reason,
        "source": (
            "engine.quantization.capabilities.describe_support, which probes "
            "the device rather than inspecting the dtype"
        ),
        "notes": [
            "native_acceleration is always unknown: PyTorch exposes no way "
            "to ask whether an operation reached dedicated hardware, so any "
            "answer would be a guess.",
            "computation True means arithmetic in the dtype ran and was "
            "correct. It does not mean it ran fast.",
        ],
    }

    if precision.value.startswith("fp8"):

        fp8_support = Fp8Codec(precision).support(device)

        reported["fp8"] = {
            "backend": fp8_support.backend,
            "is_emulated": fp8_support.is_emulated,
            "usable": fp8_support.usable,
            "storage": Fp8Codec(precision).storage_for(device).value,
            "note": (
                "Where the backend has no FP8 kernel, the engine's software "
                "codec converts instead and produces byte-identical "
                "results. That is conversion, not FP8 arithmetic."
            ),
        }

    return reported


def capability_matrix() -> dict:
    """Every format against every device present, in one table."""

    devices = [torch.device("cpu")]

    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    return {
        "devices": [str(device) for device in devices],
        "detected_device": str(DeviceManager.detect_device()),
        "rows": [
            {
                "precision": precision.value,
                "label": any_format(precision).label,
                "by_device": {
                    str(device): capability(precision, device)
                    for device in devices
                },
            }
            for precision in ALL_FORMAT_ORDER
        ],
        "legend": {
            "unsupported": "no tensor of the dtype can exist here",
            "storage": "a tensor can exist, but values cannot be converted",
            "conversion": "values convert in and out, which is all a "
            "quantizer's storage path needs",
            "computation": "arithmetic in the dtype runs and is correct",
        },
    }


# ---------------------------------------------------------------------------
# Special values
# ---------------------------------------------------------------------------

def special_values(spec: FloatFormat) -> list[dict]:
    """Every code that is not an ordinary finite number, and why.

    Enumerated for the narrow formats, where every special can be listed.
    For the wide formats the *rules* are listed instead, since there are
    2**52 NaN payloads in FP64 and listing them would teach nothing.
    """

    if spec.total_bits > ENUMERABLE_BIT_WIDTH:
        return _special_rules(spec)

    listed = []

    for code in range(spec.total_codes):

        decoded = spec.decode(code)

        pattern = numbers.bit_pattern(
            code, spec.total_bits, spec.exponent_bits, spec.mantissa_bits
        )

        if isinstance(decoded, str):
            kind = decoded

        elif decoded == 0.0:
            kind = (
                "negative zero"
                if numbers.number(decoded).special == numbers.NEGATIVE_ZERO
                else "zero"
            )

        else:
            continue

        listed.append(
            {
                "code": code,
                "hexadecimal": pattern.hexadecimal,
                "bits": pattern.grouped,
                "kind": kind,
                "explanation": _special_note(spec, kind, code),
            }
        )

    return listed


def _special_rules(spec: FloatFormat) -> list[dict]:

    return [
        {
            "code": None,
            "hexadecimal": None,
            "bits": f"0 {'0' * spec.exponent_bits} {'0' * spec.mantissa_bits}",
            "kind": "zero",
            "explanation": (
                "Exponent field and mantissa both zero. Negative zero is "
                "the same pattern with the sign bit set; it compares equal "
                "to positive zero but is a distinct encoding."
            ),
        },
        {
            "code": None,
            "hexadecimal": None,
            "bits": f"S {'1' * spec.exponent_bits} {'0' * spec.mantissa_bits}",
            "kind": "infinity",
            "explanation": (
                "All-ones exponent with a zero mantissa. Two of them, one "
                "per sign."
            ),
        },
        {
            "code": None,
            "hexadecimal": None,
            "bits": f"S {'1' * spec.exponent_bits} (non-zero)",
            "kind": "nan",
            "explanation": (
                f"All-ones exponent with any non-zero mantissa, so there are "
                f"2 x ({spec.mantissa_divisor} - 1) = "
                f"{2 * (spec.mantissa_divisor - 1)} NaN encodings. The "
                f"mantissa carries a payload that is not interpreted "
                f"arithmetically."
            ),
        },
    ]


def _special_note(spec: FloatFormat, kind: str, code: int) -> str:

    if kind == "zero":
        return "Exponent field and mantissa both zero."

    if kind == "negative zero":
        return (
            "The sign bit set over an otherwise zero pattern. Equal to zero "
            "under comparison, distinct under division and under "
            "copysign."
        )

    if kind == "nan":

        if not spec.has_signed_zero:
            return (
                "The single NaN of an FNUZ format, at the code other formats "
                "use for negative zero. Overflow rounds here, so an FNUZ "
                "overflow poisons subsequent arithmetic."
            )

        if spec.overflow.value == "saturate":
            return (
                "E4M3's only NaN: the all-ones exponent with the all-ones "
                "mantissa. Every other mantissa at that exponent is a finite "
                "value, which is why the format reaches 448."
            )

        return "All-ones exponent with a non-zero mantissa."

    return (
        "All-ones exponent with a zero mantissa. E5M2 is the only FP8 "
        "variant that has infinities."
    )


# ---------------------------------------------------------------------------
# Representable values and spacing
# ---------------------------------------------------------------------------

def representable_values(spec: FloatFormat) -> dict:
    """Every value a narrow format represents, for plotting.

    Only for the formats where "every value" is a finite list. The point of
    plotting them is to see the spacing double at each binade, which is the
    fact that makes a single scale per tensor a bad idea.
    """

    if spec.total_bits > ENUMERABLE_BIT_WIDTH:
        raise ValueError(
            f"{spec.label} has 2**{spec.total_bits} codes, too many to "
            f"enumerate. Use the spacing table instead."
        )

    entries = []

    for code in range(spec.total_codes):

        decoded = spec.decode(code)

        pattern = numbers.bit_pattern(
            code, spec.total_bits, spec.exponent_bits, spec.mantissa_bits
        )

        entries.append(
            {
                "code": code,
                "bits": pattern.grouped,
                "hexadecimal": pattern.hexadecimal,
                "value": (
                    None
                    if isinstance(decoded, str)
                    else numbers.number(decoded).as_dict()
                ),
                "special": decoded if isinstance(decoded, str) else None,
                "exponent_field": (
                    code >> spec.mantissa_bits
                )
                & spec.max_exponent_field,
                "mantissa_field": code & spec.max_mantissa_field,
            }
        )

    finite = [
        entry["value"]["value"]
        for entry in entries
        if entry["value"] is not None
    ]

    return {
        "entries": entries,
        "finite_count": len(finite),
        "distinct_finite_count": len(set(finite)),
        "note": (
            f"{spec.total_codes} codes encode {len(set(finite))} distinct "
            f"finite values. The gap between neighbours doubles at every "
            f"binade, so the values crowd near zero and spread out towards "
            f"the maximum."
        ),
    }


def spacing_table(spec: FloatFormat) -> dict:
    """The gap between neighbouring values, binade by binade.

    The table that explains why one scale for a whole tensor loses so much:
    the absolute resolution at 0.001 and at 100 differ by orders of
    magnitude, so a scale chosen for the largest weight is wrong for the
    smallest.
    """

    rows = []

    lowest = max(spec.min_normal_exponent, -40)
    highest = min(spec.max_unbiased_exponent, 40)

    for exponent in range(lowest, highest + 1):

        start = 2.0**exponent
        gap = start * 2.0**-spec.mantissa_bits

        rows.append(
            {
                "exponent": exponent,
                "binade_start": numbers.number(start).as_dict(),
                "binade_end": numbers.number(start * 2).as_dict(),
                "spacing": numbers.number(gap).as_dict(),
                "relative_spacing": numbers.number(
                    2.0**-spec.mantissa_bits
                ).as_dict(),
                "values_in_binade": spec.mantissa_divisor,
            }
        )

    return {
        "rows": rows,
        "truncated": (
            spec.min_normal_exponent < lowest
            or spec.max_unbiased_exponent > highest
        ),
        "subnormal_spacing": numbers.number(
            spec.smallest_subnormal
        ).as_dict(),
        "explanation": (
            f"Within one binade the spacing is constant; crossing into the "
            f"next doubles it. The *relative* spacing is the same everywhere "
            f"in the normal range, at 2^-{spec.mantissa_bits}, which is why "
            f"floating point gives roughly constant relative error and fixed "
            f"point does not. In the subnormal range the spacing stops "
            f"halving and stays at "
            f"{numbers.exact_decimal(spec.smallest_subnormal)}, so relative "
            f"precision degrades as values approach zero."
        ),
    }


# ---------------------------------------------------------------------------
# Inspecting a value
# ---------------------------------------------------------------------------

def inspect_value(precision, value: float) -> dict:
    """Round-trip one value through a format and report what happened."""

    spec = float_format(precision)

    encode = derivations.encode_derivation(spec, value)

    stored = encode.value

    detail = {
        "requested": numbers.number(value).as_dict(),
        "stored": stored,
        "encode_derivation": encode.as_dict(),
    }

    if stored.get("value") is not None:

        code = _code_for(spec, stored["value"])

        if code is not None:
            detail["code"] = code
            detail["decode_derivation"] = derivations.decode_derivation(
                spec, code
            ).as_dict()

        error = abs(value - stored["value"]) if value == value else None

        detail["absolute_error"] = (
            numbers.number(error).as_dict() if error is not None else None
        )

        detail["relative_error"] = (
            numbers.number(error / abs(value)).as_dict()
            if error is not None and value not in (0.0, -0.0)
            else None
        )

    return detail


def _code_for(spec: FloatFormat, value: float) -> int | None:
    """The code a value occupies, where the format can be searched."""

    if spec.total_bits <= ENUMERABLE_BIT_WIDTH:

        for code in range(spec.total_codes):

            decoded = spec.decode(code)

            if (
                isinstance(decoded, float)
                and decoded == value
                and numbers.number(decoded).special
                == numbers.number(value).special
            ):
                return code

        return None

    try:
        return numbers.code_of(value, spec.dtype)

    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

COMPARISON_FIELDS = (
    ("total_bits", "Total bits"),
    ("exponent_bits", "Exponent bits"),
    ("mantissa_bits", "Mantissa bits"),
    ("exponent_bias", "Exponent bias"),
    ("max_finite", "Largest finite"),
    ("smallest_normal", "Smallest normal"),
    ("smallest_subnormal", "Smallest subnormal"),
    ("epsilon", "Epsilon (2^-mantissa)"),
    ("has_signed_zero", "Signed zero"),
    ("has_infinity", "Infinity"),
    ("overflow", "Overflow behaviour"),
)


def compare(precisions, device: torch.device | None = None) -> dict:
    """Put several formats side by side.

    Deliberately includes the fields where the formats *disagree* rather than
    a uniform summary: the bias, the overflow rule and the signed zero are
    what separate E4M3 from E4M3FNUZ, and a table that omitted them would
    make the two look identical.
    """

    if not precisions:
        raise ValueError("Comparing needs at least one format")

    specs = []

    for precision in precisions:

        spec = any_format(precision)

        if isinstance(spec, CodebookFormat):
            raise ValueError(
                f"{spec.precision.value} is a codebook format and has no "
                "exponent or mantissa to compare. Compare it on error and "
                "memory instead, in the error-analysis module."
            )

        specs.append(spec)

    device = device or torch.device("cpu")

    rows = []

    for key, label in COMPARISON_FIELDS:

        row = {"field": key, "label": label, "by_precision": {}}

        for spec in specs:
            row["by_precision"][spec.precision.value] = _comparison_cell(
                spec, key
            )

        row["all_equal"] = (
            len({str(cell) for cell in row["by_precision"].values()}) == 1
        )

        rows.append(row)

    return {
        "precisions": [spec.precision.value for spec in specs],
        "labels": {
            spec.precision.value: spec.label for spec in specs
        },
        "rows": rows,
        "capability": {
            spec.precision.value: capability(spec.precision, device)
            for spec in specs
        },
        "observations": _comparison_observations(specs),
    }


def _comparison_cell(spec: FloatFormat, key: str):

    if key == "max_finite":
        return numbers.number(spec.max_finite).as_dict()

    if key == "smallest_normal":
        return numbers.number(spec.smallest_normal).as_dict()

    if key == "smallest_subnormal":
        return numbers.number(spec.smallest_subnormal).as_dict()

    if key == "epsilon":
        return numbers.number(2.0**-spec.mantissa_bits).as_dict()

    if key == "overflow":
        return spec.overflow.value

    return getattr(spec, key)


def _comparison_observations(specs: list[FloatFormat]) -> list[str]:
    """The trade-offs the numbers show, stated once rather than per row."""

    observations = []

    widths = {spec.total_bits for spec in specs}

    if len(widths) == 1 and len(specs) > 1:

        width = widths.pop()

        observations.append(
            f"All {len(specs)} formats are {width} bits wide, so they hold "
            f"the same number of distinct values. They differ only in where "
            f"those values are placed: more exponent bits buy range at the "
            f"cost of resolution, and more mantissa bits the reverse."
        )

    by_exponent = sorted(specs, key=lambda spec: spec.exponent_bits)

    if len(by_exponent) > 1 and (
        by_exponent[0].exponent_bits != by_exponent[-1].exponent_bits
    ):

        narrow, wide = by_exponent[0], by_exponent[-1]

        observations.append(
            f"{wide.label} has {wide.exponent_bits - narrow.exponent_bits} "
            f"more exponent bits than {narrow.label}, reaching "
            f"{numbers.exact_decimal(wide.max_finite)} against "
            f"{numbers.exact_decimal(narrow.max_finite)}; it pays with "
            f"{narrow.mantissa_bits - wide.mantissa_bits} fewer mantissa "
            f"bits, so its relative resolution is "
            f"{2 ** (narrow.mantissa_bits - wide.mantissa_bits)}x coarser."
        )

    fnuz = [spec for spec in specs if not spec.has_signed_zero]
    signed = [spec for spec in specs if spec.has_signed_zero]

    if fnuz and signed:
        observations.append(
            "The FNUZ formats drop negative zero to gain a NaN encoding, and "
            "carry a bias one larger, which shifts their whole range down by "
            "a factor of two. Same field widths, half the reach."
        )

    overflow_rules = {spec.overflow.value for spec in specs}

    if len(overflow_rules) > 1:
        observations.append(
            "The overflow rules differ, which matters when a scale is too "
            "small: saturating silently clamps, infinity is detectable, and "
            "NaN propagates into everything downstream."
        )

    return observations


# ---------------------------------------------------------------------------
# Self-check, exposed
# ---------------------------------------------------------------------------

def verification() -> dict:
    """Whether the module's arithmetic agrees with the engine and torch."""

    from custom_lllm_infereence_engine.learning_lab.adapters.formats import (
        verify_derived_layouts,
    )

    layouts = verify_derived_layouts()

    derivation_checks = {}

    for spec in float_formats():

        per_topic = {}

        for topic in derivations.TOPICS:
            per_topic[topic] = derivations.derive(spec, topic).verification

        derivation_checks[spec.precision.value] = per_topic

    return {
        "layouts": layouts,
        "derivations": derivation_checks,
        "explanation": (
            "Each format's layout is checked against the source it was taken "
            "from — the engine's own FP8 specification, the engine's FP4 "
            "table, or torch.finfo — and each derivation's final value is "
            "checked against the same source. These are assertions in the "
            "test suite as well; they are exposed here so the claim can be "
            "seen rather than taken on trust."
        ),
    }
