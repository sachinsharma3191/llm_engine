"""100% statement + branch coverage for quantization.registry."""

import pytest
import torch

from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization import registry as mod
from custom_lllm_infereence_engine.engine.quantization.registry import QuantizerRegistry
from custom_lllm_infereence_engine.engine.quantization.quantizers.base import (
    BaseQuantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.bf16 import (
    BF16Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.fp4 import (
    FP4Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.fp8 import (
    FP8Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.fp16 import (
    FP16Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.fp32 import (
    FP32Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.fp64 import (
    FP64Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.int4 import (
    INT4Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.int8 import (
    INT8Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.int16 import (
    INT16Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.int32 import (
    INT32Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.nf4 import (
    NF4Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.uint4 import (
    UINT4Quantizer,
)
from custom_lllm_infereence_engine.engine.quantization.quantizers.uint8 import (
    UINT8Quantizer,
)

DIRECT = [
    (PrecisionType.FP64, FP64Quantizer),
    (PrecisionType.FP32, FP32Quantizer),
    (PrecisionType.FP16, FP16Quantizer),
    (PrecisionType.BF16, BF16Quantizer),
    (PrecisionType.FP4_E2M1, FP4Quantizer),
    (PrecisionType.NF4, NF4Quantizer),
    (PrecisionType.INT16, INT16Quantizer),
    (PrecisionType.INT32, INT32Quantizer),
    (PrecisionType.INT8, INT8Quantizer),
    (PrecisionType.INT4, INT4Quantizer),
    (PrecisionType.UINT8, UINT8Quantizer),
    (PrecisionType.UINT4, UINT4Quantizer),
]

FP8_PRECISIONS = [
    PrecisionType.FP8_E4M3,
    PrecisionType.FP8_E5M2,
    PrecisionType.FP8_E4M3FNUZ,
    PrecisionType.FP8_E5M2FNUZ,
]


class TestTable:

    def test_registered_precisions(self):
        assert set(QuantizerRegistry._quantizers) == {
            precision for precision, _ in DIRECT
        }

    def test_fp8_is_handled_outside_the_table(self):
        for precision in FP8_PRECISIONS:
            assert precision not in QuantizerRegistry._quantizers

    def test_every_precision_is_reachable(self):
        covered = set(QuantizerRegistry._quantizers) | set(FP8_PRECISIONS)
        assert covered == set(PrecisionType)


class TestGet:

    @pytest.mark.parametrize(
        "precision, expected", DIRECT, ids=[p.value for p, _ in DIRECT]
    )
    def test_returns_the_registered_quantizer(self, precision, expected):
        quantizer = QuantizerRegistry.get(precision)
        assert isinstance(quantizer, expected)
        assert quantizer.precision is precision

    @pytest.mark.parametrize(
        "precision", FP8_PRECISIONS, ids=[p.value for p in FP8_PRECISIONS]
    )
    def test_every_fp8_variant_shares_one_quantizer(self, precision):
        quantizer = QuantizerRegistry.get(precision)
        assert isinstance(quantizer, FP8Quantizer)
        assert quantizer.precision is precision

    @pytest.mark.parametrize("precision", list(PrecisionType))
    def test_every_precision_yields_a_base_quantizer(self, precision):
        assert isinstance(QuantizerRegistry.get(precision), BaseQuantizer)

    def test_returns_a_new_instance_each_call(self):
        first = QuantizerRegistry.get(PrecisionType.INT8)
        second = QuantizerRegistry.get(PrecisionType.INT8)
        assert first is not second

    def test_fp8_also_returns_a_new_instance(self):
        first = QuantizerRegistry.get(PrecisionType.FP8_E4M3)
        second = QuantizerRegistry.get(PrecisionType.FP8_E4M3)
        assert first is not second

    @pytest.mark.parametrize("value", ["fp32", "int8", "nf4"])
    def test_accepts_the_raw_string_value(self, value):
        """PrecisionType is a str enum, so the lookups hash identically."""
        quantizer = QuantizerRegistry.get(value)
        assert quantizer.precision is PrecisionType(value)

    def test_a_raw_fp8_string_is_coerced_to_the_enum(self):
        quantizer = QuantizerRegistry.get("fp8_e5m2")
        assert isinstance(quantizer, FP8Quantizer)
        assert quantizer.precision is PrecisionType.FP8_E5M2
        assert isinstance(quantizer.precision, PrecisionType)

    def test_a_raw_fp8_string_produces_a_working_quantizer(self):
        """Regression: the key used to reach FP8Quantizer as a plain str,
        leaving precision without .dtype and failing on first use."""
        quantizer = QuantizerRegistry.get("fp8_e5m2")
        weights = torch.randn(8)
        result = quantizer.dequantize(quantizer.quantize(weights))
        assert result.shape == weights.shape

    @pytest.mark.parametrize("value", ["fp32", "int8", "nf4", "fp8_e4m3"])
    def test_every_raw_string_yields_an_enum_precision(self, value):
        quantizer = QuantizerRegistry.get(value)
        assert quantizer.precision is PrecisionType(value)

    def test_an_unregistered_precision_raises(self, monkeypatch):
        """Unreachable while the table covers every non-fp8 precision."""
        monkeypatch.delitem(QuantizerRegistry._quantizers, PrecisionType.INT8)
        with pytest.raises(NotImplementedError, match="No quantizer for"):
            QuantizerRegistry.get(PrecisionType.INT8)

    def test_the_error_names_the_precision(self, monkeypatch):
        monkeypatch.delitem(QuantizerRegistry._quantizers, PrecisionType.NF4)
        with pytest.raises(NotImplementedError) as exc:
            QuantizerRegistry.get(PrecisionType.NF4)
        assert "NF4" in str(exc.value)

    def test_an_unknown_key_is_rejected_as_an_invalid_precision(self):
        """Coercion happens first, so a bad name is a ValueError naming the
        enum rather than a NotImplementedError about a missing quantizer."""
        with pytest.raises(ValueError, match="not a valid PrecisionType"):
            QuantizerRegistry.get("fp128")

    def test_a_valid_but_unregistered_precision_still_raises_not_implemented(
        self, monkeypatch
    ):
        monkeypatch.delitem(QuantizerRegistry._quantizers, PrecisionType.FP32)
        with pytest.raises(NotImplementedError, match="No quantizer for"):
            QuantizerRegistry.get(PrecisionType.FP32)

    def test_is_callable_from_an_instance(self):
        assert isinstance(
            mod.QuantizerRegistry().get(PrecisionType.FP32), FP32Quantizer
        )

    def test_nf4_is_built_with_its_default_block_size(self):
        assert QuantizerRegistry.get(PrecisionType.NF4).block_size == 64
