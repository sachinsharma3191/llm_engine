"""100% statement + branch coverage for engine.model.config.

Run:
    pytest -q src/custom_lllm_infereence_engine/engine/model/test_config.py
    pytest -q --cov=custom_lllm_infereence_engine.engine.model.config \
              --cov-branch --cov-report=term-missing

hf_hub_download is always mocked, so the suite never touches the network.
"""

import json
import math
from dataclasses import FrozenInstanceError, fields
from unittest.mock import patch

import pytest

from custom_lllm_infereence_engine.engine.model import config as mod
from custom_lllm_infereence_engine.engine.model.config import (
    ModelConfig,
    ModelConfigLoader,
)

# Qwen2.5-0.5B: 896 / 14 == 64, and 14 % 2 == 0.
BASE_CONFIG = {
    "model_id": "Qwen/Qwen2.5-0.5B",
    "model_type": "qwen2",
    "hidden_size": 896,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "intermediate_size": 4864,
    "vocab_size": 151936,
    "max_position_embeddings": 32768,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": True,
}

# The same model as it appears in a Hugging Face config.json.
BASE_PAYLOAD = {
    "model_type": "qwen2",
    "hidden_size": 896,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "intermediate_size": 4864,
    "vocab_size": 151936,
    "max_position_embeddings": 32768,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": True,
}

DIMENSION_FIELDS = [
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "intermediate_size",
    "vocab_size",
    "max_position_embeddings",
]

REQUIRED_PAYLOAD_KEYS = [
    "model_type",
    "hidden_size",
    "num_attention_heads",
    "num_hidden_layers",
    "intermediate_size",
    "vocab_size",
    "max_position_embeddings",
    "tie_word_embeddings",
]


def make_config(**overrides) -> ModelConfig:
    return ModelConfig(**{**BASE_CONFIG, **overrides})


def make_payload(**overrides) -> dict:
    return {**BASE_PAYLOAD, **overrides}


def without(payload: dict, key: str) -> dict:
    return {k: v for k, v in payload.items() if k != key}


# ---------------------------------------------------------------------------
# ModelConfig - shape
# ---------------------------------------------------------------------------


class TestModelConfigShape:

    def test_field_order(self):
        assert [f.name for f in fields(ModelConfig)] == [
            "model_id",
            "model_type",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "intermediate_size",
            "vocab_size",
            "max_position_embeddings",
            "rope_theta",
            "tie_word_embeddings",
        ]

    def test_every_field_is_required(self):
        with pytest.raises(TypeError):
            ModelConfig()

    def test_valid_config_round_trips(self):
        config = make_config()
        for name, value in BASE_CONFIG.items():
            assert getattr(config, name) == value

    def test_frozen(self):
        config = make_config()
        with pytest.raises(FrozenInstanceError):
            config.hidden_size = 1024

    def test_value_equality_and_hashable(self):
        a = make_config()
        b = make_config()
        c = make_config(hidden_size=1792, head_dim=128)
        assert a == b
        assert a != c
        assert len({a, b}) == 1

    def test_positional_construction(self):
        assert ModelConfig(*BASE_CONFIG.values()) == make_config()


# ---------------------------------------------------------------------------
# ModelConfig.__post_init__ - identifiers
# ---------------------------------------------------------------------------


class TestModelConfigIdentifierValidation:

    @pytest.mark.parametrize("model_id", ["", " ", "\t", "\n", "   \t\n "])
    def test_blank_model_id_rejected(self, model_id):
        with pytest.raises(ValueError, match="Model ID cannot be empty"):
            make_config(model_id=model_id)

    @pytest.mark.parametrize("model_type", ["", " ", "\t\n"])
    def test_blank_model_type_rejected(self, model_type):
        with pytest.raises(ValueError, match="Model type cannot be empty"):
            make_config(model_type=model_type)

    def test_model_id_is_not_stripped_when_valid(self):
        config = make_config(model_id="  Qwen/Qwen2.5-0.5B  ")
        assert config.model_id == "  Qwen/Qwen2.5-0.5B  "

    def test_model_id_is_checked_before_model_type(self):
        with pytest.raises(ValueError, match="Model ID cannot be empty"):
            make_config(model_id="", model_type="")

    def test_model_type_is_not_restricted_to_supported_types(self):
        """Only the loader gates on SUPPORTED_MODEL_TYPES."""
        assert make_config(model_type="gpt_neox").model_type == "gpt_neox"


# ---------------------------------------------------------------------------
# ModelConfig.__post_init__ - dimensions
# ---------------------------------------------------------------------------


class TestModelConfigDimensionValidation:

    @pytest.mark.parametrize("name", DIMENSION_FIELDS)
    @pytest.mark.parametrize("value", [0, -1, -4096])
    def test_non_positive_dimension_rejected(self, name, value):
        with pytest.raises(ValueError, match=f"{name} must be a positive integer"):
            make_config(**{name: value})

    @pytest.mark.parametrize("name", DIMENSION_FIELDS)
    @pytest.mark.parametrize("value", [1.0, 8.5, "8", None, [8]])
    def test_non_int_dimension_rejected(self, name, value):
        with pytest.raises(ValueError, match=f"{name} must be a positive integer"):
            make_config(**{name: value})

    @pytest.mark.parametrize("name", DIMENSION_FIELDS)
    def test_bool_is_not_accepted_as_an_int(self, name):
        """type(value) is not int, so True does not pass as 1."""
        with pytest.raises(ValueError, match=f"{name} must be a positive integer"):
            make_config(**{name: True})

    def test_dimension_of_one_is_allowed(self):
        config = make_config(
            hidden_size=1,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=1,
            intermediate_size=1,
            vocab_size=1,
            max_position_embeddings=1,
        )
        assert config.hidden_size == 1

    def test_first_invalid_dimension_is_reported(self):
        with pytest.raises(ValueError, match="hidden_size must be a positive integer"):
            make_config(hidden_size=0, vocab_size=0)

    def test_zero_kv_heads_is_caught_before_the_divisibility_check(self):
        """Otherwise the modulo would raise ZeroDivisionError."""
        with pytest.raises(
            ValueError, match="num_key_value_heads must be a positive integer"
        ):
            make_config(num_key_value_heads=0)

    def test_dimensions_are_checked_before_head_ratios(self):
        with pytest.raises(ValueError, match="num_attention_heads must be a positive"):
            make_config(num_attention_heads=0, num_key_value_heads=3)

    def test_head_dim_need_not_match_hidden_size(self):
        """No cross-field consistency check is performed."""
        assert make_config(head_dim=999).head_dim == 999


# ---------------------------------------------------------------------------
# ModelConfig.__post_init__ - head ratios
# ---------------------------------------------------------------------------


class TestModelConfigHeadRatioValidation:

    def test_kv_heads_above_attention_heads_rejected(self):
        with pytest.raises(ValueError, match="KV heads cannot exceed attention heads"):
            make_config(num_attention_heads=2, num_key_value_heads=4)

    def test_kv_heads_equal_to_attention_heads_allowed(self):
        config = make_config(num_attention_heads=14, num_key_value_heads=14)
        assert config.is_mha is True

    def test_indivisible_head_counts_rejected(self):
        with pytest.raises(
            ValueError, match="Attention heads must be divisible by KV heads"
        ):
            make_config(num_attention_heads=14, num_key_value_heads=4)

    def test_excess_is_checked_before_divisibility(self):
        with pytest.raises(ValueError, match="KV heads cannot exceed attention heads"):
            make_config(num_attention_heads=3, num_key_value_heads=9)

    @pytest.mark.parametrize(
        "attention_heads, kv_heads",
        [(14, 2), (14, 7), (14, 14), (8, 1), (1, 1), (32, 8)],
    )
    def test_valid_ratios_accepted(self, attention_heads, kv_heads):
        config = make_config(
            num_attention_heads=attention_heads,
            num_key_value_heads=kv_heads,
        )
        assert config.num_key_value_heads == kv_heads


# ---------------------------------------------------------------------------
# ModelConfig.__post_init__ - rope_theta
# ---------------------------------------------------------------------------


class TestModelConfigRopeThetaValidation:

    def test_none_is_allowed(self):
        assert make_config(rope_theta=None).rope_theta is None

    @pytest.mark.parametrize("value", [1e-9, 1.0, 10000.0, 1000000.0, 1e12])
    def test_finite_positive_values_allowed(self, value):
        assert make_config(rope_theta=value).rope_theta == value

    def test_an_int_is_allowed(self):
        assert make_config(rope_theta=10000).rope_theta == 10000

    @pytest.mark.parametrize("value", [0.0, -1.0, -1e6])
    def test_non_positive_rejected(self, value):
        with pytest.raises(ValueError, match="RoPE theta must be finite and positive"):
            make_config(rope_theta=value)

    @pytest.mark.parametrize(
        "value", [math.inf, -math.inf, math.nan, float("inf"), float("nan")]
    )
    def test_non_finite_rejected(self, value):
        with pytest.raises(ValueError, match="RoPE theta must be finite and positive"):
            make_config(rope_theta=value)

    @pytest.mark.parametrize(
        "value",
        ["10000", "", b"10000", [10000.0], (10000.0,), {"theta": 1}, object()],
        ids=["str", "empty_str", "bytes", "list", "tuple", "dict", "object"],
    )
    def test_a_non_numeric_value_raises_value_error(self, value):
        """It used to reach math.isfinite() and escape as a TypeError.

        A configuration file is validated by catching one exception type,
        so a malformed value must not pick a different one depending on
        which malformation it is.
        """
        with pytest.raises(ValueError, match="must be a finite positive number"):
            make_config(rope_theta=value)

    @pytest.mark.parametrize("value", [True, False], ids=["true", "false"])
    def test_a_bool_is_rejected(self, value):
        """bool subclasses int, so `"rope_theta": true` used to be accepted
        as a base of 1.0 rather than reported as malformed."""
        with pytest.raises(ValueError, match="not bool"):
            make_config(rope_theta=value)

    def test_the_message_names_the_offending_type(self):
        with pytest.raises(ValueError) as exc:
            make_config(rope_theta="10000")
        assert "str" in str(exc.value)

    @pytest.mark.parametrize(
        "value",
        [complex(1, 0), complex(0, 1)],
        ids=["real_complex", "imaginary_complex"],
    )
    def test_a_complex_number_is_rejected(self, value):
        with pytest.raises(ValueError, match="not complex"):
            make_config(rope_theta=value)

    def test_a_decimal_is_rejected(self):
        """Not a float or an int, so it is refused rather than coerced."""
        from decimal import Decimal

        with pytest.raises(ValueError, match="not Decimal"):
            make_config(rope_theta=Decimal("10000"))

    def test_a_fraction_is_rejected(self):
        from fractions import Fraction

        with pytest.raises(ValueError, match="not Fraction"):
            make_config(rope_theta=Fraction(10000, 1))

    @pytest.mark.parametrize(
        "value", [-0.0, 5e-324, -5e-324], ids=["negative_zero", "tiny", "neg_tiny"]
    )
    def test_the_boundary_at_zero(self, value):
        """-0.0 <= 0 is True, so negative zero is refused; the smallest
        positive subnormal is not."""
        if value > 0:
            assert make_config(rope_theta=value).rope_theta == value
        else:
            with pytest.raises(ValueError, match="finite and positive"):
                make_config(rope_theta=value)

    def test_a_numpy_float_is_accepted(self):
        """A real number that is a float subclass stays acceptable."""
        import numpy

        config = make_config(rope_theta=numpy.float64(10000.0))
        assert float(config.rope_theta) == 10000.0

    def test_rope_theta_value_returns_a_float(self):
        config = make_config(rope_theta=10000)
        assert config.rope_theta_value == 10000.0
        assert type(config.rope_theta_value) is float

    def test_rope_theta_value_rejects_an_unset_theta(self):
        """None is a legitimate config state and not a usable number.

        The key is optional in a HuggingFace config, so the field stays
        optional; a caller that needs a number asks for one and is told
        plainly when there is none.
        """
        config = make_config(rope_theta=None)
        with pytest.raises(ValueError, match="declares no rope_theta"):
            config.rope_theta_value

    def test_has_rope_theta_reports_whether_one_was_configured(self):
        assert make_config(rope_theta=10000.0).has_rope_theta is True
        assert make_config(rope_theta=None).has_rope_theta is False

    def test_a_valid_model_config_still_loads(self):
        """The real Qwen2.5 base survives the stricter validation."""
        config = make_config(rope_theta=1000000.0)
        assert config.rope_theta == 1000000.0
        assert config.rope_theta_value == 1000000.0


# ---------------------------------------------------------------------------
# ModelConfig - attention topology properties
# ---------------------------------------------------------------------------


class TestAttentionTopology:

    @pytest.mark.parametrize(
        "attention_heads, kv_heads, expected",
        [(14, 2, 7), (14, 7, 2), (14, 14, 1), (8, 1, 8), (1, 1, 1), (32, 8, 4)],
    )
    def test_gqa_group_size(self, attention_heads, kv_heads, expected):
        config = make_config(
            num_attention_heads=attention_heads,
            num_key_value_heads=kv_heads,
        )
        assert config.gqa_group_size == expected

    @pytest.mark.parametrize(
        "attention_heads, kv_heads, mha, gqa, mqa",
        [
            (14, 14, True, False, False),
            (14, 2, False, True, False),
            (14, 7, False, True, False),
            (8, 1, False, False, True),
            (1, 1, True, False, False),
        ],
    )
    def test_topology_flags(self, attention_heads, kv_heads, mha, gqa, mqa):
        config = make_config(
            num_attention_heads=attention_heads,
            num_key_value_heads=kv_heads,
        )
        assert config.is_mha is mha
        assert config.is_gqa is gqa
        assert config.is_mqa is mqa

    @pytest.mark.parametrize(
        "attention_heads, kv_heads",
        [(14, 14), (14, 2), (14, 7), (8, 1), (1, 1), (32, 8), (2, 1)],
    )
    def test_exactly_one_topology_applies(self, attention_heads, kv_heads):
        config = make_config(
            num_attention_heads=attention_heads,
            num_key_value_heads=kv_heads,
        )
        assert [config.is_mha, config.is_gqa, config.is_mqa].count(True) == 1

    def test_single_head_model_is_mha_not_mqa(self):
        """kv == 1 but attention_heads == 1, so the MQA conjunction fails."""
        config = make_config(num_attention_heads=1, num_key_value_heads=1)
        assert config.is_mqa is False
        assert config.is_mha is True

    def test_group_size_is_one_for_mha(self):
        config = make_config(num_attention_heads=14, num_key_value_heads=14)
        assert config.gqa_group_size == 1

    def test_group_size_equals_head_count_for_mqa(self):
        config = make_config(num_attention_heads=8, num_key_value_heads=1)
        assert config.gqa_group_size == 8


# ---------------------------------------------------------------------------
# ModelConfigLoader.SUPPORTED_MODEL_TYPES
# ---------------------------------------------------------------------------


class TestSupportedModelTypes:

    def test_contents(self):
        assert ModelConfigLoader.SUPPORTED_MODEL_TYPES == frozenset(
            {"qwen2", "llama", "mistral"}
        )

    def test_is_immutable(self):
        assert isinstance(ModelConfigLoader.SUPPORTED_MODEL_TYPES, frozenset)

    def test_is_shared_by_instances(self):
        assert (
            ModelConfigLoader().SUPPORTED_MODEL_TYPES
            is ModelConfigLoader.SUPPORTED_MODEL_TYPES
        )


# ---------------------------------------------------------------------------
# ModelConfigLoader.from_dict
# ---------------------------------------------------------------------------


class TestFromDict:

    def test_full_payload(self):
        config = ModelConfigLoader.from_dict("Qwen/Qwen2.5-0.5B", make_payload())
        assert config == make_config()

    def test_model_id_is_taken_from_the_argument_not_the_payload(self):
        config = ModelConfigLoader.from_dict(
            "my-org/my-model", make_payload(model_id="ignored")
        )
        assert config.model_id == "my-org/my-model"

    @pytest.mark.parametrize("model_type", ["qwen2", "llama", "mistral"])
    def test_supported_model_types(self, model_type):
        config = ModelConfigLoader.from_dict("x/y", make_payload(model_type=model_type))
        assert config.model_type == model_type

    @pytest.mark.parametrize("model_type", ["gpt2", "falcon", "QWEN2", "", "qwen"])
    def test_unsupported_model_type_rejected(self, model_type):
        with pytest.raises(ValueError, match="Unsupported model type"):
            ModelConfigLoader.from_dict("x/y", make_payload(model_type=model_type))

    def test_unsupported_model_type_message_names_the_type(self):
        with pytest.raises(ValueError) as exc:
            ModelConfigLoader.from_dict("x/y", make_payload(model_type="falcon"))
        assert "falcon" in str(exc.value)

    @pytest.mark.parametrize("key", REQUIRED_PAYLOAD_KEYS)
    def test_missing_required_key_raises_key_error(self, key):
        with pytest.raises(KeyError, match=key):
            ModelConfigLoader.from_dict("x/y", without(make_payload(), key))

    @pytest.mark.parametrize("value", [0, -1, 1.0, 14.5, "14", None, True])
    def test_invalid_attention_heads_rejected(self, value):
        with pytest.raises(ValueError, match="Invalid attention heads"):
            ModelConfigLoader.from_dict("x/y", make_payload(num_attention_heads=value))

    def test_attention_heads_are_validated_before_kv_heads_default(self):
        payload = without(make_payload(), "num_key_value_heads")
        payload["num_attention_heads"] = 0
        with pytest.raises(ValueError, match="Invalid attention heads"):
            ModelConfigLoader.from_dict("x/y", payload)

    def test_kv_heads_default_to_attention_heads(self):
        config = ModelConfigLoader.from_dict(
            "x/y", without(make_payload(), "num_key_value_heads")
        )
        assert config.num_key_value_heads == config.num_attention_heads
        assert config.is_mha is True

    def test_explicit_kv_heads_are_honoured(self):
        config = ModelConfigLoader.from_dict("x/y", make_payload(num_key_value_heads=7))
        assert config.num_key_value_heads == 7
        assert config.gqa_group_size == 2

    def test_explicit_head_dim_is_used_verbatim(self):
        config = ModelConfigLoader.from_dict("x/y", make_payload(head_dim=128))
        assert config.head_dim == 128

    def test_head_dim_is_derived_when_absent(self):
        config = ModelConfigLoader.from_dict("x/y", without(make_payload(), "head_dim"))
        assert config.head_dim == 896 // 14 == 64

    def test_head_dim_is_derived_when_explicitly_null(self):
        config = ModelConfigLoader.from_dict("x/y", make_payload(head_dim=None))
        assert config.head_dim == 64

    def test_indivisible_hidden_size_cannot_derive_head_dim(self):
        payload = without(make_payload(), "head_dim")
        payload["hidden_size"] = 900
        with pytest.raises(ValueError, match="Cannot derive head dimension"):
            ModelConfigLoader.from_dict("x/y", payload)

    def test_explicit_head_dim_bypasses_the_divisibility_requirement(self):
        config = ModelConfigLoader.from_dict(
            "x/y", make_payload(hidden_size=900, head_dim=64)
        )
        assert config.hidden_size == 900
        assert config.head_dim == 64

    def test_rope_theta_defaults_to_none(self):
        config = ModelConfigLoader.from_dict(
            "x/y", without(make_payload(), "rope_theta")
        )
        assert config.rope_theta is None

    def test_rope_theta_is_passed_through(self):
        config = ModelConfigLoader.from_dict("x/y", make_payload(rope_theta=10000.0))
        assert config.rope_theta == 10000.0

    def test_tie_word_embeddings_is_passed_through(self):
        config = ModelConfigLoader.from_dict(
            "x/y", make_payload(tie_word_embeddings=False)
        )
        assert config.tie_word_embeddings is False

    def test_extra_payload_keys_are_ignored(self):
        config = ModelConfigLoader.from_dict(
            "x/y",
            make_payload(torch_dtype="bfloat16", architectures=["Qwen2ForCausalLM"]),
        )
        assert config == make_config(model_id="x/y")

    def test_model_config_validation_still_applies(self):
        with pytest.raises(ValueError, match="KV heads cannot exceed attention heads"):
            ModelConfigLoader.from_dict(
                "x/y", make_payload(num_attention_heads=2, num_key_value_heads=4)
            )

    def test_blank_model_id_is_rejected_by_the_dataclass(self):
        with pytest.raises(ValueError, match="Model ID cannot be empty"):
            ModelConfigLoader.from_dict("", make_payload())

    def test_returns_a_frozen_model_config(self):
        config = ModelConfigLoader.from_dict("x/y", make_payload())
        assert isinstance(config, ModelConfig)
        with pytest.raises(FrozenInstanceError):
            config.vocab_size = 1


# ---------------------------------------------------------------------------
# ModelConfigLoader.load
# ---------------------------------------------------------------------------


class TestLoad:

    @staticmethod
    def write_payload(tmp_path, payload, encoding="utf-8"):
        path = tmp_path / "config.json"
        path.write_text(json.dumps(payload), encoding=encoding)
        return str(path)

    def test_downloads_the_config_and_parses_it(self, tmp_path):
        path = self.write_payload(tmp_path, BASE_PAYLOAD)
        with patch.object(mod, "hf_hub_download", return_value=path) as mock_download:
            config = ModelConfigLoader.load("Qwen/Qwen2.5-0.5B")

        mock_download.assert_called_once_with(
            repo_id="Qwen/Qwen2.5-0.5B",
            filename="config.json",
            revision=None,
            local_files_only=False,
        )
        assert config == make_config()

    def test_a_revision_pins_the_download(self, tmp_path):
        path = self.write_payload(tmp_path, BASE_PAYLOAD)
        with patch.object(
            mod, "hf_hub_download", return_value=path
        ) as mock_download:
            ModelConfigLoader.load("Qwen/Qwen2.5-0.5B", revision="abc1234")

        mock_download.assert_called_once_with(
            repo_id="Qwen/Qwen2.5-0.5B",
            filename="config.json",
            revision="abc1234",
            local_files_only=False,
        )

    def test_model_id_is_threaded_through_to_the_result(self, tmp_path):
        path = self.write_payload(tmp_path, BASE_PAYLOAD)
        with patch.object(mod, "hf_hub_download", return_value=path):
            config = ModelConfigLoader.load("my-org/my-model")
        assert config.model_id == "my-org/my-model"

    def test_reads_utf8_content(self, tmp_path):
        payload = make_payload(_comment="café — naïve ✓")
        path = self.write_payload(tmp_path, payload)
        with patch.object(mod, "hf_hub_download", return_value=path):
            config = ModelConfigLoader.load("x/y")
        assert config.model_type == "qwen2"

    def test_derives_head_dim_from_a_downloaded_config(self, tmp_path):
        path = self.write_payload(tmp_path, without(BASE_PAYLOAD, "head_dim"))
        with patch.object(mod, "hf_hub_download", return_value=path):
            config = ModelConfigLoader.load("x/y")
        assert config.head_dim == 64

    def test_download_errors_propagate(self):
        with patch.object(mod, "hf_hub_download", side_effect=OSError("404 not found")):
            with pytest.raises(OSError, match="404 not found"):
                ModelConfigLoader.load("missing/model")

    def test_malformed_json_propagates(self, tmp_path):
        path = tmp_path / "config.json"
        path.write_text("{not json", encoding="utf-8")
        with patch.object(mod, "hf_hub_download", return_value=str(path)):
            with pytest.raises(json.JSONDecodeError):
                ModelConfigLoader.load("x/y")

    def test_missing_file_propagates(self, tmp_path):
        with patch.object(
            mod, "hf_hub_download", return_value=str(tmp_path / "absent.json")
        ):
            with pytest.raises(FileNotFoundError):
                ModelConfigLoader.load("x/y")

    def test_unsupported_model_type_propagates(self, tmp_path):
        path = self.write_payload(tmp_path, make_payload(model_type="falcon"))
        with patch.object(mod, "hf_hub_download", return_value=path):
            with pytest.raises(ValueError, match="Unsupported model type"):
                ModelConfigLoader.load("x/y")

    def test_validation_errors_propagate(self, tmp_path):
        path = self.write_payload(
            tmp_path, make_payload(num_attention_heads=2, num_key_value_heads=4)
        )
        with patch.object(mod, "hf_hub_download", return_value=path):
            with pytest.raises(ValueError, match="KV heads cannot exceed"):
                ModelConfigLoader.load("x/y")

    def test_missing_key_propagates(self, tmp_path):
        path = self.write_payload(tmp_path, without(BASE_PAYLOAD, "vocab_size"))
        with patch.object(mod, "hf_hub_download", return_value=path):
            with pytest.raises(KeyError, match="vocab_size"):
                ModelConfigLoader.load("x/y")

    def test_json_numbers_become_the_expected_types(self, tmp_path):
        path = self.write_payload(tmp_path, BASE_PAYLOAD)
        with patch.object(mod, "hf_hub_download", return_value=path):
            config = ModelConfigLoader.load("x/y")
        assert type(config.hidden_size) is int
        assert type(config.rope_theta) is float
        assert type(config.tie_word_embeddings) is bool


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------


class TestEndToEnd:

    def test_qwen2_half_billion(self, tmp_path):
        path = tmp_path / "config.json"
        path.write_text(json.dumps(BASE_PAYLOAD), encoding="utf-8")
        with patch.object(mod, "hf_hub_download", return_value=str(path)):
            config = ModelConfigLoader.load("Qwen/Qwen2.5-0.5B")

        assert config.model_type == "qwen2"
        assert config.is_gqa is True
        assert config.gqa_group_size == 7
        assert config.head_dim * config.num_attention_heads == config.hidden_size

    def test_llama_style_mha_payload(self):
        payload = {
            "model_type": "llama",
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "intermediate_size": 11008,
            "vocab_size": 32000,
            "max_position_embeddings": 2048,
            "tie_word_embeddings": False,
        }
        config = ModelConfigLoader.from_dict("meta-llama/Llama-2-7b-hf", payload)
        assert config.is_mha is True
        assert config.head_dim == 128
        assert config.rope_theta is None
        assert config.gqa_group_size == 1

    def test_mistral_style_gqa_payload(self):
        payload = {
            "model_type": "mistral",
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 14336,
            "vocab_size": 32000,
            "max_position_embeddings": 32768,
            "rope_theta": 10000.0,
            "tie_word_embeddings": False,
        }
        config = ModelConfigLoader.from_dict("mistralai/Mistral-7B-v0.1", payload)
        assert config.is_gqa is True
        assert config.gqa_group_size == 4
        assert config.head_dim == 128

    def test_mqa_payload(self):
        config = ModelConfigLoader.from_dict(
            "x/y", make_payload(num_attention_heads=14, num_key_value_heads=1)
        )
        assert config.is_mqa is True
        assert config.gqa_group_size == 14
