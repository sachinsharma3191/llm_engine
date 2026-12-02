import json
import math
from dataclasses import dataclass

from huggingface_hub import hf_hub_download


# bool is a subclass of int, so `isinstance(True, int)` is True and
# `math.isfinite(True)` is 1.0. A config that says `"rope_theta": true` is
# malformed, not a request for a base of 1.0, so bool is excluded explicitly.
ROPE_THETA_TYPES = (int, float)


def _validate_rope_theta(value) -> None:
    """Accept a finite positive real number, or None for "not configured".

    Everything else raises ValueError, including the cases that used to
    escape as a TypeError from ``math.isfinite`` (a string) or pass silently
    as a number (a bool). One exception type, because a caller validating a
    configuration file should not have to catch two.
    """

    if value is None:
        return

    if isinstance(value, bool) or not isinstance(value, ROPE_THETA_TYPES):
        raise ValueError(
            "RoPE theta must be a finite positive number, not "
            f"{type(value).__name__}"
        )

    if not math.isfinite(value):
        raise ValueError("RoPE theta must be finite and positive")

    if value <= 0:
        raise ValueError("RoPE theta must be finite and positive")


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    model_type: str

    hidden_size: int
    num_hidden_layers: int

    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int

    intermediate_size: int
    vocab_size: int

    max_position_embeddings: int
    rope_theta: float | None

    tie_word_embeddings: bool

    def __post_init__(self) -> None:

        if not self.model_id.strip():
            raise ValueError("Model ID cannot be empty")

        if not self.model_type.strip():
            raise ValueError("Model type cannot be empty")

        dimensions = {
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "intermediate_size": self.intermediate_size,
            "vocab_size": self.vocab_size,
            "max_position_embeddings": self.max_position_embeddings,
        }

        for name, value in dimensions.items():

            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        if self.num_key_value_heads > self.num_attention_heads:
            raise ValueError("KV heads cannot exceed attention heads")

        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("Attention heads must be divisible by KV heads")

        _validate_rope_theta(self.rope_theta)

    @property
    def rope_theta_value(self) -> float:
        """The RoPE base as a number, for a caller that needs one.

        ``rope_theta`` itself is optional because the key is optional in a
        HuggingFace config, and None there means "this config declares no
        base", which is a legitimate state for a loaded config to be in.
        That is not a legitimate state to *compute* with, so the code that
        needs a number asks for it here and gets a ValueError rather than a
        None that fails further away from its cause.
        """

        if self.rope_theta is None:
            raise ValueError(
                f"{self.model_id} declares no rope_theta, so there is no "
                "RoPE base to use"
            )

        return float(self.rope_theta)

    @property
    def has_rope_theta(self) -> bool:
        return self.rope_theta is not None

    @property
    def gqa_group_size(self) -> int:

        return self.num_attention_heads // self.num_key_value_heads

    @property
    def is_mha(self) -> bool:

        return self.num_attention_heads == self.num_key_value_heads

    @property
    def is_gqa(self) -> bool:

        return 1 < self.num_key_value_heads < self.num_attention_heads

    @property
    def is_mqa(self) -> bool:

        return self.num_key_value_heads == 1 and self.num_attention_heads > 1


class ModelConfigLoader:
    SUPPORTED_MODEL_TYPES = frozenset(
        {
            "qwen2",
            "llama",
            "mistral",
        }
    )

    @staticmethod
    def load(
        model_id: str, revision: str | None = None, local_files_only: bool = False
    ) -> ModelConfig:
        """Read a model's configuration, optionally pinned to a revision.

        ``revision`` exists so a benchmark can state which commit of a model
        it measured. Omitting it reads whatever the hub serves as current,
        which is the previous behaviour.
        """

        config_path = hf_hub_download(
            repo_id=model_id,
            filename="config.json",
            revision=revision,
            local_files_only=local_files_only,
        )

        with open(config_path, "r", encoding="utf-8") as file:
            config = json.load(file)

        return ModelConfigLoader.from_dict(
            model_id,
            config,
        )

    @staticmethod
    def from_dict(
        model_id: str,
        config: dict,
    ) -> ModelConfig:

        model_type = config["model_type"]

        if model_type not in ModelConfigLoader.SUPPORTED_MODEL_TYPES:
            raise ValueError(f"Unsupported model type: {model_type}")

        hidden_size = config["hidden_size"]
        attention_heads = config["num_attention_heads"]

        if type(attention_heads) is not int or attention_heads <= 0:
            raise ValueError("Invalid attention heads")

        kv_heads = config.get(
            "num_key_value_heads",
            attention_heads,
        )

        head_dim = config.get("head_dim")

        if head_dim is None:

            if hidden_size % attention_heads != 0:
                raise ValueError("Cannot derive head dimension")

            head_dim = hidden_size // attention_heads

        return ModelConfig(
            model_id=model_id,
            model_type=model_type,
            hidden_size=hidden_size,
            num_hidden_layers=config["num_hidden_layers"],
            num_attention_heads=attention_heads,
            num_key_value_heads=kv_heads,
            head_dim=head_dim,
            intermediate_size=config["intermediate_size"],
            vocab_size=config["vocab_size"],
            max_position_embeddings=config["max_position_embeddings"],
            rope_theta=config.get("rope_theta"),
            tie_word_embeddings=config["tie_word_embeddings"],
        )


if __name__ == "__main__":
    config = ModelConfig(
        model_id="Qwen/Qwen2.5-0.5B",
        model_type="qwen2",
        hidden_size=896,
        num_hidden_layers=24,
        num_attention_heads=14,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=4864,
        vocab_size=151936,
        max_position_embeddings=32768,
        rope_theta=1000000.0,
        tie_word_embeddings=True,
    )

    print("Model:", config.model_id)
    print("Hidden size:", config.hidden_size)
    print("Layers:", config.num_hidden_layers)

    print("\nAttention architecture:")
    print("MHA:", config.is_mha)
    print("GQA:", config.is_gqa)
    print("MQA:", config.is_mqa)
    print("Group size:", config.gqa_group_size)
