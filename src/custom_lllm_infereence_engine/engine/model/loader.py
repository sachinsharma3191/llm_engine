from dataclasses import dataclass

import torch

from custom_lllm_infereence_engine.engine.model.config import (
    ModelConfig,
)
from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionType,
)


@dataclass(frozen=True)
class LoadedModel:
    model: torch.nn.Module
    config: ModelConfig

    device: torch.device
    precision: PrecisionType

    parameter_count: int
    weight_memory_bytes: int
    loading_time_seconds: float


class ModelLoader:

    @staticmethod
    def load(
        model_id: str,
        device: torch.device,
        precision: PrecisionType,
    ) -> LoadedModel:
        raise NotImplementedError

    @staticmethod
    def count_parameters(
        model: torch.nn.Module,
    ) -> int:
        raise NotImplementedError

    @staticmethod
    def calculate_weight_memory(
        model: torch.nn.Module,
    ) -> int:
        raise NotImplementedError

    @staticmethod
    def prepare_for_inference(
        model: torch.nn.Module,
    ) -> None:
        raise NotImplementedError

    @staticmethod
    def validate_model_placement(
        model: torch.nn.Module,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        raise NotImplementedError
