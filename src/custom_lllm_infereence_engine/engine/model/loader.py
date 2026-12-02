from dataclasses import dataclass
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM

from custom_lllm_infereence_engine.engine.model.config import (
    ModelConfig,
    ModelConfigLoader,
)
from custom_lllm_infereence_engine.engine.model.device import (
    DeviceManager,
    DeviceType,
)
from custom_lllm_infereence_engine.engine.quantization.manager import (
    ModuleReport,
    QuantizationManager,
)

from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionType,
    PrecisionManager,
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

    # Present only when a quantization policy was supplied. Read its
    # stores_compressed_weights flag before describing the model as
    # compressed: the write-back path simulates accuracy and saves no memory.
    quantization: ModuleReport | None = None


class ModelLoader:

    @staticmethod
    def load(
        model_id: str,
        device: torch.device,
        precision: PrecisionType,
        quantization: QuantizationManager | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> LoadedModel:
        """Load a model at a precision, optionally applying a quantization policy.

        ``quantization`` is independent of ``precision``: the weights are read
        in ``precision``'s dtype, then the policy is applied to the matrices.
        Omitting it leaves the load behaviour exactly as it was.

        ``revision`` pins the model to a commit, branch or tag so a benchmark
        can report what it measured. Omitting it reads whatever the hub
        serves as current.
        """

        start = perf_counter()

        # 1. Validate requested precision.
        precision = PrecisionManager.select_precision(
            device,
            precision,
        )

        dtype = PrecisionManager.get_dtype(precision)

        # 2. Read model configuration.
        config = ModelConfigLoader.load(
            model_id, revision=revision, local_files_only=local_files_only
        )

        # 3. Load model weights.
        # The same revision reads the configuration and the weights, so a
        # pinned run cannot pair one commit's config with another's tensors.
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            local_files_only=local_files_only,
            dtype=dtype,
            device_map={"": str(device)},
            low_cpu_mem_usage=True,
            use_safetensors=True,
            trust_remote_code=False,
        )

        # 4. Prepare model for inference.
        ModelLoader.prepare_for_inference(model)

        # 5. Verify device and precision.
        ModelLoader.validate_model_placement(
            model,
            device,
            dtype,
        )

        # 6. Wait for device operations to finish.
        DeviceManager.synchronize(device)

        # 7. Apply the quantization policy, if one was requested.
        quantization_report = None

        if quantization is not None:

            quantization_report = quantization.quantize_module(
                model,
                write_back=True,
            )

            DeviceManager.synchronize(device)

        # 8. Collect model statistics.
        parameter_count = ModelLoader.count_parameters(model)

        weight_memory = ModelLoader.calculate_weight_memory(model)

        loading_time = perf_counter() - start

        return LoadedModel(
            model=model,
            config=config,
            device=device,
            precision=precision,
            parameter_count=parameter_count,
            weight_memory_bytes=weight_memory,
            loading_time_seconds=loading_time,
            quantization=quantization_report,
        )

    @staticmethod
    def count_parameters(
        model: torch.nn.Module,
    ) -> int:

        return sum(parameter.numel() for parameter in model.parameters())

    @staticmethod
    def calculate_weight_memory(
        model: torch.nn.Module,
    ) -> int:

        return sum(
            parameter.numel() * parameter.element_size()
            for parameter in model.parameters()
        )

    @staticmethod
    def prepare_for_inference(
        model: torch.nn.Module,
    ) -> None:

        model.eval()
        model.requires_grad_(False)

    @staticmethod
    def validate_model_placement(
        model: torch.nn.Module,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:

        expected_index = device.index

        if device.type == DeviceType.CUDA and expected_index is None:
            expected_index = torch.cuda.current_device()

        elif device.type == DeviceType.MPS and expected_index is None:
            expected_index = 0

        for name, parameter in model.named_parameters():

            if parameter.device.type != device.type:
                raise RuntimeError(
                    f"Parameter {name} is on " f"{parameter.device}, expected {device}"
                )

            if expected_index is not None and parameter.device.index != expected_index:
                raise RuntimeError(
                    f"Parameter {name} is on an " f"incorrect device index"
                )

            if parameter.dtype != dtype:
                raise RuntimeError(
                    f"Parameter {name} has precision "
                    f"{parameter.dtype}, expected {dtype}"
                )
