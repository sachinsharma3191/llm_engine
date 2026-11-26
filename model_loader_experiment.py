
import torch

from custom_lllm_infereence_engine.engine.model.loader import (
    ModelLoader,
)

from custom_lllm_infereence_engine.engine.model.device import (
    DeviceManager,
)

from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionType,
)


def main():

    device = DeviceManager.detect_device()

    loaded_model = ModelLoader.load(
        model_id="Qwen/Qwen2.5-0.5B",
        device=device,
        precision=PrecisionType.FP16,
    )

    print("\n--- Loaded Model ---")

    print("Model:", loaded_model.config.model_id)
    print("Model type:", loaded_model.config.model_type)
    print("Device:", loaded_model.device)
    print("Precision:", loaded_model.precision.value)

    print(
        f"Parameters: {loaded_model.parameter_count:,}"
    )

    print(
        f"Weight memory: "
        f"{loaded_model.weight_memory_bytes / 1024**2:.2f} MiB"
    )

    print(
        f"Loading time: "
        f"{loaded_model.loading_time_seconds:.2f} seconds"
    )

    print("Layers:", loaded_model.config.num_hidden_layers)
    print("GQA:", loaded_model.config.is_gqa)

    print("Training mode:", loaded_model.model.training)

    print(
        "Gradients enabled:",
        any(
            p.requires_grad
            for p in loaded_model.model.parameters()
        ),
    )

    if device.type == "mps":

        print("\n--- GPU Memory ---")

        print(
            f"Tensor memory: "
            f"{torch.mps.current_allocated_memory() / 1024**2:.2f} MiB"
        )

        print(
            f"Driver memory: "
            f"{torch.mps.driver_allocated_memory() / 1024**2:.2f} MiB"
        )


if __name__ == "__main__":
    main()
