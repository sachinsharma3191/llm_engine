
from time import perf_counter

import torch

from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionType,
    PrecisionManager,
)


PARAMETER_COUNT = 494_032_768


def main():

    devices = [
        torch.device("cpu"),
        torch.device("mps"),
        torch.device("cuda"),
    ]

    print("PyTorch:", torch.__version__)

    print("\n--- Precision Support ---\n")

    print(
        f"{'Precision':<20}"
        f"{'Bits':>6}"
        f"{'CPU':>8}"
        f"{'MPS':>8}"
        f"{'CUDA':>8}"
        f"{'Memory MiB':>15}"
    )

    print("-" * 65)

    start = perf_counter()

    for precision in PrecisionType:

        results = [
            PrecisionManager.is_supported(
                device,
                precision,
            )
            for device in devices
        ]

        memory = PrecisionManager.estimate_weight_memory(
            PARAMETER_COUNT,
            precision,
        )

        print(
            f"{precision.value:<20}"
            f"{precision.bits:>6}"
            f"{'YES' if results[0] else 'NO':>8}"
            f"{'YES' if results[1] else 'NO':>8}"
            f"{'YES' if results[2] else 'NO':>8}"
            f"{memory / 1024**2:>15.2f}"
        )

    print(
        f"\nDetection time: "
        f"{perf_counter() - start:.6f} seconds"
    )

    print("\n--- Cache Performance ---")

    start = perf_counter()

    for precision in PrecisionType:

        for device in devices:

            PrecisionManager.is_supported(
                device,
                precision,
            )

    print(
        f"Cached detection time: "
        f"{perf_counter() - start:.6f} seconds"
    )

    print("\n--- Supported MPS Precisions ---")

    for precision in PrecisionManager.get_supported_precisions(
        torch.device("mps")
    ):

        print(precision.value)


if __name__ == "__main__":
    main()
