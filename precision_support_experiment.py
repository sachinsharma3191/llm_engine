
import torch

from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionManager,
    PrecisionType,
)


def main():

    devices = [
        torch.device("cpu"),
        torch.device("mps"),
        torch.device("cuda"),
    ]

    print(
        f"{'Precision':<20}"
        f"{'CPU':>10}"
        f"{'MPS':>10}"
        f"{'CUDA':>10}"
    )

    print("-" * 50)

    for precision in PrecisionType:

        results = []

        for device in devices:

            supported = PrecisionManager.is_supported(
                device,
                precision,
            )

            results.append(
                "YES" if supported else "NO"
            )

        print(
            f"{precision.value:<20}"
            f"{results[0]:>10}"
            f"{results[1]:>10}"
            f"{results[2]:>10}"
        )


if __name__ == "__main__":
    main()
