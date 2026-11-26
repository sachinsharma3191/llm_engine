
from custom_lllm_infereence_engine.engine.model.precision import (
    PrecisionManager,
    PrecisionType,
)


PARAMETER_COUNT = 494_032_768


def main():

    print(f"Parameters: {PARAMETER_COUNT:,}")

    print(
        f"\n{'Precision':<20}"
        f"{'Bits':>8}"
        f"{'Memory (MiB)':>18}"
    )

    print("-" * 46)

    for precision in PrecisionType:

        info = PrecisionManager.get_precision_info(
            precision
        )

        memory = PrecisionManager.estimate_weight_memory(
            PARAMETER_COUNT,
            precision,
        )

        print(
            f"{precision.value:<20}"
            f"{info.bits:>8}"
            f"{memory / 1024**2:>18.2f}"
        )


if __name__ == "__main__":
    main()
