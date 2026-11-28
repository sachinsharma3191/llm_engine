"""Building the tensors a demonstration quantizes.

Every tensor a lesson works on is built from an explicit seed, so the same
request always produces the same weights and a reported error is
reproducible. Where the engine already builds a workload — the outlier module
does, through ``build_workload`` — that is used instead of anything here.

Two kinds of input:

* **Explicit** — the user typed the numbers. Used by the small demonstrations
  where seeing every value matters.
* **Generated** — a shape, a distribution and a seed. Used where the point is
  the aggregate behaviour over a realistic number of weights.

Device placement is explicit and never silent: a request names its device,
and if that device cannot hold the dtype the engine's capability check says
so rather than the tensor quietly appearing on the CPU.
"""

from dataclasses import dataclass
from enum import Enum

import torch

from custom_lllm_infereence_engine.engine.model.device import (
    DeviceManager,
    DeviceType,
)
from custom_lllm_infereence_engine.learning_lab import limits

DEFAULT_SEED = 42


class Distribution(str, Enum):
    """How generated weights are drawn.

    The same three the engine's outlier workloads use, so a lesson and a
    benchmark can be compared.
    """

    NORMAL = "normal"
    UNIFORM = "uniform"
    HEAVY_TAILED = "heavy_tailed"

    # Not a distribution: evenly spaced values, for a demonstration where the
    # reader should be able to predict every code by hand.
    LINEAR = "linear"


# Student's t with three degrees of freedom, matching the engine's own
# heavy-tailed workload so the two agree.
STUDENT_T_DEGREES_OF_FREEDOM = 3


@dataclass(frozen=True)
class TensorSpec:
    """A reproducible description of one input tensor."""

    shape: tuple[int, ...]
    distribution: Distribution = Distribution.NORMAL
    seed: int = DEFAULT_SEED
    scale: float = 1.0
    device: str = "cpu"
    dtype: torch.dtype = torch.float32

    @property
    def label(self) -> str:
        return (
            f"{'x'.join(str(size) for size in self.shape)}"
            f"/{self.distribution.value}/seed{self.seed}"
        )

    def as_dict(self) -> dict:
        return {
            "shape": list(self.shape),
            "distribution": self.distribution.value,
            "seed": self.seed,
            "scale": self.scale,
            "device": self.device,
            "dtype": str(self.dtype),
            "label": self.label,
        }


def resolve_device(name: str | None) -> torch.device:
    """Turn a device name into a device, refusing one that is not there.

    A request for MPS on a machine without it is an error, not a silent
    fallback to the CPU: a latency number from the wrong device would be
    worse than no number.
    """

    if name is None or name == "auto":
        return DeviceManager.detect_device()

    device = torch.device(name)

    try:
        device_type = DeviceType(device.type)

    except ValueError:
        raise ValueError(
            f"Unknown device {name!r}; this engine knows "
            f"{', '.join(member.value for member in DeviceType)}"
        ) from None

    if not DeviceManager.is_available(device_type):
        raise ValueError(
            f"{device.type} is not available on this machine. Available: "
            f"{', '.join(member.value for member in DeviceType if DeviceManager.is_available(member))}. "
            f"Nothing falls back silently, because a measurement from a "
            f"different device than the one requested would be misleading."
        )

    return device


def build(spec: TensorSpec) -> torch.Tensor:
    """Create the tensor a spec describes.

    Built on the CPU from a seeded generator and then moved, so the values do
    not depend on which backend the demonstration runs on. The engine's
    outlier workloads do the same, for the same reason.
    """

    budget = limits.validate_shape(spec.shape)

    generator = torch.Generator().manual_seed(spec.seed)

    weights = _draw(spec.distribution, spec.shape, generator, budget.elements)

    if spec.scale != 1.0:
        weights = weights * spec.scale

    device = resolve_device(spec.device)

    return weights.to(device=device, dtype=spec.dtype)


def _draw(
    distribution: Distribution,
    shape: tuple[int, ...],
    generator: torch.Generator,
    elements: int,
) -> torch.Tensor:

    if distribution is Distribution.NORMAL:
        return torch.randn(shape, generator=generator)

    if distribution is Distribution.UNIFORM:
        # Centred on zero, so a symmetric format is not handed a free offset.
        return torch.rand(shape, generator=generator) * 2 - 1

    if distribution is Distribution.LINEAR:
        return torch.linspace(-1.0, 1.0, elements).reshape(shape)

    normal = torch.randn(shape, generator=generator)

    chi_square = sum(
        torch.randn(shape, generator=generator).square()
        for _ in range(STUDENT_T_DEGREES_OF_FREEDOM)
    )

    return normal / (chi_square / STUDENT_T_DEGREES_OF_FREEDOM).sqrt()


def from_values(
    values,
    shape=None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a tensor from explicit numbers."""

    flat = list(values)

    if not flat:
        raise ValueError("At least one value is needed")

    limits.validate_shape((len(flat),))

    tensor = torch.tensor(flat, dtype=dtype)

    if shape is not None:

        budget = limits.validate_shape(shape)

        if budget.elements != tensor.numel():
            raise ValueError(
                f"{tensor.numel()} values cannot be reshaped to "
                f"{tuple(shape)}, which needs {budget.elements}"
            )

        tensor = tensor.reshape(tuple(shape))

    return tensor.to(resolve_device(device))


def statistics(tensor: torch.Tensor) -> dict:
    """The summary a lesson shows above every demonstration.

    Absolute maximum is listed first because it is the one that decides a
    symmetric scale, and the percentiles are there to show when it is an
    outlier rather than typical.
    """

    from custom_lllm_infereence_engine.learning_lab.adapters import numbers

    flat = tensor.detach().float().reshape(-1)

    quantiles = torch.tensor([0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0])

    values = torch.quantile(flat, quantiles.to(flat.device))

    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "elements": tensor.numel(),
        "absolute_maximum": numbers.number(flat.abs().max()).as_dict(),
        "minimum": numbers.number(flat.min()).as_dict(),
        "maximum": numbers.number(flat.max()).as_dict(),
        "mean": numbers.number(flat.mean()).as_dict(),
        "standard_deviation": numbers.number(
            flat.std() if flat.numel() > 1 else torch.zeros(())
        ).as_dict(),
        "zero_count": int((flat == 0).sum().item()),
        "percentiles": {
            f"p{int(rank * 100)}": numbers.number(value).as_dict()
            for rank, value in zip(quantiles.tolist(), values.tolist())
        },
    }
