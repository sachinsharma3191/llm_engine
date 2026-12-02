"""Shared fixtures for the evaluation tests.

Every expected value in these tests is computed independently — in the
``math`` module, by hand, or from a closed form — never by calling the
implementation under test and recording what it said. A test that asserts
the implementation agrees with itself detects nothing.
"""

import math

import pytest
import torch

# Devices present on this machine. CUDA is included when it exists and is
# simply absent otherwise; no test claims CUDA coverage that did not run.
DEVICES = [torch.device("cpu")]

if torch.backends.mps.is_available():
    DEVICES.append(torch.device("mps"))

if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))

DEVICE_IDS = [device.type for device in DEVICES]

# Devices with double precision, for the tests that need it.
FLOAT64_DEVICES = [
    device for device in DEVICES if device.type != "mps"
]

FLOAT64_DEVICE_IDS = [device.type for device in FLOAT64_DEVICES]


@pytest.fixture
def pair():
    """Two unrelated logits tensors, seeded."""

    generator = torch.Generator().manual_seed(11)

    return (
        torch.randn(3, 7, 128, generator=generator),
        torch.randn(3, 7, 128, generator=generator),
    )


@pytest.fixture
def close_pair():
    """A reference and a slightly perturbed candidate.

    The realistic case: a quantized model's logits are close to the
    reference's, so the metrics are small and the ranking mostly survives.
    """

    generator = torch.Generator().manual_seed(12)

    reference = torch.randn(2, 9, 256, generator=generator) * 4

    candidate = reference + torch.randn(
        2, 9, 256, generator=generator
    ) * 0.02

    return reference, candidate


def kl_from_probabilities(first, second) -> float:
    """KL(first || second) in nats, by hand.

    The convention ``0 * log(0 / q) = 0`` is applied explicitly, which is
    the standard definition and what the implementation's log-space form
    produces.
    """

    total = 0.0

    for p, q in zip(first, second):

        if p == 0.0:
            continue

        total += p * math.log(p / q)

    return total


def jensen_shannon_from_probabilities(first, second) -> float:
    """JSD(first, second) in nats, by hand."""

    midpoint = [(p + q) / 2 for p, q in zip(first, second)]

    return 0.5 * kl_from_probabilities(
        first, midpoint
    ) + 0.5 * kl_from_probabilities(second, midpoint)


def logits_for(probabilities):
    """Logits whose softmax is exactly the given distribution."""

    return torch.tensor([[math.log(p) for p in probabilities]])
