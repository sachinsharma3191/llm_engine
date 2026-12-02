"""Fixtures for the Learning Lab's tests.

The database fixture is the important one. Every test that touches progress
gets its own in-memory database, so no test can see another's rows and the
developer's real ``data/learning_lab/learning.db`` is never opened by the
suite — a test run must not be able to corrupt or pollute actual learning
history.
"""

import pytest
import torch

from custom_lllm_infereence_engine.learning_lab.adapters import tensors
from custom_lllm_infereence_engine.learning_lab.config import Settings
from custom_lllm_infereence_engine.learning_lab.database import session


@pytest.fixture
def learning_database():
    """A fresh in-memory database for one test."""

    session.initialize(":memory:")

    yield session

    session.reset()


@pytest.fixture
def settings():
    """Settings pointed at an in-memory database."""

    return Settings(database_path=":memory:")


@pytest.fixture
def client(settings):
    """A TestClient with the application's lifespan run.

    Entering the context manager is what opens the database, so a test that
    forgot to would get a confusing 'not been opened' error instead of a
    clean one.
    """

    from fastapi.testclient import TestClient

    from custom_lllm_infereence_engine.learning_lab.main import create_app

    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture
def prefix(settings):
    return settings.api_prefix


@pytest.fixture
def small_weights():
    """A deterministic tensor small enough for per-element assertions."""

    return tensors.from_values([-1.0, -0.3, 0.0, 0.1, 0.55, 0.9])


@pytest.fixture
def weights():
    """A deterministic tensor with channels, for granularity tests."""

    return tensors.build(tensors.TensorSpec(shape=(8, 32), seed=7))


DEVICES = [torch.device("cpu")]

if torch.backends.mps.is_available():
    DEVICES.append(torch.device("mps"))

if torch.cuda.is_available():
    DEVICES.append(torch.device("cuda"))

DEVICE_IDS = [device.type for device in DEVICES]
