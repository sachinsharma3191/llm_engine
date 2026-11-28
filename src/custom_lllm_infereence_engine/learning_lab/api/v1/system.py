"""Health, limits, and the self-check that backs the module's claims."""

import torch
from fastapi import APIRouter

from custom_lllm_infereence_engine.engine.model.device import (
    DeviceManager,
    DeviceType,
)
from custom_lllm_infereence_engine.learning_lab import __version__, limits
from custom_lllm_infereence_engine.learning_lab.adapters import (
    floating_point,
)
from custom_lllm_infereence_engine.learning_lab.config import get_settings
from custom_lllm_infereence_engine.learning_lab.curriculum import quizzes
from custom_lllm_infereence_engine.learning_lab.curriculum.lessons import (
    REGISTRY,
)
from custom_lllm_infereence_engine.learning_lab.database import session

router = APIRouter(tags=["system"])


@router.get("/health")
def health() -> dict:
    """Whether the application is up, and what it is sitting on."""

    devices = {
        member.value: DeviceManager.is_available(member)
        for member in DeviceType
    }

    return {
        "status": "ok",
        "learning_lab_version": __version__,
        "torch_version": torch.__version__,
        "devices": devices,
        "detected_device": str(DeviceManager.detect_device()),
        "database_schema_version": session.schema_version(),
        "curriculum": {
            "modules": len(REGISTRY.modules()),
            "lessons": len(REGISTRY.all_lessons()),
            "registry_problems": REGISTRY.validate(),
        },
        "question_bank": quizzes.statistics()["question_count"],
        "model_download_allowed": get_settings().allow_model_download,
    }


@router.get("/limits")
def request_limits() -> dict:
    """Every bound a request is checked against.

    Published so the frontend can validate before submitting, and so a
    refusal is never a surprise.
    """

    return limits.as_dict()


@router.get("/settings")
def settings() -> dict:
    """The effective configuration. No secrets exist to redact."""

    return get_settings().as_dict()


@router.get("/verification")
def verification() -> dict:
    """Whether this module's arithmetic agrees with the engine and torch.

    The Learning Lab claims to reuse the engine rather than reimplement it.
    This endpoint is that claim, checked: every derived format layout against
    the source it came from, and every derivation's final value against the
    engine's or torch's own.
    """

    checks = floating_point.verification()

    booleans = [
        value
        for group in checks["layouts"].values()
        for value in group.values()
        if isinstance(value, bool)
    ] + [
        topic["agrees"]
        for precision in checks["derivations"].values()
        for topic in precision.values()
        if "agrees" in topic
    ]

    return {
        **checks,
        "checks_run": len(booleans),
        "all_agree": all(booleans),
    }
