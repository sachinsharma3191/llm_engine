"""Request bodies, validated before any tensor is allocated.

Validation here is the first line of the resource limits: a shape that
exceeds the element budget is refused by Pydantic before a handler runs, so
an absurd request costs a parse rather than a gigabyte.
"""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from custom_lllm_infereence_engine.learning_lab import limits

DistributionName = Literal["normal", "uniform", "heavy_tailed", "linear"]

GranularityName = Literal["per_tensor", "per_channel", "per_group"]

ScaleDtypeName = Literal["float32", "float16", "bfloat16"]


class TensorRequest(BaseModel):
    """A generated tensor, described reproducibly."""

    shape: list[int] = Field(
        default=[8, 32],
        min_length=1,
        max_length=limits.MAX_TENSOR_DIMENSIONS,
    )

    distribution: DistributionName = "normal"

    seed: int = Field(default=42, ge=0, le=2**31 - 1)

    scale: float = Field(default=1.0, gt=0.0, le=1e6)

    device: str | None = None

    @field_validator("shape")
    @classmethod
    def _within_budget(cls, value):

        limits.validate_shape(value)

        return value


class ExplicitTensorRequest(BaseModel):
    """A tensor the learner typed out."""

    values: list[float] = Field(min_length=1, max_length=limits.MAX_DETAIL_ELEMENTS)

    shape: list[int] | None = None

    device: str | None = None


class GranularityRequest(BaseModel):
    """A granularity configuration."""

    granularity: GranularityName = "per_tensor"

    group_size: int = Field(
        default=128, ge=limits.MIN_GROUP_SIZE, le=limits.MAX_GROUP_SIZE
    )

    channel_axis: int = Field(default=0, ge=-4, le=3)

    scale_dtype: ScaleDtypeName = "float32"


class QuantizeRequest(BaseModel):
    """Quantize a tensor and report what happened."""

    precision: str

    tensor: TensorRequest | None = None

    values: list[float] | None = Field(
        default=None, max_length=limits.MAX_DETAIL_ELEMENTS
    )

    granularity: GranularityRequest | None = None


class EncodeRequest(BaseModel):
    """Encode one value into a format."""

    value: float


class DecodeRequest(BaseModel):
    """Decode one bit pattern."""

    code: int = Field(ge=0, le=2**64 - 1)


class CompareFormatsRequest(BaseModel):
    precisions: list[str] = Field(min_length=1, max_length=10)

    device: str | None = None


class ErrorPairRequest(BaseModel):
    """Two tensors, compared directly."""

    original: list[float] = Field(
        min_length=1, max_length=limits.MAX_DETAIL_ELEMENTS
    )

    reconstructed: list[float] = Field(
        min_length=1, max_length=limits.MAX_DETAIL_ELEMENTS
    )


class OutlierRequest(BaseModel):
    """An outlier workload."""

    shape: list[int] = Field(default=[64, 128], min_length=1, max_length=4)

    precision: str = "int4"

    distribution: Literal["normal", "uniform", "heavy_tailed"] = "normal"

    magnitude_multiplier: float = Field(default=10.0, gt=0.0, le=1e6)

    outlier_percentage: float = Field(default=1.0, ge=0.0, le=100.0)

    placement: Literal["random", "channel", "clustered"] = "random"

    seed: int = Field(default=42, ge=0, le=2**31 - 1)

    granularity: GranularityRequest | None = None

    device: str | None = None

    @field_validator("shape")
    @classmethod
    def _within_budget(cls, value):

        limits.validate_shape(value)

        return value


class MagnitudeSweepRequest(OutlierRequest):
    multipliers: list[float] = Field(
        default=[1.0, 2.0, 5.0, 10.0, 50.0, 100.0],
        min_length=1,
        max_length=12,
    )


class MemoryEstimateRequest(BaseModel):
    """A theoretical footprint. Allocates nothing, so it is not shape-bound."""

    parameter_count: int = Field(ge=0, le=10**13)

    precisions: list[str] | None = None


class PerformanceRequest(BaseModel):
    precision: str = "int8"

    tensor: TensorRequest | None = None

    granularity: GranularityRequest | None = None

    warmup_iterations: int = Field(
        default=3, ge=0, le=limits.MAX_BENCHMARK_WARMUP_ITERATIONS
    )

    iterations: int = Field(
        default=10, ge=1, le=limits.MAX_BENCHMARK_ITERATIONS
    )

    seed: int = Field(default=42, ge=0)


class PercentileRequest(BaseModel):
    samples: list[float] = Field(
        min_length=1, max_length=limits.MAX_BENCHMARK_ITERATIONS
    )


class ModelConfigRequest(BaseModel):
    """A model config supplied as data, so nothing is downloaded."""

    model_id: str = "Qwen/Qwen2.5-0.5B"

    config: dict


class PracticeRequest(BaseModel):
    module: str | None = None

    lesson: str | None = None

    count: int = Field(
        default=5, ge=1, le=limits.MAX_QUESTIONS_PER_REQUEST
    )

    seed: int = Field(default=0, ge=0)


class AnswerRequest(BaseModel):
    question_id: str = Field(min_length=1, max_length=256)

    answer: str = Field(max_length=limits.MAX_ANSWER_LENGTH)

    # Whether to keep this attempt in the history.
    record: bool = True


class ProgressRequest(BaseModel):
    module: str

    lesson: str

    furthest_step: int = Field(default=0, ge=0, le=1000)

    seconds: float = Field(default=0.0, ge=0.0, le=86_400.0)


class StatusRequest(BaseModel):
    module: str

    lesson: str

    status: Literal["not_started", "in_progress", "completed"]


class BookmarkRequest(BaseModel):
    target_kind: Literal[
        "lesson", "derivation", "question", "format", "reference"
    ]

    target: str = Field(min_length=1, max_length=256)

    label: str | None = Field(default=None, max_length=256)

    note: str | None = Field(default=None, max_length=limits.MAX_NOTE_LENGTH)


class NoteRequest(BaseModel):
    body: str = Field(min_length=1, max_length=limits.MAX_NOTE_LENGTH)

    lesson: str | None = None
