"""Input bounds, so a lesson cannot ask the machine for something absurd.

This is a local educational application, but the endpoints take tensor
shapes, element counts and iteration counts from a browser, and a typo in a
text field should not allocate forty gigabytes or pin a core for ten minutes.

Two separable concerns, kept apart:

* **Allocation limits** cap what may actually be materialized. A request that
  exceeds one is refused.
* **Theoretical limits** do not exist. A memory *calculation* for a
  70-billion-parameter model is arithmetic on an integer and allocates
  nothing, so parameter counts for estimation are bounded only by what fits
  in a Python int. The distinction matters: refusing to *calculate* a large
  model's footprint would make the memory module useless, while refusing to
  *allocate* it is what keeps the machine responsive.

Every limit is a module constant rather than a literal buried in a handler,
so the API can report them and the frontend can validate before submitting.
"""

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Tensors that get allocated
# ---------------------------------------------------------------------------

# A 1024x1024 float32 tensor is 4 MiB and quantizes in milliseconds, which is
# the scale the engine's own benchmarks use. Four million elements allows
# 2048x2048 while keeping a single request well under 100 MiB once the
# grouped copy and the temporaries are counted.
MAX_TENSOR_ELEMENTS = 4_194_304

# Guards against a shape like [1, 1, 1, ..., 1] with thousands of axes, which
# is cheap in elements and expensive in bookkeeping.
MAX_TENSOR_DIMENSIONS = 4

# Per axis, so no single dimension can be pathological on its own.
MAX_DIMENSION_SIZE = 8_192

# Demonstrations that return per-element detail (every weight, its code and
# its error) are bounded far lower, because the *response* is the cost: 4,096
# elements of JSON detail is already a few hundred kilobytes.
MAX_DETAIL_ELEMENTS = 4_096

# ---------------------------------------------------------------------------
# Work that takes time
# ---------------------------------------------------------------------------

MAX_BENCHMARK_ITERATIONS = 200
MAX_BENCHMARK_WARMUP_ITERATIONS = 50

# How many resource-intensive operations may run at once. The engine's
# kernels release the GIL unevenly and MPS has one command queue, so letting
# several large benchmarks interleave produces timings that measure
# contention rather than the kernel.
MAX_CONCURRENT_HEAVY_OPERATIONS = 1

# A single request's wall-clock budget for engine work, enforced by the
# service layer rather than by the event loop.
HEAVY_OPERATION_TIMEOUT_SECONDS = 120.0

# ---------------------------------------------------------------------------
# Group sizes and axes
# ---------------------------------------------------------------------------

MIN_GROUP_SIZE = 1
MAX_GROUP_SIZE = 4_096

# ---------------------------------------------------------------------------
# Practice and progress
# ---------------------------------------------------------------------------

MAX_QUESTIONS_PER_REQUEST = 50
MAX_ANSWER_LENGTH = 512
MAX_NOTE_LENGTH = 4_096


class LimitExceeded(ValueError):
    """A request asked for more than the configured bound.

    A ValueError subclass so the API layer can map it to 422 without the
    adapters needing to know an HTTP status exists.
    """

    def __init__(self, what: str, requested, limit):

        self.what = what
        self.requested = requested
        self.limit = limit

        super().__init__(
            f"{what} is {requested}, above the configured limit of {limit}. "
            "This bound exists so a single request cannot exhaust the "
            "machine; it is listed by GET /api/v1/learning/limits."
        )


@dataclass(frozen=True)
class ShapeBudget:
    """The outcome of checking one requested shape."""

    shape: tuple[int, ...]
    elements: int
    bytes_at_float32: int

    @property
    def summary(self) -> str:
        return (
            f"{'x'.join(str(size) for size in self.shape)} = "
            f"{self.elements:,} elements, "
            f"{self.bytes_at_float32:,} bytes as float32"
        )


def validate_shape(
    shape,
    max_elements: int = MAX_TENSOR_ELEMENTS,
) -> ShapeBudget:
    """Check a requested tensor shape against the allocation limits.

    Raises LimitExceeded, or ValueError for a shape that is not a shape at
    all. Returns what the shape would cost, so a caller can report it.
    """

    shape = tuple(shape)

    if not shape:
        raise ValueError("A shape needs at least one dimension")

    if len(shape) > MAX_TENSOR_DIMENSIONS:
        raise LimitExceeded(
            "number of dimensions", len(shape), MAX_TENSOR_DIMENSIONS
        )

    for size in shape:

        if not isinstance(size, int) or isinstance(size, bool):
            raise ValueError(
                f"Dimension {size!r} is not an integer"
            )

        if size < 1:
            raise ValueError(
                f"Dimension {size} must be at least 1"
            )

        if size > MAX_DIMENSION_SIZE:
            raise LimitExceeded("dimension size", size, MAX_DIMENSION_SIZE)

    elements = 1

    for size in shape:
        elements *= size

    if elements > max_elements:
        raise LimitExceeded("element count", elements, max_elements)

    return ShapeBudget(
        shape=shape,
        elements=elements,
        bytes_at_float32=elements * 4,
    )


def validate_detail_request(elements: int) -> None:
    """Check a request that would return per-element detail."""

    if elements > MAX_DETAIL_ELEMENTS:
        raise LimitExceeded(
            "element count for a per-element response",
            elements,
            MAX_DETAIL_ELEMENTS,
        )


def validate_iterations(
    iterations: int,
    warmup_iterations: int = 0,
) -> None:
    """Check a benchmark's iteration counts."""

    if iterations < 1:
        raise ValueError("iterations must be at least 1")

    if warmup_iterations < 0:
        raise ValueError("warmup_iterations cannot be negative")

    if iterations > MAX_BENCHMARK_ITERATIONS:
        raise LimitExceeded(
            "iterations", iterations, MAX_BENCHMARK_ITERATIONS
        )

    if warmup_iterations > MAX_BENCHMARK_WARMUP_ITERATIONS:
        raise LimitExceeded(
            "warmup_iterations",
            warmup_iterations,
            MAX_BENCHMARK_WARMUP_ITERATIONS,
        )


def validate_group_size(group_size: int) -> None:

    if not isinstance(group_size, int) or isinstance(group_size, bool):
        raise ValueError(f"group_size {group_size!r} is not an integer")

    if not MIN_GROUP_SIZE <= group_size <= MAX_GROUP_SIZE:
        raise LimitExceeded("group_size", group_size, MAX_GROUP_SIZE)


def as_dict() -> dict:
    """Every limit, for the API to publish and the frontend to validate on."""

    return {
        "max_tensor_elements": MAX_TENSOR_ELEMENTS,
        "max_tensor_dimensions": MAX_TENSOR_DIMENSIONS,
        "max_dimension_size": MAX_DIMENSION_SIZE,
        "max_detail_elements": MAX_DETAIL_ELEMENTS,
        "max_benchmark_iterations": MAX_BENCHMARK_ITERATIONS,
        "max_benchmark_warmup_iterations": MAX_BENCHMARK_WARMUP_ITERATIONS,
        "max_concurrent_heavy_operations": MAX_CONCURRENT_HEAVY_OPERATIONS,
        "heavy_operation_timeout_seconds": HEAVY_OPERATION_TIMEOUT_SECONDS,
        "min_group_size": MIN_GROUP_SIZE,
        "max_group_size": MAX_GROUP_SIZE,
        "max_questions_per_request": MAX_QUESTIONS_PER_REQUEST,
        "max_answer_length": MAX_ANSWER_LENGTH,
        "note": (
            "These bound what is allocated or executed. Theoretical memory "
            "calculations are arithmetic on integers and allocate nothing, "
            "so parameter counts for estimation are not bounded here."
        ),
    }
