"""Reconstruction error between an original tensor and its reconstruction.

Every metric is computed from fundamental tensor operations, with no metric
library and no prebuilt cosine similarity.

Tensors of any shape are treated as one flat vector, so the metrics are global
rather than per-row.

Numerical stability
-------------------
Both vectors are divided by their common peak magnitude before any square,
dot product or norm is taken, and the scale is reapplied afterwards. The ratio
metrics (relative L2, cosine similarity) are invariant to that factor, so they
stay exact; MSE and RMSE are rescaled at the end. This keeps intermediates
near 1 and avoids the overflow that squaring values near the dtype's maximum
would otherwise cause. A result that genuinely exceeds the compute dtype still
comes back as infinity, because that is the honest answer.

float16 and bfloat16 inputs are promoted before any arithmetic. float64 is
preserved where the backend supports it, and MPS (which has no float64)
computes in float32.
"""

from dataclasses import dataclass

import torch

# Dtypes whose squares and sums are too lossy to trust for error analysis.
NARROW_FLOAT_DTYPES = (torch.float16, torch.bfloat16)


@dataclass(frozen=True)
class ErrorMetrics:
    """Measured reconstruction error. All values are plain Python floats."""

    mean_absolute_error: float
    max_absolute_error: float
    mean_squared_error: float
    root_mean_squared_error: float
    relative_l2_error: float
    relative_l2_error_percentage: float

    # None when either vector has zero magnitude, where the angle between them
    # is undefined rather than zero.
    cosine_similarity: float | None

    number_of_elements: int

    @property
    def is_exact(self) -> bool:
        return self.max_absolute_error == 0.0

    @property
    def cosine_similarity_is_defined(self) -> bool:
        return self.cosine_similarity is not None

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @staticmethod
    @torch.no_grad()
    def compute(
        original: torch.Tensor,
        reconstructed: torch.Tensor,
    ) -> "ErrorMetrics":
        """Measure the error between two tensors of identical shape.

        Neither input is modified.
        """

        ErrorMetrics._validate(original, reconstructed)

        compute_dtype = ErrorMetrics._compute_dtype(original, reconstructed)

        # reshape(-1) rather than view(-1): a non-contiguous input needs the
        # copy, and .to() has already made one whenever the dtype changed.
        first = original.to(compute_dtype).reshape(-1)
        second = reconstructed.to(compute_dtype).reshape(-1)

        count = first.numel()

        difference = first - second

        # The common factor that keeps every intermediate near 1. Everything
        # below is computed in the scaled space and rescaled at the end:
        # even mean() sums before dividing, so an unscaled mean of values
        # near the dtype's maximum overflows before it is ever averaged.
        peak = torch.maximum(first.abs().max(), second.abs().max())

        if peak == 0:
            # Both vectors are exactly zero: no error, and no direction.
            return ErrorMetrics(
                mean_absolute_error=0.0,
                max_absolute_error=0.0,
                mean_squared_error=0.0,
                root_mean_squared_error=0.0,
                relative_l2_error=0.0,
                relative_l2_error_percentage=0.0,
                cosine_similarity=None,
                number_of_elements=count,
            )

        scaled_first = first / peak
        scaled_second = second / peak
        scaled_difference = difference / peak

        scaled_absolute = scaled_difference.abs()

        # Each reduction happens on values near 1, then returns to the
        # original units. A result that genuinely exceeds the dtype still
        # becomes infinity, which is the honest answer.
        mean_absolute = scaled_absolute.mean() * peak
        max_absolute = scaled_absolute.max() * peak

        mean_squared = scaled_absolute.square().mean() * peak.square()

        first_norm = torch.linalg.vector_norm(scaled_first)
        second_norm = torch.linalg.vector_norm(scaled_second)
        difference_norm = torch.linalg.vector_norm(scaled_difference)

        relative_l2 = ErrorMetrics._relative_l2(difference_norm, first_norm)

        cosine = ErrorMetrics._cosine(
            scaled_first,
            scaled_second,
            first_norm,
            second_norm,
        )

        return ErrorMetrics(
            mean_absolute_error=mean_absolute.item(),
            max_absolute_error=max_absolute.item(),
            mean_squared_error=mean_squared.item(),
            root_mean_squared_error=mean_squared.sqrt().item(),
            relative_l2_error=relative_l2,
            relative_l2_error_percentage=relative_l2 * 100.0,
            cosine_similarity=cosine,
            number_of_elements=count,
        )

    # ------------------------------------------------------------------
    # Pieces
    # ------------------------------------------------------------------

    @staticmethod
    def _relative_l2(difference_norm, original_norm) -> float:
        """||original - reconstructed|| / ||original||.

        Zero when the original is zero and so is the error; positive infinity
        when the original is zero but the reconstruction is not, since any
        error is infinitely large relative to nothing.
        """

        if original_norm == 0:
            return 0.0 if difference_norm == 0 else float("inf")

        return (difference_norm / original_norm).item()

    @staticmethod
    def _cosine(first, second, first_norm, second_norm) -> float | None:
        """dot(a, b) / (||a|| * ||b||), computed by hand.

        None when either vector has zero magnitude: the angle is undefined,
        not zero, and reporting 0.0 would read as "orthogonal".
        """

        if first_norm == 0 or second_norm == 0:
            return None

        dot = (first * second).sum()

        similarity = (dot / (first_norm * second_norm)).item()

        # Rounding can carry an exact ±1 slightly outside the valid range.
        return max(-1.0, min(1.0, similarity))

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate(original, reconstructed) -> None:

        if not isinstance(original, torch.Tensor):
            raise TypeError("original must be a torch.Tensor")

        if not isinstance(reconstructed, torch.Tensor):
            raise TypeError("reconstructed must be a torch.Tensor")

        if original.shape != reconstructed.shape:
            raise ValueError(
                f"Shape mismatch: {tuple(original.shape)} "
                f"against {tuple(reconstructed.shape)}"
            )

        if original.numel() == 0:
            raise ValueError("Cannot measure error on an empty tensor")

        # Comparing across devices would mean an implicit transfer, which the
        # caller should decide on rather than discover in a metric.
        if original.device != reconstructed.device:
            raise ValueError(
                f"Device mismatch: {original.device} "
                f"against {reconstructed.device}; move one explicitly"
            )

        for name, tensor in (
            ("original", original),
            ("reconstructed", reconstructed),
        ):
            if not torch.isfinite(tensor).all():
                raise ValueError(f"{name} contains NaN or infinity")

    @staticmethod
    def _compute_dtype(original, reconstructed) -> torch.dtype:
        """At least float32, float64 preserved where the backend allows it."""

        promoted = torch.promote_types(original.dtype, reconstructed.dtype)

        if promoted is torch.float64:

            # MPS has no float64; falling back keeps the analysis available
            # rather than failing, at reduced precision.
            if original.device.type == "mps":
                return torch.float32

            return torch.float64

        if promoted in NARROW_FLOAT_DTYPES or not promoted.is_floating_point:
            return torch.float32

        return promoted
