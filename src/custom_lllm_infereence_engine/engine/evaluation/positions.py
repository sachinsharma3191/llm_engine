"""Deciding which token positions an evaluation scores.

Shared by the logits-divergence and perplexity evaluators, because both have
to answer the same question — *which positions count?* — and both would be
quietly wrong in the same ways if they answered it separately.

The three mistakes this module exists to prevent
------------------------------------------------
**Reading the last position as ``sequence_length - 1``.** Correct only for a
right-padded batch whose rows are all full length. With left padding the last
valid token is at the end, with right padding it is in the middle, and with
a ragged batch it differs per row.

**Reading it as ``attention_mask.sum() - 1``.** Correct only for right
padding. For the left-padded row ``[0, 0, 1, 1]`` the sum is 2 and the last
valid index is 3, so this selects a padded position and scores the model's
output for a pad token.

**Treating a mask as boolean when it is not.** An attention mask of floats
containing 0.0, 1.0 and 0.5, or one containing 2, is not a mask; silently
truthing it would evaluate positions the caller did not intend.

The position index is computed as the maximum *index* among unmasked
entries, which is right for left padding, right padding, ragged batches and
non-contiguous masks alike.

Shapes
------
Logits arrive as ``[vocabulary]``, ``[positions, vocabulary]`` or
``[batch, sequence, vocabulary]``. All three are normalized to the
three-dimensional form internally, and the plan records which was supplied
so a result can report shapes the caller recognises. Nothing is modified in
place: normalization is a reshape, which is a view.
"""

from dataclasses import dataclass
from enum import Enum

import torch


class PositionSelection(str, Enum):
    """Which positions to score."""

    # Every position the attention mask marks valid.
    ALL_VALID = "all_valid"

    # One position per sequence: the last valid one, found by index.
    LAST_VALID = "last_valid"

    # Exactly the positions an explicit mask marks.
    EXPLICIT = "explicit"


@dataclass(frozen=True)
class PositionPlan:
    """The positions an evaluation will score, as flat indices.

    ``flat_index`` indexes the logits viewed as ``[batch * sequence,
    vocabulary]``, which is the shape every metric works over: it makes a
    ragged selection contiguous and lets chunking be a simple slice.
    """

    flat_index: torch.Tensor
    sequence_index: torch.Tensor

    batch_size: int
    sequence_length: int
    vocabulary_size: int

    selection: PositionSelection

    # How the caller supplied the logits, for reporting.
    input_rank: int

    @property
    def evaluated_count(self) -> int:
        return int(self.flat_index.numel())

    @property
    def total_positions(self) -> int:
        return self.batch_size * self.sequence_length

    @property
    def excluded_count(self) -> int:
        return self.total_positions - self.evaluated_count

    @property
    def device(self) -> torch.device:
        return self.flat_index.device

    def per_sequence_counts(self) -> torch.Tensor:
        """How many evaluated positions each sequence contributes.

        Needed for per-sequence aggregation: a mean over sequences is not a
        mean over positions when the rows are ragged, and reporting both is
        the only way to make the difference visible.
        """

        return torch.bincount(
            self.sequence_index,
            minlength=self.batch_size,
        )

    def as_dict(self) -> dict:
        return {
            "selection": self.selection.value,
            "batch_size": self.batch_size,
            "sequence_length": self.sequence_length,
            "vocabulary_size": self.vocabulary_size,
            "input_rank": self.input_rank,
            "evaluated_positions": self.evaluated_count,
            "excluded_positions": self.excluded_count,
            "total_positions": self.total_positions,
            "per_sequence_counts": self.per_sequence_counts().tolist(),
            "nonfinite_policy": (
                "Non-finite logits are refused at evaluated positions and "
                "ignored at excluded positions, which are never read."
            ),
        }


def normalize_logits(logits: torch.Tensor, name: str = "logits"):
    """View logits as [batch, sequence, vocabulary], whatever was supplied.

    Returns the view and the original rank. A reshape of a contiguous
    tensor is a view and of a non-contiguous one is a copy; either way the
    caller's tensor is not modified.
    """

    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(logits)}")

    rank = logits.ndim

    if rank == 0:
        raise ValueError(
            f"{name} is a scalar. Logits need at least a vocabulary axis: "
            f"pass [vocabulary], [positions, vocabulary] or "
            f"[batch, sequence, vocabulary]."
        )

    if logits.numel() == 0:
        raise ValueError(
            f"{name} is empty (shape {tuple(logits.shape)}). There is "
            f"nothing to evaluate."
        )

    if rank == 1:
        return logits.reshape(1, 1, -1), rank

    if rank == 2:
        return logits.reshape(1, logits.shape[0], logits.shape[1]), rank

    if rank == 3:
        return logits, rank

    raise ValueError(
        f"{name} has {rank} dimensions, shape {tuple(logits.shape)}. This "
        f"evaluator accepts 1, 2 or 3: [vocabulary], "
        f"[positions, vocabulary], or [batch, sequence, vocabulary]."
    )


def validate_mask(
    mask: torch.Tensor,
    batch_size: int,
    sequence_length: int,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    """Check a mask and return it as a boolean tensor on the right device.

    Refuses a non-binary mask rather than truthing it, and refuses a mask on
    the wrong device rather than moving it — the same reasoning as for
    logits: a mask that arrived on the wrong device signals a mistake
    upstream, and moving it would hide it.
    """

    if not isinstance(mask, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(mask)}")

    if mask.device != device:
        raise ValueError(
            f"{name} is on {mask.device} but the logits are on {device}. "
            f"Nothing is moved implicitly; put them on the same device."
        )

    if mask.ndim == 1:
        shaped = mask.reshape(1, -1)

    elif mask.ndim == 2:
        shaped = mask

    else:
        raise ValueError(
            f"{name} has {mask.ndim} dimensions, shape "
            f"{tuple(mask.shape)}. A mask is [sequence] or "
            f"[batch, sequence]."
        )

    if shaped.shape != (batch_size, sequence_length):
        raise ValueError(
            f"{name} has shape {tuple(shaped.shape)} but the logits imply "
            f"[{batch_size}, {sequence_length}]."
        )

    if shaped.dtype is torch.bool:
        return shaped

    if shaped.dtype.is_floating_point or not shaped.dtype.is_complex:

        unique = torch.unique(shaped)

        allowed = torch.tensor([0, 1], device=device, dtype=shaped.dtype)

        if not bool(torch.isin(unique, allowed).all().item()):
            raise ValueError(
                f"{name} contains values other than 0 and 1 "
                f"({unique.tolist()[:8]}). A mask is binary; a tensor with "
                f"other values is refused rather than truthed, because "
                f"truthing it would evaluate positions you did not choose."
            )

        return shaped.bool()

    raise ValueError(f"{name} has unsupported dtype {shaped.dtype}")


def last_valid_index(valid: torch.Tensor) -> torch.Tensor:
    """The index of the last valid position in each row.

    The maximum *index* among unmasked entries, which is correct for left
    padding, right padding, ragged rows and non-contiguous masks. A row with
    no valid position yields -1, which the caller must reject.

    Note what this is *not*: ``valid.sum(dim=1) - 1`` counts valid tokens and
    is right only when they are left-aligned, and ``sequence_length - 1`` is
    right only when every row is full.
    """

    if valid.ndim != 2:
        raise ValueError("valid must be [batch, sequence]")

    sequence_length = valid.shape[1]

    indices = torch.arange(
        sequence_length, device=valid.device, dtype=torch.long
    ).expand_as(valid)

    masked = torch.where(
        valid,
        indices,
        torch.full_like(indices, -1),
    )

    return masked.max(dim=1).values


def build_plan(
    logits: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    evaluation_mask: torch.Tensor | None = None,
    selection: PositionSelection | str = PositionSelection.ALL_VALID,
) -> PositionPlan:
    """Work out which positions to score.

    ``attention_mask`` marks real tokens; ``evaluation_mask`` narrows further
    to the positions the caller wants scored. Supplying an evaluation mask
    implies EXPLICIT selection, and combining it with LAST_VALID is refused
    as contradictory rather than resolved by a precedence rule nobody would
    remember.
    """

    selection = PositionSelection(selection)

    normalized, rank = normalize_logits(logits)

    batch_size, sequence_length, vocabulary = normalized.shape

    device = normalized.device

    valid = (
        validate_mask(
            attention_mask,
            batch_size,
            sequence_length,
            device,
            "attention_mask",
        )
        if attention_mask is not None
        else torch.ones(
            (batch_size, sequence_length), dtype=torch.bool, device=device
        )
    )

    if evaluation_mask is not None:

        if selection is PositionSelection.LAST_VALID:
            raise ValueError(
                "An evaluation_mask and LAST_VALID selection conflict: one "
                "names the positions explicitly and the other derives a "
                "single position per sequence. Choose one."
            )

        chosen = validate_mask(
            evaluation_mask,
            batch_size,
            sequence_length,
            device,
            "evaluation_mask",
        )

        # A position must be both a real token and chosen. Narrowing rather
        # than overriding, so an evaluation mask cannot accidentally select
        # padding.
        selected = valid & chosen

        selection = PositionSelection.EXPLICIT

    elif selection is PositionSelection.LAST_VALID:

        last = last_valid_index(valid)

        if bool((last < 0).any().item()):

            empty = (last < 0).nonzero().flatten().tolist()

            raise ValueError(
                f"Sequences {empty} have no valid position, so they have no "
                f"last token to evaluate."
            )

        selected = torch.zeros_like(valid)

        selected[
            torch.arange(batch_size, device=device), last
        ] = True

    else:
        selected = valid

    flat = selected.reshape(-1).nonzero().flatten()

    if flat.numel() == 0:
        raise ValueError(
            "No positions are selected for evaluation: every position is "
            "masked out. Check the attention mask and the evaluation mask — "
            "their intersection is empty."
        )

    sequence_index = torch.div(
        flat, sequence_length, rounding_mode="floor"
    )

    return PositionPlan(
        flat_index=flat,
        sequence_index=sequence_index,
        batch_size=batch_size,
        sequence_length=sequence_length,
        vocabulary_size=vocabulary,
        selection=selection,
        input_rank=rank,
    )


def gather_positions(
    logits: torch.Tensor,
    plan: PositionPlan,
    index_slice: slice | None = None,
) -> torch.Tensor:
    """The selected positions' logits, as [selected, vocabulary].

    ``index_slice`` takes a contiguous run of the plan's positions, which is
    how chunked evaluation walks the selection without materializing the
    whole gathered tensor. The gather allocates only the chunk.
    """

    normalized, _rank = normalize_logits(logits)

    flat = normalized.reshape(-1, normalized.shape[-1])

    index = plan.flat_index if index_slice is None else plan.flat_index[index_slice]

    return flat.index_select(0, index)


def chunk_slices(count: int, chunk_size: int | None):
    """Contiguous slices covering ``count`` positions.

    ``None`` means one slice: the caller wants everything at once. The final
    slice is short whenever the count does not divide evenly, which is the
    case most likely to be mishandled and so is exercised directly by the
    tests.
    """

    if count < 0:
        raise ValueError("count cannot be negative")

    if chunk_size is None:
        yield slice(0, count)
        return

    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise ValueError(
            f"chunk_size must be an integer or None, got {chunk_size!r}"
        )

    if chunk_size < 1:
        raise ValueError(
            f"chunk_size must be at least 1, got {chunk_size}. A chunk size "
            f"of zero would make no progress."
        )

    for start in range(0, count, chunk_size):
        yield slice(start, min(start + chunk_size, count))
