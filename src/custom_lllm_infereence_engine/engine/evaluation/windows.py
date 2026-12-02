"""Q10.12.10: scoring a document longer than the model's context.

A document of 10,000 tokens cannot be scored in one forward pass at a
context length of 2,048. It has to be cut into windows, and how the cuts are
made changes the answer — so this module makes the choice explicit and then
*proves* what it scored rather than asserting it.

Non-overlapping
---------------
Cut the document into consecutive blocks. Cheap: every token is processed
once. The cost is at the seams: the first target in each block after the
first has only the tokens inside its own block as context, and the very
first token of each block is nobody's target at all. Those losses are
counted and reported as ``boundary_exclusions`` rather than glossed over,
because a non-overlapping evaluation that claims to have scored every token
is wrong.

Overlapping
-----------
Advance by a stride smaller than the context, so each window keeps the tail
of the previous one as context and only the newly revealed tokens are
scored. Every eligible target then gets a full window of preceding context
except the few at the very start of the document. More expensive — a stride
of 512 at a context of 2,048 processes each token four times — and the
reason to pay it is that the scored targets are the ones the model would see
in practice.

What is verified rather than assumed
------------------------------------
The plan tracks, per document, which global token index each window scores.
``verify()`` then checks that no index is scored twice and that, in
overlapping mode, every eligible index is scored exactly once. These are
properties that are easy to get subtly wrong — an off-by-one in the scored
range silently double-counts a token per window — and easy to check, so they
are checked.

A target is *eligible* when it has at least one preceding token in the same
document: index 0 is never eligible, so a document of n tokens has n - 1
eligible targets.
"""

import hashlib
from dataclasses import dataclass, field
from enum import Enum


class WindowMode(str, Enum):
    """How windows advance through a document."""

    # stride == context_length: consecutive blocks, each token processed
    # once, seams lose a target each.
    NON_OVERLAPPING = "non_overlapping"

    # stride < context_length: windows overlap, so a target can be scored
    # with context that was already processed.
    OVERLAPPING = "overlapping"


class BoundaryPolicy(str, Enum):
    """What happens at a document's edges."""

    # Documents are scored independently. A target never attends to, or is
    # predicted from, another document's tokens.
    INDEPENDENT = "independent"

    # Documents are concatenated and scored as one stream. Only correct
    # when that is genuinely what is wanted, and it means the first target
    # of each document is predicted from the previous document's text.
    CONTINUOUS_STREAM = "continuous_stream"


@dataclass(frozen=True)
class Window:
    """One forward pass: what it processes and what it scores.

    ``input_start`` and ``input_end`` bound the tokens fed to the model.
    ``score_start`` is where scoring begins, which is strictly greater than
    ``input_start``: the first token of a window has no preceding token
    inside it and so cannot be a target.
    """

    document: int

    input_start: int
    input_end: int

    score_start: int
    score_end: int

    @property
    def input_length(self) -> int:
        return self.input_end - self.input_start

    @property
    def scored_count(self) -> int:
        return max(0, self.score_end - self.score_start)

    @property
    def context_only_count(self) -> int:
        """Tokens processed purely as context for this window's targets."""

        return self.input_length - self.scored_count

    @property
    def scored_indices(self) -> range:
        """Global document indices of the targets this window scores."""

        return range(self.score_start, self.score_end)

    def target_mask_offsets(self) -> tuple[int, int]:
        """Where the scored range sits within this window's target vector.

        A causal alignment produces ``input_length - 1`` targets, the first
        of which predicts ``input_start + 1``. So the target vector index of
        global position ``p`` is ``p - input_start - 1``.
        """

        return (
            self.score_start - self.input_start - 1,
            self.score_end - self.input_start - 1,
        )

    def as_dict(self) -> dict:
        return {
            "document": self.document,
            "input_start": self.input_start,
            "input_end": self.input_end,
            "input_length": self.input_length,
            "score_start": self.score_start,
            "score_end": self.score_end,
            "scored_count": self.scored_count,
            "context_only_count": self.context_only_count,
        }


@dataclass(frozen=True)
class WindowPlan:
    """Every window for a corpus, with the accounting to check it."""

    windows: tuple[Window, ...]

    context_length: int
    stride: int
    mode: WindowMode
    boundary_policy: BoundaryPolicy

    document_lengths: tuple[int, ...]

    @property
    def window_count(self) -> int:
        return len(self.windows)

    @property
    def total_input_tokens(self) -> int:
        """Tokens in the corpus, counted once each."""

        return sum(self.document_lengths)

    @property
    def forward_processed_tokens(self) -> int:
        """Tokens pushed through the model, counting re-processing.

        Larger than the corpus whenever windows overlap, and the ratio is
        the price of the overlap: it is reported so a slow evaluation is
        explicable.
        """

        return sum(window.input_length for window in self.windows)

    @property
    def scored_target_count(self) -> int:
        return sum(window.scored_count for window in self.windows)

    @property
    def eligible_target_count(self) -> int:
        """Targets that could be scored: every token but each document's
        first."""

        return sum(max(0, length - 1) for length in self.document_lengths)

    @property
    def context_only_tokens(self) -> int:
        return self.forward_processed_tokens - self.scored_target_count

    @property
    def overlap(self) -> int:
        return max(0, self.context_length - self.stride)

    def verify(self) -> dict:
        """Check the plan against the properties it is supposed to have.

        Returns the findings rather than raising, so a caller can report a
        non-overlapping plan's known boundary losses without treating them
        as an error — they are the documented cost of that mode.
        """

        scored: dict[int, set] = {}

        duplicates = 0

        for window in self.windows:

            seen = scored.setdefault(window.document, set())

            for index in window.scored_indices:

                if index in seen:
                    duplicates += 1

                seen.add(index)

        missing = 0

        missing_by_document = {}

        for document, length in enumerate(self.document_lengths):

            eligible = set(range(1, length))

            absent = eligible - scored.get(document, set())

            if absent:
                missing += len(absent)
                missing_by_document[document] = sorted(absent)[:16]

        complete = missing == 0 and duplicates == 0

        return {
            "duplicate_scores": duplicates,
            "missing_eligible_targets": missing,
            "missing_sample": missing_by_document,
            "scored_targets": self.scored_target_count,
            "eligible_targets": self.eligible_target_count,
            "complete_and_unique": complete,
            "note": (
                "Overlapping mode with a stride below the context length "
                "scores every eligible target exactly once. Non-overlapping "
                "mode loses one target per window boundary by construction, "
                "which appears here as missing_eligible_targets and is the "
                "documented cost of processing each token once."
            ),
        }

    def as_dict(self) -> dict:

        verification = self.verify()

        return {
            "context_length": self.context_length,
            "stride": self.stride,
            "overlap": self.overlap,
            "mode": self.mode.value,
            "boundary_policy": self.boundary_policy.value,
            "window_count": self.window_count,
            "document_count": len(self.document_lengths),
            "total_input_tokens": self.total_input_tokens,
            "forward_processed_tokens": self.forward_processed_tokens,
            "reprocessing_factor": (
                self.forward_processed_tokens / self.total_input_tokens
                if self.total_input_tokens
                else None
            ),
            "scored_target_count": self.scored_target_count,
            "eligible_target_count": self.eligible_target_count,
            "context_only_tokens": self.context_only_tokens,
            "boundary_exclusions": verification[
                "missing_eligible_targets"
            ],
            "duplicate_scores": verification["duplicate_scores"],
            "complete_and_unique": verification["complete_and_unique"],
        }


def validate_window_parameters(context_length: int, stride: int) -> WindowMode:
    """Check the two parameters and name the mode they imply."""

    if not isinstance(context_length, int) or isinstance(
        context_length, bool
    ):
        raise ValueError(
            f"context_length must be an integer, got {context_length!r}"
        )

    if context_length < 2:
        raise ValueError(
            f"context_length must be at least 2, got {context_length}. One "
            f"token cannot predict anything: a window needs a context token "
            f"and a target."
        )

    if not isinstance(stride, int) or isinstance(stride, bool):
        raise ValueError(f"stride must be an integer, got {stride!r}")

    if stride < 1:
        raise ValueError(
            f"stride must be at least 1, got {stride}. A stride of zero "
            f"would never advance."
        )

    if stride > context_length:
        raise ValueError(
            f"stride {stride} exceeds context_length {context_length}, "
            f"which would skip {stride - context_length} token(s) entirely "
            f"between windows. Use a stride at most the context length."
        )

    return (
        WindowMode.NON_OVERLAPPING
        if stride == context_length
        else WindowMode.OVERLAPPING
    )


def plan_document(
    document: int,
    length: int,
    context_length: int,
    stride: int,
) -> list[Window]:
    """Windows for one document.

    The scored range is what makes this correct. The first window scores
    from index 1 — index 0 has no predecessor. Every later window scores only
    what the previous windows did not reach, which is why the stride appears
    in ``score_start`` and not merely in the input range: scoring the whole
    window each time would count the overlap repeatedly.
    """

    if length <= 1:
        # A single token has no eligible target. Returning no window is
        # right: a forward pass would compute logits nothing is scored
        # against.
        return []

    windows: list[Window] = []

    start = 0

    scored_up_to = 1

    while True:

        end = min(start + context_length, length)

        score_start = max(scored_up_to, start + 1)

        window = Window(
            document=document,
            input_start=start,
            input_end=end,
            score_start=score_start,
            score_end=end,
        )

        if window.scored_count > 0:
            windows.append(window)
            scored_up_to = end

        if end >= length:
            break

        # Termination: ``stride`` is at least 1, so ``start`` strictly
        # increases, and ``end`` is ``min(start + context_length, length)``,
        # so once ``start`` reaches ``length - context_length`` the break
        # above fires. No further guard is reachable — one was tried here
        # and could not be triggered by any (length, context, stride), so it
        # was removed rather than left as untestable code.
        start += stride

    return windows


def build_plan(
    document_lengths,
    context_length: int,
    stride: int | None = None,
    boundary_policy: BoundaryPolicy | str = BoundaryPolicy.INDEPENDENT,
    max_documents: int | None = None,
    max_evaluated_tokens: int | None = None,
) -> WindowPlan:
    """Plan the windows for a corpus.

    ``stride`` defaults to the context length, which is non-overlapping
    evaluation. Documents are planned independently unless the policy says
    otherwise, because a target predicted from the previous document's text
    is measuring something else.
    """

    boundary_policy = BoundaryPolicy(boundary_policy)

    stride = context_length if stride is None else stride

    mode = validate_window_parameters(context_length, stride)

    lengths = [int(length) for length in document_lengths]

    if not lengths:
        raise ValueError(
            "A corpus needs at least one document; got none."
        )

    for index, length in enumerate(lengths):

        if length < 0:
            raise ValueError(
                f"Document {index} has negative length {length}."
            )

    if max_documents is not None:

        if max_documents < 1:
            raise ValueError("max_documents must be at least 1")

        lengths = lengths[:max_documents]

    if boundary_policy is BoundaryPolicy.CONTINUOUS_STREAM:
        # One pseudo-document. Correct only when cross-document prediction
        # is wanted; the caller asked for it explicitly.
        lengths = [sum(lengths)]

    windows: list[Window] = []

    budget = max_evaluated_tokens

    for document, length in enumerate(lengths):

        for window in plan_document(
            document, length, context_length, stride
        ):

            if budget is not None:

                if budget <= 0:
                    break

                if window.scored_count > budget:
                    window = Window(
                        document=window.document,
                        input_start=window.input_start,
                        input_end=window.input_end,
                        score_start=window.score_start,
                        score_end=window.score_start + budget,
                    )

                budget -= window.scored_count

            windows.append(window)

        if budget is not None and budget <= 0:
            break

    return WindowPlan(
        windows=tuple(windows),
        context_length=context_length,
        stride=stride,
        mode=mode,
        boundary_policy=boundary_policy,
        document_lengths=tuple(lengths),
    )


def target_mask_for(window: Window, device=None):
    """A boolean target mask selecting this window's scored range.

    Shaped for a causal alignment, which produces ``input_length - 1``
    targets. Everything outside the scored range is False, which is what
    prevents a token from being counted by two overlapping windows.
    """

    import torch

    length = window.input_length - 1

    mask = torch.zeros((1, length), dtype=torch.bool, device=device)

    start, end = window.target_mask_offsets()

    mask[0, start:end] = True

    return mask


def corpus_fingerprint(documents) -> dict:
    """A stable identifier for an evaluation corpus.

    A perplexity is meaningless without knowing what it was measured on, and
    "WikiText-2" is not specific enough: tokenization, document selection and
    ordering all change the number. The digest is over the exact text, so two
    runs quoting the same fingerprint measured the same thing.
    """

    digest = hashlib.sha256()

    count = 0
    characters = 0

    for document in documents:

        text = document if isinstance(document, str) else str(document)

        digest.update(text.encode("utf-8"))
        digest.update(b"\x00")

        count += 1
        characters += len(text)

    return {
        "sha256": digest.hexdigest(),
        "document_count": count,
        "total_characters": characters,
        "note": (
            "Digest over the documents' exact text in order. Perplexities "
            "are comparable only across runs with the same fingerprint, the "
            "same tokenizer and the same window plan."
        ),
    }
