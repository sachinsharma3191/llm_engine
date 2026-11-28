"""Practice, progress, bookmarks and revision."""

from fastapi import APIRouter, HTTPException

from custom_lllm_infereence_engine.learning_lab import limits
from custom_lllm_infereence_engine.learning_lab.curriculum import quizzes
from custom_lllm_infereence_engine.learning_lab.curriculum.lessons import (
    REGISTRY,
)
from custom_lllm_infereence_engine.learning_lab.database import repository
from custom_lllm_infereence_engine.learning_lab.schemas.requests import (
    AnswerRequest,
    BookmarkRequest,
    NoteRequest,
    PracticeRequest,
    ProgressRequest,
    StatusRequest,
)

practice_router = APIRouter(prefix="/practice", tags=["practice"])

progress_router = APIRouter(prefix="/progress", tags=["progress"])

bookmarks_router = APIRouter(prefix="/bookmarks", tags=["bookmarks"])


def _bad_request(error: Exception):
    return HTTPException(status_code=422, detail=str(error))


# ---------------------------------------------------------------------------
# Practice
# ---------------------------------------------------------------------------

@practice_router.get("/statistics")
def statistics() -> dict:
    """What the question bank contains."""

    return quizzes.statistics()


@practice_router.post("/questions")
def questions(request: PracticeRequest) -> dict:
    """A deterministic selection of questions, answers withheld."""

    try:
        selected = quizzes.generate(
            module=request.module,
            lesson=request.lesson,
            count=request.count,
            seed=request.seed,
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None

    return {
        "questions": [item.as_dict() for item in selected],
        "count": len(selected),
        "seed": request.seed,
        "note": (
            "Selection is deterministic in the seed, so the same seed "
            "returns the same set. Answers are not included in this "
            "response."
        ),
    }


@practice_router.get("/questions/{question_id:path}")
def question(question_id: str) -> dict:
    """One question, rebuilt from its identifier."""

    try:
        return quizzes.question(question_id).as_dict()

    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from None


@practice_router.post("/answer")
def answer(request: AnswerRequest) -> dict:
    """Check an answer and diagnose it."""

    try:
        item = quizzes.question(request.question_id)

        verdict = quizzes.check(request.question_id, request.answer)

    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from None

    recorded = None

    if request.record:

        recorded = repository.record_answer(
            question_id=item.question_id,
            template=item.template,
            module_slug=item.module,
            lesson_slug=item.lesson,
            submitted=request.answer,
            correct=verdict.correct,
            diagnosis_tag=verdict.diagnosis_tag,
            unexplained=verdict.unexplained,
        )

    return {
        **verdict.as_dict(),
        "question": item.as_dict(include_answer=True),
        "recorded": recorded is not None,
        "record": recorded,
    }


@practice_router.get("/misconceptions")
def misconceptions() -> dict:
    """Every misconception the bank can recognise."""

    return {"misconceptions": quizzes.misconception_tags()}


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------

@progress_router.get("")
def overview() -> dict:
    """Progress against the registered curriculum."""

    return repository.overview(REGISTRY)


@progress_router.get("/lessons")
def lesson_progress(module: str | None = None) -> dict:

    return {"progress": repository.lesson_progress(module)}


@progress_router.post("/view")
def record_view(request: ProgressRequest) -> dict:
    """Note that a lesson was opened, and how far it was followed."""

    try:
        REGISTRY.lesson(request.module, request.lesson)

    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from None

    try:
        return repository.record_lesson_view(
            request.module,
            request.lesson,
            furthest_step=request.furthest_step,
            seconds=request.seconds,
        )

    except ValueError as error:
        raise _bad_request(error) from None


@progress_router.post("/status")
def set_status(request: StatusRequest) -> dict:

    try:
        REGISTRY.lesson(request.module, request.lesson)

    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from None

    try:
        return repository.set_lesson_status(
            request.module, request.lesson, request.status
        )

    except ValueError as error:
        raise _bad_request(error) from None


@progress_router.get("/answers")
def answers(
    module: str | None = None,
    correct: bool | None = None,
    limit: int = 200,
) -> dict:
    """Answer history, newest first."""

    if not 1 <= limit <= 1000:
        raise HTTPException(
            status_code=422, detail="limit must be between 1 and 1000"
        )

    return {
        "answers": repository.answers(
            module_slug=module, correct=correct, limit=limit
        )
    }


@progress_router.get("/revision")
def revision(days: int | None = None) -> dict:
    """What to study next, derived from what went wrong.

    Grouped by misconception rather than by question, because "you have
    confused the bias with the stored exponent four times" is actionable and
    "you got four questions wrong" is not.
    """

    if days is not None and not 1 <= days <= 3650:
        raise HTTPException(
            status_code=422, detail="days must be between 1 and 3650"
        )

    return repository.revision_summary(days)


@progress_router.delete("/answers")
def clear_answers(question_id: str | None = None) -> dict:
    """Forget answer history, for a fresh attempt."""

    removed = repository.clear_answers(question_id)

    return {"removed": removed, "question_id": question_id}


@progress_router.get("/notes")
def notes(lesson: str | None = None) -> dict:

    return {"notes": repository.notes(lesson)}


@progress_router.post("/notes")
def add_note(request: NoteRequest) -> dict:

    try:
        return repository.add_note(request.body, request.lesson)

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


@progress_router.delete("/notes/{note_id}")
def remove_note(note_id: int) -> dict:

    removed = repository.remove_note(note_id)

    if not removed:
        raise HTTPException(status_code=404, detail="No such note")

    return {"removed": True, "id": note_id}


# ---------------------------------------------------------------------------
# Bookmarks
# ---------------------------------------------------------------------------

@bookmarks_router.get("")
def bookmarks(kind: str | None = None) -> dict:

    if kind is not None and kind not in repository.BOOKMARK_KINDS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unknown bookmark kind {kind!r}; valid: "
                f"{', '.join(repository.BOOKMARK_KINDS)}"
            ),
        )

    return {
        "bookmarks": repository.bookmarks(kind),
        "kinds": list(repository.BOOKMARK_KINDS),
    }


@bookmarks_router.post("")
def add_bookmark(request: BookmarkRequest) -> dict:

    try:
        return repository.add_bookmark(
            request.target_kind,
            request.target,
            label=request.label,
            note=request.note,
        )

    except (ValueError, limits.LimitExceeded) as error:
        raise _bad_request(error) from None


@bookmarks_router.delete("")
def remove_bookmark(kind: str, target: str) -> dict:

    removed = repository.remove_bookmark(kind, target)

    if not removed:
        raise HTTPException(
            status_code=404, detail="No such bookmark"
        )

    return {"removed": True, "target_kind": kind, "target": target}
