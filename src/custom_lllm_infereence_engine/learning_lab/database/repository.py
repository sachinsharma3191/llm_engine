"""Reading and writing the learning database.

All SQL lives here. The API handlers call these functions and never see a
session, so the persistence choice stays replaceable and the handlers stay
testable without one.

The revision view is the reason this module is more than CRUD. Grouping
wrong answers by *misconception tag* rather than by question is what turns a
score into advice: four answers tagged ``bias_confusion`` across two modules
says something a list of four failed questions does not.
"""

from collections import Counter
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, func, select

from custom_lllm_infereence_engine.learning_lab.database.models import (
    Answer,
    Bookmark,
    LessonProgress,
    SessionNote,
)
from custom_lllm_infereence_engine.learning_lab.database.session import (
    session_scope,
)

STATUS_NOT_STARTED = "not_started"
STATUS_IN_PROGRESS = "in_progress"
STATUS_COMPLETED = "completed"

VALID_STATUSES = (STATUS_NOT_STARTED, STATUS_IN_PROGRESS, STATUS_COMPLETED)

BOOKMARK_KINDS = (
    "lesson",
    "derivation",
    "question",
    "format",
    "reference",
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _as_dict(row) -> dict:
    """A row as plain data, with datetimes as ISO strings."""

    described = {}

    for column in row.__table__.columns:

        value = getattr(row, column.name)

        described[column.name] = (
            value.isoformat() if isinstance(value, datetime) else value
        )

    return described


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------

def record_lesson_view(
    module_slug: str,
    lesson_slug: str,
    furthest_step: int = 0,
    seconds: float = 0.0,
) -> dict:
    """Note that a lesson was opened, and how far it was followed.

    ``furthest_step`` only ever increases: revisiting a derivation and
    stopping at step three does not forget that step eleven was reached.
    """

    if furthest_step < 0:
        raise ValueError("furthest_step cannot be negative")

    if seconds < 0:
        raise ValueError("seconds cannot be negative")

    with session_scope() as session:

        row = session.scalar(
            select(LessonProgress).where(
                LessonProgress.module_slug == module_slug,
                LessonProgress.lesson_slug == lesson_slug,
            )
        )

        if row is None:

            row = LessonProgress(
                module_slug=module_slug,
                lesson_slug=lesson_slug,
                status=STATUS_IN_PROGRESS,
                furthest_step=furthest_step,
                view_count=1,
                seconds_spent=seconds,
            )

            session.add(row)

        else:

            row.view_count += 1
            row.seconds_spent += seconds
            row.furthest_step = max(row.furthest_step, furthest_step)
            row.last_viewed_at = _now()

            if row.status == STATUS_NOT_STARTED:
                row.status = STATUS_IN_PROGRESS

        session.flush()

        return _as_dict(row)


def set_lesson_status(
    module_slug: str,
    lesson_slug: str,
    status: str,
) -> dict:
    """Mark a lesson's status explicitly."""

    if status not in VALID_STATUSES:
        raise ValueError(
            f"Unknown status {status!r}; valid: {', '.join(VALID_STATUSES)}"
        )

    with session_scope() as session:

        row = session.scalar(
            select(LessonProgress).where(
                LessonProgress.module_slug == module_slug,
                LessonProgress.lesson_slug == lesson_slug,
            )
        )

        if row is None:

            row = LessonProgress(
                module_slug=module_slug,
                lesson_slug=lesson_slug,
                status=status,
                view_count=0,
            )

            session.add(row)

        else:
            row.status = status
            row.last_viewed_at = _now()

        if status == STATUS_COMPLETED:
            row.completed_at = _now()

        elif row.completed_at is not None:
            # Reopening a completed lesson clears the completion, so the
            # dashboard does not claim something finished that is being
            # re-read.
            row.completed_at = None

        session.flush()

        return _as_dict(row)


def lesson_progress(module_slug: str | None = None) -> list[dict]:

    with session_scope() as session:

        statement = select(LessonProgress)

        if module_slug is not None:
            statement = statement.where(
                LessonProgress.module_slug == module_slug
            )

        rows = session.scalars(
            statement.order_by(
                LessonProgress.module_slug, LessonProgress.lesson_slug
            )
        ).all()

        return [_as_dict(row) for row in rows]


# ---------------------------------------------------------------------------
# Answers
# ---------------------------------------------------------------------------

def record_answer(
    question_id: str,
    template: str,
    module_slug: str,
    lesson_slug: str,
    submitted,
    correct: bool,
    diagnosis_tag: str | None = None,
    unexplained: bool = False,
) -> dict:
    """Keep one submitted answer."""

    with session_scope() as session:

        row = Answer(
            question_id=question_id,
            template=template,
            module_slug=module_slug,
            lesson_slug=lesson_slug,
            submitted=str(submitted),
            correct=correct,
            diagnosis_tag=diagnosis_tag,
            unexplained=unexplained,
        )

        session.add(row)
        session.flush()

        return _as_dict(row)


def answers(
    module_slug: str | None = None,
    correct: bool | None = None,
    limit: int = 200,
) -> list[dict]:

    with session_scope() as session:

        statement = select(Answer)

        if module_slug is not None:
            statement = statement.where(Answer.module_slug == module_slug)

        if correct is not None:
            statement = statement.where(Answer.correct.is_(correct))

        rows = session.scalars(
            statement.order_by(Answer.submitted_at.desc()).limit(limit)
        ).all()

        return [_as_dict(row) for row in rows]


def clear_answers(question_id: str | None = None) -> int:
    """Forget answer history, for a fresh attempt at a topic."""

    with session_scope() as session:

        statement = delete(Answer)

        if question_id is not None:
            statement = statement.where(Answer.question_id == question_id)

        result = session.execute(statement)

        return result.rowcount or 0


# ---------------------------------------------------------------------------
# Revision
# ---------------------------------------------------------------------------

def revision_summary(days: int | None = None) -> dict:
    """What to study next, derived from what went wrong.

    Ordered by recurrence rather than recency: a misconception that keeps
    coming back is the one worth returning to, and one wrong answer six
    weeks ago is not.
    """

    with session_scope() as session:

        statement = select(Answer)

        if days is not None:
            cutoff = _now() - timedelta(days=days)
            statement = statement.where(Answer.submitted_at >= cutoff)

        rows = session.scalars(statement).all()

        total = len(rows)

        correct = sum(1 for row in rows if row.correct)

        wrong = [row for row in rows if not row.correct]

        by_tag = Counter(
            row.diagnosis_tag for row in wrong if row.diagnosis_tag
        )

        by_module = Counter(row.module_slug for row in wrong)

        by_question = Counter(row.question_id for row in wrong)

        unexplained = sum(1 for row in wrong if row.unexplained)

        # Questions answered wrong more than once, worst first.
        recurring = [
            {"question_id": question_id, "wrong_attempts": count}
            for question_id, count in by_question.most_common()
            if count > 1
        ]

        return {
            "window_days": days,
            "total_answers": total,
            "correct": correct,
            "incorrect": len(wrong),
            "accuracy_percentage": (
                round(correct / total * 100, 2) if total else None
            ),
            "misconceptions": [
                {
                    "tag": tag,
                    "occurrences": count,
                    "share_of_errors": (
                        round(count / len(wrong) * 100, 2) if wrong else 0.0
                    ),
                }
                for tag, count in by_tag.most_common()
            ],
            "by_module": [
                {"module": module, "incorrect": count}
                for module, count in by_module.most_common()
            ],
            "recurring_questions": recurring,
            "unexplained_errors": unexplained,
            "unexplained_note": (
                "Wrong answers that matched no known misconception. A "
                "cluster of these means a question should learn to "
                "recognise another mistake, not that the learner is "
                "unusual."
            ),
            "recommendation": _recommend(by_tag, by_module, total),
        }


def _recommend(by_tag: Counter, by_module: Counter, total: int) -> str:

    if not total:
        return (
            "No answers recorded yet. Start with the floating-point module: "
            "every other module depends on it."
        )

    if not by_tag:
        return (
            "No diagnosable mistakes on record. Either everything has been "
            "correct, or the wrong answers were unrecognised ones — check "
            "the unexplained count."
        )

    tag, count = by_tag.most_common(1)[0]

    module, _module_count = by_module.most_common(1)[0]

    return (
        f"The most frequent confusion is '{tag}', which has come up "
        f"{count} time(s). Most errors are in the '{module}' module. "
        f"Re-reading that module's derivation for the topic, rather than "
        f"retrying the questions, is usually the faster fix."
    )


# ---------------------------------------------------------------------------
# Bookmarks and notes
# ---------------------------------------------------------------------------

def add_bookmark(
    target_kind: str,
    target: str,
    label: str | None = None,
    note: str | None = None,
) -> dict:
    """Bookmark something. Adding the same target twice updates it."""

    if target_kind not in BOOKMARK_KINDS:
        raise ValueError(
            f"Unknown bookmark kind {target_kind!r}; valid: "
            f"{', '.join(BOOKMARK_KINDS)}"
        )

    from custom_lllm_infereence_engine.learning_lab import limits

    if note is not None and len(note) > limits.MAX_NOTE_LENGTH:
        raise limits.LimitExceeded(
            "note length", len(note), limits.MAX_NOTE_LENGTH
        )

    with session_scope() as session:

        row = session.scalar(
            select(Bookmark).where(
                Bookmark.target_kind == target_kind,
                Bookmark.target == target,
            )
        )

        if row is None:

            row = Bookmark(
                target_kind=target_kind,
                target=target,
                label=label,
                note=note,
            )

            session.add(row)

        else:

            if label is not None:
                row.label = label

            if note is not None:
                row.note = note

        session.flush()

        return _as_dict(row)


def bookmarks(target_kind: str | None = None) -> list[dict]:

    with session_scope() as session:

        statement = select(Bookmark)

        if target_kind is not None:
            statement = statement.where(
                Bookmark.target_kind == target_kind
            )

        rows = session.scalars(
            statement.order_by(Bookmark.created_at.desc())
        ).all()

        return [_as_dict(row) for row in rows]


def remove_bookmark(target_kind: str, target: str) -> bool:

    with session_scope() as session:

        result = session.execute(
            delete(Bookmark).where(
                Bookmark.target_kind == target_kind,
                Bookmark.target == target,
            )
        )

        return bool(result.rowcount)


def add_note(body: str, lesson_slug: str | None = None) -> dict:

    from custom_lllm_infereence_engine.learning_lab import limits

    if not body.strip():
        raise ValueError("A note cannot be empty")

    if len(body) > limits.MAX_NOTE_LENGTH:
        raise limits.LimitExceeded(
            "note length", len(body), limits.MAX_NOTE_LENGTH
        )

    with session_scope() as session:

        row = SessionNote(body=body, lesson_slug=lesson_slug)

        session.add(row)
        session.flush()

        return _as_dict(row)


def notes(lesson_slug: str | None = None) -> list[dict]:

    with session_scope() as session:

        statement = select(SessionNote)

        if lesson_slug is not None:
            statement = statement.where(
                SessionNote.lesson_slug == lesson_slug
            )

        rows = session.scalars(
            statement.order_by(SessionNote.created_at.desc())
        ).all()

        return [_as_dict(row) for row in rows]


def remove_note(note_id: int) -> bool:

    with session_scope() as session:

        result = session.execute(
            delete(SessionNote).where(SessionNote.id == note_id)
        )

        return bool(result.rowcount)


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------

def overview(registry) -> dict:
    """Progress against the registered curriculum.

    Takes the registry rather than importing it, so the database layer does
    not depend on the curriculum and a test can pass a small one.
    """

    recorded = {
        (row["module_slug"], row["lesson_slug"]): row
        for row in lesson_progress()
    }

    modules = []

    total_lessons = 0
    total_completed = 0

    for module in registry.modules():

        completed = 0
        started = 0

        for lesson in module.lessons:

            row = recorded.get((module.slug, lesson.slug))

            if row is None:
                continue

            if row["status"] == STATUS_COMPLETED:
                completed += 1

            elif row["status"] == STATUS_IN_PROGRESS:
                started += 1

        total_lessons += module.lesson_count
        total_completed += completed

        modules.append(
            {
                "module": module.slug,
                "title": module.title,
                "lesson_count": module.lesson_count,
                "completed": completed,
                "in_progress": started,
                "not_started": module.lesson_count - completed - started,
                "percentage": (
                    round(completed / module.lesson_count * 100, 1)
                    if module.lesson_count
                    else 0.0
                ),
            }
        )

    orphans = [
        {"module": module_slug, "lesson": lesson_slug}
        for (module_slug, lesson_slug) in recorded
        if not _is_registered(registry, module_slug, lesson_slug)
    ]

    return {
        "modules": modules,
        "total_lessons": total_lessons,
        "total_completed": total_completed,
        "overall_percentage": (
            round(total_completed / total_lessons * 100, 1)
            if total_lessons
            else 0.0
        ),
        "orphaned_progress": orphans,
        "orphan_note": (
            "Progress rows whose lesson is no longer registered. Reported "
            "rather than deleted, so a renamed slug is visible instead of "
            "silently losing history."
        ),
    }


def _is_registered(registry, module_slug: str, lesson_slug: str) -> bool:

    try:
        registry.lesson(module_slug, lesson_slug)

    except KeyError:
        return False

    return True
