"""The learning database's schema.

Deliberately separate from anything the inference engine touches. The engine
holds no state between calls and this database holds only what a *learner*
did — which lessons were read, which answers were wrong and why, what was
bookmarked. Nothing here is engine runtime state, and the engine never reads
it.

Four tables, and the reason for each:

* ``lesson_progress`` — one row per lesson, so the curriculum sidebar can
  show what is done without scanning an event log.
* ``answer`` — one row per submitted answer, kept rather than aggregated.
  The revision dashboard needs the *history*: that a misconception recurred
  three times across two modules is the useful fact, and an aggregate would
  have thrown it away.
* ``bookmark`` — anything worth returning to, keyed by a free-form target so
  a lesson, a derivation step and a question can all be bookmarked without a
  table each.
* ``session_note`` — the learner's own notes.

Identifiers are the slugs and question ids the rest of the application
already uses, so no row needs a foreign key into the curriculum: the
curriculum is code, it is versioned with the application, and a slug that
disappears leaves an orphan row that the API reports rather than hides.
"""

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """The Learning Lab's own metadata, not shared with the engine."""


class LessonProgress(Base):
    """How far a learner has got with one lesson."""

    __tablename__ = "lesson_progress"
    __table_args__ = (
        UniqueConstraint("module_slug", "lesson_slug", name="uq_lesson"),
        Index("ix_lesson_progress_module", "module_slug"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    module_slug: Mapped[str] = mapped_column(String(128), nullable=False)
    lesson_slug: Mapped[str] = mapped_column(String(128), nullable=False)

    # "not_started", "in_progress", "completed". A plain string rather than a
    # database enum, so adding a state does not need a migration.
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="in_progress"
    )

    # How far through a multi-step derivation the learner reached, so a
    # 12-step walk-through can be resumed where it was left.
    furthest_step: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )

    view_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )

    seconds_spent: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0
    )

    first_viewed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_now
    )

    last_viewed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_now
    )

    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class Answer(Base):
    """One submitted answer, right or wrong.

    Every attempt is kept. The diagnosis tag is stored alongside the answer
    so the revision view can group by *misconception* rather than by
    question: "you have confused the bias with the stored exponent four
    times" is actionable, where "you got four questions wrong" is not.
    """

    __tablename__ = "answer"
    __table_args__ = (
        Index("ix_answer_question", "question_id"),
        Index("ix_answer_module", "module_slug"),
        Index("ix_answer_tag", "diagnosis_tag"),
        Index("ix_answer_submitted", "submitted_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    question_id: Mapped[str] = mapped_column(String(256), nullable=False)
    template: Mapped[str] = mapped_column(String(128), nullable=False)

    module_slug: Mapped[str] = mapped_column(String(128), nullable=False)
    lesson_slug: Mapped[str] = mapped_column(String(128), nullable=False)

    # Stored as text: an answer may be a number, a bit string or a formula,
    # and keeping the learner's literal input is what lets a diagnosis be
    # re-examined later.
    submitted: Mapped[str] = mapped_column(Text, nullable=False)

    correct: Mapped[bool] = mapped_column(Boolean, nullable=False)

    diagnosis_tag: Mapped[str | None] = mapped_column(
        String(64), nullable=True
    )

    # True when the answer was wrong and no known pattern matched it. Worth
    # recording: a cluster of these is a sign the question needs another
    # misconception added.
    unexplained: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )

    submitted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_now
    )


class Bookmark(Base):
    """Something worth coming back to."""

    __tablename__ = "bookmark"
    __table_args__ = (
        UniqueConstraint("target_kind", "target", name="uq_bookmark_target"),
        Index("ix_bookmark_kind", "target_kind"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    # "lesson", "derivation", "question", "format", "reference".
    target_kind: Mapped[str] = mapped_column(String(32), nullable=False)

    # The slug, question id or precision the bookmark points at.
    target: Mapped[str] = mapped_column(String(256), nullable=False)

    label: Mapped[str | None] = mapped_column(String(256), nullable=True)

    note: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_now
    )


class SessionNote(Base):
    """A free-form note, attached to a lesson or standing alone."""

    __tablename__ = "session_note"
    __table_args__ = (Index("ix_session_note_lesson", "lesson_slug"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    lesson_slug: Mapped[str | None] = mapped_column(
        String(128), nullable=True
    )

    body: Mapped[str] = mapped_column(Text, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_now
    )


ALL_TABLES = (LessonProgress, Answer, Bookmark, SessionNote)
