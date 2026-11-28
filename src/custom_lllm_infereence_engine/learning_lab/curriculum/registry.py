"""The module and lesson registry.

A registry rather than a hardcoded list, because this grows: when a
curriculum topic is completed in the engine, a module or lesson is
*registered* here and the API, the progress tracking and the practice engine
pick it up without being touched. That is the extension path §17 of the
integration brief asks for, and the one thing the design must not make hard.

An important boundary, stated here because this is where it would be easiest
to blur: **the eight modules below are a presentation layer.** They are not a
replacement curriculum and they do not renumber anything. Each module names
the engine curriculum topics it draws on, and a module existing says only
that the engine's implementation of those topics can be explored — never that
a production inference capability exists. The engine's own
IMPLEMENTATION_TRACKER is the authority on that, and the Learning Lab tracks
its own coverage separately.
"""

from dataclasses import dataclass, field
from enum import Enum


class ModuleStatus(str, Enum):
    """How complete a learning module is."""

    # Lessons, demonstrations, derivations and practice all present.
    COMPLETE = "complete"

    # Usable, with some part still to come.
    PARTIAL = "partial"

    # Registered so the curriculum shows where it will go.
    PLANNED = "planned"


class LessonKind(str, Enum):
    """What a lesson is made of, which decides how the frontend renders it."""

    # Prose and mathematics, no execution.
    CONCEPT = "concept"

    # A step-by-step derivation the reader walks through.
    DERIVATION = "derivation"

    # An interactive demonstration backed by the engine.
    DEMONSTRATION = "demonstration"

    # A side-by-side comparison.
    COMPARISON = "comparison"

    # Reference material: tables, specifications, capability matrices.
    REFERENCE = "reference"


@dataclass(frozen=True)
class Lesson:
    """One unit of study."""

    slug: str
    title: str
    kind: LessonKind

    # One sentence: what the reader will be able to do afterwards.
    objective: str

    # The API path that supplies this lesson's data, if any.
    endpoint: str | None = None

    # Engine curriculum identifiers this draws on. Never renumbered.
    engine_topics: tuple[str, ...] = field(default_factory=tuple)

    # Which engine modules supply the numbers, for a reader who wants to
    # read the implementation rather than the lesson.
    engine_sources: tuple[str, ...] = field(default_factory=tuple)

    # Slugs that should be read first.
    prerequisites: tuple[str, ...] = field(default_factory=tuple)

    estimated_minutes: int = 10

    def as_dict(self) -> dict:
        return {
            "slug": self.slug,
            "title": self.title,
            "kind": self.kind.value,
            "objective": self.objective,
            "endpoint": self.endpoint,
            "engine_topics": list(self.engine_topics),
            "engine_sources": list(self.engine_sources),
            "prerequisites": list(self.prerequisites),
            "estimated_minutes": self.estimated_minutes,
        }


@dataclass(frozen=True)
class Module:
    """A group of lessons about one subject."""

    slug: str
    title: str
    order: int

    summary: str

    # Why this subject is worth the reader's time, in engineering terms.
    motivation: str

    status: ModuleStatus
    lessons: tuple[Lesson, ...]

    engine_topics: tuple[str, ...] = field(default_factory=tuple)

    @property
    def lesson_count(self) -> int:
        return len(self.lessons)

    @property
    def estimated_minutes(self) -> int:
        return sum(lesson.estimated_minutes for lesson in self.lessons)

    def lesson(self, slug: str) -> Lesson:

        for lesson in self.lessons:
            if lesson.slug == slug:
                return lesson

        raise KeyError(
            f"{self.slug} has no lesson {slug!r}; it has "
            f"{', '.join(lesson.slug for lesson in self.lessons)}"
        )

    def as_dict(self, include_lessons: bool = True) -> dict:

        described = {
            "slug": self.slug,
            "title": self.title,
            "order": self.order,
            "summary": self.summary,
            "motivation": self.motivation,
            "status": self.status.value,
            "lesson_count": self.lesson_count,
            "estimated_minutes": self.estimated_minutes,
            "engine_topics": list(self.engine_topics),
        }

        if include_lessons:
            described["lessons"] = [
                lesson.as_dict() for lesson in self.lessons
            ]

        return described


class Registry:
    """The modules, in order, looked up by slug."""

    def __init__(self, modules: tuple[Module, ...] = ()):
        self._modules: dict[str, Module] = {}

        for module in sorted(modules, key=lambda item: item.order):
            self.register(module)

    def register(self, module: Module) -> None:
        """Add a module. The extension point for a new subject."""

        if module.slug in self._modules:
            raise ValueError(
                f"A module with slug {module.slug!r} is already registered"
            )

        duplicates = [
            lesson.slug
            for lesson in module.lessons
            if sum(
                1
                for other in module.lessons
                if other.slug == lesson.slug
            )
            > 1
        ]

        if duplicates:
            raise ValueError(
                f"{module.slug} has duplicate lesson slugs: "
                f"{sorted(set(duplicates))}"
            )

        self._modules[module.slug] = module

    def modules(self) -> list[Module]:
        return sorted(self._modules.values(), key=lambda item: item.order)

    def module(self, slug: str) -> Module:

        try:
            return self._modules[slug]

        except KeyError:
            raise KeyError(
                f"Unknown module {slug!r}; registered modules are "
                f"{', '.join(sorted(self._modules))}"
            ) from None

    def lesson(self, module_slug: str, lesson_slug: str) -> Lesson:
        return self.module(module_slug).lesson(lesson_slug)

    def all_lessons(self) -> list[tuple[Module, Lesson]]:
        return [
            (module, lesson)
            for module in self.modules()
            for lesson in module.lessons
        ]

    def find_lesson(self, lesson_slug: str) -> tuple[Module, Lesson]:
        """Locate a lesson without knowing its module."""

        for module, lesson in self.all_lessons():
            if lesson.slug == lesson_slug:
                return module, lesson

        raise KeyError(f"No lesson has slug {lesson_slug!r}")

    def validate(self) -> list[str]:
        """Check the registry's internal references.

        Returns the problems found rather than raising, so a partially
        registered curriculum is still usable and the gaps are reportable.
        """

        problems = []

        known = {lesson.slug for _module, lesson in self.all_lessons()}

        for module, lesson in self.all_lessons():

            for prerequisite in lesson.prerequisites:

                if prerequisite not in known:
                    problems.append(
                        f"{module.slug}/{lesson.slug} requires "
                        f"{prerequisite!r}, which is not registered"
                    )

        orders = [module.order for module in self.modules()]

        if len(set(orders)) != len(orders):
            problems.append("Two modules share an order")

        return problems

    def as_dict(self, include_lessons: bool = False) -> dict:
        return {
            "modules": [
                module.as_dict(include_lessons) for module in self.modules()
            ],
            "module_count": len(self._modules),
            "lesson_count": len(self.all_lessons()),
            "total_estimated_minutes": sum(
                module.estimated_minutes for module in self.modules()
            ),
            "boundary_note": (
                "These modules are a presentation layer over the engine. A "
                "module being complete means its subject can be explored, "
                "not that a production inference capability exists. The "
                "engine's own curriculum numbering is unchanged and is "
                "tracked in docs/IMPLEMENTATION_TRACKER.md."
            ),
        }
