"""The curriculum: modules and lessons."""

from fastapi import APIRouter, HTTPException

from custom_lllm_infereence_engine.learning_lab.curriculum.lessons import (
    REGISTRY,
)

router = APIRouter(tags=["curriculum"])


@router.get("/modules")
def modules(include_lessons: bool = False) -> dict:
    """Every registered module, in study order."""

    return REGISTRY.as_dict(include_lessons=include_lessons)


@router.get("/modules/{module_slug}")
def module(module_slug: str) -> dict:
    """One module, with its lessons."""

    try:
        return REGISTRY.module(module_slug).as_dict(include_lessons=True)

    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from None


@router.get("/lessons")
def lessons(module: str | None = None) -> dict:
    """Every lesson, or one module's."""

    if module is not None:

        try:
            found = REGISTRY.module(module)

        except KeyError as error:
            raise HTTPException(
                status_code=404, detail=str(error)
            ) from None

        pairs = [(found, lesson) for lesson in found.lessons]

    else:
        pairs = REGISTRY.all_lessons()

    return {
        "lessons": [
            {**lesson.as_dict(), "module": owner.slug}
            for owner, lesson in pairs
        ],
        "count": len(pairs),
    }


@router.get("/lessons/{module_slug}/{lesson_slug}")
def lesson(module_slug: str, lesson_slug: str) -> dict:
    """One lesson, with its module and its prerequisites resolved."""

    try:
        owner = REGISTRY.module(module_slug)
        found = owner.lesson(lesson_slug)

    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from None

    prerequisites = []

    for slug in found.prerequisites:

        try:
            prerequisite_module, prerequisite = REGISTRY.find_lesson(slug)

        except KeyError:
            prerequisites.append({"slug": slug, "registered": False})
            continue

        prerequisites.append(
            {
                "slug": slug,
                "registered": True,
                "title": prerequisite.title,
                "module": prerequisite_module.slug,
            }
        )

    return {
        **found.as_dict(),
        "module": owner.as_dict(include_lessons=False),
        "resolved_prerequisites": prerequisites,
    }
