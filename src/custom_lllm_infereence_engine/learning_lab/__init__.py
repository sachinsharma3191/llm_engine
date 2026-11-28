"""The Inference Engineering Learning Lab: an educational layer over the engine.

This package is a *presentation* layer. Every number it reports is produced by
``custom_lllm_infereence_engine.engine`` or derived from a format
specification the engine already owns; nothing here is a second production
implementation of a codec, a quantizer or a metric.

Dependency direction
--------------------
The engine must never import this package, and nothing here may be needed to
use the engine. Importing ``custom_lllm_infereence_engine.engine`` therefore
pulls in no FastAPI, no SQLAlchemy and no web dependency at all, and this
module deliberately imports nothing at package level so that
``import custom_lllm_infereence_engine.learning_lab`` cannot drag the web
stack in either. Ask for what you need:

    from custom_lllm_infereence_engine.learning_lab.adapters import formats
    from custom_lllm_infereence_engine.learning_lab.main import create_app

The adapters under ``adapters/`` depend only on the engine, torch and the
standard library, so the numerical layer is importable and testable without
installing the ``learning-lab`` extra.

What "educational" means here
-----------------------------
The engine answers *what* a format does. This package answers *why*, by
showing the intermediate values an engineer would work through by hand: the
bit fields, the bias derivation, the significand sum, the substitution into
the floating-point formula. Where the engine does not expose an intermediate
value, an adapter derives it in exact integer or rational arithmetic and then
**checks the result against the engine or against torch**, so a derivation
that disagrees with the implementation is a test failure rather than a
plausible-looking lesson.

Adding an educational demonstration does not mean the corresponding
production inference capability exists. The engine's own curriculum tracker
is the authority on that; this package tracks its own coverage separately.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
