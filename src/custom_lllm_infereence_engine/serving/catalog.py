"""Models the engine is known to load, with what has actually been checked.

``tested`` means the model has loaded and generated in this repository's test
runs. ``architecture`` is the Hugging Face model type. Only the decoder families
below are supported. Tensor parallel is Llama-family only. Any other entry is
loadable in principle, but unverified until a run record says otherwise.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelEntry:
    model_id: str
    architecture: str
    params_billion: float
    chat: bool  # instruction-tuned: use the chat endpoint
    gated: bool  # needs an HF_TOKEN with the license accepted
    tested: bool
    note: str = ""


CATALOG: tuple[ModelEntry, ...] = (
    ModelEntry(
        "Qwen/Qwen2.5-0.5B",
        "qwen2",
        0.5,
        chat=False,
        gated=False,
        tested=True,
        note="base model; the original default",
    ),
    ModelEntry(
        "Qwen/Qwen2.5-0.5B-Instruct", "qwen2", 0.5, chat=True, gated=False, tested=False
    ),
    ModelEntry(
        "Qwen/Qwen2.5-1.5B-Instruct", "qwen2", 1.5, chat=True, gated=False, tested=False
    ),
    ModelEntry(
        "Qwen/Qwen2.5-3B-Instruct", "qwen2", 3.0, chat=True, gated=False, tested=False
    ),
    ModelEntry(
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        "llama",
        0.36,
        chat=True,
        gated=False,
        tested=False,
    ),
    ModelEntry(
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "llama",
        1.1,
        chat=True,
        gated=False,
        tested=False,
    ),
    ModelEntry(
        "microsoft/Phi-3.5-mini-instruct",
        "phi3",
        3.8,
        chat=True,
        gated=False,
        tested=False,
    ),
    ModelEntry(
        "mistralai/Mistral-7B-Instruct-v0.3",
        "mistral",
        7.2,
        chat=True,
        gated=False,
        tested=False,
        note="needs about 15 GB in fp16",
    ),
    ModelEntry(
        "meta-llama/Llama-3.2-1B-Instruct",
        "llama",
        1.2,
        chat=True,
        gated=True,
        tested=False,
        note="accept the license on the Hub, then set HF_TOKEN",
    ),
    ModelEntry(
        "meta-llama/Llama-3.2-3B-Instruct",
        "llama",
        3.2,
        chat=True,
        gated=True,
        tested=False,
        note="accept the license on the Hub, then set HF_TOKEN",
    ),
)


def find(model_id: str) -> ModelEntry | None:
    return next((entry for entry in CATALOG if entry.model_id == model_id), None)
