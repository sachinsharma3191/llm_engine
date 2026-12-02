"""A deterministic evaluation corpus, versioned and fingerprinted.

Perplexity is meaningless without knowing what it was measured on, and
"a few prompts" is not a specification. So the corpus below is fixed, carries
a version, and hashes to a digest that is reported with every figure derived
from it. Two runs quoting the same fingerprint measured the same text in the
same order.

What this is not
----------------
**This is not a language-model quality benchmark.** It is a few thousand
characters of hand-written text across ten categories, chosen to exercise
different token distributions — prose, code, JSON, mathematics, non-English
— so that a quantization format which degrades one kind of text and not
another is visible. A real quality claim needs a standard corpus of millions
of tokens, which this deliberately is not and does not pretend to be.

Its purpose is regression testing and smoke benchmarking: it is small enough
to run in a unit test, fixed enough that a change in perplexity means a
change in the engine rather than in the data, and offline, so the default
test suite never reaches the network.

Bringing your own
-----------------
``from_texts`` takes any list of strings, ``from_jsonl`` reads a local file
of ``{"text": ...}`` records, and ``from_text_file`` reads plain text split
on blank lines. A standard corpus such as WikiText-2 can be supplied that
way; nothing here downloads it, and nothing substitutes a different dataset
when a requested one is missing.
"""

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from custom_lllm_infereence_engine.engine.evaluation.windows import (
    corpus_fingerprint,
)

# Bumped whenever a document's text changes. A perplexity from version 1 is
# not comparable with one from version 2, and the version is what makes that
# checkable.
CORPUS_VERSION = 1

CORPUS_ID = "local-v1"


class Category(str, Enum):
    """The kinds of text the corpus covers.

    Categories exist so a format that degrades code but not prose shows it:
    per-category perplexity is reported separately, and a single corpus
    figure would average that away.
    """

    FACTUAL = "factual"
    PROSE = "prose"
    CODE = "code"
    MATHEMATICS = "mathematics"
    DOCUMENTATION = "documentation"
    STRUCTURED = "structured"
    CONVERSATION = "conversation"
    LONG_CONTEXT = "long_context"
    REPETITION = "repetition"
    MULTILINGUAL = "multilingual"


@dataclass(frozen=True)
class Document:
    """One evaluation document."""

    identifier: str
    category: Category
    text: str

    @property
    def characters(self) -> int:
        return len(self.text)

    def as_dict(self) -> dict:
        return {
            "identifier": self.identifier,
            "category": self.category.value,
            "characters": self.characters,
        }


@dataclass(frozen=True)
class Corpus:
    """A fixed, identified collection of documents."""

    identifier: str
    version: int
    documents: tuple[Document, ...]

    description: str = ""

    # Where the text came from, so a borrowed corpus is not mistaken for
    # this one.
    provenance: str = "written for this repository"

    def __post_init__(self):

        if not self.documents:
            raise ValueError(
                f"Corpus {self.identifier!r} has no documents. An empty "
                f"corpus cannot produce a perplexity."
            )

        identifiers = [document.identifier for document in self.documents]

        duplicates = {
            name for name in identifiers if identifiers.count(name) > 1
        }

        if duplicates:
            raise ValueError(
                f"Corpus {self.identifier!r} has duplicate document "
                f"identifiers: {sorted(duplicates)}. Per-document "
                f"perplexity would merge them."
            )

        for document in self.documents:

            if not document.text.strip():
                raise ValueError(
                    f"Document {document.identifier!r} is empty or "
                    f"whitespace only."
                )

    @property
    def texts(self) -> list[str]:
        return [document.text for document in self.documents]

    @property
    def document_count(self) -> int:
        return len(self.documents)

    @property
    def total_characters(self) -> int:
        return sum(document.characters for document in self.documents)

    @property
    def fingerprint(self) -> dict:
        """A digest over the exact text, in order."""

        return corpus_fingerprint(self.texts)

    def categories(self) -> list[str]:
        return sorted({document.category.value for document in self.documents})

    def of_category(self, category: Category | str) -> "Corpus":
        """A sub-corpus of one category."""

        wanted = Category(category)

        selected = tuple(
            document
            for document in self.documents
            if document.category is wanted
        )

        if not selected:
            raise ValueError(
                f"Corpus {self.identifier!r} has no {wanted.value} "
                f"documents. Available: {', '.join(self.categories())}."
            )

        return Corpus(
            identifier=f"{self.identifier}/{wanted.value}",
            version=self.version,
            documents=selected,
            description=f"{self.description} ({wanted.value} only)",
            provenance=self.provenance,
        )

    def first(self, count: int) -> "Corpus":
        """The first ``count`` documents, for a smoke run."""

        if count < 1:
            raise ValueError("count must be at least 1")

        return Corpus(
            identifier=f"{self.identifier}/first-{count}",
            version=self.version,
            documents=self.documents[:count],
            description=self.description,
            provenance=self.provenance,
        )

    def as_dict(self) -> dict:
        return {
            "identifier": self.identifier,
            "version": self.version,
            "description": self.description,
            "provenance": self.provenance,
            "document_count": self.document_count,
            "total_characters": self.total_characters,
            "categories": self.categories(),
            "fingerprint": self.fingerprint,
            "documents": [
                document.as_dict() for document in self.documents
            ],
            "caveat": (
                "A small hand-written corpus for regression testing and "
                "smoke benchmarking. Not a language-model quality "
                "benchmark: perplexities from it describe this text and "
                "nothing broader."
            ),
        }


# ---------------------------------------------------------------------------
# The fixed corpus
# ---------------------------------------------------------------------------

_DOCUMENTS = (
    Document(
        identifier="factual-capitals",
        category=Category.FACTUAL,
        text=(
            "The capital of France is Paris, which sits on the river Seine. "
            "Japan's capital is Tokyo, a city of roughly fourteen million "
            "people. Brazil moved its capital from Rio de Janeiro to "
            "Brasilia in 1960. Australia's capital is Canberra rather than "
            "Sydney, a choice made to settle a rivalry between Sydney and "
            "Melbourne."
        ),
    ),
    Document(
        identifier="factual-science",
        category=Category.FACTUAL,
        text=(
            "Water boils at one hundred degrees Celsius at sea level, and "
            "at a lower temperature as altitude increases, because the "
            "surrounding air pressure falls. The speed of light in a vacuum "
            "is approximately 299,792,458 metres per second. An electron "
            "carries a negative charge and a proton a positive one of equal "
            "magnitude."
        ),
    ),
    Document(
        identifier="prose-narrative",
        category=Category.PROSE,
        text=(
            "The rain had stopped by the time she reached the top of the "
            "hill, and the valley below was the colour of wet slate. She "
            "had walked this path every morning for eleven years, and it "
            "still surprised her how little of it she remembered between "
            "one day and the next. The gate was open. It was always open, "
            "and she closed it anyway, because that was the sort of thing "
            "her father had done."
        ),
    ),
    Document(
        identifier="prose-completion",
        category=Category.PROSE,
        text=(
            "It was the kind of argument that had no beginning anyone could "
            "point to and no ending either, only a long middle in which "
            "both of them said the same four things in a slightly different "
            "order. By the end neither could remember which position they "
            "had started from, and it no longer mattered, because the "
            "positions had long since stopped being the point."
        ),
    ),
    Document(
        identifier="code-python",
        category=Category.CODE,
        text=(
            "def quantize_symmetric(weights, bits):\n"
            "    qmax = (2 ** (bits - 1)) - 1\n"
            "    scale = weights.abs().max() / qmax\n"
            "\n"
            "    if scale == 0:\n"
            "        scale = 1.0\n"
            "\n"
            "    codes = torch.round(weights / scale).clamp(-qmax, qmax)\n"
            "\n"
            "    return codes, scale\n"
            "\n"
            "\n"
            "def dequantize(codes, scale, zero_point=None):\n"
            "    if zero_point is not None:\n"
            "        return (codes - zero_point) * scale\n"
            "\n"
            "    return codes * scale\n"
        ),
    ),
    Document(
        identifier="code-rust",
        category=Category.CODE,
        text=(
            "pub fn pack_nibbles(values: &[u8]) -> Vec<u8> {\n"
            "    let mut packed = Vec::with_capacity((values.len() + 1) / 2);\n"
            "\n"
            "    for pair in values.chunks(2) {\n"
            "        let low = pair[0] & 0x0F;\n"
            "        let high = pair.get(1).copied().unwrap_or(0) & 0x0F;\n"
            "        packed.push(low | (high << 4));\n"
            "    }\n"
            "\n"
            "    packed\n"
            "}\n"
        ),
    ),
    Document(
        identifier="mathematics-reasoning",
        category=Category.MATHEMATICS,
        text=(
            "Suppose a tensor has 1024 channels of 1001 elements each and "
            "is quantized group-wise at a group size of 32. Each channel "
            "needs ceil(1001 / 32) = 32 groups, so there are 32 x 1024 = "
            "32,768 scales. The last group in every channel holds 1001 - "
            "31 x 32 = 9 real elements and 23 padded ones, giving 23 x 1024 "
            "= 23,552 padded elements in total. At four bits a code, those "
            "padded elements raise the effective width from 4.000 bits per "
            "weight to 4.207."
        ),
    ),
    Document(
        identifier="mathematics-proof",
        category=Category.MATHEMATICS,
        text=(
            "Claim: the Jensen-Shannon divergence is bounded above by ln 2. "
            "Proof sketch. Write M for the midpoint distribution. Each term "
            "KL(P || M) is at most ln 2, because M is at least P / 2 "
            "pointwise, so log(P / M) is at most log 2. The same bound holds "
            "for KL(Q || M). The divergence is the average of the two, so it "
            "is at most ln 2, with equality exactly when P and Q have "
            "disjoint support."
        ),
    ),
    Document(
        identifier="documentation-api",
        category=Category.DOCUMENTATION,
        text=(
            "quantize(weights) encodes a tensor and returns a "
            "QuantizedTensor carrying the payload, the scale, and the "
            "original shape and dtype. The payload is one code per weight, "
            "packed two to a byte for the four-bit formats. Raises "
            "TypeError if weights is not a tensor, and ValueError if it is "
            "empty. The input is never modified. Call dequantize to recover "
            "a tensor of the original shape and dtype; the values will "
            "differ from the originals by the format's rounding error."
        ),
    ),
    Document(
        identifier="documentation-guide",
        category=Category.DOCUMENTATION,
        text=(
            "To choose a group size, read the error against the effective "
            "bits per weight rather than the nominal width. Smaller groups "
            "reduce error monotonically and raise metadata cost; the two "
            "cross at a point that depends on the format. For four-bit "
            "formats a group size of 64 is usually the best trade, and at 32 "
            "the scales are already a fifth of the payload."
        ),
    ),
    Document(
        identifier="structured-json",
        category=Category.STRUCTURED,
        text=(
            '{\n'
            '  "precision": "int4",\n'
            '  "granularity": "per_group",\n'
            '  "group_size": 64,\n'
            '  "metrics": {\n'
            '    "relative_l2_percentage": 10.807,\n'
            '    "effective_bits_per_weight": 4.5,\n'
            '    "compression_ratio": 7.111\n'
            '  },\n'
            '  "device": "cpu",\n'
            '  "status": "PASS",\n'
            '  "skipped": [],\n'
            '  "native_acceleration": null\n'
            '}\n'
        ),
    ),
    Document(
        identifier="conversation-short",
        category=Category.CONVERSATION,
        text=(
            "Q: Does quantizing to four bits make inference faster?\n"
            "A: Not in this engine. The weights are stored compressed and "
            "decoded back to float32 before any arithmetic, so the saving "
            "is memory, not time.\n"
            "Q: Then why measure latency at all?\n"
            "A: To know what the conversion itself costs, and to see when "
            "the software path is the bottleneck.\n"
        ),
    ),
    Document(
        identifier="conversation-support",
        category=Category.CONVERSATION,
        text=(
            "User: My perplexity went down after quantizing. Is that a bug?\n"
            "Assistant: Probably not. Rounding can help by chance, "
            "especially on a short corpus. Check whether the token counts "
            "match between the two runs first; if they differ, the "
            "comparison is measuring different text rather than different "
            "quality.\n"
        ),
    ),
    Document(
        identifier="long-context-architecture",
        category=Category.LONG_CONTEXT,
        text=(
            "A transformer decoder layer holds seven weight matrices worth "
            "quantizing: the four attention projections and the three MLP "
            "projections. In a grouped-query model the key and value "
            "projections are narrower than the query projection, because "
            "several query heads share each key-value head, which is what "
            "shrinks the cache. The embedding and the language-model head "
            "are frequently tied, so they are one tensor under two names; a "
            "parameter count that lists both without noticing the tie "
            "overstates the model. Normalization scales are vectors, so "
            "there is no channel axis to scale along, and they are tiny and "
            "numerically sensitive, which is why a default policy leaves "
            "them alone. Biases are vectors too. What remains is the "
            "matrices, and they are where almost all the parameters and "
            "almost all the arithmetic live. Quantizing them per-channel "
            "rather than per-tensor confines an outlier to its own channel, "
            "and quantizing them group-wise confines it further still, at a "
            "metadata cost that grows as the groups shrink. The right group "
            "size is an empirical question and depends on the format's "
            "width and on how heavy the weight distribution's tails are."
        ),
    ),
    Document(
        identifier="repetition-pattern",
        category=Category.REPETITION,
        text=(
            "the quick brown fox jumps over the lazy dog. "
            "the quick brown fox jumps over the lazy dog. "
            "the quick brown fox jumps over the lazy dog. "
            "the quick brown fox jumps over the lazy dog. "
            "the quick brown fox jumps over the lazy dog. "
            "the quick brown fox jumps over the lazy dog."
        ),
    ),
    Document(
        identifier="repetition-structured",
        category=Category.REPETITION,
        text=(
            "item 1: value\nitem 2: value\nitem 3: value\nitem 4: value\n"
            "item 5: value\nitem 6: value\nitem 7: value\nitem 8: value\n"
            "item 9: value\nitem 10: value\nitem 11: value\n"
            "item 12: value\n"
        ),
    ),
    Document(
        identifier="multilingual-european",
        category=Category.MULTILINGUAL,
        text=(
            "La capitale de la France est Paris. Die Hauptstadt von "
            "Deutschland ist Berlin. La capital de Espana es Madrid. "
            "A capital de Portugal e Lisboa. De hoofdstad van Nederland is "
            "Amsterdam."
        ),
    ),
    Document(
        identifier="multilingual-mixed",
        category=Category.MULTILINGUAL,
        text=(
            "量子化は重みを小さく保つための手法です。 "
            "Quantization keeps the weights small. "
            "Квантование уменьшает размер весов. "
            "التكميم يقلل حجم الأوزان."
        ),
    ),
)


LOCAL_CORPUS = Corpus(
    identifier=CORPUS_ID,
    version=CORPUS_VERSION,
    documents=_DOCUMENTS,
    description=(
        "Hand-written offline corpus covering ten text categories, for "
        "regression tests and smoke benchmarks"
    ),
)


def local_corpus() -> Corpus:
    """The fixed corpus. Offline, deterministic, versioned."""

    return LOCAL_CORPUS


def smoke_corpus() -> Corpus:
    """A four-document slice, for the fastest useful run."""

    return Corpus(
        identifier=f"{CORPUS_ID}/smoke",
        version=CORPUS_VERSION,
        documents=(
            _DOCUMENTS[0],
            _DOCUMENTS[4],
            _DOCUMENTS[10],
            _DOCUMENTS[14],
        ),
        description="One factual, one code, one JSON, one repetitive document",
    )


# ---------------------------------------------------------------------------
# Bringing your own
# ---------------------------------------------------------------------------

def from_texts(
    texts,
    identifier: str = "custom",
    category: Category | str = Category.PROSE,
    version: int = 0,
) -> Corpus:
    """A corpus from in-memory strings.

    Version 0 marks a corpus whose content this repository does not control,
    so a figure from it is not comparable with one from the local corpus.
    """

    wanted = Category(category)

    documents = tuple(
        Document(
            identifier=f"{identifier}-{index}",
            category=wanted,
            text=text,
        )
        for index, text in enumerate(texts)
    )

    return Corpus(
        identifier=identifier,
        version=version,
        documents=documents,
        description="supplied by the caller",
        provenance="caller-supplied; content not controlled by this repository",
    )


def from_jsonl(
    path: Path | str,
    text_field: str = "text",
    identifier: str | None = None,
    max_documents: int | None = None,
) -> Corpus:
    """A corpus from a local JSONL file of records.

    Reads text and nothing else. A document's content is never evaluated,
    executed or interpolated: it is tokenized and scored, which is the only
    thing that should ever happen to an untrusted evaluation document.
    """

    resolved = Path(path).expanduser()

    if not resolved.is_file():
        raise ValueError(
            f"{resolved} is not a file. Nothing is downloaded and no other "
            f"dataset is substituted when a requested one is missing."
        )

    texts: list[str] = []

    with open(resolved, "r", encoding="utf-8") as handle:

        for number, line in enumerate(handle, start=1):

            stripped = line.strip()

            if not stripped:
                continue

            try:
                record = json.loads(stripped)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{resolved}:{number} is not valid JSON: {error}"
                ) from None

            if not isinstance(record, dict):
                raise ValueError(
                    f"{resolved}:{number} is not a JSON object."
                )

            if text_field not in record:
                raise ValueError(
                    f"{resolved}:{number} has no {text_field!r} field; it "
                    f"has {sorted(record)}."
                )

            text = record[text_field]

            if not isinstance(text, str):
                raise ValueError(
                    f"{resolved}:{number} field {text_field!r} is "
                    f"{type(text).__name__}, not a string."
                )

            if text.strip():
                texts.append(text)

            if max_documents is not None and len(texts) >= max_documents:
                break

    if not texts:
        raise ValueError(
            f"{resolved} yielded no non-empty documents."
        )

    return from_texts(
        texts,
        identifier=identifier or f"jsonl:{resolved.name}",
    )


def from_text_file(
    path: Path | str,
    identifier: str | None = None,
    max_documents: int | None = None,
) -> Corpus:
    """A corpus from a plain-text file, split on blank lines."""

    resolved = Path(path).expanduser()

    if not resolved.is_file():
        raise ValueError(
            f"{resolved} is not a file. Nothing is downloaded."
        )

    content = resolved.read_text(encoding="utf-8")

    blocks = [
        block.strip()
        for block in content.split("\n\n")
        if block.strip()
    ]

    if not blocks:
        raise ValueError(f"{resolved} is empty.")

    if max_documents is not None:
        blocks = blocks[:max_documents]

    return from_texts(
        blocks, identifier=identifier or f"text:{resolved.name}"
    )


def describe_available() -> dict:
    """What corpora exist without a download, and what is not provided."""

    return {
        "built_in": [
            local_corpus().as_dict(),
            smoke_corpus().as_dict(),
        ],
        "caller_supplied": [
            "from_texts(list_of_strings)",
            "from_jsonl(path, text_field='text')",
            "from_text_file(path)",
        ],
        "not_provided": (
            "No standard corpus is bundled or downloaded. WikiText-2 and "
            "similar can be supplied through from_jsonl or from_text_file, "
            "with the dataset's own identifier and revision recorded by the "
            "caller. Nothing here substitutes a different dataset when a "
            "requested one is unavailable."
        ),
    }
