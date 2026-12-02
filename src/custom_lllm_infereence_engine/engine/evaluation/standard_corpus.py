"""Optional standard-corpus support for perplexity evaluation.

The local corpus in :mod:`corpus` is a regression fixture: a few thousand
characters, fixed and offline. It is the right thing to measure a code change
against and the wrong thing to quote as a quality figure. A number anyone else
can check needs a corpus anyone else can obtain, which means a published
dataset such as WikiText-2.

Three rules shape this module.

**Nothing is downloaded unless asked.** ``allow_download`` defaults to False
and the request is refused without it. The default test suite therefore never
reaches the network, and a benchmark cannot acquire a dataset as a side effect
of running.

**Nothing is substituted.** If ``datasets`` is not installed, or the requested
dataset, configuration, split or revision cannot be read, the call raises. It
never falls back to the local corpus, to a different split, or to a cached
copy of something else. A perplexity attributed to WikiText-2 that was in fact
measured on eighteen hand-written paragraphs is worse than no perplexity.

**What was measured is recorded.** The dataset name, configuration, split,
revision, the ``datasets`` library version, that library's own fingerprint
where it exposes one, the document-boundary rule, the selection limits and a
SHA-256 digest over the exact text in order all travel with the result. Two
runs quoting the same digest measured the same tokens; two quoting different
digests are not comparable, whatever the dataset name says.

Document boundaries
-------------------
A perplexity depends on where documents start, because the first token of a
document has no preceding context and is never scored. WikiText-2's raw test
split is a stream of lines, not records, so the rule has to be chosen rather
than assumed, and it is reported with the result:

``RECORD``
    One dataset record, one document. Honest for a dataset of real documents;
    for WikiText it produces thousands of one-line fragments.
``BLANK_LINE``
    Records joined, then split where a blank line falls.
``HEADING``
    Split at WikiText's own top-level ``= Title =`` markers, which is what the
    corpus itself treats as an article boundary. Sub-headings (``= = x = =``)
    stay inside their article.
``STREAM``
    The whole split as one document, the convention most published WikiText
    perplexities follow. Scores the most tokens and crosses article
    boundaries, which is a property of the protocol, not a defect to hide.

Evaluation text is data
-----------------------
Documents are tokenized and scored. Their content is never executed,
evaluated, imported or interpolated into anything, including when the corpus
is a dataset of source code.
"""

import importlib
import os
import re
from dataclasses import dataclass
from enum import Enum

from custom_lllm_infereence_engine.engine.evaluation.corpus import (
    Category,
    Corpus,
    Document,
)


class BoundaryRule(str, Enum):
    """How a stream of dataset records becomes documents."""

    RECORD = "record"
    BLANK_LINE = "blank_line"
    HEADING = "heading"
    STREAM = "stream"


# A top-level WikiText heading: exactly one "=" each side. Sub-headings have
# two or more and belong to the article they sit in.
_HEADING = re.compile(r"^ = ([^=].*?) = $")


@dataclass(frozen=True)
class StandardDataset:
    """A dataset this module knows how to read."""

    key: str
    dataset: str
    configuration: str | None
    default_split: str
    text_field: str
    default_boundary: BoundaryRule
    category: Category
    note: str

    def as_dict(self) -> dict:
        return {
            "key": self.key,
            "dataset": self.dataset,
            "configuration": self.configuration,
            "default_split": self.default_split,
            "text_field": self.text_field,
            "default_boundary": self.default_boundary.value,
            "category": self.category.value,
            "note": self.note,
        }


KNOWN_DATASETS: dict[str, StandardDataset] = {
    "wikitext-2-raw": StandardDataset(
        key="wikitext-2-raw",
        dataset="wikitext",
        configuration="wikitext-2-raw-v1",
        default_split="test",
        text_field="text",
        default_boundary=BoundaryRule.HEADING,
        category=Category.PROSE,
        note=(
            "The raw (un-tokenized, case-preserving) WikiText-2 test split, "
            "the usual reference corpus for quantization perplexity. Raw "
            "rather than the pre-tokenized variant because the engine's own "
            "tokenizer must do the tokenizing for the number to mean "
            "anything about this engine."
        ),
    ),
    "wikitext-103-raw": StandardDataset(
        key="wikitext-103-raw",
        dataset="wikitext",
        configuration="wikitext-103-raw-v1",
        default_split="test",
        text_field="text",
        default_boundary=BoundaryRule.HEADING,
        category=Category.PROSE,
        note=(
            "WikiText-103's test split. The same text as WikiText-2's test "
            "split in most releases; the training splits differ, which "
            "matters for training and not for evaluation."
        ),
    ),
}


@dataclass(frozen=True)
class StandardCorpusRequest:
    """What to read, and the explicit permission to read it."""

    key: str = "wikitext-2-raw"
    split: str | None = None
    revision: str | None = None
    boundary: BoundaryRule | str | None = None

    max_documents: int | None = None
    max_characters: int | None = None
    minimum_characters: int = 1

    # Downloading is opt-in. Without this the request is refused rather than
    # quietly reaching the network from inside a benchmark or a test.
    allow_download: bool = False

    def __post_init__(self):

        if self.key not in KNOWN_DATASETS:
            raise ValueError(
                f"Unknown standard corpus {self.key!r}. Known: "
                f"{', '.join(sorted(KNOWN_DATASETS))}. A dataset that is not "
                f"listed can be supplied as a local file through "
                f"corpus.from_jsonl or corpus.from_text_file; nothing here "
                f"guesses at an unlisted dataset's layout."
            )

        for name in ("max_documents", "max_characters"):

            value = getattr(self, name)

            if value is not None and value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")

        if self.minimum_characters < 1:
            raise ValueError(
                f"minimum_characters must be at least 1, got "
                f"{self.minimum_characters}"
            )

        if self.boundary is not None:
            # Raises for an unknown rule, at construction rather than after a
            # download.
            BoundaryRule(self.boundary)

    @property
    def dataset(self) -> StandardDataset:
        return KNOWN_DATASETS[self.key]

    @property
    def resolved_split(self) -> str:
        return self.split or self.dataset.default_split

    @property
    def resolved_boundary(self) -> BoundaryRule:

        if self.boundary is None:
            return self.dataset.default_boundary

        return BoundaryRule(self.boundary)

    def identifier(self) -> str:
        """A name that states everything that changes the number."""

        parts = [self.dataset.dataset]

        if self.dataset.configuration:
            parts.append(f"/{self.dataset.configuration}")

        parts.append(f":{self.resolved_split}")

        if self.revision:
            parts.append(f"@{self.revision}")

        parts.append(f"#{self.resolved_boundary.value}")

        return "".join(parts)

    def as_dict(self) -> dict:
        return {
            "key": self.key,
            "dataset": self.dataset.dataset,
            "configuration": self.dataset.configuration,
            "split": self.resolved_split,
            "revision": self.revision,
            "boundary": self.resolved_boundary.value,
            "max_documents": self.max_documents,
            "max_characters": self.max_characters,
            "minimum_characters": self.minimum_characters,
            "allow_download": self.allow_download,
            "identifier": self.identifier(),
        }


@dataclass(frozen=True)
class StandardCorpusResult:
    """The corpus, and everything needed to say what it was."""

    corpus: Corpus
    request: StandardCorpusRequest

    records_read: int
    documents_kept: int
    documents_discarded: int
    characters_kept: int

    truncated: bool
    truncation_reason: str | None

    library_version: str | None = None
    dataset_fingerprint: str | None = None
    offline_mode: bool = False

    def as_dict(self) -> dict:
        return {
            "request": self.request.as_dict(),
            "corpus": self.corpus.as_dict(),
            "records_read": self.records_read,
            "documents_kept": self.documents_kept,
            "documents_discarded": self.documents_discarded,
            "characters_kept": self.characters_kept,
            "truncated": self.truncated,
            "truncation_reason": self.truncation_reason,
            "datasets_library_version": self.library_version,
            "dataset_fingerprint": self.dataset_fingerprint,
            "offline_mode": self.offline_mode,
            "comparability": (
                "Perplexities are comparable only across runs that share the "
                "content digest, the boundary rule, the tokenizer and the "
                "context length and stride. Matching dataset names are not "
                "enough: selection limits and boundary rules change which "
                "tokens are scored and therefore change the number."
            ),
        }


# ---------------------------------------------------------------------------
# Records to documents. Pure, and the part worth testing exhaustively.
# ---------------------------------------------------------------------------

def _heading_blocks(lines):
    """Split WikiText lines at top-level headings.

    Text before the first heading is kept as its own block rather than
    discarded: dropping it would silently remove tokens from the corpus.
    """

    blocks: list[list[str]] = []
    current: list[str] = []

    for line in lines:

        if _HEADING.match(line) and current:
            blocks.append(current)
            current = [line]

        else:
            current.append(line)

    if current:
        blocks.append(current)

    return ["\n".join(block) for block in blocks]


def _blocks_for(texts, rule: BoundaryRule):
    """The raw blocks one boundary rule produces from dataset records."""

    if rule is BoundaryRule.RECORD:
        return list(texts)

    if rule is BoundaryRule.STREAM:
        return ["".join(texts)]

    if rule is BoundaryRule.BLANK_LINE:
        return "".join(texts).split("\n\n")

    joined = "".join(texts)

    return _heading_blocks(joined.split("\n"))


def documents_from_records(
    texts,
    rule: BoundaryRule | str,
    identifier: str,
    category: Category | str = Category.PROSE,
    max_documents: int | None = None,
    max_characters: int | None = None,
    minimum_characters: int = 1,
):
    """Apply a boundary rule and the selection limits.

    Selection is the dataset's own order, truncated. There is no sampling and
    no seed, because a shuffled selection would make the corpus depend on a
    random state that a digest cannot express.

    Returns the documents and a report of what was kept, dropped and cut, so a
    caller can say how much of the split was actually scored.
    """

    rule = BoundaryRule(rule)
    wanted = Category(category)

    blocks = _blocks_for(texts, rule)

    documents: list[Document] = []

    discarded = 0
    characters = 0

    truncated = False
    reason: str | None = None

    for block in blocks:

        text = block.strip()

        if len(text) < minimum_characters:
            discarded += 1
            continue

        if (
            max_characters is not None
            and characters + len(text) > max_characters
        ):
            truncated = True
            reason = (
                f"stopped at max_characters={max_characters} with "
                f"{characters} characters kept"
            )
            break

        documents.append(
            Document(
                identifier=f"{identifier}-{len(documents):05d}",
                category=wanted,
                text=text,
            )
        )

        characters += len(text)

        if max_documents is not None and len(documents) >= max_documents:
            truncated = True
            reason = f"stopped at max_documents={max_documents}"
            break

    return tuple(documents), {
        "blocks": len(blocks),
        "kept": len(documents),
        "discarded": discarded,
        "characters": characters,
        "truncated": truncated,
        "truncation_reason": reason,
    }


# ---------------------------------------------------------------------------
# Reading the dataset
# ---------------------------------------------------------------------------

def _offline() -> bool:
    """Whether the environment has asked the hub libraries to stay offline."""

    for name in ("HF_DATASETS_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):

        value = os.environ.get(name, "")

        if value.strip().lower() in {"1", "true", "yes", "on"}:
            return True

    return False


def _hugging_face_reader(request: StandardCorpusRequest):
    """Read a split through ``datasets``, or say precisely why not."""

    try:
        library = importlib.import_module("datasets")

    except ImportError:
        raise RuntimeError(
            "The datasets library is not installed, so "
            f"{request.identifier()} cannot be read. Install it with "
            "'uv add --optional evaluation datasets' or supply the split as "
            "a local file through corpus.from_jsonl or "
            "corpus.from_text_file. No other dataset is substituted."
        ) from None

    dataset = request.dataset

    arguments = {"split": request.resolved_split}

    if dataset.configuration:
        arguments["name"] = dataset.configuration

    if request.revision:
        arguments["revision"] = request.revision

    try:
        split = library.load_dataset(dataset.dataset, **arguments)

    except Exception as error:
        raise RuntimeError(
            f"Could not read {request.identifier()}: "
            f"{type(error).__name__}: {error}. Nothing is substituted when a "
            f"requested dataset, configuration, split or revision is "
            f"unavailable."
        ) from None

    if dataset.text_field not in split.column_names:
        raise RuntimeError(
            f"{request.identifier()} has no {dataset.text_field!r} column; "
            f"it has {sorted(split.column_names)}."
        )

    texts = [
        value if isinstance(value, str) else ""
        for value in split[dataset.text_field]
    ]

    fingerprint = getattr(split, "_fingerprint", None)

    return texts, {
        "library_version": getattr(library, "__version__", None),
        "dataset_fingerprint": fingerprint,
    }


def load_standard_corpus(
    request: StandardCorpusRequest | None = None,
    reader=None,
) -> StandardCorpusResult:
    """Read a published split as a :class:`Corpus`.

    ``reader`` exists so the boundary rules, limits and metadata handling can
    be tested against supplied records without a download; the default reads
    through ``datasets``.
    """

    request = request or StandardCorpusRequest()

    if not request.allow_download:
        raise RuntimeError(
            f"Reading {request.identifier()} needs allow_download=True. "
            f"Datasets are never fetched implicitly: the default test suite "
            f"and the smoke benchmark stay offline, and a run that quotes a "
            f"standard corpus had to ask for it."
        )

    texts, metadata = (reader or _hugging_face_reader)(request)

    if not texts:
        raise RuntimeError(
            f"{request.identifier()} yielded no records. An empty split "
            f"cannot produce a perplexity, and the local corpus is not used "
            f"in its place."
        )

    documents, report = documents_from_records(
        texts,
        rule=request.resolved_boundary,
        identifier=request.key,
        category=request.dataset.category,
        max_documents=request.max_documents,
        max_characters=request.max_characters,
        minimum_characters=request.minimum_characters,
    )

    if not documents:
        raise RuntimeError(
            f"{request.identifier()} produced no document of at least "
            f"{request.minimum_characters} characters under the "
            f"{request.resolved_boundary.value} boundary rule, from "
            f"{report['blocks']} blocks. Nothing is substituted."
        )

    corpus = Corpus(
        identifier=request.identifier(),
        # Version 0 marks text this repository does not control: its content
        # is the dataset's to change, and the digest is what pins it.
        version=0,
        documents=documents,
        description=(
            f"{request.dataset.dataset} "
            f"{request.dataset.configuration or ''} "
            f"{request.resolved_split} split, "
            f"{request.resolved_boundary.value} boundaries"
        ).replace("  ", " "),
        provenance=(
            f"Hugging Face dataset {request.dataset.dataset}"
            f"{'/' + request.dataset.configuration if request.dataset.configuration else ''}"
            f", split {request.resolved_split}"
            f", revision {request.revision or 'unpinned'}"
            f". Content not controlled by this repository."
        ),
    )

    return StandardCorpusResult(
        corpus=corpus,
        request=request,
        records_read=len(texts),
        documents_kept=report["kept"],
        documents_discarded=report["discarded"],
        characters_kept=report["characters"],
        truncated=report["truncated"],
        truncation_reason=report["truncation_reason"],
        library_version=metadata.get("library_version"),
        dataset_fingerprint=metadata.get("dataset_fingerprint"),
        offline_mode=_offline(),
    )


def describe_standard() -> dict:
    """What can be read, and under what conditions."""

    return {
        "datasets": [
            dataset.as_dict() for dataset in KNOWN_DATASETS.values()
        ],
        "boundary_rules": [rule.value for rule in BoundaryRule],
        "opt_in": (
            "allow_download=True is required. Nothing is fetched implicitly, "
            "and the default test suite never reaches the network."
        ),
        "no_substitution": (
            "An unavailable dataset, configuration, split or revision raises. "
            "The local corpus is never used in place of a requested standard "
            "corpus."
        ),
        "dependency": (
            "Reading a published split needs the datasets library, which is "
            "an optional dependency. A split exported to a local file needs "
            "nothing beyond the standard library."
        ),
        "comparability": (
            "A dataset name does not make two perplexities comparable. The "
            "boundary rule, the selection limits, the tokenizer, the context "
            "length and the stride all change which tokens are scored."
        ),
    }
