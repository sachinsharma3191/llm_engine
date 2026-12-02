"""Tests for the optional standard-corpus support.

Nothing here downloads anything. The module takes a ``reader`` so the
boundary rules, the selection limits and the metadata handling can be
exercised against supplied records, and the ``datasets`` path is driven
through a stub module so its three failure messages are tested rather than
assumed.

Every expected value is worked out by hand from the records in the test.
"""

import json

import pytest

from custom_lllm_infereence_engine.engine.evaluation import (
    standard_corpus as mod,
)
from custom_lllm_infereence_engine.engine.evaluation.corpus import Category
from custom_lllm_infereence_engine.engine.evaluation.standard_corpus import (
    KNOWN_DATASETS,
    BoundaryRule,
    StandardCorpusRequest,
    describe_standard,
    documents_from_records,
    load_standard_corpus,
)


# A miniature stand-in for WikiText's raw test split: a preamble with no
# heading, then two articles, the second with a sub-heading.
WIKITEXT_LINES = [
    " Preamble text that precedes the first article heading . \n",
    "\n",
    " = Valkyria Chronicles III = \n",
    "\n",
    " Senjou no Valkyria 3 is a tactical role @-@ playing game . \n",
    "\n",
    " = = Gameplay = = \n",
    "\n",
    " The game is a tactical role @-@ playing game . \n",
    "\n",
    " = Tower Building = \n",
    "\n",
    " The tower was built in nineteen hundred . \n",
]


def request_for(**overrides) -> StandardCorpusRequest:
    arguments = {"key": "wikitext-2-raw", "allow_download": True}
    arguments.update(overrides)
    return StandardCorpusRequest(**arguments)


def reader_for(texts, **metadata):
    """A reader that returns fixed records, as the real one would."""

    def read(request):
        return list(texts), dict(metadata)

    return read


# ---------------------------------------------------------------------------
# The dataset registry
# ---------------------------------------------------------------------------

class TestKnownDatasets:

    def test_the_two_wikitext_splits_are_registered(self):
        assert set(KNOWN_DATASETS) == {"wikitext-2-raw", "wikitext-103-raw"}

    def test_every_entry_keys_itself(self):
        for key, dataset in KNOWN_DATASETS.items():
            assert dataset.key == key

    def test_the_raw_variant_is_requested(self):
        # The pre-tokenized variant would measure somebody else's tokenizer.
        for dataset in KNOWN_DATASETS.values():
            assert dataset.configuration.endswith("-raw-v1")

    def test_the_test_split_is_the_default(self):
        for dataset in KNOWN_DATASETS.values():
            assert dataset.default_split == "test"

    def test_a_dataset_describes_itself_as_data(self):
        described = KNOWN_DATASETS["wikitext-2-raw"].as_dict()

        assert described["dataset"] == "wikitext"
        assert described["configuration"] == "wikitext-2-raw-v1"
        assert described["default_boundary"] == "heading"
        assert described["category"] == Category.PROSE.value
        assert "raw" in described["note"]


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------

class TestRequestValidation:

    def test_an_unknown_key_is_refused_with_the_alternatives(self):
        with pytest.raises(ValueError, match="Unknown standard corpus"):
            StandardCorpusRequest(key="wikitext-42")

    def test_the_refusal_names_the_local_file_route(self):
        with pytest.raises(ValueError, match="from_jsonl"):
            StandardCorpusRequest(key="the-pile")

    @pytest.mark.parametrize("name", ["max_documents", "max_characters"])
    def test_a_limit_below_one_is_refused(self, name):
        with pytest.raises(ValueError, match=f"{name} must be at least 1"):
            StandardCorpusRequest(**{name: 0})

    @pytest.mark.parametrize("name", ["max_documents", "max_characters"])
    def test_an_absent_limit_is_allowed(self, name):
        assert getattr(StandardCorpusRequest(**{name: None}), name) is None

    def test_minimum_characters_below_one_is_refused(self):
        with pytest.raises(ValueError, match="minimum_characters"):
            StandardCorpusRequest(minimum_characters=0)

    def test_an_unknown_boundary_rule_is_refused_before_any_download(self):
        with pytest.raises(ValueError):
            StandardCorpusRequest(boundary="paragraph")

    def test_a_boundary_rule_may_be_given_as_a_string(self):
        assert StandardCorpusRequest(
            boundary="stream"
        ).resolved_boundary is BoundaryRule.STREAM

    def test_downloading_is_off_by_default(self):
        assert StandardCorpusRequest().allow_download is False


class TestRequestResolution:

    def test_the_split_defaults_to_the_datasets_own(self):
        assert StandardCorpusRequest().resolved_split == "test"

    def test_an_explicit_split_wins(self):
        assert StandardCorpusRequest(
            split="validation"
        ).resolved_split == "validation"

    def test_the_boundary_defaults_to_the_datasets_own(self):
        assert (
            StandardCorpusRequest().resolved_boundary is BoundaryRule.HEADING
        )

    def test_the_dataset_property_resolves_the_key(self):
        assert StandardCorpusRequest().dataset is KNOWN_DATASETS[
            "wikitext-2-raw"
        ]

    def test_the_identifier_states_everything_that_changes_the_number(self):
        identifier = StandardCorpusRequest(
            split="validation",
            revision="abc1234",
            boundary=BoundaryRule.STREAM,
        ).identifier()

        assert identifier == (
            "wikitext/wikitext-2-raw-v1:validation@abc1234#stream"
        )

    def test_an_unpinned_identifier_omits_the_revision(self):
        assert StandardCorpusRequest().identifier() == (
            "wikitext/wikitext-2-raw-v1:test#heading"
        )

    def test_the_boundary_rule_is_part_of_the_identifier(self):
        first = StandardCorpusRequest(boundary="stream").identifier()
        second = StandardCorpusRequest(boundary="record").identifier()

        # Two runs over the same split under different rules score different
        # tokens, so they must not share a name.
        assert first != second

    def test_the_request_describes_itself_as_data(self):
        described = StandardCorpusRequest(
            max_documents=4, revision="abc"
        ).as_dict()

        assert described["split"] == "test"
        assert described["boundary"] == "heading"
        assert described["revision"] == "abc"
        assert described["max_documents"] == 4
        assert described["allow_download"] is False
        assert described["identifier"].endswith("#heading")


# ---------------------------------------------------------------------------
# Records to documents
# ---------------------------------------------------------------------------

class TestBoundaryRules:

    def test_record_keeps_one_document_per_record(self):
        documents, report = documents_from_records(
            ["alpha text", "beta text", "gamma text"],
            rule=BoundaryRule.RECORD,
            identifier="k",
        )

        assert report["blocks"] == 3
        assert [document.text for document in documents] == [
            "alpha text",
            "beta text",
            "gamma text",
        ]

    def test_stream_joins_everything_into_one_document(self):
        documents, report = documents_from_records(
            ["alpha ", "beta ", "gamma"],
            rule=BoundaryRule.STREAM,
            identifier="k",
        )

        assert report["blocks"] == 1
        assert documents[0].text == "alpha beta gamma"

    def test_blank_line_splits_where_a_blank_line_falls(self):
        documents, _ = documents_from_records(
            ["first paragraph\n", "\n", "second paragraph\n"],
            rule=BoundaryRule.BLANK_LINE,
            identifier="k",
        )

        assert [document.text for document in documents] == [
            "first paragraph",
            "second paragraph",
        ]

    def test_heading_splits_at_top_level_headings_only(self):
        documents, _ = documents_from_records(
            WIKITEXT_LINES,
            rule=BoundaryRule.HEADING,
            identifier="k",
        )

        # Preamble, article one (with its sub-heading inside), article two.
        assert len(documents) == 3
        assert documents[0].text.startswith("Preamble text")
        assert "= = Gameplay = =" in documents[1].text
        assert documents[2].text.startswith("= Tower Building =")

    def test_the_preamble_is_kept_rather_than_dropped(self):
        # Dropping text before the first heading would silently remove
        # tokens from the corpus.
        documents, _ = documents_from_records(
            WIKITEXT_LINES,
            rule=BoundaryRule.HEADING,
            identifier="k",
        )

        assert "Preamble" in documents[0].text

    def test_a_split_with_no_heading_is_one_block(self):
        documents, report = documents_from_records(
            ["no headings here at all\n", "second line\n"],
            rule=BoundaryRule.HEADING,
            identifier="k",
        )

        assert report["blocks"] == 1
        assert len(documents) == 1

    def test_the_rule_may_be_given_as_a_string(self):
        documents, _ = documents_from_records(
            ["alpha", "beta"], rule="record", identifier="k"
        )

        assert len(documents) == 2

    def test_the_rule_changes_the_token_count(self):
        stream, _ = documents_from_records(
            WIKITEXT_LINES, rule=BoundaryRule.STREAM, identifier="k"
        )
        headings, _ = documents_from_records(
            WIKITEXT_LINES, rule=BoundaryRule.HEADING, identifier="k"
        )

        # One document scores every token after the first; three documents
        # lose the first token of each. The rule is therefore part of the
        # protocol, not a presentation choice.
        assert len(stream) == 1
        assert len(headings) == 3


class TestSelectionLimits:

    def test_short_blocks_are_discarded_and_counted(self):
        documents, report = documents_from_records(
            ["a", "long enough text", "b"],
            rule=BoundaryRule.RECORD,
            identifier="k",
            minimum_characters=5,
        )

        assert report["kept"] == 1
        assert report["discarded"] == 2
        assert report["truncated"] is False
        assert report["truncation_reason"] is None

    def test_max_documents_truncates_and_says_so(self):
        documents, report = documents_from_records(
            ["alpha text", "beta text", "gamma text"],
            rule=BoundaryRule.RECORD,
            identifier="k",
            max_documents=2,
        )

        assert len(documents) == 2
        assert report["truncated"] is True
        assert report["truncation_reason"] == "stopped at max_documents=2"

    def test_max_characters_stops_before_exceeding_the_budget(self):
        documents, report = documents_from_records(
            ["0123456789", "0123456789", "0123456789"],
            rule=BoundaryRule.RECORD,
            identifier="k",
            max_characters=25,
        )

        assert len(documents) == 2
        assert report["characters"] == 20
        assert report["truncated"] is True
        assert "max_characters=25" in report["truncation_reason"]

    def test_the_character_count_is_of_the_stripped_text(self):
        documents, report = documents_from_records(
            ["   padded   "],
            rule=BoundaryRule.RECORD,
            identifier="k",
        )

        assert documents[0].text == "padded"
        assert report["characters"] == 6

    def test_identifiers_are_numbered_in_dataset_order(self):
        documents, _ = documents_from_records(
            ["alpha text", "beta text"],
            rule=BoundaryRule.RECORD,
            identifier="wikitext-2-raw",
        )

        assert [document.identifier for document in documents] == [
            "wikitext-2-raw-00000",
            "wikitext-2-raw-00001",
        ]

    def test_the_category_is_applied_to_every_document(self):
        documents, _ = documents_from_records(
            ["alpha text", "beta text"],
            rule=BoundaryRule.RECORD,
            identifier="k",
            category="code",
        )

        assert {document.category for document in documents} == {
            Category.CODE
        }

    def test_selection_is_dataset_order_with_no_sampling(self):
        texts = [f"document number {index:02d}" for index in range(10)]

        documents, _ = documents_from_records(
            texts,
            rule=BoundaryRule.RECORD,
            identifier="k",
            max_documents=3,
        )

        assert [document.text for document in documents] == texts[:3]


# ---------------------------------------------------------------------------
# Loading through an injected reader
# ---------------------------------------------------------------------------

class TestLoadStandardCorpus:

    def test_a_download_must_be_asked_for(self):
        with pytest.raises(RuntimeError, match="allow_download=True"):
            load_standard_corpus(
                StandardCorpusRequest(),
                reader=reader_for(["anything at all"]),
            )

    def test_the_refusal_happens_before_the_reader_runs(self):
        def explode(request):
            raise AssertionError("the reader must not be reached")

        with pytest.raises(RuntimeError, match="allow_download"):
            load_standard_corpus(StandardCorpusRequest(), reader=explode)

    def test_the_default_request_is_wikitext_2(self):
        with pytest.raises(RuntimeError, match="wikitext-2-raw-v1"):
            load_standard_corpus()

    def test_a_split_is_read_into_a_corpus(self):
        result = load_standard_corpus(
            request_for(boundary=BoundaryRule.RECORD),
            reader=reader_for(["alpha text here", "beta text here"]),
        )

        assert result.corpus.document_count == 2
        assert result.records_read == 2
        assert result.documents_kept == 2
        assert result.documents_discarded == 0
        # 15 + 14 characters.
        assert result.characters_kept == 29

    def test_the_corpus_is_version_zero(self):
        # The text is the dataset's to change, so the repository does not
        # claim a version for it; the digest is what pins the content.
        result = load_standard_corpus(
            request_for(boundary=BoundaryRule.RECORD),
            reader=reader_for(["alpha text here"]),
        )

        assert result.corpus.version == 0

    def test_the_provenance_records_an_unpinned_read(self):
        result = load_standard_corpus(
            request_for(boundary=BoundaryRule.RECORD),
            reader=reader_for(["alpha text here"]),
        )

        assert "revision unpinned" in result.corpus.provenance

    def test_the_provenance_records_a_pinned_read(self):
        result = load_standard_corpus(
            request_for(boundary=BoundaryRule.RECORD, revision="abc1234"),
            reader=reader_for(["alpha text here"]),
        )

        assert "revision abc1234" in result.corpus.provenance

    def test_an_empty_split_raises_rather_than_substituting(self):
        with pytest.raises(RuntimeError, match="yielded no records"):
            load_standard_corpus(request_for(), reader=reader_for([]))

    def test_the_empty_split_message_rules_out_the_local_corpus(self):
        with pytest.raises(RuntimeError, match="local corpus is not used"):
            load_standard_corpus(request_for(), reader=reader_for([]))

    def test_filtering_everything_away_raises(self):
        with pytest.raises(RuntimeError, match="produced no document"):
            load_standard_corpus(
                request_for(
                    boundary=BoundaryRule.RECORD, minimum_characters=500
                ),
                reader=reader_for(["short", "also short"]),
            )

    def test_the_filtered_away_message_counts_the_blocks(self):
        with pytest.raises(RuntimeError, match="from 2 blocks"):
            load_standard_corpus(
                request_for(
                    boundary=BoundaryRule.RECORD, minimum_characters=500
                ),
                reader=reader_for(["short", "also short"]),
            )

    def test_the_readers_metadata_travels_with_the_result(self):
        result = load_standard_corpus(
            request_for(boundary=BoundaryRule.RECORD),
            reader=reader_for(
                ["alpha text here"],
                library_version="2.19.0",
                dataset_fingerprint="deadbeef",
            ),
        )

        assert result.library_version == "2.19.0"
        assert result.dataset_fingerprint == "deadbeef"

    def test_absent_metadata_is_reported_as_absent(self):
        result = load_standard_corpus(
            request_for(boundary=BoundaryRule.RECORD),
            reader=reader_for(["alpha text here"]),
        )

        assert result.library_version is None
        assert result.dataset_fingerprint is None

    def test_truncation_is_reported_on_the_result(self):
        result = load_standard_corpus(
            request_for(boundary=BoundaryRule.RECORD, max_documents=1),
            reader=reader_for(["alpha text here", "beta text here"]),
        )

        assert result.truncated is True
        assert result.truncation_reason == "stopped at max_documents=1"
        assert result.records_read == 2
        assert result.documents_kept == 1

    def test_the_result_describes_itself_as_data(self):
        result = load_standard_corpus(
            request_for(boundary=BoundaryRule.RECORD),
            reader=reader_for(["alpha text here"], library_version="2.19.0"),
        )

        described = result.as_dict()

        assert described["request"]["identifier"].endswith("#record")
        assert described["datasets_library_version"] == "2.19.0"
        assert described["records_read"] == 1
        assert "digest" in json.dumps(described)
        assert "tokenizer" in described["comparability"]

    def test_the_digest_depends_on_the_boundary_rule(self):
        first = load_standard_corpus(
            request_for(boundary=BoundaryRule.RECORD),
            reader=reader_for(WIKITEXT_LINES),
        )
        second = load_standard_corpus(
            request_for(boundary=BoundaryRule.STREAM),
            reader=reader_for(WIKITEXT_LINES),
        )

        # Same split, different rule: the numbers are not comparable, and the
        # digest is what shows that.
        assert first.corpus.fingerprint != second.corpus.fingerprint

    def test_the_digest_is_stable_for_the_same_records_and_rule(self):
        first = load_standard_corpus(
            request_for(boundary=BoundaryRule.RECORD),
            reader=reader_for(WIKITEXT_LINES),
        )
        second = load_standard_corpus(
            request_for(boundary=BoundaryRule.RECORD),
            reader=reader_for(WIKITEXT_LINES),
        )

        assert first.corpus.fingerprint == second.corpus.fingerprint


# ---------------------------------------------------------------------------
# Offline detection
# ---------------------------------------------------------------------------

OFFLINE_VARIABLES = [
    "HF_DATASETS_OFFLINE",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
]


class TestOfflineDetection:

    @pytest.fixture(autouse=True)
    def clear(self, monkeypatch):
        for name in OFFLINE_VARIABLES:
            monkeypatch.delenv(name, raising=False)

    def test_nothing_set_is_not_offline(self):
        assert mod._offline() is False

    @pytest.mark.parametrize("name", OFFLINE_VARIABLES)
    def test_each_variable_is_honoured(self, monkeypatch, name):
        monkeypatch.setenv(name, "1")
        assert mod._offline() is True

    @pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", " on "])
    def test_the_truthy_spellings(self, monkeypatch, value):
        monkeypatch.setenv("HF_HUB_OFFLINE", value)
        assert mod._offline() is True

    @pytest.mark.parametrize("value", ["0", "false", "no", "", "maybe"])
    def test_anything_else_is_not_offline(self, monkeypatch, value):
        monkeypatch.setenv("HF_HUB_OFFLINE", value)
        assert mod._offline() is False

    def test_the_result_records_the_offline_state(self, monkeypatch):
        monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")

        result = load_standard_corpus(
            request_for(boundary=BoundaryRule.RECORD),
            reader=reader_for(["alpha text here"]),
        )

        assert result.offline_mode is True


# ---------------------------------------------------------------------------
# The datasets reader
# ---------------------------------------------------------------------------

class FakeSplit:
    """The part of a ``datasets`` split this module touches."""

    def __init__(self, columns, fingerprint="fingerprint-1"):
        self._columns = columns
        self._fingerprint = fingerprint

    @property
    def column_names(self):
        return list(self._columns)

    def __getitem__(self, name):
        return self._columns[name]


class FakeDatasets:
    """A stand-in for the optional ``datasets`` dependency."""

    __version__ = "2.19.0"

    def __init__(self, split=None, error=None):
        self._split = split
        self._error = error
        self.calls = []

    def load_dataset(self, dataset, **arguments):
        self.calls.append((dataset, arguments))

        if self._error is not None:
            raise self._error

        return self._split


def install(monkeypatch, library):
    """Make ``importlib.import_module`` in the module return ``library``."""

    class FakeImportlib:

        @staticmethod
        def import_module(name):

            if isinstance(library, Exception):
                raise library

            return library

    monkeypatch.setattr(mod, "importlib", FakeImportlib)


class TestHuggingFaceReader:

    def test_a_missing_library_names_the_two_alternatives(
        self, monkeypatch
    ):
        install(monkeypatch, ImportError("no module named datasets"))

        with pytest.raises(RuntimeError) as error:
            mod._hugging_face_reader(request_for())

        message = str(error.value)
        assert "datasets library is not installed" in message
        assert "corpus.from_jsonl" in message
        assert "No other dataset is substituted" in message

    def test_a_split_is_read_with_its_configuration(self, monkeypatch):
        library = FakeDatasets(
            FakeSplit({"text": ["alpha", "beta"]})
        )
        install(monkeypatch, library)

        texts, metadata = mod._hugging_face_reader(request_for())

        assert texts == ["alpha", "beta"]
        assert library.calls == [
            ("wikitext", {"split": "test", "name": "wikitext-2-raw-v1"})
        ]
        assert metadata["library_version"] == "2.19.0"
        assert metadata["dataset_fingerprint"] == "fingerprint-1"

    def test_a_revision_is_passed_through(self, monkeypatch):
        library = FakeDatasets(FakeSplit({"text": ["alpha"]}))
        install(monkeypatch, library)

        mod._hugging_face_reader(request_for(revision="abc1234"))

        assert library.calls[0][1]["revision"] == "abc1234"

    def test_an_explicit_split_is_passed_through(self, monkeypatch):
        library = FakeDatasets(FakeSplit({"text": ["alpha"]}))
        install(monkeypatch, library)

        mod._hugging_face_reader(request_for(split="validation"))

        assert library.calls[0][1]["split"] == "validation"

    def test_a_read_failure_states_that_nothing_is_substituted(
        self, monkeypatch
    ):
        install(
            monkeypatch,
            FakeDatasets(error=FileNotFoundError("split not found")),
        )

        with pytest.raises(RuntimeError) as error:
            mod._hugging_face_reader(request_for())

        message = str(error.value)
        assert "Could not read wikitext" in message
        assert "FileNotFoundError" in message
        assert "Nothing is substituted" in message

    def test_a_missing_text_column_lists_what_there_was(self, monkeypatch):
        install(
            monkeypatch,
            FakeDatasets(FakeSplit({"content": ["alpha"], "id": [1]})),
        )

        with pytest.raises(RuntimeError) as error:
            mod._hugging_face_reader(request_for())

        message = str(error.value)
        assert "has no 'text' column" in message
        assert "['content', 'id']" in message

    def test_non_string_values_become_empty_rather_than_crashing(
        self, monkeypatch
    ):
        install(
            monkeypatch,
            FakeDatasets(FakeSplit({"text": ["alpha", None, 7, "beta"]})),
        )

        texts, _ = mod._hugging_face_reader(request_for())

        assert texts == ["alpha", "", "", "beta"]

    def test_a_library_without_a_fingerprint_reports_none(
        self, monkeypatch
    ):
        split = FakeSplit({"text": ["alpha"]})
        del split._fingerprint
        install(monkeypatch, FakeDatasets(split))

        _, metadata = mod._hugging_face_reader(request_for())

        assert metadata["dataset_fingerprint"] is None

    def test_the_default_reader_is_the_datasets_one(self, monkeypatch):
        install(
            monkeypatch,
            FakeDatasets(FakeSplit({"text": ["alpha text here"]})),
        )

        result = load_standard_corpus(
            request_for(boundary=BoundaryRule.RECORD)
        )

        assert result.corpus.document_count == 1
        assert result.library_version == "2.19.0"


# ---------------------------------------------------------------------------
# Self-description
# ---------------------------------------------------------------------------

class TestDatasetWithoutAConfiguration:
    """A registered dataset need not have a configuration.

    Both datasets shipped today have one, so this registers a third to check
    that the identifier and the ``load_dataset`` call omit it rather than
    passing ``None`` through.
    """

    @pytest.fixture
    def registered(self, monkeypatch):
        dataset = mod.StandardDataset(
            key="plain",
            dataset="plain-corpus",
            configuration=None,
            default_split="test",
            text_field="text",
            default_boundary=BoundaryRule.RECORD,
            category=Category.PROSE,
            note="A dataset with a single configuration.",
        )
        monkeypatch.setitem(KNOWN_DATASETS, "plain", dataset)
        return dataset

    def test_the_identifier_omits_the_configuration(self, registered):
        assert StandardCorpusRequest(key="plain").identifier() == (
            "plain-corpus:test#record"
        )

    def test_the_load_call_omits_the_name_argument(
        self, monkeypatch, registered
    ):
        library = FakeDatasets(FakeSplit({"text": ["alpha"]}))
        install(monkeypatch, library)

        mod._hugging_face_reader(
            StandardCorpusRequest(key="plain", allow_download=True)
        )

        assert library.calls == [("plain-corpus", {"split": "test"})]

    def test_the_provenance_omits_the_configuration(
        self, monkeypatch, registered
    ):
        result = load_standard_corpus(
            StandardCorpusRequest(key="plain", allow_download=True),
            reader=reader_for(["alpha text here"]),
        )

        assert "plain-corpus, split test" in result.corpus.provenance


class TestEmptyHeadingSplit:

    def test_no_lines_produce_no_blocks(self):
        # Reached directly: every public route supplies at least one line,
        # since "".split("\n") is [""] and not [].
        assert mod._heading_blocks([]) == []


class TestDescribeStandard:

    def test_it_lists_the_datasets_and_rules(self):
        described = describe_standard()

        assert {entry["key"] for entry in described["datasets"]} == set(
            KNOWN_DATASETS
        )
        assert described["boundary_rules"] == [
            rule.value for rule in BoundaryRule
        ]

    def test_it_states_the_opt_in_and_the_no_substitution_rules(self):
        described = describe_standard()

        assert "allow_download=True is required" in described["opt_in"]
        assert "never used in place" in described["no_substitution"]

    def test_it_states_what_makes_two_numbers_comparable(self):
        described = describe_standard()

        for word in ("boundary rule", "tokenizer", "stride"):
            assert word in described["comparability"]
