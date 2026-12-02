"""The model-quality driver's own machinery.

Not the metrics — those are tested in ``tests/evaluation`` — but the
selection logic around them: which cases a mode runs, how a granularity
filter narrows them, what a token budget costs, which corpus a name
resolves to, and how a failure inside one case is recorded.

This layer is worth testing because its failures are silent. A mislabelled
row produces a plausible number attributed to the wrong configuration, and
two such defects were found here by writing these tests: an NF4 "per_tensor"
row that was block-64 in disguise, and two group sizes sharing one label.
"""

import json
from pathlib import Path

import pytest
import torch

from custom_lllm_infereence_engine.engine.evaluation import (
    corpus as corpus_module,
)
from custom_lllm_infereence_engine.engine.evaluation.model_evaluation import (
    EvaluationInputs,
    ModelQualityConfig,
)
from custom_lllm_infereence_engine.engine.model.precision import PrecisionType
from custom_lllm_infereence_engine.engine.quantization.benchmarks import (
    model_quality as mq,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks.reporting import (
    BenchmarkReport,
)
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationGranularity,
)

CPU = torch.device("cpu")


class Arguments:
    """A stand-in for the parsed command line."""

    def __init__(self, **values):
        for name, value in values.items():
            setattr(self, name, value)


def batch(length: int, size: int = 1, document: str = "d") -> EvaluationInputs:
    ids = torch.zeros(size, length, dtype=torch.long)

    return EvaluationInputs(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        document=document,
        category="prose",
    )


# ---------------------------------------------------------------------------
# The synthetic model
# ---------------------------------------------------------------------------

class TestSyntheticModel:

    def test_the_head_is_tied_by_default(self):
        model = mq.build_synthetic_model(seed=0)

        assert (
            model.lm_head.weight.data_ptr()
            == model.model.embed_tokens.weight.data_ptr()
        )

    def test_tying_can_be_turned_off(self):
        model = mq.SyntheticCausalLM(tie=False)

        assert (
            model.lm_head.weight.data_ptr()
            != model.model.embed_tokens.weight.data_ptr()
        )

    def test_it_returns_bare_logits_without_labels(self):
        model = mq.build_synthetic_model(seed=0)

        logits = model(torch.zeros(1, 4, dtype=torch.long))

        assert isinstance(logits, torch.Tensor)
        assert logits.shape == (1, 4, mq.SYNTHETIC_VOCAB)

    def test_labels_produce_a_hugging_face_shaped_output(self):
        model = mq.build_synthetic_model(seed=0)
        ids = torch.arange(6, dtype=torch.long).reshape(1, 6)

        output = model(ids, labels=ids)

        assert output.logits.shape == (1, 6, mq.SYNTHETIC_VOCAB)
        assert output.loss.ndim == 0
        assert torch.isfinite(output.loss)

    def test_the_loss_shifts_the_way_transformers_shifts(self):
        model = mq.build_synthetic_model(seed=0)
        ids = torch.arange(6, dtype=torch.long).reshape(1, 6)

        output = model(ids, labels=ids)

        # Computed here from the same logits, independently: logits[:, :-1]
        # against labels[:, 1:].
        expected = torch.nn.functional.cross_entropy(
            output.logits[:, :-1, :].reshape(-1, mq.SYNTHETIC_VOCAB).float(),
            ids[:, 1:].reshape(-1),
        )

        assert output.loss.item() == pytest.approx(expected.item(), rel=1e-6)

    def test_ignored_labels_are_left_out_of_the_loss(self):
        model = mq.build_synthetic_model(seed=0)
        ids = torch.arange(6, dtype=torch.long).reshape(1, 6)

        masked = ids.clone()
        masked[0, 3] = -100

        assert model(ids, labels=ids).loss.item() != pytest.approx(
            model(ids, labels=masked).loss.item()
        )

    def test_the_same_seed_gives_the_same_model(self):
        first = mq.build_synthetic_model(seed=7)
        second = mq.build_synthetic_model(seed=7)

        assert torch.equal(
            first.lm_head.weight.detach(), second.lm_head.weight.detach()
        )

    def test_token_ids_are_deterministic_and_in_range(self):
        first = mq.synthetic_token_ids("hello", 40)
        second = mq.synthetic_token_ids("hello", 40)

        assert first == second
        assert len(first) == 40
        assert all(0 <= value < mq.SYNTHETIC_VOCAB for value in first)

    def test_different_text_gives_different_ids(self):
        assert mq.synthetic_token_ids("hello", 16) != (
            mq.synthetic_token_ids("world", 16)
        )

    def test_a_long_request_rehashes_rather_than_repeating(self):
        ids = mq.synthetic_token_ids("hello", 200)

        assert len(ids) == 200
        assert ids[:32] != ids[32:64]


# ---------------------------------------------------------------------------
# Input preparation
# ---------------------------------------------------------------------------

class FakeTokenizer:
    """Encodes by character count, which is enough to test the plumbing."""

    def __init__(self, with_mask: bool = True):
        self.with_mask = with_mask

    def __call__(self, text, return_tensors, truncation, max_length):
        length = min(max(len(text.split()), 1), max_length)

        ids = torch.arange(length, dtype=torch.long).reshape(1, length)

        encoded = {"input_ids": ids}

        if self.with_mask:
            encoded["attention_mask"] = torch.ones_like(ids)

        return encoded


def documents(*texts):
    return corpus_module.from_texts(list(texts), identifier="t").documents


class TestInputPreparation:

    def test_synthetic_inputs_are_one_batch_per_document(self):
        prepared = mq.prepare_synthetic_inputs(
            documents("alpha text", "beta text"), 16, CPU
        )

        assert len(prepared) == 2
        assert all(item.input_ids.shape == (1, 16) for item in prepared)
        assert prepared[0].document != prepared[1].document

    def test_a_batch_size_repeats_the_document(self):
        prepared = mq.prepare_synthetic_inputs(
            documents("alpha text"), 16, CPU, batch_size=4
        )

        rows = prepared[0].input_ids

        assert rows.shape == (4, 16)
        assert torch.equal(rows[0], rows[3])

    def test_real_inputs_use_the_tokenizer(self):
        prepared = mq.prepare_real_inputs(
            documents("one two three four"), FakeTokenizer(), 16, CPU
        )

        assert len(prepared) == 1
        assert prepared[0].input_ids.shape == (1, 4)
        assert prepared[0].attention_mask.shape == (1, 4)

    def test_real_inputs_are_truncated_to_the_sequence_length(self):
        prepared = mq.prepare_real_inputs(
            documents("a b c d e f g h"), FakeTokenizer(), 3, CPU
        )

        assert prepared[0].input_ids.shape == (1, 3)

    def test_a_document_of_one_token_is_dropped(self):
        # One token predicts nothing, so a batch for it would be a forward
        # pass whose logits nothing is scored against.
        prepared = mq.prepare_real_inputs(
            documents("single", "two words"), FakeTokenizer(), 16, CPU
        )

        assert [item.input_ids.shape[1] for item in prepared] == [2]

    def test_a_tokenizer_without_a_mask_gets_ones(self):
        prepared = mq.prepare_real_inputs(
            documents("one two three"), FakeTokenizer(with_mask=False), 16, CPU
        )

        assert prepared[0].attention_mask.sum().item() == 3

    def test_real_inputs_honour_the_batch_size(self):
        prepared = mq.prepare_real_inputs(
            documents("one two three"), FakeTokenizer(), 16, CPU, batch_size=3
        )

        assert prepared[0].input_ids.shape == (3, 3)
        assert prepared[0].attention_mask.shape == (3, 3)


# ---------------------------------------------------------------------------
# The matrix
# ---------------------------------------------------------------------------

class TestMatrix:

    @pytest.mark.parametrize("mode", ["smoke", "standard", "exhaustive"])
    def test_every_mode_produces_cases(self, mode):
        assert mq.matrix_for(mode)

    def test_an_unknown_mode_is_refused(self):
        with pytest.raises(ValueError, match="Unknown mode"):
            mq.matrix_for("quick")

    def test_a_direct_float_gets_one_case_and_no_grouping(self):
        cases = mq.granularity_cases(PrecisionType.FP16, "standard")

        assert cases == [("direct", None)]

    def test_a_scaled_format_gets_an_explicit_per_tensor_config(self):
        # Not None: None selects each format's legacy path, and NF4's blocks
        # at 64 internally, so the row would be group-64 in disguise.
        cases = dict(mq.granularity_cases(PrecisionType.NF4, "smoke"))

        assert cases["per_tensor"] is not None
        assert cases["per_tensor"].granularity is (
            QuantizationGranularity.PER_TENSOR
        )

    def test_each_group_size_gets_its_own_label(self):
        labels = [
            label
            for label, _ in mq.granularity_cases(
                PrecisionType.INT4, "exhaustive"
            )
        ]

        assert len(labels) == len(set(labels))
        assert "group_64" in labels
        assert "group_128" in labels

    def test_the_labels_state_the_group_size(self):
        cases = dict(mq.granularity_cases(PrecisionType.INT4, "exhaustive"))

        assert cases["group_64"].group_size == 64
        assert cases["group_128"].group_size == 128

    def test_exhaustive_covers_every_group_size(self):
        labels = {
            label
            for label, _ in mq.granularity_cases(
                PrecisionType.INT8, "exhaustive"
            )
        }

        for size in mq.GROUP_SIZES:
            assert f"group_{size}" in labels

    def test_smoke_is_a_subset_of_standard(self):
        smoke = {case[0] for case in mq.matrix_for("smoke")}
        standard = {case[0] for case in mq.matrix_for("standard")}

        assert smoke <= standard


class TestCaseFiltering:

    def test_per_group_selects_every_group_size(self):
        selected = mq.filter_cases(
            mq.matrix_for("exhaustive"), granularity="per_group"
        )

        assert selected
        assert all(case[1].startswith("group_") for case in selected)

    def test_a_named_granularity_selects_only_itself(self):
        selected = mq.filter_cases(
            mq.matrix_for("standard"), granularity="per_channel"
        )

        assert {case[1] for case in selected} == {"per_channel"}

    def test_the_granularity_is_matched_case_insensitively(self):
        assert mq.filter_cases(
            mq.matrix_for("standard"), granularity="PER_CHANNEL"
        )

    def test_a_group_size_selects_one_label(self):
        selected = mq.filter_cases(
            mq.matrix_for("exhaustive"), group_size=256
        )

        assert {case[1] for case in selected} == {"group_256"}

    def test_a_filter_matching_nothing_is_refused(self):
        # Running an empty matrix and reporting a clean pass over zero cases
        # is the failure this prevents.
        with pytest.raises(ValueError, match="No case matches"):
            mq.filter_cases(mq.matrix_for("smoke"), group_size=256)

    def test_the_refusal_lists_what_is_on_offer(self):
        with pytest.raises(ValueError, match="group_64"):
            mq.filter_cases(mq.matrix_for("smoke"), group_size=256)

    def test_no_filter_keeps_everything(self):
        cases = mq.matrix_for("smoke")

        assert len(mq.filter_cases(cases)) == len(cases)


# ---------------------------------------------------------------------------
# Devices
# ---------------------------------------------------------------------------

class TestDevices:

    def test_auto_always_includes_the_cpu(self):
        found = mq.devices_for("auto")

        assert torch.device("cpu") in found

    def test_none_is_treated_as_auto(self):
        assert mq.devices_for(None) == mq.devices_for("auto")

    def test_auto_includes_mps_exactly_when_it_exists(self):
        found = [device.type for device in mq.devices_for("auto")]

        assert ("mps" in found) == torch.backends.mps.is_available()

    def test_auto_includes_cuda_exactly_when_it_exists(self):
        found = [device.type for device in mq.devices_for("auto")]

        assert ("cuda" in found) == torch.cuda.is_available()

    def test_a_named_device_is_the_only_one_run(self):
        assert mq.devices_for("cpu") == [CPU]

    def test_a_device_that_is_not_here_is_refused(self):
        with pytest.raises((ValueError, RuntimeError)):
            mq.devices_for("tpu")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

class TestLoading:

    def test_the_synthetic_model_loads_without_a_tokenizer(self):
        model, tokenizer, note = mq.load_model(mq.SYNTHETIC, CPU, "fp32")

        assert isinstance(model, mq.SyntheticCausalLM)
        assert tokenizer is None
        assert "not a language model" in note

    def test_a_revision_on_the_synthetic_model_is_refused(self):
        with pytest.raises(ValueError, match="no revisions"):
            mq.load_model(mq.SYNTHETIC, CPU, "fp32", revision="abc1234")

    def test_a_resolved_revision_is_read_from_the_model(self):
        class WithHash:
            _commit_hash = "abc1234"

        assert mq.resolved_revision(WithHash()) == "abc1234"

    def test_a_resolved_revision_is_read_from_the_config(self):
        class Config:
            _commit_hash = "def5678"

        class Model:
            config = Config()

        assert mq.resolved_revision(Model()) == "def5678"

    def test_an_unrecorded_revision_is_reported_as_absent(self):
        assert mq.resolved_revision(object()) is None

    def test_an_empty_commit_hash_is_reported_as_absent(self):
        class Blank:
            _commit_hash = ""

        assert mq.resolved_revision(Blank()) is None


# ---------------------------------------------------------------------------
# Token budget
# ---------------------------------------------------------------------------

class TestTokenBudget:

    def test_no_budget_keeps_everything(self):
        inputs = [batch(8), batch(8)]

        kept, note = mq.limit_inputs(inputs, None)

        assert kept == inputs
        assert note is None

    def test_a_budget_below_one_is_refused(self):
        with pytest.raises(ValueError, match="at least 1"):
            mq.limit_inputs([batch(8)], 0)

    def test_the_budget_counts_scored_targets_not_input_tokens(self):
        # Eight tokens score seven targets.
        _, note = mq.limit_inputs([batch(8)], 100)

        assert note["approximate_targets"] == 7

    def test_a_budget_drops_whole_batches(self):
        # Each eight-token batch scores seven targets. The second would take
        # the total to 14, past the budget of 10, so it is dropped whole
        # rather than cut in half.
        kept, note = mq.limit_inputs([batch(8), batch(8), batch(8)], 10)

        assert len(kept) == 1
        assert note["batches_kept"] == 1
        assert note["batches_dropped"] == 2
        assert note["approximate_targets"] == 7
        assert "upper bound" in note["note"]

    def test_batches_that_fit_exactly_are_all_kept(self):
        kept, note = mq.limit_inputs([batch(8), batch(8)], 14)

        assert len(kept) == 2
        assert note["batches_dropped"] == 0
        assert note["approximate_targets"] == 14

    def test_the_first_batch_is_kept_even_if_it_exceeds_the_budget(self):
        # Otherwise a budget smaller than one batch would evaluate nothing
        # and report a perplexity over no tokens.
        kept, note = mq.limit_inputs([batch(64)], 2)

        assert len(kept) == 1
        assert note["batches_dropped"] == 0

    def test_a_budget_the_corpus_fits_says_so(self):
        _, note = mq.limit_inputs([batch(4)], 1000)

        assert note["batches_dropped"] == 0
        assert note["note"] == "the whole corpus fits the budget"

    def test_the_batch_size_multiplies_the_target_count(self):
        _, note = mq.limit_inputs([batch(8, size=4)], 1000)

        assert note["approximate_targets"] == 28


# ---------------------------------------------------------------------------
# Running the matrix
# ---------------------------------------------------------------------------

class TestEvaluateMatrix:

    def test_every_case_produces_a_row(self):
        model = mq.build_synthetic_model(seed=0)
        inputs = mq.prepare_synthetic_inputs(documents("alpha text"), 16, CPU)

        cases = mq.filter_cases(mq.matrix_for("smoke"), group_size=64)

        results = mq.evaluate_matrix(
            model,
            inputs,
            CPU,
            "smoke",
            ModelQualityConfig(compute_divergence=True),
            mq.SYNTHETIC,
            cases=cases,
        )

        assert len(results) == len(cases)

    def test_an_unsupported_case_is_recorded_with_its_reason(self):
        model = mq.build_synthetic_model(seed=0)
        inputs = mq.prepare_synthetic_inputs(documents("alpha text"), 16, CPU)

        # INT32 cannot execute a model directly; the row must say so rather
        # than be absent.
        results = mq.evaluate_matrix(
            model,
            inputs,
            CPU,
            "smoke",
            ModelQualityConfig(),
            mq.SYNTHETIC,
            cases=[(PrecisionType.INT32, "direct", None)],
        )

        assert len(results) == 1
        assert results[0].application.skipped

    def test_a_failure_inside_a_case_is_recorded_not_raised(self, monkeypatch):
        model = mq.build_synthetic_model(seed=0)
        inputs = mq.prepare_synthetic_inputs(documents("alpha text"), 16, CPU)

        def explode(*arguments, **keywords):
            raise RuntimeError("the candidate forward failed")

        monkeypatch.setattr(
            mq.ModelQualityEvaluator, "evaluate", explode
        )

        seen = []

        results = mq.evaluate_matrix(
            model,
            inputs,
            CPU,
            "smoke",
            ModelQualityConfig(),
            mq.SYNTHETIC,
            cases=[(PrecisionType.INT8, "group_64", mq._group(64))],
            on_row=lambda result, inputs, label: seen.append(label),
        )

        assert len(results) == 1
        reason = results[0].application.skipped[0][1]
        assert "RuntimeError" in reason
        assert "candidate forward failed" in reason
        # The failed row still reaches the caller, so a streaming report
        # shows it rather than silently omitting the case.
        assert seen == ["group_64"]

    def test_a_failure_is_recorded_without_a_callback_too(self, monkeypatch):
        model = mq.build_synthetic_model(seed=0)
        inputs = mq.prepare_synthetic_inputs(documents("alpha text"), 16, CPU)

        def explode(*arguments, **keywords):
            raise RuntimeError("the candidate forward failed")

        monkeypatch.setattr(mq.ModelQualityEvaluator, "evaluate", explode)

        results = mq.evaluate_matrix(
            model,
            inputs,
            CPU,
            "smoke",
            ModelQualityConfig(),
            mq.SYNTHETIC,
            cases=[(PrecisionType.INT8, "group_64", mq._group(64))],
        )

        assert len(results) == 1
        assert results[0].application.skipped

    def test_the_row_callback_sees_every_row(self):
        model = mq.build_synthetic_model(seed=0)
        inputs = mq.prepare_synthetic_inputs(documents("alpha text"), 16, CPU)

        seen = []

        cases = [
            (PrecisionType.INT8, "group_64", mq._group(64)),
            (PrecisionType.INT32, "direct", None),
        ]

        mq.evaluate_matrix(
            model,
            inputs,
            CPU,
            "smoke",
            ModelQualityConfig(),
            mq.SYNTHETIC,
            cases=cases,
            on_row=lambda result, inputs, label: seen.append(label),
        )

        # Both the evaluated case and the skipped one.
        assert seen == ["group_64", "direct"]

    def test_the_mode_supplies_the_matrix_when_no_cases_are_given(self):
        model = mq.build_synthetic_model(seed=0)
        inputs = mq.prepare_synthetic_inputs(documents("alpha text"), 16, CPU)

        results = mq.evaluate_matrix(
            model,
            inputs,
            CPU,
            "smoke",
            ModelQualityConfig(compute_divergence=False),
            mq.SYNTHETIC,
        )

        assert len(results) == len(mq.matrix_for("smoke"))


class TestUnsupportedCombination:

    @pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason="needs MPS"
    )
    def test_an_unsupported_device_and_format_is_skipped_with_a_reason(self):
        # float64 does not exist on MPS. The row must say that rather than
        # quietly running on the CPU and reporting an MPS figure.
        device = torch.device("mps")

        model = mq.build_synthetic_model(seed=0, device=device)
        inputs = mq.prepare_synthetic_inputs(
            documents("alpha text"), 16, device
        )

        seen = []

        results = mq.evaluate_matrix(
            model,
            inputs,
            device,
            "smoke",
            ModelQualityConfig(),
            mq.SYNTHETIC,
            cases=[(PrecisionType.FP64, "direct", None)],
            on_row=lambda result, inputs, label: seen.append(label),
        )

        assert len(results) == 1
        assert results[0].application.skipped
        assert "float64" in results[0].application.skipped[0][1]
        assert seen == ["direct"]

    @pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason="needs MPS"
    )
    def test_an_unsupported_case_is_skipped_without_a_callback_too(self):
        device = torch.device("mps")

        model = mq.build_synthetic_model(seed=0, device=device)
        inputs = mq.prepare_synthetic_inputs(
            documents("alpha text"), 16, device
        )

        results = mq.evaluate_matrix(
            model,
            inputs,
            device,
            "smoke",
            ModelQualityConfig(),
            mq.SYNTHETIC,
            cases=[(PrecisionType.FP64, "direct", None)],
        )

        assert len(results) == 1
        assert results[0].application.skipped


class TestPretrainedModelLoading:
    """The real-model branch, with the download stubbed out.

    What matters here is that one revision reaches both the weights and the
    tokenizer: a tokenizer from a different commit would change the token
    ids and so the perplexity, while the report named a single revision.
    """

    @pytest.fixture
    def stubbed(self, monkeypatch):
        from custom_lllm_infereence_engine.engine.model import loader as loader_module

        calls = {}

        class Loaded:
            def __init__(self, model):
                self.model = model

        def fake_load(model_id, device, precision, revision=None):
            calls["weights"] = (model_id, str(device), precision, revision)

            model = mq.build_synthetic_model(seed=0, device=device)
            model.config = type("Config", (), {"_commit_hash": "feed1234"})()

            return Loaded(model)

        class FakeTokenizer:
            @staticmethod
            def from_pretrained(model_id, revision=None):
                calls["tokenizer"] = (model_id, revision)
                return "tokenizer"

        import transformers

        monkeypatch.setattr(loader_module.ModelLoader, "load", fake_load)
        monkeypatch.setattr(transformers, "AutoTokenizer", FakeTokenizer)

        return calls

    def test_the_model_and_tokenizer_both_come_back(self, stubbed):
        model, tokenizer, note = mq.load_model(
            "Qwen/Qwen2.5-0.5B", CPU, "fp32"
        )

        assert isinstance(model, mq.SyntheticCausalLM)
        assert tokenizer == "tokenizer"
        assert "via engine ModelLoader at fp32" in note

    def test_one_revision_pins_the_weights_and_the_tokenizer(self, stubbed):
        mq.load_model(
            "Qwen/Qwen2.5-0.5B", CPU, "fp32", revision="abc1234"
        )

        assert stubbed["weights"][3] == "abc1234"
        assert stubbed["tokenizer"] == ("Qwen/Qwen2.5-0.5B", "abc1234")

    def test_an_unpinned_run_says_so(self, stubbed):
        _, _, note = mq.load_model("Qwen/Qwen2.5-0.5B", CPU, "fp32")

        assert "revision unpinned" in note

    def test_the_resolved_commit_is_reported(self, stubbed):
        _, _, note = mq.load_model("Qwen/Qwen2.5-0.5B", CPU, "fp32")

        # Left unpinned, the run still states which weights produced its
        # numbers, so a later hub move cannot be mistaken for a code change.
        assert "resolved feed1234" in note

    def test_the_model_is_put_in_evaluation_mode(self, stubbed):
        model, _, _ = mq.load_model("Qwen/Qwen2.5-0.5B", CPU, "fp32")

        assert model.training is False


class TestEnvironmentNote:

    def test_a_synthetic_run_is_labelled_synthetic(self):
        note = mq.environment_note(mq.SYNTHETIC, corpus_module.smoke_corpus())

        assert note["model_kind"] == "synthetic"
        assert "untrained" in note["caveat"]

    def test_a_pretrained_run_is_labelled_pretrained(self):
        note = mq.environment_note(
            "Qwen/Qwen2.5-0.5B", corpus_module.smoke_corpus()
        )

        assert note["model_kind"] == "pretrained"

    def test_the_corpus_travels_with_the_note(self):
        note = mq.environment_note(
            mq.SYNTHETIC, corpus_module.smoke_corpus()
        )

        assert note["corpus"]["document_count"] > 0


# ---------------------------------------------------------------------------
# Corpus resolution
# ---------------------------------------------------------------------------

class TestCorpusResolution:

    def test_the_default_is_local_and_needs_no_network(self):
        chosen, metadata = mq.select_corpus(Arguments(), mode="standard")

        assert metadata["dataset"] == "local"
        assert chosen.document_count > 1

    def test_smoke_mode_takes_the_smoke_corpus(self):
        chosen, _ = mq.select_corpus(Arguments(), mode="smoke")

        assert chosen.document_count == (
            corpus_module.smoke_corpus().document_count
        )

    def test_the_smoke_corpus_can_be_asked_for_by_name(self):
        chosen, metadata = mq.select_corpus(
            Arguments(dataset="smoke"), mode="standard"
        )

        assert metadata["dataset"] == "smoke"
        assert chosen.document_count == (
            corpus_module.smoke_corpus().document_count
        )

    def test_max_documents_narrows_the_local_corpus(self):
        chosen, _ = mq.select_corpus(
            Arguments(max_documents=2), mode="standard"
        )

        assert chosen.document_count == 2

    def test_a_category_narrows_the_corpus(self):
        chosen, _ = mq.select_corpus(
            Arguments(category="code"), mode="standard"
        )

        assert chosen.categories() == ["code"]

    def test_a_jsonl_file_is_read_without_a_download(self, tmp_path):
        path = tmp_path / "c.jsonl"
        path.write_text(
            '{"text": "alpha text"}\n{"text": "beta text"}\n',
            encoding="utf-8",
        )

        chosen, metadata = mq.select_corpus(
            Arguments(dataset=f"jsonl:{path}"), mode="smoke"
        )

        assert chosen.document_count == 2
        assert metadata["dataset"].startswith("jsonl:")

    def test_a_text_file_is_read_without_a_download(self, tmp_path):
        path = tmp_path / "c.txt"
        path.write_text("alpha\n\nbeta\n", encoding="utf-8")

        chosen, _ = mq.select_corpus(
            Arguments(dataset=f"text:{path}"), mode="smoke"
        )

        assert chosen.texts == ["alpha", "beta"]

    def test_a_standard_corpus_needs_explicit_permission(self):
        with pytest.raises(RuntimeError, match="allow_download"):
            mq.select_corpus(
                Arguments(dataset="wikitext-2-raw"), mode="smoke"
            )

    def test_an_unknown_dataset_name_is_refused(self):
        with pytest.raises(ValueError, match="Unknown standard corpus"):
            mq.select_corpus(Arguments(dataset="the-pile"), mode="smoke")

    def test_a_standard_corpus_reaches_the_metadata(self, monkeypatch):
        from custom_lllm_infereence_engine.engine.evaluation import (
            standard_corpus as standard,
        )

        def read(request):
            return ["alpha text here", "beta text here"], {
                "library_version": "2.19.0",
                "dataset_fingerprint": "deadbeef",
            }

        # The real loader, with records supplied instead of downloaded.
        original = standard.load_standard_corpus

        monkeypatch.setattr(
            standard,
            "load_standard_corpus",
            lambda request: original(request, reader=read),
        )

        chosen, metadata = mq.select_corpus(
            Arguments(
                dataset="wikitext-2-raw",
                dataset_boundary="record",
                allow_dataset_download=True,
            ),
            mode="smoke",
        )

        assert chosen.document_count == 2
        assert metadata["standard_corpus"]["records_read"] == 2
        assert (
            metadata["standard_corpus"]["datasets_library_version"]
            == "2.19.0"
        )
        # Version 0 marks text this repository does not control.
        assert chosen.version == 0

    def test_the_metadata_records_what_was_resolved(self):
        _, metadata = mq.select_corpus(Arguments(), mode="smoke")

        assert "corpus" in metadata
        # The digest is what makes two runs comparable, so it must reach the
        # report rather than only the corpus object.
        assert len(metadata["corpus"]["fingerprint"]["sha256"]) == 64


# ---------------------------------------------------------------------------
# Report writing
# ---------------------------------------------------------------------------

def report_with_a_row() -> BenchmarkReport:
    report = BenchmarkReport(name="model-quality", profile="smoke")
    report.add({"status": "PASS", "precision": "int8"})
    return report


class TestWriteReports:

    def test_nothing_is_written_when_nothing_is_asked_for(self):
        assert mq.write_reports(report_with_a_row(), Arguments()) == []

    def test_an_output_directory_gets_both_formats(self, tmp_path):
        written = mq.write_reports(
            report_with_a_row(), Arguments(output_dir=str(tmp_path))
        )

        assert len(written) == 2
        assert {Path(path).suffix for path in written} == {".json", ".csv"}
        assert all(Path(path).is_file() for path in written)

    def test_the_file_names_state_the_report_and_profile(self, tmp_path):
        written = mq.write_reports(
            report_with_a_row(), Arguments(output_dir=str(tmp_path))
        )

        assert Path(written[0]).name == "model-quality-smoke.json"

    def test_the_directory_is_created(self, tmp_path):
        target = tmp_path / "nested" / "deeper"

        mq.write_reports(report_with_a_row(), Arguments(output_dir=str(target)))

        assert target.is_dir()

    def test_an_explicit_json_path_is_honoured(self, tmp_path):
        path = tmp_path / "one.json"

        written = mq.write_reports(
            report_with_a_row(), Arguments(json=str(path))
        )

        assert written == [str(path)]
        assert json.loads(path.read_text())["rows"][0]["precision"] == "int8"

    def test_an_explicit_csv_path_is_honoured(self, tmp_path):
        path = tmp_path / "one.csv"

        written = mq.write_reports(
            report_with_a_row(), Arguments(csv=str(path))
        )

        assert written == [str(path)]
        assert "int8" in path.read_text()

    def test_a_directory_and_explicit_paths_can_both_be_given(self, tmp_path):
        written = mq.write_reports(
            report_with_a_row(),
            Arguments(
                output_dir=str(tmp_path / "dir"),
                json=str(tmp_path / "one.json"),
            ),
        )

        assert len(written) == 3
