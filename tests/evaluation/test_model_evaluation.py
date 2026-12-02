"""Q10.11.10 / Q10.12.11: the real-model workflow, offline.

Exercised against the synthetic model from the benchmark machinery, so the
whole pipeline — quantize, reconstruct, run, compare, restore — is tested
with no download. The opt-in tests at the bottom run the same code against
Qwen2.5-0.5B when RUN_MODEL_TESTS=1 is set.
"""

import json
import math
import os

import pytest
import torch

from custom_lllm_infereence_engine.engine.evaluation import (
    corpus as corpus_module,
    model_evaluation as me,
)
from custom_lllm_infereence_engine.engine.quantization.benchmarks import (
    model_quality,
)
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationConfig,
    QuantizationGranularity,
)
from custom_lllm_infereence_engine.engine.quantization.manager import (
    QuantizationManager,
)
from tests.evaluation.conftest import DEVICE_IDS, DEVICES

SEQUENCE = 16


@pytest.fixture
def model():
    return model_quality.build_synthetic_model(seed=0)


@pytest.fixture
def inputs():
    ids = torch.tensor(
        [model_quality.synthetic_token_ids("hello world", SEQUENCE)],
        dtype=torch.long,
    )

    return me.EvaluationInputs(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        document="d0",
        category="prose",
    )


def grouped(size: int = 32) -> QuantizationConfig:
    return QuantizationConfig(
        granularity=QuantizationGranularity.PER_GROUP, group_size=size
    )


class TestTiedWeights:

    def test_a_tied_head_is_detected(self, model):
        tied = me.tied_parameter_names(model)

        assert tied == ("lm_head.weight -> model.embed_tokens.weight",)

    def test_an_untied_model_reports_none(self):
        untied = model_quality.build_synthetic_model(seed=0)
        untied.lm_head.weight = torch.nn.Parameter(
            untied.lm_head.weight.detach().clone()
        )

        assert me.tied_parameter_names(untied) == ()

    def test_tying_survives_quantization(self, model):
        before = me.tied_parameter_names(model)

        manager = QuantizationManager("int4", grouped())

        with me.reconstructed_weights(
            model, manager, policy=me.WeightPolicy.ALL_MATRICES
        ):
            assert me.tied_parameter_names(model) == before

        assert me.verify_tied_weights(model, before)

    def test_writing_a_tied_tensor_updates_both_views(self, model):
        """The storage is shared, so one write serves both names."""

        manager = QuantizationManager("int4", grouped())

        with me.reconstructed_weights(
            model, manager, policy=me.WeightPolicy.ALL_MATRICES
        ):
            assert torch.equal(
                model.lm_head.weight.data,
                model.model.embed_tokens.weight.data,
            )


class TestPolicies:

    def test_the_component_policy_leaves_norms_and_the_embedding(
        self, model
    ):
        picked = list(
            me.selectable_parameters(model, me.WeightPolicy.COMPONENT_AWARE)
        )

        quantized = [name for name, _p, reason in picked if reason is None]

        assert all("layernorm" not in name for name in quantized)
        assert all("norm" not in name for name in quantized)
        assert "model.embed_tokens.weight" not in quantized

    def test_all_matrices_includes_the_embedding(self, model):
        picked = list(
            me.selectable_parameters(model, me.WeightPolicy.ALL_MATRICES)
        )

        quantized = [name for name, _p, reason in picked if reason is None]

        assert "model.embed_tokens.weight" in quantized

    def test_one_dimensional_parameters_are_always_skipped(self, model):
        for name, parameter, reason in me.selectable_parameters(
            model, me.WeightPolicy.ALL_MATRICES
        ):
            if parameter.ndim < 2:
                assert reason is not None
                assert "channel axis" in reason

    def test_the_skip_reason_names_the_component(self, model):
        reasons = {
            name: reason
            for name, _p, reason in me.selectable_parameters(
                model, me.WeightPolicy.COMPONENT_AWARE
            )
            if reason is not None
        }

        assert any(
            "token_embedding" in reason for reason in reasons.values()
        )


class TestRestoration:

    def test_weights_are_restored_bit_exactly(self, model):
        before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }

        manager = QuantizationManager("int4", grouped())

        with me.reconstructed_weights(model, manager):
            changed = sum(
                1
                for name, parameter in model.named_parameters()
                if not torch.equal(parameter.data, before[name])
            )
            assert changed > 0

        for name, parameter in model.named_parameters():
            assert torch.equal(parameter.data, before[name]), name

    def test_restoration_happens_even_when_the_body_raises(self, model):
        before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }

        manager = QuantizationManager("int4", grouped())

        with pytest.raises(RuntimeError, match="deliberate"):

            with me.reconstructed_weights(model, manager):
                raise RuntimeError("deliberate")

        for name, parameter in model.named_parameters():
            assert torch.equal(parameter.data, before[name])

    def test_every_candidate_starts_from_the_original_weights(self, model):
        """Quantizing twice in sequence must not compound."""

        manager = QuantizationManager("int4", grouped())

        with me.reconstructed_weights(model, manager):
            first = model.model.layers[0].self_attn.q_proj.weight.detach().clone()

        with me.reconstructed_weights(model, manager):
            second = model.model.layers[0].self_attn.q_proj.weight.detach().clone()

        assert torch.equal(first, second)

    def test_the_application_reports_what_it_touched(self, model):
        manager = QuantizationManager("int8", grouped(64))

        with me.reconstructed_weights(model, manager) as application:

            assert application.quantized_parameters > 0
            assert application.untouched_parameters > 0
            assert 0.0 < application.quantized_fraction < 1.0
            assert application.payload_bytes > 0
            assert application.compression_ratio_of_quantized > 1.0

    def test_an_unsupported_format_skips_every_parameter(self, model):
        """FP64 on MPS: every tensor is skipped with the backend's reason."""

        if not torch.backends.mps.is_available():
            pytest.skip("needs MPS")

        on_mps = model_quality.build_synthetic_model(
            seed=0, device=torch.device("mps")
        )

        manager = QuantizationManager("fp64")

        with me.reconstructed_weights(on_mps, manager) as application:

            assert application.quantized_parameters == 0
            assert application.skipped


class TestEvaluation:

    def test_an_fp32_passthrough_changes_nothing(self, model, inputs):
        result = me.ModelQualityEvaluator().evaluate(
            model, inputs, "fp32", None, model_id="synthetic"
        )

        assert result.divergence["global_mae"] == 0.0
        assert result.divergence["top1_agreement"] == 1.0
        assert result.perplexity_comparison["ratio"] == pytest.approx(1.0)
        assert result.perplexity_comparison["direction"] == "unchanged"

    def test_a_coarse_format_moves_the_metrics(self, model, inputs):
        result = me.ModelQualityEvaluator().evaluate(
            model, inputs, "int4", None, model_id="synthetic"
        )

        assert result.divergence["global_mae"] > 0.0
        assert result.divergence["forward_kl_mean"] >= 0.0
        assert result.candidate_perplexity["perplexity"] != (
            result.reference_perplexity["perplexity"]
        )

    def test_error_grows_as_the_format_coarsens(self, model, inputs):
        evaluator = me.ModelQualityEvaluator()

        errors = {}

        for precision in ("fp16", "int8", "int4"):
            errors[precision] = evaluator.evaluate(
                model, inputs, precision, None, model_id="synthetic"
            ).divergence["global_mae"]

        assert errors["fp16"] < errors["int8"] < errors["int4"]

    def test_the_reference_is_identical_across_formats(
        self, model, inputs
    ):
        """Proves the weights were restored between runs."""

        evaluator = me.ModelQualityEvaluator()

        references = {
            evaluator.evaluate(
                model, inputs, precision, None, model_id="synthetic"
            ).reference_perplexity["perplexity"]
            for precision in ("int8", "int4", "nf4")
        }

        assert len(references) == 1

    def test_a_supplied_reference_is_reused(self, model, inputs):
        evaluator = me.ModelQualityEvaluator()

        reference = evaluator.reference_only(model, inputs)

        result = evaluator.evaluate(
            model,
            inputs,
            "int8",
            None,
            model_id="synthetic",
            reference_logits=reference,
        )

        stages = {timing.name for timing in result.timings}

        assert "reference_forward" not in stages

    def test_training_mode_is_refused(self, model, inputs):
        model.train()

        with pytest.raises(ValueError, match="training mode"):
            me.ModelQualityEvaluator().evaluate(
                model, inputs, "int8", None
            )

    def test_a_device_mismatch_is_refused(self, model, inputs):
        if not torch.backends.mps.is_available():
            pytest.skip("needs a second device")

        with pytest.raises(ValueError, match="Move them together"):
            me.ModelQualityEvaluator().evaluate(
                model, inputs.to(torch.device("mps")), "int8", None
            )

    def test_the_result_records_tying_and_restoration(self, model, inputs):
        result = me.ModelQualityEvaluator().evaluate(
            model, inputs, "int4", grouped(), model_id="synthetic"
        )

        assert result.tied_preserved is True
        assert result.weights_restored is True

    def test_the_execution_note_refuses_the_acceleration_claim(
        self, model, inputs
    ):
        result = me.ModelQualityEvaluator().evaluate(
            model, inputs, "int4", None, model_id="synthetic"
        )

        assert "not evidence of quantized acceleration" in (
            result.execution_note
        )

    def test_the_result_serializes_as_valid_json(self, model, inputs):
        result = me.ModelQualityEvaluator().evaluate(
            model, inputs, "int4", grouped(), model_id="synthetic"
        )

        json.dumps(result.as_dict(), allow_nan=False)

    def test_memory_profiling_is_optional(self, model, inputs):
        with_profile = me.ModelQualityEvaluator(
            me.ModelQualityConfig(profile_memory=True)
        ).evaluate(model, inputs, "int8", None, model_id="synthetic")

        assert with_profile.peak_memory is not None
        assert "peak_is_measured" in with_profile.peak_memory

    def test_divergence_only(self, model, inputs):
        result = me.ModelQualityEvaluator(
            me.ModelQualityConfig(compute_perplexity=False)
        ).evaluate(model, inputs, "int8", None)

        assert result.divergence is not None
        assert result.reference_perplexity is None

    def test_perplexity_only(self, model, inputs):
        result = me.ModelQualityEvaluator(
            me.ModelQualityConfig(compute_divergence=False)
        ).evaluate(model, inputs, "int8", None)

        assert result.divergence is None
        assert result.reference_perplexity is not None

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_every_device(self, device):
        model = model_quality.build_synthetic_model(seed=0, device=device)

        ids = torch.tensor(
            [model_quality.synthetic_token_ids("x", SEQUENCE)],
            dtype=torch.long,
            device=device,
        )

        inputs = me.EvaluationInputs(ids, torch.ones_like(ids))

        result = me.ModelQualityEvaluator().evaluate(
            model, inputs, "int8", None, model_id="synthetic"
        )

        assert result.device.startswith(device.type)
        assert result.status == "PASS"


class TestSkipsAndSupport:

    def test_an_unsupported_combination_reports_a_reason(self):
        if not torch.backends.mps.is_available():
            pytest.skip("needs MPS")

        reason = me.supported_on("fp64", torch.device("mps"))

        assert reason is not None
        assert "float64" in reason or "mps" in reason

    def test_a_supported_combination_has_no_reason(self):
        assert me.supported_on("int8", torch.device("cpu")) is None

    def test_a_skipped_result_is_well_formed(self):
        result = me.skipped_result(
            "fp64", "no float64 here", torch.device("mps"), "synthetic"
        )

        assert result.status == "SKIPPED"
        assert result.skip_reason == "no float64 here"
        assert result.application.quantized_parameters == 0

        json.dumps(result.as_dict(), allow_nan=False)

    def test_an_absent_device_is_refused(self):
        with pytest.raises(ValueError, match="not available"):
            me.resolve_device("cuda" if not torch.cuda.is_available() else "xpu")

    def test_auto_resolves_to_the_detected_device(self):
        assert me.resolve_device("auto").type in {"cpu", "mps", "cuda"}


class TestLogitsExtraction:

    def test_a_tensor_passes_through(self):
        tensor = torch.zeros(1, 2, 3)

        assert me.extract_logits(tensor) is tensor

    def test_an_object_with_logits(self):
        class Output:
            logits = torch.zeros(1, 2, 3)

        assert me.extract_logits(Output()).shape == (1, 2, 3)

    def test_a_tuple(self):
        assert me.extract_logits((torch.zeros(1, 2, 3),)).shape == (1, 2, 3)

    def test_anything_else_is_refused(self):
        with pytest.raises(TypeError, match="Could not find logits"):
            me.extract_logits({"not": "logits"})


class TestCorpus:

    def test_the_local_corpus_is_well_formed(self):
        found = corpus_module.local_corpus()

        assert found.document_count >= 10
        assert len(found.categories()) == 10
        assert found.version == corpus_module.CORPUS_VERSION

    def test_the_fingerprint_is_stable(self):
        first = corpus_module.local_corpus().fingerprint
        second = corpus_module.local_corpus().fingerprint

        assert first["sha256"] == second["sha256"]

    def test_the_smoke_corpus_is_a_subset(self):
        smoke = corpus_module.smoke_corpus()
        full = corpus_module.local_corpus()

        identifiers = {d.identifier for d in full.documents}

        assert smoke.document_count == 4
        assert all(d.identifier in identifiers for d in smoke.documents)

    def test_a_category_slice(self):
        code = corpus_module.local_corpus().of_category("code")

        assert all(
            document.category is corpus_module.Category.CODE
            for document in code.documents
        )

    def test_an_absent_category_is_refused(self):
        tiny = corpus_module.from_texts(["hello"], category="prose")

        with pytest.raises(ValueError, match="no code documents"):
            tiny.of_category("code")

    def test_duplicate_identifiers_are_refused(self):
        document = corpus_module.Document(
            identifier="same",
            category=corpus_module.Category.PROSE,
            text="text",
        )

        with pytest.raises(ValueError, match="duplicate document"):
            corpus_module.Corpus(
                identifier="bad", version=1, documents=(document, document)
            )

    def test_an_empty_corpus_is_refused(self):
        with pytest.raises(ValueError, match="no documents"):
            corpus_module.Corpus(identifier="x", version=1, documents=())

    def test_an_empty_document_is_refused(self):
        with pytest.raises(ValueError, match="empty or whitespace"):
            corpus_module.Corpus(
                identifier="x",
                version=1,
                documents=(
                    corpus_module.Document(
                        identifier="d",
                        category=corpus_module.Category.PROSE,
                        text="   ",
                    ),
                ),
            )

    def test_from_texts_marks_itself_uncontrolled(self):
        found = corpus_module.from_texts(["a", "b"])

        assert found.version == 0
        assert "not controlled" in found.provenance

    def test_from_jsonl_reads_a_local_file(self, tmp_path):
        path = tmp_path / "corpus.jsonl"

        path.write_text(
            '{"text": "first"}\n{"text": "second"}\n', encoding="utf-8"
        )

        found = corpus_module.from_jsonl(path)

        assert found.document_count == 2

    def test_from_jsonl_refuses_a_missing_file(self, tmp_path):
        with pytest.raises(ValueError, match="Nothing is downloaded"):
            corpus_module.from_jsonl(tmp_path / "absent.jsonl")

    def test_from_jsonl_refuses_a_bad_record(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text('{"nope": 1}\n', encoding="utf-8")

        with pytest.raises(ValueError, match="has no 'text' field"):
            corpus_module.from_jsonl(path)

    def test_from_jsonl_refuses_malformed_json(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text("{not json}\n", encoding="utf-8")

        with pytest.raises(ValueError, match="not valid JSON"):
            corpus_module.from_jsonl(path)

    def test_from_text_file_splits_on_blank_lines(self, tmp_path):
        path = tmp_path / "corpus.txt"
        path.write_text("first\n\nsecond\n\nthird\n", encoding="utf-8")

        assert corpus_module.from_text_file(path).document_count == 3

    def test_describe_available_says_nothing_is_downloaded(self):
        described = corpus_module.describe_available()

        assert "does not" in described["not_provided"] or (
            "No standard corpus" in described["not_provided"]
        )

    def test_the_corpus_dictionary_carries_its_caveat(self):
        described = corpus_module.local_corpus().as_dict()

        assert "not a language-model quality benchmark" in (
            described["caveat"].lower()
        )


class TestSyntheticFixture:

    def test_it_is_deterministic(self):
        first = model_quality.build_synthetic_model(seed=3)
        second = model_quality.build_synthetic_model(seed=3)

        for (_n, a), (_m, b) in zip(
            first.named_parameters(), second.named_parameters()
        ):
            assert torch.equal(a, b)

    def test_it_starts_in_eval_mode(self):
        assert model_quality.build_synthetic_model().training is False

    def test_token_ids_are_deterministic_and_in_range(self):
        first = model_quality.synthetic_token_ids("hello", 40)
        second = model_quality.synthetic_token_ids("hello", 40)

        assert first == second
        assert len(first) == 40
        assert all(
            0 <= value < model_quality.SYNTHETIC_VOCAB for value in first
        )

    def test_different_text_gives_different_ids(self):
        assert model_quality.synthetic_token_ids(
            "a", 16
        ) != model_quality.synthetic_token_ids("b", 16)


class TestMatrix:

    @pytest.mark.parametrize("mode", ["smoke", "standard", "exhaustive"])
    def test_every_mode_produces_cases(self, mode):
        cases = model_quality.matrix_for(mode)

        assert cases
        assert len({(p, label) for p, label, _c in cases}) == len(cases)

    def test_the_modes_grow(self):
        assert (
            len(model_quality.matrix_for("smoke"))
            < len(model_quality.matrix_for("standard"))
            < len(model_quality.matrix_for("exhaustive"))
        )

    def test_direct_float_formats_are_not_grouped(self):
        """Grouping a cast would be a configuration that measures nothing."""

        for precision in model_quality.DIRECT_FLOAT_PRECISIONS:

            cases = model_quality.granularity_cases(precision, "exhaustive")

            assert cases == [("direct", None)]

    def test_scaled_formats_get_granularities(self):
        from custom_lllm_infereence_engine.engine.model.precision import (
            PrecisionType,
        )

        cases = model_quality.granularity_cases(
            PrecisionType.INT4, "exhaustive"
        )

        assert len(cases) > 1
        assert any(label.startswith("group_") for label, _c in cases)

    def test_an_unknown_mode_is_refused(self):
        with pytest.raises(ValueError, match="Unknown mode"):
            model_quality.matrix_for("thorough")


class TestDrivers:

    def test_the_divergence_driver_runs_end_to_end(self, tmp_path, capsys):
        from custom_lllm_infereence_engine.engine.quantization.benchmarks import (
            benchmark_logits_divergence as driver,
        )

        report = driver.main(
            [
                "--mode", "smoke",
                "--device", "cpu",
                "--sequence-length", "12",
                "--max-documents", "1",
                "--json", str(tmp_path / "d.json"),
                "--csv", str(tmp_path / "d.csv"),
            ]
        )

        output = capsys.readouterr().out

        assert "LOGITS DIVERGENCE" in output
        assert "not native quantized inference" in output
        assert report.totals["failed"] == 0

        written = json.loads((tmp_path / "d.json").read_text())

        assert written["name"] == "logits_divergence"
        assert (tmp_path / "d.csv").read_text().startswith("case,")

    def test_the_perplexity_driver_runs_end_to_end(self, tmp_path, capsys):
        from custom_lllm_infereence_engine.engine.quantization.benchmarks import (
            benchmark_perplexity as driver,
        )

        report = driver.main(
            [
                "--mode", "smoke",
                "--device", "cpu",
                "--sequence-length", "12",
                "--max-documents", "1",
                "--json", str(tmp_path / "p.json"),
            ]
        )

        output = capsys.readouterr().out

        assert "CORPUS PERPLEXITY" in output
        assert "macro" in output
        assert report.totals["failed"] == 0

        written = json.loads((tmp_path / "p.json").read_text())

        assert "token-weighted" in written["settings"]["aggregation"].lower()

    def test_the_case_label_distinguishes_group_sizes(self):
        from custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_logits_divergence import (
            case_label,
        )

        def application(granularity, group_size):
            return me.WeightApplication(
                precision="int4",
                granularity=granularity,
                group_size=group_size,
                policy="component_aware",
                quantized_names=(),
                skipped=(),
                quantized_parameters=0,
                untouched_parameters=0,
                payload_bytes=0,
                metadata_bytes=0,
                original_bytes_of_quantized=0,
                tied_names=(),
            )

        assert case_label(application("per_group", 64)) == "int4/group_64"
        assert case_label(application("per_group", 128)) == "int4/group_128"
        assert case_label(application("per_tensor", None)) == (
            "int4/per_tensor"
        )

    def test_corpus_totals_are_token_weighted(self):
        from custom_lllm_infereence_engine.engine.quantization.benchmarks.benchmark_perplexity import (
            corpus_totals,
        )

        rows = [
            {
                "case": "int8/per_tensor",
                "device": "cpu",
                "reference_total_nll": 100.0,
                "candidate_total_nll": 110.0,
                "valid_targets": 100,
                "candidate_perplexity": math.exp(1.1),
                "effective_bits_per_weight": 8.0,
                "compression_ratio": 4.0,
            },
            {
                "case": "int8/per_tensor",
                "device": "cpu",
                "reference_total_nll": 2700.0,
                "candidate_total_nll": 2800.0,
                "valid_targets": 900,
                "candidate_perplexity": math.exp(3.1),
                "effective_bits_per_weight": 8.0,
                "compression_ratio": 4.0,
            },
        ]

        totals = corpus_totals(rows)[0]

        assert totals["tokens"] == 1000
        assert totals["reference_mean_nll"] == pytest.approx(2.8)
        assert totals["candidate_mean_nll"] == pytest.approx(2.91)
        assert totals["reference_perplexity"] == pytest.approx(
            math.exp(2.8)
        )

        # The macro average is a different number, and is reported as one.
        assert totals["macro_average_document_perplexity"] != (
            pytest.approx(totals["candidate_perplexity"], rel=1e-3)
        )


# ---------------------------------------------------------------------------
# Opt-in: the real model
# ---------------------------------------------------------------------------

real_model = pytest.mark.skipif(
    os.environ.get("RUN_MODEL_TESTS") != "1",
    reason="set RUN_MODEL_TESTS=1 to download and evaluate the real model",
)

MODEL_ID = "Qwen/Qwen2.5-0.5B"


@real_model
class TestRealModel:

    @pytest.fixture(scope="class")
    @classmethod
    def loaded(cls):
        model, tokenizer, _description = model_quality.load_model(
            MODEL_ID, torch.device("cpu"), "fp32"
        )

        return model, tokenizer

    @pytest.fixture(scope="class")
    @classmethod
    def real_inputs(cls, loaded):
        _model, tokenizer = loaded

        return model_quality.prepare_real_inputs(
            corpus_module.smoke_corpus().documents[:1],
            tokenizer,
            64,
            torch.device("cpu"),
        )[0]

    def test_the_head_is_tied(self, loaded):
        model, _tokenizer = loaded

        assert me.tied_parameter_names(model) == (
            "lm_head.weight -> model.embed_tokens.weight",
        )

    def test_an_identical_model_diverges_not_at_all(
        self, loaded, real_inputs
    ):
        model, _tokenizer = loaded

        result = me.ModelQualityEvaluator().evaluate(
            model, real_inputs, "fp32", None, model_id=MODEL_ID
        )

        assert result.divergence["global_mae"] == 0.0
        assert result.divergence["top1_agreement"] == 1.0
        assert result.perplexity_comparison["ratio"] == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "precision", ["int8", "int4", "nf4", "fp8_e4m3"]
    )
    def test_reconstructed_weights_degrade_gracefully(
        self, loaded, real_inputs, precision
    ):
        model, _tokenizer = loaded

        result = me.ModelQualityEvaluator().evaluate(
            model,
            real_inputs,
            precision,
            grouped(64),
            model_id=MODEL_ID,
        )

        assert result.status == "PASS"
        assert result.tied_preserved is True
        assert result.weights_restored is True
        assert result.divergence["global_mae"] > 0.0
        assert math.isfinite(result.candidate_perplexity["mean_nll"])

    def test_the_reference_is_unchanged_across_formats(
        self, loaded, real_inputs
    ):
        model, _tokenizer = loaded

        evaluator = me.ModelQualityEvaluator()

        references = {
            round(
                evaluator.evaluate(
                    model, real_inputs, precision, grouped(64),
                    model_id=MODEL_ID,
                ).reference_perplexity["mean_nll"],
                10,
            )
            for precision in ("int8", "int4")
        }

        assert len(references) == 1

    def test_the_model_is_left_as_it_was_found(self, loaded, real_inputs):
        model, _tokenizer = loaded

        before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }

        me.ModelQualityEvaluator().evaluate(
            model, real_inputs, "int4", grouped(64), model_id=MODEL_ID
        )

        for name, parameter in model.named_parameters():
            assert torch.equal(parameter.data, before[name]), name


class TestWindowedEvaluation:
    """Q10.12.10 wired to a model: long documents scored window by window."""

    @pytest.fixture
    def long_ids(self):
        return torch.tensor(
            model_quality.synthetic_token_ids("a long document", 60),
            dtype=torch.long,
        )

    def test_overlapping_windows_reproduce_the_whole_context_result(
        self, model, long_ids
    ):
        """The strongest check available: if every target is scored exactly
        once with enough context, the answer cannot depend on how the
        document was cut up."""

        whole, _plan = me.evaluate_windowed(
            model, long_ids, context_length=60, stride=60
        )

        reference = whole.finalize(
            model_quality.SYNTHETIC_VOCAB, "torch.float32", "cpu"
        )

        for stride in (16, 8, 4):

            windowed, _plan = me.evaluate_windowed(
                model, long_ids, context_length=32, stride=stride
            )

            found = windowed.finalize(
                model_quality.SYNTHETIC_VOCAB, "torch.float32", "cpu"
            )

            assert found.valid_tokens == reference.valid_tokens
            assert found.mean_nll == pytest.approx(
                reference.mean_nll, rel=1e-9
            ), stride

    def test_non_overlapping_differs_and_loses_a_target(
        self, model, long_ids
    ):
        """The documented cost of processing each token once."""

        whole, _plan = me.evaluate_windowed(
            model, long_ids, context_length=60, stride=60
        )

        blocks, plan = me.evaluate_windowed(
            model, long_ids, context_length=32, stride=32
        )

        assert plan.verify()["missing_eligible_targets"] == 1
        assert blocks.total_tokens == whole.total_tokens - 1

    def test_no_target_is_scored_twice(self, model, long_ids):
        accumulator, plan = me.evaluate_windowed(
            model, long_ids, context_length=16, stride=4
        )

        verification = plan.verify()

        assert verification["duplicate_scores"] == 0
        assert verification["missing_eligible_targets"] == 0
        assert accumulator.total_tokens == plan.eligible_target_count

    def test_reprocessing_is_the_price_of_overlap(self, model, long_ids):
        _accumulator, wide = me.evaluate_windowed(
            model, long_ids, context_length=32, stride=32
        )

        _accumulator, narrow = me.evaluate_windowed(
            model, long_ids, context_length=32, stride=8
        )

        assert (
            narrow.forward_processed_tokens
            > wide.forward_processed_tokens
        )

    def test_a_two_dimensional_input_is_refused(self, model):
        with pytest.raises(ValueError, match="one document at a time"):
            me.evaluate_windowed(
                model, torch.zeros(2, 10, dtype=torch.long), 8, 4
            )

    def test_training_mode_is_refused(self, model, long_ids):
        model.train()

        with pytest.raises(ValueError, match="training mode"):
            me.evaluate_windowed(model, long_ids, 8, 4)

    def test_a_device_mismatch_is_refused(self, model, long_ids):
        if not torch.backends.mps.is_available():
            pytest.skip("needs a second device")

        with pytest.raises(ValueError, match="Nothing is moved implicitly"):
            me.evaluate_windowed(model, long_ids.to("mps"), 8, 4)

    def test_a_corpus_is_scored_as_one_perplexity(self, model):
        def tokenize(document):
            return torch.tensor(
                model_quality.synthetic_token_ids(document.text, 50),
                dtype=torch.long,
            )

        found = me.evaluate_corpus_windowed(
            model,
            corpus_module.smoke_corpus().documents,
            tokenize,
            context_length=32,
            stride=16,
        )

        assert found.scored_targets > 0
        assert found.plan["complete_and_unique"] is True
        assert len(found.result["per_document"]) == 4

        json.dumps(found.as_dict(), allow_nan=False)

    def test_documents_are_scored_independently(self, model):
        """A corpus perplexity is the sum over documents, and no target is
        predicted from a different document's tokens."""

        def tokenize(document):
            return torch.tensor(
                model_quality.synthetic_token_ids(document.text, 40),
                dtype=torch.long,
            )

        documents = corpus_module.smoke_corpus().documents

        together = me.evaluate_corpus_windowed(
            model, documents, tokenize, context_length=40, stride=40
        )

        separate_nll = 0.0
        separate_tokens = 0

        for document in documents:

            accumulator, _plan = me.evaluate_windowed(
                model, tokenize(document), context_length=40, stride=40
            )

            separate_nll += accumulator.total_nll
            separate_tokens += accumulator.total_tokens

        assert separate_tokens == together.scored_targets
        assert separate_nll == pytest.approx(
            together.result["total_nll"], rel=1e-12
        )

    def test_a_single_token_document_is_skipped(self, model):
        def tokenize(_document):
            return torch.tensor([3], dtype=torch.long)

        found = me.evaluate_corpus_windowed(
            model,
            corpus_module.smoke_corpus().documents[:1],
            tokenize,
            context_length=8,
            stride=4,
        )

        assert found.scored_targets == 0

    def test_the_token_budget_stops_early(self, model):
        def tokenize(document):
            return torch.tensor(
                model_quality.synthetic_token_ids(document.text, 50),
                dtype=torch.long,
            )

        bounded = me.evaluate_corpus_windowed(
            model,
            corpus_module.local_corpus().documents,
            tokenize,
            context_length=32,
            stride=16,
            max_evaluated_tokens=60,
        )

        assert bounded.scored_targets >= 60
        assert bounded.scored_targets < 400


class TestWindowedDriver:

    def test_the_windowed_path_runs_and_accounts_for_itself(
        self, tmp_path, capsys
    ):
        from custom_lllm_infereence_engine.engine.quantization.benchmarks import (
            benchmark_perplexity as driver,
        )

        report = driver.main(
            [
                "--mode", "smoke",
                "--device", "cpu",
                "--sequence-length", "48",
                "--max-documents", "2",
                "--context-length", "16",
                "--stride", "8",
                "--json", str(tmp_path / "w.json"),
            ]
        )

        output = capsys.readouterr().out

        assert "WINDOW PLAN" in output
        assert "sliding windows" in output
        assert report.totals["failed"] == 0

        written = json.loads((tmp_path / "w.json").read_text())

        assert written["name"] == "perplexity_windowed"

        rows = [r for r in written["rows"] if r["status"] == "PASS"]

        assert rows
        assert all(row["duplicate_scores"] == 0 for row in rows)
        assert all(row["boundary_exclusions"] == 0 for row in rows)
        assert all(row["reprocessing_factor"] > 1.0 for row in rows)

    def test_non_overlapping_reports_its_boundary_losses(
        self, tmp_path, capsys
    ):
        from custom_lllm_infereence_engine.engine.quantization.benchmarks import (
            benchmark_perplexity as driver,
        )

        driver.main(
            [
                "--mode", "smoke",
                "--device", "cpu",
                "--sequence-length", "48",
                "--max-documents", "1",
                "--context-length", "16",
                "--stride", "16",
                "--json", str(tmp_path / "n.json"),
            ]
        )

        written = json.loads((tmp_path / "n.json").read_text())

        rows = [r for r in written["rows"] if r["status"] == "PASS"]

        assert all(row["boundary_exclusions"] > 0 for row in rows)
        assert all(row["reprocessing_factor"] == 1.0 for row in rows)
