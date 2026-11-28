"""Coverage for the granularity demonstration script.

It had been calling ``INT8Quantizer.quantize(weights, config)`` as though it
were a static method, which bound the weights to ``self`` and failed with an
AttributeError. Nothing executed it, so nothing noticed. These tests run it.
"""

import pytest
import torch

from custom_lllm_infereence_engine.engine.quantization import (
    granularity_experiment as mod,
)
from custom_lllm_infereence_engine.engine.quantization.analysis import (
    QuantizationAnalysisReport,
)
from custom_lllm_infereence_engine.engine.quantization.config import (
    QuantizationGranularity,
)


class TestFixture:

    def test_the_weights_span_two_orders_of_magnitude(self):
        """The point of the demonstration: a per-tensor scale cannot serve
        0.1 and 40 at once."""
        peaks = mod.WEIGHTS.abs().amax(dim=1)
        assert peaks.max() / peaks.min() >= 100

    def test_three_channels_of_four(self):
        assert mod.WEIGHTS.shape == (3, 4)
        assert mod.WEIGHTS.dtype is torch.float32

    def test_the_three_granularities_are_covered(self):
        assert [config.granularity for config in mod.CONFIGS] == [
            QuantizationGranularity.PER_TENSOR,
            QuantizationGranularity.PER_CHANNEL,
            QuantizationGranularity.PER_GROUP,
        ]

    def test_the_group_size_divides_the_channel_width(self):
        grouped = mod.CONFIGS[-1]
        assert mod.WEIGHTS.shape[1] % grouped.group_size == 0


class TestDemonstrate:

    @pytest.mark.parametrize("index", range(3))
    def test_each_granularity_produces_a_report(self, index, capsys):
        report = mod.demonstrate(mod.WEIGHTS, mod.CONFIGS[index])

        assert isinstance(report, QuantizationAnalysisReport)
        assert report.quantization_precision == "int8"
        assert report.memory is not None

        out = capsys.readouterr().out
        assert "Granularity:" in out
        assert "Cosine similarity:" in out
        assert "Effective bits/weight:" in out
        assert "Metadata overhead:" in out

    def test_the_group_size_is_printed_only_when_relevant(self, capsys):
        mod.demonstrate(mod.WEIGHTS, mod.CONFIGS[0])
        assert "Group size:" not in capsys.readouterr().out

        mod.demonstrate(mod.WEIGHTS, mod.CONFIGS[-1])
        assert "Group size: 2" in capsys.readouterr().out

    def test_the_shape_is_restored(self, capsys):
        for config in mod.CONFIGS:
            report = mod.demonstrate(mod.WEIGHTS, config)
            assert report.original_shape == (3, 4)
        capsys.readouterr()

    def test_the_metrics_come_from_the_shared_analysis(self, capsys):
        """Not recomputed locally: the figures must match the analyzer."""
        from custom_lllm_infereence_engine.engine.quantization.analysis import (
            QuantizationAnalyzer,
        )
        from custom_lllm_infereence_engine.engine.quantization.quantizers.int8 import (
            INT8Quantizer,
        )

        config = mod.CONFIGS[1]
        report = mod.demonstrate(mod.WEIGHTS, config)
        capsys.readouterr()

        direct = QuantizationAnalyzer.analyze_round_trip(
            mod.WEIGHTS, INT8Quantizer(config)
        )

        assert report.error.mean_absolute_error == pytest.approx(
            direct.error.mean_absolute_error
        )
        assert report.error.cosine_similarity == pytest.approx(
            direct.error.cosine_similarity
        )
        assert report.memory.effective_bits_per_weight == pytest.approx(
            direct.memory.effective_bits_per_weight
        )

    def test_finer_scaling_lowers_the_error_on_this_tensor(self, capsys):
        errors = [
            mod.demonstrate(mod.WEIGHTS, config).error.relative_l2_error
            for config in mod.CONFIGS
        ]
        capsys.readouterr()

        # per-tensor, then per-channel, then groups of two.
        assert errors[0] > errors[1] > errors[2]

    def test_finer_scaling_costs_metadata_on_this_tensor(self, capsys):
        """Twelve weights is small enough that the scales dominate, which the
        bits-per-weight figure reports rather than hides."""
        overheads = [
            mod.demonstrate(
                mod.WEIGHTS, config
            ).memory.metadata_overhead_percentage
            for config in mod.CONFIGS
        ]
        capsys.readouterr()

        assert overheads[0] < overheads[1] < overheads[2]


class TestMain:

    def test_it_runs_and_summarizes(self, capsys):
        mod.main()

        out = capsys.readouterr().out

        assert "Original weights" in out
        assert "SUMMARY" in out
        for name in ("per_tensor", "per_channel", "per_group"):
            assert name in out
        assert "Lowest reconstruction error:" in out

    def test_the_summary_names_the_best_granularity(self, capsys):
        mod.main()
        out = capsys.readouterr().out
        # Groups of two win on this deliberately skewed tensor.
        assert "Lowest reconstruction error: per_group (group 2)" in out

    def test_it_returns_none(self, capsys):
        assert mod.main() is None
        capsys.readouterr()
