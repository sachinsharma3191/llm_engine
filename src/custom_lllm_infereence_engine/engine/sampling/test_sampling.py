import math

import pytest
import torch

from custom_lllm_infereence_engine.engine.runtime.request import SamplingParams
from custom_lllm_infereence_engine.engine.sampling import (
    make_generator,
    select_next_token,
    validate_sampling,
)
from custom_lllm_infereence_engine.engine.sampling.temperature import apply_temperature
from custom_lllm_infereence_engine.engine.sampling.top_k import apply_top_k
from custom_lllm_infereence_engine.engine.sampling.top_p import apply_top_p


def kept(logits: torch.Tensor) -> list[int]:
    return [i for i, value in enumerate(logits.tolist()) if math.isfinite(value)]


class TestTemperature:

    def test_divides_logits(self):
        logits = torch.tensor([2.0, -4.0])
        assert torch.allclose(apply_temperature(logits, 2.0), torch.tensor([1.0, -2.0]))

    def test_zero_is_not_a_scaling(self):
        with pytest.raises(ValueError):
            apply_temperature(torch.tensor([1.0]), 0.0)


class TestTopK:

    def test_keeps_exactly_k_without_ties(self):
        logits = torch.tensor([0.1, 3.0, 2.0, -1.0, 1.0])
        assert kept(apply_top_k(logits, 2)) == [1, 2]

    def test_zero_and_oversized_k_are_no_ops(self):
        logits = torch.tensor([0.1, 3.0, 2.0])
        assert torch.equal(apply_top_k(logits, 0), logits)
        assert torch.equal(apply_top_k(logits, 3), logits)
        assert torch.equal(apply_top_k(logits, 50), logits)

    def test_ties_at_the_threshold_are_kept(self):
        logits = torch.tensor([1.0, 1.0, 1.0, 0.0])
        assert kept(apply_top_k(logits, 1)) == [0, 1, 2]

    def test_negative_k_is_rejected(self):
        with pytest.raises(ValueError):
            apply_top_k(torch.tensor([1.0]), -1)


class TestTopP:

    def test_keeps_the_smallest_set_reaching_the_mass(self):
        probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
        logits = torch.log(probs)
        # Cumulative mass before each token: 0, .5, .8, .95. Only the first two are below 0.7.
        assert kept(apply_top_p(logits, 0.7)) == [0, 1]

    def test_top_p_one_is_a_no_op(self):
        logits = torch.tensor([0.2, 0.1, -3.0])
        assert torch.equal(apply_top_p(logits, 1.0), logits)

    def test_tiny_p_still_keeps_the_most_probable_token(self):
        logits = torch.tensor([0.1, 5.0, 0.2])
        assert kept(apply_top_p(logits, 1e-6)) == [1]

    @pytest.mark.parametrize("p", [0.0, -0.5, 1.2])
    def test_out_of_range_p_is_rejected(self, p):
        with pytest.raises(ValueError):
            apply_top_p(torch.tensor([1.0, 2.0]), p)


class TestSelectNextToken:

    def test_zero_temperature_is_argmax_and_ignores_filters(self):
        logits = torch.tensor([0.0, 4.0, 3.9])
        params = SamplingParams(temperature=0.0, top_k=1, top_p=0.1)
        assert select_next_token(logits, params) == 1

    def test_top_k_one_is_deterministic_for_any_seed(self):
        logits = torch.tensor([0.0, 0.5, 2.0])
        params = SamplingParams(temperature=1.0, top_k=1)
        for seed in range(5):
            assert select_next_token(logits, params, make_generator(seed)) == 2

    def test_same_seed_gives_the_same_draws(self):
        logits = torch.randn(64)
        params = SamplingParams(temperature=1.0)
        first = [
            select_next_token(logits, params, make_generator(11)) for _ in range(1)
        ]
        second = [
            select_next_token(logits, params, make_generator(11)) for _ in range(1)
        ]
        assert first == second

    def test_seeded_stream_matches_the_empirical_distribution(self):
        probs = torch.tensor([0.6, 0.3, 0.1])
        params = SamplingParams(temperature=1.0)
        generator = make_generator(0)
        draws = [
            select_next_token(torch.log(probs), params, generator) for _ in range(4000)
        ]
        counts = torch.bincount(torch.tensor(draws), minlength=3).float() / len(draws)
        assert torch.allclose(counts, probs, atol=0.03)

    def test_logits_with_extra_dimensions_are_flattened(self):
        logits = torch.tensor([[[0.0, 9.0]]])
        assert select_next_token(logits, SamplingParams(temperature=0.0)) == 1


class TestValidation:

    def test_defaults_are_valid(self):
        validate_sampling(SamplingParams())

    @pytest.mark.parametrize(
        "params",
        [
            SamplingParams(temperature=-1.0),
            SamplingParams(temperature=float("nan")),
            SamplingParams(top_k=-2),
            SamplingParams(top_p=0.0),
            SamplingParams(max_new_tokens=0),
        ],
    )
    def test_bad_values_are_rejected(self, params):
        with pytest.raises((TypeError, ValueError)):
            validate_sampling(params)

    def test_seed_must_be_a_non_negative_integer(self):
        assert make_generator(None) is None
        with pytest.raises(ValueError):
            make_generator(-3)
        with pytest.raises(ValueError):
            make_generator(1.5)
