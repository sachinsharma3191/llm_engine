"""Phase 11 acceptance: speculative decoding correctness and the acceleration gates.

Greedy output must equal target-only decoding exactly. Stochastic verification is
checked against its exact output distribution by enumerating the injected draws.
Rollback, cancellation and EOS/length boundaries are checked on the real models.
"""

import pytest
import torch

from custom_lllm_infereence_engine.engine import acceleration
from custom_lllm_infereence_engine.engine.acceleration import (
    UnsupportedAccelerationError,
    require,
)
from custom_lllm_infereence_engine.engine.runtime.engine import (
    FinishReason,
    GenerationEngine,
)
from custom_lllm_infereence_engine.engine.runtime.request import (
    InferenceRequest,
    SamplingParams,
)
from custom_lllm_infereence_engine.engine.speculative import (
    SpeculativeConfig,
    SpeculativeDecoder,
    filtered_probs,
    verify_greedy,
    verify_stochastic,
)
from custom_lllm_infereence_engine.engine.tokenizer import (
    TokenizerConfig,
    TokenizerManager,
)
from custom_lllm_infereence_engine.harness.tiny import (
    build_tiny_model,
    write_byte_tokenizer,
)

PROMPTS = ["speculate on this", "another, longer prompt for the draft", "x"]


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    directory = write_byte_tokenizer(tmp_path_factory.mktemp("spec_tok"))
    return TokenizerManager(TokenizerConfig(str(directory), local_files_only=True))


@pytest.fixture(scope="module")
def target():
    return build_tiny_model(seed=0).eval()


@pytest.fixture(scope="module")
def weak_draft():
    return build_tiny_model(seed=1).eval()


def request(prompt, max_new=8, temperature=0.0, top_k=0, top_p=1.0, rid="r"):
    return InferenceRequest(
        prompt=prompt,
        request_id=rid,
        sampling_params=SamplingParams(
            temperature=temperature, top_k=top_k, top_p=top_p, max_new_tokens=max_new
        ),
    )


def decoder(target, draft, tokenizer, k=4):
    return SpeculativeDecoder(
        target,
        draft,
        tokenizer,
        SpeculativeConfig(enabled=True, num_draft_tokens=k),
        context_limit=256,
    )


def target_only(target, tokenizer, req, seed=None):
    return list(
        GenerationEngine(target, tokenizer).generate(req, seed=seed).generated_token_ids
    )


class TestGreedyVerification:

    def test_accepts_matching_prefix_and_emits_the_correction(self):
        logits = torch.full((4, 5), -10.0)
        for row, token in enumerate([2, 3, 1, 0]):
            logits[row, token] = 5.0
        accepted, emitted = verify_greedy([2, 4, 1], logits)
        assert accepted == 1 and emitted == [2, 3]

    def test_full_acceptance_emits_the_bonus_token(self):
        logits = torch.full((3, 5), -10.0)
        logits[0, 1], logits[1, 2], logits[2, 3] = 5.0, 5.0, 5.0
        assert verify_greedy([1, 2], logits) == (2, [1, 2, 3])

    def test_row_count_is_checked(self):
        with pytest.raises(ValueError):
            verify_greedy([1, 2], torch.zeros(2, 5))


class TestGreedyParity:

    @pytest.mark.parametrize("k", [1, 2, 4])
    def test_speculative_greedy_equals_target_only_for_a_weak_draft(
        self, target, weak_draft, tokenizer, k
    ):
        spec = decoder(target, weak_draft, tokenizer, k=k)
        for index, prompt in enumerate(PROMPTS):
            expected = target_only(target, tokenizer, request(prompt))
            result = spec.generate(request(prompt, rid=f"s{index}"))
            assert list(result.generated_token_ids) == expected

    def test_a_perfect_draft_accepts_everything_and_is_still_exact(
        self, target, tokenizer
    ):
        spec = decoder(target, target, tokenizer, k=4)
        expected = target_only(target, tokenizer, request(PROMPTS[0]))
        result = spec.generate(request(PROMPTS[0]))
        assert list(result.generated_token_ids) == expected
        assert result.stats.acceptance_rate == pytest.approx(1.0)
        assert result.stats.wasted_draft_tokens == 0

    def test_a_weak_draft_wastes_tokens_and_the_stats_add_up(
        self, target, weak_draft, tokenizer
    ):
        result = decoder(target, weak_draft, tokenizer, k=4).generate(
            request(PROMPTS[1], max_new=12)
        )
        stats = result.stats
        assert stats.proposed == stats.accepted + stats.wasted_draft_tokens
        assert 0.0 <= stats.acceptance_rate <= 1.0
        assert stats.rounds == len(stats.history) and stats.emitted == len(
            result.generated_token_ids
        )


class TestStochasticVerification:

    VOCAB = 3

    def grid_draws(self, size=400):
        return [(index + 0.5) / size for index in range(size)]

    def exact_first_token_distribution(self, draft_probs, target_probs, grid=400):
        """Enumerate every draft token and every draw; return P(first emitted token)."""
        values = self.grid_draws(grid)
        out = torch.zeros(self.VOCAB, dtype=torch.float64)
        for draft_token in range(self.VOCAB):
            weight = float(draft_probs[draft_token])
            if weight == 0.0:
                continue
            for accept_u in values:
                for categorical_u in values:
                    draws = iter([accept_u])

                    def uniform():
                        return next(draws)

                    def categorical(distribution, u=categorical_u):
                        cumulative = torch.cumsum(distribution.double(), 0)
                        index = int(
                            torch.searchsorted(
                                cumulative,
                                torch.tensor(
                                    [u * cumulative[-1].item()], dtype=torch.float64
                                ),
                            )
                        )
                        return min(index, distribution.shape[0] - 1)

                    _, emitted = verify_stochastic(
                        [draft_token],
                        torch.tensor([draft_probs.tolist()], dtype=torch.float32),
                        torch.stack([target_probs, target_probs]),
                        draw_uniform=uniform,
                        draw_categorical=categorical,
                    )
                    out[emitted[0]] += weight / (grid * grid)
        return out

    @pytest.mark.parametrize(
        "q, p",
        [
            ([0.6, 0.3, 0.1], [0.2, 0.5, 0.3]),
            ([0.1, 0.1, 0.8], [0.7, 0.2, 0.1]),
            ([1 / 3, 1 / 3, 1 / 3], [0.5, 0.25, 0.25]),
        ],
    )
    def test_the_emitted_token_has_exactly_the_target_distribution(self, q, p):
        draft_probs = torch.tensor(q)
        target_probs = torch.tensor(p)
        distribution = self.exact_first_token_distribution(
            draft_probs, target_probs, grid=200
        )
        assert torch.allclose(distribution.float(), target_probs, atol=0.01), (
            distribution,
            target_probs,
        )

    def test_a_draft_token_with_zero_target_probability_is_always_rejected(self):
        draft_probs = torch.tensor([[0.0, 1.0]]).reshape(1, 2)
        target_probs = torch.tensor([[1.0, 0.0], [0.5, 0.5]])
        draws = iter([0.999])
        accepted, emitted = verify_stochastic(
            [1],
            draft_probs,
            target_probs,
            draw_uniform=lambda: next(draws),
            draw_categorical=lambda d: int(torch.argmax(d)),
        )
        assert accepted == 0 and emitted == [0]

    def test_zero_draft_probability_for_a_sampled_token_is_an_error(self):
        with pytest.raises(ValueError):
            verify_stochastic(
                [1],
                torch.tensor([[1.0, 0.0]]),
                torch.tensor([[0.5, 0.5], [0.5, 0.5]]),
                draw_uniform=lambda: 0.0,
                draw_categorical=lambda d: 0,
            )

    def test_filtered_probs_matches_the_sampler_filters(self):
        logits = torch.tensor([3.0, 2.0, 1.0, 0.0])
        probs = filtered_probs(logits, temperature=1.0, top_k=2, top_p=1.0)
        assert probs[2:].sum() == 0 and probs.sum().item() == pytest.approx(1.0)


class TestSeededStochasticDecoding:

    def test_the_same_seed_reproduces_the_same_tokens(
        self, target, weak_draft, tokenizer
    ):
        spec = decoder(target, weak_draft, tokenizer, k=3)
        first = spec.generate(
            request(PROMPTS[0], temperature=1.0, top_k=8, rid="a"), seed=5
        )
        second = spec.generate(
            request(PROMPTS[0], temperature=1.0, top_k=8, rid="b"), seed=5
        )
        assert first.generated_token_ids == second.generated_token_ids

    def test_cancellation_leaves_the_decoder_clean_for_the_next_request(
        self, target, weak_draft, tokenizer
    ):
        spec = decoder(target, weak_draft, tokenizer, k=3)
        calls = {"n": 0}

        def cancel_after_one_round() -> bool:
            calls["n"] += 1
            return calls["n"] > 1

        cancelled = spec.generate(
            request(PROMPTS[1], max_new=40, rid="c"),
            cancel_check=cancel_after_one_round,
        )
        assert cancelled.finish_reason is FinishReason.CANCELLED
        fresh = decoder(target, weak_draft, tokenizer, k=3).generate(
            request(PROMPTS[0], rid="f")
        )
        reused = spec.generate(request(PROMPTS[0], rid="g"))
        assert reused.generated_token_ids == fresh.generated_token_ids


class TestBoundaries:

    def test_length_stops_exactly_at_max_new_tokens(
        self, target, weak_draft, tokenizer
    ):
        result = decoder(target, weak_draft, tokenizer, k=4).generate(
            request(PROMPTS[0], max_new=3)
        )
        assert result.finish_reason is FinishReason.LENGTH
        assert len(result.generated_token_ids) == 3

    def test_eos_in_the_middle_of_a_round_stops_the_request(
        self, target, weak_draft, tokenizer
    ):
        first = target_only(target, tokenizer, request(PROMPTS[0], max_new=1))[0]
        stopping = TokenizerManager(
            TokenizerConfig(
                tokenizer.config.model_id, local_files_only=True, eos_override=first
            )
        )
        result = SpeculativeDecoder(
            target,
            weak_draft,
            stopping,
            SpeculativeConfig(enabled=True, num_draft_tokens=4),
            context_limit=256,
        ).generate(request(PROMPTS[0]))
        assert result.finish_reason is FinishReason.EOS
        assert result.generated_token_ids == (first,)
        assert result.text == ""

    def test_context_overflow_is_rejected_before_work(
        self, target, weak_draft, tokenizer
    ):
        spec = SpeculativeDecoder(
            target,
            weak_draft,
            tokenizer,
            SpeculativeConfig(enabled=True),
            context_limit=8,
        )
        with pytest.raises(ValueError, match="context limit"):
            spec.generate(request(PROMPTS[1], max_new=20))


class TestFlagsAndCapabilities:

    def test_speculation_is_off_by_default(self):
        assert SpeculativeConfig.from_env({}).enabled is False

    def test_the_flag_turns_it_on_and_bad_values_are_rejected(self):
        assert SpeculativeConfig.from_env(
            {"ENGINE_SPECULATIVE": "1", "ENGINE_SPECULATIVE_TOKENS": "6"}
        ) == SpeculativeConfig(True, 6)
        with pytest.raises(ValueError):
            SpeculativeConfig.from_env({"ENGINE_SPECULATIVE": "maybe"})

    def test_a_disabled_config_cannot_build_a_decoder(
        self, target, weak_draft, tokenizer
    ):
        with pytest.raises(RuntimeError, match="ENGINE_SPECULATIVE"):
            SpeculativeDecoder(
                target,
                weak_draft,
                tokenizer,
                SpeculativeConfig(enabled=False),
                context_limit=64,
            )

    def test_mismatched_vocabularies_are_rejected(self, target, tokenizer):
        from transformers import LlamaConfig, LlamaForCausalLM

        other = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=50,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=64,
            )
        ).eval()
        with pytest.raises(ValueError, match="vocabulary"):
            SpeculativeDecoder(
                target,
                other,
                tokenizer,
                SpeculativeConfig(enabled=True),
                context_limit=64,
            )

    def test_an_unsupported_accelerated_path_fails_clearly(self):
        with pytest.raises(
            UnsupportedAccelerationError,
            match="packed_quantized_execution is unsupported",
        ):
            require("packed_quantized_execution")
        with pytest.raises(UnsupportedAccelerationError):
            acceleration.enforce_requested(
                {"ENGINE_ACCELERATION": "packed_quantized_execution"}
            )
        acceleration.enforce_requested({"ENGINE_ACCELERATION": "sdpa_attention"})

    def test_the_capability_report_lists_every_path_with_a_status(self):
        report = acceleration.report()
        assert set(report["paths"]) == set(acceleration.CAPABILITIES)
        assert all(entry["status"] for entry in report["paths"].values())
