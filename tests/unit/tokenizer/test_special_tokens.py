from dataclasses import FrozenInstanceError

import pytest

from custom_lllm_infereence_engine.engine.tokenizer import (
    EOSSource,
    PaddingTokenPolicy,
    SpecialTokenManager,
    TokenizerConfig,
    VocabularyManager,
)


def specials(
    backend,
    *,
    policy=PaddingTokenPolicy.REQUIRE_EXISTING,
    override=None,
    pad_id=None,
    **kwargs,
):
    return SpecialTokenManager(
        backend,
        VocabularyManager(backend),
        TokenizerConfig(
            "test",
            padding_token_policy=policy,
            eos_override=override,
            pad_eos_token_id=pad_id,
        ),
        **kwargs,
    )


def test_special_roles_and_membership(backend):
    for role in ("pad", "sep", "cls", "mask"):
        setattr(backend, f"{role}_token", "<start>")
        setattr(backend, f"{role}_token_id", 3)
    tokens = specials(backend, generation_eos=19)
    info = tokens.info
    assert info.bos_token == "<start>" and info.bos_token_id == 3
    assert info.unk_token == "<unk>" and info.unk_token_id == 1
    assert info.additional_special_token_ids == (12,)
    assert info.all_special_token_ids == frozenset({1, 3, 8, 12})
    assert tuple(item.token for item in info.all_special_tokens) == (
        "<start>",
        "<end>",
        "<unk>",
        "<role>",
    )
    assert info.pad == info.bos == info.sep == info.cls == info.mask
    assert info.padding_available and not info.pad_is_eos
    tokens.validate_padding_available()
    assert (
        tokens.is_special(12)
        and not tokens.is_special(19)
        and not tokens.is_special(True)
    )
    assert tokens.is_eos(19) and not tokens.is_eos(8) and not tokens.is_eos(True)
    with pytest.raises(FrozenInstanceError):
        info.eos_token_ids = frozenset()
    backend.assert_not_called()


def test_all_named_roles_can_be_absent(backend):
    for role in ("bos", "eos", "unk"):
        setattr(backend, f"{role}_token", None)
        setattr(backend, f"{role}_token_id", None)
    backend.all_special_tokens = ["<role>"]
    backend.all_special_ids = [12]
    info = specials(backend).info
    assert info.bos_token is info.bos_token_id is info.eos is None
    assert info.unk_token is info.unk_token_id is info.pad is None
    assert not info.eos_token_ids and info.eos_source is None
    assert not info.padding_available and not info.pad_is_eos


@pytest.mark.parametrize(
    ("override", "generation", "model", "source", "expected", "conflicts"),
    [
        (
            [12, 12, 19],
            (8, 12),
            8,
            EOSSource.ENGINE,
            {12, 19},
            (EOSSource.GENERATION, EOSSource.MODEL, EOSSource.TOKENIZER),
        ),
        (
            None,
            [12, 12],
            8,
            EOSSource.GENERATION,
            {12},
            (EOSSource.MODEL, EOSSource.TOKENIZER),
        ),
        (None, None, frozenset({8}), EOSSource.MODEL, {8}, ()),
        (None, None, None, EOSSource.TOKENIZER, {8}, ()),
        (
            [],
            8,
            None,
            EOSSource.ENGINE,
            set(),
            (EOSSource.GENERATION, EOSSource.TOKENIZER),
        ),
    ],
)
def test_eos_precedence(
    backend, override, generation, model, source, expected, conflicts
):
    info = specials(
        backend, override=override, generation_eos=generation, model_eos=model
    ).info
    assert isinstance(info.eos_token_ids, frozenset)
    assert info.eos_token_ids == expected
    assert info.eos_source is source
    assert info.eos_conflicts == conflicts
    original = {
        key: tuple(value) if isinstance(value, list) else value
        for key, value in [
            (EOSSource.ENGINE, override),
            (EOSSource.GENERATION, generation),
            (EOSSource.MODEL, model),
            (EOSSource.TOKENIZER, 8),
        ]
    }
    assert dict(info.eos_definitions) == original
    assert info.eos.token_id == 8


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("generation_eos", True, TypeError),
        ("model_eos", -1, ValueError),
        ("generation_eos", [9], ValueError),
        ("model_eos", [8.0], TypeError),
        ("model_output_vocab_size", 12, ValueError),
        ("model_output_vocab_size", False, TypeError),
    ],
)
def test_invalid_eos_or_output_dimension(backend, field, value, error):
    with pytest.raises(error):
        specials(backend, **{field: value})


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("bos_token_id", 8, "Inconsistent"),
        ("bos_token_id", False, "Invalid tokenizer"),
        ("bos_token_id", 2, "Invalid tokenizer"),
        ("bos_token_id", None, "Incomplete"),
        ("bos_token", None, "Incomplete"),
        ("extra_special_tokens_ids", [9], "Invalid tokenizer"),
        ("all_special_ids", [], "zip"),
        ("all_special_ids", [3, 8, 1, 9], "Invalid tokenizer"),
    ],
)
def test_invalid_special_metadata(backend, field, value, match):
    setattr(backend, field, value)
    with pytest.raises(ValueError, match=match):
        specials(backend)


def test_invalid_empty_collection_member(backend):
    backend.extra_special_tokens = [None]
    backend.extra_special_tokens_ids = [None]
    with pytest.raises(ValueError, match="Missing token"):
        specials(backend)


def test_pad_policies_with_existing_pad(backend):
    backend.pad_token = "<end>"
    backend.pad_token_id = 8
    for policy in (
        PaddingTokenPolicy.REQUIRE_EXISTING,
        PaddingTokenPolicy.USE_EOS_AS_PAD,
    ):
        info = specials(backend, policy=policy, generation_eos=(8, 12)).info
        assert info.effective_pad == info.pad == info.eos
        assert not info.reused_eos_as_pad and info.pad_is_eos

    tokens = specials(backend, policy=PaddingTokenPolicy.DISABLED)
    assert tokens.info.pad == tokens.info.eos
    assert tokens.info.effective_pad is None and not tokens.info.padding_available
    with pytest.raises(ValueError, match="disabled"):
        tokens.validate_padding_available()


def test_pad_can_alias_tokenizer_eos_even_when_generation_eos_differs(backend):
    backend.get_vocab.return_value["<end_alias>"] = 8
    backend.pad_token = "<end_alias>"
    backend.pad_token_id = 8
    assert specials(backend, generation_eos=19).info.pad_is_eos


def test_pad_eos_reuse_is_metadata_only(backend):
    policy = PaddingTokenPolicy.USE_EOS_AS_PAD
    before = backend.get_vocab.return_value.copy()
    info = specials(backend, policy=policy).info
    assert info.pad is None and info.effective_pad == info.eos
    assert info.reused_eos_as_pad and info.pad_is_eos
    assert backend.pad_token is None
    assert backend.get_vocab.return_value == before
    backend.add_tokens.assert_not_called()
    backend.add_special_tokens.assert_not_called()

    with pytest.raises(ValueError, match="Multiple EOS"):
        specials(backend, policy=policy, generation_eos=(8, 19))
    with pytest.raises(ValueError, match="must identify"):
        specials(backend, policy=policy, generation_eos=(8, 19), pad_id=12)
    info = specials(backend, policy=policy, generation_eos=(8, 19), pad_id=19).info
    assert info.effective_pad.token_id == 19 and info.pad_is_eos
    assert 19 not in info.all_special_token_ids
    assert (
        specials(
            backend, policy=policy, generation_eos=19, pad_id=8
        ).info.effective_pad.token_id
        == 8
    )


def test_pad_reuse_requires_eos_or_explicit_selection(backend):
    backend.eos_token = backend.eos_token_id = None
    policy = PaddingTokenPolicy.USE_EOS_AS_PAD
    with pytest.raises(ValueError, match="requires a tokenizer EOS"):
        specials(backend, policy=policy)
    with pytest.raises(ValueError, match="must identify"):
        specials(backend, policy=policy, pad_id=8)
    assert specials(
        backend, policy=policy, generation_eos=8, pad_id=8
    ).info.padding_available


def test_special_output_range_checked_even_for_engine_only_eos(backend):
    with pytest.raises(ValueError, match="Special token ID 19"):
        specials(backend, generation_eos=19, model_output_vocab_size=19)
    assert specials(backend, generation_eos=19, model_output_vocab_size=20).is_eos(19)
