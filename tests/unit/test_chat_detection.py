from custom_lllm_infereence_engine.serving.app import _is_chat_model


def test_a_base_model_is_not_chat_even_with_a_template():
    assert _is_chat_model("Qwen/Qwen2.5-0.5B", has_template=True) is False


def test_a_chat_tuned_model_uses_the_chat_endpoint():
    assert _is_chat_model("Qwen/Qwen2.5-0.5B-Instruct", has_template=False) is True


def test_unlisted_models_fall_back_to_the_template():
    assert _is_chat_model("someone/unlisted", has_template=True) is True
    assert _is_chat_model("someone/unlisted", has_template=False) is False
