from custom_lllm_infereence_engine.engine.model.config import (
    ModelConfigLoader,
)


def main():
    config = ModelConfigLoader.load("Qwen/Qwen2.5-0.5B")

    print("Model:", config.model_id)
    print("Model type:", config.model_type)
    print("Hidden size:", config.hidden_size)
    print("Layers:", config.num_hidden_layers)
    print("Attention heads:", config.num_attention_heads)
    print("KV heads:", config.num_key_value_heads)
    print("Head dimension:", config.head_dim)
    print("Vocabulary:", config.vocab_size)
    print("RoPE theta:", config.rope_theta)
    print("Tied embeddings:", config.tie_word_embeddings)

    print("\nAttention architecture:")

    print("MHA:", config.is_mha)
    print("GQA:", config.is_gqa)
    print("MQA:", config.is_mqa)
    print("Group size:", config.gqa_group_size)


if __name__ == "__main__":
    main()
