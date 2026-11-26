from time import perf_counter
import tracemalloc

from custom_lllm_infereence_engine.engine.model.config import (
    ModelConfigLoader,
)

MODEL_ID = "Qwen/Qwen2.5-0.5B"


def main():

    tracemalloc.start()
    start = perf_counter()

    config = ModelConfigLoader.load(MODEL_ID)

    elapsed = perf_counter() - start

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print("\n--- Model Configuration ---")

    print("Model ID:", config.model_id)
    print("Model type:", config.model_type)
    print("Hidden size:", config.hidden_size)
    print("Layers:", config.num_hidden_layers)
    print("Attention heads:", config.num_attention_heads)
    print("KV heads:", config.num_key_value_heads)
    print("Head dimension:", config.head_dim)
    print("Vocabulary size:", config.vocab_size)
    print("Intermediate size:", config.intermediate_size)
    print("Maximum positions:", config.max_position_embeddings)
    print("RoPE theta:", config.rope_theta)
    print("Tied embeddings:", config.tie_word_embeddings)

    print("\n--- Attention Architecture ---")

    print("MHA:", config.is_mha)
    print("GQA:", config.is_gqa)
    print("MQA:", config.is_mqa)
    print("Group size:", config.gqa_group_size)

    print("\n--- Performance Metrics ---")

    print(f"Loading time: {elapsed * 1000:.2f} ms")
    print(f"Current Python memory: {current / 1024**2:.2f} MiB")
    print(f"Peak Python memory: {peak / 1024**2:.2f} MiB")

    print("\n--- Integration Validation ---")

    checks = {
        "Model type": config.model_type == "qwen2",
        "Hidden size": config.hidden_size == 896,
        "Layers": config.num_hidden_layers == 24,
        "Attention heads": config.num_attention_heads == 14,
        "KV heads": config.num_key_value_heads == 2,
        "Head dimension": config.head_dim == 64,
        "Vocabulary": config.vocab_size == 151936,
        "Intermediate size": config.intermediate_size == 4864,
        "Maximum positions": config.max_position_embeddings == 32768,
        "GQA architecture": config.is_gqa,
        "Not MHA": not config.is_mha,
        "Not MQA": not config.is_mqa,
        "Group size": config.gqa_group_size == 7,
    }

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    passed_count = sum(checks.values())

    print(f"\nPassed: {passed_count}/{len(checks)}")

    if not all(checks.values()):
        raise RuntimeError("Integration validation failed")

    print("Integration experiment: SUCCESS")


if __name__ == "__main__":
    main()
