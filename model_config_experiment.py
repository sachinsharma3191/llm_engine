import json

from huggingface_hub import hf_hub_download

MODEL_ID = "Qwen/Qwen2.5-0.5B"

# Download only architecture metadata.
config_path = hf_hub_download(
    repo_id=MODEL_ID,
    filename="config.json",
)

with open(config_path, "r", encoding="utf-8") as file:
    config = json.load(file)

hidden_size = config["hidden_size"]
num_layers = config["num_hidden_layers"]
num_attention_heads = config["num_attention_heads"]

num_kv_heads = config.get(
    "num_key_value_heads",
    num_attention_heads,
)

head_dim = config.get("head_dim")

if head_dim is None:
    if hidden_size % num_attention_heads != 0:
        raise ValueError("Invalid attention dimensions")

    head_dim = hidden_size // num_attention_heads

print("Model:", MODEL_ID)
print("Model type:", config["model_type"])
print("Hidden size:", hidden_size)
print("Layers:", num_layers)
print("Attention heads:", num_attention_heads)
print("KV heads:", num_kv_heads)
print("Head dimension:", head_dim)
print("Vocabulary size:", config["vocab_size"])
print("Intermediate size:", config["intermediate_size"])
print("Maximum positions:", config["max_position_embeddings"])

gqa_group_size = num_attention_heads // num_kv_heads

print("GQA group size:", gqa_group_size)

# Calculate memory without allocating tensors.
bytes_per_element = 2  # FP16

kv_bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * bytes_per_element

print("\nKV cache bytes per token:", kv_bytes_per_token)

for context_length in [1024, 2048, 4096, 8192]:
    memory = kv_bytes_per_token * context_length

    print(f"Context {context_length}: " f"{memory / 1024 ** 2:.2f} MiB")
