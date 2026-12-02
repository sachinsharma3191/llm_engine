"""Fetch the configured checkpoint into the model cache, then exit.

Run as the ``model-init`` Compose service so the backend starts with weights
already on disk. Only the files the engine loads are fetched: config,
tokenizer and safetensors weights.
"""

import os
import sys

from huggingface_hub import snapshot_download

ALLOW = ["*.json", "*.safetensors", "*.txt", "tokenizer*", "merges.txt", "vocab*"]


def model_ids() -> list[str]:
    """ENGINE_MODEL_IDS (comma-separated) wins; otherwise the single ENGINE_MODEL_ID."""
    many = os.environ.get("ENGINE_MODEL_IDS", "").strip()
    if many:
        return [item.strip() for item in many.split(",") if item.strip()]
    return [os.environ.get("ENGINE_MODEL_ID", "Qwen/Qwen2.5-0.5B")]


def main() -> int:
    if os.environ.get("ENGINE_BUILDER"):
        print("ENGINE_BUILDER is set; nothing to prefetch", flush=True)
        return 0
    revision = os.environ.get("ENGINE_REVISION") or None
    token = os.environ.get("HF_TOKEN") or None
    for model_id in model_ids():
        path = snapshot_download(
            repo_id=model_id, revision=revision, allow_patterns=ALLOW, token=token
        )
        print(f"prefetched {model_id} at {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
