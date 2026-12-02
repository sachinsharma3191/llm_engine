"""Survey Hugging Face text-generation models and classify what this engine can run.

Queries the Hub for the most-downloaded text-generation models, reads each model's
architecture and gating, and marks compatibility against the architectures the
serving path is written for. Writes a Markdown table and a JSON file.

    python benchmarks/survey_models.py --limit 150 --out docs/claude-prompts/checkpoints/model-survey
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, model_info

# Architectures the generic decoder path (AutoModelForCausalLM + DynamicCache) is
# exercised on. Tested means a loaded run is recorded in serving/catalog.py.
DECODER_ARCHITECTURES = {
    "LlamaForCausalLM": "llama",
    "Qwen2ForCausalLM": "qwen2",
    "MistralForCausalLM": "mistral",
    "Phi3ForCausalLM": "phi3",
    "Gemma2ForCausalLM": "gemma2",
    "GemmaForCausalLM": "gemma",
    "Qwen3ForCausalLM": "qwen3",
}
UNSUPPORTED_HINTS = ("Mixtral", "DeepseekV", "Mamba", "RWKV", "Jamba", "Falcon", "GPTBigCode", "Bloom", "MPT", "Cohere")


def classify(architectures: list[str]) -> str:
    if not architectures:
        return "unknown: no architecture in config"
    arch = architectures[0]
    if arch in DECODER_ARCHITECTURES:
        return "loadable: standard decoder path"
    if any(hint in arch for hint in UNSUPPORTED_HINTS):
        return "not supported: non-standard attention, MoE or state-space"
    return "unverified: not in the tested decoder list"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--out", default="model-survey")
    args = parser.parse_args()
    api = HfApi()
    rows = []
    listed = api.list_models(pipeline_tag="text-generation", sort="downloads", limit=args.limit)
    for model in listed:
        try:
            info = model_info(model.id, files_metadata=False)
            config = info.config or {}
            architectures = config.get("architectures", [])
            size = None
            if info.safetensors is not None:
                size = round(info.safetensors.total / 1e9, 2)
            rows.append({
                "id": model.id,
                "downloads": getattr(info, "downloads", None),
                "architecture": architectures[0] if architectures else None,
                "gated": bool(info.gated),
                "license": next((t.split(":", 1)[1] for t in info.tags if t.startswith("license:")), None),
                "params_billion": size,
                "status": classify(architectures),
            })
        except Exception as exc:  # noqa: BLE001 - a survey row records the failure, not the crash
            rows.append({"id": model.id, "status": f"error: {type(exc).__name__}"})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "survey.json").write_text(json.dumps(rows, indent=2))
    lines = [
        "# Model survey",
        "",
        f"Queried {len(rows)} most-downloaded text-generation models on the Hub.",
        "",
        "| model | downloads | architecture | params (B) | gated | license | status |",
        "| --- | ---: | --- | ---: | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['id']} | {row.get('downloads') or ''} | {row.get('architecture') or ''} | "
            f"{row.get('params_billion') or ''} | {'yes' if row.get('gated') else 'no'} | "
            f"{row.get('license') or ''} | {row.get('status')} |"
        )
    (out / "survey.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
