# What the engine can integrate: model survey

Source: `benchmarks/survey_models.py`, run against the Hugging Face Hub on the
150 most-downloaded `text-generation` models (`survey.md` and `survey.json` in this folder).

## What "loadable" means here

Compatibility is judged from the model's `architectures` field only. A
`loadable` label means the architecture is in the standard decoder list
(Llama, Qwen2, Qwen3, Mistral, Phi-3, Gemma and Gemma-2). It does not mean the
model was run. Only the entries marked `tested` in `serving/catalog.py` have
loaded and generated here.

## Survey counts (150 models)

| Status | Count | Notes |
| --- | ---: | --- |
| loadable (architecture on the standard decoder list) | 47 | mostly Qwen2, Qwen3, Llama, Mistral |
| unverified (decoder-like, not on the tested list) | 51 | GPT-2, GPT-NeoX, Gemma-4, and others |
| not supported (MoE, MLA attention, state-space) | 6 | DeepSeek-V3 family and similar |
| unknown (no architecture in config) | 46 | cannot classify without loading |

The survey cannot cover "all models": the Hub holds far more than 150
text-generation checkpoints. The count is a sample of the most-downloaded ones.

## Shortlist: ungated, 8B or smaller, standard decoder

| Model | Params (B) | License | Status here |
| --- | ---: | --- | --- |
| Qwen/Qwen2.5-0.5B (base) | 0.49 | apache-2.0 | tested (loads, parity, generates) |
| Qwen/Qwen2.5-0.5B-Instruct | 0.49 | apache-2.0 | tested (chat endpoint, factuality eval) |
| Qwen/Qwen2.5-1.5B-Instruct | 1.54 | apache-2.0 | downloaded, eval pending |
| Qwen/Qwen2.5-3B-Instruct | 3.09 | other (license file) | not tested |
| Qwen/Qwen3-0.6B | 0.75 | apache-2.0 | not tested (Qwen3 path unverified) |
| Qwen/Qwen3-1.7B | 2.03 | apache-2.0 | not tested |
| Qwen/Qwen3-4B-Instruct-2507 | 4.02 | apache-2.0 | not tested |
| HuggingFaceTB/SmolLM2-135M-Instruct | 0.13 | apache-2.0 | not tested (Llama architecture) |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 1.1 | apache-2.0 | not tested (Llama architecture) |
| mistralai/Mistral-7B-Instruct-v0.2 | 7.24 | apache-2.0 | not tested (needs about 15 GB in fp16) |
| Qwen/Qwen2.5-7B-Instruct | 7.62 | apache-2.0 | not tested (needs about 16 GB in fp16) |

## Excluded, with reasons

- **Gated (need a Hub token and license acceptance):** five loadable entries, including the Llama 3.2 instruct models. Supported through `HF_TOKEN`.
- **Quantized checkpoints** (AWQ, FP8, GPTQ): need their kernel libraries, which the engine does not provide. Packed low-bit execution is explicitly unsupported.
- **Mixture-of-experts and MLA models** (Qwen3-MoE, Qwen3.5-MoE, DeepSeek-V3 family): unsupported by the current KV layout.

## Recommended integration order

1. Qwen2.5-1.5B-Instruct: run the factuality evaluation, the same as the 0.5B run.
2. Qwen3-0.6B and Qwen3-1.7B: a new architecture family, so run the parity checks first.
3. A Llama-architecture small model (SmolLM2-135M-Instruct): covers the Llama path without gating.
4. Mistral-7B and Qwen2.5-7B only on a host with enough memory.
