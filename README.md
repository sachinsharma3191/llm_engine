# custom-lllm-infereence-engine

A from-scratch inference engine on PyTorch and Hugging Face checkpoints: a KV cache
with prefix reuse, continuous batching, data-parallel and tensor-parallel execution,
prefill/decode disaggregation, reliability controls, an HTTP API with SSE streaming,
a Next.js console, and deployment files.

What is verified here is listed under [Status](#status). Anything marked pending
needs hardware this repository has not been run on.

## Quick start

Requires Python 3.13+, [uv](https://docs.astral.sh/uv/), and Node 22 for the frontend.

```bash
uv sync --locked --extra serving        # engine, tests and the HTTP server
uv run pytest -q                        # offline suite; no model download
```

### Serve a real model (CPU, Apple GPU via MPS, or CUDA)

```bash
ENGINE_MODEL_ID=Qwen/Qwen2.5-0.5B ENGINE_DEVICE=cpu \
  uv run uvicorn custom_lllm_infereence_engine.serving.main:app --port 8000
curl -s localhost:8000/health/ready
curl -s localhost:8000/v1/completions -H 'content-type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":8}'
```

On Apple Silicon, run natively to use the GPU through MPS:

```bash
deployment/native/run-mps.sh            # ENGINE_DEVICE defaults to mps
```

CUDA hosts set `ENGINE_DEVICE=cuda`, or use the Compose overlay below.

### Console (Next.js)

```bash
cd frontend
npm ci
ENGINE_API_URL=http://127.0.0.1:8000 npm run dev    # or: npm run build && npm start
```

The browser talks only to the console's own routes. The engine URL and any
`ENGINE_API_KEY` stay on the server.

### Docker Compose (full stack)

Three services start in order: `model-init` fetches the checkpoint into the
`hf-cache` volume and exits, then `backend` (the engine) becomes healthy, then
`frontend` (the console) starts.

```bash
cp deployment/docker/.env.example deployment/docker/.env   # set ENGINE_ADMIN_TOKEN
# Reuse your host Hugging Face cache, so weights are not downloaded again:
export HOST_HF_CACHE=$HOME/.cache/huggingface
docker compose -f deployment/docker/compose.yaml -f deployment/docker/compose.host-cache.yaml up --build -d --wait
# console: http://localhost:3000   API: http://localhost:8000
docker compose -f deployment/docker/compose.yaml -f deployment/docker/compose.host-cache.yaml down
```

Without the host cache, drop the second `-f` and `HOST_HF_CACHE`: the first start
downloads the model into the `hf-cache` volume. Add `-f deployment/docker/compose.cuda.yaml`
on NVIDIA hosts (not verified here) or `-f deployment/docker/compose.monitoring.yaml`
for Prometheus on port 9090.

Only the model cache persists. KV state lives only as long as the backend process.

## Configuration

All settings are `ENGINE_*` environment variables. Defaults live in
`src/custom_lllm_infereence_engine/serving/settings.py`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `ENGINE_MODEL_ID` | `Qwen/Qwen2.5-0.5B` | Hugging Face model id |
| `ENGINE_DEVICE` | auto | `cpu`, `mps` or `cuda` |
| `ENGINE_DTYPE` | `float32` | `float32`, `float16` or `bfloat16` |
| `ENGINE_BLOCK_SIZE` / `ENGINE_NUM_BLOCKS` | `16` / `512` | KV block size and pool size |
| `ENGINE_MAX_ACTIVE` / `ENGINE_MAX_WAITING` | `8` / `64` | scheduler admission limits |
| `ENGINE_MAX_CONCURRENT` | `32` | concurrent HTTP requests before 429 |
| `ENGINE_DEADLINE_SECONDS` | `120` | default per-request deadline |
| `ENGINE_ADMIN_TOKEN` | unset | enables `/admin/drain` and `/admin/resume` |
| `ENGINE_BUILDER` | unset | `module:function` replacement loader (the offline harness uses this) |

## HTTP API

| Method and path | Purpose |
| --- | --- |
| `GET /health/live` | process and engine thread are alive |
| `GET /health/ready` | accepting work; reports device and dtype |
| `GET /v1/models` | the served model |
| `POST /v1/completions` | JSON, or SSE with `"stream": true` |
| `POST /v1/chat/completions` | only when the tokenizer ships a chat template |
| `POST /admin/drain`, `POST /admin/resume` | operator control, needs `x-admin-token` |
| `GET /metrics` | Prometheus text |

Finish reasons are `stop`, `length`, `cancelled` or `timeout`. A failed generation
returns HTTP 500, or an `event: error` frame in a stream. Errors always look like
`{"error": {"type": ..., "message": ...}}`.

## Layout

```
src/custom_lllm_infereence_engine/
  engine/        tokenizer, model loading, executor, sampling, KV memory, scheduler, runtime
  distributed/   data-parallel workers, Gloo tensor parallel, support matrix
  disaggregated/ prefill/decode workers, handoff packet, transports, leases
  reliability/   lifecycle, deadlines, drain, restart, retries
  observability/ metrics registry (fixed labels) and redacting event log
  serving/       FastAPI app (optional extra)
  harness/       offline tiny model and byte tokenizer for tests and CI
frontend/        Next.js console with server-side proxy routes
deployment/      Dockerfiles, Compose, monitoring, staged Kubernetes, native MPS launch
tests/           unit, integration, end-to-end and frontend-proxy suites
docs/            roadmap prompts, checkpoint records, reports
```

## Tests

```bash
uv run pytest -q                                   # everything offline
RUN_MODEL_TESTS=1 uv run pytest -q -k qwen_generation   # real Qwen2.5-0.5B checkpoint
cd frontend && npm test && npm run build           # console
```

## Status

Verified on this repository's CI-equivalent environment (CPU and Apple MPS, offline):

- Phases 1–7: engine, KV cache, scheduler, distributed, disaggregated, reliability, serving.
- Phase 8: console, 39 frontend tests, production build.
- Phase 9: end-to-end over real HTTP, failure drill, monitoring alert names, Compose validation.

Pending hardware verification (implemented, but not run on the required device):

- NVIDIA CUDA: single-GPU parity, multi-GPU tensor parallel, `compose.cuda.yaml`.
- AMD ROCm and Intel XPU: not probed.
- Multi-host disaggregation and cross-host transport.

Staged and not implemented: pipeline and expert parallelism, a distributed KV cache,
and Kubernetes rollout. See `src/custom_lllm_infereence_engine/distributed/__init__.py`
for the authoritative support matrix.
