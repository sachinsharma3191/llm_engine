#!/usr/bin/env bash
# Native macOS launch on Apple Silicon (MPS). Containers cannot reach the GPU on
# macOS, so this runs the backend directly on the host.
set -euo pipefail
cd "$(dirname "$0")/../.."
export ENGINE_DEVICE="${ENGINE_DEVICE:-mps}"
export ENGINE_DTYPE="${ENGINE_DTYPE:-float32}"
exec uv run --locked --extra serving uvicorn custom_lllm_infereence_engine.serving.main:app \
  --host "${ENGINE_HOST:-127.0.0.1}" --port "${ENGINE_PORT:-8000}" --timeout-graceful-shutdown 30
