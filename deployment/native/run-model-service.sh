#!/usr/bin/env bash
# Native model service for Apple Silicon. Runs the engine on the host (MPS when available)
# while the gateway, UI, Postgres and Redis stay in Docker. See compose.native-model.yaml.
set -euo pipefail
cd "$(dirname "$0")/../.."

# Shared secrets (admin token, state DB password) live in the compose .env file.
if [ -f deployment/docker/.env ]; then
  set -a
  . deployment/docker/.env
  set +a
fi

export ENGINE_MODEL_ID="${ENGINE_MODEL_ID:-Qwen/Qwen2.5-0.5B}"
export ENGINE_DEVICE="${ENGINE_DEVICE:-mps}"          # Apple GPU; set cpu to run on the CPU
# float16 on MPS is about 1.5x faster than float32 and gives the same greedy answers for the
# small Qwen models tested. CPU keeps float32, which is the safe default there.
if [ "$ENGINE_DEVICE" = "mps" ]; then
  export ENGINE_DTYPE="${ENGINE_DTYPE:-float16}"
else
  export ENGINE_DTYPE="${ENGINE_DTYPE:-float32}"
fi
export ENGINE_STATE_DB="${ENGINE_STATE_DB:-postgresql://engine:${STATE_DB_PASSWORD:-engine-local-only}@127.0.0.1:${STATE_DB_PORT:-5433}/engine}"
export ENGINE_CACHE_URL="${ENGINE_CACHE_URL:-redis://127.0.0.1:${CACHE_PORT:-6380}/0}"

# Reachable from the gateway container via host.docker.internal. Bind to loopback
# and let Docker Desktop forward; set ENGINE_HOST to 0.0.0.0 only on a trusted network.
exec uv run --locked --extra serving uvicorn custom_lllm_infereence_engine.model_service.main:app \
  --host "${ENGINE_HOST:-127.0.0.1}" --port "${NATIVE_MODEL_PORT:-8001}" --timeout-graceful-shutdown 30
