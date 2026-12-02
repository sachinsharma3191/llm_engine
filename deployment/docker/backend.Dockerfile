# syntax=docker/dockerfile:1
# Backend image: the FastAPI serving app on uvicorn. No secrets are baked in;
# every setting comes from ENGINE_* environment variables at run time.

FROM python:3.13-slim AS build
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
COPY --from=ghcr.io/astral-sh/uv:0.12.22 /uv /usr/local/bin/uv
WORKDIR /app
# Dependencies first: this layer only changes when the lock changes, so source
# edits do not re-download PyTorch.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --extra serving --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --extra serving --no-editable

FROM python:3.13-slim AS runtime
RUN useradd --create-home --uid 10001 engine && mkdir -p /data && chown engine /data
COPY --from=build /app/.venv /app/.venv
COPY --from=build /app/src /app/src
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/engine/.cache/huggingface \
    ENGINE_STATE_DB=/data/engine-state.sqlite3
WORKDIR /app
USER engine
# One image, two roles. The model service owns the engine and the model cache; the
# gateway holds no model. Compose sets the command for each service.
EXPOSE 8000 8001
STOPSIGNAL SIGTERM
CMD ["uvicorn", "custom_lllm_infereence_engine.serving.main:app", "--host", "0.0.0.0", "--port", "8001", "--timeout-graceful-shutdown", "30"]
