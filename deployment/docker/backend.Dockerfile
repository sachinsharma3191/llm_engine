# syntax=docker/dockerfile:1
# Backend image: one image with two roles. The model service runs the engine;
# the main backend (gateway) holds no model. Compose sets the command per service.
# No secrets are baked in; every setting comes from ENGINE_* variables at run time.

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
RUN useradd --create-home --uid 10001 engine \
 && mkdir -p /home/engine/.cache/huggingface /home/engine/var/reports \
 && chown -R engine:engine /home/engine/.cache /home/engine/var
COPY --from=build /app/.venv /app/.venv
COPY --from=build /app/src /app/src
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/engine/.cache/huggingface \
    ENGINE_PORT=8000
WORKDIR /app
USER engine
EXPOSE 8000
# Ready means the engine has loaded and is accepting work. Startup can take minutes
# on the first run while weights download, hence the long start period.
HEALTHCHECK --interval=10s --timeout=5s --start-period=180s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=4).status == 200 else 1)"
STOPSIGNAL SIGTERM
CMD ["uvicorn", "custom_lllm_infereence_engine.serving.main:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "30"]
