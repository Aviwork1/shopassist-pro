# syntax=docker/dockerfile:1
# ShopAssist app image. Two stages: build (deps + embedding model) and a slim, non-root runtime.
# No secret is ever copied in: keys arrive at run time from docker-compose.yml.

# ---------------------------------------------------------------- build
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project

# Download the embedding model NOW, so the running container never needs the internet.
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ENV FASTEMBED_CACHE_PATH=/models
RUN /app/.venv/bin/python -c "from fastembed import TextEmbedding; TextEmbedding('${EMBEDDING_MODEL}')"

# ---------------------------------------------------------------- runtime
FROM python:3.12-slim
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/models HF_HUB_OFFLINE=1 \
    WEB_CONCURRENCY=2
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY --from=build --chown=app:app /models /models
COPY --chown=app:app app ./app
COPY --chown=app:app prompts ./prompts
COPY --chown=app:app knowledge ./knowledge
COPY --chown=app:app data ./data
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status == 200 else 1)"
# uvicorn reads the worker count from WEB_CONCURRENCY. Sessions live in Redis, so workers/replicas can scale.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--no-server-header", "--timeout-graceful-shutdown", "20"]
