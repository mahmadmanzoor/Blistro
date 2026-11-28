# One image, two processes: the API (default CMD) and the ingestion worker
# (`python -m app.worker`). Deploy them as two services from the same image.
FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/app/.venv \
    PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH" HF_HOME=/app/.cache/huggingface
WORKDIR /app

# Dependencies first so code changes don't bust the layer cache. CPU-only torch.
COPY pyproject.toml uv.lock .python-version ./
COPY scripts/install_deps_cpu.sh scripts/
RUN scripts/install_deps_cpu.sh

# Bake the embedding model into the image so the first request doesn't download it.
ARG EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
ENV TIKTOKEN_CACHE_DIR=/app/.cache/tiktoken
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('${EMBEDDING_MODEL}')" \
 && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

COPY app ./app

RUN useradd --create-home --uid 10001 appuser && chown -R appuser /app/.cache
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers"]
