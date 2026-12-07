FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.8.15 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY packages ./packages
RUN uv sync --frozen --no-dev --no-install-project
COPY configs ./configs
COPY weights ./weights
COPY src ./src
RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH" \
    DALM_CONFIG=/app/configs/stub.yaml

CMD ["celery", "-A", "dalm_ai.celery_app", "worker", "-Q", "ai", "-l", "info", "--concurrency", "2"]
