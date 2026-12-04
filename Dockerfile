FROM ghcr.io/astral-sh/uv:0.13.12 AS uv

FROM python:3.14-slim-trixie AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups --extra mcp --no-install-project
COPY .gitignore LICENSE ./
COPY wesearch/ ./wesearch/
RUN SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+docker \
    uv sync --frozen --no-default-groups --extra mcp --no-editable

FROM python:3.14-slim-trixie AS slim
RUN groupadd --gid 10001 wesearch \
    && useradd --uid 10001 --gid wesearch --home-dir /var/lib/wesearch/home --no-create-home wesearch \
    && install -d -m 0700 -o wesearch -g wesearch /var/lib/wesearch/home
COPY --from=builder /app/.venv/ /app/.venv/
ENV HOME=/var/lib/wesearch/home \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1
WORKDIR /var/lib/wesearch
USER wesearch
ENTRYPOINT ["wesearch-mcp"]

FROM slim AS runtime
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends chromium chromium-sandbox fonts-liberation \
    && rm -rf /var/lib/apt/lists/*
USER wesearch
