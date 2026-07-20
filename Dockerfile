FROM python:3.12.13-slim AS base
WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.11.17 /uv /usr/local/bin/uv

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src/  src/
COPY config/ config/
RUN uv sync --frozen --no-dev

RUN adduser --disabled-password --no-create-home lethe \
    && mkdir -p /tmp/uv-cache && chown lethe:lethe /tmp/uv-cache
ENV UV_CACHE_DIR=/tmp/uv-cache
USER lethe

EXPOSE 8000
ENTRYPOINT ["uv", "run", "--frozen", "--no-dev", "--no-sync", "lethe"]
