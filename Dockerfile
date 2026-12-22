FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src
COPY experiments ./experiments

RUN uv sync --no-dev

ENTRYPOINT ["uv", "run", "llmd-lite"]
