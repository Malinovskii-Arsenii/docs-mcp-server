FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv
WORKDIR /app
ENV FASTEMBED_CACHE_PATH=/app/models
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev
# Download the model at build time, so the container starts without network access.
RUN .venv/bin/python -c "from docs_mcp.search import fastembed_functions; fastembed_functions()"
COPY docs ./docs
RUN useradd --create-home app && chown -R app /app/models
USER app
EXPOSE 8000
CMD [".venv/bin/docs-mcp", "docs", "--http", "--host", "0.0.0.0"]
