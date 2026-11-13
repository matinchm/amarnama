# One image for the web app and the Celery worker.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    POETRY_REQUESTS_TIMEOUT=120 \
    POETRY_VERSION=1.8.3 \
    POETRY_VIRTUALENVS_CREATE=false

WORKDIR /srv

# Optional package mirror (PIP_INDEX_URL in .env) for networks where pypi.org is slow or blocked; empty = pypi.org.
ARG PIP_INDEX_URL=""
ENV PIP_INDEX_URL=${PIP_INDEX_URL}

RUN pip install "poetry==${POETRY_VERSION}"

COPY pyproject.toml poetry.lock* ./
# With a mirror, Poetry resolves from it too (inside the image only; the repository's pyproject is unchanged).
RUN if [ -n "$PIP_INDEX_URL" ]; then poetry source add --priority=primary mirror "$PIP_INDEX_URL"; fi \
    && poetry install --only main --no-root --no-interaction --no-ansi

COPY alembic.ini ./
COPY alembic ./alembic
COPY app ./app

# ---- test image: dev dependencies + tests (make test / make lint); needs no database or Redis ----
FROM base AS test
RUN poetry install --with dev --no-root --no-interaction --no-ansi
COPY tests ./tests
COPY docs ./docs
COPY research ./research
CMD ["python", "-m", "pytest"]

# ---- runtime image (the default target): web app and worker ----
FROM base AS runtime
RUN useradd --create-home --uid 1000 amarnama \
    && mkdir -p /data \
    && chown -R amarnama:amarnama /data /srv
USER amarnama

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
