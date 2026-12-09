# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CINEMATCH_DATA_DIR=/app/data/ml-latest-small \
    CINEMATCH_REPORT_PATH=/app/reports/metrics.json

WORKDIR /app
RUN useradd --create-home --uid 10001 app

COPY pyproject.toml README.md ./
COPY cinematch ./cinematch
COPY scripts ./scripts
COPY reports ./reports
RUN pip install . && python scripts/download_data.py && chown -R app:app /app

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "cinematch.api:app", "--host", "0.0.0.0", "--port", "8000"]
