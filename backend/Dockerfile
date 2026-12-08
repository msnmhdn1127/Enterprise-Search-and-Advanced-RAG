FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
ARG EXTRAS="ml,pgvector,observability"
COPY pyproject.toml ./
COPY app ./app
RUN pip install --upgrade pip && pip install ".[${EXTRAS}]"
RUN useradd --create-home --uid 10001 rag && mkdir -p /app/data && chown rag /app/data
USER rag
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=5 CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://localhost:8000/health'); sys.exit(0)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
