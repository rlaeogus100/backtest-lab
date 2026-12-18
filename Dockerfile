# Official multi-arch image supporting linux/arm64 (OCI ARM64) and linux/amd64
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt pyproject.toml README.md ./
COPY src/ ./src/
COPY configs/ ./configs/

RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --no-deps . \
    && useradd -m -u 1000 appuser \
    && mkdir -p /app/reports \
    && chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["python", "-m", "backtest_lab"]
CMD ["--help"]
