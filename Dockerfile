FROM python:3.12.8-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml README.md Makefile ./
COPY src ./src
COPY tests ./tests

RUN pip install --no-cache-dir --upgrade pip==24.3.1 \
    && pip install --no-cache-dir -e ".[dev,ui]" \
    && pytest -v

CMD ["sh", "-c", "pytest -v && voice-guard audit --calls 100000 --seed 42 --ledger-out /tmp/audit_ledger.jsonl"]
