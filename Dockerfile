FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    MPLBACKEND=Agg

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml build_cpp.py ./
COPY src/ ./src/
COPY experiments/ ./experiments/
COPY tests/ ./tests/

RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install -e ".[test]" \
    && python -m pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && python build_cpp.py

CMD ["python", "-m", "pytest", "-v"]
