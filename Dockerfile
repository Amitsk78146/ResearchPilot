FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install system dependencies required by PyMuPDF and scientific packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY app.py ./app.py
COPY eval ./eval

RUN pip install --upgrade pip && pip install .

EXPOSE 8000 8501

CMD ["uvicorn", "researchpilot.api.main:app", "--host", "0.0.0.0", "--port", "8000"]