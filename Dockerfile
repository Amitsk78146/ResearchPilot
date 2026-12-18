FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    RESEARCHPILOT_API_URL=http://127.0.0.1:8000

COPY requirements-cloud.txt .
RUN pip install --no-cache-dir -r requirements-cloud.txt

COPY . .

RUN mkdir -p /app/data /app/index_store /app/Summaries /app/eval \
    && chmod -R 777 /app/data /app/index_store /app/Summaries /app/eval \
    && sed -i 's/\r$//' /app/start.sh \
    && chmod +x /app/start.sh

CMD ["/app/start.sh"]