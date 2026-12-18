#!/bin/sh
set -e

uvicorn researchpilot.api.main:app --host 127.0.0.1 --port 8000 --workers 1 &
API_PID=$!

# Wait up to 30s for FastAPI to bind port 8000 (fail fast if it crashes)
i=0
while [ "$i" -lt 30 ]; do
  if ! kill -0 "$API_PID" 2>/dev/null; then
    echo "ERROR: FastAPI exited during startup." >&2
    exit 1
  fi
  if python -c "import socket; s=socket.create_connection(('127.0.0.1', 8000), 1); s.close()" 2>/dev/null; then
    break
  fi
  i=$((i + 1))
  sleep 1
done

exec streamlit run app.py \
  --server.address=0.0.0.0 \
  --server.port="${PORT:-10000}" \
  --server.headless=true \
  --server.fileWatcherType=none \
  --browser.gatherUsageStats=false