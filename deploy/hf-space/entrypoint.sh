#!/usr/bin/env bash

set -euo pipefail

echo "=== [Charybdis HF Space] Starting Redis & PostgreSQL ==="

redis-server \
  --daemonize yes \
  --bind 127.0.0.1 \
  --port 6379

service postgresql start

echo "=== [Charybdis HF Space] Waiting for PostgreSQL ==="

until pg_isready \
  -h 127.0.0.1 \
  -p 5432; do
  sleep 1
done

echo "=== [Charybdis HF Space] Preparing PostgreSQL role and database ==="

su - postgres -c "psql -Atqc \"SELECT 1 FROM pg_roles WHERE rolname = 'traffic'\" | grep -q 1" \
  || su - postgres -c "psql -c \"CREATE USER traffic WITH PASSWORD 'traffic' SUPERUSER;\""

su - postgres -c "psql -Atqc \"SELECT 1 FROM pg_database WHERE datname = 'traffic_analytics'\" | grep -q 1" \
  || su - postgres -c "createdb -O traffic traffic_analytics"

echo "=== [Charybdis HF Space] Running Alembic migrations ==="

cd /app

alembic upgrade head

echo "=== [Charybdis HF Space] Starting RQ CV Worker ==="

TRAFFIC_REDIS_URL="${TRAFFIC_REDIS_URL:-redis://127.0.0.1:6379/0}"
TRAFFIC_RQ_QUEUE_NAME="${TRAFFIC_RQ_QUEUE_NAME:-traffic_cv}"

export TRAFFIC_REDIS_URL
export TRAFFIC_RQ_QUEUE_NAME

rq worker \
  "$TRAFFIC_REDIS_URL" \
  "$TRAFFIC_RQ_QUEUE_NAME" &
WORKER_PID=$!

uvicorn \
  web.app.main:app \
  --host 0.0.0.0 \
  --port 7860 &
API_PID=$!

cleanup() {
  echo "=== [Charybdis HF Space] Shutting down ==="

  kill -TERM "$WORKER_PID" "$API_PID" \
    2>/dev/null || true
}

trap cleanup EXIT INT TERM

wait -n "$WORKER_PID" "$API_PID"