#!/usr/bin/env bash

set -e

echo "=== 1. Проверка чистоты git и сборки Docker (включая ctest) ==="
git status -s
docker compose build --no-cache api worker migrate traffic-p2p-node

echo "=== 2. Прогон web/tests (36 тестов) ==="
docker compose run --rm -v "$(pwd)/web:/app/web" api \
  sh -c "pip install -q -r /app/web/requirements-dev.txt && PYTHONPATH=/app pytest -v web/tests"

echo "=== 3. Прогон p2p_node/tests (10 тестов) ==="
docker run --rm -v "$(pwd)/p2p_node:/app/p2p_node" -v "$(pwd)/web:/app/web" \
  -e PYTHONPATH=/app real-time-traffic-homography-tracker-traffic-p2p-node \
  sh -c "pip install -q -r /app/p2p_node/requirements-dev.txt -r /app/web/requirements-dev.txt && python -m pytest -v p2p_node/tests"

echo "=== 4. Проверка состояния сервисов и healthcheck ipfs-kubo ==="
docker compose up -d postgres redis migrate api worker ipfs-kubo
until curl -sf http://localhost:8000/health >/dev/null; do sleep 1; done
docker compose ps ipfs-kubo

echo "=== 5. Проверка /p2p/status и безопасности Kubo RPC (только 127.0.0.1:5001) ==="
curl -s http://localhost:8000/p2p/status
ss -tlnp | grep 5001 || netstat -tlnp | grep 5001

