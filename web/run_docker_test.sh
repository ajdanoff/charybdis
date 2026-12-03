#!/usr/bin/env bash

# 0. Запуск всех сервисов и миграций
docker compose up --build -d

# Проверка API
curl -fsS http://localhost:8000/health | jq

# 1. Загрузка видео + комментарий пользователя
VIDEO_ID=$(
  curl -fsS \
    -F "file=@videos/traffic__winter_pk__pk_ave.MTS" \
    -F "user_comment=Плотный городской трафик в зимних условиях" \
    http://localhost:8000/videos/upload \
  | jq -r '.id'
)

echo "Uploaded video ID: $VIDEO_ID"

# 2. Запуск задачи в Redis/RQ
JOB_ID=$(
  curl -fsS \
    -X POST http://localhost:8000/jobs \
    -H "Content-Type: application/json" \
    -d "{\"video_id\": \"$VIDEO_ID\", \"offline_mode\": true}" \
  | jq -r '.id'
)

echo "Created job ID: $JOB_ID"

# 3. Ожидание завершения обработки
while true; do
  STATUS=$(
    curl -fsS "http://localhost:8000/jobs/$JOB_ID" \
      | jq -r '.status'
  )

  echo "Job status: $STATUS"

  case "$STATUS" in
    completed)
      break
      ;;
    failed|cancelled)
      echo "Job did not complete successfully."
      curl -fsS "http://localhost:8000/jobs/$JOB_ID" | jq
      exit 1
      ;;
  esac

  sleep 2
done

# 4. Получение сводки
curl -fsS \
  "http://localhost:8000/videos/$VIDEO_ID/summary" \
  | jq

# 5. Получение телеметрии
curl -fsS \
  "http://localhost:8000/videos/$VIDEO_ID/telemetry" \
  | jq

# 6. Скачивание обработанного видео
curl -fsS \
  "http://localhost:8000/videos/$VIDEO_ID/result" \
  -o tracked_from_api.mp4

ls -lh tracked_from_api.mp4