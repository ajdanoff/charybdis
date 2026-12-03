# Charybdis

![CI](https://github.com/ajdanoff/real-time-traffic-homography-tracker/actions/workflows/ci.yml/badge.svg?branch=main)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-green)
![Docker](https://img.shields.io/badge/Docker-multi--stage-blue)

## Real-Time Traffic Homography Engine & Decentralized P2P VLM LoRA Framework

**Charybdis** — гибридная платформа реального времени для видеоаналитики дорожного движения на C++17 (YOLOv8 ONNX, ByteTrack и проективная гомография) с асинхронным веб-контрол-плейном на FastAPI, PostgreSQL и Redis RQ, а также децентрализованным P2P-кластером воркеров на Kubo IPFS, Kademlia DHT и Federated LoRA / VLM.

## Архитектурная концепция

Подобно водовороту, Charybdis объединяет два вычислительных контура в единую систему:

- **Детерминированный Edge/CV-контур** (`charybdis-core`, C++17): принимает сырые видеопотоки, выполняет детекцию транспорта, многообъектный трекинг и пересчёт координат в метрическое пространство дороги (Bird's-Eye View) с минимальной задержкой.
- **Децентрализованный P2P/ML-контур** (`charybdis-node` + Kubo IPFS): распределяет шарды телеметрии и кадров через Kademlia DHT, выполняет локальное дообучение LoRA-адаптеров (PEFT / safetensors) и агрегирует обновления в глобальную модель методом взвешенного FedAvg с криптографической верификацией Ed25519.

## Ключевые возможности

### Детерминированное CV-ядро (C++17)

- Многопоточный пайплайн обработки видео: разделение захвата кадров, инференса и рендеринга через потокобезопасные очереди `BoundedQueue` с контролем памяти и backpressure.
- Детекция и трекинг: инференс YOLOv8n через OpenCV DNN / ONNX Runtime и многообъектный трекинг ByteTrack с фильтрацией по классам транспорта и пешеходов.
- Проективная геометрия: перевод экранных координат в метрические координаты дорожного полотна (BEV), расчёт мгновенной скорости в км/ч, интенсивности потока и детекция пересечения виртуальных линий и зон.
- Два режима работы: headless-режим с экспортом телеметрии в JSON/CSV и аннотированного MP4 без X11/GUI, а также интерактивный режим с визуализацией траекторий.

### Веб-контрол-плейн и оркестратор

- Асинхронная очередь задач: загрузка видео через REST API, фоновая обработка в воркерах Redis RQ, отслеживание прогресса, генерация отчётов и воспроизведение результатов в браузере.
- Реестр P2P-узлов и безопасность: JWT-аутентификация пользователей, одноразовые enrollment token, привязка `peer_id` к владельцу, криптографическая верификация обновлений по Ed25519 и мониторинг активности узлов через heartbeat.
- Оркестрация кворума: `QuorumOrchestrator` автоматически проверяет минимальное число онлайн-пиров и готовых датасет-шардов перед запуском раунда обучения.

### Децентрализованное обучение и инференс VLM

- Sidecar-транспорт на Kubo IPFS: контентно-адресуемое хранение датасет-шардов и LoRA-весов по CIDv1 (`bafy...`), поиск провайдеров и обмен метаданными через Kademlia DHT (`/p2p-train/...`) по локальному HTTP RPC (`/api/v0`).
- Автономный демон P2P-воркера: ленивая загрузка базовой модели только на время локального раунда, обучение LoRA-адаптеров через PEFT, сохранение LoRA-тензоров в `.safetensors` и публикация update в IPFS/DHT.
- Федеративная агрегация FedAvg: взвешенное усреднение participant LoRA updates в float32, публикация глобального чекпоинта раунда и обновление статуса training round в PostgreSQL.

## Архитектура системы

```text
                        ┌──────────────────────────────────────────────┐
                        │      Charybdis Web UI & Control Plane        │
                        │        (FastAPI + SQLAlchemy + Alembic)      │
                        └───────────────┬──────────────┬───────────────┘
                                        │              │
                        ┌───────────────▼──┐        ┌──▼────────────────────────────┐
                        │  Redis RQ Worker │        │       PostgreSQL 16           │
                        │  (CV Pipeline)   │        │ (Videos, Jobs, P2P Registry,  │
                        └───────┬──────────┘        │  TrainingRounds, VLM Jobs)    │
                                │                   └──────────────▲────────────────┘
                                ▼                                  │
                        ┌──────────────────┐                       │ Registration /
                        │  Charybdis Core  │                       │ Heartbeat /
                        │  (C++17 Binary)  │                       │ Quorum Status
                        │  YOLOv8 +        │                       │
                        │  ByteTrack +     │                       │
                        │  Homography      │                       │
                        └──────────────────┘                       │
                                                                   │
┌──────────────────────────────────────────────────────────────────┴────────────────┐
│                        Charybdis Worker Node (Host / Edge)                        │
│                                                                                   │
│  ┌───────────────────────────────────────┐    ┌────────────────────────────────┐  │
│  │        traffic-p2p-node (Python)      │    │   p2p-ipfs-sidecar (Kubo)      │  │
│  │  -  Lazy LoRA Trainer (PEFT / PyTorch) │◄──►│  -  Content-Addressed Store     │  │
│  │  -  FedAvg Aggregator (safetensors)    │HTTP│    (CIDv1: shards & adapters)  │  │
│  │  -  Ed25519 Update Signing             │RPC │  -  Kademlia DHT & libp2p Swarm │  │
│  └───────────────────────────────────────┘    │    (TCP / QUIC / Relay)        │  │
│                 (network_mode: "service:ipfs-kubo")                               │
└───────────────────────────────────────────────────────────────────────────────────┘
```

## Структура репозитория

```text
├── CMakeLists.txt              # Сборка C++17 ядра (charybdis-core) и GoogleTest
├── include/ и src/             # C++17: YOLOv8, ByteTrack, Homography, BoundedQueue
├── tests/                      # Unit-тесты C++17 (GoogleTest / CTest)
├── configs/                    # Матрицы гомографии и конфигурации сцен
├── web/
│   ├── Dockerfile              # Multi-stage сборка C++17 binary и FastAPI runtime
│   ├── app/
│   │   ├── main.py             # Точка входа FastAPI
│   │   ├── models.py           # Модели видео, задач и P2P-реестра
│   │   └── p2p/                # Реестр нод, JWT/Ed25519, DHT client, Quorum, Aggregator
│   └── tests/                  # Backend, API, integration и unit тесты
├── migrations/                 # Alembic миграции
├── p2p_node/
│   ├── Dockerfile              # Образ автономного P2P-воркера
│   ├── node_daemon.py          # P2P node daemon: Kubo RPC, lazy LoRA, heartbeat
│   ├── aggregator/
│   │   ├── fedavg.py           # Weighted FedAvg для LoRA safetensors
│   │   └── worker.py           # Фоновый aggregator worker
│   └── tests/                  # Unit и HTTP тесты воркера и FedAvg
└── docker-compose.yml          # PostgreSQL, Redis, API, Worker, Kubo и P2P node
```

## Быстрый старт

### Запуск control plane

```bash
docker compose up --build -d postgres redis migrate api worker
```

После запуска:

```text
Web UI: http://localhost:8000/
Swagger UI: http://localhost:8000/docs
```

### Запуск Kubo IPFS sidecar

```bash
docker compose up -d ipfs-kubo
```

Kubo инициализируется с профилем `server`, открывает swarm-порты `4001/tcp` и `4001/udp`, а RPC `5001` доступен только на `127.0.0.1`.

### Регистрация владельца P2P-ноды

```bash
RESPONSE=$(curl -s -X POST http://localhost:8000/auth/register \
  -H "Content-Type: application/json" \
  -d '{"email":"node-owner@example.com","username":"node_owner","password":"StrongPassword123"}')

ACCESS_TOKEN=$(echo "$RESPONSE" | python3 -c "import sys, json; print(json.load(sys.stdin)['access_token'])")

ENROLLMENT_TOKEN=$(echo "$RESPONSE" | python3 -c "import sys, json; print(json.load(sys.stdin)['node_enrollment_token'])")
```

### Запуск P2P-воркера

```bash
NODE_ACCESS_TOKEN="$ACCESS_TOKEN" \
NODE_ENROLLMENT_TOKEN="$ENROLLMENT_TOKEN" \
docker compose up -d --no-deps traffic-p2p-node
```

P2P node использует общий сетевой namespace с Kubo:

```yaml
network_mode: "service:ipfs-kubo"
```

Поэтому внутри контейнера доступен локальный RPC:

```text
http://127.0.0.1:5001/api/v0
```

### Проверка статуса

```bash
curl -s http://localhost:8000/p2p/status
```

## Переменные окружения

| Переменная | Назначение |
|---|---|
| `NODE_ACCESS_TOKEN` | JWT access token владельца ноды для control plane |
| `NODE_ENROLLMENT_TOKEN` | Одноразовый enrollment token |
| `CONTROL_PLANE_URL` | Адрес FastAPI control plane |
| `IPFS_RPC_URL` | Kubo RPC endpoint |
| `BASE_MODEL_NAME` | Базовая модель для LoRA fine-tuning |
| `NODE_WORK_DIR` | Локальная рабочая директория ноды |
| `HEARTBEAT_INTERVAL_SEC` | Интервал heartbeat |
| `POLL_INTERVAL_SEC` | Интервал опроса активных раундов |
| `LOCAL_STEPS_PER_ROUND` | Число локальных оптимизационных шагов |
| `BATCH_SIZE` | Размер батча |
| `LEARNING_RATE` | Learning rate |
| `CPU_DTYPE` | `float32` или `bfloat16` для CPU inference |

## Federated LoRA flow

1. Control plane создаёт `TrainingRound` и публикует dataset shard manifests в DHT.
2. P2P node находит назначенный shard по своему `peer_id`.
3. Node скачивает shard и базовые LoRA weights из IPFS.
4. Node выполняет локальный LoRA training round.
5. Node сохраняет только LoRA tensors в `.safetensors`.
6. Node загружает update в IPFS и публикует `DHTGradientUpdateRecord` в DHT.
7. Aggregator собирает валидные updates, выполняет weighted FedAvg и публикует global checkpoint.
8. Control plane помечает round как `COMPLETED` и сохраняет aggregated CID и метрики.

## Тестирование

### C++17 core

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Backend

```bash
docker compose run --rm \
  -v "$(pwd)/web:/app/web" \
  api \
  sh -c "pip install -q -r /app/web/requirements-dev.txt && PYTHONPATH=/app/web pytest -v web/tests"
```

### P2P node и FedAvg

```bash
docker run --rm \
  -v "$(pwd)/p2p_node:/app/p2p_node" \
  -e PYTHONPATH=/app:/app/web \
  realtime-traffic-homography-tracker-traffic-p2p-node \
  sh -c "pip install -q -r /app/p2p_node/requirements-dev.txt && python -m pytest -v p2p_node/tests"
```

## Безопасность

- JWT access token передаётся как `Authorization: Bearer <token>`.
- Enrollment token используется только при первичной регистрации P2P node.
- `peer_id` привязывается к владельцу аккаунта.
- Participant updates подписываются Ed25519 private key.
- Control plane верифицирует signature, round ID, base weights CID и sample count.
- IPFS RPC `5001` не публикуется наружу и доступен только на `127.0.0.1`.

## Текущее состояние

- C++17 CV pipeline: реализован.
- FastAPI control plane: реализован.
- PostgreSQL и Redis RQ: реализованы.
- Kubo IPFS sidecar: реализован.
- P2P node daemon: реализован.
- FedAvg aggregator: реализован.
- Ed25519 signing и verification: реализованы.
- Quorum orchestration: реализована.
- Тесты backend и P2P node: реализованы.