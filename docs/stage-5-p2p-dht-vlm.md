# Этап 5 — P2P / DHT Distributed Training & Inference

Ветка: `feat/p2p-dht-vlm`

Цель этапа — добавить децентрализованный слой для обучения и инференса VLM-анализатора дорожных сцен по принципу Hivemind / Petals: пользователи предоставляют вычислительные ресурсы, а координатор управляет регистрацией, кворумом, распределением задач и версионированием LoRA-адаптеров.

Hivemind предоставляет строительные блоки для decentralized training, включая распределённый optimizer; libp2p Kad-DHT реализует Kademlia DHT для peer discovery и routing.

## Архитектура

```text
[Пользовательский хост]                         [Центральный сервер]
┌────────────────────────────┐                 ┌──────────────────────────────────────────┐
│ traffic-p2p-node (Docker)  │ 1. Register/Auth│ Auth & Node Registry API                 │
│  ├─ Kademlia DHT Node      │◄────────────────►│  ├─ users (JWT, quota, node_token)       │
│  ├─ P2P RPC / Worker       │ 2. Heartbeat/IP │  ├─ p2p_nodes (peer_id, endpoint, online)│
│  └─ C++ VLM / LoRA Trainer │                 │  └─ QuorumOrchestrator                   │
└─────────────┬──────────────┘                 └────────────────────┬─────────────────────┘
              │ 3. Announce shards & weights                        │ 4. Trigger Round
              ▼                                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                     Distributed Hash Table (Kademlia DHT)               │
│                                                                         │
│  dht:peer:{peer_id}              → онлайн-пиры, endpoint, ресурсы       │
│  dht:dataset:manifest            → индекс ready_for_training сэмплов    │
│  dht:shard:{video_id}            → метаданные обучающего примера        │
│  dht:vlm:checkpoint:head         → актуальная версия LoRA / GGUF        │
│  dht:round:{round_id}:state      → состояние training round             │
│  dht:round:{round_id}:gradients  → градиентные дельты для All-Reduce   │
└─────────────────────────────────────────────────────────────────────────┘
```

## Компоненты

| Компонент | Ответственность | Хранилище |
|---|---|---|
| **Coordinator / Auth API** | Регистрация, JWT, выдача `node_enrollment_token`, регистрация нод, heartbeat, кворум, запуск раундов | PostgreSQL |
| **P2P Node Daemon** | Локальный worker: DHT, RPC, LoRA training, VLM inference, heartbeat | Локальный диск / GPU |
| **Kademlia DHT** | Peer discovery, TTL-записи, метаданные шардов и адаптеров, координация раундов | DHT |
| **PostgreSQL** | Долговременный source of truth: пользователи, видео, jobs, ноды, training rounds | PostgreSQL |
| **Redis / RQ** | Очередь обычной обработки видео, служебные задачи координатора | Redis |
| **Object storage** | Видеофайлы, result MP4, telemetry JSON, LoRA checkpoints | S3 / MinIO / локальный volume |

## 1. Регистрация и управление пирами

### Coordinator / Auth API

Пользователь регистрируется и получает:

- `access_token` — JWT для доступа к API;
- `node_enrollment_token` — одноразовый или ротируемый токен для запуска P2P-ноды;
- команду запуска Docker-контейнера.

### Регистрация пользователя

```http
POST /auth/register
```

Создаёт пользователя в PostgreSQL и возвращает JWT и enrollment token.

```http
POST /auth/login
```

Выдаёт новый `access_token`.

### Запуск ноды

Пользователь запускает ноду на своём хосте:

```bash
docker run -d \
  --name traffic-p2p-node \
  --restart unless-stopped \
  -p 31337:31337 \
  -e TRAFFIC_NODE_TOKEN="<ENROLLMENT_TOKEN>" \
  -e TRAFFIC_PUBLIC_ENDPOINT="<USER_PUBLIC_IP>:31337" \
  -e TRAFFIC_BOOTSTRAP_PEERS="/ip4/<SERVER_IP>/tcp/31337/p2p/<BOOTSTRAP_PEER_ID>" \
  ghcr.io/ajdanoff/traffic-p2p-node:latest
```

Нода:

1. Генерирует Ed25519 keypair и `peer_id`.
2. Подключается к bootstrap-узлу Kademlia DHT.
3. Регистрируется через `POST /p2p/nodes/register`.
4. Публикует себя в DHT.
5. Отправляет heartbeat каждые 15 секунд.
6. Участвует в training и inference rounds.

### Регистрация ноды

```http
POST /p2p/nodes/register
```

Нода отправляет:

```json
{
  "node_token": "<ENROLLMENT_TOKEN>",
  "peer_id": "12D3Koo...",
  "multiaddr": "/ip4/203.0.113.10/tcp/31337/p2p/12D3Koo...",
  "public_ip": "203.0.113.10",
  "port": 31337,
  "gpu_vram_mb": 8192,
  "cpu_cores": 8,
  "ram_mb": 16384,
  "capabilities": ["lora_training", "vlm_inference"]
}
```

Сервер:

- проверяет `node_token`;
- связывает `peer_id` с пользователем;
- выполняет обратный TCP/RPC `PROBE` на `public_ip:port`;
- сохраняет ноду в `p2p_nodes`;
- публикует peer record в DHT.

### Heartbeat и TTL

```http
POST /p2p/nodes/heartbeat
```

Нода отправляет heartbeat каждые **15 секунд**:

```json
{
  "peer_id": "12D3Koo...",
  "available_vram_mb": 8192,
  "available_ram_mb": 16384,
  "status": "online"
}
```

- DHT TTL peer record: **45 секунд**.
- Если heartbeat отсутствует более **45 секунд**, нода помечается как `offline`.
- Пользователь с offline-нодой временно теряет право запускать VLM inference.

## 2. Distributed Hash Table

DHT хранит только discoverable metadata и ephemeral coordination state. Видеофайлы, telemetry JSON и веса моделей не должны храниться непосредственно в DHT.

| Ключ DHT | Значение | TTL | Назначение |
|---|---|---:|---|
| `dht:peer:{peer_id}` | `{"peer_id", "user_id", "endpoint", "vram_mb", "status", "ts"}` | 45 с | Реестр живых пиров |
| `dht:dataset:manifest` | `{"total_shards", "shard_ids", "updated_at"}` | 24 ч | Индекс готовых к обучению сэмплов |
| `dht:shard:{video_id}` | `{"video_id", "provider_peer", "telemetry_hash", "comment", "size_bytes"}` | 24 ч | Метаданные обучающего примера |
| `dht:vlm:checkpoint:head` | `{"version", "gguf_sha256", "seed_peers", "loss"}` | бессрочно | Актуальная версия LoRA / GGUF |
| `dht:round:{round_id}:state` | `{"round_id", "status", "participants", "target_shards"}` | 2 ч | Координация training round |
| `dht:round:{round_id}:gradients` | Дельты градиентов / LoRA updates | 2 ч | All-Reduce / FedAvg |

Все записи DHT должны иметь:

- TTL;
- cryptographic signature;
- author identity: `peer_id` или `coordinator_pubkey`;
- version / monotonic sequence number;
- content hash для integrity verification.

libp2p Kad-DHT поддерживает peer routing, discovery и распределённое хранение значений; Kademlia использует XOR-метрику для выбора ближайших узлов.

## 3. Dataset shards

Видео становится доступным для обучения только если:

- `ready_for_training == true`;
- успешно завершён C++ tracker;
- telemetry JSON создан и валиден;
- homography calibration прошла проверку;
- пользовательский комментарий не пустой;
- shard metadata подписан владельцем;
- файл доступен через authorized URL, а не публично.

Пример shard record:

```json
{
  "video_id": "0f8d1b2e-...",
  "provider_peer": "12D3Koo...",
  "telemetry_hash": "sha256:...",
  "user_comment": "Плотный городской трафик в зимних условиях",
  "size_bytes": 734003200,
  "duration_seconds": 42.5,
  "ready_for_training": true,
  "created_at": "2026-11-30T09:00:00Z"
}
```

## 4. QuorumOrchestrator

`QuorumOrchestrator` проверяет условия запуска training или inference round.

### Quorum policy

```python
@dataclass(frozen=True)
class QuorumPolicy:
    min_online_peers: int = 3
    min_ready_samples: int = 20
    min_new_samples_per_round: int = 5
    require_user_node_online: bool = True
```

### Условия запуска LoRA training

Training round запускается, если выполнены все условия:

- `count(active_peers) >= min_online_peers`
- `count(ready_samples) >= min_ready_samples`
- `count(new_samples_since_last_round) >= min_new_samples_per_round`
- инициатор имеет хотя бы одну активную ноду, если `require_user_node_online == true`

### Действия оркестратора

1. Фиксирует список участников.
2. Выбирает target shards.
3. Распределяет микро-батчи между пирами.
4. Запускает Federated LoRA Averaging / FedAvg.
5. Собирает локальные LoRA updates.
6. Выполняет weighted averaging или All-Reduce.
7. Публикует новый checkpoint в DHT.
8. Сохраняет результат и метрики в PostgreSQL.

### Условия запуска VLM inference

VLM inference доступен пользователю, если:

- у пользователя есть хотя бы одна нода со статусом `online`;
- heartbeat ноды свежий;
- в DHT доступен `dht:vlm:checkpoint:head` или базовая GGUF-модель;
- выбранная нода имеет достаточные RAM / VRAM;
- пользователь авторизован JWT.

Задача маршрутизируется на свободную ноду, включая ноду самого пользователя.

## 5. PostgreSQL models

### `UserAccount`

Хранит пользователей, JWT-идентичность и enrollment tokens.

| Поле | Тип | Назначение |
|---|---|---|
| `id` | UUID | Primary key |
| `email` | String | Уникальный email |
| `password_hash` | String | Argon2 / bcrypt hash |
| `created_at` | DateTime | Дата создания |
| `is_active` | Boolean | Активность аккаунта |

### `P2PNode`

Реестр P2P-нод.

| Поле | Тип | Назначение |
|---|---|---|
| `id` | UUID | Primary key |
| `user_id` | UUID FK | Владелец ноды |
| `peer_id` | String | libp2p peer ID |
| `node_token_hash` | String | Hash enrollment token |
| `multiaddr` | Text | Multiaddr ноды |
| `public_ip` | String | Внешний IP |
| `port` | Integer | P2P port |
| `gpu_vram_mb` | Integer | Доступная VRAM |
| `cpu_cores` | Integer | CPU cores |
| `ram_mb` | Integer | RAM |
| `is_online` | Boolean | Онлайн-статус |
| `last_heartbeat_at` | DateTime | Последний heartbeat |

### `DatasetShard`

Индекс обучающих примеров.

| Поле | Тип | Назначение |
|---|---|---|
| `id` | UUID | Primary key |
| `video_id` | UUID FK | Связанное видео |
| `owner_user_id` | UUID FK | Владелец |
| `shard_key` | String | DHT key |
| `telemetry` | JSONB | Telemetry metadata |
| `user_comment` | Text | Комментарий пользователя |
| `is_verified` | Boolean | Готовность к training |
| `created_at` | DateTime | Дата создания |

### `TrainingRound`

История раундов распределённого обучения.

| Поле | Тип | Назначение |
|---|---|---|
| `id` | UUID | Primary key |
| `status` | String | `pending`, `running`, `completed`, `failed` |
| `required_samples` | Integer | Минимум samples |
| `required_peers` | Integer | Минимум peers |
| `selected_peer_ids` | JSONB | Участники раунда |
| `adapter_version` | String | Версия LoRA adapter |
| `metrics` | JSONB | Loss, step count, duration |
| `created_at` | DateTime | Дата создания |
| `completed_at` | DateTime | Дата завершения |

## 6. API endpoints

| Метод | Путь | Назначение |
|---|---|---|
| `POST` | `/auth/register` | Регистрация пользователя |
| `POST` | `/auth/login` | Получение JWT |
| `POST` | `/p2p/nodes/register` | Регистрация P2P-ноды |
| `POST` | `/p2p/nodes/{peer_id}/heartbeat` | Обновление heartbeat |
| `GET` | `/p2p/status` | Статус P2P-сети |
| `GET` | `/p2p/nodes` | Список нод пользователя |
| `POST` | `/training/rounds` | Ручной запуск training round |
| `GET` | `/training/rounds/{round_id}` | Статус training round |
| `POST` | `/vlm/analyze` | Запуск VLM inference |

## 7. План реализации

### Модуль 5.1 — Backend Auth & Node Registry

- ORM-модели: `UserAccount`, `P2PNode`, `DatasetShard`, `TrainingRound`.
- Alembic migrations.
- JWT authentication.
- Password hashing.
- `node_enrollment_token` generation.
- Endpoints:
  - `POST /auth/register`
  - `POST /auth/login`
  - `POST /p2p/nodes/register`
  - `POST /p2p/nodes/{peer_id}/heartbeat`
  - `GET /p2p/status`

### Модуль 5.2 — DHT & Quorum Orchestrator

- DHT client abstraction.
- Kademlia / libp2p integration.
- Peer record publication.
- Dataset shard publication.
- LoRA checkpoint index.
- QuorumOrchestrator.
- Training round state machine.
- TTL-based offline detection.

### Модуль 5.3 — P2P Node Daemon + Docker

- Docker image `traffic-p2p-node`.
- Node daemon на Python или C++.
- Ed25519 keypair generation.
- Bootstrap peer connection.
- Heartbeat scheduler.
- Local task worker.
- LoRA training worker.
- VLM inference worker.
- Secure RPC между Coordinator и Node.

## 8. Безопасность

- Не хранить `node_token` в открытом виде — только hash.
- Использовать JWT с коротким TTL.
- Подписывать DHT records.
- Проверять ownership перед публикацией shard.
- Не публиковать видеофайлы в DHT.
- Использовать signed URLs для доступа к dataset shards.
- Ограничивать heartbeat rate.
- Не доверять заявленной VRAM/RAM без capability probe.
- Изолировать training worker в Docker.
- Логировать registration, heartbeat, training и inference.
- Хранить audit trail в PostgreSQL.

## 9. Что не переносить в DHT

DHT не должен быть единственным хранилищем для:

- пользователей;
- паролей;
- JWT;
- видеофайлов;
- telemetry JSON;
- training results;
- прав доступа;
- audit logs;
- billing / quota;
- final LoRA checkpoints.

PostgreSQL остаётся durable source of truth. DHT используется для discovery, metadata и ephemeral coordination.

## 10. MVP-последовательность

1. JWT auth и таблица `users`.
2. `p2p_nodes`, heartbeat и TTL.
3. DHT client abstraction.
4. Dataset shard registry.
5. QuorumOrchestrator.
6. Training round API.
7. Node daemon Docker image.
8. LoRA adapter storage.
9. Distributed gradient averaging.
10. VLM inference access control.

## 11. Риски

| Риск | Митигация |
|---|---|
| Нода заявляет ложные ресурсы | Capability probe и репутация |
| Пир уходит во время training | Checkpointing, retry, quorum re-election |
| Пользователь публикует вредоносные данные | Moderation, signed shards, sandboxed training |
| DHT record подменён | Signature verification |
| Приватные видео утекают | Только metadata в DHT, authorized URLs |
| NAT / firewall блокирует P2P | Relay / TURN / hole punching |
| Не хватает участников | Очередь раундов, min peers, graceful degradation |
| VLM inference слишком дорогой | Quota, rate limit, приоритизация активных нод |

## 12. Definition of Done

Этап 5 считается завершённым, когда:

- пользователь может зарегистрироваться и получить enrollment token;
- нода регистрируется и отправляет heartbeat;
- DHT содержит peer, shard и checkpoint records;
- QuorumOrchestrator корректно определяет data readiness и peer quorum;
- training round запускается только при выполнении quorum;
- LoRA updates собираются и публикуются как новая версия;
- VLM inference доступен только пользователям с активной нодой;
- PostgreSQL сохраняет durable state;
- DHT records подписаны и имеют TTL;
- Docker-образ ноды можно запустить одной командой.