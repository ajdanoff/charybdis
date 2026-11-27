# Real-Time Traffic Homography Tracker (C++17)

![CI](https://github.com/ajdanoff/real-time-traffic-homography-tracker/actions/workflows/ci.yml/badge.svg?branch=main)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-green)
![Docker](https://img.shields.io/badge/Docker-multi--stage-blue)

Многопоточный C++17 пайплайн видеоанализа дорожного трафика:

- Детекция транспортных средств через YOLO ONNX (`cv::dnn`)
- Мультиобъектный трекинг: Kalman Filter + SORT, IoU association
- Проекция позиций на дорожную плоскость через гомографию
- Оценка скорости в км/ч с EMA-сглаживанием
- Аннотированный видеовыход и per-frame latency telemetry

## Архитектура пайплайна

```text
Video / RTSP Stream (cv::VideoCapture)
         │
         ▼  [Producer Thread + Monotonic / FPS Timestamps]
BoundedQueue<FramePacket>
  ├─► push_drop_oldest()  ──► Realtime mode
  └─► push_blocking()     ──► Offline mode (--offline)
         │
         ▼  [Consumer Thread]
OnnxYoloDetector (OpenCV DNN, YOLO ONNX + NMS)
         │
         ▼
SortTracker (Kalman Filter + IoU Association)
         │
         ▼
HomographySpeedEstimator (3x3 Projective Transform + EMA Speed Filter)
         │
         ▼
Annotated Video Output & Per-Frame Latency Telemetry
```

## Ключевые особенности

### Разделение потоков захвата и обработки

`BoundedQueue<FramePacket>` создаётся с ёмкостью 8 кадров:

```cpp
traffic::BoundedQueue<traffic::FramePacket> frame_queue(/*max_size=*/8);
```

Режимы буферизации:

| Режим | Метод | Поведение |
|---|---|---|
| Realtime | `push_drop_oldest()` | При переполнении очереди отбрасывается самый старый кадр |
| Offline | `push_blocking()` | Producer блокируется, пока consumer не освободит место |

`--offline` включает offline/lossless режим. Без этого флага используется realtime-режим.

### Детекция

Если задан `onnx_path`, используется `OnnxYoloDetector` на OpenCV DNN:

```cpp
detector = std::make_unique<traffic::OnnxYoloDetector>(options.onnx_path);
```

Если `onnx_path` пустой, генерируется один synthetic detection — движущийся прямоугольник с `class_id = 2` и confidence `0.92`.

### Трекинг

`SortTracker` инициализируется параметрами из YAML:

```cpp
traffic::SortTracker tracker(
    camera_config.tracker_max_age,
    camera_config.tracker_min_hits,
    camera_config.tracker_iou_threshold
);
```

### Гомография и скорость

Для первого непустого кадра вычисляются пиксельные координаты калибровочной трапеции:

```cpp
image_points_px = camera_config.resolve_image_points_px(packet.image.size());
```

Затем создаётся `HomographySpeedEstimator`:

```cpp
speed_estimator = std::make_unique<traffic::HomographySpeedEstimator>(
    image_points_px,
    camera_config.world_points_m,
    camera_config.ema_alpha
);
```

Для каждого трека вычисляется foot point — нижний центр bounding box:

```cpp
const cv::Point2f foot_point(
    track.bbox.x + 0.5f * track.bbox.width,
    track.bbox.y + track.bbox.height
);
```

Foot point проецируется в мировые координаты, а скорость оценивается и сглаживается:

```cpp
track.world_pos_m = speed_estimator->pixel_to_world(foot_point);

track.speed_kmh =
    speed_estimator->update_and_estimate_speed(
        track.track_id,
        track.bbox,
        packet.capture_ts
    );
```

## Конфигурация камеры

```yaml
%YAML:1.0
***
camera_name: "pk_ave_traffic_cam_01"

image_points_norm:
  - [0.06, 0.94]
  - [0.94, 0.94]
  - [0.76, 0.46]
  - [0.24, 0.46]

world_points_m:
  - [-4.0, 6.0]
  - [4.0, 6.0]
  - [4.0, 42.0]
  - [-4.0, 42.0]

ema_alpha: 0.35
tracker_max_age: 15
tracker_min_hits: 2
tracker_iou_threshold: 0.30
```

## Интерфейс командной строки

```text
traffic_tracker [source] [onnx_path] [output_path] [--offline] [--config path]
```

### Аргументы

| Аргумент | Тип | По умолчанию | Описание |
|---|---|---|---|
| `source` | positional string | пустая строка | Путь к видеофайлу или RTSP URL. Пустая строка включает synthetic frames. |
| `onnx_path` | positional string | пустая строка | Путь к YOLO ONNX модели. Пустая строка включает synthetic detection. |
| `output_path` | positional string | `output_tracked.mp4` | Путь к выходному MP4-видео. |
| `--offline` | flag | выключен | Включает offline/lossless режим. |
| `--config` | option + value | `configs/camera_calibration.yaml` | Путь к YAML конфигу камеры. |

### Важное поведение

- Если `source` пустой, генерируется 90 synthetic frames размером `1280x720`.
- Если `onnx_path` пустой, детектор не создаётся и используется synthetic detection.
- `output_path` имеет значение по умолчанию `output_tracked.mp4`.
- Пустой `output_path` **не отключает** запись: `cv::VideoWriter::open("")` завершится ошибкой.
- Выходной формат — MP4 с codec `mp4v`.
- FPS берётся из видеофайла; если он некорректный, используется fallback `30.0`.
- Для synthetic frames в realtime-режиме используется задержка 33 мс между кадрами.
- Для synthetic frames в offline-режиме кадры отправляются без искусственной задержки.
- `Ctrl+C` инициирует graceful shutdown через `SIGINT`.

OpenCV `cv::VideoCapture` поддерживает открытие видеофайлов, устройств и IP-видеопотоков; `cv::VideoWriter::open()` принимает имя выходного файла, fourcc, FPS и размер кадра. [191][197][432]

## Сборка и запуск

### Локальная сборка

```bash
sudo apt-get update && sudo apt-get install -y \
    build-essential \
    cmake \
    libopencv-dev \
    libgtest-dev

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

### Подготовка YOLOv8n ONNX

```bash
mkdir -p models

python3 -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='onnx', imgsz=640, opset=12, simplify=True)"

mv yolov8n.onnx models/
```

## Примеры запуска

### Видеофайл + YOLO

```bash
./build/traffic_tracker \
  videos/traffic.mp4 \
  models/yolov8n.onnx \
  output/output_tracked.mp4 \
  --offline \
  --config configs/camera_calibration.yaml
```

### Видеофайл без детектора

```bash
./build/traffic_tracker \
  videos/traffic.mp4 \
  "" \
  output/output_tracked.mp4 \
  --offline \
  --config configs/camera_calibration.yaml
```

### Synthetic frames + YOLO

```bash
./build/traffic_tracker \
  "" \
  models/yolov8n.onnx \
  output/output_tracked.mp4 \
  --offline \
  --config configs/camera_calibration.yaml
```

### Synthetic frames без детектора

```bash
./build/traffic_tracker \
  "" \
  "" \
  output/output_tracked.mp4 \
  --offline \
  --config configs/camera_calibration.yaml
```

### Realtime-режим для видеофайла

```bash
./build/traffic_tracker \
  videos/traffic.mp4 \
  models/yolov8n.onnx \
  output/output_tracked.mp4 \
  --config configs/camera_calibration.yaml
```

### RTSP-поток + YOLO

```bash
./build/traffic_tracker \
  "rtsp://user:password@camera-ip:554/stream" \
  models/yolov8n.onnx \
  output/output_tracked.mp4 \
  --config configs/camera_calibration.yaml
```

## Docker

### Сборка

```bash
docker build -t realtime-traffic-tracker .
```

Во время build stage автоматически выполняются:

- CMake configure;
- компиляция;
- unit-тесты через `ctest`.

### Запуск на видеофайле

```bash
mkdir -p output

docker run --rm \
  -v "$(pwd)/videos:/app/videos:ro" \
  -v "$(pwd)/models:/app/models:ro" \
  -v "$(pwd)/output:/app/output" \
  realtime-traffic-tracker \
  videos/traffic.mp4 \
  models/yolov8n.onnx \
  output/output_tracked.mp4 \
  --offline \
  --config configs/camera_calibration.yaml
```

### Synthetic smoke test

```bash
mkdir -p output

docker run --rm \
  -v "$(pwd)/output:/app/output" \
  realtime-traffic-tracker \
  --offline \
  --config configs/camera_calibration.yaml \
  "" \
  "" \
  output/output_tracked.mp4
```

### RTSP-поток

```bash
docker run --rm \
  --network host \
  -v "$(pwd)/models:/app/models:ro" \
  -v "$(pwd)/output:/app/output" \
  realtime-traffic-tracker \
  "rtsp://user:password@camera-ip:554/stream" \
  models/yolov8n.onnx \
  output/output_tracked.mp4 \
  --config configs/camera_calibration.yaml
```

## Телеметрия

Каждые 15 кадров, если есть активный трек, в stdout выводится строка:

```text
[Frame 15] Track #1 | World=(2.31m, 18.74m) | Speed=48.20 km/h | Latency=12.4 ms
```

После завершения работы выводится:

```text
Saved annotated video to: output/output_tracked.mp4
Dropped frames: 0
```

`Dropped frames` показывает число кадров, отброшенных очередью в realtime-режиме.

## CI

CI использует Debian Trixie и OpenCV 4.10:

```text
.github/workflows/ci.yml
```

Workflow выполняет:

- checkout репозитория;
- установку build dependencies;
- CMake configure;
- сборку;
- unit-тесты;
- synthetic smoke test.

## Дальнейшее развитие

- Апгрейд ассоциации в `SortTracker` с жадного матчинга на венгерский алгоритм (Kuhn–Munkres).
- Компенсация эго-движения камеры при съёмке с движущегося автомобиля.
- Асинхронный экспорт телеметрии событий в PostgreSQL / SQLite.
- Поддержка аппаратного ускорения инференса: CUDA / TensorRT / OpenVINO.
- Поддержка нескольких камер и нескольких дорожных зон.
- Визуализация BEV-проекций и heatmap плотности трафика.