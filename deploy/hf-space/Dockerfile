# Stage 1: Build C++17 traffic_tracker and verify with ctest
FROM debian:trixie-slim AS cpp-builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        libopencv-dev \
        libgtest-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src

COPY CMakeLists.txt ./
COPY configs ./configs
COPY include ./include
COPY src ./src
COPY tests ./tests

RUN cmake -B build \
        -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build \
        -j"$(nproc)" \
    && ctest \
        --test-dir build \
        --output-on-failure

# Stage 2: All-in-one Hugging Face Space runtime
FROM debian:trixie-slim AS hf-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app:/app/web" \
    TRAFFIC_DATABASE_URL="postgresql+psycopg://traffic:traffic@127.0.0.1:5432/traffic_analytics" \
    TRAFFIC_REDIS_URL="redis://127.0.0.1:6379/0" \
    TRAFFIC_YOLO_MODEL_PATH="/app/models/yolov8n.onnx" \
    TRAFFIC_STORAGE_DIR="/app/data" \
    TRAFFIC_MAX_UPLOAD_SIZE_MB="150"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
        curl \
        ca-certificates \
        ffmpeg \
        postgresql \
        postgresql-client \
        redis-server \
        libopencv-core410 \
        libopencv-imgproc410 \
        libopencv-imgcodecs410 \
        libopencv-videoio410 \
        libopencv-video410 \
        libopencv-calib3d410 \
        libopencv-dnn410 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN python3 -m venv /opt/venv

COPY web/requirements.txt ./requirements.txt

RUN pip install --no-cache-dir \
        -r requirements.txt

# Export YOLOv8n ONNX weights during image build
# so inference works out of the box.
RUN mkdir -p \
        /app/models \
        /app/data/uploads \
        /app/data/outputs \
        /app/data/telemetry \
    && pip install --no-cache-dir \
        ultralytics \
        onnx \
    && python3 -c "from ultralytics import YOLO; m = YOLO('yolov8n.pt'); m.export(format='onnx', imgsz=640, opset=12)" \
    && mv yolov8n.onnx /app/models/yolov8n.onnx \
    && rm -f yolov8n.pt \
    && pip uninstall -y ultralytics torch torchvision \
        2>/dev/null || true

COPY --from=cpp-builder \
    /src/build/traffic_tracker \
    /usr/local/bin/traffic_tracker

COPY --from=cpp-builder \
    /src/configs \
    ./configs

COPY web ./web
COPY alembic.ini ./
COPY migrations ./migrations
COPY deploy/hf-space/entrypoint.sh \
    /usr/local/bin/entrypoint.sh

RUN chmod +x /usr/local/bin/entrypoint.sh \
    && mkdir -p /app/data \
    && chown -R root:root /app/data \
    && chmod -R 755 /app/data

EXPOSE 7860

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]