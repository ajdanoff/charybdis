# Stage 1: Build C++ traffic_tracker and verify with ctest
FROM debian:trixie-slim AS cpp-builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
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
    && cmake --build build -j"$(nproc)" \
    && ctest --test-dir build --output-on-failure

# Stage 2: Runtime image for FastAPI API & RQ Worker
FROM debian:trixie-slim AS app-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    ffmpeg \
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

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app:/app/web"

COPY web/requirements.txt ./requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

COPY --from=cpp-builder \
    /src/build/traffic_tracker \
    /usr/local/bin/traffic_tracker

COPY --from=cpp-builder \
    /src/configs \
    ./configs

COPY web ./web
COPY alembic.ini ./
COPY migrations ./migrations

EXPOSE 8000

CMD [ "uvicorn", "web.app.main:app", "--host", "0.0.0.0", "--port", "8000" ]