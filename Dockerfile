# Stage 1: Build & run unit tests (OpenCV 4.10.0)
FROM debian:trixie-slim AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    libopencv-dev \
    libgtest-dev \
    python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY CMakeLists.txt ./
COPY configs ./configs
COPY include ./include
COPY src ./src
COPY tests ./tests

RUN cmake -B build \
    -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build -j"$(nproc)" \
    && ctest --test-dir build --output-on-failure

# Stage 2: Minimal runtime image
FROM debian:trixie-slim AS runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    libopencv-core410 \
    libopencv-imgproc410 \
    libopencv-imgcodecs410 \
    libopencv-videoio410 \
    libopencv-video410 \
    libopencv-calib3d410 \
    libopencv-dnn410 \
    libavcodec61 \
    libavformat61 \
    libavutil59 \
    libswscale8 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /app/build/traffic_tracker \
    /usr/local/bin/traffic_tracker

COPY --from=builder /app/configs ./configs

ENTRYPOINT ["/usr/local/bin/traffic_tracker"]

CMD [ "--offline", "--config", "configs/camera_calibration.yaml" ]