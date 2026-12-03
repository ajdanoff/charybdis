FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app:/app/web \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY p2p_node/requirements.txt ./p2p_node/requirements.txt

RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.5.0" \
    && pip install --no-cache-dir \
    -r p2p_node/requirements.txt

COPY web/__init__.py ./web/__init__.py
COPY web/app/__init__.py ./web/app/__init__.py
COPY web/app/database.py ./web/app/database.py
COPY web/app/config.py ./web/app/config.py
COPY web/app/models.py ./web/app/models.py
COPY web/app/p2p ./web/app/p2p
COPY p2p_node ./p2p_node

RUN useradd --create-home --shell /usr/sbin/nologin p2p \
    && chown -R p2p:p2p /app

USER p2p

EXPOSE 31337

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=5 \
    CMD curl -fsS http://127.0.0.1:31337/health || exit 1

CMD ["python", "-m", "p2p_node.node_daemon"]