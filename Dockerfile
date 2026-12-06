# AutoClip-VN All-in-One Slim CPU ONNX (1 container cho Kiri / Docker)
# Build: docker build -t autoclip-vn:slim .
# Chay:  docker compose -f docker-compose.kiri.yml up -d
FROM python:3.12-slim AS builder

ARG PRELOAD_MODELS=1
WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=0

RUN uv sync --frozen --no-dev --extra onnx-cpu --no-install-project \
 && rm -rf /root/.cache

COPY autoclip_vn ./autoclip_vn
COPY assets ./assets

RUN uv sync --frozen --no-dev --extra onnx-cpu --no-editable \
 && if [ "$PRELOAD_MODELS" = "1" ]; then AUTOCLIP_HOME=/app /opt/venv/bin/autoclip-vn models download; fi \
 && rm -rf /root/.cache

FROM python:3.12-slim AS runtime

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg ca-certificates tzdata \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app/assets /app/assets
COPY notebooks ./notebooks

ENV PATH="/opt/venv/bin:$PATH" \
    AUTOCLIP_HOME=/app \
    AUTOCLIP_DATA=/app/data \
    AUTOCLIP_OUT=/app/out \
    AUTOCLIP_WORK=/app/work \
    TZ=Asia/Ho_Chi_Minh \
    PYTHONUNBUFFERED=1

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/health', timeout=3)"

EXPOSE 8765
CMD ["autoclip-vn", "serve", "--host", "0.0.0.0", "--port", "8765"]
