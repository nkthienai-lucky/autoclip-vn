#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

COMPOSE_FILE="$ROOT_DIR/docker-compose.kiri.yml"
PORT="${AUTOCLIP_PORT:-8765}"
ACTION="up"
BUILD_ARG=""
OPEN_BROWSER=1

usage() {
  cat <<'EOF'
AutoClip-VN — Khoi dong 1-Container bang Kiri hoac Docker

Cach dung:
  ./scripts/run-kiri.sh [--build] [--port 8765] [--no-browser]
  ./scripts/run-kiri.sh --stop | --logs
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --build)
      BUILD_ARG="--build"
      shift
      ;;
    --stop)
      ACTION="stop"
      shift
      ;;
    --logs)
      ACTION="logs"
      shift
      ;;
    --port)
      [ -n "${2:-}" ] || { echo "Thiếu giá trị cho --port" >&2; exit 2; }
      PORT="$2"
      shift 2
      ;;
    --no-browser)
      OPEN_BROWSER=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Tham so khong hop le: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

COMPOSE_CMD=()
if command -v kiri >/dev/null 2>&1 && kiri compose version >/dev/null 2>&1; then
  COMPOSE_CMD=(kiri compose)
elif command -v docker >/dev/null 2>&1 && docker context inspect kiri >/dev/null 2>&1; then
  COMPOSE_CMD=(docker --context kiri compose)
elif command -v docker >/dev/null 2>&1; then
  COMPOSE_CMD=(docker compose)
else
  echo "Chua thay Kiri hoac Docker trong PATH." >&2
  echo "Cai Kiri gon nhe tai: https://runkiri.com/releases" >&2
  echo "Hoac cai Docker Desktop / Docker Engine roi chay lai script nay." >&2
  exit 1
fi

export AUTOCLIP_PORT="$PORT"

if [ "$ACTION" = "stop" ]; then
  exec "${COMPOSE_CMD[@]}" -f "$COMPOSE_FILE" down
elif [ "$ACTION" = "logs" ]; then
  exec "${COMPOSE_CMD[@]}" -f "$COMPOSE_FILE" logs -f autoclip
fi

mkdir -p "$ROOT_DIR/data" "$ROOT_DIR/out" "$ROOT_DIR/work"

echo "Dang khoi dong AutoClip-VN qua: ${COMPOSE_CMD[*]}"
if [ -n "$BUILD_ARG" ]; then
  "${COMPOSE_CMD[@]}" -f "$COMPOSE_FILE" up -d --build
else
  "${COMPOSE_CMD[@]}" -f "$COMPOSE_FILE" up -d
fi

URL="http://127.0.0.1:${PORT}"
HEALTH_URL="${URL}/api/health"
echo "Dang doi Studio san sang tai $URL ..."

READY=0
for _ in $(seq 1 120); do
  if command -v curl >/dev/null 2>&1; then
    if curl -fsS -m 2 "$HEALTH_URL" >/dev/null 2>&1; then
      READY=1
      break
    fi
  elif command -v python3 >/dev/null 2>&1; then
    if python3 -c "import urllib.request; urllib.request.urlopen('$HEALTH_URL', timeout=2)" >/dev/null 2>&1; then
      READY=1
      break
    fi
  fi
  sleep 0.5
done

echo ""
if [ "$READY" -eq 1 ]; then
  echo "AutoClip Studio da san sang tai: $URL"
  if [ "$OPEN_BROWSER" -eq 1 ]; then
    if command -v xdg-open >/dev/null 2>&1; then
      xdg-open "$URL" >/dev/null 2>&1 || true
    elif command -v open >/dev/null 2>&1; then
      open "$URL" >/dev/null 2>&1 || true
    fi
  fi
else
  echo "Container da khoi dong nhung chua phan hoi sau 60s. Kiem tra log bang: ./scripts/run-kiri.sh --logs"
fi

echo "Lưu ý nếu dùng Kiri Share ra internet: hãy đặt mã truy cập (Tab Cài đặt -> Access Token) và thêm domain public vào AUTOCLIP_ALLOW_HOSTS trước khi chạy 'kiri share autoclip-vn'."
