#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -x ".venv/bin/autoclip-vn" ]; then
  echo "Chưa cài đặt môi trường (.venv/bin/autoclip-vn). Hãy chạy ./install.sh trước." >&2
  exit 1
fi

PORT="${1:-${AUTOCLIP_PORT:-8765}}"
URL="http://127.0.0.1:${PORT}"

echo "Autoclip Studio đang khởi động..."
echo "Truy cập giao diện tại: $URL"

if [ "${OPEN_BROWSER:-0}" = "1" ]; then
  if command -v xdg-open >/dev/null 2>&1; then
    (sleep 1.5 && xdg-open "$URL" >/dev/null 2>&1) &
  elif command -v open >/dev/null 2>&1; then
    (sleep 1.5 && open "$URL" >/dev/null 2>&1) &
  fi
fi

exec .venv/bin/autoclip-vn serve --host 127.0.0.1 --port "$PORT"
