#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PORT="${1:-${AUTOCLIP_PORT:-8765}}"

export AUTOCLIP_HOME="$SCRIPT_DIR"
export AUTOCLIP_DATA="${AUTOCLIP_DATA:-$SCRIPT_DIR/data}"
export AUTOCLIP_OUT="${AUTOCLIP_OUT:-$SCRIPT_DIR/out}"
export AUTOCLIP_WORK="${AUTOCLIP_WORK:-$SCRIPT_DIR/work}"
export PYTHONUTF8=1
export PYTHONNOUSERSITE=1
if [ -d "$SCRIPT_DIR/bin" ]; then
  export PATH="$SCRIPT_DIR/bin:$PATH"
fi

PY_BIN=""
if [ -x "$SCRIPT_DIR/runtime/bin/python3" ]; then
  PY_BIN="$SCRIPT_DIR/runtime/bin/python3"
elif [ -x "$SCRIPT_DIR/runtime/bin/python" ]; then
  PY_BIN="$SCRIPT_DIR/runtime/bin/python"
elif [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
  PY_BIN="$SCRIPT_DIR/.venv/bin/python"
fi

if [ -z "$PY_BIN" ]; then
  if [ -t 0 ] && [ -x "$SCRIPT_DIR/install.sh" ]; then
    printf "Chưa cài đặt môi trường. Chạy ./install.sh ngay bây giờ? [Y/n]: "
    read -r ANS || ANS=""
    if [ -z "$ANS" ] || [ "$ANS" = "y" ] || [ "$ANS" = "Y" ]; then
      "$SCRIPT_DIR/install.sh" --no-start
      if [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
        PY_BIN="$SCRIPT_DIR/.venv/bin/python"
      fi
    fi
  fi
fi

if [ -z "$PY_BIN" ]; then
  echo "Chưa cài đặt môi trường (.venv/bin/python hoặc runtime/bin/python3). Hãy chạy: ./install.sh" >&2
  exit 1
fi

URL="http://127.0.0.1:${PORT}"
HEALTH_URL="${URL}/api/health"

SHOULD_OPEN="0"
if [ "${OPEN_BROWSER:-0}" = "1" ] || { [ "$(uname -s)" = "Darwin" ] && [ -t 1 ]; }; then
  SHOULD_OPEN="1"
fi

NO_OPEN_FLAG=""
[ "$SHOULD_OPEN" = "1" ] || NO_OPEN_FLAG="--no-open"

if "$PY_BIN" -m autoclip_vn.platform_compat --open-if-running "$HEALTH_URL" "$URL" $NO_OPEN_FLAG >/dev/null 2>&1; then
  echo "Autoclip Studio đang chạy sẵn tại: $URL"
  exit 0
fi

echo "Autoclip Studio đang khởi động..."
echo "Truy cập giao diện tại: $URL"

if [ "$SHOULD_OPEN" = "1" ]; then
  "$PY_BIN" -m autoclip_vn.platform_compat --wait-open "$HEALTH_URL" "$URL" </dev/null >/dev/null 2>&1 &
fi

exec "$PY_BIN" -m autoclip_vn.cli serve --host 127.0.0.1 --port "$PORT"
