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

if "$PY_BIN" -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=1.5)" "$HEALTH_URL" >/dev/null 2>&1; then
  echo "Autoclip Studio đang chạy sẵn tại: $URL"
  if [ "${OPEN_BROWSER:-0}" = "1" ]; then
    "$PY_BIN" -c "import sys, webbrowser; webbrowser.open(sys.argv[1])" "$URL" >/dev/null 2>&1 || true
  fi
  exit 0
fi

echo "Autoclip Studio đang khởi động..."
echo "Truy cập giao diện tại: $URL"

if [ "${OPEN_BROWSER:-0}" = "1" ] || { [ "$(uname -s)" = "Darwin" ] && [ -t 1 ]; }; then
  "$PY_BIN" -c "import sys, time, urllib.request, webbrowser
h, u = sys.argv[1], sys.argv[2]
d = time.monotonic() + 60.0
while time.monotonic() < d:
    try:
        urllib.request.urlopen(h, timeout=1.5)
        webbrowser.open(u)
        break
    except Exception:
        time.sleep(0.5)
" "$HEALTH_URL" "$URL" >/dev/null 2>&1 &
fi

exec "$PY_BIN" -m autoclip_vn.cli serve --host 127.0.0.1 --port "$PORT"
