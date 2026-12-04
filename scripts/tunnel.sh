#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${1:-}"

usage() {
  echo "Cách dùng: $0 <n8n|autoclip>" >&2
  echo "  n8n       Mở cloudflared Quick Tunnel tới http://127.0.0.1:5678 (Telegram Trigger / n8n Webhook)" >&2
  echo "  autoclip  Mở cloudflared Quick Tunnel tới http://127.0.0.1:8765 (chỉ chạy khi đã bật đủ xác thực)" >&2
}

case "$TARGET" in
  n8n)
    PORT=5678
    ;;
  autoclip)
    PORT=8765
    ;;
  *)
    usage
    exit 2
    ;;
esac

if [[ "$TARGET" == "autoclip" ]]; then
  DATA_DIR="${AUTOCLIP_DATA:-$ROOT/data}"
  SETTINGS_FILE="$DATA_DIR/settings.json"

  PY_BIN=""
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PY_BIN="$ROOT/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PY_BIN="$(command -v python3)"
  elif command -v python >/dev/null 2>&1; then
    PY_BIN="$(command -v python)"
  else
    echo "Lỗi: không tìm thấy Python để kiểm tra cấu hình bảo mật tại $SETTINGS_FILE." >&2
    exit 1
  fi

  "$PY_BIN" - "$SETTINGS_FILE" <<'PY'
import json
import os
import sys
from pathlib import Path

settings_path = Path(sys.argv[1])
cfg: dict = {}
if settings_path.exists():
    try:
        raw = json.loads(settings_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(
            f"Từ chối mở tunnel cổng 8765: tệp {settings_path} bị hỏng hoặc không đọc được ({exc}).",
            file=sys.stderr,
        )
        sys.exit(1)
    if not isinstance(raw, dict):
        print(
            f"Từ chối mở tunnel cổng 8765: nội dung {settings_path} không hợp lệ.",
            file=sys.stderr,
        )
        sys.exit(1)
    cfg = raw

token = str(cfg.get("access_token") or "").strip() or os.environ.get("AUTOCLIP_TOKEN", "").strip()
webhook_cfg = cfg.get("webhook")
inbound = ""
if isinstance(webhook_cfg, dict):
    inbound = str(webhook_cfg.get("inbound_secret") or "").strip()
if not inbound:
    inbound = os.environ.get("AUTOCLIP_INBOUND_SECRET", "").strip()

errors = []
if not token:
    errors.append(
        "chưa cấu hình AUTOCLIP_TOKEN hoặc access_token trong settings.json"
    )
if len(inbound) < 16:
    errors.append(
        "chưa cấu hình AUTOCLIP_INBOUND_SECRET hoặc webhook.inbound_secret tối thiểu 16 ký tự trong settings.json"
    )

if errors:
    print(
        f"Từ chối mở tunnel cổng 8765 (fail-closed): {'; '.join(errors)}. "
        f"(Đã kiểm tra: {settings_path})",
        file=sys.stderr,
    )
    sys.exit(1)
PY
fi

CF_BIN=""
if command -v cloudflared >/dev/null 2>&1; then
  CF_BIN="$(command -v cloudflared)"
elif [[ -n "${HOME:-}" && -x "$HOME/.local/bin/cloudflared" ]]; then
  CF_BIN="$HOME/.local/bin/cloudflared"
fi

if [[ -z "$CF_BIN" ]]; then
  echo "Lỗi: không tìm thấy binary 'cloudflared' trong PATH hoặc ~/.local/bin/cloudflared." >&2
  echo "Cài đặt cloudflared rồi thử lại: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/" >&2
  exit 1
fi

echo "Đang mở cloudflared tunnel tới http://127.0.0.1:${PORT} ($TARGET)..." >&2
if [[ "$TARGET" == "autoclip" ]]; then
  cat >&2 <<'EOF'
Lưu ý cấu hình Host allowlist cho Studio (tránh 403 Host không hợp lệ):
  Sau khi cloudflared hiển thị URL dạng https://<subdomain>.trycloudflare.com, hãy đặt:
    AUTOCLIP_ALLOW_HOSTS=<subdomain>.trycloudflare.com,localhost,127.0.0.1
  rồi khởi động lại Studio (`autoclip-vn serve`) để guard() cho phép host này.
  (Bắt buộc ghi chính xác host — mọi ký tự đại diện '*' sẽ bị loại bỏ.)
EOF
fi
exec "$CF_BIN" tunnel --url "http://127.0.0.1:${PORT}"
