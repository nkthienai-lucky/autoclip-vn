#!/usr/bin/env bash
set -euo pipefail

MODE=""
PORT="${AUTOCLIP_PORT:-8765}"
NO_START=0
TARGET_DIR="${AUTOCLIP_DIR:-autoclip-vn}"
REPO_URL="${AUTOCLIP_REPO_URL:-https://github.com/nkthienai-lucky/autoclip-vn.git}"
ARCHIVE_URL="${AUTOCLIP_ARCHIVE_URL:-https://github.com/nkthienai-lucky/autoclip-vn/archive/refs/heads/main.tar.gz}"

usage() {
  cat <<'EOF'
Autoclip VN — Trình cài đặt tự động (Linux / macOS)

Cách dùng:
  ./install.sh [--mode onnx-cpu|onnx-gpu|pytorch-gpu] [--port 8765] [--dir autoclip-vn] [--no-start]

Cài 1 dòng (tự tải + cài đặt, không bắt buộc git):
  curl -LsSf https://raw.githubusercontent.com/nkthienai-lucky/autoclip-vn/main/install.sh | bash

Tuỳ chọn:
  --mode <tên>    onnx-cpu | onnx-gpu | pytorch-gpu (mặc định: hỏi tương tác hoặc tự chọn theo GPU)
  --port <số>     Cổng chạy web Studio (mặc định: 8765)
  --dir <thư_mục> Thư mục lưu nếu chạy độc lập ngoài repo (mặc định: autoclip-vn)
  --no-start      Chỉ cài đặt & tải model, không tự khởi động Studio
  -h, --help      Hiện hướng dẫn này
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --mode)
      [ -n "${2:-}" ] || { echo "Thiếu giá trị cho --mode" >&2; exit 2; }
      MODE="$2"
      shift 2
      ;;
    --port)
      [ -n "${2:-}" ] || { echo "Thiếu giá trị cho --port" >&2; exit 2; }
      PORT="$2"
      shift 2
      ;;
    --dir)
      [ -n "${2:-}" ] || { echo "Thiếu giá trị cho --dir" >&2; exit 2; }
      TARGET_DIR="$2"
      shift 2
      ;;
    --no-start)
      NO_START=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Tham số không hợp lệ: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

SRC_PATH="${BASH_SOURCE[0]:-}"
if [ -n "$SRC_PATH" ] && [ -e "$SRC_PATH" ]; then
  SCRIPT_DIR="$(cd -- "$(dirname -- "$SRC_PATH")" && pwd)"
else
  SCRIPT_DIR="$PWD"
fi

if [ -f "$SCRIPT_DIR/pyproject.toml" ]; then
  cd "$SCRIPT_DIR"
elif [ -f "$PWD/pyproject.toml" ]; then
  cd "$PWD"
  SCRIPT_DIR="$PWD"
else
  echo "Chưa thấy mã nguồn Autoclip VN ở đây — chuẩn bị tải mã nguồn..."
  if [ -d "$TARGET_DIR" ] && [ -f "$TARGET_DIR/pyproject.toml" ]; then
    echo "-> Đã có sẵn thư mục $TARGET_DIR, dùng luôn."
  elif [ -e "$TARGET_DIR" ] && [ -n "$(ls -A "$TARGET_DIR" 2>/dev/null || true)" ]; then
    echo "Lỗi: thư mục $TARGET_DIR đã tồn tại và không rỗng (và không phải autoclip-vn)." >&2
    exit 1
  elif command -v git >/dev/null 2>&1; then
    git clone --depth 1 "$REPO_URL" "$TARGET_DIR"
  else
    echo "Không thấy git — tải tarball trực tiếp từ GitHub..."
    TMP_EXT="$(mktemp -d)"
    trap 'rm -rf "$TMP_EXT"' EXIT
    if command -v curl >/dev/null 2>&1; then
      curl -LsSf "$ARCHIVE_URL" | tar -xz --strip-components=1 -C "$TMP_EXT"
    elif command -v wget >/dev/null 2>&1; then
      wget -qO- "$ARCHIVE_URL" | tar -xz --strip-components=1 -C "$TMP_EXT"
    else
      echo "Lỗi: cần git, curl hoặc wget để tải mã nguồn." >&2
      exit 1
    fi
    mkdir -p "$TARGET_DIR"
    cp -a "$TMP_EXT"/. "$TARGET_DIR"/
    rm -rf "$TMP_EXT"
    trap - EXIT
  fi
  cd "$TARGET_DIR"
  SCRIPT_DIR="$PWD"
fi

echo "=================================================="
echo "  Autoclip VN — Cài đặt tự động"
echo "=================================================="

OS_NAME="$(uname -s)"
if [ "$OS_NAME" = "Darwin" ]; then
  CPU_CORES="$(sysctl -n hw.ncpu 2>/dev/null || echo "?")"
  RAM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
  RAM_GB=$(( RAM_BYTES / 1024 / 1024 / 1024 ))
else
  CPU_CORES="$(nproc 2>/dev/null || echo "?")"
  RAM_KB="$(awk '/MemTotal/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
  RAM_GB=$(( RAM_KB / 1024 / 1024 ))
fi
DISK_FREE_GB="$(df -Pk . | awk 'NR==2 {printf "%.1f", $4/1048576}')"

GPU_INFO=""
HAS_GPU=0
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n1 || true)"
  if [ -n "$GPU_INFO" ]; then
    HAS_GPU=1
  fi
fi

echo "Thư mục      : $SCRIPT_DIR"
echo "Hệ điều hành : $OS_NAME ($(uname -m))"
echo "CPU / RAM    : ${CPU_CORES} luồng · ~${RAM_GB} GB RAM · Trống ${DISK_FREE_GB} GB"
if [ "$HAS_GPU" -eq 1 ]; then
  echo "GPU NVIDIA   : $GPU_INFO"
else
  echo "GPU NVIDIA   : Không phát hiện (chạy chế độ CPU)"
fi

if [ -x "$SCRIPT_DIR/bin/ffmpeg" ]; then
  export PATH="$SCRIPT_DIR/bin:$PATH"
  echo "ffmpeg       : Đã có trong $SCRIPT_DIR/bin/ffmpeg"
elif command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg       : Đã cài ($(command -v ffmpeg))"
else
  echo "CẢNH BÁO     : Chưa có ffmpeg!"
  if [ "$OS_NAME" = "Darwin" ]; then
    echo "  -> Cài nhanh bằng: brew install ffmpeg (hoặc dùng bản Portable từ Releases)"
  else
    echo "  -> Cài nhanh bằng: sudo apt update && sudo apt install -y ffmpeg"
  fi
fi

RECOMMENDED="onnx-cpu"
[ "$HAS_GPU" -eq 1 ] && RECOMMENDED="onnx-gpu"

if [ -z "$MODE" ]; then
  if [ -t 0 ]; then
    echo ""
    echo "Chọn cấu hình cài đặt (khuyến nghị: $RECOMMENDED):"
    echo "  1) ONNX CPU      (~700–850 MB, không cần PyTorch — gọn nhẹ cho máy không GPU rời)"
    echo "  2) ONNX GPU      (~1.5–2.5 GB, NVIDIA CUDA — tách giọng & đo nốt nhanh, không cần PyTorch)"
    echo "  3) PyTorch GPU   (~7.5 GB, dành cho dev — đầy đủ Demucs, torchfcpe & export ONNX)"
    DEFAULT_NUM="1"
    [ "$RECOMMENDED" = "onnx-gpu" ] && DEFAULT_NUM="2"
    printf "Nhập lựa chọn [1/2/3] (mặc định %s): " "$DEFAULT_NUM"
    read -r CHOICE || CHOICE=""
    CHOICE="${CHOICE:-$DEFAULT_NUM}"
    case "$CHOICE" in
      1|onnx-cpu) MODE="onnx-cpu" ;;
      2|onnx-gpu) MODE="onnx-gpu" ;;
      3|pytorch-gpu) MODE="pytorch-gpu" ;;
      *) echo "Lựa chọn không hợp lệ: $CHOICE" >&2; exit 2 ;;
    esac
  else
    MODE="$RECOMMENDED"
  fi
fi

case "$MODE" in
  onnx-cpu|onnx-gpu|pytorch-gpu) ;;
  *) echo "Chế độ không hợp lệ: $MODE (chọn onnx-cpu | onnx-gpu | pytorch-gpu)" >&2; exit 2 ;;
esac

echo ""
echo "-> Cấu hình đã chọn: $MODE"

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
USE_UV=0
if command -v uv >/dev/null 2>&1; then
  USE_UV=1
else
  echo "Đang cài trình quản lý gói uv (tự quản lý Python 3.12)..."
  if curl -LsSf https://astral.sh/uv/install.sh | sh; then
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    command -v uv >/dev/null 2>&1 && USE_UV=1
  fi
fi

if [ "$USE_UV" -eq 1 ]; then
  echo "Sử dụng uv: $(uv --version)"
  if [ "$MODE" = "pytorch-gpu" ]; then
    uv sync --group gpu
  else
    [ -d .venv ] || uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -e ".[$MODE]"
    if [ "$MODE" = "onnx-gpu" ]; then
      uv pip uninstall --python .venv/bin/python onnxruntime || true
      uv pip install --python .venv/bin/python --reinstall --no-deps "onnxruntime-gpu>=1.19,<1.24"
    fi
  fi
else
  echo "Không dùng được uv, chuyển sang python3 -m venv + pip..."
  PY_BIN="$(command -v python3.12 || command -v python3.11 || command -v python3 || true)"
  if [ -z "$PY_BIN" ] || ! "$PY_BIN" -c "import sys; raise SystemExit(0 if (3,11) <= sys.version_info[:2] < (3,13) else 1)" >/dev/null 2>&1; then
    echo "Lỗi: không cài được uv và máy chưa có Python 3.11 hoặc 3.12." >&2
    exit 1
  fi
  [ -d .venv ] || "$PY_BIN" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  if [ "$MODE" = "pytorch-gpu" ]; then
    .venv/bin/pip install -e .
    .venv/bin/pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchaudio==2.8.0
    .venv/bin/pip install demucs==4.0.1 --no-deps
    .venv/bin/pip install torchcrepe torchfcpe onnx dora-search einops julius lameenc openunmix pyyaml tqdm nvidia-ml-py
  else
    .venv/bin/pip install -e ".[$MODE]"
    if [ "$MODE" = "onnx-gpu" ]; then
      .venv/bin/pip uninstall -y onnxruntime || true
      .venv/bin/pip install --force-reinstall --no-deps "onnxruntime-gpu>=1.19,<1.24"
    fi
  fi
fi

echo ""
echo "Đang kiểm tra / tải model ONNX (UVR-MDX-NET-Voc_FT.onnx & YuNet)..."
.venv/bin/python -m autoclip_vn.cli models download

if [ "$MODE" = "pytorch-gpu" ] && [ ! -f "assets/models/fcpe.onnx" ] && [ -f "scripts/export_onnx.py" ]; then
  echo "Đang export assets/models/fcpe.onnx..."
  .venv/bin/python scripts/export_onnx.py --fcpe || true
fi

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
  echo "Đã tạo file .env mặc định từ .env.example."
fi

URL="http://127.0.0.1:${PORT}"
echo ""
echo "=================================================="
echo "  Cài đặt hoàn tất!"
echo "  Mở Studio tại: $URL"
echo "  Khởi động lại sau này bằng: cd \"$SCRIPT_DIR\" && ./start.sh"
echo "=================================================="

if [ "$NO_START" -eq 0 ]; then
  exec "$SCRIPT_DIR/start.sh" "$PORT"
fi
