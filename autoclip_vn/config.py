from __future__ import annotations

import contextvars
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from .platform_compat import ensure_bundled_bin_on_path

_env_home = os.environ.get("AUTOCLIP_HOME", "").strip()
if _env_home:
    ROOT = Path(_env_home).resolve()
else:
    _pkg_root = Path(__file__).resolve().parent.parent
    _prefix_parent = Path(sys.prefix).resolve().parent
    if (_pkg_root / "assets").is_dir():
        ROOT = _pkg_root
    elif (_prefix_parent / "assets").is_dir():
        ROOT = _prefix_parent
    elif (Path.cwd() / "assets").is_dir():
        ROOT = Path.cwd().resolve()
    else:
        ROOT = _pkg_root
load_dotenv(ROOT / ".env")

BIN_DIR = ROOT / "bin"
ensure_bundled_bin_on_path(BIN_DIR)

OUT_DIR = Path(os.environ["AUTOCLIP_OUT"].strip()).resolve() if os.environ.get("AUTOCLIP_OUT", "").strip() else (ROOT / "out")
WORK_DIR = Path(os.environ["AUTOCLIP_WORK"].strip()).resolve() if os.environ.get("AUTOCLIP_WORK", "").strip() else (ROOT / "work")
ASSETS = ROOT / "assets"
FONTS_DIR = ASSETS / "fonts"
_env_models = os.environ.get("AUTOCLIP_MODELS_DIR", "").strip()
MODELS_DIR = Path(_env_models) if _env_models else (ASSETS / "models")

OUT_W, OUT_H, OUT_FPS = 1080, 1920, 30


def default_dir(env_key: str, rel_name: str) -> Path:
    """Trả về thư mục WORK/OUT theo AUTOCLIP_WORK/AUTOCLIP_OUT/AUTOCLIP_HOME nếu đã cấu hình, ngược lại dùng rel_name."""
    if os.environ.get(env_key, "").strip() or os.environ.get("AUTOCLIP_HOME", "").strip():
        return OUT_DIR if env_key == "AUTOCLIP_OUT" else WORK_DIR
    return Path(rel_name)


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    api_key: str
    model: str

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)


def llm_config() -> LLMConfig:
    from . import settings

    c = settings.load()["llm"]
    return LLMConfig(base_url=c["base_url"].rstrip("/"), api_key=c["api_key"], model=c["model"])


_force_cpu: contextvars.ContextVar[bool] = contextvars.ContextVar("autoclip_force_cpu", default=False)


@contextmanager
def force_cpu():
    """Trong khối này torch_device() luôn trả 'cpu' (bản CPU của bước GPU khi không xin được VRAM)."""
    tok = _force_cpu.set(True)
    try:
        yield
    finally:
        _force_cpu.reset(tok)


def torch_device() -> str:
    """'cuda' hoặc 'cpu' theo cài đặt (auto: dùng CUDA qua PyTorch hoặc ONNX Runtime nếu có)."""
    from . import settings

    if _force_cpu.get():
        return "cpu"

    want = settings.load()["device"]
    if want == "cpu":
        return "cpu"
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        from .analysis import onnx_ai

        return "cuda" if onnx_ai.onnx_has_cuda() else "cpu"


def x264_args() -> list[str]:
    from . import settings

    try:
        threads = int(settings.load()["cpu_threads"])
    except (TypeError, ValueError):
        threads = 0
    if not threads:
        from .threads import effective

        threads = effective()
    return ["-c:v", "libx264", "-preset", "veryfast" if torch_device() == "cpu" else "medium", "-crf", "20",
            "-maxrate", "15M", "-bufsize", "20M", "-profile:v", "high"] + (["-threads", str(threads)] if threads else [])


def video_encoder_args() -> list[str]:
    """H.264: NVENC chỉ khi được phép VÀ đang dùng GPU (device=cpu ép CUDA_VISIBLE_DEVICES rỗng nên NVENC không chạy)."""
    from . import settings
    from .media import has_encoder

    want = settings.load()["encoder"]
    if want != "x264" and torch_device() == "cuda" and has_encoder("h264_nvenc"):
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "20", "-b:v", "10M",
                "-maxrate", "15M", "-bufsize", "20M", "-profile:v", "high"]
    return x264_args()


def run_with_encoder_fallback(build_cmd, out) -> None:
    """build_cmd(encoder_args, tmp_path) -> lệnh ffmpeg. Ghi ra file tạm rồi đổi tên; NVENC lỗi thì thử lại x264."""
    import os
    from pathlib import Path

    from .media import run

    out = Path(out)
    tmp = out.with_name(f".{out.stem}.part{out.suffix}")
    try:
        try:
            run(build_cmd(video_encoder_args(), tmp))
        except Exception:
            if video_encoder_args()[1] == "libx264":
                raise
            run(build_cmd(x264_args(), tmp))  # NVENC có thể lỗi lúc chạy (hết phiên, driver WSL)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
