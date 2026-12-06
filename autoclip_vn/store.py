"""Kho artifact theo khoá nội dung: root/<fp>/<stage>/<key>/<filename> + manifest.json (dấu commit)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from .cachefs import locked

if TYPE_CHECKING:  # tránh phụ thuộc cứng vào trace.py
    from .trace import Tracer

_BLOCK = 1 << 20


def source_fingerprint(path: Path) -> str:
    """Vân tay nguồn: sha1(kích thước + 3 khối 1MiB đầu/giữa/cuối), không phụ thuộc tên/đường dẫn."""
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.sha1(str(size).encode() + b"\0")
    with path.open("rb") as f:
        if size < 3 * _BLOCK:
            h.update(f.read())
        else:
            for off in (0, (size - _BLOCK) // 2, size - _BLOCK):
                f.seek(off)
                h.update(f.read(_BLOCK))
    return "fp_" + h.hexdigest()[:16]


def _norm(v):
    if isinstance(v, bool) or v is None or isinstance(v, (str, int)):
        return v
    if isinstance(v, float):
        r = round(v, 2)
        return int(r) if r.is_integer() else r  # 1 và 1.0 cùng khoá; -0.0 -> 0
    if isinstance(v, dict):
        return {str(k): _norm(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    return str(v)


def _touch(manifest: Path) -> None:
    """Đánh dấu vừa dùng (khoá LRU của gc là mtime manifest); lỗi bỏ qua."""
    try:
        os.utime(manifest)
    except OSError:
        pass


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)

    @staticmethod
    def _key(stage: str, version: int, inputs: dict) -> str:
        blob = json.dumps({"stage": stage, "version": version, "inputs": _norm(inputs)},
                          sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha1(blob.encode()).hexdigest()[:16]

    @staticmethod
    def key(stage: str, version: int, /, **inputs) -> str:
        return Store._key(stage, version, inputs)

    def find(self, source_fp: str, stage: str, version: int, inputs: dict, filename: str) -> Path | None:
        """Artifact đã commit (có manifest) hoặc None; không dựng gì."""
        d = self.root / source_fp / stage / self._key(stage, version, inputs)
        out = d / filename
        if (d / "manifest.json").exists() and out.exists():
            _touch(d / "manifest.json")
            return out
        return None

    def get_or_build(self, source_fp: str, stage: str, version: int, inputs: dict,
                     build: Callable[[Path], None], *, filename: str,
                     tracer: Tracer | None = None) -> Path:
        key = self._key(stage, version, inputs)
        d = self.root / source_fp / stage / key
        out, manifest = d / filename, d / "manifest.json"
        if manifest.exists() and out.exists():
            _touch(manifest)
            if tracer is not None:
                tracer.cached(stage)
            return out
        d.parent.mkdir(parents=True, exist_ok=True)
        with locked(d):
            if manifest.exists() and out.exists():  # job khác vừa dựng xong
                _touch(manifest)
                if tracer is not None:
                    tracer.cached(stage)
                return out
            d.mkdir(parents=True, exist_ok=True)
            for stale in d.glob(".tmp-*"):  # dư lại từ tiến trình bị giết
                shutil.rmtree(stale, ignore_errors=True)
            out.unlink(missing_ok=True)
            manifest.unlink(missing_ok=True)
            stage_dir = d / f".tmp-{os.getpid()}"
            stage_dir.mkdir()
            try:
                tmp = stage_dir / filename
                build(tmp)
                os.replace(tmp, out)
                m = {"stage": stage, "version": version, "inputs": _norm(inputs),
                     "filename": filename, "built_at": time.time()}
                mt = d / f".manifest.{os.getpid()}.part"
                mt.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
                os.replace(mt, manifest)  # commit
            except BaseException:
                out.unlink(missing_ok=True)
                raise
            finally:
                shutil.rmtree(stage_dir, ignore_errors=True)
        return out


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def import_legacy(work_dir: Path, store: Store) -> int:
    """Nhập cache cũ work/<id>/ (index.json, vocals.wav, pitch*.npz) vào store/<fp>/legacy/ bằng hardlink."""
    work_dir = Path(work_dir)
    srcs = sorted(p for p in work_dir.glob("source.*") if p.suffix != ".part")
    if not srcs:
        return 0
    fp = source_fingerprint(srcs[0])
    dest = store.root / fp / "legacy"
    files = [p for p in [work_dir / "index.json", *sorted(work_dir.glob("vocals*.wav")), *sorted(work_dir.glob("pitch*.npz"))]
             if p.is_file()]
    n = 0
    dest.mkdir(parents=True, exist_ok=True)
    for p in files:
        dst = dest / p.name
        if dst.exists():
            continue
        tmp = dest / f".{p.name}.{os.getpid()}.part"
        tmp.unlink(missing_ok=True)
        _link_or_copy(p, tmp)
        os.replace(tmp, dst)
        n += 1
    return n
