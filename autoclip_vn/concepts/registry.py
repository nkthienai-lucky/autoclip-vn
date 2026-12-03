"""Sổ đăng ký concept: một nguồn sự thật cho engine, validate, runner, CLI và form Studio.

Module này nhẹ (không import torch/ffmpeg...). Khai báo siêu dữ liệu nằm ở `_declare.py`; mã chạy thật
(`make_opts/build_graph/result`) nằm ở module concept, nạp lười qua `Concept.module`.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class OptionSpec:
    """Đặc tả một tuỳ chọn. num/int: lo..hi là khoảng giá trị; str: hi là độ dài tối đa; enum: choices."""

    name: str
    label: str
    kind: Literal["num", "int", "str", "bool", "enum"]
    default: Any
    lo: float | None = None
    hi: float | None = None
    choices: tuple[str, ...] = ()
    help: str = ""


@dataclass(frozen=True)
class Concept:
    kind: str
    title: str
    stages: tuple[str, ...]
    options: tuple[OptionSpec, ...]
    module: str
    needs_second_source: bool = False
    aliases: tuple[str, ...] = ()
    description: str = ""


_REG: dict[str, Concept] = {}
_ALIAS: dict[str, str] = {}
_loaded = False


def register(c: Concept) -> None:
    if c.kind in _REG or c.kind in _ALIAS:
        raise ValueError(f"Concept đã đăng ký: {c.kind}")
    for a in c.aliases:
        if a in _REG or a in _ALIAS:
            raise ValueError(f"Bí danh concept đã tồn tại: {a}")
    _REG[c.kind] = c
    for a in c.aliases:
        _ALIAS[a] = c.kind


def load_all() -> None:
    """Nạp mọi khai báo concept (idempotent, nhẹ)."""
    global _loaded
    if not _loaded:
        _loaded = True
        from . import _declare  # noqa: F401  (đăng ký khi import)


def all_concepts() -> list[Concept]:
    load_all()
    return list(_REG.values())


def kinds() -> list[str]:
    """Mọi kind hợp lệ, gồm cả bí danh."""
    load_all()
    return [*_REG, *_ALIAS]


def get(kind: str) -> Concept:
    load_all()
    kind = _ALIAS.get(kind, kind)
    if kind not in _REG:
        raise ValueError(f"Loại job không hỗ trợ: {kind}")
    return _REG[kind]


def module_of(kind: str):
    """Import module chạy thật của concept (nặng: chỉ gọi ở tiến trình runner/engine)."""
    return importlib.import_module(get(kind).module)


# ---------- kiểm tra tuỳ chọn (thông điệp lỗi giữ nguyên như validate cũ) ----------
def _num(v, lo: float, hi: float, name: str, integer: bool = False) -> float | int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi or not math.isfinite(v):
        raise ValueError(f"{name}: phải là số trong {lo}..{hi}")
    if integer:
        if int(v) != v:
            raise ValueError(f"{name}: phải là số nguyên")
        return int(v)
    return float(v)


def _check(spec: OptionSpec, v):
    n = spec.name
    if spec.kind == "num":
        return _num(v, spec.lo, spec.hi, n)
    if spec.kind == "int":
        return _num(v, spec.lo, spec.hi, n, True)
    if spec.kind == "str":
        if not isinstance(v, str) or len(v) > spec.hi or "\x00" in v:
            raise ValueError(f"{n}: phải là chuỗi (tối đa {spec.hi} ký tự)")
        return v
    if spec.kind == "bool":
        if not isinstance(v, bool):
            raise ValueError(f"{n}: phải là true/false")
        return v
    if spec.kind == "enum":
        if v not in spec.choices:
            raise ValueError(f"{n}: phải thuộc {sorted(spec.choices, key=str)}")
        return v
    raise ValueError(f"{n}: kiểu tuỳ chọn không hỗ trợ")


def validate_options(kind: str, raw: dict) -> dict:
    """Chỉ nhận khoá có trong đặc tả của concept; ép kiểu/khoảng. Giá trị None/"" bị bỏ qua."""
    c = get(kind)
    if not isinstance(raw, dict):
        raise ValueError("options phải là đối tượng")
    specs = {o.name: o for o in c.options}
    out = {}
    for k, v in raw.items():
        if v in (None, ""):
            continue
        if k not in specs:
            raise ValueError(f"Tuỳ chọn không hợp lệ cho '{kind}': {k}")
        out[k] = _check(specs[k], v)
    return out


def to_public(c: Concept) -> dict:
    return {"kind": c.kind, "title": c.title, "description": c.description, "stages": list(c.stages),
            "needs_second_source": c.needs_second_source, "aliases": list(c.aliases),
            "options": [{"name": o.name, "label": o.label, "kind": o.kind, "default": o.default, "lo": o.lo,
                         "hi": o.hi, "choices": list(o.choices), "help": o.help} for o in c.options]}
