"""Brand Kit & bảng màu/kiểu chữ tuỳ chỉnh cho 8 preset caption viral."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

from .models import CAPTION_STYLES, CaptionStyle

_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_SAFE_FONT_NAMES = {
    "Be Vietnam Pro",
    "Be Vietnam Pro Bold",
    "Be Vietnam Pro ExtraBold",
    "DejaVu Serif",
    "DejaVu Sans",
}


class BrandKit(BaseModel):
    id: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    name: str = Field(min_length=1, max_length=80)
    channel_name: str = Field(default="", max_length=80)
    tagline: str = Field(default="", max_length=120)
    caption_style: CaptionStyle = "modern"
    primary_color: str = "#FFFFFF"
    accent_color: str = "#F59E0B"
    outline_color: str = "#0B1020"
    font_family: str = "Be Vietnam Pro"
    font_scale: float = Field(default=1.0, ge=0.75, le=1.35)
    y_offset_pct: int = Field(default=0, ge=-25, le=25)

    @field_validator("primary_color", "accent_color", "outline_color")
    @classmethod
    def _check_hex(cls, v: str) -> str:
        s = (v or "").strip()
        if not _HEX_RE.fullmatch(s):
            raise ValueError(f"Màu hex không hợp lệ (cần dạng #RRGGBB): {v}")
        return s.upper()

    @field_validator("font_family")
    @classmethod
    def _check_font(cls, v: str) -> str:
        s = (v or "").strip() or "Be Vietnam Pro"
        if s not in _SAFE_FONT_NAMES:
            return "Be Vietnam Pro"
        return s

    def font_family_ass(self) -> str:
        """Tên font chuẩn hoá cho libass (khớp family trong TTF)."""
        return font_family_ass(self.font_family)


def font_family_ass(font_family: str | BrandKit) -> str:
    """Chuẩn hoá tên font sang family name thật trong TTF cho libass."""
    raw = font_family.font_family if isinstance(font_family, BrandKit) else font_family
    s = (raw or "").strip() or "Be Vietnam Pro"
    if s in ("Be Vietnam Pro Bold", "DejaVu Sans"):
        return "Be Vietnam Pro"
    return s


def hex_to_ass_bgr(hex_rgb: str, alpha: int = 0) -> str:
    """Chuyển #RRGGBB -> chuỗi màu ASS &HAABBGGRR&."""
    clean = (hex_rgb or "#FFFFFF").strip().lstrip("#")
    if len(clean) != 6 or not all(c in "0123456789abcdefABCDEF" for c in clean):
        clean = "FFFFFF"
    r, g, b = clean[0:2].upper(), clean[2:4].upper(), clean[4:6].upper()
    a = max(0, min(255, int(alpha)))
    return f"&H{a:02X}{b}{g}{r}&"


def brand_kit_fp(kit: BrandKit | dict | None) -> str:
    if kit is None:
        return ""
    data = kit.model_dump() if isinstance(kit, BrandKit) else BrandKit.model_validate(kit).model_dump()
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def default_brand_kits() -> list[dict[str, Any]]:
    return [
        BrandKit(
            id="music-gold",
            name="Nhạc Việt Vàng Cổ Điển",
            caption_style="classic",
            primary_color="#FFFFFF",
            accent_color="#E8A84C",
            outline_color="#000000",
            font_family="DejaVu Serif",
        ).model_dump(),
        BrandKit(
            id="hormozi-pink",
            name="Shorts Viral Hồng / Vàng (Hormozi)",
            caption_style="hormozi",
            primary_color="#FFFFFF",
            accent_color="#FACC15",
            outline_color="#0B1020",
            font_family="Be Vietnam Pro",
            font_scale=1.1,
        ).model_dump(),
        BrandKit(
            id="podcast-clean",
            name="Podcast Sạch Sẽ (Hộp Tối)",
            caption_style="podcast_clean",
            primary_color="#F8FAFC",
            accent_color="#38BDF8",
            outline_color="#080C16",
            font_family="Be Vietnam Pro",
        ).model_dump(),
    ]


def resolve_brand_kit(cfg: dict[str, Any] | None = None, kit_id: str | None = None) -> BrandKit | None:
    if cfg is None:
        from . import settings

        cfg = settings.load()
    target = (kit_id or cfg.get("active_brand_kit") or "").strip()
    kits = cfg.get("brand_kits") or []
    for raw in kits:
        if isinstance(raw, dict) and raw.get("id") == target:
            try:
                return BrandKit.model_validate(raw)
            except Exception:
                return None
    if target:
        for raw in default_brand_kits():
            if raw["id"] == target:
                return BrandKit.model_validate(raw)
    return None


def is_valid_style(style: str) -> bool:
    return style in CAPTION_STYLES
