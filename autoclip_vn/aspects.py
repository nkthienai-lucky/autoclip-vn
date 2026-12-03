"""Bảng bố cục DUY NHẤT cho 4 tỉ lệ xuất: kích thước, vị trí chữ, thẻ hook, kiểu khung, hình học Đo nốt cao.

Pillow, ASS, ffmpeg và trình duyệt (`to_public`) cùng đọc số liệu ở đây; chỉnh bố cục thì chỉ sửa file này.
Mọi toạ độ tính theo pixel của khung đầu ra. `title_y` là mép trên khối tiêu đề; `lyric_y` là tâm dòng lời.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from .models import EditPlan


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class NotcaoGeom:
    video: Rect
    panel: Rect
    panel_scale: float  # panel gốc 1080x820, co đều hai chiều
    bg: tuple[int, int, int]  # màu nền phần khung không bị video/panel phủ
    text_scale: float = 1.0  # cỡ chữ/nhãn trên vùng video so với 9:16


@dataclass(frozen=True)
class Aspect:
    ratio: str
    w: int
    h: int
    layouts: tuple[str, ...]
    video_h: int  # chiều cao video ở bố cục stack (không có stack: bằng h)
    title_y: dict[str, int]
    lyric_y: dict[str, int]
    title_align: Literal["center", "left"]
    title_fs: int
    sub_fs: int
    lyric_fs: int
    margin_x: int  # lề chữ tiêu đề (lời thụt thêm 10px)
    card_y: int  # tâm thẻ hook
    card_w: int
    card_x: Literal["center", "left"]  # left: mép trái thẻ ở margin_x
    frame_style: Literal["full", "compact"]
    notcao: NotcaoGeom


BOTTOM_MARGIN = 24  # dòng lời nằm sát đáy (1:1, 16:9) không được lấn vào khoảng này

_BG = (11, 11, 22)

ASPECTS: dict[str, Aspect] = {a.ratio: a for a in (
    Aspect("9:16", 1080, 1920, ("fill", "stack"), video_h=1020,
           title_y={"fill": 1250, "stack": 1300}, lyric_y={"fill": 835, "stack": 905},
           title_align="center", title_fs=58, sub_fs=52, lyric_fs=39, margin_x=70,
           card_y=1300, card_w=744, card_x="center", frame_style="full",
           notcao=NotcaoGeom(Rect(0, 0, 1080, 1100), Rect(0, 1100, 1080, 820), 1.0, _BG)),
    Aspect("4:5", 1080, 1350, ("fill", "stack"), video_h=716,
           title_y={"fill": 880, "stack": 914}, lyric_y={"fill": 587, "stack": 636},
           title_align="center", title_fs=52, sub_fs=44, lyric_fs=38, margin_x=70,
           card_y=914, card_w=744, card_x="center", frame_style="compact",
           notcao=NotcaoGeom(Rect(0, 0, 1080, 530), Rect(0, 530, 1080, 820), 1.0, _BG, 0.69)),
    # 1:1 và 16:9: lời nằm DƯỚI tiêu đề nên cỡ chữ phải đủ nhỏ để hai khối không chạm nhau.
    Aspect("1:1", 1080, 1080, ("fill",), video_h=1080,
           title_y={"fill": 700}, lyric_y={"fill": 930},
           title_align="center", title_fs=48, sub_fs=38, lyric_fs=36, margin_x=70,
           card_y=560, card_w=860, card_x="center", frame_style="compact",
           notcao=NotcaoGeom(Rect(0, 0, 1080, 424), Rect(108, 424, 864, 656), 0.8, _BG, 0.62)),
    Aspect("16:9", 1920, 1080, ("fill",), video_h=1080,
           title_y={"fill": 900}, lyric_y={"fill": 1000},
           title_align="left", title_fs=46, sub_fs=34, lyric_fs=32, margin_x=96,
           card_y=540, card_w=900, card_x="left", frame_style="compact",
           notcao=NotcaoGeom(Rect(0, 0, 1080, 1080), Rect(1080, 221, 840, 638), 0.7778, _BG, 0.98)),
)}

RATIOS = tuple(ASPECTS)


def get(ratio: str) -> Aspect:
    try:
        return ASPECTS[ratio]
    except (KeyError, TypeError):
        raise ValueError(f"tỉ lệ phải thuộc {', '.join(RATIOS)} (nhận: {ratio!r})") from None


def for_size(w: int, h: int) -> Aspect:
    """Tỉ lệ có đúng kích thước này; kích thước lạ (plan cũ) dùng bố cục 9:16 để tương thích."""
    return next((a for a in ASPECTS.values() if (a.w, a.h) == (w, h)), ASPECTS["9:16"])


def resolve_layout(a: Aspect, layout: str) -> str:
    return layout if layout in a.layouts else "fill"


def plan_for(plan: EditPlan, ratio: str) -> EditPlan:
    """Bản sao của plan theo tỉ lệ khác (không ghi đĩa)."""
    a = get(ratio)
    return plan.model_copy(deep=True, update={"width": a.w, "height": a.h, "layout": resolve_layout(a, plan.layout)})


def to_public() -> list[dict]:
    """Số liệu bố cục cho trình duyệt (xem nhanh), để UI không chép lại hằng số."""
    return [asdict(a) for a in ASPECTS.values()]
