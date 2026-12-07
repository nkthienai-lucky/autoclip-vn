"""Schema dữ liệu: Media Index (kết quả phân tích) và EditPlan (hợp đồng giữa planner và renderer).

Mọi thời gian tính bằng giây (float). Toạ độ crop chuẩn hoá 0..1.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class SourceInfo(BaseModel):
    id: str
    title: str = ""
    uploader: str = ""
    url: str | None = None
    video_path: str
    duration: float
    width: int
    height: int
    fps: float
    subtitle_path: str | None = None
    fp: str = ""
    content_box: tuple[int, int, int, int] | None = Field(
        default=None, description="Vùng hình thật (x, y, w, h) sau khi bỏ viền đen")
    chapters: list[dict] = Field(default_factory=list, description="Danh sách chapter [{title, start_time, end_time}]")
    heatmap: list[dict] = Field(default_factory=list, description="Most Replayed [{start_time, end_time, value}]")


class AudioAnalysis(BaseModel):
    tempo: float
    beats: list[float]
    downbeats: list[float]
    grid_step: float = Field(description="Bước lưới (giây) của các đường cong bên dưới")
    energy: list[float] = Field(description="RMS chuẩn hoá 0..1 trên lưới grid_step")
    repetition: list[float] = Field(description="Độ lặp lại (gợi ý điệp khúc) 0..1 trên lưới")


class MediaIndex(BaseModel):
    version: int = 2
    source: SourceInfo
    audio: AudioAnalysis
    lyric_repetition: list[float] = Field(
        default=[], description="Độ lặp lại của lời (từ phụ đề) trên cùng lưới với audio")


class Window(BaseModel):
    start: float
    end: float
    score: float
    features: dict[str, float] = {}

    @property
    def duration(self) -> float:
        return self.end - self.start


class Word(BaseModel):
    w: str
    start: float
    end: float


class LyricLine(BaseModel):
    text: str
    start: float
    end: float


CAPTION_STYLES: tuple[str, ...] = (
    "classic",
    "modern",
    "hormozi",
    "box_highlight",
    "podcast_clean",
    "mrbeast_pop",
    "minimal_cinema",
    "karaoke_neon",
)

CaptionStyle = Literal[
    "classic",
    "modern",
    "hormozi",
    "box_highlight",
    "podcast_clean",
    "mrbeast_pop",
    "minimal_cinema",
    "karaoke_neon",
]


class Crop(BaseModel):
    mode: Literal["face", "center", "blur", "multi", "split"]
    cx: float = 0.5  # tâm crop theo chiều ngang, chuẩn hoá 0..1
    cx2: float | None = Field(default=None, description="Tâm crop mặt thứ 2 khi mode='split'")
    keys: list[tuple[float, float]] = Field(
        default=[], description="Keyframe (t trong clip, cx) để khung bám theo người; rỗng = đứng yên")


class Clip(BaseModel):
    id: str
    src_in: float
    src_out: float
    start: float = Field(description="Vị trí trên timeline đầu ra")
    crop: Crop

    @model_validator(mode="after")
    def _check(self) -> "Clip":
        if self.src_out <= self.src_in:
            raise ValueError(f"clip {self.id}: src_out phải > src_in")
        return self

    @property
    def duration(self) -> float:
        return self.src_out - self.src_in


class Segment(BaseModel):
    """Một phần của video (ví dụ INTRO / ĐIỆP KHÚC / OUTRO), có tiêu đề riêng."""
    id: str
    window: Window
    title: str = Field(description="Dòng vàng IN HOA, thường là tên bài")
    subtitle: str = Field(default="", description="Dòng trắng: nghệ sĩ - phần / nguồn")
    clips: list[Clip]
    start: float = Field(description="Vị trí bắt đầu trên timeline đầu ra")

    @property
    def duration(self) -> float:
        return self.window.duration

    @property
    def end(self) -> float:
        return self.start + self.duration


class HookCard(BaseModel):
    dark: str = Field(description="Vế đầu (nâu đậm), thường kết thúc bằng dấu hai chấm")
    highlight: str = Field(description="Vế sau (vàng cam)")
    start: float = 0.0
    end: float = 5.5


class Brand(BaseModel):
    name: str = "TÊN KÊNH"
    tagline: str = "ÂM NHẠC • SHOWBIZ • CONCERT"
    collection: int | None = None


class EditPlan(BaseModel):
    version: str = "2.0"
    source_path: str
    content_box: tuple[int, int, int, int] | None = None
    width: int = 1080
    height: int = 1920
    fps: int = 30
    layout: Literal["fill", "stack"] = "fill"
    style: CaptionStyle = "classic"
    brand_kit_id: str = ""
    brand_kit_fp: str = ""
    brand_kit: Any | None = None
    multi_layout: str = "stack"
    segments: list[Segment]
    hook_card: HookCard | None = None
    brand: Brand = Brand()
    lines: list[LyricLine] = Field(default=[], description="Lời theo câu, thời gian theo timeline đầu ra")
    words: list[Word] = Field(default=[], description="Từ hát có timestamp theo timeline đầu ra")
    downbeats: list[float] = Field(default=[], description="Mốc phách mạnh theo timeline đầu ra")
    lyrics_source: Literal["youtube", "whisper", "custom", "none"] = "none"
    tracks: dict[str, list[LyricLine]] = {}
    burn_lang: str = ""
    caption: str = ""
    hashtags: list[str] = []
    loudness_lufs: float = -14.0

    @field_validator("brand_kit", mode="before")
    @classmethod
    def _coerce_brand_kit(cls, v: Any) -> Any:
        if v is None:
            return None
        from .brand_kit import BrandKit

        return v if isinstance(v, BrandKit) else BrandKit.model_validate(v)

    @property
    def duration(self) -> float:
        return sum(s.duration for s in self.segments)

    @property
    def clips(self) -> list[Clip]:
        return [c for s in self.segments for c in s.clips]

    @model_validator(mode="after")
    def _contiguous(self) -> "EditPlan":
        t = 0.0
        for seg in self.segments:
            if abs(seg.start - t) > 1e-3:
                raise ValueError(f"segment {seg.id} bắt đầu ở {seg.start:.3f}, mong đợi {t:.3f}")
            for c in seg.clips:
                if abs(c.start - t) > 1e-3:
                    raise ValueError(f"clip {c.id} bắt đầu ở {c.start:.3f}, mong đợi {t:.3f}")
                t += c.duration
            if seg.clips and abs(t - seg.end) > 0.05:
                raise ValueError(f"segment {seg.id}: tổng clip lệch thời lượng cửa sổ")
        return self
