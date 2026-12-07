"""Lọc, loại trùng và chấm điểm ứng viên video (hàm thuần, không I/O)."""

from __future__ import annotations

import difflib
import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from .models import Video

MIN_DUR = 60.0
MAX_DUR = 900.0
MAX_DUR_LONG = 14400.0
TITLE_SIM_DUP = 0.88
MAX_KEYWORDS = 6
PER_QUERY = 15
MAX_CANDIDATES = 100
QUERY_TIMEOUT = 60.0
QUERY_GAP = 1.0

ContentType = Literal["music", "podcast", "general"]
VALID_CONTENT_TYPES: tuple[str, ...] = ("music", "podcast", "general")

NOT_MUSIC_HINTS = (
    "full album",
    "playlist",
    "nonstop",
    "1 hour",
    "2 hours",
    "compilation",
    "reaction",
    "tập ",
    "phim ",
)

RejectionReason = Literal[
    "unavailable",
    "age_restricted",
    "no_duration",
    "too_short",
    "too_long",
    "no_subs",
    "low_views",
    "low_likes",
    "wrong_lang",
    "not_music",
    "duplicate",
]


@dataclass
class Filters:
    min_dur: float = MIN_DUR
    max_dur: float | None = None
    need_subs: bool = False
    min_views: int = 0
    min_like_ratio: float = 0.0
    lang: str = ""
    content_type: ContentType = "music"

    def __post_init__(self) -> None:
        if self.content_type not in VALID_CONTENT_TYPES:
            raise ValueError(f"content_type phải thuộc {VALID_CONTENT_TYPES}")
        self._explicit_max_dur = self.max_dur is not None
        if self.max_dur is None:
            self.max_dur = MAX_DUR if self.content_type == "music" else MAX_DUR_LONG


@dataclass
class Rejection:
    video_id: str
    reason: RejectionReason
    detail: str


@dataclass
class RankResult:
    kept: list[tuple[Video, float, dict[str, float]]]
    rejected: list[Rejection]
    warnings: list[str]


_NOISE_TAGS = re.compile(
    r"\b(?:official|mv|m/v|music\s*video|lyrics?|audio|video|hd|4k|live|visualizer|ft\.?|feat\.?)\b",
    re.I,
)
_PUNCT = re.compile(r"[^\w\s]", re.U)


def normalize_title(t: str) -> str:
    s = str(t or "").replace("đ", "d").replace("Đ", "D")
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower()
    s = _NOISE_TAGS.sub(" ", s)
    s = _PUNCT.sub(" ", s)
    return " ".join(s.split())


def apply_filters(videos: list[Video], f: Filters) -> tuple[list[Video], list[Rejection]]:
    kept: list[Video] = []
    rejected: list[Rejection] = []
    want_lang = (f.lang or "").strip().lower()
    max_dur = f.max_dur if f.max_dur is not None else (MAX_DUR if f.content_type == "music" else MAX_DUR_LONG)
    for v in videos:
        if not v.available:
            rejected.append(Rejection(v.id, "unavailable", "video riêng tư hoặc không khả dụng"))
            continue
        if v.age_limit >= 18:
            rejected.append(Rejection(v.id, "age_restricted", f"giới hạn tuổi {v.age_limit}+"))
            continue
        if v.duration is None or v.duration <= 0:
            rejected.append(Rejection(v.id, "no_duration", "không có thời lượng"))
            continue
        if v.duration < f.min_dur:
            rejected.append(Rejection(v.id, "too_short", f"quá ngắn ({v.duration:.0f}s < {f.min_dur:.0f}s)"))
            continue
        if v.duration > max_dur:
            rejected.append(Rejection(v.id, "too_long", f"quá dài (> {max_dur:.0f}s)"))
            continue
        if f.content_type == "music":
            low_title = v.title.lower()
            if any(h in low_title for h in NOT_MUSIC_HINTS):
                rejected.append(Rejection(v.id, "not_music", "không phải bài nhạc đơn lẻ"))
                continue
        if f.need_subs and not v.has_subs:
            rejected.append(Rejection(v.id, "no_subs", "không có phụ đề"))
            continue
        if f.min_views > 0 and (v.view_count or 0) < f.min_views:
            rejected.append(Rejection(v.id, "low_views", f"ít lượt xem (< {f.min_views})"))
            continue
        if f.min_like_ratio > 0:
            views = v.view_count or 0
            ratio = (v.like_count / views) if (views > 0 and v.like_count is not None) else 0.0
            if ratio < f.min_like_ratio:
                rejected.append(Rejection(v.id, "low_likes", "tỉ lệ thích thấp"))
                continue
        if want_lang and v.lang and not v.lang.lower().startswith(want_lang):
            rejected.append(Rejection(v.id, "wrong_lang", f"ngôn ngữ {v.lang} khác {want_lang}"))
            continue
        kept.append(v)
    return kept, rejected


def _near_title_dup(nt: str, prev_entries: list[tuple[str, int, frozenset[str]]], sim: float) -> bool:
    la = len(nt)
    if la == 0 or not prev_entries:
        return False
    chars_a = set(nt)
    long_a = la >= 16
    sm: difflib.SequenceMatcher | None = None
    for prev, lb, chars_b in prev_entries:
        if long_a and lb >= 16 and (nt in prev or prev in nt):
            return True
        # Cận trên chính xác: SequenceMatcher.ratio() <= 2*min(la,lb)/(la+lb)
        if 2 * (la if la < lb else lb) < sim * (la + lb):
            continue
        # Nếu hai tiêu đề hoàn toàn khác ký tự đáng kể thì không thể khớp; kiểm tra nhanh trước
        if not (chars_a & chars_b):
            continue
        if sm is None:
            sm = difflib.SequenceMatcher(None, "", nt)
        sm.set_seq1(prev)
        if sm.quick_ratio() >= sim and sm.ratio() >= sim:
            return True
    return False


def dedupe(videos: list[Video], seen_ids: set[str] | frozenset[str],
           seen_titles: set[str] | frozenset[str],
           sim: float = TITLE_SIM_DUP) -> tuple[list[Video], list[Rejection]]:
    """Loại trùng theo id, tiêu đề chuẩn hoá trùng và độ tương đồng gần; giữ bản nhiều view hơn."""
    ordered = sorted(videos, key=lambda v: (-(v.view_count or 0), v.id))
    kept: list[Video] = []
    rejected: list[Rejection] = []
    ids = set(seen_ids)
    norm_entries = [(t, len(t), frozenset(t)) for t in seen_titles if t]
    norm_set = set(seen_titles)

    for v in ordered:
        if v.id in ids:
            rejected.append(Rejection(v.id, "duplicate", "trùng video_id"))
            continue
        nt = normalize_title(v.title)
        if nt and nt in norm_set:
            rejected.append(Rejection(v.id, "duplicate", "trùng tiêu đề"))
            continue
        if _near_title_dup(nt, norm_entries, sim):
            rejected.append(Rejection(v.id, "duplicate", "tiêu đề gần trùng"))
            continue
        ids.add(v.id)
        if nt:
            norm_set.add(nt)
            norm_entries.append((nt, len(nt), frozenset(nt)))
        kept.append(v)
    return kept, rejected


def _duration_fit(dur: float, content_type: str) -> float:
    if content_type == "music":
        if 180.0 <= dur <= 300.0:
            return 1.0
        if dur < 180.0:
            return max(0.2, dur / 180.0)
        return max(0.1, 1.0 - (dur - 300.0) / 600.0)
    # Podcast / general: hợp cho video dài (120s..14400s), đỉnh 10p..2h
    if 600.0 <= dur <= 7200.0:
        return 1.0
    if 120.0 <= dur < 600.0:
        return 0.6 + 0.4 * (dur - 120.0) / 480.0
    if dur < 120.0:
        return max(0.2, 0.6 * dur / 120.0)
    if dur <= MAX_DUR_LONG:
        return max(0.5, 1.0 - 0.5 * (dur - 7200.0) / 7200.0)
    return max(0.1, 0.5 - (dur - MAX_DUR_LONG) / MAX_DUR_LONG)


def score(v: Video, keywords: list[str], content_type: str = "music") -> tuple[float, dict[str, float]]:
    """Điểm 0..100 (làm tròn 1 chữ số) và thành phần giải thích."""
    if content_type not in VALID_CONTENT_TYPES:
        raise ValueError(f"content_type phải thuộc {VALID_CONTENT_TYPES}")
    views = max(0, v.view_count or 0)
    # log10(10M) ~ 7 -> 1.0
    view_s = min(1.0, math.log10(views + 1) / 7.0) if views > 0 else 0.0
    if views > 0 and v.like_count is not None and v.like_count >= 0:
        like_r = min(1.0, max(0.0, v.like_count / views))
        like_s = min(1.0, like_r / 0.05)  # 5% like/view -> 1.0
    else:
        like_s = 0.5  # thiếu dữ liệu -> trung tính 0.5
    subs_s = 1.0 if v.has_subs else 0.0

    dur_s = _duration_fit(v.duration or 0.0, content_type)

    nt = normalize_title(v.title)
    kw_tokens = {w for k in keywords for w in normalize_title(k).split() if len(w) >= 2}
    if kw_tokens and nt:
        t_words = set(nt.split())
        rel_s = min(1.0, len(kw_tokens & t_words) / max(1, min(len(kw_tokens), 4)))
    else:
        rel_s = 0.5

    parts = {
        "views": round(view_s * 30.0, 2),
        "like_ratio": round(like_s * 15.0, 2),
        "has_subs": round(subs_s * 20.0, 2),
        "duration_fit": round(dur_s * 20.0, 2),
        "title_relevance": round(rel_s * 15.0, 2),
    }
    total = round(min(100.0, max(0.0, sum(parts.values()))), 1)
    return total, parts


_REASON_LABEL = {
    "unavailable": "không khả dụng",
    "age_restricted": "giới hạn tuổi",
    "no_duration": "thiếu thời lượng",
    "too_short": "quá ngắn",
    "too_long": "quá dài",
    "no_subs": "thiếu phụ đề",
    "low_views": "ít lượt xem",
    "low_likes": "ít lượt thích",
    "wrong_lang": "sai ngôn ngữ",
    "not_music": "không phải nhạc",
    "duplicate": "trùng lặp",
}


def rank(
    videos: list[Video],
    f: Filters,
    keywords: list[str],
    seen_ids: set[str] | frozenset[str] = frozenset(),
    seen_titles: set[str] | frozenset[str] = frozenset(),
) -> RankResult:
    filtered, rej1 = apply_filters(videos, f)
    norm_seen = {normalize_title(t) for t in seen_titles if normalize_title(t)}
    unique, rej2 = dedupe(filtered, seen_ids, norm_seen)
    rejected = rej1 + rej2

    scored = [(v, *score(v, keywords, content_type=f.content_type)) for v in unique]
    scored.sort(key=lambda item: (-item[1], item[0].id))
    kept = scored[:MAX_CANDIDATES]

    warnings: list[str] = []
    if not kept:
        if not videos:
            warnings.append("Không tìm thấy video nào cho truy vấn này.")
        else:
            counts: dict[str, int] = {}
            for r in rejected:
                counts[r.reason] = counts.get(r.reason, 0) + 1
            top_reason, top_n = max(counts.items(), key=lambda kv: kv[1])
            warnings.append(
                f"Tất cả {len(videos)} video đều bị loại (nhiều nhất: {top_n} video vì {_REASON_LABEL.get(top_reason, top_reason)})."
            )
    return RankResult(kept=kept, rejected=rejected, warnings=warnings)
