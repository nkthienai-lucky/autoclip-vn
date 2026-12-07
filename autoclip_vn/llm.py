"""Viết chữ cho video qua endpoint OpenAI-compatible:
thẻ hook 2 vế, tiêu đề từng phần, caption + hashtag. Có fallback khi không gọi được LLM.
"""

from __future__ import annotations

import json
import re
import time

import httpx
from pydantic import BaseModel, Field, ValidationError

from . import ai_usage
from .config import LLMConfig
from .webhooks.security import redact_all

SYSTEM = """Bạn là biên tập viên một kênh TikTok âm nhạc - showbiz Việt Nam.
Mỗi video là 1-2 đoạn hay nhất của một bài hát, mở đầu bằng một THẺ HOOK chữ in hoa hiện 5 giây.

Thẻ hook gồm 2 vế:
- "dark": câu nhận định ngắn, gây tò mò, kết thúc bằng dấu hai chấm. 5-10 từ.
- "highlight": giải thích/bình luận tiếp theo, 12-24 từ, giọng dân mạng Việt tự nhiên ("peak", "cuốn", "lụy", "nghe là dính"...).
Ví dụ thật của thể loại này:
  dark: "Bảo sao là bài nhiều view thứ 2 VPOP:"
  highlight: "intro lẫn outro đều peak thế này, hiểu liền vì sao nam nghệ sĩ này sở hữu fandom đông thứ 2 Việt Nam"
  dark: "Sinh ra để làm nhạc phim, nhưng phải chờ 16 năm mới gặp đúng phim:"
  highlight: "ủ lâu cỡ này bảo sao bài hát này khiến khán giả nghe xong lại lụy"
  dark: "Bảo sao bản hit của Phương Thanh là nhạc ngoại lời Việt vẫn được chọn vào game:"
  highlight: "ghép vào bối cảnh GTA VI nghe còn hợp hơn cả bản gốc"
  dark: "Từ nữ sinh ngoại thương rẽ ngang ca hát, từng sở hữu màn audition 19 triệu view:"
  highlight: "sau 3 năm âm nhạc của cô nàng thay đổi ra sao?"
Vế "highlight" KHÔNG được lặp lại chủ ngữ hay cụm từ đã có ở vế "dark" (nối tiếp ý, không nhắc lại).
Thẻ hook phải nói về NGHỆ SĨ / BÀI HÁT cụ thể (tên, câu hát đặc trưng, phong cách), tránh câu sáo rỗng
kiểu "đoạn điệp khúc khiến cả bài bùng cháy". Có thể nhắc đúng một câu hát nổi bật trong đoạn.

Caption bài đăng: một câu ngắn kiểu "Bảo sao là bài hát nhiều view thứ 2 của VPop", "Đoạn violin 16 năm
trước mà peak quá", "Ông nào gan thế 🤣", "Luỵ mấy hit này của Erik", "Bản OST đang viral lúc này".

Tiêu đề mỗi phần (lower-third):
- "title": tên bài hát (IN HOA được), có thể kèm bối cảnh ngắn.
- "subtitle": "Nghệ sĩ - TÊN PHẦN" hoặc "Nghệ sĩ | nguồn", ví dụ "J97 - OUTRO", "Nguyễn Hải Phong | Độc Đạo OST".
  Tên phần dùng INTRO / ĐIỆP KHÚC / BRIDGE / OUTRO / HIGH NOTE tuỳ vị trí đoạn trong bài.

QUAN TRỌNG: không bịa số liệu, giải thưởng hay sự kiện. Chỉ dùng thông tin có trong tiêu đề video
hoặc là hiểu biết phổ biến chắc chắn; nếu không chắc thì bình luận về cảm xúc / giai điệu.
Chỉ trả về JSON hợp lệ."""

USER_TMPL = """Tiêu đề video gốc: {title}
Kênh gốc: {uploader}
Các đoạn đã chọn (theo thứ tự trong video):
{segments}

Trả JSON đúng dạng:
{{"song": "...", "artist": "...",
  "card_dark": "...:", "card_highlight": "...",
  "segments": [{{"title": "...", "subtitle": "..."}}],
  "caption": "...", "hashtags": ["#...", "..."]}}
- segments: đúng {n} phần tử, theo thứ tự trên.
- caption: 1 câu hook ngắn cho bài đăng (<= 90 ký tự), không hashtag.
- hashtags: 3-5 hashtag không dấu, viết liền (tên nghệ sĩ, tên bài, ...)."""


class SegmentText(BaseModel):
    title: str
    subtitle: str = ""


class VideoCopy(BaseModel):
    song: str = ""
    artist: str = ""
    card_dark: str
    card_highlight: str
    segments: list[SegmentText] = Field(min_length=1)
    caption: str = ""
    hashtags: list[str] = []
    source: str = "llm"


def _extract_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("Không tìm thấy JSON trong phản hồi")
    return json.loads(m.group(0))


_JUNK = re.compile(r"\b(official|mv|m/v|music video|lyrics?|video|audio|live|4k|hd|visualizer)\b", re.I)


def parse_title(title: str, uploader: str = "") -> tuple[str, str]:
    """Đoán (tên bài, nghệ sĩ) từ tiêu đề kiểu 'NGHỆ SĨ | TÊN BÀI ft. X | Official MV'."""
    parts = [p.strip() for p in re.split(r"\s[|｜]\s|\s[-–—]\s", title) if p.strip()]
    parts = [p for p in parts if _JUNK.sub("", p).strip(" ()[]")]
    clean = [re.sub(r"\s*(ft\.?|feat\.?).*$", "", _JUNK.sub("", p), flags=re.I).strip(" ()[]") for p in parts]
    clean = [c for c in clean if c]
    if len(clean) >= 2:
        return clean[1], clean[0]
    return (clean[0] if clean else title), uploader


def fallback_copy(title: str, uploader: str, labels: list[str]) -> VideoCopy:
    song, artist = parse_title(title, uploader)
    return VideoCopy(
        song=song, artist=artist,
        card_dark=f"{song} nghe lại vẫn cuốn:",
        card_highlight="đoạn này vừa vào là nổi da gà, bảo sao bài hát được nghe đi nghe lại mãi không chán",
        segments=[SegmentText(title=song.upper(), subtitle=f"{artist} - {lb}" if artist else lb) for lb in labels],
        caption=f"{song} nghe lại vẫn cuốn",
        hashtags=[f"#{re.sub(r'[^A-Za-z0-9]', '', _ascii(artist)).lower()}",
                  f"#{re.sub(r'[^A-Za-z0-9]', '', _ascii(song)).lower()}", "#vpop"],
        source="fallback",
    )


def _ascii(s: str) -> str:
    import unicodedata

    s = s.replace("đ", "d").replace("Đ", "D")
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def repeats(dark: str, highlight: str, n: int = 3) -> bool:
    """Vế sau có lặp lại cụm >= n từ liên tiếp của vế đầu không."""
    norm = lambda x: re.sub(r"[^\w\s]", " ", x.lower()).split()
    a, b = norm(dark), norm(highlight)
    grams = {tuple(a[i:i + n]) for i in range(len(a) - n + 1)}
    return any(tuple(b[i:i + n]) in grams for i in range(len(b) - n + 1))


def write_copy(cfg: LLMConfig, title: str, uploader: str, segments: list[dict], timeout: float = 90.0) -> VideoCopy:
    """segments: [{"label": "ĐIỆP KHÚC", "position": "phút 1:12/4:23", "lyrics": "..."}]"""
    labels = [s["label"] for s in segments]
    if not cfg.enabled:
        return fallback_copy(title, uploader, labels)
    seg_txt = "\n".join(
        f"{i + 1}. vị trí {s['position']} (gợi ý tên phần: {s['label']}); lời: {s['lyrics'][:300] or '(không có)'}"
        for i, s in enumerate(segments)
    )
    payload = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER_TMPL.format(title=title, uploader=uploader or "?", segments=seg_txt,
                                                          n=len(segments))},
        ],
        "temperature": 0.8,
    }
    headers = {"Authorization": f"Bearer {cfg.api_key}"}
    last: Exception | None = None
    for attempt in range(3):
        t0 = time.monotonic()
        pt = 0
        ct = 0
        try:
            r = httpx.post(f"{cfg.base_url}/chat/completions", json=payload, headers=headers, timeout=timeout)
            r.raise_for_status()
            data = r.json()
            if not isinstance(data, dict):
                raise ValueError("Phản hồi LLM không phải JSON object")
            usage = data.get("usage")
            if isinstance(usage, dict):
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                tot = int(usage.get("total_tokens") or 0)
                if pt == 0 and ct == 0 and tot > 0:
                    pt = tot
            content = data["choices"][0]["message"]["content"]
            res = VideoCopy.model_validate(_extract_json(content))
            ai_usage.record_usage(
                "llm_copy",
                base_url=cfg.base_url,
                model=cfg.model,
                prompt_tokens=pt,
                completion_tokens=ct,
                latency_ms=int((time.monotonic() - t0) * 1000),
                ok=True,
            )
            if repeats(res.card_dark, res.card_highlight) and attempt == 0:
                payload["messages"] += [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": "card_highlight đang lặp lại cụm từ của card_dark. Viết lại toàn bộ "
                                                "JSON, vế sau nối tiếp ý chứ không nhắc lại chủ ngữ/cụm từ."},
                ]
                continue
            if len(res.segments) < len(segments):
                fb = fallback_copy(title, uploader, labels)
                res.segments += fb.segments[len(res.segments):]
            res.segments = res.segments[: len(segments)]
            return res
        except (httpx.HTTPError, KeyError, TypeError, ValueError, ValidationError) as e:
            last = e
            ai_usage.record_usage(
                "llm_copy",
                base_url=cfg.base_url,
                model=cfg.model,
                prompt_tokens=pt,
                completion_tokens=ct,
                latency_ms=int((time.monotonic() - t0) * 1000),
                ok=False,
                error=f"{type(e).__name__}: {e}",
            )
    res = fallback_copy(title, uploader, labels)
    extra = [cfg.api_key] if cfg.api_key else ()
    err_msg = redact_all(str(last), extra=extra)[:120]
    res.source = f"fallback ({type(last).__name__}: {err_msg})"
    return res
