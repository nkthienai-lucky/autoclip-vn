"""Tìm kiếm và trích xuất metadata từ YouTube qua yt-dlp (chỉ metadata, không tải video)."""

from __future__ import annotations

import time
from typing import Callable, Literal, Protocol

from .models import Video

ErrorKind = Literal["rate_limited", "network", "unavailable", "unknown"]
_BAD_AVAIL = {"private", "premium_only", "subscriber_only", "needs_auth"}


class SearchError(Exception):
    def __init__(self, kind: ErrorKind, message: str) -> None:
        super().__init__(message)
        self.kind: ErrorKind = kind


class Searcher(Protocol):
    def search(self, query: str, limit: int) -> list[Video]: ...
    def expand_url(self, url: str, limit: int) -> list[Video]: ...


def classify_error(e: Exception) -> ErrorKind:
    s = f"{type(e).__name__}: {e}".lower()
    if any(k in s for k in ("429", "too many requests", "not a bot", "rate limit")):
        return "rate_limited"
    if any(k in s for k in ("private video", "video unavailable", "age", "removed", "copyright", "deleted")):
        return "unavailable"
    if isinstance(e, (OSError, TimeoutError)) or any(
        k in s for k in ("timeout", "timed out", "connection", "network", "dns", "urlerror", "temporary failure")
    ):
        return "network"
    return "unknown"


def _has_subs(info: dict) -> bool:
    manual = info.get("subtitles") or {}
    if isinstance(manual, dict) and any(manual.values()):
        return True
    auto = info.get("automatic_captions") or {}
    if isinstance(auto, dict):
        return any(k.lower().startswith("vi") and v for k, v in auto.items())
    return False


def _int_or_none(v) -> int | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _float_or_none(v) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        val = float(v)
        return val if val >= 0 else None
    except (TypeError, ValueError):
        return None


def video_from_info(info: dict, query: str = "") -> Video:
    vid = str(info.get("id") or "").strip()
    title = str(info.get("title") or "").strip()
    url = str(info.get("webpage_url") or info.get("url") or "").strip()
    if url and not url.startswith("http") and vid:
        url = f"https://www.youtube.com/watch?v={vid}"
    elif not url and vid:
        url = f"https://www.youtube.com/watch?v={vid}"
    avail = str(info.get("availability") or "").strip().lower()
    available = avail not in _BAD_AVAIL and title not in ("[Private video]", "[Deleted video]")
    age_limit = _int_or_none(info.get("age_limit")) or 0
    return Video(
        id=vid,
        title=title,
        url=url,
        duration=_float_or_none(info.get("duration")),
        view_count=_int_or_none(info.get("view_count")),
        like_count=_int_or_none(info.get("like_count")),
        uploader=str(info.get("uploader") or "").strip(),
        channel=str(info.get("channel") or info.get("uploader") or "").strip(),
        license=str(info.get("license") or "").strip(),
        has_subs=_has_subs(info),
        lang=str(info.get("language") or "").strip().lower(),
        age_limit=age_limit,
        available=available,
        upload_date=str(info.get("upload_date") or "").strip(),
        query=query,
    )


def _default_extract(opts: dict, url: str) -> dict:
    import yt_dlp

    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False)


class YtDlpSearcher:
    def __init__(
        self,
        timeout: float = 60.0,
        retries: int = 2,
        sleep: Callable[[float], None] = time.sleep,
        extract: Callable[[dict, str], dict] | None = None,
    ) -> None:
        self.timeout = timeout
        self.retries = retries
        self.sleep = sleep
        self._extract = extract or _default_extract

    def _call(self, opts: dict, url: str) -> dict:
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                return self._extract(opts, url) or {}
            except Exception as e:  # noqa: BLE001
                last_err = e
                kind = classify_error(e)
                if kind == "unavailable" or attempt >= self.retries:
                    raise SearchError(kind, f"{type(e).__name__}: {str(e)[:200]}") from e
                self.sleep(float(2 ** attempt))
        assert last_err is not None
        raise SearchError(classify_error(last_err), str(last_err)[:200])

    def _flat_opts(self, limit: int) -> dict:
        return {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "extract_flat": "in_playlist",
            "playlistend": limit,
            "socket_timeout": self.timeout,
            "ignoreerrors": True,
        }

    def _detail_opts(self) -> dict:
        return {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "process": False,
            "socket_timeout": self.timeout,
            "ignoreerrors": False,
        }

    def _enrich_entries(self, entries: list, limit: int, query: str) -> list[Video]:
        out: list[Video] = []
        enriched = 0
        for raw in entries:
            if not isinstance(raw, dict):
                continue
            info = dict(raw)
            vid = str(info.get("id") or "").strip()
            missing_meta = info.get("view_count") is None and "subtitles" not in info and "automatic_captions" not in info
            if missing_meta and vid and enriched < limit:
                enriched += 1
                url = str(info.get("webpage_url") or info.get("url") or f"https://www.youtube.com/watch?v={vid}")
                if not url.startswith("http"):
                    url = f"https://www.youtube.com/watch?v={vid}"
                try:
                    full = self._call(self._detail_opts(), url)
                    if isinstance(full, dict) and full.get("id"):
                        info = {**info, **full}
                except SearchError:
                    pass
            v = video_from_info(info, query=query)
            if v.id and v.title:
                out.append(v)
            if len(out) >= limit:
                break
        return out

    def search(self, query: str, limit: int) -> list[Video]:
        lim = max(1, min(30, int(limit)))
        res = self._call(self._flat_opts(lim), f"ytsearch{lim}:{query}")
        return self._enrich_entries(res.get("entries") or [], lim, query=query)

    def expand_url(self, url: str, limit: int) -> list[Video]:
        lim = max(1, min(200, int(limit)))
        res = self._call(self._flat_opts(lim), url)
        entries = res.get("entries")
        if entries is None and res.get("id"):
            entries = [res]
        return self._enrich_entries(entries or [], lim, query="")
