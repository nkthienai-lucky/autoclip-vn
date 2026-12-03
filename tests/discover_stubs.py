"""Stub cho bộ kiểm thử tìm nguồn D5 (không cần mạng)."""

from __future__ import annotations

from autoclip_vn.discover.models import Video


def make_video(id: str, **kw) -> Video:
    defaults = dict(
        id=id,
        title=f"Bài hát {id}",
        url=f"https://www.youtube.com/watch?v={id}",
        duration=200.0,
        view_count=100_000,
        like_count=5_000,
        uploader="Nghệ sĩ",
        channel="Kênh Âm Nhạc",
        license="Standard YouTube License",
        has_subs=True,
        lang="vi",
        age_limit=0,
        available=True,
        upload_date="20250101",
        query="",
    )
    defaults.update(kw)
    return Video(**defaults)


class FakeSearcher:
    def __init__(self, results: dict[str, list[Video] | Exception], urls: dict[str, list[Video]] | None = None):
        self.results = results
        self.urls = urls or {}
        self.calls: list[str] = []

    def search(self, query: str, limit: int) -> list[Video]:
        self.calls.append(query)
        val = self.results.get(query, [])
        if isinstance(val, Exception):
            raise val
        return list(val)[:limit]

    def expand_url(self, url: str, limit: int) -> list[Video]:
        self.calls.append(url)
        val = self.urls.get(url, [])
        if isinstance(val, Exception):
            raise val
        return list(val)[:limit]
