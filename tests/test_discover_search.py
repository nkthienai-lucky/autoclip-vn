"""Kiểm tra discover.models, discover.search và FakeSearcher."""

from __future__ import annotations

import pytest

from autoclip_vn.discover.search import SearchError, YtDlpSearcher, classify_error, video_from_info
from tests.discover_stubs import FakeSearcher, make_video


def test_video_from_info_normalizes_fields():
    info = {
        "id": "abc123",
        "title": "Sơn Tùng - Lạc Trôi",
        "webpage_url": "https://www.youtube.com/watch?v=abc123",
        "duration": 234.5,
        "view_count": 500000,
        "like_count": 25000,
        "uploader": "Sơn Tùng M-TP",
        "channel": "M-TP Official",
        "license": "Creative Commons Attribution license (reuse allowed)",
        "automatic_captions": {"vi-orig": [{"ext": "json3"}]},
        "language": "vi",
        "age_limit": 0,
        "availability": "public",
        "upload_date": "20240101",
    }
    v = video_from_info(info, query="lạc trôi")
    assert v.id == "abc123" and v.has_subs is True and "Creative Commons" in v.license
    assert v.duration == 234.5 and v.available is True and v.query == "lạc trôi"

    priv = video_from_info({"id": "p1", "title": "x", "availability": "private", "duration": None})
    assert priv.available is False and priv.duration is None
    deleted = video_from_info({"id": "d1", "title": "[Deleted video]"})
    assert deleted.available is False


def test_classify_error():
    assert classify_error(Exception("HTTP Error 429: Too Many Requests")) == "rate_limited"
    assert classify_error(Exception("Sign in to confirm you're not a bot")) == "rate_limited"
    assert classify_error(Exception("Private video")) == "unavailable"
    assert classify_error(OSError("network unreachable")) == "network"


def test_ytdlp_searcher_retries_then_raises_and_fakesearcher():
    sleeps: list[float] = []
    attempts = {"n": 0}

    def extract(opts, url):
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise Exception("HTTP Error 429: Too Many Requests")
        return {"entries": [
            None,
            {"id": "v1", "title": "Song 1", "duration": 180, "view_count": 1000, "subtitles": {"vi": [{}]}},
        ]}

    s = YtDlpSearcher(retries=2, sleep=sleeps.append, extract=extract)
    got = s.search("nhac tre", 5)
    assert len(got) == 1 and got[0].id == "v1" and sleeps == [1.0, 2.0]

    sleeps.clear()

    def always_429(opts, url):
        raise Exception("429 Too Many Requests")

    s2 = YtDlpSearcher(retries=2, sleep=sleeps.append, extract=always_429)
    with pytest.raises(SearchError) as ei:
        s2.search("q", 5)
    assert ei.value.kind == "rate_limited" and len(sleeps) == 2

    fake = FakeSearcher({"nhac": [make_video("a"), make_video("b")]})
    assert [v.id for v in fake.search("nhac", 1)] == ["a"]
    assert fake.calls == ["nhac"]
