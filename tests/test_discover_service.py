"""Kiểm tra discover.store và discover.service (SQLite tạm, FakeSearcher, không mạng)."""

from __future__ import annotations

import pytest

from autoclip_vn import config, settings
from autoclip_vn.discover import service, store
from autoclip_vn.discover.search import SearchError
from autoclip_vn.studio import db
from tests.discover_stubs import FakeSearcher, make_video


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path / "data")
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "data" / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    monkeypatch.setattr(config, "llm_config", lambda: config.LLMConfig("", "", ""))
    return tmp_path


def test_discover_filters_dedupes_ranks_and_tracks_seen(env):
    s = FakeSearcher({
        "nhac": [
            make_video("v1", title="Bài 1", view_count=500_000, like_count=25_000),
            make_video("v2", title="Bài 2", view_count=50_000, like_count=1_000),
            make_video("long", duration=3600.0),
            make_video("priv", available=False),
        ],
        "nhac live": [
            make_video("v1", title="Bài 1", view_count=500_000, like_count=25_000),
            make_video("v3", title="Bài 3", view_count=1_000_000, like_count=50_000),
        ],
    })
    sleeps: list[float] = []
    res = service.discover(topic="nhac", searcher=s, sleep=sleeps.append)
    assert res["status"] == "done" and len(sleeps) >= 1
    assert [c["video_id"] for c in res["candidates"]] == ["v3", "v1", "v2"]
    assert res["rejected_count"]["too_long"] == 1 and res["rejected_count"]["unavailable"] == 1
    assert db.list_jobs() == []  # không tự tạo job khi chưa duyệt

    # Tìm lại cùng chủ đề -> bỏ qua các id đã thấy
    res2 = service.discover(topic="nhac", searcher=s, sleep=sleeps.append)
    assert res2["candidates"] == []
    assert any("đã thấy ở lần tìm trước" in w for w in res2["warnings"])


def test_discover_empty_and_partial_and_all_errors(env):
    s_empty = FakeSearcher({"x": []})
    r_empty = service.discover(topic="x", searcher=s_empty, sleep=lambda _: None)
    assert r_empty["candidates"] == [] and r_empty["warnings"] and r_empty["status"] == "done"

    s_part = FakeSearcher({
        "y": SearchError("rate_limited", "429"),
        "y live": [make_video("ok1")],
    })
    r_part = service.discover(topic="y", searcher=s_part, sleep=lambda _: None)
    assert len(r_part["candidates"]) == 1 and r_part["errors"][0]["kind"] == "rate_limited"

    s_fail = FakeSearcher({}, urls={"https://www.youtube.com/playlist?list=PL1": SearchError("network", "down")})
    r_fail = service.discover(url="https://www.youtube.com/playlist?list=PL1", searcher=s_fail, sleep=lambda _: None)
    assert r_fail["status"] == "failed" and r_fail["candidates"] == [] and r_fail["warnings"]


def test_discover_url_expand_and_already_used_and_approve(env):
    db.create("chorus", "https://www.youtube.com/watch?v=used1", {})
    s = FakeSearcher({}, urls={
        "https://www.youtube.com/playlist?list=PL2": [
            make_video("used1", title="Bài đã dựng trước"),
            make_video("new1", title="Tình ca mùa đông"),
            make_video("new2", title="Ánh trăng đêm nay"),
            make_video("new3", title="Cơn mưa ngang qua"),
        ]
    })
    res = service.discover(url="https://www.youtube.com/playlist?list=PL2", searcher=s, max_items=10)
    by_vid = {c["video_id"]: c for c in res["candidates"]}
    assert by_vid["used1"]["already_used"] is True and by_vid["used1"]["status"] == "rejected"
    assert by_vid["new1"]["status"] == "pending"

    assert len(db.list_jobs(["queued"])) == 1  # chỉ có job cũ used1, không tự tạo job từ discovery
    did = res["id"]
    cids = [by_vid["new1"]["id"], by_vid["new2"]["id"]]
    app = service.approve(did, cids, "chorus", {"duration": 40})
    assert len(app["job_ids"]) == 2 and app["batch"] and app["skipped"] == []
    jobs = {j["id"]: j for j in db.list_jobs(["queued"])}
    assert len(jobs) == 3 and all(jobs[j]["kind"] == "chorus" and jobs[j]["batch"] == app["batch"] for j in app["job_ids"])

    # Duyệt lại hoặc id lạ/discovery khác -> skipped, không tạo job trùng
    app2 = service.approve(did, [cids[0], 999999], "chorus", {})
    assert app2["job_ids"] == [] and len(app2["skipped"]) == 2

    with pytest.raises(ValueError, match="hai nguồn"):
        service.approve(did, [by_vid["new3"]["id"]], "compare", {})
    with pytest.raises(ValueError):
        service.approve(did, [by_vid["new3"]["id"]], "chorus", {"nope": 1})

    assert service.reject(did, [by_vid["new3"]["id"]]) == 1
    assert store.get_discovery(did)["candidates"][-1]["status"] in ("rejected", "approved")
