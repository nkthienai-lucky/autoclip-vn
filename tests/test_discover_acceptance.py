"""Nghiệm thu D5: kịch bản 40 video giả lập đầy đủ + hiệu năng rank() 500 video trên CPU."""

from __future__ import annotations

import time

import pytest

from autoclip_vn import config, settings
from autoclip_vn.discover import rank, service
from autoclip_vn.discover.search import SearchError
from autoclip_vn.studio import db
from tests.discover_stubs import FakeSearcher, make_video


@pytest.fixture()
def d5_env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path / "data")
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "data" / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    monkeypatch.setattr(config, "llm_config", lambda: config.LLMConfig("", "", ""))
    return tmp_path


_A = [
    "Hoàng hôn", "Bình minh", "Mưa phùn", "Nắng hạ", "Sương mai", "Biển rộng", "Mây trắng",
    "Đêm trường", "Cánh chim", "Sông quê", "Hương tràm", "Phố cổ", "Vườn hoa", "Bến đò",
    "Ngọn nến", "Dòng thư", "Lá vàng", "Khúc nhạc", "Giấc mộng", "Tiếng đàn", "Tháng tư",
    "Mùa xuân", "Cầu vồng", "Chiều tà", "Ánh đèn",
]
_B = [
    "tình yêu", "nỗi nhớ", "kỷ niệm", "xa xăm", "lặng lẽ", "bâng khuâng", "dịu dàng",
    "mênh mông", "vô tận", "thầm kín", "ngọt ngào", "đậm sâu", "rực rỡ", "trong veo",
    "êm đềm", "mơ màng", "phiêu bồng", "thiết tha", "hạnh phúc", "cô đơn", "hy vọng",
]


def _song_title(i: int, prefix: str = "") -> str:
    return f"{prefix}{_A[i % len(_A)]} {_B[(i // len(_A)) % len(_B)]} số {i * 73 + 11:04d}xyz{i}"


def test_discover_40_video_acceptance_scenario(d5_env):
    db.create("chorus", "https://www.youtube.com/watch?v=used99", {})

    q1_videos = [
        make_video(f"keep_{i}", title=_song_title(i), view_count=100_000 * (i + 1), like_count=5_000 * (i + 1))
        for i in range(12)
    ] + [
        make_video("dup_seen", title=_song_title(0)),  # trùng tiêu đề
        make_video("short_1", title="Đoạn ngắn", duration=25.0),
        make_video("long_1", title="Video dài 1 tiếng", duration=3600.0),
        make_video("nonmusic_1", title="Reaction tập mới", duration=200.0),
        make_video("album_1", title="Best Songs Full Album", duration=300.0),
        make_video("unavail_1", title="Riêng tư", available=False),
        make_video("lowv_1", title="Ít view", view_count=200, like_count=10),
        make_video("used99", title="Bài đã tạo trước đó"),
    ]
    q2_videos = [
        make_video(f"keep_{i}", title=_song_title(i), view_count=100_000 * (i + 1), like_count=5_000 * (i + 1))
        for i in range(5)  # trùng ID với q1
    ] + [
        make_video(f"extra_{j}", title=_song_title(200 + j, prefix="Acoustic "), view_count=80_000 + j * 10_000, like_count=4_000 + j * 500)
        for j in range(15)
    ]
    assert len(q1_videos) + len(q2_videos) == 40

    s = FakeSearcher({
        "ballad việt": q1_videos,
        "ballad việt official audio": SearchError("rate_limited", "429"),
        "ballad việt live": q2_videos,
    })
    flt = rank.Filters(min_dur=60.0, max_dur=900.0, min_views=1_000)
    res = service.discover(topic="ballad việt", searcher=s, filters=flt, per_query=30, sleep=lambda _: None)

    assert res["status"] == "done"
    assert len(res["errors"]) == 1 and res["errors"][0]["kind"] == "rate_limited"
    # 12 + 15 = 27 bài hợp lệ + used99 (giữ nhưng already_used) = 28
    assert len(res["candidates"]) == 28
    used_rows = [c for c in res["candidates"] if c["video_id"] == "used99"]
    assert len(used_rows) == 1 and used_rows[0]["already_used"] is True and used_rows[0]["status"] == "rejected"
    assert len(db.list_jobs(["queued"])) == 1  # chỉ có job seed used99

    picks = [c["id"] for c in res["candidates"] if not c["already_used"]][:3]
    app = service.approve(res["id"], picks, "chorus", {"duration": 45})
    assert len(app["job_ids"]) == 3
    assert len(db.list_jobs(["queued"])) == 4

    # Tìm lại cùng chủ đề -> các video đã thấy bị loại hoàn toàn
    res2 = service.discover(topic="ballad việt", searcher=s, filters=flt, per_query=30, sleep=lambda _: None)
    assert res2["candidates"] == []


@pytest.mark.no_cover  # đo thời gian: tắt coverage tracing của pytest-cov (làm chậm ~2x) cho riêng bài này
def test_rank_500_videos_cpu_under_1s():
    videos = [
        make_video(
            f"vid_{i}",
            title=_song_title(i),
            duration=150.0 + (i % 200),
            view_count=5_000 + i * 1_000,
            like_count=200 + i * 40,
            has_subs=(i % 2 == 0),
        )
        for i in range(500)
    ]
    t0 = time.perf_counter()
    out = rank.rank(videos, rank.Filters(min_dur=60.0, max_dur=900.0), ["hoàng hôn", "tình yêu"])
    elapsed = time.perf_counter() - t0
    assert len(out.kept) == rank.MAX_CANDIDATES
    assert elapsed < 1.0, f"rank(500) mất {elapsed:.3f}s (> 1.0s)"
