"""Kiểm tra lọc, loại trùng và chấm điểm ứng viên D5."""

from __future__ import annotations

import pytest

from autoclip_vn.discover.rank import Filters, apply_filters, dedupe, normalize_title, rank, score
from tests.discover_stubs import make_video


def test_apply_filters_reasons():
    videos = [
        make_video("avail", available=False),
        make_video("age", age_limit=18),
        make_video("nodur", duration=None),
        make_video("short", duration=30.0),
        make_video("long", duration=3600.0),
        make_video("nosubs", has_subs=False),
        make_video("lang", lang="en"),
        make_video("album", title="Full Album Nhạc Trẻ 2025"),
        make_video("ok", duration=200.0, has_subs=True, lang="vi"),
    ]
    kept, rej = apply_filters(videos, Filters(need_subs=True, lang="vi"))
    assert [v.id for v in kept] == ["ok"]
    by_id = {r.video_id: r.reason for r in rej}
    assert by_id == {
        "avail": "unavailable",
        "age": "age_restricted",
        "nodur": "no_duration",
        "short": "too_short",
        "long": "too_long",
        "nosubs": "no_subs",
        "lang": "wrong_lang",
        "album": "not_music",
    }


def test_normalize_title_and_dedupe():
    a = normalize_title("Hoà Minzy - Không Thể Cùng Nhau Suốt Kiếp (Official MV)")
    b = normalize_title("Hoa Minzy | Khong the cung nhau suot kiep lyrics")
    assert a == b

    v1 = make_video("v1", title="Hoà Minzy - Không Thể Cùng Nhau Suốt Kiếp (Official MV)", view_count=500)
    v2 = make_video("v2", title="Hoa Minzy | Khong the cung nhau suot kiep lyrics", view_count=50_000)
    v3 = make_video("v3", title="Khong The Cung Nhau Suot Kiep (Live)", view_count=10_000)
    ha1 = make_video("h1", title="Hạ", view_count=1000)
    ha2 = make_video("h2", title="Hạ Trắng", view_count=2000)

    kept, rej = dedupe([v1, v2, v3, ha1, ha2], seen_ids=set(), seen_titles=set())
    ids = {v.id for v in kept}
    assert ids == {"v2", "h1", "h2"}
    assert all(r.reason == "duplicate" for r in rej) and len(rej) == 2

    kept2, rej2 = dedupe([v2], seen_ids={"v2"}, seen_titles=set())
    assert kept2 == [] and rej2[0].reason == "duplicate"


def test_score_monotonic_and_safe():
    v_low = make_video("a", view_count=100, has_subs=False)
    v_high = make_video("b", view_count=1_000_000, has_subs=True)
    s_lo, p_lo = score(v_low, ["bài hát"])
    s_hi, p_hi = score(v_high, ["bài hát"])
    assert 0.0 <= s_lo <= s_hi <= 100.0
    assert s_lo == pytest.approx(sum(p_lo.values()), abs=0.1)
    assert s_hi == pytest.approx(sum(p_hi.values()), abs=0.1)

    v_zero = make_video("z", view_count=0, like_count=None)
    v_none = make_video("n", view_count=None, like_count=None)
    assert score(v_zero, [])[0] >= 0.0 and score(v_none, [])[0] >= 0.0


def test_rank_empty_warns_and_deterministic_order():
    res_empty = rank([make_video("long", duration=3000.0)], Filters(), ["x"])
    assert res_empty.kept == [] and res_empty.warnings and "quá dài" in res_empty.warnings[0]

    a = make_video("b_id", title="Nhạc A", view_count=1000)
    b = make_video("a_id", title="Nhạc B", view_count=1000)
    r = rank([a, b], Filters(), ["nhạc"])
    assert [v.id for v, _, _ in r.kept] == ["a_id", "b_id"]


def test_content_type_podcast_and_general_filters_score_expand():
    from autoclip_vn.config import LLMConfig
    from autoclip_vn.discover.expand import expand_keywords

    # Default music behavior unchanged
    assert Filters().content_type == "music"
    assert Filters().max_dur == 900.0
    assert Filters(content_type="podcast").max_dur == 14400.0
    assert Filters(content_type="general").max_dur == 14400.0

    v_pod = make_video("pod1", title="Full Album Podcast Tập 1 - 1 hour talkshow", duration=3600.0, view_count=200_000)
    v_too_long = make_video("pod_long", title="Siêu dài", duration=15000.0)

    # Music filters reject v_pod (too_long + not_music); podcast/general keep it
    kept_m, rej_m = apply_filters([v_pod], Filters())
    assert kept_m == [] and rej_m[0].reason == "too_long"

    kept_p, rej_p = apply_filters([v_pod, v_too_long], Filters(content_type="podcast"))
    assert [v.id for v in kept_p] == ["pod1"]
    assert rej_p[0].reason == "too_long"

    kept_g, _ = apply_filters([v_pod], Filters(content_type="general"))
    assert [v.id for v in kept_g] == ["pod1"]

    # duration_fit rewards long-form podcasts (3600s) instead of crushing to 0.1
    _, parts_music = score(v_pod, ["podcast"], content_type="music")
    _, parts_pod = score(v_pod, ["podcast"], content_type="podcast")
    assert parts_pod["duration_fit"] > parts_music["duration_fit"]
    assert parts_pod["duration_fit"] == 20.0

    # expand_keywords with podcast/general does not append music suffixes
    for ct in ("podcast", "general"):
        kws, src = expand_keywords("Kinh doanh AI", LLMConfig("", "", ""), content_type=ct)
        assert src == "offline"
        joined = " ".join(kws).lower()
        for bad_suf in ("cover", "acoustic", "lyrics", "official audio", "remix"):
            assert bad_suf not in joined


def test_discover_service_podcast_and_openai_usage_hook(tmp_path, monkeypatch):
    import httpx

    from autoclip_vn import ai_usage, config, settings
    from autoclip_vn.discover import service
    from autoclip_vn.discover.expand import openai_chat
    from autoclip_vn.studio import db
    from tests.discover_stubs import FakeSearcher

    monkeypatch.setattr(settings, "DATA", tmp_path / "data")
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "data" / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    monkeypatch.setattr(config, "llm_config", lambda: config.LLMConfig("", "", ""))

    s = FakeSearcher({
        "startup viet": [
            make_video("ep1", title="Tập 10 - Startup Việt Reaction 1 hour", duration=5400.0, view_count=100_000),
        ],
    })
    res = service.discover(topic="startup viet", searcher=s, sleep=lambda _: None, content_type="podcast")
    assert res["status"] == "done"
    assert [c["video_id"] for c in res["candidates"]] == ["ep1"]

    tr = httpx.MockTransport(lambda req: httpx.Response(200, json={
        "choices": [{"message": {"content": '{"keywords": ["startup vietnam", "khoi nghiep"]}'}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8},
    }))
    fn = openai_chat(config.LLMConfig("https://api.openai.com/v1", "sk-test-usage", "gpt-4o-mini"), transport=tr)
    out = fn([{"role": "user", "content": "hi"}])
    assert "startup vietnam" in out
    summary = ai_usage.summarize_usage(days=1)
    assert summary["calls"] >= 1 and summary["total_tokens"] == 20
