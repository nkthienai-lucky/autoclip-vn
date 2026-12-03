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
