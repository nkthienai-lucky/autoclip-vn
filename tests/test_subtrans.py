"""Kiểm tra dịch phụ đề LLM giữ nguyên thời gian, font CJK/RTL/Thai, SRT sidecar, cache Store."""

from __future__ import annotations

import json
import subprocess

import pytest

from autoclip_vn import aspects, subtitles, subtrans
from autoclip_vn.config import LLMConfig
from autoclip_vn.models import Brand, Clip, Crop, EditPlan, LyricLine, Segment, Window
from autoclip_vn.store import Store

CFG = LLMConfig(base_url="https://llm.example/v1", api_key="sk-test", model="gpt-4o-mini")


def _lines(n: int = 12) -> list[LyricLine]:
    return [LyricLine(text=f"Câu hát số {i}", start=round(6.0 + i * 2.0, 2), end=round(7.5 + i * 2.0, 2))
            for i in range(n)]


def _plan(lines=None, **kw) -> EditPlan:
    return EditPlan(
        source_path="/x.mp4",
        segments=[Segment(id="s1", window=Window(start=0.0, end=40.0, score=1), title="Bài", start=0.0,
                          clips=[Clip(id="c1", src_in=0.0, src_out=40.0, start=0.0, crop=Crop(mode="center"))])],
        brand=Brand(name="Kênh"),
        lines=lines if lines is not None else _lines(4),
        **kw,
    )


def _resp(payload: dict, tokens: int = 100) -> dict:
    return {"choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}],
            "usage": {"total_tokens": tokens}}


def test_translation_preserves_timing_and_count():
    lines = _lines(12)

    def post(url, headers, body, timeout):
        req = json.loads(body["messages"][1]["content"].split("\nChú ý:")[0])
        return _resp({"lines": [{"i": it["i"], "t": f"EN:{it['t']}"} for it in req["lines"]]})

    res = subtrans.translate_lines(lines, "vi", "en", CFG, post=post)
    assert res.mode == "batch" and res.lines is not None and len(res.lines) == 12
    for src, dst in zip(lines, res.lines):
        assert (dst.start, dst.end) == (src.start, src.end)
        assert dst.text == f"EN:{src.text}"


def test_llm_drops_line_retries_then_ok():
    lines = _lines(6)
    calls = {"n": 0}

    def post(url, headers, body, timeout):
        calls["n"] += 1
        items = [{"i": i, "t": f"T{i}"} for i in range(6) if not (calls["n"] == 1 and i == 5)]
        return _resp({"lines": items})

    res = subtrans.translate_lines(lines, "vi", "en", CFG, post=post)
    assert calls["n"] == 2 and res.mode == "batch"
    assert [l.text for l in res.lines] == [f"T{i}" for i in range(6)]


def test_llm_extra_and_reordered_lines():
    lines = _lines(4)

    def post(url, headers, body, timeout):
        items = [{"i": 99, "t": "Rác"}, {"i": 3, "t": "L3"}, {"i": 1, "t": "L1"},
                 {"i": 2, "t": "L2"}, {"i": 0, "t": "L0"}]
        return _resp({"lines": items})

    res = subtrans.translate_lines(lines, "vi", "en", CFG, post=post)
    assert [l.text for l in res.lines] == ["L0", "L1", "L2", "L3"]


def test_llm_keeps_failing_per_line_then_partial():
    lines = _lines(4)

    def post(url, headers, body, timeout):
        req = json.loads(body["messages"][1]["content"].split("\nChú ý:")[0])["lines"]
        if len(req) > 1:
            return _resp({"lines": [{"i": req[0]["i"], "t": "D0"}]})  # thiếu các dòng khác
        idx = req[0]["i"]
        if idx == 2:
            raise RuntimeError("dòng 2 lỗi")
        return _resp({"lines": [{"i": idx, "t": f"Line {idx}"}]})

    res = subtrans.translate_lines(lines, "vi", "en", CFG, post=post)
    assert res.mode == "partial" and res.lines is not None
    assert res.lines[2].text == lines[2].text
    assert res.lines[1].text == "Line 1" and res.lines[3].text == "Line 3"
    assert any("2" in w for w in res.warnings)


def test_llm_garbage_json_skips_track():
    lines = _lines(4)

    def post(url, headers, body, timeout):
        return {"choices": [{"message": {"content": "xin lỗi tôi không hiểu"}}]}

    res = subtrans.translate_lines(lines, "vi", "en", CFG, post=post)
    assert res.lines is None and res.mode == "skipped" and res.warnings


def test_llm_disabled_skips_all():
    res = subtrans.translate_lines(_lines(3), "vi", "en", LLMConfig("", "", ""))
    assert res.lines is None and res.mode == "skipped"
    assert any("LLM" in w for w in res.warnings)


def test_empty_source_line_stays_empty():
    lines = [LyricLine(text="Một", start=1.0, end=2.0),
             LyricLine(text="   ", start=2.0, end=3.0),
             LyricLine(text="Ba", start=3.0, end=4.0)]

    def post(url, headers, body, timeout):
        req = json.loads(body["messages"][1]["content"].split("\nChú ý:")[0])["lines"]
        assert [x["i"] for x in req] == [0, 2]
        return _resp({"lines": [{"i": 0, "t": "One"}, {"i": 2, "t": "Three"}]})

    res = subtrans.translate_lines(lines, "vi", "en", CFG, post=post)
    assert [l.text for l in res.lines] == ["One", "", "Three"]


def test_parse_langs():
    assert subtrans.parse_langs("") == []
    assert subtrans.parse_langs("en, ja, EN , ko") == ["en", "ja", "ko"]
    with pytest.raises(ValueError, match="không hỗ trợ"):
        subtrans.parse_langs("en,xx")
    with pytest.raises(ValueError, match="Tối đa"):
        subtrans.parse_langs("en,ja,ko,zh,th")


def test_font_for_cjk_rtl_thai(monkeypatch):
    subtitles._fc_families.cache_clear()
    monkeypatch.setattr(subtitles, "_fc_families",
                        lambda: frozenset({"Noto Sans CJK JP", "Noto Naskh Arabic", "Noto Sans Thai"}))
    ja = subtitles.font_for("ja")
    ar = subtitles.font_for("ar")
    th = subtitles.font_for("th")
    assert ja.available and "CJK" in ja.name and not ja.rtl
    assert ar.available and ar.rtl and "Arabic" in ar.name
    assert th.available and "Thai" in th.name

    monkeypatch.setattr(subtitles, "_fc_families", lambda: frozenset())
    miss = subtitles.font_for("ja")
    assert not miss.available and miss.name == "DejaVu Sans"
    miss_ar = subtitles.font_for("ar")
    assert not miss_ar.available and miss_ar.rtl


def test_build_ass_track_uses_translated_text_same_timing():
    lines = _lines(3)
    en_lines = [LyricLine(text=f"English {i}", start=l.start, end=l.end) for i, l in enumerate(lines)]
    plan = _plan(lines=lines, tracks={"en": en_lines})
    ass_vi = subtitles.build_ass(plan)
    ass_en = subtitles.build_ass(plan, "en")
    ev_vi = [e for e in ass_vi.events if e.style == "Lyric"]
    ev_en = [e for e in ass_en.events if e.style == "Lyric"]
    assert len(ev_vi) == len(ev_en) == 3
    for a, b in zip(ev_vi, ev_en):
        assert (a.start, a.end) == (b.start, b.end)
    assert "English 0" in ev_en[0].text


def test_ass_rtl_not_reversed():
    ar_text = "مرحبا بالعالم"
    plan = _plan(lines=[LyricLine(text="Xin chào", start=6.0, end=8.0)],
                 tracks={"ar": [LyricLine(text=ar_text, start=6.0, end=8.0)]})
    ass = subtitles.build_ass(plan, "ar")
    ev = [e for e in ass.events if e.style == "Lyric"][0]
    assert ar_text in ev.text and r"\an5" in ev.text


def test_burn_lang_missing_track_falls_back_to_source():
    plan = _plan(lines=[LyricLine(text="Lời gốc", start=6.0, end=8.0)])
    warns: list[str] = []
    ass = subtitles.build_ass(plan, lang="ja", warnings=warns)
    assert warns and any("ja" in w for w in warns)
    assert any("Lời gốc" in e.text for e in ass.events if e.style == "Lyric")


def test_srt_sidecars_written(tmp_path):
    plan = _plan(
        lines=[LyricLine(text="Xin chào", start=1.234, end=3.5)],
        tracks={"en": [LyricLine(text="Hello", start=1.234, end=3.5)]},
        burn_lang="en",
    )
    tracks = subtrans.write_sidecars(plan, tmp_path)
    vi_srt = (tmp_path / "subs.vi.srt").read_text(encoding="utf-8")
    en_srt = (tmp_path / "subs.en.srt").read_text(encoding="utf-8")
    assert "1\n00:00:01,234 --> 00:00:03,500\nXin chào" in vi_srt
    assert "1\n00:00:01,234 --> 00:00:03,500\nHello" in en_srt
    assert (tmp_path / "subs.en.ass").is_file()
    assert tracks == [{"lang": "en", "file": "subs.en.srt", "ass": "subs.en.ass", "burned": True}]


def test_translation_cached(tmp_path):
    store = Store(tmp_path / "store")
    lines = _lines(3)
    calls = {"n": 0}

    def post(url, headers, body, timeout):
        calls["n"] += 1
        req = json.loads(body["messages"][1]["content"].split("\nChú ý:")[0])["lines"]
        return _resp({"lines": [{"i": x["i"], "t": f"E{x['i']}"} for x in req]})

    r1 = subtrans.translate_lines(lines, "vi", "en", CFG, post=post, cache=store)
    r2 = subtrans.translate_lines(lines, "vi", "en", CFG, post=post, cache=store)
    assert calls["n"] == 1
    assert [l.text for l in r1.lines] == [l.text for l in r2.lines]


def test_old_plan_json_loads_with_defaults():
    old_doc = {
        "source_path": "/a.mp4",
        "segments": [{"id": "s1", "window": {"start": 0.0, "end": 5.0, "score": 1.0}, "title": "T",
                      "start": 0.0, "clips": [{"id": "c1", "src_in": 0.0, "src_out": 5.0, "start": 0.0,
                                               "crop": {"mode": "center"}}]}],
    }
    p = EditPlan.model_validate(old_doc)
    assert p.tracks == {} and p.burn_lang == ""
