"""Tests cho Wave 2E: ingest meta.json cache, multi-lang/SRT/chunked STT, viral_select + fallback, viral_clips 1->N, security & editing."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf

from autoclip_vn import editing, engine, settings
from autoclip_vn.analysis import lyrics, viral_select
from autoclip_vn.models import (
    Brand,
    Clip,
    Crop,
    EditPlan,
    HookCard,
    LyricLine,
    Segment,
    SourceInfo,
    Window,
    Word,
)
from autoclip_vn.sched import LeaseClient
from autoclip_vn.studio import db, jobs_service, validate
from tests.engine_stubs import budget, install


def _make_dummy_video(path: Path, dur: float = 2.0) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"testsrc=d={dur}:s=128x72:r=10",
            "-f", "lavfi", "-i", f"sine=f=440:d={dur}:r=16000",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            str(path),
        ],
        check=True,
    )


def test_ingest_allowed_ext_and_url_meta_cache(tmp_path, monkeypatch):
    from autoclip_vn import ingest

    assert ".srt" not in ingest.ALLOWED_EXT
    assert ".vtt" not in ingest.ALLOWED_EXT

    sample_vid = tmp_path / "sample.mp4"
    _make_dummy_video(sample_vid, dur=2.0)

    calls = {"extract": 0, "download": 0}
    url = "https://www.youtube.com/watch?v=wave2e_test1"

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, u, download=False):
            calls["extract"] += 1
            return {
                "id": "wave2e_test1",
                "extractor_key": "Youtube",
                "title": "Podcast Test",
                "uploader": "Host",
                "webpage_url": url,
                "chapters": [
                    {"title": "Intro", "start_time": 0.0, "end_time": 30.0},
                    {"title": "Main", "start_time": 30.0, "end_time": 90.0},
                ],
                "heatmap": [
                    {"start_time": 10.0, "end_time": 20.0, "value": 0.95},
                ],
                "subtitles": {},
                "automatic_captions": {},
            }

        def download(self, urls):
            calls["download"] += 1
            work = tmp_path / "work" / "Youtube_wave2e_test1"
            work.mkdir(parents=True, exist_ok=True)
            (work / "source.mp4").write_bytes(sample_vid.read_bytes())

    fake_ytdlp = types.SimpleNamespace(YoutubeDL=FakeYDL)
    monkeypatch.setitem(sys.modules, "yt_dlp", fake_ytdlp)

    work_root = tmp_path / "work"
    rep1: dict = {}
    info1, w1 = ingest.ingest(url, work_root, rep1)
    assert rep1.get("fetched") is True
    assert calls == {"extract": 1, "download": 1}
    assert len(info1.chapters) == 2
    assert info1.heatmap == [{"start_time": 10.0, "end_time": 20.0, "value": 0.95}]
    assert (w1 / "meta.json").is_file()

    # Lần gọi thứ 2 (vd child jobs) KHÔNG gọi yt_dlp.extract_info() lại!
    def boom_ydl(*a, **kw):
        raise AssertionError("Không được gọi yt_dlp khi video + meta.json đã có sẵn")

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=boom_ydl))
    rep2: dict = {}
    info2, w2 = ingest.ingest(url, work_root, rep2)
    assert not rep2.get("fetched")
    assert w2 == w1
    assert info2.chapters == info1.chapters
    assert info2.heatmap == info1.heatmap


def test_words_from_sub_srt_and_vtt(tmp_path):
    srt = tmp_path / "sample.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nXin chào mọi người\n\n"
        "2\n00:00:05,000 --> 00:00:07,000\n[Âm nhạc]\n\n"
        "3\n00:00:10,000 --> 00:00:12,000\nCâu cuối cùng\n",
        encoding="utf-8",
    )
    lines, words = lyrics.words_from_sub(srt)
    assert [l.text for l in lines] == ["Xin chào mọi người", "Câu cuối cùng"]
    assert [w.w for w in words] == ["Xin", "chào", "mọi", "người", "Câu", "cuối", "cùng"]
    # Tỉ lệ theo độ dài ký tự: "người" (5) dài hơn "Xin" (3)
    assert (words[3].end - words[3].start) > (words[0].end - words[0].start)
    assert words[0].start == pytest.approx(1.0) and words[3].end == pytest.approx(3.0)

    # Cắt theo cửa sổ [9.0, 13.0)
    sub_lines, sub_words = lyrics.words_from_sub(srt, start=9.0, end=13.0)
    assert [l.text for l in sub_lines] == ["Câu cuối cùng"]
    assert sub_lines[0].start == pytest.approx(1.0) and sub_lines[0].end == pytest.approx(3.0)
    assert sub_words[0].start == pytest.approx(1.0)

    vtt = tmp_path / "sample.vtt"
    vtt.write_text(
        "WEBVTT\n\n00:00:02.000 --> 00:00:04.500\n<b>Hello</b> world\n",
        encoding="utf-8",
    )
    vlines, vwords = lyrics.words_from_sub(vtt)
    assert [l.text for l in vlines] == ["Hello world"]
    assert [w.w for w in vwords] == ["Hello", "world"]


def test_stt_language_auto_and_usage_logging(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(db, "_conn", None)

    wav = tmp_path / "a.wav"
    sf.write(str(wav), np.zeros(16000, dtype="float32"), 16000)

    seen_data: list[dict] = []

    class FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"duration": 1.0, "words": [{"word": "hello", "start": 0.1, "end": 0.5}]}

    def fake_post(url, **kw):
        seen_data.append(dict(kw["data"]))
        return FakeResp()

    monkeypatch.setattr(httpx, "post", fake_post)

    settings.save({"stt": {"provider": "api", "base_url": "https://api.groq.com/openai/v1", "api_key": "sk-test",
                           "model": "whisper-large-v3-turbo", "language": "auto"}})
    ws_auto = lyrics.transcribe_words(wav)
    assert [w.w for w in ws_auto] == ["hello"]
    assert "language" not in seen_data[-1]

    settings.save({"stt": {"language": "en"}})
    lyrics.transcribe_words(wav)
    assert seen_data[-1]["language"] == "en"

    # Kiểm tra ai_usage đã ghi nhận 2 lần stt_api
    summary = db.conn().execute("SELECT COUNT(*) FROM ai_usage WHERE purpose='stt_api' AND ok=1").fetchone()[0]
    assert summary == 2

    # Kiểm tra mock 4 positional args giống test_studio.py:80 vẫn hoạt động
    called = {}
    monkeypatch.setattr(lyrics, "words_from_api", lambda w, b, k, m: called.update(b=b, m=m) or [])
    lyrics.transcribe_words(wav)
    assert called == {"b": "https://api.groq.com/openai/v1", "m": "whisper-large-v3-turbo"}


def test_transcribe_long_audio_chunking(tmp_path, monkeypatch):
    wav = tmp_path / "long.wav"
    sf.write(str(wav), np.zeros(16000 * 5, dtype="float32"), 16000)

    seen_chunks: list[str] = []

    def fake_transcribe_words(chunk_path: Path, local_model=None):
        seen_chunks.append(chunk_path.name)
        idx = len(seen_chunks)
        return [Word(w=f"c{idx}", start=0.2, end=0.8)]

    monkeypatch.setattr(lyrics, "transcribe_words", fake_transcribe_words)
    lines, words, src = lyrics.transcribe_long_audio(wav, max_chunk_s=2.0, work_dir=tmp_path)
    assert src == "whisper"
    assert len(seen_chunks) == 3  # 5s chia 2s -> 2 + 2 + 1
    assert [w.w for w in words] == ["c1", "c2", "c3"]
    assert words[0].start == pytest.approx(0.2)
    assert words[1].start == pytest.approx(2.2)
    assert words[2].start == pytest.approx(4.2)
    assert len(lines) >= 1


def test_select_viral_clips_llm_and_http_429_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    settings.save({"llm": {"base_url": "https://api.openai.com/v1", "api_key": "sk-viral", "model": "gpt-4o-mini"}})

    src = SourceInfo(
        id="yt_1",
        title="Podcast Khởi Nghiệp",
        uploader="Kênh Test",
        video_path=str(tmp_path / "missing.mp4"),
        duration=120.0,
        width=1920,
        height=1080,
        fps=30.0,
        heatmap=[{"start_time": 10.0, "end_time": 42.0, "value": 1.0}],
    )
    lines = [
        LyricLine(text="Mở đầu câu chuyện rất cuốn", start=9.5, end=15.0),
        LyricLine(text="Điểm bùng nổ quan trọng nhất", start=15.0, end=41.5),
        LyricLine(text="Đoạn trùng lặp", start=18.0, end=45.0),
        LyricLine(text="Đoạn quá ngắn", start=60.0, end=68.0),
        LyricLine(text="Bài học thứ hai cực hay", start=70.0, end=105.0),
    ]

    llm_body = {
        "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        "choices": [{
            "message": {
                "content": json.dumps({
                    "clips": [
                        {
                            "start": 10.2, "end": 41.0, "virality_score": 8.5, "hook_score": 9.0, "story_score": 8.2,
                            "title": "BÍ QUYẾT BÙNG NỔ", "card_dark": "Bí quyết ít ai kể:",
                            "card_highlight": "nghe xong đoạn này mới hiểu tại sao",
                            "caption": "Nghe là dính", "hashtags": ["startup", "#podcast"], "reason": "Hook mạnh",
                        },
                        {
                            "start": 14.0, "end": 44.0, "virality_score": 7.8,
                            "title": "Trùng IoU", "card_dark": "A:", "card_highlight": "B",
                        },
                        {
                            "start": 60.0, "end": 68.0, "virality_score": 9.2,  # quá ngắn < 20s
                            "title": "Ngắn", "card_dark": "A:", "card_highlight": "B",
                        },
                        {
                            "start": 70.3, "end": 104.8, "virality_score": 7.4,
                            "title": "BÀI HỌC HAI", "card_dark": "Bài học đắt giá:",
                            "card_highlight": "câu chuyện phía sau khiến ai cũng bất ngờ",
                        },
                    ]
                })
            }
        }],
    }

    class FakeOK:
        def raise_for_status(self):
            return None

        def json(self):
            return llm_body

    monkeypatch.setattr(httpx, "post", lambda *a, **kw: FakeOK())
    cands, meta = viral_select.select_viral_clips(
        src, lines, {"max_clips": 5, "min_clip_s": 20.0, "max_clip_s": 60.0, "min_score": 6.5}
    )
    assert meta["mode"] == "llm"
    assert len(cands) == 2
    assert cands[0].start == pytest.approx(9.5)  # snap ±1.5s về đầu câu 9.5
    assert cands[0].end == pytest.approx(41.5)   # snap ±1.5s về cuối câu 41.5
    assert cands[0].virality_score > 8.5         # có cộng thưởng heatmap
    assert cands[0].hashtags == ["#startup", "#podcast"]

    # Trường hợp HTTP 429 -> fallback về Heatmap + RMS
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    resp_429 = httpx.Response(429, request=req)

    def raise_429(*a, **kw):
        raise httpx.HTTPStatusError("rate limited", request=req, response=resp_429)

    monkeypatch.setattr(httpx, "post", raise_429)
    fb_cands, fb_meta = viral_select.select_viral_clips(
        src, lines, {"max_clips": 2, "min_clip_s": 20.0, "max_clip_s": 60.0}
    )
    assert fb_meta["fallback"] is True and fb_meta["fallback_reason"] == "http_429"
    assert len(fb_cands) >= 1
    assert fb_cands[0].source == "fallback_heatmap"
    assert 20.0 <= (fb_cands[0].end - fb_cands[0].start) <= 60.0


def test_viral_clips_spawns_single_jobs_and_review_mode(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setattr(settings, "DATA", data)
    monkeypatch.setattr(settings, "SETTINGS_FILE", data / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    monkeypatch.setattr(engine, "LeaseClient", lambda p: LeaseClient(p, budget()))
    install(monkeypatch, tmp_path / "counts")

    from autoclip_vn.concepts import viral_clips as vc_mod

    monkeypatch.setattr(
        vc_mod,
        "transcribe_long_audio",
        lambda *a, **kw: ([LyricLine(text="câu test", start=10.0, end=42.0)], [Word(w="câu", start=10.0, end=11.0)], "whisper"),
    )
    fake_cands = [
        viral_select.ViralCandidate(
            start=10.0, end=42.0, virality_score=9.1, hook_score=9.0, story_score=8.8,
            title="CLIP MỘT", card_dark="Nghe câu này:", card_highlight="ai cũng giật mình",
            caption="Cap 1", hashtags=["#v1"], reason="Hay", source="llm",
        ),
        viral_select.ViralCandidate(
            start=80.0, end=115.0, virality_score=8.4, hook_score=8.2, story_score=8.5,
            title="CLIP HAI", card_dark="Bất ngờ chưa:", card_highlight="đoạn kết cực thấm",
            caption="Cap 2", hashtags=["#v2"], reason="Cuốn", source="llm",
        ),
    ]
    monkeypatch.setattr(vc_mod, "select_viral_clips", lambda *a, **kw: (fake_cands, {"mode": "llm"}))

    # 1) review_before_render=False -> lưu clip_candidates + spawn 2 child jobs kind="single"
    parent_id = db.create("viral_clips", "fake.mp4", {})
    res = engine.run_job(
        "viral_clips",
        "fake.mp4",
        {
            "work_dir": str(tmp_path / "work"),
            "out_dir": str(tmp_path / "out"),
            "style": "hormozi",
            "multi_layout": "auto",
            "aspect": "4:5",
        },
        job_id=parent_id,
    )
    assert len(res["child_job_ids"]) == 2
    cands = db.list_clip_candidates(parent_id)
    assert len(cands) == 2
    assert all(c["status"] == "queued" and c["child_job_id"] in res["child_job_ids"] for c in cands)
    children = db.list_child_jobs(parent_id)
    assert [c["kind"] for c in children] == ["single", "single"]
    assert children[0]["options"]["forced_end"] == 42.0
    assert children[0]["options"]["out_suffix"] == "c1"
    assert children[0]["options"]["style"] == "hormozi"
    assert children[0]["options"]["aspect"] == "4:5"

    # Chạy 1 child job kind="single" -> 0 LLM call, out_dir có suffix _c1, plan giữ style="hormozi" & 4:5
    child_opts = {
        **children[0]["options"],
        "work_dir": str(tmp_path / "work"),
        "out_dir": str(tmp_path / "out"),
    }
    c_res = engine.run_job("single", "fake.mp4", child_opts, job_id=children[0]["id"])
    assert Path(c_res["out_dir"]).name.endswith("_c1")
    plan_data = json.loads((Path(c_res["out_dir"]) / "plan.json").read_text(encoding="utf-8"))
    assert plan_data["style"] == "hormozi"
    assert plan_data["width"] == 1080 and plan_data["height"] == 1350
    assert plan_data["segments"][0]["window"]["start"] == 10.0
    assert plan_data["segments"][0]["window"]["end"] == 42.0
    assert plan_data["segments"][0]["title"] == "CLIP MỘT"
    # copy_stage dùng preset, không gọi write_copy
    assert (tmp_path / "counts" / "copy").exists() is False

    # 2) review_before_render=True -> lưu pending, không spawn child job
    review_id = db.create("viral_clips", "fake.mp4", {"review_before_render": True})
    rev_res = engine.run_job(
        "viral_clips",
        "fake.mp4",
        {"work_dir": str(tmp_path / "work"), "out_dir": str(tmp_path / "out"), "review_before_render": True},
        job_id=review_id,
    )
    assert rev_res["child_job_ids"] == []
    assert db.list_child_jobs(review_id) == []
    rev_cands = db.list_clip_candidates(review_id)
    assert len(rev_cands) == 2 and all(c["status"] == "pending" and c["child_job_id"] is None for c in rev_cands)

    # 3) CLI mode (job_id=None) -> trả danh sách candidates sạch
    cli_res = engine.run_job(
        "viral_clips",
        "fake.mp4",
        {"work_dir": str(tmp_path / "work"), "out_dir": str(tmp_path / "out")},
        job_id=None,
    )
    assert len(cli_res["candidates"]) == 2
    assert cli_res["child_job_ids"] == []


def test_custom_srt_path_traversal_blocked_and_uploads_allowed(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(db, "_conn", None)

    uploads = tmp_path / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    good_srt = uploads / "ok.srt"
    good_srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nXin chào\n", encoding="utf-8")

    outside_srt = tmp_path / "evil.srt"
    outside_srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nEvil\n", encoding="utf-8")

    bad_ext = uploads / "bad.mp4"
    bad_ext.write_bytes(b"mp4")

    # Path ngoài uploads hoặc sai đuôi bị chặn
    with pytest.raises(ValueError, match="custom_srt"):
        validate.clean_options("viral_clips", {"custom_srt": str(outside_srt)})
    with pytest.raises(ValueError, match="custom_srt"):
        validate.clean_options("single", {"custom_srt": str(uploads / ".." / "evil.srt")})
    with pytest.raises(ValueError, match="custom_srt"):
        validate.clean_options("single", {"custom_srt": str(bad_ext)})

    cleaned = validate.clean_options("viral_clips", {"custom_srt": str(good_srt)})
    assert cleaned["custom_srt"] == str(good_srt.resolve())

    # jobs_service cũng gán tagline mặc định cho viral_clips và chuẩn hoá alias "viral"
    created = jobs_service.create_jobs_payload("viral", ["ytsearch1:podcast"], {"custom_srt": str(good_srt)})
    job = db.get(created["ids"][0])
    assert job is not None and job["kind"] == "viral_clips"
    assert "tagline" in job["options"]


def test_editing_plan_to_doc_keeps_7_keys_and_applies_optional_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")

    seg = Segment(
        id="s1",
        window=Window(start=10.0, end=20.0, score=1.0),
        title="T1",
        start=0.0,
        clips=[Clip(id="s1c1", src_in=10.0, src_out=20.0, start=0.0, crop=Crop(mode="face", cx=0.5))],
    )
    plan = EditPlan(
        source_path="/tmp/x.mp4",
        segments=[seg],
        hook_card=HookCard(dark="a:", highlight="b"),
        brand=Brand(),
        lines=[LyricLine(text="một", start=1.0, end=3.0)],
    )
    doc = editing.plan_to_doc(plan)
    assert set(doc) == {"timeline", "cues", "hook", "brand", "layout", "caption", "hashtags"}

    edits = validate.clean_edits({
        **doc,
        "style": "hormozi",
        "brand_kit_id": "hormozi-pink",
        "clip_crops": {"s1c1": {"mode": "split", "cx": 0.25, "cx2": 0.75}},
    })
    res = editing.apply_edits(
        plan,
        edits,
        src_dur=100.0,
        replan=lambda w, off, pfx: [],
        regen_words=lambda w: [],
    )
    assert res.plan.style == "hormozi"
    assert res.plan.brand_kit_fp != ""
    assert res.plan.segments[0].clips[0].crop.mode == "split"
    assert res.plan.segments[0].clips[0].crop.cx == pytest.approx(0.25)
    assert res.plan.segments[0].clips[0].crop.cx2 == pytest.approx(0.75)
