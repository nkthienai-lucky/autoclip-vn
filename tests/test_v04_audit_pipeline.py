"""Tests cho Audit-Fix v0.4.0: viral_select, ingest/media, lyrics/chorus temp cleanup & cache key & BrandKit & audio_final, llm redact."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import soundfile as sf

from autoclip_vn import audiomix, engine, ingest, llm, media, settings
from autoclip_vn.analysis import lyrics, viral_select
from autoclip_vn.brand_kit import BrandKit
from autoclip_vn.concepts import chorus, viral_clips
from autoclip_vn.config import LLMConfig
from autoclip_vn.graph import Ctx
from autoclip_vn.models import AudioAnalysis, LyricLine, MediaIndex, SourceInfo, Window, Word
from autoclip_vn.sched import LeaseClient
from autoclip_vn.store import Store
from autoclip_vn.studio import db
from tests.engine_stubs import budget, install


def _make_source(tmp_path: Path, *, duration: float = 120.0, chapters=None, heatmap=None) -> SourceInfo:
    return SourceInfo(
        id="src_1",
        title="Podcast Demo",
        uploader="Host",
        video_path=str(tmp_path / "missing.mp4"),
        duration=duration,
        width=1920,
        height=1080,
        fps=30.0,
        chapters=chapters or [],
        heatmap=heatmap or [],
    )


def test_safe_score_and_non_numeric_llm_scores(tmp_path, monkeypatch):
    assert viral_select._safe_score("high") == 0.0
    assert viral_select._safe_score(None) == 0.0
    assert viral_select._safe_score(None, 7.5) == 7.5
    assert viral_select._safe_score(float("nan"), 5.0) == 5.0
    assert viral_select._safe_score("8.25") == pytest.approx(8.25)

    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    settings.save({"llm": {"base_url": "https://api.example.com/v1", "api_key": "sk-test", "model": "m1"}})

    src = _make_source(tmp_path, duration=90.0)
    lines = [LyricLine(text="Nội dung thử nghiệm rất cuốn", start=5.0, end=35.0)]
    body = {
        "choices": [{
            "message": {
                "content": json.dumps({
                    "clips": [
                        {
                            "start": 5.0,
                            "end": 35.0,
                            "virality_score": "high",
                            "hook_score": None,
                            "story_score": "invalid",
                            "title": "Clip điểm chữ",
                        },
                        {
                            "start": 5.0,
                            "end": 35.0,
                            "virality_score": 8.2,
                            "hook_score": "bad",
                            "story_score": None,
                            "title": "Clip hợp lệ",
                        },
                    ]
                })
            }
        }]
    }

    class FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return body

    monkeypatch.setattr(httpx, "post", lambda *a, **kw: FakeResp())
    cands, meta = viral_select.select_viral_clips(src, lines, {"min_score": 6.5})
    assert meta["mode"] == "llm"
    assert meta["fallback_source"] == ""
    assert len(cands) == 1
    assert cands[0].title == "Clip hợp lệ"
    assert cands[0].hook_score == pytest.approx(8.2)
    assert cands[0].story_score == pytest.approx(8.2)


@pytest.mark.parametrize("status_code", [401, 403, 404])
def test_viral_select_http_auth_or_not_found_breaks_and_falls_back(tmp_path, monkeypatch, status_code):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    settings.save({"llm": {"base_url": "https://api.example.com/v1", "api_key": "sk-test", "model": "m1"}})

    # 700s -> nhiều cửa sổ (>1), phải break ngay sau cửa sổ đầu tiên khi gặp 401/403/404
    src = _make_source(tmp_path, duration=700.0)
    lines = [
        LyricLine(text="Đoạn một", start=10.0, end=40.0),
        LyricLine(text="Đoạn hai", start=360.0, end=390.0),
    ]
    calls = {"n": 0}
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    resp = httpx.Response(status_code, request=req)

    def fake_post(*a, **kw):
        calls["n"] += 1
        raise httpx.HTTPStatusError(f"http {status_code}", request=req, response=resp)

    monkeypatch.setattr(httpx, "post", fake_post)
    cands, meta = viral_select.select_viral_clips(src, lines, {"max_clips": 2, "min_clip_s": 20.0, "max_clip_s": 60.0})
    assert calls["n"] == 1
    assert meta["fallback"] is True
    assert meta["fallback_reason"] == f"http_{status_code}"
    assert meta["mode"] == "fallback_loudness"
    assert meta["fallback_source"] == "loudness"
    assert len(cands) >= 1


def test_viral_select_empty_llm_clips_always_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    settings.save({"llm": {"base_url": "https://api.example.com/v1", "api_key": "sk-test", "model": "m1"}})

    src = _make_source(
        tmp_path,
        duration=120.0,
        heatmap=[{"start_time": 20.0, "end_time": 55.0, "value": 1.0}],
    )
    lines = [LyricLine(text="Lời thoại", start=15.0, end=50.0)]

    class EmptyResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": '{"clips": []}'}}]}

    monkeypatch.setattr(httpx, "post", lambda *a, **kw: EmptyResp())
    cands, meta = viral_select.select_viral_clips(src, lines, {"max_clips": 2, "min_clip_s": 20.0, "max_clip_s": 60.0})
    assert meta["fallback"] is True
    assert meta["mode"] == "fallback_heatmap"
    assert meta["fallback_source"] == "heatmap"
    assert meta["fallback_reason"] == "llm_empty"
    assert len(cands) >= 1


def test_viral_select_reuses_single_httpx_client_across_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    settings.save({"llm": {"base_url": "https://api.example.com/v1", "api_key": "sk-test", "model": "m1"}})

    src = _make_source(tmp_path, duration=650.0)
    lines = [
        LyricLine(text="Phần đầu", start=10.0, end=42.0),
        LyricLine(text="Phần giữa", start=280.0, end=315.0),
        LyricLine(text="Phần cuối", start=560.0, end=595.0),
    ]

    stats = {"clients": 0, "posts": 0, "closed": 0}

    class FakeClient:
        def __init__(self, *a, **kw):
            stats["clients"] += 1

        def __enter__(self):
            return self

        def __exit__(self, *a):
            stats["closed"] += 1
            return False

        def post(self, *a, **kw):
            stats["posts"] += 1
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {
                    "choices": [{
                        "message": {
                            "content": json.dumps({
                                "clips": [{
                                    "start": 10.0,
                                    "end": 42.0,
                                    "virality_score": 8.5,
                                    "title": "Hay",
                                }]
                            })
                        }
                    }]
                },
            )

    monkeypatch.setattr(httpx, "Client", FakeClient)
    cands, meta = viral_select.select_viral_clips(src, lines, {"max_clips": 3})
    assert stats["clients"] == 1
    assert stats["closed"] == 1
    assert stats["posts"] == 3
    assert meta["mode"] == "llm"
    assert len(cands) >= 1


def test_segment_windows_splits_long_chapters_and_checks_coverage(tmp_path):
    # 1. Chapter > 480s được cắt thành các cửa sổ 300s (overlap 45s) giữ nguyên title
    src_long_ch = _make_source(
        tmp_path,
        duration=950.0,
        chapters=[{"title": "Phỏng vấn sâu", "start_time": 0.0, "end_time": 900.0}],
    )
    wins = viral_select._segment_windows(src_long_ch, [])
    assert len(wins) == 4
    assert all(w[2] == "Phỏng vấn sâu" for w in wins)
    assert all((w[1] - w[0]) <= 300.0 for w in wins)
    assert wins[1][0] == pytest.approx(255.0)

    # 2. Chapters phủ < 80% thời lượng -> fallback sliding windows toàn video
    src_low_cov = _make_source(
        tmp_path,
        duration=1000.0,
        chapters=[
            {"title": "Intro", "start_time": 0.0, "end_time": 120.0},
            {"title": "Outro", "start_time": 900.0, "end_time": 1000.0},
        ],
    )
    wins_low = viral_select._segment_windows(src_low_cov, [])
    assert wins_low[0] == (0.0, 300.0, "")
    assert wins_low[-1][1] == pytest.approx(1000.0)
    assert all(w[2] == "" for w in wins_low)


def test_rms_curve_streams_popen_64kb_chunks(tmp_path, monkeypatch):
    fake_mp4 = tmp_path / "long.mp4"
    fake_mp4.write_bytes(b"mp4")
    src = SourceInfo(
        id="v1", title="Long", video_path=str(fake_mp4), duration=4.0, width=1280, height=720, fps=30.0
    )

    # 4s @ 8000Hz = 32000 float32 samples = 128000 bytes (> 65536 bytes -> nhiều chunk 64KB)
    samples = np.concatenate([
        np.full(16000, 0.1, dtype=np.float32),
        np.full(16000, 0.9, dtype=np.float32),
    ])
    raw_bytes = samples.tobytes()
    read_sizes: list[int] = []

    class FakeStdout:
        def __init__(self, data: bytes):
            self._bio = io.BytesIO(data)

        def read(self, n: int = -1) -> bytes:
            read_sizes.append(n)
            return self._bio.read(n)

        def close(self) -> None:
            self._bio.close()

    class FakePopen:
        def __init__(self, cmd, **kw):
            self.stdout = FakeStdout(raw_bytes)
            self.returncode = 0

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    curve = viral_select._rms_curve(src, n_bins=4, dt=1.0)
    assert all(sz == 65536 for sz in read_sizes)
    assert len(read_sizes) >= 3
    assert curve.shape == (4,)
    assert curve[2] > curve[0] * 5.0


def test_viral_clips_result_fallback_source_mapping(tmp_path):
    src = _make_source(tmp_path, duration=60.0)
    ctx = Ctx(
        opts=viral_clips.Opts(review_before_render=True),
        source="demo.mp4",
        results={
            "ingest": (src, tmp_path),
            "transcript": {"lyrics_source": "whisper"},
            "viral_select": {
                "candidates": [],
                "meta": {"mode": "fallback_loudness", "fallback": True, "fallback_source": "loudness"},
                "child_job_ids": [],
            },
        },
    )
    res = viral_clips.result(ctx, SimpleNamespace(timings={"1_nap_nguon": 0.1}))
    assert res["fallback_source"] == "loudness"

    ctx.results["viral_select"]["meta"] = {"mode": "llm", "fallback": False, "source": "stale"}
    res_llm = viral_clips.result(ctx, SimpleNamespace(timings={}))
    assert res_llm["fallback_source"] == ""


def test_video_info_and_ingest_audio_only_raise_clear_valueerror(tmp_path, monkeypatch):
    audio_file = tmp_path / "song.mp3"
    audio_file.write_bytes(b"ID3dummy")

    monkeypatch.setattr(
        media,
        "probe",
        lambda p: {
            "streams": [{"codec_type": "audio", "codec_name": "mp3"}],
            "format": {"duration": "12.5"},
        },
    )
    with pytest.raises(ValueError, match="không có luồng video"):
        media.video_info(audio_file)

    with pytest.raises(ValueError, match="không có luồng video"):
        ingest.ingest(str(audio_file), tmp_path / "work")


def test_ingest_skips_ytsearch_uses_o1_yt_cache_and_rejects_empty_source(tmp_path, monkeypatch):
    work_root = tmp_path / "work"
    yt_dir = work_root / "Youtube_dQw4w9WgXcQ"
    yt_dir.mkdir(parents=True)
    # 0-byte source.mp4 không được tin dùng!
    (yt_dir / "source.mp4").write_bytes(b"")
    (yt_dir / "meta.json").write_text(
        json.dumps({"id": "Youtube_dQw4w9WgXcQ", "source_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}),
        encoding="utf-8",
    )
    assert ingest._find_cached_meta("https://youtu.be/dQw4w9WgXcQ", work_root) is None

    # Ghi source.mp4 có nội dung -> tra O(1) không cần glob
    (yt_dir / "source.mp4").write_bytes(b"valid-video-bytes")
    assert ingest._find_cached_meta("ytsearch1:dQw4w9WgXcQ", work_root) is None

    monkeypatch.setattr(Path, "glob", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Không được glob khi tra O(1)")))
    hit = ingest._find_cached_meta("https://youtu.be/dQw4w9WgXcQ?t=12", work_root)
    assert hit is not None and hit[0] == yt_dir


def test_ingest_url_locks_subs_and_redownloads_zero_byte_video(tmp_path, monkeypatch):
    work_root = tmp_path / "work"
    yt_dir = work_root / "Youtube_abc12345"
    yt_dir.mkdir(parents=True)
    video_p = yt_dir / "source.mp4"
    video_p.write_bytes(b"")  # file cụt 0 byte

    lock_events: list[str] = []
    real_locked = ingest.locked

    from contextlib import contextmanager

    @contextmanager
    def spy_locked(target):
        lock_events.append(f"enter:{target.name}")
        with real_locked(target):
            yield
        lock_events.append(f"exit:{target.name}")

    monkeypatch.setattr(ingest, "locked", spy_locked)
    monkeypatch.setattr(ingest, "video_info", lambda p: {"width": 1280, "height": 720, "fps": 30.0, "duration": 10.0})

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, u, download=False):
            return {
                "id": "abc12345",
                "extractor_key": "Youtube",
                "title": "Test",
                "uploader": "Host",
                "webpage_url": u,
                "subtitles": {"vi": [{"ext": "json3"}]},
            }

        def download(self, urls):
            if self.opts.get("skip_download"):
                lock_events.append("subs_download")
                (yt_dir / "subs.vi.json3").write_text('{"events":[]}', encoding="utf-8")
            else:
                lock_events.append("video_download")
                video_p.write_bytes(b"real-video")

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYDL))
    rep: dict = {}
    info, _ = ingest.ingest("https://www.youtube.com/watch?v=abc12345", work_root, rep)
    assert rep.get("fetched") is True
    assert info.subtitle_path is not None
    assert lock_events[0] == "enter:source.mp4"
    assert lock_events[-1] == "exit:source.mp4"
    assert "video_download" in lock_events
    assert "subs_download" in lock_events


def test_temp_cleanup_stt_chunks_and_win_wav(tmp_path, monkeypatch):
    wav = tmp_path / "long.wav"
    sf.write(str(wav), np.zeros(16000 * 3, dtype="float32"), 16000)

    def boom_transcribe(p, local_model=None):
        assert p.is_file()
        raise RuntimeError("STT boom")

    monkeypatch.setattr(lyrics, "transcribe_words", boom_transcribe)
    lines, words, src_tag = lyrics.transcribe_long_audio(wav, max_chunk_s=1.5, work_dir=tmp_path)
    assert (lines, words, src_tag) == ([], [], "none")
    assert not list((tmp_path / "stt_chunks").glob("chunk_*.mp3")) if (tmp_path / "stt_chunks").exists() else True

    # win_*.wav trong chorus._words_for cũng phải bị xoá trong finally dù whisper_cached lỗi
    src_info = _make_source(tmp_path, duration=30.0)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    ctx = Ctx(opts=chorus.Options(lyrics=True), store=Store(work_dir / ".store"), source_fp="fp1", work=work_dir)
    monkeypatch.setattr(
        "autoclip_vn.media.extract_wav",
        lambda src, dst, sr=16000, start=None, duration=None: Path(dst).write_bytes(b"wav") or dst,
    )

    def fail_whisper_cached(c, w, wav_fn, *a, **kw):
        p = wav_fn()
        assert p.is_file()
        raise RuntimeError("whisper crash")

    monkeypatch.setattr(engine, "whisper_cached", fail_whisper_cached)
    with pytest.raises(RuntimeError, match="whisper crash"):
        chorus._words_for(ctx, src_info, Window(start=5.0, end=15.0, score=1.0), ctx.opts)
    assert not list(work_dir.glob("win_*.wav"))


def test_chorus_lyrics_res_matches_words_for_cache_key_with_custom_srt(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")

    yt_sub = tmp_path / "yt.json3"
    yt_sub.write_text('{"events": []}', encoding="utf-8")
    custom_srt = tmp_path / "custom.srt"
    custom_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nNgoài cửa sổ\n", encoding="utf-8")

    src = SourceInfo(
        id="s1", title="Song", video_path=str(tmp_path / "v.mp4"), duration=60.0,
        width=1920, height=1080, fps=30.0, subtitle_path=str(yt_sub), fp="fp1",
    )
    opts = chorus.Options(lyrics=True, custom_srt=str(custom_srt))
    win = Window(start=20.0, end=40.0, score=1.0)
    ctx = Ctx(
        opts=opts,
        store=Store(tmp_path / ".store"),
        source_fp="fp1",
        work=tmp_path,
        results={"audio_analysis": SimpleNamespace(source=src), "pick_window": [win]},
    )

    seen_subs: list[str] = []
    monkeypatch.setattr(
        engine,
        "whisper_cached_already",
        lambda c, w, wm, subs, s: seen_subs.append(subs) or False,
    )
    monkeypatch.setattr(
        engine,
        "whisper_cached",
        lambda c, w, wav_fn, wm, subs, s: (seen_subs.append(subs) or [], False),
    )

    chorus.lyrics_res(ctx)
    chorus._words_for(ctx, src, win, opts)
    assert len(seen_subs) == 2
    assert seen_subs[0] == seen_subs[1] == engine.file_fp(yt_sub)


def test_chorus_brand_kit_application_and_classic_golden_preservation(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    monkeypatch.setattr(engine, "LeaseClient", lambda p: LeaseClient(p, budget()))
    install(monkeypatch, tmp_path / "counts")

    # 1. Không có active_brand_kit và style='classic' -> giữ nguyên 100% classic
    res_classic = engine.run_job(
        "chorus",
        "fake.mp4",
        {"work_dir": str(tmp_path / "w1"), "out_dir": str(tmp_path / "o1"), "style": "classic"},
    )
    plan_classic = json.loads((Path(res_classic["out_dir"]) / "plan.json").read_text(encoding="utf-8"))
    assert plan_classic["style"] == "classic"
    assert plan_classic["brand_kit_fp"] == ""
    assert plan_classic["brand"]["name"] == "TÊN KÊNH"

    # 2. Có BrandKit 'podcast-kit' với caption_style='hormozi', channel_name, tagline
    kit = BrandKit(
        id="podcast-kit",
        name="Podcast Kit",
        channel_name="KÊNH PODCAST PRO",
        tagline="CHUYỆN NGHỀ • ĐỜI SỐNG",
        caption_style="hormozi",
        primary_color="#FFFFFF",
        accent_color="#FACC15",
        outline_color="#0B1020",
    )
    settings.save({"brand_kits": [kit.model_dump()], "active_brand_kit": "podcast-kit"})

    captured_write_ass: list[dict] = []
    monkeypatch.setattr(
        chorus,
        "write_ass",
        lambda plan, p, *a, **kw: captured_write_ass.append(kw) or (Path(p).write_text("ass") and Path(p)),
    )

    # style='classic' (mặc định của UI) + active_brand_kit -> nhận style + channel/tagline của kit
    res_kit = engine.run_job(
        "single",
        "fake.mp4",
        {"work_dir": str(tmp_path / "w2"), "out_dir": str(tmp_path / "o2"), "style": "classic"},
    )
    plan_kit = json.loads((Path(res_kit["out_dir"]) / "plan.json").read_text(encoding="utf-8"))
    assert plan_kit["style"] == "hormozi"
    assert plan_kit["brand"]["name"] == "KÊNH PODCAST PRO"
    assert plan_kit["brand"]["tagline"] == "CHUYỆN NGHỀ • ĐỜI SỐNG"
    assert plan_kit["brand_kit_fp"] != ""
    assert captured_write_ass[-1]["brand_kit"].id == "podcast-kit"

    # User chọn style != 'classic' và tự nhập brand -> giữ lựa chọn của user
    res_user = engine.run_job(
        "single",
        "fake.mp4",
        {
            "work_dir": str(tmp_path / "w3"),
            "out_dir": str(tmp_path / "o3"),
            "style": "podcast_clean",
            "brand": "KÊNH RIÊNG",
            "tagline": "TAGLINE RIÊNG",
        },
    )
    plan_user = json.loads((Path(res_user["out_dir"]) / "plan.json").read_text(encoding="utf-8"))
    assert plan_user["style"] == "podcast_clean"
    assert plan_user["brand"]["name"] == "KÊNH RIÊNG"
    assert plan_user["brand"]["tagline"] == "TAGLINE RIÊNG"


def test_chorus_skips_redundant_audiomix_finalize_when_chunked_no_mix(tmp_path, monkeypatch):
    finalize_calls = {"n": 0}
    monkeypatch.setattr(audiomix, "finalize", lambda *a, **kw: finalize_calls.__setitem__("n", finalize_calls["n"] + 1) or audiomix.FinalReport(-14.0, -1.5, 2))

    plan = SimpleNamespace(loudness_lufs=-14.0)
    src = SimpleNamespace(fp="fp1", title="Song")
    base_ctx = lambda chunked, opts=None, vo_wav=None: Ctx(
        opts=opts or chorus.Options(),
        results={
            "audio_analysis": SimpleNamespace(source=src),
            "subtitles_gfx": {"plan": plan},
            "render": {"video": tmp_path / "out.mp4", "chunked": chunked},
            "voiceover": {"wav": vo_wav, "warnings": []},
        },
    )

    # 1. Chunked + không mix -> bỏ qua audiomix.finalize
    chorus.audio_final_stage(base_ctx(True))
    assert finalize_calls["n"] == 0

    # 2. Chunked + có voiceover -> vẫn gọi audiomix.finalize
    vo = tmp_path / "vo.wav"
    vo.write_bytes(b"wav")
    chorus.audio_final_stage(base_ctx(True, chorus.Options(voiceover="hook"), vo_wav=vo))
    assert finalize_calls["n"] == 1

    # 3. Non-chunked (render thường) -> vẫn gọi audiomix.finalize
    chorus.audio_final_stage(base_ctx(False))
    assert finalize_calls["n"] == 2


def test_llm_write_copy_redacts_secrets_in_fallback_source(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(db, "_conn", None)

    secret = "sk-supersecretkey1234567890"
    cfg = LLMConfig(base_url="https://api.example.com/v1", api_key=secret, model="gpt-4o-mini")

    def boom(*a, **kw):
        raise httpx.RequestError(f"auth failed with {secret} and Bearer tok-abcdef123456")

    monkeypatch.setattr(httpx, "post", boom)
    res = llm.write_copy(cfg, "Bài Hát", "Ca Sĩ", [{"label": "ĐIỆP KHÚC", "position": "0:30/3:00", "lyrics": "abc"}])
    assert res.source.startswith("fallback (")
    assert secret not in res.source
    assert "tok-abcdef123456" not in res.source
    assert "***" in res.source
