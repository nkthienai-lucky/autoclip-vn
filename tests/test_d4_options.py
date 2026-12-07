"""Kiểm tra tuỳ chọn D4 dùng chung, validate, API /api/music & /translate, CLI, end-to-end với stub."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from autoclip_vn import audiomix, cli, engine, settings, subtrans, tts
from autoclip_vn.concepts import chorus, registry
from autoclip_vn.models import Brand, Clip, Crop, EditPlan, LyricLine, Segment, Window
from autoclip_vn.sched import LeaseClient
from autoclip_vn.studio import db, runner, validate
from autoclip_vn.studio import app as appmod
from tests.engine_stubs import budget, install

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="cần ffmpeg")


@pytest.fixture()
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setattr(settings, "DATA", data)
    monkeypatch.setattr(settings, "SETTINGS_FILE", data / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    monkeypatch.setattr(appmod, "ROOT", tmp_path)
    monkeypatch.delenv("AUTOCLIP_TOKEN", raising=False)
    monkeypatch.setattr(engine, "LeaseClient", lambda p: LeaseClient(p, budget()))
    install(monkeypatch, tmp_path / "counts")
    return tmp_path


def test_registry_exposes_audio_options(env):
    r = TestClient(appmod.app).get("/api/concepts")
    assert r.status_code == 200
    by = {c["kind"]: {o["name"] for o in c["options"]} for c in r.json()}
    assert {"music", "voiceover", "translate_to", "burn_lang"} <= by["chorus"]
    assert {"music", "voiceover"} <= by["toppeaks"]
    assert "translate_to" not in by["toppeaks"] and "translate_to" not in by["lyricvideo"]
    assert "music" not in by["analyze"]


def test_validation_rejects_bad_audio_and_trans_options():
    with pytest.raises(ValueError):
        validate.clean_options("chorus", {"music_db": 0})
    with pytest.raises(ValueError, match="music_track"):
        validate.clean_options("chorus", {"music_track": "../x.mp3"})
    with pytest.raises(ValueError, match="không hỗ trợ"):
        validate.clean_options("chorus", {"translate_to": "xx"})
    with pytest.raises(ValueError, match="burn_lang"):
        validate.clean_options("chorus", {"translate_to": "en", "burn_lang": "ja"})
    with pytest.raises(ValueError, match="voiceover_text"):
        validate.clean_options("chorus", {"voiceover": "text"})
    ok = validate.clean_options("chorus", {"translate_to": "en, ja", "burn_lang": "en", "voiceover": "hook"})
    assert ok["translate_to"] == "en,ja" and ok["burn_lang"] == "en"


def test_default_off_changes_nothing(env):
    res = engine.run_job("chorus", "fake.mp4", {
        "work_dir": str(env / "work"), "out_dir": str(env / "out"),
    })
    for k in ("music", "voiceover", "disclosure", "subtitle_tracks"):
        assert k not in res
    cap = (Path(res["out_dir"]) / "caption.txt").read_text(encoding="utf-8")
    assert tts.AI_VOICE_NOTE not in cap


@needs_ffmpeg
def test_end_to_end_stubbed_all_on(env, monkeypatch):
    # Nhạc nền giả có giấy phép hợp lệ
    mdir = env / "music"
    mdir.mkdir()
    mfile = mdir / "bg.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=220:d=8:sample_rate=44100",
                    "-c:a", "pcm_s16le", str(mfile)], check=True)
    mfile.with_name("bg.wav.license.json").write_text(json.dumps({
        "title": "Nền êm", "artist": "Tester", "license": "CC0-1.0",
        "source_url": "https://example.com/bg", "attribution": "CC0",
    }), encoding="utf-8")

    # LLM + TTS cấu hình và stub
    settings.save({
        "music": {"dir": str(mdir), "volume_db": -18},
        "llm": {"base_url": "https://llm.example/v1", "api_key": "sk-secret", "model": "m1"},
        "tts": {"provider": "api", "base_url": "https://tts.example/v1", "api_key": "sk-tts", "model": "tts-1"},
    })

    def fake_synth(text, lang, out_dir, cfg, **kw):
        p = Path(out_dir) / "vo.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=660:d=2:sample_rate=22050",
                        "-c:a", "pcm_s16le", str(p)], check=True)
        return tts.TTSResult(wav=p, provider="api", seconds=2.0, fallback_from=None,
                             disclosure=tts.AI_VOICE_NOTE, script_sha1="abc")

    monkeypatch.setattr(tts, "synthesize", fake_synth)

    def fake_post(url, headers, body, timeout):
        req = json.loads(body["messages"][1]["content"].split("\nChú ý:")[0])["lines"]
        return {"choices": [{"message": {"content": json.dumps({
            "lines": [{"i": x["i"], "t": f"TR:{x['t']}"} for x in req]
        }, ensure_ascii=False)}}]}

    monkeypatch.setattr(subtrans, "_default_post", fake_post)

    # Video thật 6s để audiomix chạy thật (không bị stub 6-byte fake)
    def real_render(plan, w, h, ass, out, gfx=None):
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=black:s=1080x1920:r=30:d=6",
            "-f", "lavfi", "-i", "sine=f=440:d=6:sample_rate=48000,volume=-10dB",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(out),
        ], check=True)
        return Path(out)

    monkeypatch.setattr(chorus, "render", real_render)
    monkeypatch.setattr(chorus.qa, "check", __import__("autoclip_vn.qa", fromlist=["check"]).check)
    import importlib
    from autoclip_vn import audiomix as real_am

    monkeypatch.setattr(audiomix, "finalize", importlib.reload(real_am).finalize)

    res = engine.run_job("chorus", "fake.mp4", {
        "work_dir": str(env / "work"), "out_dir": str(env / "out"),
        "music": True, "voiceover": "hook", "translate_to": "en,ja", "burn_lang": "en",
    })
    assert res["music"]["license"] == "CC0-1.0"
    assert res["disclosure"] == tts.AI_VOICE_NOTE
    assert len(res["subtitle_tracks"]) == 2
    assert -15.0 <= res["loudness"]["lufs"] <= -13.0
    assert Path(res["out_dir"], "subs.en.srt").is_file()
    assert Path(res["out_dir"], "subs.ja.srt").is_file()
    assert tts.AI_VOICE_NOTE in Path(res["out_dir"], "caption.txt").read_text(encoding="utf-8")


def test_music_requires_dir_warns(env):
    res = engine.run_job("chorus", "fake.mp4", {
        "work_dir": str(env / "work"), "out_dir": str(env / "out"), "music": True,
    })
    assert res["qa"]["ok"]
    assert any("thư mục nhạc" in w.lower() for w in res.get("warnings", []))


def test_tts_failure_job_still_ok_no_disclosure(env, monkeypatch):
    monkeypatch.setattr(tts, "synthesize", lambda *a, **k: tts.TTSResult(
        None, None, 0.0, None, ["Lồng tiếng thất bại: timeout"]))
    res = engine.run_job("chorus", "fake.mp4", {
        "work_dir": str(env / "work"), "out_dir": str(env / "out"), "voiceover": "hook",
    })
    assert res["qa"]["ok"] and "disclosure" not in res
    assert tts.AI_VOICE_NOTE not in Path(res["out_dir"], "caption.txt").read_text(encoding="utf-8")


@needs_ffmpeg
def test_api_music_list_and_translate_endpoint_and_cli(env, monkeypatch):
    mdir = env / "music_dir"
    mdir.mkdir()
    mfile = mdir / "a.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=220:d=6:sample_rate=44100",
                    "-c:a", "pcm_s16le", str(mfile)], check=True)
    mfile.with_name("a.wav.license.json").write_text(json.dumps({
        "title": "A", "license": "CC0",
    }), encoding="utf-8")
    settings.save({
        "music": {"dir": str(mdir), "volume_db": -18},
        "llm": {"base_url": "https://llm.example/v1", "api_key": "sk-1", "model": "m1"},
    })

    client = TestClient(appmod.app)
    rm = client.get("/api/music")
    assert rm.status_code == 200 and len(rm.json()["tracks"]) == 1
    assert rm.json()["tracks"][0]["file"] == "a.wav" and "path" not in rm.json()["tracks"][0]

    out_dir = env / "out" / "proj1"
    out_dir.mkdir(parents=True)
    plan = EditPlan(
        source_path=str(env / "work" / "src.mp4"),
        segments=[Segment(id="s1", window=Window(start=0.0, end=5.0, score=1), title="T", start=0.0,
                          clips=[Clip(id="c1", src_in=0.0, src_out=5.0, start=0.0, crop=Crop(mode="center"))])],
        brand=Brand(name="K"),
        lines=[LyricLine(text="Xin chào", start=1.0, end=3.0)],
    )
    (out_dir / "plan.json").write_text(plan.model_dump_json(), encoding="utf-8")
    jid = db.create("chorus", "x", {}, out_dir=str(out_dir))
    db.update(jid, status="done")

    monkeypatch.setattr(subtrans, "_default_post", lambda url, headers, body, timeout: {
        "choices": [{"message": {"content": '{"lines":[{"i":0,"t":"Hello"}]}'}}]
    })
    rt = client.post(f"/api/jobs/{jid}/translate", json={"langs": "en", "burn": ""})
    assert rt.status_code == 200
    assert (out_dir / "subs.en.srt").is_file()
    assert rt.json()["subtitle_tracks"][0]["lang"] == "en"

    res_cli = CliRunner().invoke(cli.app, ["music", "list", "--dir", str(mdir)])
    assert res_cli.exit_code == 0 and "a.wav" in res_cli.output


def test_stages_match(env):
    for c in registry.all_concepts():
        assert list(c.stages) == runner.STAGES[c.kind]
        if c.kind not in ("analyze", "viral_clips"):
            assert "audio_final" in c.stages and "voiceover" in c.stages
        if c.kind in ("chorus", "single", "notcao"):
            assert "translate_subs" in c.stages
