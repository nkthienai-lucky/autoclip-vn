"""Hồi quy cho các lỗi tìm thấy khi audit (mỗi test tương ứng một lỗi)."""
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from autoclip_vn import cachefs, settings
from autoclip_vn.studio import db


@pytest.fixture()
def env(tmp_path, monkeypatch):
    from autoclip_vn.studio import app as appmod

    appmod._fails.clear()
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "AUTOCLIP_TOKEN", "AUTOCLIP_BIND"):
        monkeypatch.delenv(k, raising=False)
    from autoclip_vn.studio.app import app

    return TestClient(app), tmp_path


# 1. Cache nguyên tử
def test_atomic_replace_leaves_no_partial_file(tmp_path):
    target = tmp_path / "a.wav"

    def boom(tmp):
        tmp.write_bytes(b"partial")
        raise RuntimeError("bị huỷ")

    with pytest.raises(RuntimeError):
        cachefs.atomic_replace(target, boom)
    assert not target.exists() and not list(tmp_path.glob(".*part*"))
    cachefs.atomic_replace(target, lambda t: t.write_bytes(b"ok"))
    assert target.read_bytes() == b"ok"


def test_build_once_skips_valid_and_rebuilds_invalid(tmp_path):
    p = tmp_path / "x.bin"
    calls = []
    f = lambda t: (calls.append(1), t.write_bytes(b"v"))  # noqa: E731
    cachefs.build_once(p, f)
    cachefs.build_once(p, f)
    assert len(calls) == 1
    cachefs.build_once(p, f, valid=lambda q: False)
    assert len(calls) == 2


def test_build_once_serialises_concurrent_builders(tmp_path):
    p, calls = tmp_path / "y.bin", []

    def slow(t):
        calls.append(1)
        time.sleep(0.2)
        t.write_bytes(b"v")

    ts = [threading.Thread(target=cachefs.build_once, args=(p, slow)) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(calls) == 1  # 3 luồng còn lại thấy file đã xong


def test_corrupt_pitch_cache_is_recomputed(tmp_path):
    from autoclip_vn.analysis import vocals

    name = vocals._pitch_cache_name("", "tiny", 0.0, None)
    (tmp_path / name).write_bytes(b"not a zip")
    assert vocals._load_pitch(tmp_path / name) is None and not (tmp_path / name).exists()


def test_pitch_cache_key_includes_duration_and_precision():
    from autoclip_vn.analysis.vocals import _pitch_cache_name, _window_name

    assert _pitch_cache_name("w", "tiny", 12.31, 32.0) != _pitch_cache_name("w", "tiny", 12.31, 40.0)
    assert _window_name(12.31, 32.0) != _window_name(12.34, 32.0)


# 2. Worker không chết vì dòng hỏng, trả slot
def test_pump_survives_bad_lines_and_releases_slot(env, monkeypatch):
    from autoclip_vn.studio.worker import Worker

    jid = db.create("analyze", "ytsearch1:x", {})
    code = "print('@@STAGE {bad'); print('@@RESULT {nope'); print('@@ERROR \"loi that\"')"
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    w = Worker()
    w.procs[jid] = proc
    db.claim(jid)
    w._pump(db.get(jid), proc)
    j = db.get(jid)
    assert jid not in w.procs and j["status"] == "failed" and j["error"] == "loi that"


def test_claim_cannot_override_cancel(env):
    jid = db.create("analyze", "ytsearch1:x", {})
    from autoclip_vn.studio.worker import Worker

    assert Worker().cancel(jid) is True
    assert db.claim(jid) is False and db.get(jid)["status"] == "canceled"


def test_second_server_cannot_share_data_dir(env):
    from autoclip_vn.studio.worker import Worker

    a, b = Worker(), Worker()
    a._acquire_instance_lock()
    with pytest.raises(RuntimeError):
        b._acquire_instance_lock()


def test_out_dir_busy_only_counts_running(env):
    a = db.create("rerender", "p", {}, out_dir="/x")
    b = db.create("rerender", "p", {}, out_dir="/x")
    assert not db.out_dir_busy("/x", exclude=a)  # hai job đang queued không chặn nhau
    db.claim(b)
    assert db.out_dir_busy("/x", exclude=a)


# 3. Cài đặt kiểm kiểu
@pytest.mark.parametrize("patch", [{"access_token": 123}, {"max_jobs": "abc"}, {"max_jobs": 99}, {"brand": None},
                                   {"device": "tpu"}, {"llm": {"base_url": "ftp://x"}}, {"llm": "x"}, {"nope": 1}])
def test_settings_reject_bad_values(env, patch):
    client, _ = env
    assert client.put("/api/settings", json=patch).status_code == 422
    assert client.get("/api/jobs").status_code == 200  # server vẫn khoẻ


# 4. File hỏng -> đóng cửa
def test_corrupt_settings_fail_closed(env):
    client, tmp = env
    (tmp / "settings.json").write_text("{garbage", encoding="utf-8")
    assert client.get("/api/jobs").status_code == 401
    assert client.get("/api/auth").json()["settings_corrupt"] is True


def test_settings_backup_restores_after_corruption(env):
    client, tmp = env
    client.put("/api/settings", json={"brand": {"name": "A"}})
    client.put("/api/settings", json={"brand": {"name": "B"}})
    (tmp / "settings.json").write_text("{garbage", encoding="utf-8")
    assert settings.load()["brand"]["name"] == "A"  # lấy từ .bak


# 5. Token có dấu, cookie/Bearer
def test_non_ascii_token_login_and_bearer(env):
    client, _ = env
    client.put("/api/settings", json={"access_token": "mậtkhẩu€"})
    assert client.get("/api/jobs").status_code == 401
    assert client.post("/api/login", json={"token": "mậtkhẩu€"}).status_code == 200
    assert client.get("/api/jobs").status_code == 200


def test_stale_cookie_does_not_block_valid_bearer(env):
    client, _ = env
    client.put("/api/settings", json={"access_token": "tok-ascii"})
    fresh = TestClient(client.app)
    fresh.cookies.set("ac_80", "stale")
    assert fresh.get("/api/jobs").status_code == 401
    assert fresh.get("/api/jobs", headers={"Authorization": "Bearer tok-ascii"}).status_code == 200


def test_login_rate_limit(env):
    client, _ = env
    client.put("/api/settings", json={"access_token": "abc"})
    from autoclip_vn.studio import app as appmod

    appmod._fails.clear()
    codes = [client.post("/api/login", json={"token": "x"}).status_code for _ in range(7)]
    assert codes[:5] == [401] * 5 and codes[5] == 429


def test_clear_secret_explicitly(env):
    client, _ = env
    client.put("/api/settings", json={"access_token": "tok"})
    client.post("/api/login", json={"token": "tok"})
    client.put("/api/settings", json={"access_token": ""})
    assert settings.load()["access_token"] == "tok"  # rỗng = giữ
    assert client.put("/api/settings", json={"_clear": ["access_token"]}).status_code == 200
    assert settings.load()["access_token"] == ""


# 6. Whitelist options / nguồn
@pytest.mark.parametrize("opts", [{"out_dir": "/tmp/x"}, {"work_dir": "/tmp"}, {"whisper_model": "/etc"},
                                  {"duration": "abc"}, {"duration": 1e9}, {"layout": "x"}])
def test_job_options_whitelist(env, opts):
    client, _ = env
    r = client.post("/api/jobs", json={"kind": "single", "sources": ["ytsearch1:a"], "options": opts})
    assert r.status_code == 422


@pytest.mark.parametrize("src", ["/etc/passwd", "file:///etc/passwd", "ytsearch999:x", "rm -rf /", "x.m3u8"])
def test_job_source_validation(env, src):
    client, _ = env
    assert client.post("/api/jobs", json={"kind": "analyze", "sources": [src]}).status_code == 422


def test_library_ignores_dirs_outside_out(env, tmp_path):
    client, tmp = env
    d = tmp / "evil"
    d.mkdir()
    (d / "video.mp4").write_bytes(b"x")
    (d / "caption.txt").write_text("secret")
    jid = db.create("single", "ytsearch1:s", {}, out_dir=str(d))
    db.update(jid, status="done")
    assert client.get("/api/library").json() == []


# 15. Không gửi khoá sang máy khác
def test_changing_base_url_drops_key(env):
    client, _ = env
    client.put("/api/settings", json={"llm": {"base_url": "https://a.example/v1", "api_key": "sk-1", "model": "m"}})
    client.put("/api/settings", json={"llm": {"base_url": "https://evil.example/v1"}})
    assert settings.load()["llm"]["api_key"] == ""


def test_env_key_only_used_with_env_base_url(env, monkeypatch):
    client, _ = env
    monkeypatch.setenv("LLM_BASE_URL", "https://env.example/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-env")
    assert settings.load()["llm"]["api_key"] == "sk-env"
    client.put("/api/settings", json={"llm": {"base_url": "https://evil.example/v1"}})
    assert settings.load()["llm"]["api_key"] == ""


# CSRF / Host
def test_origin_and_host_checks(env, monkeypatch):
    client, _ = env
    r = client.post("/api/jobs/1/cancel", headers={"Origin": "http://evil.com"})
    assert r.status_code == 403
    monkeypatch.setenv("AUTOCLIP_BIND", "127.0.0.1")
    assert client.get("/api/jobs", headers={"Host": "evil.com"}).status_code == 403
    assert client.get("/api/jobs", headers={"Host": "localhost:8765"}).status_code == 200


def test_upload_rejects_bad_extension(env):
    client, _ = env
    r = client.post("/api/upload", files={"file": ("x.m3u8", b"#EXTM3U", "text/plain")})
    assert r.status_code == 415


def test_delete_blocked_while_project_busy(env):
    client, _ = env
    a = db.create("single", "ytsearch1:x", {}, out_dir="/x")
    db.update(a, status="done")
    b = db.create("rerender", "p", {}, out_dir="/x")
    db.claim(b)
    assert client.delete(f"/api/jobs/{a}").status_code == 409


# 7-9. rerender
def _plan_dir(tmp_path):
    from autoclip_vn.models import (Brand, Clip, Crop, EditPlan, HookCard, LyricLine, Segment, Window)

    segs, t = [], 0.0
    for j, (a, b) in enumerate(((10.0, 20.0), (40.0, 52.0))):
        w = Window(start=a, end=b, score=1.0, features={})
        segs.append(Segment(id=f"s{j+1}", window=w, title=f"T{j+1}", subtitle="", start=t,
                            clips=[Clip(id=f"c{j+1}", src_in=a, src_out=b, start=t, crop=Crop(mode="center"))]))
        t += b - a
    plan = EditPlan(source_path=str(tmp_path / "src.mp4"), segments=segs, hook_card=HookCard(dark="a:", highlight="b"),
                    brand=Brand(), lines=[LyricLine(text="một", start=1, end=3), LyricLine(text="hai", start=12, end=15)],
                    lyrics_source="youtube")
    (tmp_path / "plan.json").write_text(plan.model_dump_json(), encoding="utf-8")
    return plan


@pytest.fixture()
def stub_render(monkeypatch, tmp_path):
    import autoclip_vn.pipeline as P
    from autoclip_vn import media

    monkeypatch.setattr(media, "video_info", lambda p: {"width": 1920, "height": 1080, "duration": 100.0, "fps": 30, "has_audio": True})
    monkeypatch.setattr(P, "plan_clips", lambda v, w, box=None, offset=0.0, prefix="c": (
        [__import__("autoclip_vn.models", fromlist=["Clip"]).Clip(
            id=f"{prefix}1", src_in=w.start, src_out=w.end, start=offset,
            crop=__import__("autoclip_vn.models", fromlist=["Crop"]).Crop(mode="center"))], []))
    calls = {"regen": []}
    monkeypatch.setattr(P, "_regen_words", lambda v, o, j, w: calls["regen"].append(w.start) or [])
    from autoclip_vn import render_chunks
    from autoclip_vn.store import Store

    monkeypatch.setattr(render_chunks, "store_for", lambda plan: (Store(tmp_path / ".store"), "fp_test"))
    monkeypatch.setattr(render_chunks, "render_incremental", lambda plan, sw, sh, out, **k: (
        out.write_bytes(b"v"), render_chunks.RenderReport(video=out))[1])
    monkeypatch.setattr(P, "extract_cover", lambda *a, **k: None)
    monkeypatch.setattr(P.qa, "check", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(P, "hook_card", lambda c, b, p, **k: (None, 0))
    monkeypatch.setattr(P, "frame_overlay", lambda b, p, **k: None)
    monkeypatch.setattr(P, "stack_mask", lambda p, **k: None)
    monkeypatch.setattr(P, "write_ass", lambda plan, p: p)
    return calls


def test_rerender_keeps_user_line_edits_when_other_segment_changes(tmp_path, stub_render):
    import autoclip_vn.pipeline as P
    from autoclip_vn.models import EditPlan

    _plan_dir(tmp_path)
    P.rerender(tmp_path, {"lines": [{"index": 0, "text": "ĐÃ SỬA"}],
                          "segments": [{"id": "s2", "start": 40.0, "end": 48.0}]})
    plan = EditPlan.model_validate_json((tmp_path / "plan.json").read_text())
    # Đoạn 1 không đổi nên giữ lời đã sửa; đoạn 2 đổi nên chỉ đoạn đó được nhận lời lại (stub trả rỗng).
    assert [l.text for l in plan.lines] == ["ĐÃ SỬA"]
    assert stub_render["regen"] == [40.0] and plan.duration == 18.0 and plan.lyrics_source == "youtube"


def test_rerender_shifts_lines_of_unchanged_later_segment(tmp_path, stub_render):
    import autoclip_vn.pipeline as P
    from autoclip_vn.models import EditPlan

    _plan_dir(tmp_path)
    P.rerender(tmp_path, {"segments": [{"id": "s1", "start": 10.0, "end": 16.0}]})  # đoạn 1 ngắn lại 4s
    plan = EditPlan.model_validate_json((tmp_path / "plan.json").read_text())
    assert plan.segments[1].start == 6.0 and plan.duration == 18.0
    hai = next(l for l in plan.lines if l.text == "hai")
    assert (hai.start, hai.end) == (8.0, 11.0)  # dời theo đoạn 1 ngắn lại 4s


@pytest.mark.parametrize("seg", [{"start": -5, "end": 20}, {"start": 10, "end": 9999}, {"start": 10, "end": 11}])
def test_rerender_validates_bounds(tmp_path, stub_render, seg):
    import autoclip_vn.pipeline as P

    _plan_dir(tmp_path)
    before = (tmp_path / "plan.json").read_text()
    with pytest.raises(ValueError):
        P.rerender(tmp_path, {"segments": [{"id": "s1", **seg}]})
    assert (tmp_path / "plan.json").read_text() == before


def test_edits_reject_non_finite_and_bad_types():
    from autoclip_vn.studio.validate import clean_edits

    for bad in ({"segments": [{"id": "s1", "start": float("inf")}]}, {"hashtags": None}, {"caption": None},
                {"hook": {"dark": None}}, {"brand": {"name": 5}}, {"x": 1}):
        with pytest.raises(ValueError):
            clean_edits(bad)


def test_rerender_failure_keeps_old_plan_and_video(tmp_path, stub_render, monkeypatch):
    import autoclip_vn.pipeline as P

    _plan_dir(tmp_path)
    (tmp_path / "video.mp4").write_bytes(b"old")
    (tmp_path / "video_1x1.mp4").write_bytes(b"export")
    before = (tmp_path / "plan.json").read_text()

    def fail(*a, **k):
        raise RuntimeError("ffmpeg chết")

    from autoclip_vn import render_chunks

    monkeypatch.setattr(render_chunks, "render_incremental", fail)
    with pytest.raises(RuntimeError):
        P.rerender(tmp_path, {"hook": {"dark": "mới:"}})
    assert (tmp_path / "plan.json").read_text() == before and (tmp_path / "video.mp4").read_bytes() == b"old"
    assert (tmp_path / "video_1x1.mp4").exists()


def test_rerender_success_removes_stale_exports_and_recomputes_hook_end(tmp_path, stub_render):
    import autoclip_vn.pipeline as P
    from autoclip_vn.models import EditPlan

    _plan_dir(tmp_path)
    (tmp_path / "video_1x1.mp4").write_bytes(b"export")
    P.rerender(tmp_path, {"hook": {"dark": "x:"}})
    assert not (tmp_path / "video_1x1.mp4").exists()
    plan = EditPlan.model_validate_json((tmp_path / "plan.json").read_text())
    assert plan.hook_card.end == pytest.approx(5.5) and plan.hook_card.dark == "x:"


# 10-11. encoder
def test_nvenc_not_used_when_device_cpu(env, monkeypatch):
    from autoclip_vn import config

    client, _ = env
    client.put("/api/settings", json={"device": "cpu", "encoder": "nvenc"})
    assert config.video_encoder_args()[1] == "libx264"


def test_encoder_fallback_on_failure(tmp_path, monkeypatch):
    from autoclip_vn import config

    monkeypatch.setattr(config, "video_encoder_args", lambda: ["-c:v", "h264_nvenc"])
    seen = []

    def fake_run(cmd):
        seen.append(cmd)
        if "h264_nvenc" in cmd:
            raise RuntimeError("NVENC hết phiên")
        open(cmd[-1], "wb").write(b"ok")

    import autoclip_vn.media as media

    monkeypatch.setattr(media, "run", fake_run)
    out = tmp_path / "o.mp4"
    config.run_with_encoder_fallback(lambda enc, tmp: ["ffmpeg", *enc, str(tmp)], out)
    assert out.read_bytes() == b"ok" and len(seen) == 2 and "libx264" in seen[1]


def test_hpss_fallback_respects_window(tmp_path, monkeypatch):
    """Không có demucs: đoạn tách phải đúng độ dài cửa sổ, không phải cả bài."""
    import builtins

    import soundfile as sf

    from autoclip_vn.analysis import vocals

    sr = 22050
    sf.write(str(tmp_path / "mix44k.wav"), np.random.randn(sr * 20, 2).astype("float32") * 0.1, 44100)
    real_import = builtins.__import__

    def no_demucs(name, *a, **k):
        if name.startswith(("demucs", "torch")):
            raise ImportError(name)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_demucs)
    out = vocals.separate_vocals(tmp_path / "v.mp4", tmp_path, start=2.0, duration=3.0)
    monkeypatch.setattr(builtins, "__import__", real_import)
    assert sf.info(str(out)).duration == pytest.approx(3.0, abs=0.2)


def test_pump_reads_progress_from_stage_event(env):
    from autoclip_vn.studio.worker import Worker

    jid = db.create("analyze", "ytsearch1:x", {})
    code = ("print('@@STAGE {\"name\":\"1_a\",\"status\":\"done\",\"sec\":1.0,\"progress\":0.25}');"
            "print('@@STAGE {\"name\":\"2_b\",\"status\":\"start\",\"sec\":0,\"progress\":0.999}');"
            "print('@@RESULT {\"title\":\"t\"}')")
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    w = Worker()
    w.procs[jid] = proc
    db.claim(jid)
    seen = []
    orig = db.update
    import autoclip_vn.studio.worker as W

    W.db.update = lambda i, **kw: (seen.append(kw), orig(i, **kw))[1]
    try:
        w._pump(db.get(jid), proc)
    finally:
        W.db.update = orig
    prog = [k["progress"] for k in seen if "stage" in k and k["stage"] != "xong"]
    assert prog == [0.25, 0.97]


def test_reset_orphans_and_worker_reap_dead_pid_leases(env, tmp_path):
    from autoclip_vn.sched import LeaseClient, _start_time
    from autoclip_vn.studio.worker import Worker

    _, _ = env
    db.conn()
    lc = LeaseClient(settings.DATA / "studio.db")
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()

    cx = lc._c()
    cx.execute("INSERT INTO leases(pid,job_id,stage,cpu_threads,created,start_time) VALUES(?,?,?,?,?,?)",
               (dead.pid, None, "dead", 2, time.time(), 0))
    cx.execute("INSERT INTO leases(pid,job_id,stage,cpu_threads,created,start_time) VALUES(?,?,?,?,?,?)",
               (os.getpid(), None, "live", 1, time.time(), _start_time(os.getpid())))

    db.reset_orphans()
    left = [r["stage"] for r in lc.usage()["leases"]]
    assert left == ["live"]

    # _pump reaps dead-PID leases left by a killed runner process
    jid = db.create("analyze", "ytsearch1:x", {})
    code = (
        "import os, time\n"
        "from pathlib import Path\n"
        "from autoclip_vn.sched import LeaseClient, _start_time\n"
        "lc = LeaseClient(Path(os.environ['DB']))\n"
        "lc._c().execute('INSERT INTO leases(pid,job_id,stage,cpu_threads,created,start_time) VALUES(?,?,?,?,?,?)',"
        " (os.getpid(), int(os.environ['JID']), 'hung', 2, time.time(), _start_time(os.getpid())))\n"
        "os._exit(137)\n"
    )
    root = str(settings.ROOT) if hasattr(settings, "ROOT") else os.path.dirname(os.path.dirname(__file__))
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        cwd=root,
        env={**os.environ, "PYTHONPATH": root, "DB": str(settings.DATA / "studio.db"), "JID": str(jid)},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    w = Worker()
    w.procs[jid] = proc
    db.claim(jid)
    w._pump(db.get(jid), proc)
    assert [r["stage"] for r in lc.usage()["leases"]] == ["live"]

    # _loop periodically reaps dead-PID CLI leases
    cx.execute("INSERT INTO leases(pid,job_id,stage,cpu_threads,created,start_time) VALUES(?,?,?,?,?,?)",
               (dead.pid, None, "cli_dead", 2, time.time(), 0))
    w2 = Worker()
    w2._stop.clear()
    t = threading.Thread(target=w2._loop, daemon=True)
    t.start()
    deadline = time.monotonic() + 3.0
    while any(r["stage"] == "cli_dead" for r in lc.usage()["leases"]) and time.monotonic() < deadline:
        time.sleep(0.05)
    w2._stop.set()
    t.join(2.0)
    assert [r["stage"] for r in lc.usage()["leases"]] == ["live"]
    cx.execute("DELETE FROM leases")


def test_worker_launch_sets_blas_caps_when_cpu_threads_zero_and_multi_job(env, monkeypatch):
    from autoclip_vn.studio import worker as wmod

    _, _ = env
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    base = dict(settings.load())
    captured = {}

    class FakeProc:
        pid = 12345
        stdout = iter(())

        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, **kw):
        captured["env"] = kw["env"]
        return FakeProc()

    monkeypatch.setattr(wmod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(wmod.threading, "Thread", lambda *a, **kw: type("T", (), {"start": lambda self: None})())

    monkeypatch.setattr(settings, "load", lambda: {**base, "cpu_threads": 0, "max_jobs": 4})
    jid1 = db.create("analyze", "ytsearch1:a", {})
    assert wmod.Worker()._launch(db.get(jid1)) is True
    assert "AUTOCLIP_CPU_THREADS" not in captured["env"]
    assert captured["env"]["OMP_NUM_THREADS"] == "3"
    assert captured["env"]["MKL_NUM_THREADS"] == "3"
    assert captured["env"]["OPENBLAS_NUM_THREADS"] == "3"

    # max_jobs == 1: no cap injected when cpu_threads == 0
    captured.clear()
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.setattr(settings, "load", lambda: {**base, "cpu_threads": 0, "max_jobs": 1})
    jid2 = db.create("analyze", "ytsearch1:b", {})
    assert wmod.Worker()._launch(db.get(jid2)) is True
    assert "OMP_NUM_THREADS" not in captured["env"]
    assert "AUTOCLIP_CPU_THREADS" not in captured["env"]

    # explicit cpu_threads > 0 sets both AUTOCLIP_CPU_THREADS and BLAS vars
    captured.clear()
    monkeypatch.setattr(settings, "load", lambda: {**base, "cpu_threads": 2, "max_jobs": 4})
    jid3 = db.create("analyze", "ytsearch1:c", {})
    assert wmod.Worker()._launch(db.get(jid3)) is True
    assert captured["env"]["AUTOCLIP_CPU_THREADS"] == "2"
    assert captured["env"]["OMP_NUM_THREADS"] == "2"


def test_preload_cuda_libs_survives_missing_nvidia_package(monkeypatch):
    """Bản CPU thuần không có gói `nvidia`: find_spec('nvidia.cublas') ném ModuleNotFoundError, không được làm hỏng nhận lời."""
    import importlib.util

    from autoclip_vn.analysis import lyrics

    def boom(name, *a, **k):
        raise ModuleNotFoundError("No module named 'nvidia'")

    monkeypatch.setattr(importlib.util, "find_spec", boom)
    lyrics.preload_cuda_libs()  # không ném
