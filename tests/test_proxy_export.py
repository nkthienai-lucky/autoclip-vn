"""Xuất đa tỉ lệ, proxy xem thử (Range), thiếu artifact, hàng đợi cùng thư mục, CLI export/proxy."""

from __future__ import annotations

import contextvars
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from autoclip_vn import aspects, media, proxy, settings
from autoclip_vn.models import Brand, Clip, Crop, EditPlan, HookCard, Segment, Window
from autoclip_vn.store import Store, source_fingerprint
from autoclip_vn.studio import db, runner

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="cần ffmpeg")
BLUR_WARNING = "bố cục nền mờ — concept này chưa có bố cục riêng"
SRC_RGB = (96, 128, 160)


@pytest.fixture()
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path / "data")
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "data" / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "AUTOCLIP_TOKEN", "AUTOCLIP_BIND"):
        monkeypatch.delenv(k, raising=False)
    return tmp_path


@pytest.fixture()
def client(data, monkeypatch):
    from autoclip_vn.studio import app as appmod

    monkeypatch.setattr(appmod, "ROOT", data)
    appmod._fails.clear()
    return TestClient(appmod.app)  # không dùng `with` -> không bật worker nền


@pytest.fixture(scope="module")
def source_file(tmp_path_factory):
    if shutil.which("ffmpeg") is None:
        pytest.skip("cần ffmpeg")
    p = tmp_path_factory.mktemp("px") / "source.mp4"
    media.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=0x6080a0:s=1280x720:r=30:d=4",
               "-f", "lavfi", "-i", "sine=f=440:d=4", "-c:v", "libx264", "-preset", "ultrafast",
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(p)])
    return p


def _plan(src: Path) -> EditPlan:
    return EditPlan(source_path=str(src), brand=Brand(name="Kênh"),
                    hook_card=HookCard(dark="a:", highlight="b", end=0.5),
                    segments=[Segment(id="s1", window=Window(start=0.0, end=3.0, score=1), title="T", start=0.0,
                                      clips=[Clip(id="s1c1", src_in=0.0, src_out=3.0, start=0.0,
                                                  crop=Crop(mode="center"))])])


def _project(data: Path, src: Path | None, *, kind: str = "chorus", name: str = "du_an") -> tuple[int, Path]:
    d = (data / "out" / name).resolve()
    d.mkdir(parents=True)
    if src is not None:
        (d / "plan.json").write_text(_plan(src).model_dump_json(indent=2), encoding="utf-8")
    jid = db.create(kind, "ytsearch1:x", {}, out_dir=str(d))
    db.update(jid, status="done")
    return jid, d


@pytest.fixture()
def project(data, source_file):
    work = data / "work" / "v"
    work.mkdir(parents=True)
    src = work / "source.mp4"
    shutil.copy(source_file, src)
    jid, d = _project(data, src)
    return jid, d, src


@pytest.fixture()
def encodes(monkeypatch):
    """Ghi lại các lệnh ffmpeg có encode (hình hoặc tiếng); ghép -c copy không tính."""
    calls: list[list[str]] = []
    real = media.run

    def spy(cmd, **k):
        if cmd[0] == "ffmpeg" and ("-c:v" in cmd or "-c:a" in cmd and "-vn" in cmd):
            calls.append(cmd)
        return real(cmd, **k)

    monkeypatch.setattr(media, "run", spy)
    return calls


def _run_job(job_id: int) -> dict:
    assert contextvars.copy_context().run(runner.main, job_id) in (0, 1)
    return db.get(job_id)


def _frame(video: Path, at: float, w: int, h: int) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{at}", "-i", str(video), "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3).astype(int)


def _near(px: np.ndarray, rgb=SRC_RGB, tol: int = 14) -> bool:
    return bool(np.all(np.abs(px.reshape(-1, 3).mean(0) - rgb) <= tol))


def _exports(d: Path) -> dict:
    return json.loads((d / "exports.json").read_text(encoding="utf-8"))


# ---------- xuất đa tỉ lệ ----------
@needs_ffmpeg
def test_export_each_ratio_uses_own_layout(project):
    _, d, _ = project
    res = runner.run_export(d, ["4:5", "1:1", "16:9"])
    assert [f["ratio"] for f in res["files"]] == ["4:5", "1:1", "16:9"] and "layout" not in res
    assert set(_exports(d)) == {"4:5", "1:1", "16:9"}
    for item in res["files"]:
        a = aspects.get(item["ratio"])
        info = media.video_info(d / item["file"])
        assert item["file"] == f"video_{item['ratio'].replace(':', 'x')}.mp4"
        assert (info["width"], info["height"]) == (a.w, a.h)
        assert (item["qa"]["width"], item["qa"]["height"]) == (a.w, a.h)
        assert not [i for i in item["qa"]["issues"] if "Kích thước" in i]
        entry = _exports(d)[item["ratio"]]
        assert entry["file"] == item["file"] and entry["plan_hash"] and entry["built_at"] > 0
    f = _frame(d / "video_16x9.mp4", 2.0, 1920, 1080)
    assert _near(f[500:520, 100:140]) and _near(f[400:420, 1500:1540])  # nguồn phủ kín, không phải nền mờ tối
    gold = lambda r: int(((r[..., 0] > 150) & (r[..., 1] > 110) & (r[..., 0] - r[..., 2] > 50)).sum())  # noqa: E731
    assert gold(f[30:100, 30:100]) > 100  # logo góc trên trái (khung gọn)
    assert gold(f[30:130, 700:1220]) == 0  # không có hoạ tiết giữa mép trên
    assert not (d / "gfx").exists()  # đồ hoạ theo tỉ lệ vẽ ở thư mục tạm


@needs_ffmpeg
def test_export_twice_is_cached(project, encodes):
    _, d, _ = project
    first = runner.run_export(d, ["1:1"])
    assert encodes and first["files"][0]["cached"] is False
    encodes.clear()
    again = runner.run_export(d, ["1:1"])
    assert encodes == [] and again["files"][0]["cached"] is True and again["files"][0]["chunks"]["encoded"] == 0


@needs_ffmpeg
def test_export_after_rerender_marks_stale_and_removes_old_files(client, project):
    import autoclip_vn.pipeline as P

    jid, d, _ = project
    shutil.copy(project[2], d / "video.mp4")
    runner.run_export(d, ["1:1"])
    rows = {r["ratio"]: r for r in client.get(f"/api/projects/{jid}/aspects").json()}
    assert list(rows) == list(aspects.RATIOS)
    assert (rows["1:1"]["exists"], rows["1:1"]["stale"], rows["1:1"]["file"]) == (True, False, "video_1x1.mp4")
    assert (rows["9:16"]["exists"], rows["9:16"]["stale"], rows["9:16"]["file"]) == (True, False, "video.mp4")
    assert rows["16:9"]["exists"] is False and rows["16:9"]["stale"] is False and "file" not in rows["16:9"]
    assert (rows["4:5"]["w"], rows["4:5"]["h"], rows["4:5"]["layouts"]) == (1080, 1350, ["fill", "stack"])

    text = (d / "plan.json").read_text(encoding="utf-8")
    (d / "plan.json").write_text(text + "\n", encoding="utf-8")  # plan đổi, file cũ còn
    rows = {r["ratio"]: r for r in client.get(f"/api/projects/{jid}/aspects").json()}
    assert (rows["1:1"]["exists"], rows["1:1"]["stale"]) == (True, True)

    P.rerender(d, {"caption": "mới"})
    assert not (d / "video_1x1.mp4").exists()
    rows = {r["ratio"]: r for r in client.get(f"/api/projects/{jid}/aspects").json()}
    assert (rows["1:1"]["exists"], rows["1:1"]["stale"]) == (False, True)


@needs_ffmpeg
def test_export_missing_source_is_409(client, project):
    jid, d, src = project
    src.unlink()
    for r in (client.post(f"/api/projects/{jid}/export", json={"ratios": ["1:1"]}),
              client.post(f"/api/projects/{jid}/proxy"), client.get(f"/api/projects/{jid}/proxy.mp4")):
        assert r.status_code == 409 and "Nguồn đã bị dọn" in r.json()["detail"], r.text
    assert db.list_jobs(["queued"]) == []
    with pytest.raises(ValueError, match="Nguồn đã bị dọn"):
        runner.run_export(d, ["1:1"])
    assert not list(d.glob("video_*.mp4")) and not (d / "exports.json").exists()


def test_export_missing_plan_or_video_is_409(client, data):
    jid, d = _project(data, None, name="mat_plan")  # chorus phải có plan.json: không dựng bản nền mờ thay thế
    (d / "video.mp4").write_bytes(b"v")
    r = client.post(f"/api/projects/{jid}/export", json={"ratio": "1:1"})
    assert r.status_code == 409 and "plan.json" in r.json()["detail"]
    jid2, _ = _project(data, None, kind="toppeaks", name="mat_video")
    r = client.post(f"/api/projects/{jid2}/export", json={"ratio": "1:1"})
    assert r.status_code == 409 and "video.mp4" in r.json()["detail"]
    jid3, d3 = _project(data, None, name="plan_hong")
    (d3 / "plan.json").write_text("{", encoding="utf-8")
    assert client.post(f"/api/projects/{jid3}/export", json={}).status_code == 409
    assert db.list_jobs(["queued"]) == []


@needs_ffmpeg
def test_export_missing_store_rebuilds_chunks(project):
    _, d, src = project
    runner.run_export(d, ["1:1"])
    vchunk = src.parent.parent / ".store" / source_fingerprint(src) / "vchunk"
    assert vchunk.is_dir()
    shutil.rmtree(vchunk)
    res = runner.run_export(d, ["1:1"])
    assert res["files"][0]["cached"] is False and res["files"][0]["chunks"]["encoded"] > 0
    assert (d / "video_1x1.mp4").stat().st_size > 0


@needs_ffmpeg
def test_missing_gfx_is_regenerated(project):
    import autoclip_vn.pipeline as P

    _, d, _ = project
    P.rerender(d, {"caption": "x"})
    assert (d / "gfx" / "frame.png").is_file()
    for p in (d / "gfx").glob("*.png"):
        p.unlink()
    res = runner.run_export(d, ["1:1"])
    assert media.video_info(d / res["files"][0]["file"])["width"] == 1080
    shutil.rmtree(d / "gfx")
    P.rerender(d, {"caption": "y"})
    assert (d / "gfx" / "frame.png").is_file() and (d / "gfx" / "hook_card.png").is_file()


def test_rerender_graphics_follow_plan_aspect(data, monkeypatch):
    import autoclip_vn.pipeline as P
    from autoclip_vn import render_chunks

    src = data / "src.mp4"
    src.write_bytes(b"x")
    d = data / "out" / "vuong"
    d.mkdir(parents=True)
    (d / "plan.json").write_text(aspects.plan_for(_plan(src), "1:1").model_dump_json(), encoding="utf-8")
    seen = {}
    monkeypatch.setattr(media, "video_info",
                        lambda p: {"width": 1280, "height": 720, "duration": 4.0, "fps": 30, "has_audio": True})
    monkeypatch.setattr(render_chunks, "store_for", lambda plan: (Store(data / ".store"), "fp_t"))

    def fake(plan, sw, sh, out, **k):
        out.write_bytes(b"v")
        return render_chunks.RenderReport(video=out)

    monkeypatch.setattr(render_chunks, "render_incremental", fake)
    monkeypatch.setattr(P, "extract_cover", lambda *a, **k: None)
    monkeypatch.setattr(P.qa, "check", lambda *a, **k: seen.setdefault("size", k["size"]) and {"ok": True})
    for name in ("hook_card", "frame_overlay", "stack_mask"):
        monkeypatch.setattr(P, name, lambda *a, _n=name, **k: seen.setdefault(_n, k["aspect"].ratio))
    P.rerender(d, {"caption": "x"})
    assert seen == {"hook_card": "1:1", "frame_overlay": "1:1", "stack_mask": "1:1", "size": (1080, 1080)}


@needs_ffmpeg
def test_legacy_export_ratio_param(client, project):
    jid, d, _ = project
    assert not (d / "exports.json").exists()  # plan cũ chưa có exports.json
    assert all(not r["exists"] for r in client.get(f"/api/projects/{jid}/aspects").json())
    r = client.post(f"/api/projects/{jid}/export", json={"ratio": "16:9"})
    assert r.status_code == 200 and set(r.json()) == {"id"}
    assert db.get(r.json()["id"])["options"] == {"ratios": ["16:9"]}
    assert db.get(client.post(f"/api/projects/{jid}/export", json={}).json()["id"])["options"] == {"ratios": ["1:1"]}
    old = db.create("export", f"project:{jid}", {"ratio": "1:1"}, out_dir=str(d), parent=jid)  # job xếp từ bản cũ
    job = _run_job(old)
    assert (d / "video_1x1.mp4").exists() and set(_exports(d)) == {"1:1"}
    assert job["status"] == "queued"  # runner chạy trực tiếp: trạng thái do worker đặt


@needs_ffmpeg
def test_export_non_plan_project_flags_blur_layout(client, data, source_file):
    jid, d = _project(data, None, kind="toppeaks", name="top")
    shutil.copy(source_file, d / "video.mp4")
    assert client.post(f"/api/projects/{jid}/export", json={"ratios": ["1:1"]}).status_code == 200
    res = runner.run_export(d, ["1:1"])
    assert res["layout"] == "blur" and res["warnings"] == [BLUR_WARNING]
    info = media.video_info(d / "video_1x1.mp4")
    assert (info["width"], info["height"]) == (1080, 1080)
    assert (res["files"][0]["qa"]["width"], res["files"][0]["qa"]["height"]) == (1080, 1080)
    row = next(r for r in client.get(f"/api/projects/{jid}/aspects").json() if r["ratio"] == "1:1")
    assert (row["exists"], row["stale"]) == (True, False)
    (d / "video.mp4").write_bytes(b"khac")
    row = next(r for r in client.get(f"/api/projects/{jid}/aspects").json() if r["ratio"] == "1:1")
    assert row["stale"] is True


def test_export_rejects_9x16_and_unknown_ratio(client, data):
    src = data / "src.mp4"
    src.write_bytes(b"x")
    jid, d = _project(data, src)
    for body in ({"ratio": "9:16"}, {"ratio": "2:1"}, {"ratios": ["1:1", "9:16"]}, {"ratios": []},
                 {"ratios": "1:1"}, {"ratios": ["1:1"] * 4}, {"ratios": [1]}, {"ratio": None},
                 {"ratio": "1:1", "ratios": ["1:1"]}, {"la": 1}, {"ratios": ["../x"]}):
        r = client.post(f"/api/projects/{jid}/export", json=body)
        assert r.status_code == 422 and isinstance(r.json()["detail"], str), (body, r.text)
    for bad in ({"aspects": ["9:16"]}, {"aspects": "1:1"}, {"aspects": ["3:2"]}):
        assert client.post(f"/api/projects/{jid}/render", json=bad).status_code == 422, bad
    for bad in (["9:16"], [], "1:1"):
        with pytest.raises(ValueError, match="tỉ lệ"):
            runner.run_export(d, bad)
    assert db.list_jobs(["queued"]) == []


def test_render_with_aspects_exports_after_render(client, data, monkeypatch):
    import autoclip_vn.pipeline as P

    src = data / "src.mp4"
    src.write_bytes(b"x")
    jid, d = _project(data, src)
    order: list = []
    monkeypatch.setattr(P, "rerender", lambda out, edits, on_plan=None: order.append(("render", edits)) or
                        {"out_dir": str(out)})
    monkeypatch.setattr(runner, "run_export",
                        lambda out, ratios: order.append(("export", ratios)) or {"files": []})
    r = client.post(f"/api/projects/{jid}/render", json={"caption": "c", "aspects": ["1:1", "16:9", "1:1"]})
    assert r.status_code == 200
    _run_job(r.json()["id"])
    assert order == [("render", {"caption": "c"}), ("export", ["1:1", "16:9"])]
    plain = client.post(f"/api/projects/{jid}/render", json={"caption": "c"}).json()["id"]
    assert db.get(plain)["options"] == {"edits": {"caption": "c"}}


def test_second_render_waits_for_first(data, monkeypatch):
    from autoclip_vn.studio import worker as W

    out = str(data / "out" / "du_an")
    a = db.create("rerender", "project:1", {}, out_dir=out)
    b = db.create("export", "project:1", {"ratios": ["1:1"]}, out_dir=out)
    launched: list[int] = []

    def launch(self, job):
        if not db.claim(job["id"]):
            return False
        launched.append(job["id"])
        return True

    monkeypatch.setattr(W.Worker, "_launch", launch)
    monkeypatch.setattr(W, "max_jobs", lambda: 4)
    w = W.Worker()
    t = threading.Thread(target=w._loop, daemon=True)
    t.start()
    try:
        deadline = time.time() + 5
        while not launched and time.time() < deadline:
            time.sleep(0.05)
        time.sleep(1.3)
        assert launched == [a] and db.get(b)["status"] == "queued"
        db.update(a, status="done")
        deadline = time.time() + 5
        while len(launched) < 2 and time.time() < deadline:
            time.sleep(0.05)
        assert launched == [a, b]
    finally:
        w._stop.set()
        t.join(5)


# ---------- proxy ----------
def _fake_info(duration: float):
    return lambda p: {"width": 1280, "height": 720, "duration": duration, "fps": 30, "has_audio": True}


def test_proxy_single_flight(tmp_path, monkeypatch):
    src = tmp_path / "s.mp4"
    src.write_bytes(b"x")
    store = Store(tmp_path / ".store")
    calls: list = []

    def fake_run(cmd, **k):
        calls.append(cmd)
        time.sleep(0.3)
        Path(cmd[-1]).write_bytes(b"proxy")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(media, "video_info", _fake_info(60.0))
    monkeypatch.setattr(media, "run", fake_run)
    got: list[Path] = []
    ts = [threading.Thread(target=lambda: got.append(proxy.proxy_for(src, store, "fp_x"))) for _ in range(2)]
    [t.start() for t in ts]
    [t.join(10) for t in ts]
    assert len(calls) == 1 and len(got) == 2 and got[0] == got[1] and got[0].read_bytes() == b"proxy"
    cmd = calls[0]
    assert cmd[cmd.index("-vf") + 1] == "scale=-2:360,fps=15"
    for flag, val in (("-preset", "ultrafast"), ("-crf", "32"), ("-g", "15"), ("-b:a", "48k"), ("-ac", "1"),
                      ("-movflags", "+faststart")):
        assert cmd[cmd.index(flag) + 1] == val


def test_proxy_failure_leaves_nothing(tmp_path, monkeypatch):
    def boom(cmd, **k):
        Path(cmd[-1]).write_bytes(b"half")
        raise media.FFmpegError("No space left on device")

    monkeypatch.setattr(media, "run", boom)
    out = tmp_path / "p" / "proxy.mp4"
    with pytest.raises(media.FFmpegError):
        proxy.build_proxy(tmp_path / "s.mp4", out)
    assert list(out.parent.iterdir()) == []


def test_proxy_too_long_422(client, data, monkeypatch):
    src = data / "work" / "v" / "source.mp4"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"x")
    jid, _ = _project(data, src)
    monkeypatch.setattr(media, "video_info", _fake_info(30 * 60 + 1))
    r = client.post(f"/api/projects/{jid}/proxy")
    assert r.status_code == 422 and "nguồn dài quá 30 phút" in r.json()["detail"]
    with pytest.raises(ValueError, match="nguồn dài quá"):
        proxy.proxy_for(src, Store(data / "work" / ".store"), source_fingerprint(src))
    assert db.list_jobs(["queued"]) == []


def _ready_proxy(data: Path, body: bytes) -> tuple[int, Path]:
    """Dự án có proxy giả trong Store (không cần ffmpeg)."""
    src = data / "work" / "v" / "source.mp4"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"x")
    jid, _ = _project(data, src)
    p = Store(data / "work" / ".store").get_or_build(source_fingerprint(src), "proxy", proxy.PROXY_VERSION,
                                                     proxy.inputs(), lambda t: t.write_bytes(body),
                                                     filename="proxy.mp4")
    return jid, p


def test_proxy_range_206(client, data):
    body = bytes(range(256)) * 4
    jid, _ = _ready_proxy(data, body)
    url = f"/api/projects/{jid}/proxy.mp4"
    assert client.post(f"/api/projects/{jid}/proxy").json() == {"ready": True}
    r = client.get(url)
    assert r.status_code == 200 and r.content == body and r.headers["content-type"] == "video/mp4"
    assert r.headers["accept-ranges"] == "bytes"
    r = client.get(url, headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and r.headers["content-range"] == "bytes 0-99/1024" and r.content == body[:100]
    r = client.get(url, headers={"Range": "bytes=1000-999999"})
    assert r.status_code == 206 and r.headers["content-range"] == "bytes 1000-1023/1024" and r.content == body[1000:]
    r = client.get(url, headers={"Range": "bytes=-10"})
    assert r.status_code == 206 and r.content == body[-10:]
    r = client.get(url, headers={"Range": "bytes=-99999"})
    assert r.status_code == 206 and r.content == body
    for bad in ("bytes=1024-", "bytes=5000-6000", "bytes=9-3", "bytes=-0", "bytes=-", "bytes=", "bytes", "abc",
                "items=0-1", "bytes=a-b", "bytes=0-1,5-6", "bytes=--5", "bytes=0x1-2", "bytes=" + "9" * 5000 + "-"):
        r = client.get(url, headers={"Range": bad})
        assert r.status_code == 416 and r.headers["content-range"] == "bytes */1024", (bad[:30], r.status_code)


def test_proxy_not_built_404_and_job_is_reused(client, data, monkeypatch):
    src = data / "work" / "v" / "source.mp4"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"x")
    jid, d = _project(data, src)
    assert client.get(f"/api/projects/{jid}/proxy.mp4").status_code == 404
    monkeypatch.setattr(media, "video_info", _fake_info(60.0))
    first = client.post(f"/api/projects/{jid}/proxy").json()
    assert set(first) == {"id"} and client.post(f"/api/projects/{jid}/proxy").json() == first
    job = db.get(first["id"])
    assert (job["kind"], job["out_dir"]) == ("proxy", str(d)) and runner.STAGES["proxy"] == ["1_proxy"]

    def fake_run(cmd, **k):
        Path(cmd[-1]).write_bytes(b"proxy")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(media, "run", fake_run)
    _run_job(first["id"])
    assert client.get(f"/api/projects/{jid}/proxy.mp4").content == b"proxy"
    jid2, _ = _project(data, None, kind="toppeaks", name="khong_plan")
    assert client.post(f"/api/projects/{jid2}/proxy").status_code == 409


def test_proxy_symlink_outside_store_is_not_served(client, data):
    jid, p = _ready_proxy(data, b"proxy")
    secret = data / "bi_mat"
    secret.write_bytes(b"secret")
    p.unlink()
    p.symlink_to(secret)
    assert client.get(f"/api/projects/{jid}/proxy.mp4").status_code == 404


def test_new_endpoints_need_token_and_same_origin(client, data):
    jid, _ = _ready_proxy(data, b"proxy")
    for url in (f"/api/projects/{jid}/proxy", f"/api/projects/{jid}/export"):
        assert client.post(url, json={}, headers={"Origin": "http://evil.example"}).status_code == 403
    settings.save({"access_token": "bí mật"})
    for method, url in (("get", "/api/aspects"), ("get", f"/api/projects/{jid}/aspects"),
                        ("get", f"/api/projects/{jid}/proxy.mp4"), ("post", f"/api/projects/{jid}/proxy"),
                        ("post", f"/api/projects/{jid}/export")):
        assert getattr(client, method)(url).status_code == 401, url


def test_aspects_table_endpoint(client):
    rows = client.get("/api/aspects").json()
    assert rows == json.loads(json.dumps(aspects.to_public()))


@needs_ffmpeg
def test_proxy_dimensions_and_keyframes(source_file, tmp_path):
    out = proxy.proxy_for(source_file, Store(tmp_path / ".store"), "fp_real")
    info = media.video_info(out)
    assert (info["width"], info["height"]) == (640, 360) and round(info["fps"]) == 15 and info["has_audio"]
    frames = media.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=key_frame",
                        "-of", "csv=p=0", str(out)]).stdout.split()
    keys = [i for i, v in enumerate(frames) if v.startswith("1")]
    assert keys[0] == 0 and max(np.diff([*keys, len(frames)])) <= 15
    blob = out.read_bytes()
    assert blob.index(b"moov") < blob.index(b"mdat")  # faststart
    audio = next(s for s in media.probe(out)["streams"] if s["codec_type"] == "audio")
    assert (audio["codec_name"], audio["channels"]) == ("aac", 1)


# ---------- CLI ----------
def _cli(*args):
    from typer.testing import CliRunner

    from autoclip_vn.cli import app

    return contextvars.copy_context().run(CliRunner().invoke, app, list(map(str, args)))


@needs_ffmpeg
def test_cli_export_and_proxy(project):
    _, d, src = project
    r = _cli("export", d, "--ratio", "1:1", "--ratio", "16:9")
    assert r.exit_code == 0, r.output
    assert (d / "video_1x1.mp4").exists() and (d / "video_16x9.mp4").exists() and set(_exports(d)) == {"1:1", "16:9"}
    r = _cli("proxy", d)
    assert r.exit_code == 0, r.output
    assert proxy.find(src, Store(src.parent.parent / ".store"), source_fingerprint(src))
    for args in (("export", d), ("export", d, "--ratio", "9:16"), ("export", d / "khong", "--ratio", "1:1"),
                 ("proxy", d / "khong")):
        r = _cli(*args)
        assert r.exit_code != 0 and "Lỗi" in r.output, (args, r.output)
    src.unlink()
    r = _cli("proxy", d)
    assert r.exit_code != 0 and "Nguồn đã bị dọn" in r.output
