"""Bản nháp server-side: snapshot toàn trạng thái, hoàn tác/làm lại, hai tab (khoá lạc quan `rev`), API, CLI."""

from __future__ import annotations

import contextvars
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from autoclip_vn import media, render_chunks, settings
from autoclip_vn.editing import plan_to_doc
from autoclip_vn.models import Brand, Clip, Crop, EditPlan, HookCard, LyricLine, Segment, Window
from autoclip_vn.store import Store, source_fingerprint
from autoclip_vn.studio import db, drafts

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path / "data")
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "data" / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "AUTOCLIP_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    return tmp_path


@pytest.fixture()
def client(data, monkeypatch):
    from autoclip_vn.studio import app as appmod

    monkeypatch.setattr(appmod, "ROOT", data)  # dự án giả nằm trong data/out, không đụng out/ thật
    appmod._fails.clear()
    return TestClient(appmod.app)  # không dùng `with` -> không bật worker nền


def _plan(src: str) -> EditPlan:
    segs, t = [], 0.0
    for j, (a, b) in enumerate(((10.0, 26.0), (40.0, 52.0))):
        segs.append(Segment(id=f"s{j + 1}", window=Window(start=a, end=b, score=1.0), title=f"T{j + 1}", start=t,
                            clips=[Clip(id=f"s{j + 1}c1", src_in=a, src_out=b, start=t, crop=Crop(mode="center"))]))
        t += b - a
    return EditPlan(source_path=src, segments=segs, hook_card=HookCard(dark="a:", highlight="b"), brand=Brand(),
                    lines=[LyricLine(text="một", start=1, end=3), LyricLine(text="hai", start=18, end=21)],
                    lyrics_source="youtube")


@pytest.fixture()
def project(data):
    d = (data / "out" / "du_an").resolve()
    d.mkdir(parents=True)
    plan = _plan(str(data / "src.mp4"))
    (d / "plan.json").write_text(plan.model_dump_json(), encoding="utf-8")
    jid = db.create("chorus", "ytsearch1:x", {}, out_dir=str(d))
    db.update(jid, status="done")
    return jid, d


@pytest.fixture()
def stub_render(monkeypatch, data):
    """Render lại không ffmpeg: chỉ giữ phần áp chỉnh sửa + ghi plan/video."""
    import autoclip_vn.pipeline as P

    monkeypatch.setattr(media, "video_info",
                        lambda p: {"width": 1920, "height": 1080, "duration": 100.0, "fps": 30, "has_audio": True})
    monkeypatch.setattr(P, "plan_clips", lambda v, w, box=None, offset=0.0, prefix="c": (
        [Clip(id=f"{prefix}1", src_in=w.start, src_out=w.end, start=offset, crop=Crop(mode="center"))], []))
    monkeypatch.setattr(P, "_regen_words", lambda v, o, j, w: [])
    monkeypatch.setattr(render_chunks, "store_for", lambda plan: (Store(data / ".store"), "fp_test"))
    calls: list[str] = []

    def fake(plan, sw, sh, out, **k):
        calls.append(k.get("ratio", "9:16"))
        out.write_bytes(b"v")
        return render_chunks.RenderReport(video=out)

    monkeypatch.setattr(render_chunks, "render_incremental", fake)
    monkeypatch.setattr(P, "extract_cover", lambda *a, **k: None)
    monkeypatch.setattr(P.qa, "check", lambda *a, **k: {"ok": True})
    for name in ("hook_card", "frame_overlay", "stack_mask"):
        monkeypatch.setattr(P, name, lambda *a, **k: None)
    monkeypatch.setattr(P, "write_ass", lambda plan, p: p)
    return calls


def _doc(caption: str) -> dict:
    return plan_to_doc(_plan("/x.mp4")) | {"caption": caption}


def _base() -> dict:
    return _doc("gốc")


# ---------- thư viện ----------
def test_push_undo_redo_roundtrip(data):
    p = "/p"
    v = drafts.get_view(p, _base)
    assert (v.rev, v.can_undo, v.can_redo, v.state["caption"]) == (0, False, False, "gốc")
    for i, name in enumerate(("a", "b", "c")):
        v = drafts.push(p, _doc(name), v.rev, label=name)
        assert (v.rev, v.can_undo, v.can_redo, v.label) == (i + 1, True, False, name)
    v = drafts.undo(p, v.rev)
    v = drafts.undo(p, v.rev)
    assert (v.state["caption"], v.can_undo, v.can_redo, v.rev) == ("a", True, True, 5)
    v = drafts.redo(p, v.rev)
    assert (v.state["caption"], v.label, v.rev) == ("b", "b", 6)
    v = drafts.push(p, _doc("d"), v.rev)
    assert (v.state["caption"], v.can_redo) == ("d", False)
    with pytest.raises(drafts.NothingToDo):
        drafts.redo(p, v.rev)
    assert drafts.undo(p, v.rev).state["caption"] == "b"  # "c" đã bị cắt khỏi đuôi redo
    # base() không bị gọi lại khi đã có lịch sử
    assert drafts.get_view(p, lambda: pytest.fail("không được gọi")).state["caption"] == "b"


def test_push_identical_state_is_noop(data):
    p = "/p"
    drafts.get_view(p, _base)
    v = drafts.push(p, _doc("a"), 0)
    same = drafts.push(p, json.loads(json.dumps(_doc("a"))), v.rev, label="khác nhãn")
    assert (same.rev, same.label) == (v.rev, "")
    assert drafts.undo(p, same.rev).state["caption"] == "gốc"
    # no-op không cắt đuôi redo
    cur = drafts.get_view(p, _base)
    assert drafts.push(p, _base(), cur.rev).can_redo


def test_undo_stale_rev_conflict(data):
    p = "/p"
    drafts.get_view(p, _base)
    drafts.push(p, _doc("A"), 0)
    drafts.push(p, _doc("B"), 1)  # tab B đã push
    for fn in (drafts.undo, drafts.redo):
        with pytest.raises(drafts.Conflict) as e:
            fn(p, 1)  # tab A còn rev cũ
        assert e.value.current.rev == 2 and e.value.current.state["caption"] == "B"
    assert drafts.get_view(p, _base).state["caption"] == "B"
    with pytest.raises(drafts.NothingToDo):
        drafts.redo(p, 2)


def test_concurrent_processes_only_one_wins(data):
    """Nhiều tiến trình cùng push một `rev`: đúng một thắng (so rev + ghi trong một giao dịch BEGIN IMMEDIATE)."""
    p = "/p"
    drafts.get_view(p, _base)
    go = data / "go"
    code = (
        "import sys,time,pathlib\n"
        "from autoclip_vn.studio import db,drafts\n"
        "db.conn()\n"
        "print('ready', flush=True)\n"
        "while not pathlib.Path(sys.argv[1]).exists(): time.sleep(0.005)\n"
        "try:\n"
        "    drafts.push('/p', {'caption': sys.argv[2]}, 0); print('ok')\n"
        "except drafts.Conflict: print('conflict')\n"
    )
    env = {**os.environ, "AUTOCLIP_DATA": str(settings.DATA)}
    procs = [subprocess.Popen([sys.executable, "-c", code, str(go), str(i)], cwd=ROOT, env=env,
                              stdout=subprocess.PIPE, text=True) for i in range(5)]
    for proc in procs:
        assert proc.stdout.readline().strip() == "ready"
    go.touch()
    got = [proc.communicate(timeout=60)[0].strip() for proc in procs]
    assert sorted(got) == ["conflict"] * 4 + ["ok"]
    assert drafts.get_view(p, _base).rev == 1


def test_concurrent_threads_only_one_wins(data):
    drafts.get_view("/p", _base)
    got: list[str] = []

    def work(i: int) -> None:
        try:
            drafts.push("/p", _doc(str(i)), 0)
            got.append("ok")
        except drafts.Conflict:
            got.append("conflict")

    ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sorted(got) == ["conflict"] * 7 + ["ok"]


# ---------- API ----------
def _url(jid: int, tail: str = "draft") -> str:
    return f"/api/projects/{jid}/{tail}"


def _put(client, jid, state, rev, **kw):
    return client.put(_url(jid), json={"state": state, "expect_rev": rev, **kw})


def _get(client, jid) -> dict:
    r = client.get(_url(jid))
    assert r.status_code == 200, r.text
    return r.json()


def test_two_tabs_conflict(client, project):
    jid, _ = project
    s = _get(client, jid)["state"]
    for rev in range(3):
        assert _put(client, jid, s | {"caption": f"v{rev}"}, rev).json()["rev"] == rev + 1
    a = _put(client, jid, s | {"caption": "tab A"}, 3, label="A")
    assert a.status_code == 200 and a.json()["rev"] == 4
    b = _put(client, jid, s | {"caption": "tab B"}, 3)
    assert b.status_code == 409
    assert b.json()["current"]["state"]["caption"] == "tab A" and b.json()["current"]["rev"] == 4
    assert "tab khác" in b.json()["detail"]
    u = client.post(_url(jid, "draft/undo"), json={"expect_rev": 3})
    assert u.status_code == 409 and u.json()["current"]["rev"] == 4
    ok = _put(client, jid, s | {"caption": "tab B"}, 4)
    assert ok.status_code == 200 and ok.json()["state"]["caption"] == "tab B" and ok.json()["rev"] == 5
    u = client.post(_url(jid, "draft/undo"), json={"expect_rev": 5})
    assert u.json()["state"]["caption"] == "tab A" and u.json()["can_redo"] is True
    r = client.post(_url(jid, "draft/redo"), json={"expect_rev": 6})
    assert r.json()["state"]["caption"] == "tab B"
    nothing = client.post(_url(jid, "draft/redo"), json={"expect_rev": 7})
    assert nothing.status_code == 400 and "làm lại" in nothing.json()["detail"]


def test_history_cap_and_size_limit(client, project):
    jid, d = project
    view = _get(client, jid)
    s = view["state"]
    for i in range(100):  # 1 gốc + 100 = 101 snapshot
        view = drafts.push(str(d), s | {"caption": f"c{i}"}, i).__dict__
    assert drafts.MAX_LOG == 100
    assert db.conn().execute("SELECT COUNT(*) FROM edit_log WHERE project=?", (str(d),)).fetchone()[0] == 100
    rev = view["rev"]
    for _ in range(99):
        v = drafts.undo(str(d), rev)
        rev = v.rev
    assert v.state["caption"] == "c0" and not v.can_undo  # snapshot gốc (cũ nhất) đã bị bỏ
    with pytest.raises(drafts.NothingToDo):
        drafts.undo(str(d), rev)
    big = s | {"cues": [{"start": i * 0.5, "end": i * 0.5 + 0.4, "text": "ế" * 300} for i in range(500)]}  # hợp lệ, > 256 KB
    assert len(json.dumps(big, ensure_ascii=False).encode()) > 300_000
    r = _put(client, jid, big, rev)
    assert r.status_code == 422 and "quá lớn" in r.json()["detail"]
    assert _get(client, jid)["rev"] == rev
    with pytest.raises(ValueError, match="quá lớn"):
        drafts.save_named(str(d), "to", big)
    with pytest.raises(ValueError, match="quá lớn"):
        drafts.push(str(d), big, rev)


def test_invalid_state_never_stored(client, project):
    jid, d = project
    s = _get(client, jid)["state"]
    seg = s["timeline"][0]
    bad = [
        s | {"timeline": [seg | {"id": f"new:{i}"} for i in range(9)]},
        s | {"timeline": [seg, seg]},  # id lặp
        s | {"timeline": [seg | {"end": seg["start"]}]},
        s | {"timeline": [seg | {"start": "10"}]},
        s | {"cues": [{"start": 3, "end": 1, "text": "x"}]},
        s | {"caption": "\ud800"},
        s | {"la": 1},
        s | {"brand": {}},
        {k: v for k, v in s.items() if k != "cues"},  # phải là tài liệu đầy đủ
        {"caption": "chỉ vá"},
        {},
    ]
    for state in bad:
        r = client.put(_url(jid), content=json.dumps({"state": state, "expect_rev": 0}),
                       headers={"content-type": "application/json"})
        assert r.status_code == 422, (state, r.text)
        assert isinstance(r.json()["detail"], str)
    nan = json.dumps({"state": s | {"timeline": [seg | {"start": float("nan")}]}, "expect_rev": 0})
    assert client.put(_url(jid), content=nan, headers={"content-type": "application/json"}).status_code == 422
    for body in ({"state": s}, {"state": s, "expect_rev": "0"}, {"state": s, "expect_rev": True},
                 {"state": s, "expect_rev": -1}, {"state": s, "expect_rev": 0, "label": "x" * 121},
                 {"state": s, "expect_rev": 0, "thua": 1}):
        assert client.put(_url(jid), json=body).status_code == 422, body
    after = _get(client, jid)
    assert after["rev"] == 0 and after["state"] == s and not after["can_undo"]
    assert db.conn().execute("SELECT COUNT(*) FROM edit_log").fetchone()[0] == 1
    assert _put(client, jid, s, 0).json()["rev"] == 0  # gửi lại đúng tài liệu GET: no-op


def test_draft_needs_plan(client, data):
    d = data / "out" / "khong_plan"
    d.mkdir(parents=True)
    jid = db.create("lyricvideo", "ytsearch1:x", {}, out_dir=str(d))
    assert client.get(_url(jid)).status_code == 409
    assert client.post(_url(jid, "draft/render"), json={"expect_rev": 0}).status_code == 409
    (d / "plan.json").write_text("{hỏng", encoding="utf-8")
    assert client.get(_url(jid)).status_code == 409
    assert client.get(_url(99999)).status_code == 404


def _run_job(jid: int) -> None:
    """Chạy job render đúng đường runner (trong context riêng để tracer không rò sang test khác)."""
    from autoclip_vn.studio import runner

    assert contextvars.copy_context().run(runner.main, jid) == 0


def test_history_survives_render(client, project, stub_render):
    jid, d = project
    first = _get(client, jid)
    original = first["state"]
    old = EditPlan.model_validate_json((d / "plan.json").read_text(encoding="utf-8"))
    edited = original | {"timeline": [original["timeline"][0]], "cues": original["cues"][:1], "caption": "mới"}
    assert _put(client, jid, edited, 0).json()["rev"] == 1

    stale = client.post(_url(jid, "draft/render"), json={"expect_rev": 0})
    assert stale.status_code == 409 and stale.json()["current"]["rev"] == 1
    job = client.post(_url(jid, "draft/render"), json={"expect_rev": 1}).json()
    queued = db.get(job["id"])
    assert queued["kind"] == "rerender" and queued["out_dir"] == str(d) and queued["parent"] == jid
    assert queued["options"] == {"edits": edited, "draft_rev": 1}
    _run_job(job["id"])
    assert [s.id for s in EditPlan.model_validate_json((d / "plan.json").read_text(encoding="utf-8")).segments] == ["s1"]

    after = _get(client, job["id"])  # job rerender cùng out_dir -> cùng lịch sử
    assert (after["rev"], after["can_undo"], after["state"]) == (1, True, edited)
    back = client.post(_url(jid, "draft/undo"), json={"expect_rev": 1}).json()
    assert back["state"] == original
    _run_job(client.post(_url(jid, "draft/render"), json={"expect_rev": back["rev"]}).json()["id"])
    new = EditPlan.model_validate_json((d / "plan.json").read_text(encoding="utf-8"))
    assert plan_to_doc(new) == original
    assert [(c.src_in, c.src_out, c.start) for c in new.clips] == [(c.src_in, c.src_out, c.start) for c in old.clips]


def test_named_drafts_crud_limits(client, project):
    jid, d = project
    s = _get(client, jid)["state"]
    url = _url(jid, "drafts")
    assert client.get(url).json() == []
    for bad in ("", "   ", "x" * 61, "a/b", "..", "dòng\nmới", 5):
        assert client.post(url, json={"name": bad, "state": s}).status_code == 422, bad
    assert client.post(url, json={"name": "hỏng", "state": s | {"timeline": []}}).status_code == 422
    assert client.post(url, json={"name": "bản 1", "state": s | {"caption": "một"}}).status_code == 200
    assert client.post(url, json={"name": "x" * 60, "state": s}).status_code == 200
    for i in range(48):
        drafts.save_named(str(d), f"n{i}", s)
    full = client.post(url, json={"name": "thứ 51", "state": s})
    assert full.status_code == 422 and "50" in full.json()["detail"]
    assert client.post(url, json={"name": "bản 1", "state": s | {"caption": "sửa"}}).status_code == 200  # ghi đè
    listed = client.get(url).json()
    assert len(listed) == 50 and set(listed[0]) == {"name", "updated"} and listed[0]["name"] == "bản 1"
    assert _get(client, jid)["named"] == listed and _get(client, jid)["rev"] == 0  # lưu tên không đụng lịch sử

    load = url + "/bản 1/load"
    r = client.post(load, json={"expect_rev": 0})
    assert r.status_code == 200 and r.json()["rev"] == 1 and r.json()["state"]["caption"] == "sửa"
    assert client.post(load, json={"expect_rev": 0}).status_code == 409
    assert client.post(url + "/không có/load", json={"expect_rev": 1}).status_code == 404
    assert client.post(_url(jid, "draft/undo"), json={"expect_rev": 1}).json()["state"] == s
    assert client.delete(url, params={"name": "bản 1"}).status_code == 200
    assert client.delete(url, params={"name": "bản 1"}).status_code == 404
    assert len(client.get(url).json()) == 49


def test_delete_job_with_files_purges_history(client, project):
    jid, d = project
    s = _get(client, jid)["state"]
    drafts.save_named(str(d), "giữ", s)
    drafts.get_view("/khac", _base)
    other = db.create("rerender", "project:x", {}, out_dir=str(d))
    assert client.delete(f"/api/jobs/{other}", params={"files": True}).status_code == 200  # không xoá file
    assert drafts.list_named(str(d))
    assert client.delete(f"/api/jobs/{jid}", params={"files": True}).status_code == 200
    assert not d.exists()
    for t in ("edit_head", "edit_log", "drafts"):
        assert db.conn().execute(f"SELECT COUNT(*) FROM {t} WHERE project=?", (str(d),)).fetchone()[0] == 0
    assert db.conn().execute("SELECT COUNT(*) FROM edit_head").fetchone()[0] == 1


def test_draft_endpoints_require_auth(client, project):
    jid, _ = project
    client.put("/api/settings", json={"access_token": "abc"})
    calls = [("GET", "draft"), ("PUT", "draft"), ("POST", "draft/undo"), ("POST", "draft/redo"),
             ("POST", "draft/render"), ("GET", "drafts"), ("POST", "drafts"), ("DELETE", "drafts?name=a"),
             ("POST", "drafts/a/load")]
    for method, tail in calls:
        assert client.request(method, _url(jid, tail), json={}).status_code == 401, (method, tail)
    assert client.get(_url(jid), headers={"authorization": "Bearer abc"}).status_code == 200


# ---------- CLI ----------
def _cli(*args):
    from typer.testing import CliRunner

    from autoclip_vn.cli import app

    return contextvars.copy_context().run(CliRunner().invoke, app, list(map(str, args)))


def test_cli_edit_applies_json(project, stub_render, data):
    _, d = project
    r = _cli("edit", d, "--print-doc")
    assert r.exit_code == 0, r.output
    doc = json.loads(r.stdout)
    assert doc == plan_to_doc(_plan(str(data / "src.mp4")))
    f = data / "edits.json"
    f.write_text(json.dumps(doc | {"caption": "từ CLI"}, ensure_ascii=False), encoding="utf-8")
    r = _cli("edit", d, "--edits", f, "--aspect", "1:1", "--aspect", "16:9")
    assert r.exit_code == 0, r.output
    assert EditPlan.model_validate_json((d / "plan.json").read_text(encoding="utf-8")).caption == "từ CLI"
    assert stub_render == ["9:16", "1:1", "16:9"]
    assert (d / "video_1x1.mp4").exists() and (d / "video_16x9.mp4").exists()
    assert "1_ap_chinh_sua" in r.output and "khối" in r.output

    before = (d / "plan.json").read_bytes()
    for text in ('{"la": 1}', "không phải json", '{"timeline": []}', "[1]"):
        f.write_text(text, encoding="utf-8")
        r = _cli("edit", d, "--edits", f)
        assert r.exit_code != 0 and "Lỗi" in r.output, (text, r.output)
    f.write_text('{"caption": "x"}', encoding="utf-8")
    for args in (("--edits", f, "--aspect", "9:16"), ("--edits", f, "--aspect", "2:1"), (),
                 ("--edits", data / "khong-co.json"), ("--edits", f, "--print-doc")):
        assert _cli("edit", d, *args).exit_code != 0, args
    assert _cli("edit", data / "khong-co", "--print-doc").exit_code != 0
    assert (d / "plan.json").read_bytes() == before and stub_render == ["9:16", "1:1", "16:9"]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="cần ffmpeg")
def test_export_aspects_real_ffmpeg(tmp_path):
    """Đường xuất tỉ lệ của CLI `edit --aspect` chạy thật trên nguồn tổng hợp 4 s."""
    import autoclip_vn.pipeline as P

    work = tmp_path / "work" / "v"
    work.mkdir(parents=True)
    src = work / "source.mp4"
    media.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=4", "-f", "lavfi",
               "-i", "sine=f=440:d=4", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-shortest", str(src)])
    assert source_fingerprint(src)
    d = tmp_path / "out"
    d.mkdir()
    plan = EditPlan(source_path=str(src), brand=Brand(name="Kênh"), hook_card=HookCard(dark="a:", highlight="b", end=1.0),
                    segments=[Segment(id="s1", window=Window(start=0.0, end=3.0, score=1), title="T", start=0.0,
                                      clips=[Clip(id="s1c1", src_in=0.0, src_out=3.0, start=0.0,
                                                  crop=Crop(mode="center"))])])
    (d / "plan.json").write_text(plan.model_dump_json(), encoding="utf-8")
    files = P.export_aspects(d, ["1:1"])
    assert [(f["ratio"], f["file"]) for f in files] == [("1:1", "video_1x1.mp4")]
    info = media.video_info(d / "video_1x1.mp4")
    assert (info["width"], info["height"]) == (1080, 1080)
    assert sorted(p.name for p in d.iterdir()) == [".locks", "exports.json", "plan.json", "video_1x1.mp4"]  # gfx tạm đã dọn
    assert P.export_aspects(d, ["1:1"])[0]["chunks"]["encoded"] == 0


# ---------- plan.json đổi bên dưới lịch sử ----------
def _write_plan(d, **changes) -> EditPlan:
    plan = EditPlan.model_validate_json((d / "plan.json").read_text(encoding="utf-8")).model_copy(update=changes)
    (d / "plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return plan


def test_cli_edit_then_get_pushes_undoable_snapshot(client, project, stub_render, data):
    jid, d = project
    original = _get(client, jid)["state"]
    assert _put(client, jid, original | {"caption": "nháp"}, 0).json()["rev"] == 1
    f = data / "edits.json"
    f.write_text('{"caption": "từ CLI"}', encoding="utf-8")
    assert _cli("edit", d, "--edits", f).exit_code == 0

    stale = _put(client, jid, original | {"caption": "tab cũ"}, 1)  # chưa GET: vẫn phải báo xung đột
    assert stale.status_code == 409 and stale.json()["current"]["state"]["caption"] == "từ CLI"
    v = _get(client, jid)
    assert (v["rev"], v["state"]["caption"], v["can_undo"]) == (2, "từ CLI", True)
    assert _get(client, jid)["rev"] == 2  # đồng bộ một lần
    back = client.post(_url(jid, "draft/undo"), json={"expect_rev": 2}).json()
    assert back["state"]["caption"] == "nháp" and back["rev"] == 3
    assert _get(client, jid)["rev"] == 3  # hoàn tác không bị plan đẩy đè lại


def test_fresh_make_into_same_out_dir_is_picked_up(client, project):
    jid, d = project
    original = _get(client, jid)["state"]
    _write_plan(d, caption="dựng lại từ đầu")
    v = _get(client, jid)
    assert (v["rev"], v["state"]["caption"]) == (1, "dựng lại từ đầu")
    assert client.post(_url(jid, "draft/render"), json={"expect_rev": 0}).status_code == 409
    assert client.post(_url(jid, "draft/undo"), json={"expect_rev": 1}).json()["state"] == original
    # plan.json viết lại khác byte nhưng cùng tài liệu với head: không tạo snapshot
    plan = EditPlan.model_validate_json((d / "plan.json").read_text(encoding="utf-8"))
    (d / "plan.json").write_text(plan.model_copy(update={"caption": original["caption"]}).model_dump_json(),
                                 encoding="utf-8")
    assert _get(client, jid)["rev"] == 2


def test_own_draft_render_does_not_bump(client, project, stub_render):
    jid, d = project
    s = _get(client, jid)["state"]
    # chồng lời + hashtag không '#': plan sau render khác tài liệu nháp, nhưng vẫn là render của chính nháp
    edited = s | {"hashtags": ["nhac"], "cues": [{"start": 1, "end": 4, "text": "a"}, {"start": 3, "end": 6, "text": "b"}]}
    assert _put(client, jid, edited, 0).json()["rev"] == 1
    job = client.post(_url(jid, "draft/render"), json={"expect_rev": 1}).json()
    assert _put(client, jid, edited | {"caption": "sửa tiếp khi đang chờ"}, 1).json()["rev"] == 2
    _run_job(job["id"])
    v = _get(client, jid)
    assert (v["rev"], v["state"]["caption"]) == (2, "sửa tiếp khi đang chờ")
    assert db.conn().execute("SELECT COUNT(*) FROM edit_log").fetchone()[0] == 3
    # đường render cũ (không qua nháp) là thay đổi từ ngoài
    legacy = client.post(f"/api/projects/{jid}/render", json={"caption": "đường cũ"}).json()
    _run_job(legacy["id"])
    v = _get(client, jid)
    assert (v["rev"], v["state"]["caption"]) == (3, "đường cũ")


def test_gc_removing_outputs_purges_drafts(data):
    from autoclip_vn import gc

    out = data / "out"
    gone, kept = out / "cu", out / "moi"
    for d in (gone, kept):
        d.mkdir(parents=True)
        (d / "video.mp4").write_bytes(b"x")
        drafts.get_view(str(d.resolve()), _base)
        drafts.save_named(str(d.resolve()), "n", _base())
    res = gc.apply([gone], out_root=out, conn=db.conn())
    assert res["deleted"] == 1 and not res["errors"]
    for t in ("edit_head", "edit_log", "drafts"):
        assert [r[0] for r in db.conn().execute(f"SELECT DISTINCT project FROM {t}")] == [str(kept.resolve())]


# ---------- khoá theo thư mục kết quả ----------
def _hold_lock(d: Path) -> subprocess.Popen:
    """Tiến trình khác giữ khoá render của d tới khi nhận một dòng trên stdin."""
    code = ("import sys\nfrom pathlib import Path\nfrom autoclip_vn.pipeline import output_lock\n"
            "with output_lock(Path(sys.argv[1])):\n    print('locked', flush=True); sys.stdin.readline()\n")
    p = subprocess.Popen([sys.executable, "-c", code, str(d)], cwd=ROOT, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "locked"
    return p


def test_render_and_export_wait_for_lock_held_elsewhere(client, project, stub_render, monkeypatch):
    import autoclip_vn.pipeline as P
    from autoclip_vn.studio import runner

    jid, d = project
    before = (d / "plan.json").read_bytes()
    holder = _hold_lock(d)
    try:
        monkeypatch.setattr(P, "LOCK_WAIT_S", 0.3)
        for call in (lambda: P.rerender(d, {"caption": "x"}), lambda: P.export_aspects(d, ["1:1"]),
                     lambda: runner.run_export(d, ["1:1"])):
            with pytest.raises(RuntimeError, match="đang được render"):
                call()
        assert (d / "plan.json").read_bytes() == before and stub_render == []
        assert _get(client, jid)["rev"] == 0  # đọc bản nháp không bị render đang chạy chặn

        monkeypatch.setattr(P, "LOCK_WAIT_S", 30.0)
        done = threading.Event()
        t = threading.Thread(target=lambda: (P.rerender(d, {"caption": "sau khi đợi"}), done.set()))
        t.start()
        assert not done.wait(0.7) and (d / "plan.json").read_bytes() == before
        holder.stdin.write("\n")
        holder.stdin.flush()
        t.join(30)
        assert done.is_set() and stub_render == ["9:16"]
    finally:
        holder.kill()
        holder.wait()


def test_draft_render_checks_total_and_cue_range(client, project):
    jid, _ = project
    s = _get(client, jid)["state"]
    seg = s["timeline"][0]
    long = s | {"timeline": [seg | {"id": f"new:{i}", "start": 0.0, "end": 101.0} for i in range(3)]}
    beyond = s | {"cues": [{"start": 20, "end": 40, "text": "quá cuối"}]}  # tổng 28 s
    rev = 0
    for state, word in ((long, "300"), (beyond, "ngoài độ dài")):
        rev = _put(client, jid, state, rev).json()["rev"]
        r = client.post(_url(jid, "draft/render"), json={"expect_rev": rev})
        assert r.status_code == 422 and word in r.json()["detail"], r.text
    assert not db.list_jobs(kinds=["rerender"])
