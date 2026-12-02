import json
import os
import sqlite3
import time

import pytest

from autoclip_vn import gc, sched, settings
from autoclip_vn.store import Store, import_legacy

NONE = dict(busy_fps=set(), leased_fps=set(), busy_out=set())
DAY = 86400
MB = 1 << 20


def art(root, fp, stage, key, size=1000, age=3600 * 5):
    d = root / fp / stage / key
    d.mkdir(parents=True)
    (d / "a.bin").write_bytes(b"x" * size)
    (d / "manifest.json").write_text("{}")
    t = time.time() - age
    for p in (d / "a.bin", d / "manifest.json", d):
        os.utime(p, (t, t))
    return d


def outproj(out, name, size=1000, age=3600 * 5):
    d = out / name
    d.mkdir(parents=True)
    (d / "video.mp4").write_bytes(b"v" * size)
    t = time.time() - age
    os.utime(d / "video.mp4", (t, t))
    os.utime(d, (t, t))
    return d


@pytest.fixture
def roots(tmp_path):
    s, o = tmp_path / "store", tmp_path / "out"
    s.mkdir(), o.mkdir()
    return s, o


def test_gc_no_limits_empty_plan(roots):
    art(roots[0], "fp_a", "s", "k1", age=400 * DAY)
    assert gc.plan(*roots, 0, 0, **NONE) == []


def test_gc_respects_size_budget_lru_order(roots):
    s, o = roots
    old = art(s, "fp_a", "s", "k1", 400 * MB, age=3 * DAY)
    mid = art(s, "fp_b", "s", "k2", 400 * MB, age=2 * DAY)
    new = art(s, "fp_c", "s", "k3", 400 * MB, age=1 * DAY)
    # 1200 MB, budget ~0.8 GB -> must drop oldest only
    p = gc.plan(s, o, 0.8, 0, **NONE)
    assert p == [old]
    p = gc.plan(s, o, 0.4, 0, **NONE)
    assert p == [old, mid] and new not in p


def test_gc_never_deletes_leased_or_running_artifacts(roots):
    s, o = roots
    leased = art(s, "fp_l", "s", "k", age=100 * DAY)
    running = art(s, "fp_r", "s", "k", age=100 * DAY)
    prot = art(s, "fp_p", "s", "k", age=100 * DAY)
    free = art(s, "fp_f", "s", "k", age=100 * DAY)
    out_busy = outproj(o, "busy", age=100 * DAY)
    out_free = outproj(o, "free", age=100 * DAY)
    p = gc.plan(s, o, 0, 30, busy_fps={"fp_r"}, leased_fps={"fp_l"}, protect={prot}, busy_out={out_busy})
    assert set(p) == {free, out_free}


def test_gc_never_deletes_recent(roots):
    s, o = roots
    art(s, "fp_a", "s", "k", age=600)  # 10 min
    outproj(o, "x", age=600)
    assert gc.plan(s, o, 0.0000001, 1, **NONE) == []


def test_gc_max_days_boundary(roots):
    s, o = roots
    over = art(s, "fp_a", "s", "k", age=10 * DAY + 60)
    art(s, "fp_b", "s", "k", age=10 * DAY - 60)
    assert gc.plan(s, o, 0, 10, **NONE) == [over]


def test_gc_temp_dirs_collected_regardless_of_budget(roots):
    s, o = roots
    d = art(s, "fp_a", "s", "k", age=100)
    old_tmp = d / ".tmp-123"
    old_tmp.mkdir()
    (old_tmp / "f").write_bytes(b"x")
    part = d / ".manifest.9.part"
    part.write_text("x")
    young = d / ".tmp-5"
    young.mkdir()
    t = time.time() - 7200
    for p in (old_tmp / "f", old_tmp, part):
        os.utime(p, (t, t))
    p = gc.plan(s, o, 1, 0, **NONE)
    assert set(p) == {old_tmp, part}


def test_gc_default_is_dry_run_and_apply_deletes(roots, tmp_path):
    s, o = roots
    a = art(s, "fp_a", "stage", "k1", age=100 * DAY)
    b = art(s, "fp_a", "stage", "k2", age=100 * DAY)
    plan = gc.plan(s, o, 0, 30, **NONE)
    assert set(plan) == {a, b}
    assert a.exists() and b.exists()  # planning never deletes
    r = gc.apply(plan)
    assert r["deleted"] == 2 and r["freed_bytes"] >= 2000 and r["errors"] == []
    assert not (s / "fp_a").exists()  # empty parents removed
    assert s.exists()


def test_gc_apply_keeps_nonempty_parent(roots):
    s, o = roots
    a = art(s, "fp_a", "stage", "k1", age=100 * DAY)
    keep = art(s, "fp_a", "stage", "k2", age=60)
    gc.apply(gc.plan(s, o, 0, 30, **NONE))
    assert not a.exists() and keep.exists()


def test_gc_apply_refuses_outside_roots(roots, tmp_path):
    s, o = roots
    victim = tmp_path / "other"
    victim.mkdir()
    (victim / "f").write_text("x")
    plan = gc.plan(s, o, 0, 30, **NONE)
    plan.append(victim)
    with pytest.raises(ValueError):
        gc.apply(plan)
    assert (victim / "f").exists()
    with pytest.raises(ValueError):
        gc.apply([s / ".." / "other"], store_root=s, out_root=o)
    with pytest.raises(ValueError):
        gc.apply([s], store_root=s, out_root=o)  # the root itself


def test_gc_symlink_not_followed(roots, tmp_path):
    s, o = roots
    target = tmp_path / "precious"
    target.mkdir()
    (target / "f").write_bytes(b"x" * 5000)
    link = s / "fp_l" / "s" / "k"
    link.parent.mkdir(parents=True)
    link.symlink_to(target, target_is_directory=True)
    t = time.time() - 100 * DAY
    os.utime(link, (t, t), follow_symlinks=False)
    plan = gc.plan(s, o, 0, 30, **NONE)
    assert link in plan
    r = gc.apply(plan, store_root=s, out_root=o)
    assert not link.is_symlink() and (target / "f").exists()
    assert r["freed_bytes"] < 5000


def test_gc_symlink_inside_artifact_not_followed(roots, tmp_path):
    s, o = roots
    target = tmp_path / "precious"
    target.mkdir()
    (target / "f").write_text("x")
    d = art(s, "fp_a", "s", "k", age=100 * DAY)
    (d / "ln").symlink_to(target, target_is_directory=True)
    t = time.time() - 100 * DAY
    os.utime(d / "ln", (t, t), follow_symlinks=False)
    os.utime(d, (t, t))
    gc.apply(gc.plan(s, o, 0, 30, **NONE))
    assert not d.exists() and (target / "f").exists()


def test_gc_lru_uses_access_time_of_manifest(roots):
    s, o = roots
    a = art(s, "fp_a", "s", "k", 400 * MB, age=5 * DAY)
    b = art(s, "fp_b", "s", "k", 400 * MB, age=4 * DAY)
    t = time.time() - 3600 * 2  # a accessed recently (atime), mtime old
    os.utime(a / "manifest.json", (t, time.time() - 5 * DAY))
    assert gc.plan(s, o, 0.5, 0, **NONE) == [b]


def test_gc_db_derived_active_sets(tmp_path):
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript("CREATE TABLE jobs (id INTEGER PRIMARY KEY, source TEXT, options TEXT, status TEXT, "
                    "out_dir TEXT, result TEXT);")
    sched.ensure_schema(c)
    src = tmp_path / "v.mp4"
    src.write_bytes(b"hello")
    from autoclip_vn.store import source_fingerprint
    fp = source_fingerprint(src)
    c.execute("INSERT INTO jobs VALUES(1,?,'{}','running',?, '')", (str(src), str(tmp_path / "o1")))
    c.execute("INSERT INTO jobs VALUES(2,?,'{}','done','', '')", (str(src) + "x",))
    c.execute("INSERT INTO jobs VALUES(3,'u','{}','queued','','{\"fp\": \"fp_zz\"}')")
    c.execute("INSERT INTO leases(pid,job_id,stage,created) VALUES(1,3,'x',0)")
    busy, leased, outs = gc.active_from_conn(c)
    assert fp in busy and "fp_zz" in leased
    assert (tmp_path / "o1") in outs


def test_settings_retention_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    cfg = settings.load()
    assert cfg["retention_gb"] == 0 and cfg["retention_days"] == 0
    cfg = settings.save({"retention_gb": 50, "retention_days": 30})
    assert cfg["retention_gb"] == 50 and cfg["retention_days"] == 30
    for bad in ({"retention_gb": -1}, {"retention_gb": 100001}, {"retention_days": 3651}, {"retention_days": 1.5},
                {"retention_days": True}, {"retention_gb": "5"}):
        with pytest.raises(ValueError):
            settings.save(bad)


def _legacy_work(work, name, content=b"S" * 100):
    d = work / name
    d.mkdir(parents=True)
    (d / "source.mp4").write_bytes(content)
    (d / "index.json").write_text("{}")
    (d / "vocals.wav").write_bytes(b"w")
    return d


def test_migrate_idempotent(tmp_path):
    work = tmp_path / "work"
    _legacy_work(work, "a", b"A" * 100)
    _legacy_work(work, "b", b"B" * 100)
    (work / ".store").mkdir()
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript("CREATE TABLE jobs (id INTEGER PRIMARY KEY, source TEXT, options TEXT, status TEXT, "
                    "out_dir TEXT, result TEXT, started REAL, finished REAL);")
    sched.ensure_schema(c)
    c.execute("INSERT INTO jobs VALUES(1,'s','{}','done','',?,100,200)",
              (json.dumps({"timings": {"download": 1.5, "vocals": 20.0}}),))
    c.execute("INSERT INTO jobs VALUES(2,'s','{}','done','','{}',100,200)")  # no timings
    c.execute("INSERT INTO jobs VALUES(3,'s','{}','running','',?,100,NULL)", (json.dumps({"timings": {"x": 1}}),))
    r1 = gc.migrate(work, c)
    assert r1 == {"legacy_dirs": 2, "files": 4, "jobs": 1, "runs": 2}
    r2 = gc.migrate(work, c)
    assert r2 == {"legacy_dirs": 2, "files": 0, "jobs": 0, "runs": 0}
    rows = c.execute("SELECT stage,status,seconds,cached FROM runs WHERE job_id=1 ORDER BY id").fetchall()
    assert [(x[0], x[1], x[2], x[3]) for x in rows] == [("download", "done", 1.5, 0), ("vocals", "done", 20.0, 0)]
    assert c.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 2


def test_cli_gc_default_dry_run_then_apply(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from autoclip_vn.cli import app
    from autoclip_vn.studio import db

    monkeypatch.setattr(settings, "DATA", tmp_path / "data")
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "data" / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    work, out = tmp_path / "work", tmp_path / "out"
    a = art(work / ".store", "fp_a", "s", "k", age=100 * DAY)
    r = CliRunner().invoke(app, ["gc", "--max-days", "30", "--work-dir", str(work), "--out-dir", str(out)])
    assert r.exit_code == 0 and a.exists() and "--apply" in r.output
    r = CliRunner().invoke(app, ["gc", "--max-days", "30", "--apply", "--work-dir", str(work), "--out-dir", str(out)])
    assert r.exit_code == 0 and not a.exists()
    r = CliRunner().invoke(app, ["migrate", "--work-dir", str(work)])
    assert r.exit_code == 0 and "0 dòng runs" in r.output
    monkeypatch.setattr(db, "_conn", None)
