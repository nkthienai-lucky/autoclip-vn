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
    p = gc.plan(s, o, 0, 30, busy_fps={"fp_r"}, leased_fps={"fp_l"}, protect={prot}, busy_out={out_busy},
                include_outputs=True)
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
    d = s / "fp_a" / "s" / "k"  # key chưa commit (không manifest)
    d.mkdir(parents=True)
    old_tmp = d / ".tmp-123"
    old_tmp.mkdir()
    (old_tmp / "f").write_bytes(b"x")
    part = d / ".manifest.9.part"
    part.write_text("x")
    young = d / ".tmp-5"
    young.mkdir()
    committed = art(s, "fp_b", "s", "k", age=100)  # artifact đã commit: không đụng tới tên tạm bên trong
    stale = committed / ".tmp-9"
    stale.mkdir()
    t = time.time() - 7200
    for p in (old_tmp / "f", old_tmp, part, stale):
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


def test_gc_lru_driven_by_store_hit_bump(roots):
    s, o = roots
    st = Store(s)
    keys = {}
    for name, age in (("a", 5), ("b", 4), ("c", 3)):
        def build(tmp):
            tmp.write_bytes(b"x" * (400 * MB // 100))
        fp = "fp_" + name
        keys[name] = st.get_or_build(fp, "s", 1, {"n": 1}, build, filename="f.bin").parent
        t = time.time() - age * DAY
        os.utime(keys[name] / "manifest.json", (t, t))
        os.utime(keys[name], (t, t))
        os.utime(keys[name] / "f.bin", (t, t))
    # cache hit on the oldest one bumps it
    st.get_or_build("fp_a", "s", 1, {"n": 1}, lambda t: pytest.fail("rebuilt"), filename="f.bin")
    assert time.time() - (keys["a"] / "manifest.json").stat().st_mtime < 60
    assert st.find("fp_b", "s", 1, {"n": 1}, "f.bin") is not None  # find also bumps
    t = time.time() - 4 * DAY
    os.utime(keys["b"] / "manifest.json", (t, t))
    budget = 3 * (4 * MB) / (1 << 30) - 0.0001
    p = gc.plan(s, o, budget, 0, **NONE)
    assert p == [keys["b"]]  # a was just used (protected+newest); b is least recently used among the rest


def mkdb():
    c = sqlite3.connect(":memory:")
    c.executescript("CREATE TABLE jobs (id INTEGER PRIMARY KEY, source TEXT, options TEXT DEFAULT '{}', "
                    "status TEXT, out_dir TEXT DEFAULT '', result TEXT DEFAULT '', started REAL, finished REAL, fp TEXT);")
    sched.ensure_schema(c)
    return c


def addjob(c, jid, source, status, fp=None, out_dir="", result=""):
    c.execute("INSERT INTO jobs(id,source,status,fp,out_dir,result) VALUES(?,?,?,?,?,?)",
              (jid, source, status, fp, out_dir, result))
    c.commit()


def test_gc_db_derived_active_sets(tmp_path):
    c = mkdb()
    src = tmp_path / "v.mp4"
    src.write_bytes(b"hello")
    from autoclip_vn.store import source_fingerprint
    fp = source_fingerprint(src)
    addjob(c, 1, str(src), "running", out_dir=str(tmp_path / "o1"))
    addjob(c, 2, "https://x/y", "queued")  # queued URL without fp: ignored
    addjob(c, 3, "u", "done", fp="fp_zz")
    c.execute("INSERT INTO leases(pid,job_id,stage,created) VALUES(1,3,'x',0)")
    a = gc.active_from_conn(c)
    assert fp in a.busy and "fp_zz" in a.leased and a.unknown == ""
    assert (tmp_path / "o1") in a.outs
    assert c.row_factory is None  # caller's connection untouched


def test_gc_url_job_protected_via_jobs_fp_real_db_rows(roots):
    s, o = roots
    c = mkdb()
    run = art(s, "fp_url", "s", "k", age=100 * DAY)
    free = art(s, "fp_free", "s", "k", age=100 * DAY)
    addjob(c, 1, "https://youtu.be/abc", "running", fp="fp_url")
    p = gc.plan(s, o, 0, 30, conn=c)  # no injected sets
    assert p == [free] and run.exists()


def test_gc_lease_maps_through_jobs_fp(roots):
    s, o = roots
    c = mkdb()
    leased = art(s, "fp_lease", "s", "k", age=100 * DAY)
    free = art(s, "fp_free", "s", "k", age=100 * DAY)
    addjob(c, 7, "https://x", "done", fp="fp_lease")
    c.execute("INSERT INTO leases(pid,job_id,stage,created) VALUES(1,7,'x',0)")
    assert gc.plan(s, o, 0, 30, conn=c) == [free] and leased.exists()


def test_gc_running_job_unknown_fp_fails_closed(roots):
    s, o = roots
    c = mkdb()
    art(s, "fp_a", "s", "k", age=100 * DAY)
    addjob(c, 1, "https://x/dl", "running", fp=None)
    p = gc.plan(s, o, 0, 30, conn=c)
    assert p == [] and "job #1" in p.reason


def test_gc_multi_fp_job_protects_every_source(roots):
    s, o = roots
    c = mkdb()
    a = art(s, "fp_a", "s", "k", age=100 * DAY)
    b = art(s, "fp_b", "s", "k", age=100 * DAY)
    free = art(s, "fp_free", "s", "k", age=100 * DAY)
    addjob(c, 1, "x", "running", fp="fp_a,fp_b")
    c.execute("INSERT INTO leases(pid,job_id,stage,created) VALUES(1,1,'x',0)")
    act = gc.active_from_conn(c)
    assert {"fp_a", "fp_b"} <= act.busy and {"fp_a", "fp_b"} <= act.leased and act.unknown == ""
    assert gc.plan(s, o, 0, 30, conn=c) == [free] and a.exists() and b.exists()


@pytest.mark.parametrize("bad", ["fp_a,", ",fp_b", "fp_a,,fp_b", "fp_a, fp_b"])
def test_gc_unreadable_fp_list_fails_closed(roots, bad):
    s, o = roots
    c = mkdb()
    art(s, "fp_a", "s", "k", age=100 * DAY)
    addjob(c, 1, "https://x", "running", fp=bad)
    p = gc.plan(s, o, 0, 30, conn=c)
    assert p == [] and "job #1" in p.reason


def test_gc_db_failure_fails_closed_and_no_db_limits(roots, tmp_path):
    s, o = roots
    art(s, "fp_old", "s", "k", age=100 * DAY)
    mid = art(s, "fp_mid", "s", "k", age=3 * DAY)
    broken = sqlite3.connect(":memory:")  # no jobs table
    with pytest.raises(gc.GcError):
        gc.plan(s, o, 0, 30, conn=broken)
    # --no-db: only things older than max(max_days,1 day) -> max_days=2 keeps nothing younger than 2d
    p = gc.plan(s, o, 0, 2, use_db=False)
    assert mid in p and len(p) == 2
    p = gc.plan(s, o, 0, 0, use_db=False)  # at least 1 day
    assert len(p) == 2
    p = gc.plan(s, o, 0, 10, use_db=False)
    assert [x.parent.parent.name for x in p] == ["fp_old"]


def test_gc_lease_appearing_after_plan_is_not_deleted(roots):
    s, o = roots
    c = mkdb()
    a = art(s, "fp_a", "s", "k", age=100 * DAY)
    b = art(s, "fp_b", "s", "k", age=100 * DAY)
    addjob(c, 1, "u", "done", fp="fp_a")
    plan = gc.plan(s, o, 0, 30, conn=c)
    assert set(plan) == {a, b}
    c.execute("INSERT INTO leases(pid,job_id,stage,created) VALUES(1,1,'x',0)")
    r = gc.apply(plan)
    assert a.exists() and not b.exists()
    assert r["deleted"] == 1 and len(r["skipped"]) == 1 and "now protected" in r["skipped"][0]


def test_gc_apply_skips_when_touched_after_plan(roots):
    s, o = roots
    a = art(s, "fp_a", "s", "k", age=100 * DAY)
    plan = gc.plan(s, o, 0, 30, **NONE)
    os.utime(a / "manifest.json")  # cache hit after planning
    r = gc.apply(plan)
    assert a.exists() and r["deleted"] == 0 and r["skipped"]


def test_gc_apply_rejects_symlinked_ancestor(roots, tmp_path):
    s, o = roots
    real = tmp_path / "elsewhere"
    victim = real / "s" / "k"
    victim.mkdir(parents=True)
    (victim / "f").write_text("x")
    (s / "fp_x").symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError):
        gc.apply([s / "fp_x" / "s" / "k"], store_root=s, out_root=o)
    assert (victim / "f").exists()


def test_gc_outputs_excluded_by_default_and_reconciled(roots):
    s, o = roots
    c = mkdb()
    out = outproj(o, "proj", age=100 * DAY)
    addjob(c, 5, "u", "done", out_dir=str(out))
    addjob(c, 6, "u", "done", out_dir=str(o / "other"))
    assert gc.plan(s, o, 0, 30, conn=c) == []
    plan = gc.plan(s, o, 0, 30, conn=c, include_outputs=True)
    assert plan == [out]
    r = gc.apply(plan)
    assert not out.exists() and r["reconciled"] == [5]
    assert c.execute("SELECT out_dir FROM jobs WHERE id=5").fetchone()[0] == ""
    assert c.execute("SELECT out_dir FROM jobs WHERE id=6").fetchone()[0] == str(o / "other")


def test_gc_symlink_child_in_out_root(roots, tmp_path):
    s, o = roots
    target = tmp_path / "precious"
    target.mkdir()
    (target / "f").write_bytes(b"x" * 5000)
    link = o / "lnk"
    link.symlink_to(target, target_is_directory=True)
    t = time.time() - 100 * DAY
    os.utime(link, (t, t), follow_symlinks=False)
    plan = gc.plan(s, o, 0, 30, include_outputs=True, **NONE)
    assert plan == [link]
    gc.apply(plan)
    assert not link.is_symlink() and (target / "f").exists()


def test_gc_hardlinks_not_double_counted_nor_freed(roots, tmp_path):
    s, o = roots
    outside = tmp_path / "work_copy.bin"
    outside.write_bytes(b"x" * (4 * MB))
    a = s / "fp_a" / "legacy"
    a.mkdir(parents=True)
    os.link(outside, a / "f.bin")  # nlink 2, one link outside the store
    (a / "manifest.json").write_text("{}")
    t = time.time() - 100 * DAY
    for p in (a / "f.bin", a / "manifest.json", a):
        os.utime(p, (t, t))
    # age-based: planned, but freeing reports 0 because another link survives
    r = gc.apply(gc.plan(s, o, 0, 30, **NONE))
    assert r["deleted"] == 1 and r["freed_bytes"] < 100 and outside.exists()
    # budget-based: an entry freeing nothing is not selected
    b = art(s, "fp_b", "legacy", "x", 4 * MB, age=100 * DAY)
    os.link(b / "a.bin", tmp_path / "ext.bin")
    assert gc.plan(s, o, 0.000001, 0, **NONE) == []
    # two units hardlinking one inode: freed once both go
    c = art(s, "fp_c", "s", "k1", 4 * MB, age=100 * DAY)
    d = art(s, "fp_c", "s", "k2", 0, age=100 * DAY)
    os.unlink(d / "a.bin")
    os.link(c / "a.bin", d / "a.bin")
    r = gc.apply([c, d], store_root=s, out_root=o)
    assert 4 * MB <= r["freed_bytes"] < 4 * MB + 100  # inode counted once


def test_engine_records_fp_on_job(tmp_path, monkeypatch):
    from autoclip_vn import engine
    from autoclip_vn.studio import db

    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(db, "_conn", None)
    jid = db.create("chorus", "https://x", {})
    engine._record_fp(jid, "fp_123")
    engine._record_fp(None, "fp_ignored")
    assert db.conn().execute("SELECT fp FROM jobs WHERE id=?", (jid,)).fetchone()[0] == "fp_123"
    monkeypatch.setattr(db, "_conn", None)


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


def test_gc_lease_without_job_fails_closed(roots):
    s, o = roots
    art(s, "fp_a", "s", "k", age=100 * DAY)
    c = mkdb()
    c.execute("INSERT INTO leases(pid,job_id,stage,created) VALUES(1,NULL,'x',0)")
    p = gc.plan(s, o, 0, 30, conn=c)
    assert p == [] and "lease không gắn job" in p.reason
    c2 = mkdb()
    c2.execute("INSERT INTO leases(pid,job_id,stage,created) VALUES(1,99,'x',0)")  # job row deleted
    p = gc.plan(s, o, 0, 30, conn=c2)
    assert p == [] and "lease không gắn job" in p.reason


def test_gc_apply_guard_fails_closed_on_jobless_lease(roots):
    s, o = roots
    c = mkdb()
    a = art(s, "fp_a", "s", "k", age=100 * DAY)
    plan = gc.plan(s, o, 0, 30, conn=c)
    assert plan == [a]
    c.execute("INSERT INTO leases(pid,job_id,stage,created) VALUES(1,NULL,'x',0)")
    r = gc.apply(plan)
    assert a.exists() and r["deleted"] == 0 and r["skipped"]


def test_gc_include_outputs_rejected_without_db(roots):
    s, o = roots
    with pytest.raises(ValueError):
        gc.plan(s, o, 0, 30, use_db=False, include_outputs=True)


def test_cli_include_outputs_with_no_db_errors(tmp_path):
    from typer.testing import CliRunner

    from autoclip_vn.cli import app

    r = CliRunner().invoke(app, ["gc", "--include-outputs", "--no-db", "--work-dir", str(tmp_path / "w"),
                                 "--out-dir", str(tmp_path / "o")])
    assert r.exit_code == 2 and "--no-db" in r.output


def test_gc_tmp_collected_even_without_limits(roots):
    s, o = roots
    d = s / "fp_a" / "s" / "k"
    d.mkdir(parents=True)
    part = d / ".manifest.1.part"
    part.write_text("x")
    t = time.time() - 7200
    os.utime(part, (t, t))
    art(s, "fp_b", "s", "k", age=100 * DAY)
    assert gc.plan(s, o, 0, 0, **NONE) == [part]


def test_gc_unreachable_budget_deletes_nothing(roots, tmp_path):
    s, o = roots
    outside = tmp_path / "big.bin"
    outside.write_bytes(b"x" * (8 * MB))
    legacy = s / "fp_a" / "legacy"
    legacy.mkdir(parents=True)
    os.link(outside, legacy / "f.bin")  # can never be freed
    (legacy / "manifest.json").write_text("{}")
    t = time.time() - 100 * DAY
    for p in (legacy / "f.bin", legacy / "manifest.json", legacy):
        os.utime(p, (t, t))
    keep = art(s, "fp_b", "s", "k", 1000, age=100 * DAY)
    p = gc.plan(s, o, 1 * MB / (1 << 30), 0, **NONE)  # budget 1 MB < 8 MB floor
    assert p == [] and keep.exists() and p.notes and "không đạt được" in p.notes[0]
    assert gc.plan(s, o, 0, 30, **NONE)  # age-based still works


def test_db_migration_tolerates_duplicate_column(tmp_path, monkeypatch):
    from autoclip_vn.studio import db

    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(db, "_conn", None)
    c = db.conn()
    cols = {r[1] for r in c.execute("PRAGMA table_info(jobs)")}
    assert {"pid", "fp"} <= cols
    monkeypatch.setattr(db, "_conn", None)
    db.conn()  # second open: no error
    monkeypatch.setattr(db, "_conn", None)


def test_gc_dead_pid_jobless_lease_ignored_while_live_fails_closed(roots):
    import subprocess
    import sys

    s, o = roots
    a = art(s, "fp_a", "s", "k", age=100 * DAY)
    dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
    dead_proc.wait()

    c = mkdb()
    c.execute("INSERT INTO leases(pid,job_id,stage,created,start_time) VALUES(?,NULL,'x',0,0)", (dead_proc.pid,))
    c.execute("INSERT INTO leases(pid,job_id,stage,created,start_time) VALUES(?,99,'x',0,0)", (dead_proc.pid,))
    act = gc.active_from_conn(c)
    assert act.unknown == ""
    assert gc.plan(s, o, 0, 30, conn=c) == [a]

    c.execute("INSERT INTO leases(pid,job_id,stage,created,start_time) VALUES(?,NULL,'x',0,?)",
              (os.getpid(), sched._start_time(os.getpid())))
    p = gc.plan(s, o, 0, 30, conn=c)
    assert p == [] and "lease không gắn job" in p.reason


def test_gc_uncommitted_key_dir_with_expired_tmp_not_double_subtracted(roots):
    s, o = roots
    d = s / "fp_a" / "s" / "k"  # key chưa commit (không manifest)
    d.mkdir(parents=True)
    old_tmp = d / ".tmp-1"
    old_tmp.mkdir()
    (old_tmp / "blob.bin").write_bytes(b"x" * (4 * MB))
    t_old = time.time() - 5 * DAY
    for p in (old_tmp / "blob.bin", old_tmp, d):
        os.utime(p, (t_old, t_old))

    b1 = art(s, "fp_b", "s", "k1", 4 * MB, age=3 * DAY)
    b2 = art(s, "fp_b", "s", "k2", 4 * MB, age=1 * DAY)

    plan = gc.plan(s, o, 5 * MB / (1 << 30), 0, **NONE)
    assert old_tmp in plan and b1 in plan and b2 not in plan
