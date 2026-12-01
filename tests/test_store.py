import multiprocessing as mp
import os
import signal
import threading
from pathlib import Path

from autoclip_vn.store import Store, import_legacy, source_fingerprint


class FakeTracer:
    def __init__(self):
        self.hits = []

    def cached(self, name):
        self.hits.append(name)


def test_fingerprint_ignores_name_and_relative_path(tmp_path):
    data = os.urandom(5 * 1024 * 1024)
    a = tmp_path / "a.mp4"
    (tmp_path / "sub").mkdir()
    b = tmp_path / "sub" / "other_name.mp4"
    a.write_bytes(data)
    b.write_bytes(data)
    fa = source_fingerprint(a)
    assert fa == source_fingerprint(b)
    assert fa.startswith("fp_") and len(fa) == 19
    mid = len(data) // 2
    b.write_bytes(data[:mid] + bytes([data[mid] ^ 1]) + data[mid + 1:])
    assert source_fingerprint(b) != fa


def test_key_stable_and_sensitive():
    k = Store.key("shots", 1, start=1.001, end=2)
    assert k == Store.key("shots", 1, end=2, start=1.0)
    assert k != Store.key("shots", 2, start=1.0, end=2)
    assert k != Store.key("shots", 1, start=1.0, end=3)


def _proc_build(root, counter):
    def build(p):
        with open(counter, "a") as f:
            f.write("x\n")
        p.write_text("data")
    Store(Path(root)).get_or_build("fp_x", "s", 1, {"a": 1}, build, filename="o.txt")


def test_get_or_build_runs_once_across_threads_and_processes(tmp_path):
    root, counter = tmp_path / "st", tmp_path / "count"
    counter.write_text("")
    procs = [mp.get_context("spawn").Process(target=_proc_build, args=(str(root), str(counter))) for _ in range(2)]
    for p in procs:
        p.start()
    ts = [threading.Thread(target=_proc_build, args=(str(root), str(counter))) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts + procs:
        t.join()
    assert all(p.exitcode == 0 for p in procs)
    assert len(counter.read_text().split()) == 1


def _killed(root):
    def build(p):
        p.write_bytes(b"half")
        os.kill(os.getpid(), signal.SIGKILL)
    Store(Path(root)).get_or_build("fp_x", "s", 1, {}, build, filename="o.bin")


def test_killed_build_leaves_no_artifact(tmp_path):
    root = tmp_path / "st"
    p = mp.get_context("spawn").Process(target=_killed, args=(str(root),))
    p.start()
    p.join()
    assert p.exitcode == -signal.SIGKILL
    d = root / "fp_x" / "s" / Store.key("s", 1)
    assert not (d / "o.bin").exists() and not (d / "manifest.json").exists()
    out = Store(root).get_or_build("fp_x", "s", 1, {}, lambda t: t.write_bytes(b"full"), filename="o.bin")
    assert out.read_bytes() == b"full" and (d / "manifest.json").exists()


def test_cached_hit_calls_tracer(tmp_path):
    s, tr = Store(tmp_path), FakeTracer()
    for _ in range(2):
        s.get_or_build("fp_x", "shots", 1, {}, lambda t: t.write_text("1"), filename="a.txt", tracer=tr)
    assert tr.hits == ["shots"]


def test_import_legacy_counts_files(tmp_path):
    w = tmp_path / "work" / "vid"
    w.mkdir(parents=True)
    (w / "source.mp4").write_bytes(b"video")
    (w / "index.json").write_text("{}")
    (w / "vocals.wav").write_bytes(b"w")
    (w / "pitch_tiny.npz").write_bytes(b"n")
    st = Store(tmp_path / "store")
    assert import_legacy(w, st) == 3
    assert import_legacy(w, st) == 0
    fp = source_fingerprint(w / "source.mp4")
    assert (st.root / fp / "legacy" / "vocals.wav").read_bytes() == b"w"


def test_key_normalises_int_float_and_negative_zero():
    assert Store.key("s", 1, a=1) == Store.key("s", 1, a=1.0)
    assert Store.key("s", 1, a=0.0) == Store.key("s", 1, a=-0.0) == Store.key("s", 1, a=0)
    assert Store.key("s", 1, a=1.5) != Store.key("s", 1, a=1)


def test_key_accepts_inputs_named_stage_and_version(tmp_path):
    k = Store.key("s", 1, stage="x", version=9)
    assert k != Store.key("s", 1, stage="y", version=9)
    p = Store(tmp_path).get_or_build("fp_a", "s", 1, {"stage": "x", "version": 9},
                                     lambda t: t.write_text("v"), filename="o.txt")
    assert p.read_text() == "v"


def test_import_legacy_skips_part_source_and_takes_window_vocals(tmp_path):
    w = tmp_path / "work" / "vid"
    w.mkdir(parents=True)
    (w / "source.mp4.part").write_bytes(b"half")
    assert import_legacy(w, Store(tmp_path / "st")) == 0
    (w / "source.mp4").write_bytes(b"video")
    (w / "vocals_10.00_30.00.wav").write_bytes(b"w")
    assert import_legacy(w, Store(tmp_path / "st")) == 1


def test_find_only_committed(tmp_path):
    st = Store(tmp_path)
    assert st.find("fp_a", "s", 1, {"a": 1}, "o.txt") is None
    st.get_or_build("fp_a", "s", 1, {"a": 1}, lambda t: t.write_text("v"), filename="o.txt")
    assert st.find("fp_a", "s", 1, {"a": 1}, "o.txt").read_text() == "v"
