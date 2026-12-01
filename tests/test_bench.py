import sys
import textwrap

from autoclip_vn import bench


def test_stage_bench_aggregates_tracer_timings():
    calls = []

    def fake(kind, source):
        calls.append((kind, source))
        return {"timings": {"a": 1.0, "b": 2.0}}

    r = bench.run_stage_bench("notcao", "x.mp4", repeats=3, runner=fake)
    assert r["stages"] == {"a": [1.0] * 3, "b": [1.0 * 2] * 3}
    assert r["total"] == [3.0] * 3
    assert len(calls) == 3


def test_concurrency_bench_counts_oom_markers(tmp_path):
    stub = tmp_path / "stub.py"
    stub.write_text(textwrap.dedent("""
        import sys
        jid = int(sys.argv[1])
        if jid == 1:
            print("torch.OutOfMemoryError: CUDA out of memory")
        print("ok")
    """))
    r = bench.run_concurrency_bench("chorus", ["a", "b"], 2, runner_cmd=[sys.executable, str(stub)])
    assert r["oom"] == 1
    assert len(r["per_job"]) == 2 and r["wall"] > 0


def test_gpu_info_degrades_without_nvml(monkeypatch):
    monkeypatch.setattr(bench, "_free_vram_mb", lambda: None)
    assert bench.gpu_status()["gpu_busy"] is None
    monkeypatch.setattr(bench, "_free_vram_mb", lambda: 500)
    assert bench.gpu_status()["gpu_busy"] is True
    monkeypatch.setattr(bench, "_free_vram_mb", lambda: 9000)
    assert bench.gpu_status()["gpu_busy"] is False


def test_yunet_uses_ensure_model_and_never_globs(monkeypatch, tmp_path):
    from pathlib import Path

    from autoclip_vn.analysis import faces

    fake = tmp_path / "fake_yunet.onnx"
    used = []
    monkeypatch.setattr(faces, "ensure_model", lambda: used.append(fake) or fake)

    def boom(*a, **k):
        raise AssertionError("repo glob")
    monkeypatch.setattr(Path, "glob", boom)
    monkeypatch.setattr(Path, "rglob", boom)
    monkeypatch.setattr(bench, "_measure", lambda load, run: (load(), {"ok": True})[1])
    try:
        bench._measure_yunet()  # fake file is not a valid model: cv2 error is fine, glob error is not
    except AssertionError:
        raise
    except Exception:
        pass
    assert used == [fake]
