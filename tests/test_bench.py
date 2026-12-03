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


def test_d3_helpers_pick_cue_window_p95():
    from autoclip_vn.models import Brand, Clip, Crop, EditPlan, HookCard, LyricLine, Segment, Window
    from autoclip_vn.render_chunks import plan_chunks

    seg = Segment(id="s1", window=Window(start=10, end=40, score=1), title="T", start=0,
                  clips=[Clip(id="c1", src_in=10, src_out=40, start=0, crop=Crop(mode="center"))])
    plan = EditPlan(source_path="x.mp4", segments=[seg], hook_card=HookCard(dark="a", highlight="b", end=3),
                    brand=Brand(), lines=[LyricLine(text="đầu", start=0.5, end=2.5),
                                          LyricLine(text="vắt", start=9.0, end=12.0),
                                          LyricLine(text="giữa", start=14.0, end=16.0)])
    chunks = plan_chunks(plan)
    i = bench._pick_cue(plan, chunks)
    assert plan.lines[i].text == "giữa"  # trọn một khối, không phải khối đầu (thẻ hook)
    assert bench._overlapping(chunks, 9.0, 12.0) and len(bench._overlapping(chunks, 9.0, 12.0)) >= 1
    doc = {"timeline": [{"start": 10.0, "end": 40.0}, {"start": 60.0, "end": 90.0}]}
    a, b = bench._free_window(doc, 120.0, 8.0)
    assert b - a == 8.0 and (b <= 10 or a >= 40) and (b <= 60 or a >= 90) and b <= 119.5
    assert bench._p95([float(x) for x in range(1, 101)]) == 95.0


def test_d3_api_bench_measures_push_and_undo(tmp_path):
    from autoclip_vn import settings
    from autoclip_vn.models import Brand, Clip, Crop, EditPlan, Segment, Window

    before = settings.DATA
    seg = Segment(id="s1", window=Window(start=0, end=10, score=1), title="T", start=0,
                  clips=[Clip(id="c1", src_in=0, src_out=10, start=0, crop=Crop(mode="center"))])
    plan = EditPlan(source_path=str(tmp_path / "missing.mp4"), segments=[seg], brand=Brand(), caption="c")
    r = bench._api_bench(plan.model_dump_json().encode(), n=5)
    assert r["snapshots"] == 5 and r["undos"] == 5
    assert r["push_p95_ms"] > 0 and r["undo_p95_ms"] > 0
    assert r["stale_undo_status"] == 409
    assert settings.DATA == before  # vá tạm được trả lại
