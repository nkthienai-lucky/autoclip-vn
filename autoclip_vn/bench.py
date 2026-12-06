"""Bộ đo chuẩn: thời gian từng giai đoạn, đồng thời nhiều job, VRAM/thời gian từng mô hình."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from .config import ROOT

BENCH_DIR = ROOT / "docs" / "superpowers" / "bench"
MIN_FREE_VRAM_MB = 2048
OOM_RE = re.compile(r"out of memory|OutOfMemoryError", re.I)
MODEL_NAMES = ("demucs", "crepe_tiny", "crepe_full", "whisper_medium", "yunet")


# ---------- GPU ----------
def _free_vram_mb() -> int | None:
    """VRAM trống (MB) qua pynvml, rồi nvidia-smi; None nếu không đọc được."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            return int(pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).free // 2**20)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001
        pass
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, encoding="utf-8", errors="replace",
                                 timeout=10).stdout.split()
            return int(out[0])
        except Exception:  # noqa: BLE001
            return None
    return None


def _used_vram_mb() -> int | None:
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            return int(pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).used // 2**20)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001
        return None


def gpu_status() -> dict:
    free = _free_vram_mb()
    if free is None:
        return {"gpu_busy": None, "free_vram_mb": None}
    return {"gpu_busy": free < MIN_FREE_VRAM_MB, "free_vram_mb": free}


# ---------- stages ----------
def _default_runner(kind: str, source: str) -> dict:
    if kind == "notcao":
        from .highnote import HNOptions, make_highnote

        return make_highnote(source, HNOptions())
    from .pipeline import Options, make

    return make(source, Options(**({"segments": 1} if kind == "single" else {})))


def run_stage_bench(kind: str, source: str, repeats: int = 3,
                    runner: Callable[[str, str], dict] | None = None) -> dict:
    """Chạy job `repeats` lần, gộp result["timings"] theo tên giai đoạn."""
    runner = runner or _default_runner
    stages: dict[str, list[float]] = {}
    total: list[float] = []
    for _ in range(repeats):
        timings = runner(kind, source)["timings"]
        for name, sec in timings.items():
            stages.setdefault(name, []).append(float(sec))
        total.append(float(sum(timings.values())))
    return {"kind": kind, "source": source, "repeats": repeats, "stages": stages, "total": total, **gpu_status()}


# ---------- concurrency ----------
def run_concurrency_bench(kind: str, sources: list[str], max_jobs: int,
                          runner_cmd: list[str] | None = None) -> dict:
    """Chạy các job qua tiến trình runner thật (DB tạm), tối đa max_jobs song song."""
    runner_cmd = runner_cmd or [sys.executable, "-m", "autoclip_vn.studio.runner"]
    data = tempfile.mkdtemp(prefix="autoclip-bench-")
    env = {**os.environ, "AUTOCLIP_DATA": data}
    code = ("import sys,json;from autoclip_vn.studio import db;"
            "print(db.create(sys.argv[1], sys.argv[2], {}))")
    ids = [int(subprocess.run([sys.executable, "-c", code, kind, s], env=env, cwd=ROOT, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", check=True).stdout.strip().splitlines()[-1])
           for s in sources]

    def one(jid: int) -> tuple[float, bool]:
        t = time.perf_counter()
        p = subprocess.run([*runner_cmd, str(jid)], env=env, cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        return time.perf_counter() - t, bool(OOM_RE.search((p.stdout or "") + (p.stderr or "")))

    t0 = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=max(1, max_jobs)) as ex:
            res = list(ex.map(one, ids))
    finally:
        shutil.rmtree(data, ignore_errors=True)
    return {"kind": kind, "max_jobs": max_jobs, "wall": time.perf_counter() - t0,
            "per_job": [r[0] for r in res], "oom": sum(1 for r in res if r[1]), **gpu_status()}


# ---------- models ----------
def _measure(load: Callable[[], object], run: Callable[[object], None]) -> dict:
    import torch

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base = _used_vram_mb()
    t = time.perf_counter()
    m = load()
    load_s = time.perf_counter() - t
    t = time.perf_counter()
    run(m)
    run_s = time.perf_counter() - t
    peak = None
    if cuda:
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2**20
    after = _used_vram_mb()
    if after is not None and base is not None:
        peak = max(peak or 0.0, float(after - base))
    return {"load_s": round(load_s, 3), "peak_vram_mb": None if peak is None else round(peak, 1),
            "run_s": round(run_s, 3)}


def _measure_yunet() -> dict:
    import cv2
    import numpy as np

    from .analysis.faces import ensure_model

    path = ensure_model()
    img = np.zeros((360, 640, 3), np.uint8)

    def det(m):
        m.setInputSize((640, 360))
        m.detect(img)
    return _measure(lambda: cv2.FaceDetectorYN.create(str(path), "", (640, 360)), det)


def measure_models() -> dict:
    """Đo từng mô hình trên 10 giây âm thanh tổng hợp / 1 khung hình. Lỗi từng mô hình -> {"error": ...}."""
    import numpy as np

    sr = 16000
    audio = (np.random.RandomState(0).randn(sr * 10) * 0.1).astype("float32")

    def demucs():
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        wav = torch.from_numpy(np.stack([audio, audio]))[None]
        return _measure(lambda: get_model("htdemucs").to(dev).eval(),
                        lambda m: apply_model(m, wav.to(dev), device=dev, progress=False))

    def crepe(model):
        def f():
            import torch
            import torchcrepe

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            x = torch.from_numpy(audio)[None]
            return _measure(lambda: None, lambda _m: torchcrepe.predict(x, sr, 160, 50.0, 1100.0, model,
                                                                         batch_size=512, device=dev))
        return f

    def whisper():
        from faster_whisper import WhisperModel

        return _measure(lambda: WhisperModel("medium", device="auto"),
                        lambda m: list(m.transcribe(audio, language="vi")[0]))

    jobs = {"demucs": demucs, "crepe_tiny": crepe("tiny"), "crepe_full": crepe("full"),
            "whisper_medium": whisper, "yunet": _measure_yunet}
    out: dict = {}
    for name in MODEL_NAMES:
        try:
            out[name] = jobs[name]()
        except Exception as e:  # noqa: BLE001
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    return out


def write_result(name: str, data: dict) -> Path:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    p = BENCH_DIR / f"{name}.json"
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


# ---------- D3: chỉnh timeline + nhiều tỉ lệ ----------
def _du_mb(p: Path) -> float:
    """Dung lượng thật (MB) của cây thư mục; hardlink chỉ tính một lần."""
    seen: set[tuple[int, int]] = set()
    total = 0
    for f in Path(p).rglob("*"):
        try:
            st = f.lstat()
        except OSError:
            continue
        if f.is_file() and not f.is_symlink() and (st.st_dev, st.st_ino) not in seen:
            seen.add((st.st_dev, st.st_ino))
            total += st.st_size
    return round(total / 2**20, 1)


def _p95(xs: list[float]) -> float:
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))], 2) if s else 0.0


def _overlapping(chunks, t0: float, t1: float) -> set[int]:
    return {c.index for c in chunks if c.t0 < t1 and t0 < c.t1}


def _pick_cue(plan, chunks) -> int | None:
    """Cue nằm trọn trong một khối không phải khối đầu (khối đầu chứa thẻ hook), ưu tiên giữa video."""
    best = None
    for i, l in enumerate(plan.lines):
        idx = _overlapping(chunks, l.start, l.end)
        if len(idx) == 1 and 0 not in idx:
            d = abs((l.start + l.end) / 2 - plan.duration / 2)
            if best is None or d < best[0]:
                best = (d, i)
    return None if best is None else best[1]


def _free_window(doc: dict, src_dur: float, length: float) -> tuple[float, float]:
    """Cửa sổ nguồn `length` giây không chồng đoạn nào (ưu tiên sau đoạn cuối cùng của nguồn)."""
    used = sorted((s["start"], s["end"]) for s in doc["timeline"])
    cands = [used[-1][1] + 2.0, 5.0] + [b + 2.0 for _a, b in used]
    for a in cands:
        if a + length <= src_dur - 0.5 and all(a + length <= s or a >= e for s, e in used):
            return round(a, 3), round(a + length, 3)
    return 5.0, 5.0 + length  # không còn chỗ trống: cho chồng (chỉ cảnh báo)


def _api_bench(plan_json: bytes, n: int = 100) -> dict:
    """p95 PUT draft / POST undo qua FastAPI (TestClient) với `n` snapshot, DB + dự án tạm (không đụng out/ thật)."""
    from fastapi.testclient import TestClient

    from . import settings
    from .editing import plan_to_doc
    from .models import EditPlan
    from .studio import app as appmod
    from .studio import db

    tmp = Path(tempfile.mkdtemp(prefix="autoclip-d3api-"))
    saved = (settings.DATA, settings.SETTINGS_FILE, db._conn, appmod.ROOT)
    saved_env_out = os.environ.pop("AUTOCLIP_OUT", None)
    settings.DATA, settings.SETTINGS_FILE, db._conn, appmod.ROOT = tmp / "data", tmp / "data" / "settings.json", None, tmp
    try:
        d = (tmp / "out" / "p").resolve()
        d.mkdir(parents=True)
        (d / "plan.json").write_bytes(plan_json)
        jid = db.create("chorus", "bench", {}, out_dir=str(d))
        db.update(jid, status="done")
        c = TestClient(appmod.app)
        doc = plan_to_doc(EditPlan.model_validate_json(plan_json))
        rev = c.get(f"/api/projects/{jid}/draft").json()["rev"]
        push, undo = [], []
        for i in range(n):
            t = time.perf_counter()
            r = c.put(f"/api/projects/{jid}/draft", json={"state": {**doc, "caption": f"{doc['caption']} #{i}"},
                                                         "expect_rev": rev})
            push.append((time.perf_counter() - t) * 1000)
            r.raise_for_status()
            rev = r.json()["rev"]
        while True:
            t = time.perf_counter()
            r = c.post(f"/api/projects/{jid}/draft/undo", json={"expect_rev": rev})
            if r.status_code != 200:
                break
            undo.append((time.perf_counter() - t) * 1000)
            rev = r.json()["rev"]
        stale = c.post(f"/api/projects/{jid}/draft/undo", json={"expect_rev": 0}).status_code
        out = {"snapshots": n, "push_p95_ms": _p95(push), "undo_p95_ms": _p95(undo), "undos": len(undo),
               "stale_undo_status": stale}
        # proxy qua API: Range phải trả 206 (trình duyệt tua được)
        r = c.get(f"/api/projects/{jid}/proxy.mp4", headers={"Range": "bytes=0-1023"})
        out["proxy_range_status"] = r.status_code
        out["proxy_range_len"] = len(r.content)
        r = c.get(f"/api/projects/{jid}/proxy.mp4", headers={"Range": "bytes=-4096"})
        out["proxy_tail_status"] = r.status_code
        return out
    finally:
        if db._conn is not None:
            db._conn.close()
        if saved_env_out is not None:
            os.environ["AUTOCLIP_OUT"] = saved_env_out
        settings.DATA, settings.SETTINGS_FILE, db._conn, appmod.ROOT = saved
        shutil.rmtree(tmp, ignore_errors=True)


def _orphans(*roots: Path) -> list[str]:
    found = []
    for r in roots:
        for f in Path(r).rglob("*"):
            if ".part" in f.name or f.name.startswith((".gfx-", ".nc-")) or ".concat." in f.name:
                found.append(str(f))
    return found


def _ffmpeg_running() -> int:
    if shutil.which("pgrep") is None:
        return -1
    try:
        out = subprocess.run(["pgrep", "-x", "ffmpeg"], capture_output=True, text=True, encoding="utf-8",
                             errors="replace").stdout.split()
    except OSError:
        return -1
    return len(out)


def run_d3_bench(source: str, work_dir: Path, out_dir: Path, *, ratios: tuple[str, ...] = ("4:5", "1:1", "16:9"),
                 kind: str = "chorus", log: Callable[[str], None] = print) -> dict:
    """Nghiệm thu D3 trên một nguồn thật: job gốc, chuỗi chỉnh (mỗi bước là TOÀN BỘ tài liệu như Studio gửi),
    hoàn tác/làm lại, xuất lạnh/ấm, proxy, API nháp, gc. Đo thời gian thật; không hạ ngưỡng."""
    try:
        import resource
    except ImportError:
        resource = None  # type: ignore[assignment]

    from . import engine, gc as gcmod, pipeline, proxy, render_chunks
    from .editing import plan_to_doc
    from .media import video_info
    from .models import EditPlan
    from .studio.validate import clean_edits

    work_dir, out_dir = Path(work_dir), Path(out_dir)
    store_root = work_dir / ".store"
    res: dict = {"source": source, "kind": kind}
    t = time.perf_counter()
    job = engine.run_job(kind, source, {"work_dir": work_dir, "out_dir": out_dir})
    proj = Path(job["out_dir"])
    res["cold"] = {"seconds": round(time.perf_counter() - t, 1), "render_s": job["timings"].get("10_render"),
                   "timings": job["timings"], "qa": job["qa"], "out_dir": str(proj),
                   "store_mb": _du_mb(store_root)}
    log(f"job gốc: {res['cold']['seconds']} s (render {res['cold']['render_s']} s)")

    def plan() -> EditPlan:
        return EditPlan.model_validate_json((proj / "plan.json").read_text(encoding="utf-8"))

    src_dur = video_info(Path(plan().source_path))["duration"]
    edits: dict = {}
    history: list[dict] = [plan_to_doc(plan())]

    def step(name: str, doc: dict, *, expect: set[int] | None = None, record: bool = True) -> dict:
        t = time.perf_counter()
        r = pipeline.rerender(proj, clean_edits(doc))
        sec = round(time.perf_counter() - t, 2)
        p = plan()
        encoded = r["chunks"].get("encoded_idx")
        item = {"seconds": sec, "chunks_encoded": r["chunks"]["encoded"], "chunks_total": r["chunks"]["total"],
                "cached_audio": r["chunks"]["audio_cached"], "qa_ok": r["qa"]["ok"], "warnings": r["warnings"],
                "store_mb": _du_mb(store_root)}
        if encoded is not None:
            item["encoded_idx"] = encoded
        if expect is not None:
            item["expected_idx"] = sorted(expect)
        edits[name] = item
        if record:
            history.append(plan_to_doc(p))
        log(f"{name}: {sec} s, encode {item['chunks_encoded']}/{item['chunks_total']}")
        return item

    def doc() -> dict:
        return json.loads(json.dumps(history[-1]))

    d = doc()
    d["caption"] = (d["caption"] + " (sửa)").strip()
    step("caption_first", d)  # lần chỉnh đầu sau job gốc: job gốc render một lượt, chưa có khối trong kho
    d = doc()
    d["hashtags"] = [*d["hashtags"][:5], "#d3bench"]
    step("hashtag", d)
    d = doc()
    if d["hook"]:
        d["hook"]["highlight"] = (d["hook"]["highlight"] + " NGAY").strip()[:300]
        step("hook", d, expect={0})
    d, p = doc(), plan()
    i = _pick_cue(p, render_chunks.plan_chunks(p))
    chunks = render_chunks.plan_chunks(p)
    if i is not None:
        d["cues"][i]["text"] = d["cues"][i]["text"] + " (sửa)"
        step("cue", d, expect=_overlapping(chunks, p.lines[i].start, p.lines[i].end))
    elif len(chunks) > 2:  # nguồn không nhận được lời: thêm một câu vào giữa một khối giữa video
        c = chunks[len(chunks) // 2]
        a, b = round(c.t0 + 0.2 * (c.t1 - c.t0), 3), round(c.t0 + 0.8 * (c.t1 - c.t0), 3)
        d["cues"] = sorted([*d["cues"], {"start": a, "end": b, "text": "Câu lời thêm tay"}], key=lambda x: x["start"])
        step("cue_add", d, expect=_overlapping(chunks, a, b))
    d = doc()
    if len(d["timeline"]) >= 2:
        d["timeline"][1]["end"] = round(d["timeline"][1]["end"] - 2.0, 3)
        step("trim_seg2_end", d)
    d = doc()
    if len(d["timeline"]) < 8:
        a, b = _free_window(d, src_dur, 8.0)
        d["timeline"].append({"id": "new:them", "start": a, "end": b, "title": "", "subtitle": ""})
        step("add_segment_8s", d)
    # hoàn tác 3 lần (mỗi lần render trạng thái đã render trước đó) rồi làm lại một lần
    pos = len(history) - 1
    for k in range(1, 4):
        pos -= 1
        step(f"undo_{k}", json.loads(json.dumps(history[pos])), record=False)
    pos += 1
    step("redo", json.loads(json.dumps(history[pos])), record=False)

    res["edits"] = edits
    # gc: ngay sau chuỗi chỉnh (mọi thứ còn "vừa dùng") và giả lập 2 giờ sau với ngân sách bằng nửa kho
    store_mb = _du_mb(store_root)
    now_plan = gcmod.plan(store_root, out_dir, 0.001, 0)
    later = gcmod.plan(store_root, out_dir, store_mb / 2 / 1024, 0, now=time.time() + 7200)
    p = plan()
    in_use = render_chunks.plan_chunks(p)
    res["gc"] = {"store_mb": store_mb, "now_candidates": len(now_plan), "now_reason": now_plan.reason,
                 "later_candidates": len(later), "later_paths": [str(x) for x in later][:20]}
    gcmod.apply(now_plan)
    t = time.perf_counter()
    r = pipeline.rerender(proj, clean_edits(plan_to_doc(p)))
    res["gc"]["rerender_after_gc"] = {"seconds": round(time.perf_counter() - t, 2), "chunks": r["chunks"],
                                      "qa_ok": r["qa"]["ok"], "chunks_in_plan": len(in_use)}
    res["exports"] = {}
    for ratio in ratios:
        t = time.perf_counter()
        cold = pipeline.export_aspects(proj, [ratio])[0]
        cold_s = round(time.perf_counter() - t, 2)
        t = time.perf_counter()
        warm = pipeline.export_aspects(proj, [ratio])[0]
        warm_s = round(time.perf_counter() - t, 2)
        q = warm["qa"]
        res["exports"][ratio] = {"cold_s": cold_s, "warm_s": warm_s, "cold_chunks": cold["chunks"],
                                 "warm_chunks": warm["chunks"], "file": warm["file"],
                                 "qa": {k: q.get(k) for k in ("ok", "width", "height", "duration", "integrated_lufs",
                                                              "issues")}}
        log(f"xuất {ratio}: lạnh {cold_s} s, ấm {warm_s} s, QA {q.get('ok')}")
    q = json.loads((proj / "qa.json").read_text(encoding="utf-8"))
    res["exports"]["9:16"] = {"file": "video.mp4", "qa": {k: q.get(k) for k in ("ok", "width", "height", "duration",
                                                                                "integrated_lufs", "issues")}}
    t = time.perf_counter()
    px = proxy.proxy_for_project(proj)
    res["proxy"] = {"seconds": round(time.perf_counter() - t, 1), "mb": round(px.stat().st_size / 2**20, 1),
                    "info": video_info(px)}
    t = time.perf_counter()
    proxy.proxy_for_project(proj)
    res["proxy"]["warm_s"] = round(time.perf_counter() - t, 2)
    log(f"proxy: {res['proxy']['seconds']} s, {res['proxy']['mb']} MB")
    res["api"] = _api_bench((proj / "plan.json").read_bytes())
    log(f"API p95: push {res['api']['push_p95_ms']} ms, undo {res['api']['undo_p95_ms']} ms")

    res["orphans"] = _orphans(proj, store_root)
    res["ffmpeg_running"] = _ffmpeg_running()
    res["max_rss_mb"] = {"self": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
                         "children": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024)}
    return res


def run_d3_notcao_bench(source: str, work_dir: Path, out_dir: Path, *,
                        ratios: tuple[str, ...] = ("4:5", "1:1", "16:9"), log: Callable[[str], None] = print) -> dict:
    """Notcao: job gốc, đổi hook (panel phải dùng cache), đổi một nốt, dời cửa sổ 4 s, xuất các tỉ lệ."""
    from . import engine, notcao_edit
    from .studio.runner import run_export
    from .studio.validate import clean_notcao_edits

    work_dir, out_dir = Path(work_dir), Path(out_dir)
    res: dict = {"source": source, "kind": "notcao"}
    t = time.perf_counter()
    job = engine.run_job("notcao", source, {"work_dir": work_dir, "out_dir": out_dir})
    proj = Path(job["video"]).parent  # kết quả notcao không có out_dir
    res["cold"] = {"seconds": round(time.perf_counter() - t, 1), "timings": job["timings"], "qa": job["qa"],
                   "out_dir": str(proj), "artifact": notcao_edit.path_of(proj).is_file()}
    log(f"notcao job gốc: {res['cold']['seconds']} s, artifact {res['cold']['artifact']}")
    edits = {}

    def step(name: str, raw: dict) -> None:
        t = time.perf_counter()
        r = notcao_edit.rerender_notcao(proj, clean_notcao_edits(raw))
        edits[name] = {"seconds": round(time.perf_counter() - t, 2), "panel_cached": r["panel_cached"],
                       "qa_ok": r["qa"]["ok"], "peak": r["peak"], "warnings": r["warnings"], "timings": r["timings"]}
        log(f"notcao {name}: {edits[name]['seconds']} s, panel cache {r['panel_cached']}")

    d = notcao_edit.notcao_to_doc(notcao_edit.load(proj))
    step("hook", {"hook": (d["hook"] + " – sửa")[:300]})
    d = notcao_edit.notcao_to_doc(notcao_edit.load(proj))
    peak = notcao_edit.peak(notcao_edit.load(proj))
    ev = d["events"]
    j = next((k for k, e in enumerate(ev) if abs(e["start"] - peak.start) > 1e-6), None)
    if j is not None:
        ev[j] = {**ev[j], "midi": round(min(ev[j]["midi"] + 1.0, peak.midi - 0.5), 2)}
        step("note", {"events": ev})
    d = notcao_edit.notcao_to_doc(notcao_edit.load(proj))
    w = d["window"]
    shift = -4.0 if w["start"] >= 4.0 else 4.0
    step("window_shift_4s", {"window": {"start": round(w["start"] + shift, 3), "end": round(w["end"] + shift, 3)}})
    res["edits"] = edits
    t = time.perf_counter()
    ex = run_export(proj, list(ratios))
    res["exports"] = {"seconds": round(time.perf_counter() - t, 1),
                      "files": {f["ratio"]: {k: f["qa"].get(k) for k in ("ok", "width", "height", "duration",
                                                                         "integrated_lufs", "issues")}
                                for f in ex["files"]}}
    q = json.loads((proj / "qa.json").read_text(encoding="utf-8"))
    res["exports"]["files"]["9:16"] = {k: q.get(k) for k in ("ok", "width", "height", "duration", "integrated_lufs",
                                                             "issues")}
    res["orphans"] = _orphans(proj)
    return res
