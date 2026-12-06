"""Chạy 1 job trong tiến trình riêng (giải phóng VRAM khi xong, huỷ được bằng kill): python -m autoclip_vn.studio.runner <id>"""

from __future__ import annotations

import json
import sys
from pathlib import Path

if __name__ == "__main__":  # giới hạn luồng TRƯỚC các import nặng (numpy/torch/cv2 đọc biến môi trường lúc import)
    from ..threads import apply_thread_caps, configured

    apply_thread_caps(configured())

from .. import trace
from ..concepts import registry
from ..config import ROOT
from . import db

TERM_GRACE_S = 10.0  # sau SIGTERM: đợi bước đang chạy tối đa ngần này giây rồi thoát (server sẽ kill nếu quá hạn)

# Các giai đoạn theo thứ tự cho từng loại job: Tracer dùng làm kế hoạch để tính tiến độ.
STAGES: dict[str, list[str]] = {
    **{c.kind: list(c.stages) for c in registry.all_concepts()},
    "rerender": ["1_ap_chinh_sua", "2_do_hoa_sub", "3_khoi_video", "4_am_thanh", "5_ghep", "6_qa"],
    "export": ["1_xuat"],
    "proxy": ["1_proxy"],
}
# job "rerender" của dự án Đo nốt cao (không có khối/âm thanh riêng)
NOTCAO_RERENDER = ["1_ap_chinh_sua", "2_do_hoa_sub", "3_khoi_video", "6_qa"]
ENGINE_KINDS = tuple(c.kind for c in registry.all_concepts())


def _emit_stage(ev: trace.StageEvent, tracer: trace.Tracer) -> None:
    _emit("STAGE", {"name": ev.name, "status": ev.status, "sec": ev.seconds, "progress": round(tracer.progress(), 4)})


def _emit(tag: str, payload) -> None:
    print(f"@@{tag} {json.dumps(payload, ensure_ascii=False)}", flush=True)


BLUR_WARNING = "bố cục nền mờ — concept này chưa có bố cục riêng"


def run_export(out_dir: Path, ratios: list[str]) -> dict:
    """Xuất thêm tỉ lệ. Có plan.json: bố cục riêng từng tỉ lệ, render lũy tiến; Đo nốt cao có notcao_edit.json: bố
    cục Đo nốt cao theo tỉ lệ; còn lại: đặt video.mp4 lên nền mờ."""
    from .. import notcao_edit
    from .. import pipeline as P
    from .validate import clean_ratios

    ratios = clean_ratios(ratios)
    out_dir = Path(out_dir)
    with P.output_lock(out_dir):
        blur = False
        if (out_dir / "plan.json").is_file():
            files = P.export_plan_locked(out_dir, ratios)
        elif _is_notcao(out_dir):
            files = notcao_edit.export_locked(out_dir, ratios)
        else:
            blur, files = True, _export_blur(out_dir, ratios)
    res = {"out_dir": str(out_dir), "files": files, "file": files[0]["file"], "ratio": files[0]["ratio"]}
    if blur:
        res.update(layout="blur", warnings=[BLUR_WARNING])
    return res


def _export_blur(out_dir: Path, ratios: list[str]) -> list[dict]:
    """Đường cũ cho concept không có EditPlan. Người gọi giữ `output_lock`."""
    from .. import aspects, qa
    from .. import pipeline as P
    from ..config import run_with_encoder_fallback
    from ..editing import EditError
    from ..media import video_info

    src = out_dir / "video.mp4"
    if not src.is_file():
        raise EditError("Không còn video.mp4 để xuất; hãy tạo lại video từ nguồn")
    signature = P.source_signature(out_dir)
    duration = video_info(src)["duration"]
    done = []
    for ratio in ratios:
        a = aspects.get(ratio)
        w, h = a.w, a.h
        out = out_dir / P.ratio_file(ratio)
        fc = (f"[0:v]split[a][b];[a]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"
              f"boxblur=30:3,eq=brightness=-0.2:saturation=0.7[bg];[b]scale=-2:{h}:flags=lanczos[fg];"
              f"[bg][fg]overlay=(W-w)/2:0,format=yuv420p[v]")
        run_with_encoder_fallback(lambda enc, tmp, fc=fc: export_command(src, fc, enc, tmp), out)
        report = qa.check(out, duration, size=(w, h))
        P.record_export(out_dir, ratio, signature)
        done.append({"ratio": ratio, "file": out.name, "cached": False, "qa": report})
    return done


def _is_notcao(out_dir: Path) -> bool:
    from .. import notcao_edit

    return notcao_edit.path_of(out_dir).is_file() and not (Path(out_dir) / "plan.json").is_file()


def _rerender(job: dict, o: dict, tracer: trace.Tracer) -> dict:
    """Job render lại: nhánh theo file của dự án (plan.json hoặc notcao_edit.json)."""
    from .. import notcao_edit
    from .. import pipeline as P
    from .validate import clean_edits, clean_notcao_edits, clean_notcao_state, clean_ratios

    out_dir = Path(job["out_dir"])
    mark = None
    if "draft_rev" in o:  # render từ bản nháp: plan/artifact mới không phải thay đổi từ ngoài
        from . import drafts

        project = str(out_dir.resolve())

        def mark(data: bytes) -> None:
            drafts.mark_plan(project, drafts.plan_fp(data))

    if _is_notcao(out_dir):
        if "draft_rev" in o:
            edits = clean_notcao_state(o.get("edits", {}))
            del edits["kind"]
        else:
            edits = clean_notcao_edits(o.get("edits", {}))
        extra = clean_ratios(o.get("aspects", []), "aspects", allow_empty=True)
        return notcao_edit.rerender_notcao(out_dir, edits, ratios=("9:16", *extra), on_saved=mark)
    res = P.rerender(out_dir, clean_edits(o.get("edits", {})), on_plan=mark)
    if o.get("aspects"):  # xuất các tỉ lệ khác ngay sau bản 9:16, cùng tiến trình
        try:
            with tracer.stage("1_xuat"):
                res["exports"] = run_export(out_dir, o["aspects"])["files"]
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"Đã render xong bản 9:16 nhưng xuất tỉ lệ lỗi: {e}") from e
    return res


def export_command(src, fc: str, enc: list[str], tmp) -> list[str]:
    from ..threads import effective, ffmpeg_global_args, input_thread_args

    n = effective()
    return ["ffmpeg", "-y", "-v", "error", *ffmpeg_global_args(n), *input_thread_args(n), "-i", str(src), "-filter_complex", fc,
            "-map", "[v]", "-map", "0:a", *enc, "-c:a", "copy", "-movflags", "+faststart", str(tmp)]


def _install_term_handler(cancel) -> None:
    import os
    import signal
    import threading

    def on_term(signum, frame) -> None:
        cancel.set()
        t = threading.Timer(TERM_GRACE_S, lambda: os._exit(128 + signum))
        t.daemon = True
        t.start()

    for sig_name in ("SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, on_term)
            except (ValueError, OSError):
                pass


def _run_engine(job: dict, kind: str, source: str, o: dict) -> tuple[dict, str]:
    import os
    import threading

    from .. import engine

    cancel = threading.Event()
    _install_term_handler(cancel)
    default_work = os.getenv("AUTOCLIP_WORK", "").strip() or str(ROOT / "work")
    default_out = os.getenv("AUTOCLIP_OUT", "").strip() or str(ROOT / "out")
    raw = {**o, "work_dir": o.get("work_dir", default_work), "out_dir": o.get("out_dir", default_out)}
    res = engine.run_job(kind, source, raw, job_id=job["id"], cancel=cancel,
                         sink=lambda ev: _emit_stage(ev, trace.current()))
    mod = registry.module_of(kind)
    title = mod.job_title(res) if hasattr(mod, "job_title") else Path(res["out_dir"]).name
    return res, title


def main(job_id: int) -> int:
    job = db.get(job_id)
    if job is None:
        return 2
    kind, source, o = job["kind"], job["source"], dict(job["options"])
    plan = STAGES.get(kind)
    if kind == "rerender" and _is_notcao(Path(job["out_dir"])):
        plan = NOTCAO_RERENDER
    elif kind == "rerender" and o.get("aspects"):
        plan = [*plan, "1_xuat"]
    tracer = trace.Tracer(plan=plan)
    tracer.sink = lambda ev: _emit_stage(ev, tracer)
    trace.use(tracer)
    try:
        if kind in ENGINE_KINDS:
            res, title = _run_engine(job, kind, source, o)
        elif kind == "rerender":
            res = _rerender(job, o, tracer)
            title = Path(job["out_dir"]).name
        elif kind == "export":
            with tracer.stage("1_xuat"):
                res = run_export(Path(job["out_dir"]), o.get("ratios") or [o.get("ratio", "1:1")])
            title = Path(job["out_dir"]).name
        elif kind == "proxy":
            from ..proxy import proxy_for_project

            with tracer.stage("1_proxy"):
                proxy_for_project(Path(job["out_dir"]))
            res = {"out_dir": job["out_dir"], "ready": True}
            title = Path(job["out_dir"]).name
        else:
            raise ValueError(f"Loại job không hỗ trợ: {kind}")
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        _emit("ERROR", str(e) or e.__class__.__name__)
        return 1
    if not res.get("out_dir") and res.get("video"):
        res["out_dir"] = str(Path(res["video"]).parent)
    _emit("RESULT", {"title": title, **res})
    return 0


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    sys.exit(main(int(sys.argv[1])))
