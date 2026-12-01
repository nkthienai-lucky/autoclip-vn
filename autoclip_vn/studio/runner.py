"""Chạy 1 job trong tiến trình riêng (giải phóng VRAM khi xong, huỷ được bằng kill): python -m autoclip_vn.studio.runner <id>"""

from __future__ import annotations

import json
import sys
from pathlib import Path

if __name__ == "__main__":  # giới hạn luồng TRƯỚC các import nặng (numpy/torch/cv2 đọc biến môi trường lúc import)
    from ..threads import apply_thread_caps, configured

    apply_thread_caps(configured())

from .. import trace
from ..config import ROOT
from . import db

ENGINE_KINDS = ("chorus", "single", "notcao", "analyze")
TERM_GRACE_S = 10.0  # sau SIGTERM: đợi bước đang chạy tối đa ngần này giây rồi thoát (server sẽ kill nếu quá hạn)

_MAKE = [*['1_nap_nguon', '2_phan_tich_nhac', '3_bo_vien_den', '4_lap_chi_muc_loi'],
         "5_chon_doan", "6_cat_canh_tim_mat", "7_loi_bai_hat", "8_llm_viet_chu", "9_do_hoa_sub", "10_render", "11_qa_bia"]
# Các giai đoạn theo thứ tự cho từng loại job: Tracer dùng làm kế hoạch để tính tiến độ.
STAGES: dict[str, list[str]] = {
    "chorus": _MAKE,
    "single": _MAKE,
    "notcao": [*['1_nap_nguon', '2_phan_tich_nhac', '3_bo_vien_den', '4_lap_chi_muc_loi'],
               "5_tach_giong", "6_do_cao_do", "7_chon_doan", "7b_do_lai_chinh_xac", "8_cat_canh_tim_mat", "9_llm",
               "10_ve_panel", "11_render", "12_qa_bia"],
    "rerender": ["1_ap_chinh_sua", "2_do_hoa_sub", "3_render", "4_qa"],
    "export": ["1_xuat"],
    "analyze": ['1_nap_nguon', '2_phan_tich_nhac', '3_bo_vien_den', '4_lap_chi_muc_loi'],
}


def _emit_stage(ev: trace.StageEvent, tracer: trace.Tracer) -> None:
    _emit("STAGE", {"name": ev.name, "status": ev.status, "sec": ev.seconds, "progress": round(tracer.progress(), 4)})


def _emit(tag: str, payload) -> None:
    print(f"@@{tag} {json.dumps(payload, ensure_ascii=False)}", flush=True)


def run_export(out_dir: Path, ratio: str) -> dict:
    from ..config import run_with_encoder_fallback

    dims = {"1:1": (1080, 1080), "16:9": (1920, 1080), "4:5": (1080, 1350)}
    if ratio not in dims:
        raise ValueError(f"Tỉ lệ không hỗ trợ: {ratio}")
    w, h = dims[ratio]
    out = out_dir / f"video_{ratio.replace(':', 'x')}.mp4"
    fc = (f"[0:v]split[a][b];[a]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"
          f"boxblur=30:3,eq=brightness=-0.2:saturation=0.7[bg];[b]scale=-2:{h}:flags=lanczos[fg];"
          f"[bg][fg]overlay=(W-w)/2:0,format=yuv420p[v]")
    src = out_dir / "video.mp4"
    run_with_encoder_fallback(lambda enc, tmp: export_command(src, fc, enc, tmp), out)
    return {"file": out.name, "ratio": ratio}


def export_command(src, fc: str, enc: list[str], tmp) -> list[str]:
    from ..threads import configured, ffmpeg_global_args, input_thread_args

    n = configured()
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

    signal.signal(signal.SIGTERM, on_term)


def _run_engine(job: dict, kind: str, source: str, o: dict) -> tuple[dict, str]:
    import threading

    from .. import engine

    cancel = threading.Event()
    _install_term_handler(cancel)
    raw = {**o, "work_dir": o.get("work_dir", str(ROOT / "work")), "out_dir": o.get("out_dir", str(ROOT / "out"))}
    res = engine.run_job(kind, source, raw, job_id=job["id"], cancel=cancel,
                         sink=lambda ev: _emit_stage(ev, trace.current()))
    if kind == "notcao":
        title = Path(res["video"]).parent.name
    elif kind == "analyze":
        title = res["title"]
    else:
        title = Path(res["out_dir"]).name
    return res, title


def main(job_id: int) -> int:
    job = db.get(job_id)
    if job is None:
        return 2
    kind, source, o = job["kind"], job["source"], dict(job["options"])
    tracer = trace.Tracer(plan=STAGES.get(kind))
    tracer.sink = lambda ev: _emit_stage(ev, tracer)
    trace.use(tracer)
    try:
        if kind in ENGINE_KINDS:
            res, title = _run_engine(job, kind, source, o)
        elif kind == "rerender":
            from .. import pipeline as P
            from .validate import clean_edits

            res = P.rerender(Path(job["out_dir"]), clean_edits(o.get("edits", {})))
            title = Path(job["out_dir"]).name
        elif kind == "export":
            with tracer.stage("1_xuat"):
                res = run_export(Path(job["out_dir"]), o.get("ratio", "1:1"))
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
    sys.exit(main(int(sys.argv[1])))
