"""Động cơ chạy job dùng chung cho server, runner và CLI: dựng đồ thị bước của concept rồi chạy qua Graph
(song song, nhận biết tài nguyên, cache theo nội dung qua Store)."""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rich.console import Console

from . import ai_usage, settings, trace
from .config import force_cpu
from .graph import Ctx, Graph, Stage
from .models import MediaIndex, SourceInfo, Window, Word
from .res import Res
from .sched import LeaseClient
from .store import Store, import_legacy, source_fingerprint
from .threads import configured
from .trace import StageEvent, Tracer

console = Console()
INDEX_VERSION = 2  # cùng số phiên bản với MediaIndex.version
LYRICS_VERSION = 1


# ---------- tiện ích dùng chung cho các concept ----------
def cpu(n: int) -> Res:
    """Res chỉ CPU, kẹp theo ngân sách luồng của máy để máy ít nhân không bị ResourceError."""
    return Res(cpu_threads=max(1, min(n, (os.cpu_count() or 2) - 1)))


def render_res(parallel: int = 1) -> Callable[[Any], Res]:
    """Res cho bước mã hoá video (x264 trên CPU, NVENC trên GPU), quyết lúc chạy.

    Bước dựng nằm trên đường găng và chạy một mình, nhưng cấp 4 luồng làm x264 bỏ phí máy nhiều nhân (đo 1080x1920 veryfast,
    44 s: 4 luồng 17,8 s, 8 luồng 11,7 s, hơn 8 luồng không nhanh thêm). CPU: chia ngân sách luồng cho `parallel` bước
    dựng chạy cùng lúc (tối thiểu 4, tối đa 8) để không vượt số nhân; GPU: giữ 4 như trước.
    """
    def res(ctx: Any) -> Res:
        from .config import torch_device

        n = 4
        if torch_device() == "cpu":
            n = max(4, min(8, ((os.cpu_count() or 2) - 1) // max(1, parallel)))
        return Res(nvenc=1, cpu_threads=cpu(n).cpu_threads)

    return res


def cpu_variant(fn: Callable[[Ctx], Any]) -> Callable[[Ctx], Any]:
    """Bản CPU của bước GPU: torch_device() trả 'cpu' trong suốt lời gọi (Demucs/CREPE/Whisper chạy CPU)."""
    def run(ctx: Ctx) -> Any:
        with force_cpu():
            return fn(ctx)

    run.__name__ = getattr(fn, "__name__", "stage") + "_cpu"
    return run


def f3(x: float | None) -> str | None:
    """Số giây dạng chuỗi 3 chữ số: khoá Store làm tròn float 2 chữ số, quá thô cho biên đoạn."""
    return None if x is None else f"{float(x):.3f}"


def file_fp(path: str | Path | None) -> str:
    if not path or not Path(path).is_file():
        return ""
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:16]


def legacy_file(ctx: Ctx, name: str) -> Path | None:
    """Cache cũ (work/<id>/…): bản hardlink trong store/<fp>/legacy hoặc chính file trong work."""
    for p in (ctx.store.root / ctx.source_fp / "legacy" / name, ctx.work / name):
        if p.is_file() and (not name.endswith(".wav") or _wav_ok(p)):
            return p
    return None


def _wav_ok(p: Path) -> bool:
    """File wav cũ phải mở được và dài > 0 (file cụt do tiến trình bị giết thì bỏ)."""
    try:
        import soundfile as sf

        return sf.info(str(p)).duration > 0
    except Exception:  # noqa: BLE001
        return False


def link_or_copy(src: Path, dst: Path) -> None:
    from .store import _link_or_copy

    _link_or_copy(src, dst)


def cached_build(ctx: Ctx, stage: str, version: int, inputs: dict, filename: str,
                 build: Callable[[Path], bool | None]) -> tuple[Path, bool]:
    """Store.get_or_build; trả (đường dẫn, đã có sẵn). build trả False khi chỉ nạp từ cache cũ (không tính lại)."""
    computed: list[int] = []

    def b(tmp: Path) -> None:
        if build(tmp) is not False:
            computed.append(1)

    p = ctx.store.get_or_build(ctx.source_fp, stage, version, inputs, b, filename=filename)
    return p, not computed


def have(ctx: Ctx, stage: str, version: int, inputs: dict, filename: str, legacy_name: str | None = None) -> bool:
    if ctx.store.find(ctx.source_fp, stage, version, inputs, filename) is not None:
        return True
    return bool(legacy_name and legacy_file(ctx, legacy_name))


def mark_cached(ctx: Ctx, graph_name: str) -> None:
    ctx.cached.add(graph_name)


# ---------- bước chung: nạp nguồn + phân tích (index) ----------
_fp_lock = threading.Lock()


def _record_fp(job_id: int | None, fp: str) -> None:
    """Ghi vân tay nguồn vào jobs.fp ngay khi nạp xong (gc dựa vào đó để không xoá artifact đang dùng).
    Job nhiều nguồn (compare) cộng dồn, ngăn cách bằng dấu phẩy; job một nguồn giữ nguyên một vân tay."""
    if job_id is None:
        return
    try:
        from .studio import db

        with _fp_lock:
            cur = (db.get(job_id) or {}).get("fp") or ""
            fps = [x for x in cur.split(",") if x]
            if fp not in fps:
                db.update(job_id, fp=",".join([*fps, fp]))
    except Exception:  # noqa: BLE001 - chạy CLI không DB vẫn phải chạy được
        pass


def ingest_stage(ctx: Ctx):
    from .ingest import ingest

    tr = trace.current()
    report: dict = {}
    with tr.stage("1_nap_nguon"):
        info, work = ingest(ctx.source, Path(ctx.opts.work_dir), report)
    ctx.work, ctx.source_fp = work, info.fp
    _record_fp(ctx.job_id, info.fp)
    try:
        import_legacy(work, ctx.store)  # hardlink cache cũ: không tính lại sau di trú
    except OSError:
        pass
    if not report.get("fetched"):  # không phải tải/chép: dùng lại file nguồn có sẵn
        mark_cached(ctx, "ingest")
    return info, work


def _compute_index(info: SourceInfo, work: Path) -> MediaIndex:
    from .analysis.audio import analyze_audio
    from .analysis.lyrics import words_from_sub
    from .media import detect_content_box, extract_wav
    from .select import lyric_repetition

    tr = trace.current()
    with tr.stage("2_phan_tich_nhac"):
        console.print("[cyan]Phân tích nhạc[/] (beat, năng lượng, điệp khúc)…")
        wav = work / "audio22k.wav"
        if not wav.exists():
            extract_wav(Path(info.video_path), wav)  # ghi nguyên tử
        audio = analyze_audio(wav)
    with tr.stage("3_bo_vien_den"):
        box = detect_content_box(Path(info.video_path), info.duration, info.width, info.height)
    with tr.stage("4_lap_chi_muc_loi"):
        info.content_box = box
        if box != (0, 0, info.width, info.height):
            console.print(f"[green]Bỏ viền đen:[/] vùng hình {box[2]}x{box[3]} tại ({box[0]},{box[1]})")
        lyric_rep: list[float] = []
        if info.subtitle_path:
            _, all_words = words_from_sub(Path(info.subtitle_path), 0.0, info.duration)
            lyric_rep = [round(float(v), 4) for v in lyric_repetition(all_words, info.duration, audio.grid_step)]
        return MediaIndex(version=INDEX_VERSION, source=info, audio=audio, lyric_repetition=lyric_rep)


def audio_analysis_stage(ctx: Ctx) -> MediaIndex:
    info, work = ctx.results["ingest"]
    tr = trace.current()

    def build(tmp: Path) -> bool | None:
        leg = legacy_file(ctx, "index.json")
        if leg is not None:
            try:
                old = MediaIndex.model_validate_json(leg.read_text(encoding="utf-8"))
                if old.version == INDEX_VERSION:
                    link_or_copy(leg, tmp)
                    return False
            except ValueError:  # index hỏng/cụt -> dựng lại
                console.print("[yellow]index.json hỏng, phân tích lại[/]")
        tmp.write_text(_compute_index(info, work).model_dump_json(indent=1), encoding="utf-8")
        return True

    path, hit = cached_build(ctx, "index", INDEX_VERSION, {"subs": file_fp(info.subtitle_path)}, "index.json", build)
    idx = MediaIndex.model_validate_json(path.read_text(encoding="utf-8"))
    # Nguồn tươi từ ingest (đường dẫn/tiêu đề hiện tại); vùng hình lấy từ phân tích.
    idx.source = info.model_copy(update={"content_box": idx.source.content_box})
    if hit:
        for name in ("2_phan_tich_nhac", "3_bo_vien_den", "4_lap_chi_muc_loi"):
            tr.cached(name)
        mark_cached(ctx, "audio_analysis")
    return idx


def index_graph() -> list[Stage]:
    return [Stage("ingest", ingest_stage, res=Res(net=1)),
            Stage("audio_analysis", audio_analysis_stage, deps=("ingest",), res=cpu(2))]


def mini_ctx(source_path: str | Path, work_root: str | Path) -> Ctx:
    """Ctx tối thiểu để dựng lại ngoài đồ thị (cache theo đoạn): cùng kho `<work>/.store` với engine."""
    src = Path(source_path)
    return Ctx(store=Store(Path(work_root) / ".store"), source_fp=source_fingerprint(src), work=src.parent,
               threads=configured())


# ---------- cache theo đoạn: cắt cảnh + mặt ----------
def plan_clips_cached(ctx: Ctx, video: Path, window: Window, box, offset: float = 0.0,
                      prefix: str = "c") -> tuple[list, list, bool]:
    from .analysis.faces import FACE_VERSION
    from .models import Clip
    from .pipeline import plan_clips

    multi_layout = (getattr(ctx.opts, "multi_layout", "stack") or "stack") if ctx.opts is not None else "stack"
    aspect_ratio = (getattr(ctx.opts, "aspect", "9:16") or "9:16") if ctx.opts is not None else "9:16"
    inputs = {"start": f3(window.start), "end": f3(window.end), "box": list(box) if box else None,
              "face_version": FACE_VERSION, "single_pass": ctx.single_pass, "prefix": prefix}
    if multi_layout != "stack":
        inputs["multi_layout"] = multi_layout
    if aspect_ratio != "9:16":
        inputs["aspect"] = aspect_ratio

    def build(tmp: Path) -> bool:
        kw = {}
        sig = inspect.signature(plan_clips).parameters
        if "multi_layout" in sig:
            kw["multi_layout"] = multi_layout
        if "aspect_ratio" in sig:
            kw["aspect_ratio"] = aspect_ratio
        clips, dbg = plan_clips(video, window, box, offset=0.0, prefix=prefix, single_pass=ctx.single_pass, **kw)
        tmp.write_text(json.dumps({"clips": [c.model_dump(mode="json") for c in clips], "debug": dbg},
                                  ensure_ascii=False), encoding="utf-8")
        return True

    p, hit = cached_build(ctx, "shots_faces", FACE_VERSION, inputs, "shots.json", build)
    data = json.loads(p.read_text(encoding="utf-8"))
    clips = [Clip.model_validate(c) for c in data["clips"]]
    if offset:
        clips = [c.model_copy(update={"start": round(c.start + offset, 3)}) for c in clips]
    return clips, data["debug"], hit


# ---------- cache theo đoạn: lời ----------
def stt_identity(whisper_model: str | None) -> tuple[str, str]:
    """(provider, model) thật sự dùng cho nhận lời, theo Cài đặt."""
    stt = settings.load()["stt"]
    if stt["provider"] == "api" and stt["base_url"] and stt["api_key"]:
        return "api", stt["model"]
    return "local", whisper_model or stt["local_model"]


def lyrics_inputs(window: Window, whisper_model: str | None, subs: str, src: str, device: str,
                  *, custom_srt: str = "") -> dict:
    provider, model = stt_identity(whisper_model)
    lang = (settings.load().get("stt", {}).get("language") or "vi").strip().lower()
    out = {"start": f3(window.start), "end": f3(window.end), "provider": provider, "model": model,
           "subs": subs, "src": src, "device": "api" if provider == "api" else device}
    if lang != "vi":
        out["lang"] = lang
    if custom_srt:
        out["custom_srt"] = file_fp(custom_srt)
    return out


class _Redirect(Exception):
    """Kết quả thực sự chạy trên thiết bị khác thiết bị dự kiến (vd Whisper tự rơi cuda -> cpu)."""

    def __init__(self, words: list[Word], device: str) -> None:
        self.words, self.device = words, device


def _intended_device() -> str:
    from .config import torch_device

    return torch_device()


def whisper_cached(ctx: Ctx, window: Window, wav_for: Callable[[], Path], whisper_model: str | None,
                   subs: str, src: str) -> tuple[list[Word], bool]:
    """Nhận lời cho một đoạn qua Store (khoá: đoạn, nhà cung cấp, model, phụ đề, THIẾT BỊ thực dùng).
    Kết quả rỗng từ bản CPU (rơi từ GPU) coi là tạm thời: trả về nhưng không lưu. (words, đã có sẵn)."""
    from .analysis.lyrics import transcribe_words_ex

    custom_srt = (getattr(ctx.opts, "custom_srt", "") or "") if ctx.opts is not None else ""

    def store(device: str, words: list[Word] | None, build_words) -> tuple[list[Word], bool]:
        def build(tmp: Path) -> bool:
            ws = words if words is not None else build_words()
            tmp.write_text(json.dumps([w.model_dump() for w in ws], ensure_ascii=False), encoding="utf-8")
            return True

        p, hit = cached_build(
            ctx,
            "lyrics",
            LYRICS_VERSION,
            lyrics_inputs(window, whisper_model, subs, src, device, custom_srt=custom_srt),
            "words.json",
            build,
        )
        return [Word.model_validate(w) for w in json.loads(p.read_text(encoding="utf-8"))], hit

    intended = _intended_device()

    def compute() -> list[Word]:
        try:
            words, dev = transcribe_words_ex(wav_for(), whisper_model)
        except Exception as e:  # noqa: BLE001
            console.print(f"[yellow]Bỏ qua lời bài hát:[/] {e}")
            raise _NoCache from e
        if dev not in (intended, "api"):
            raise _Redirect(words, dev)
        from .config import _force_cpu

        if dev == "cpu" and not words and (intended == "cuda" or _force_cpu.get()):
            raise _Redirect(words, dev)  # rỗng từ bản CPU dự phòng
        return words

    try:
        return store(intended, None, compute)
    except _NoCache:
        return [], False
    except _Redirect as r:
        if r.device == "cpu" and not r.words:
            return [], False  # rỗng từ bản CPU dự phòng: tạm thời, thử lại sau
        return store(r.device, r.words, None)


class _NoCache(Exception):
    """Nhận lời lỗi: trả kết quả rỗng nhưng KHÔNG ghi vào kho (lần sau thử lại)."""


def whisper_cached_already(ctx: Ctx, window: Window, whisper_model: str | None, subs: str, src: str) -> bool:
    custom_srt = (getattr(ctx.opts, "custom_srt", "") or "") if ctx.opts is not None else ""
    return have(
        ctx,
        "lyrics",
        LYRICS_VERSION,
        lyrics_inputs(window, whisper_model, subs, src, _intended_device(), custom_srt=custom_srt),
        "words.json",
    )


def lyrics_todo(ctx: Ctx, windows: list[Window], whisper_model: str | None, enabled: bool, subtitle: str | None,
                src: str, subs: str) -> list[Window]:
    """Các đoạn còn phải nhận lời: bỏ đoạn đã có phụ đề YouTube/custom (>= 4 từ) hoặc đã có trong cache."""
    from .analysis.lyrics import words_from_sub

    if not enabled:
        return []
    custom_srt = (getattr(ctx.opts, "custom_srt", "") or "") if ctx.opts is not None else ""
    eff_sub = custom_srt if (custom_srt and Path(custom_srt).is_file()) else subtitle
    min_words = 1 if (eff_sub and eff_sub == custom_srt) else 4
    todo = []
    for w in windows:
        if eff_sub and Path(eff_sub).is_file() and len(words_from_sub(Path(eff_sub), w.start, w.end)[1]) >= min_words:
            continue
        if whisper_cached_already(ctx, w, whisper_model, subs, src):
            continue
        todo.append(w)
    return todo


def lyrics_res(ctx: Ctx, windows: list[Window], whisper_model: str | None, enabled: bool, subtitle: str | None,
               src: str, subs: str) -> Res:
    """Tài nguyên cho bước lời, quyết lúc chạy: có phụ đề/đã cache thì chỉ CPU; API thì net; còn lại GPU."""
    from .config import torch_device

    if not lyrics_todo(ctx, windows, whisper_model, enabled, subtitle, src, subs):
        return cpu(1)
    provider, _ = stt_identity(whisper_model)
    if provider == "api":
        return Res(net=1)
    return Res(gpu_mb=2200) if torch_device() == "cuda" else cpu(6)  # whisper int8: 4->6 luồng nhanh hơn ~15%, >8 chậm hẳn


# ---------- chạy job ----------
def _opts(cls, raw: dict) -> Any:
    names = {f.name for f in dataclasses.fields(cls)}
    kw = {k: v for k, v in raw.items() if k in names}
    for k in ("work_dir", "out_dir"):
        if k in kw:
            kw[k] = Path(kw[k])
    return cls(**kw)


def _concept(kind: str):
    from .concepts import registry

    return registry.module_of(kind)


def run_job(kind: str, source: str, opts: dict, *, job_id: int | None = None,
            sink: Callable[[StageEvent], None] | None = None,
            cancel: threading.Event | None = None) -> dict:
    from .concepts import registry
    from .studio.runner import STAGES

    concept = _concept(kind)
    raw = dict(opts)
    single_pass = bool(raw.pop("single_pass", False))  # nội bộ, mặc định bộ lấy mẫu cũ (cùng bố cục như baseline)
    if kind == "single":
        raw["segments"] = 1
    o = concept.make_opts(raw)
    if registry.get(kind).needs_second_source:
        if not getattr(o, "source_b", ""):
            raise ValueError("Concept này cần nguồn thứ hai (source_b)")
        check = getattr(concept, "check_sources", None)
        if check is not None:
            check(o, source)
    existing = trace.explicit()
    # Tracer đã cài tường minh bởi người gọi (trace.use) và không có sink riêng: dùng lại như trace.run() cũ.
    tracer = existing if (existing is not None and sink is None) else Tracer(sink=sink, plan=STAGES.get(kind))
    ctx = Ctx(opts=o, source=source, single_pass=single_pass, store=Store(Path(o.work_dir) / ".store"), out_dir=Path(o.out_dir),
              cancel=cancel or threading.Event(), job_id=job_id, threads=configured())
    leases = LeaseClient(settings.DATA / "studio.db")
    leases.reap()
    tok = ai_usage.job_id_ctx.set(job_id)
    try:
        with trace.installed(tracer):
            concept.build_graph(o).run(ctx, leases, tracer)
        return concept.result(ctx, tracer)
    finally:
        ai_usage.job_id_ctx.reset(tok)


def build_index(source: str, work_root: Path) -> tuple[MediaIndex, Path]:
    """Chỉ nạp nguồn + phân tích (không render); dùng tracer hiện tại."""
    from .concepts import analyze

    tracer = trace.current()
    ctx = Ctx(opts=analyze.Opts(work_dir=Path(work_root)), source=source, store=Store(Path(work_root) / ".store"),
              threads=configured())
    leases = LeaseClient(settings.DATA / "studio.db")
    leases.reap()
    with trace.installed(tracer):
        Graph(index_graph()).run(ctx, leases, tracer)
    return ctx.results["audio_analysis"], ctx.work
