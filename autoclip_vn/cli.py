from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional


def _ensure_utf8_stdio() -> None:
    """Tránh UnicodeEncodeError khi console Windows chạy encoding cp1252."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass


_ensure_utf8_stdio()

from .threads import apply_thread_caps, configured

apply_thread_caps(configured())  # trước các import nặng (numpy/torch/cv2) để biến môi trường có hiệu lực

import typer  # noqa: E402
from rich.console import Console  # noqa: E402

from . import trace  # noqa: E402
from .config import default_dir as _default_dir  # noqa: E402

app = typer.Typer(add_completion=False, help="Tự động dựng clip âm nhạc 9:16 theo phong cách kênh showbiz.")
console = Console()


@app.command()
def make(
    source: str = typer.Argument(..., help="Link (YouTube/TikTok/…), 'ytsearch1:từ khoá' hoặc file video"),
    duration: float = typer.Option(50.0, "--duration", "-d", help="Tổng độ dài clip (giây)"),
    segments: int = typer.Option(2, "--segments", "-n", help="Số đoạn ghép (vd 2 = điệp khúc đầu + cuối)"),
    start: Optional[float] = typer.Option(None, "--start", "-s", help="Ép điểm bắt đầu (giây), dùng 1 đoạn"),
    layout: str = typer.Option("auto", help="auto | fill (crop dọc kín) | stack (video trên + nền mờ dưới)"),
    lyrics: bool = typer.Option(True, "--lyrics/--no-lyrics", help="Bật/tắt lời bài hát"),
    whisper_model: Optional[str] = typer.Option(None, help="Model faster-whisper (mặc định theo Cài đặt)"),
    brand: str = typer.Option("TÊN KÊNH", help="Tên kênh hiện trên khung và thẻ hook"),
    tagline: str = typer.Option("ÂM NHẠC • SHOWBIZ • CONCERT", help="Dòng nhỏ dưới tên kênh"),
    collection: Optional[int] = typer.Option(None, help="Số thứ tự 'COLLECTION #n' ở góc phải"),
    card_dark: Optional[str] = typer.Option(None, help="Tự đặt vế đầu thẻ hook"),
    card_highlight: Optional[str] = typer.Option(None, help="Tự đặt vế sau thẻ hook"),
    work_dir: Path = typer.Option(_default_dir("AUTOCLIP_WORK", "work"), help="Thư mục cache"),
    out_dir: Path = typer.Option(_default_dir("AUTOCLIP_OUT", "out"), help="Thư mục kết quả"),
) -> None:
    """Tạo 1 video hoàn chỉnh: video.mp4, cover.jpg, caption.txt, plan.json, qa.json."""
    from . import engine

    res = engine.run_job("chorus", source, dict(
        duration=duration, segments=segments, start=start, layout=layout, lyrics=lyrics,
        whisper_model=whisper_model, brand=brand, tagline=tagline, collection=collection,
        card_dark=card_dark, card_highlight=card_highlight, work_dir=work_dir, out_dir=out_dir,
    ))
    qa = res["qa"]
    console.rule("Kết quả")
    console.print(f"Video: [bold]{res['video']}[/]  (bố cục {res['layout']}, {len(res['segments'])} đoạn)")
    console.print(f"QA: {'[green]OK[/]' if qa['ok'] else '[yellow]Có cảnh báo[/]'}  "
                  f"{qa['width']}x{qa['height']} {qa['duration']}s  {qa['integrated_lufs']} LUFS")
    for issue in qa["issues"]:
        console.print(f"  [yellow]•[/] {issue}")
    t = res["timings"]
    console.print("Thời gian: " + ", ".join(f"{k}={v}s" for k, v in t.items()) + f"  | tổng {sum(t.values()):.1f}s")


def _parse_kv_opts(kind: str, opt: list[str]) -> dict:
    from .concepts import registry

    try:
        c = registry.get(kind)
    except ValueError as e:
        raise typer.BadParameter(f"{e}. Có: {', '.join(registry.kinds())}") from e
    specs = {o.name: o for o in c.options}
    raw: dict = {}
    for item in opt:
        k, sep, v = item.partition("=")
        if not sep or k not in specs:
            raise typer.BadParameter(f"Tuỳ chọn không hợp lệ cho '{kind}': {item} (có: {', '.join(specs)})")
        sp = specs[k]
        if sp.kind == "bool":
            if v.lower() not in ("true", "false", "1", "0", "yes", "no"):
                raise typer.BadParameter(f"{k}: phải là true/false")
            raw[k] = v.lower() in ("true", "1", "yes")
        elif sp.kind in ("num", "int"):
            try:
                raw[k] = float(v)
            except ValueError as e:
                raise typer.BadParameter(f"{k}: phải là số") from e
        else:
            raw[k] = v
    return raw


@app.command("run")
def run_cmd(
    kind: str = typer.Argument(..., help="Loại concept (xem `autoclip-vn run --help` hoặc /api/concepts)"),
    source: str = typer.Argument(..., help="Link / 'ytsearch1:...' / file media"),
    opt: list[str] = typer.Option([], "--opt", "-o", help="Tuỳ chọn dạng khoá=giá_trị, lặp được (vd -o duration=30)"),
    source_b: Optional[str] = typer.Option(None, "--source-b", help="Nguồn thứ hai (concept cần hai nguồn)"),
    work_dir: Path = typer.Option(_default_dir("AUTOCLIP_WORK", "work"), help="Thư mục cache"),
    out_dir: Path = typer.Option(_default_dir("AUTOCLIP_OUT", "out"), help="Thư mục kết quả"),
) -> None:
    """Chạy một concept bất kỳ trong sổ đăng ký, tuỳ chọn kiểm tra theo đặc tả của nó."""
    from . import engine
    from .concepts import registry

    try:
        c = registry.get(kind)
    except ValueError as e:
        raise typer.BadParameter(f"{e}. Có: {', '.join(registry.kinds())}") from e
    canon_kind = c.kind
    raw = _parse_kv_opts(canon_kind, opt)
    if source_b:
        raw["source_b"] = source_b
    from .studio.validate import check_source, clean_options

    try:
        clean = clean_options(canon_kind, raw, [check_source(source)] if c.needs_second_source else None)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    res = engine.run_job(canon_kind, source, {**clean, "work_dir": work_dir, "out_dir": out_dir})
    console.rule("Kết quả")
    console.print_json(data={k: v for k, v in res.items() if isinstance(v, (str, int, float, bool, list, dict))},
                       default=str)


@app.command()
def notcao(
    source: str = typer.Argument(..., help="Link / 'ytsearch1:...' / file video có giọng hát"),
    duration: float = typer.Option(32.0, "--duration", "-d", help="Độ dài tối thiểu (giây)"),
    pre_roll: float = typer.Option(22.0, help="Số giây dẫn trước nốt cao nhất"),
    brand: str = typer.Option("TÊN KÊNH", help="Tên kênh trên nhãn góc trên"),
    work_dir: Path = typer.Option(_default_dir("AUTOCLIP_WORK", "work")),
    out_dir: Path = typer.Option(_default_dir("AUTOCLIP_OUT", "out")),
) -> None:
    """Concept ĐO NỐT CAO: video nửa trên + đồ thị cao độ trực tiếp nửa dưới, khoe nốt cao nhất."""
    from . import engine

    res = engine.run_job("notcao", source, dict(duration=duration, pre_roll=pre_roll, brand=brand,
                                                work_dir=work_dir, out_dir=out_dir))
    qa = res["qa"]
    console.rule("Kết quả")
    console.print(f"Video: [bold]{res['video']}[/]  nốt cao nhất {res['peak']}  hook: {res['hook']}")
    console.print(f"QA: {'[green]OK[/]' if qa['ok'] else '[yellow]Có cảnh báo[/]'} {qa['duration']}s "
                  f"{qa['integrated_lufs']} LUFS " + "; ".join(qa["issues"]))
    t = res["timings"]
    console.print("Thời gian: " + ", ".join(f"{k}={v}s" for k, v in t.items()) + f"  | tổng {sum(t.values()):.1f}s")


@app.command()
def edit(
    out_dir: Path = typer.Argument(..., help="Thư mục kết quả có plan.json hoặc notcao_edit.json"),
    edits: Optional[Path] = typer.Option(None, "--edits", help="File JSON chỉnh sửa (cùng định dạng API)"),
    aspect: list[str] = typer.Option([], "--aspect", help="Xuất thêm tỉ lệ 4:5 | 1:1 | 16:9 sau khi render, lặp được"),
    print_doc: bool = typer.Option(False, "--print-doc", help="In tài liệu chỉnh sửa hiện tại (để viết edits.json)"),
) -> None:
    """Chỉnh dự án đã dựng (timeline, lời, chữ) rồi render lại chỉ phần đổi."""
    import json

    from . import aspects, notcao_edit, pipeline
    from .editing import plan_to_doc
    from .models import EditPlan
    from .studio.validate import clean_edits, clean_notcao_edits, clean_notcao_state

    def fail(msg: str) -> None:
        typer.echo(f"Lỗi: {msg}", err=True)
        raise typer.Exit(2)

    if print_doc == (edits is not None):
        fail("cần đúng một trong --edits FILE.json hoặc --print-doc")
    extra = list(dict.fromkeys(aspect))
    allowed = [r for r in aspects.RATIOS if r != "9:16"]
    if bad := [r for r in extra if r not in allowed]:
        fail(f"--aspect phải thuộc {allowed} (9:16 luôn được render): {bad}")
    plan_path = out_dir / "plan.json"
    notcao = not plan_path.is_file() and notcao_edit.path_of(out_dir).is_file()
    if not notcao and not plan_path.is_file():
        hint = f"; {notcao_edit.OLD_PROJECT}" if out_dir.resolve().name.startswith("notcao_") else ""
        fail(f"không có {plan_path}{hint}")
    try:
        if print_doc and notcao:
            typer.echo(json.dumps(notcao_edit.notcao_to_doc(notcao_edit.load(out_dir)), ensure_ascii=False, indent=2))
            return
        if print_doc:
            notes: list[str] = []
            doc = plan_to_doc(EditPlan.model_validate_json(plan_path.read_text(encoding="utf-8")), warnings=notes)
            for n in notes:
                typer.echo(f"Cảnh báo: {n}", err=True)
            typer.echo(json.dumps(doc, ensure_ascii=False, indent=2))
            return
        raw = json.loads(edits.read_text(encoding="utf-8"))
        if not notcao:
            cleaned = clean_edits(raw)
        elif isinstance(raw, dict) and "kind" in raw:  # tài liệu đầy đủ của --print-doc
            cleaned = clean_notcao_state(raw)
            del cleaned["kind"]
        else:
            cleaned = clean_notcao_edits(raw)
    except (OSError, ValueError) as e:
        fail(str(e))

    def show(ev: trace.StageEvent) -> None:
        if ev.status != "start":
            label = {"done": "xong", "cached": "dùng cache", "error": "lỗi"}[ev.status]
            typer.echo(f"  {ev.name}: {label} ({ev.seconds:.2f}s)")

    def chunks(c: dict) -> str:
        return f"khối: encode {c['encoded']}/{c['total']}, còn lại dùng cache"

    try:
        with trace.installed(trace.Tracer(sink=show)):
            if notcao:
                res = notcao_edit.rerender_notcao(out_dir, cleaned, ratios=("9:16", *extra))
                console.print(f"Video: {res['video']}", markup=False)
                for msg in res["warnings"]:
                    typer.echo(f"Cảnh báo: {msg}", err=True)
                for item in res.get("exports", []):
                    typer.echo(f"{item['ratio']}: {item['file']}")
                return
            res = pipeline.rerender(out_dir, cleaned)
            console.print(f"Video: {res['video']}", markup=False)
            typer.echo(f"  {chunks(res['chunks'])}; tiếng: {'cache' if res['chunks']['audio_cached'] else 'dựng mới'}")
            for ratio in extra:
                item = pipeline.export_aspects(out_dir, [ratio])[0]
                typer.echo(f"{ratio}: {item['file']} ({chunks(item['chunks'])})")
    except (OSError, ValueError, RuntimeError) as e:
        fail(str(e))


@app.command("export")
def export_cmd(
    out_dir: Path = typer.Argument(..., help="Thư mục kết quả"),
    ratio: list[str] = typer.Option([], "--ratio", help="4:5 | 1:1 | 16:9, lặp được"),
) -> None:
    """Xuất thêm tỉ lệ khác (có plan.json: bố cục riêng; không có: nền mờ)."""
    from .studio.runner import run_export

    if not out_dir.is_dir():
        typer.echo(f"Lỗi: không có thư mục {out_dir}", err=True)
        raise typer.Exit(2)
    try:
        res = run_export(out_dir, ratio)
    except (OSError, ValueError, RuntimeError) as e:
        typer.echo(f"Lỗi: {e}", err=True)
        raise typer.Exit(2)
    for w in res.get("warnings", []):
        typer.echo(f"Cảnh báo: {w}", err=True)
    for f in res["files"]:
        typer.echo(f"{f['ratio']}: {out_dir / f['file']}{' (khối dùng cache)' if f['cached'] else ''}")
        for issue in f["qa"].get("issues", []):
            typer.echo(f"  QA: {issue}")


@app.command("proxy")
def proxy_cmd(out_dir: Path = typer.Argument(..., help="Thư mục kết quả có plan.json")) -> None:
    """Dựng proxy 360p của nguồn để xem thử khi chỉnh."""
    from .proxy import proxy_for_project

    try:
        path = proxy_for_project(out_dir)
    except (OSError, ValueError, RuntimeError) as e:
        typer.echo(f"Lỗi: {e}", err=True)
        raise typer.Exit(2)
    typer.echo(f"Proxy: {path}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="0.0.0.0 để mở ra mạng/server (nên đặt access_token)"),
    port: int = typer.Option(8765),
    allow_no_token: bool = typer.Option(False, "--allow-no-token", help="Cho phép mở ra mạng mà không có mã truy cập (không khuyến nghị)"),
) -> None:
    """Mở giao diện web: tạo job, hàng đợi, thư viện, chỉnh sửa, cài đặt."""
    import uvicorn

    from . import settings

    import os

    if host not in ("127.0.0.1", "localhost", "::1") and not settings.load()["access_token"] and not allow_no_token:
        console.print("[red]Từ chối:[/] mở ra mạng cần mã truy cập. Đặt AUTOCLIP_TOKEN hoặc access_token trong "
                      "Cài đặt (chạy local trước để đặt), hoặc thêm --allow-no-token.")
        raise typer.Exit(2)
    os.environ["AUTOCLIP_BIND"] = host  # middleware dùng để chặn Host lạ khi chỉ mở trên localhost
    show_host = "127.0.0.1" if host == "0.0.0.0" else host
    console.print(f"[bold green]Studio đang chạy tại:[/] http://{show_host}:{port}"
                  + ("  (mở ra mạng qua 0.0.0.0)" if host == "0.0.0.0" else ""))
    uvicorn.run("autoclip_vn.studio.app:app", host=host, port=port, log_level="warning", timeout_graceful_shutdown=2)


@app.command()
def analyze(
    source: str = typer.Argument(...),
    duration: float = typer.Option(30.0, "--duration", "-d"),
    work_dir: Path = typer.Option(_default_dir("AUTOCLIP_WORK", "work")),
) -> None:
    """Chỉ phân tích và in đoạn được chọn (không render)."""
    from . import engine
    from .select import select_window

    tracer = trace.use(trace.Tracer())
    idx, work = engine.build_index(source, work_dir)
    w = select_window(idx.audio, idx.source.duration, target=duration, lyric_rep=idx.lyric_repetition or None)
    console.print(f"{idx.source.title}: tempo {idx.audio.tempo:.0f} BPM, {len(idx.audio.beats)} beat")
    console.print(f"Đoạn chọn: {w.start:.2f}s → {w.end:.2f}s, điểm {w.score} {w.features}")
    console.print(f"Index: {Path(work_dir) / '.store' / idx.source.fp / 'index'}")
    t = tracer.timings
    console.print("Thời gian: " + ", ".join(f"{k}={v}s" for k, v in t.items()) + f"  | tổng {sum(t.values()):.1f}s")


@app.command("gc")
def gc_cmd(
    max_gb: Optional[float] = typer.Option(None, "--max-gb", help="Dung lượng tối đa (GB); mặc định theo Cài đặt retention_gb (0 = không giới hạn)"),
    max_days: Optional[int] = typer.Option(None, "--max-days", help="Tuổi tối đa (ngày); mặc định theo Cài đặt retention_days"),
    apply: bool = typer.Option(False, "--apply", help="Thực sự xoá (mặc định chỉ in kế hoạch)"),
    work_dir: Path = typer.Option(_default_dir("AUTOCLIP_WORK", "work"), help="Thư mục cache (kho artifact ở <work>/.store)"),
    out_dir: Path = typer.Option(_default_dir("AUTOCLIP_OUT", "out"), help="Thư mục kết quả"),
    include_outputs: bool = typer.Option(False, "--include-outputs", help="Cả thư mục kết quả đã xong (mặc định giữ); job tương ứng bị bỏ out_dir"),
    no_db: bool = typer.Option(False, "--no-db", help="Không đọc DB job/lease: chỉ dọn file tạm và artifact cũ hơn max(max-days, 1 ngày)"),
) -> None:
    """Dọn artifact/kết quả cũ theo LRU; không đụng job đang chạy hoặc đang giữ lease."""
    from . import gc as gcmod
    from . import settings

    cfg = settings.load()
    gb = cfg["retention_gb"] if max_gb is None else max_gb
    days = cfg["retention_days"] if max_days is None else max_days
    store_root = Path(work_dir) / ".store"
    if include_outputs and no_db:
        console.print("[red]không dùng được --include-outputs cùng --no-db[/]")
        raise typer.Exit(2)
    try:
        plan = gcmod.plan(store_root, out_dir, gb, days, include_outputs=include_outputs, use_db=not no_db)
    except gcmod.GcError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(2)
    if plan.reason:
        console.print(f"[yellow]Không dọn gì:[/] {plan.reason}")
        console.print("Nếu job `running`/lease là bản cũ bị treo: khởi động lại Studio server (reset_orphans sẽ dọn), "
                      "hoặc huỷ/xoá job đó rồi chạy lại.")
        return
    for n in plan.notes:
        console.print(f"[yellow]{n}[/]")
    from rich.table import Table

    tb = Table("Đường dẫn", "Dung lượng")
    total = 0
    for p in plan:
        sz = gcmod._freeable(p)
        total += sz
        tb.add_row(str(p), f"{sz / (1 << 20):.1f} MB")
    console.print(tb if plan else "Không có gì cần dọn.")
    if not apply:
        console.print(f"[yellow]Chạy thử[/]: {len(plan)} mục, {total / (1 << 20):.1f} MB sẽ được giải phóng. Thêm --apply để xoá.")
        return
    r = gcmod.apply(plan)
    console.print(f"Đã xoá {r['deleted']} mục, giải phóng {r['freed_bytes'] / (1 << 20):.1f} MB.")
    for e in r["skipped"]:
        console.print(f"  [yellow]•[/] {e}")
    if r["reconciled"]:
        console.print(f"Đã bỏ out_dir của job {r['reconciled']} (kết quả đã bị xoá).")
    for e in r["errors"]:
        console.print(f"  [red]•[/] {e}")
    if r["errors"]:
        raise typer.Exit(1)


@app.command()
def migrate(
    work_dir: Path = typer.Option(_default_dir("AUTOCLIP_WORK", "work"), help="Thư mục cache cũ"),
) -> None:
    """Nhập cache cũ work/<id>/ vào kho artifact và gắn bảng runs cho job cũ (chạy lại an toàn)."""
    from . import gc as gcmod
    from .studio import db

    r = gcmod.migrate(work_dir, db.conn())
    console.print(f"Nhập {r['files']} file từ {r['legacy_dirs']} thư mục cũ; gắn {r['runs']} dòng runs cho {r['jobs']} job.")


bench_app = typer.Typer(help="Đo chuẩn hiệu năng (ghi JSON vào docs/superpowers/bench/).")
app.add_typer(bench_app, name="bench")

music_app = typer.Typer(help="Quản lý thư viện nhạc nền có giấy phép.")
app.add_typer(music_app, name="music")


@music_app.command("list")
def music_list(
    dir: Optional[Path] = typer.Option(None, "--dir", help="Thư mục nhạc (mặc định theo Cài đặt)"),
) -> None:
    """Liệt kê các track nhạc nền hợp lệ (có giấy phép) và các file bị loại."""
    from . import musiclib, settings

    mdir = str(dir) if dir is not None else str((settings.load().get("music") or {}).get("dir") or "")
    if not mdir:
        console.print("[yellow]Chưa cấu hình thư mục nhạc nền (music.dir).[/]")
        return
    res = musiclib.scan(mdir)
    console.print(f"[bold]Thư mục:[/] {mdir} — {len(res.tracks)} hợp lệ, {len(res.rejected)} bị loại")
    for t in res.tracks:
        console.print(f"  [green]✓[/] {t.path.name} ({t.duration:.1f}s) · {t.title} · [{t.license}]")
    for fname, reason in res.rejected:
        console.print(f"  [yellow]✗[/] {fname} — {reason}")


@app.command("translate")
def translate_cmd(
    out_dir: Path = typer.Argument(..., help="Thư mục kết quả có plan.json"),
    to: str = typer.Option(..., "--to", help="Ngôn ngữ đích, cách nhau bằng dấu phẩy (vd en,ja)"),
    burn: str = typer.Option("", "--burn", help="Ngôn ngữ in lên video (tuỳ chọn)"),
) -> None:
    """Dịch phụ đề của dự án đã dựng, ghi sidecar .srt/.ass và tuỳ chọn render lại."""
    from . import config, pipeline, render_chunks, subtrans
    from .cachefs import atomic_replace
    from .models import EditPlan

    plan_p = out_dir / "plan.json"
    if not plan_p.is_file():
        typer.echo(f"Lỗi: không có {plan_p}", err=True)
        raise typer.Exit(2)
    try:
        langs = subtrans.parse_langs(to)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    burn_clean = burn.strip().lower()
    if burn_clean and burn_clean not in set(langs) | {"vi"}:
        raise typer.BadParameter(f"--burn '{burn_clean}' phải thuộc {langs} hoặc 'vi'")

    plan = EditPlan.model_validate_json(plan_p.read_text(encoding="utf-8"))
    try:
        store, _ = render_chunks.store_for(plan)
    except Exception:  # noqa: BLE001
        store = None
    res_map = subtrans.translate_plan(plan, langs, "vi", config.llm_config(), cache=store)
    for lang, tr in res_map.items():
        for w in tr.warnings:
            console.print(f"[yellow]•[/] {w}")
        if tr.lines is not None:
            plan.tracks[lang] = tr.lines
    if burn_clean:
        plan.burn_lang = "" if burn_clean == "vi" else burn_clean
    atomic_replace(plan_p, lambda tmp: tmp.write_bytes(plan.model_dump_json(indent=2).encode("utf-8")))
    tracks = subtrans.write_sidecars(plan, out_dir)
    for t in tracks:
        console.print(f"  [green]✓[/] {t['lang']}: {t['file']}")
    if burn_clean:
        pipeline.rerender(out_dir, {})
        console.print(f"Đã render lại video với phụ đề '{burn_clean}'.")


tts_app = typer.Typer(help="Thử lồng tiếng AI (espeak-ng / piper / API).")
app.add_typer(tts_app, name="tts")


@tts_app.command("say")
def tts_say(
    text: str = typer.Argument(..., help="Văn bản cần đọc"),
    lang: str = typer.Option("vi", "--lang", help="Mã ngôn ngữ (vi, en, …)"),
    out: Path = typer.Option(_default_dir("AUTOCLIP_OUT", "out") / "tts_say.wav", "--out", help="Đường dẫn file WAV đầu ra"),
) -> None:
    """Tạo file WAV lồng tiếng theo cài đặt TTS hiện tại và in ghi chú giọng AI."""
    import shutil
    import tempfile

    from . import settings, tts

    cfg = settings.load()["tts"]
    with tempfile.TemporaryDirectory(prefix=".tts-") as td:
        res = tts.synthesize(text, lang, Path(td), cfg)
        if res.wav is None:
            typer.echo(f"Lỗi: {'; '.join(res.warnings) or 'không tổng hợp được giọng nói'}", err=True)
            raise typer.Exit(1)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(res.wav, out)
    console.print(f"Đã ghi [bold]{out}[/] (provider={res.provider}, {res.seconds}s)")
    console.print(tts.AI_VOICE_NOTE)


def _bench_guard(force: bool) -> None:
    from . import bench

    st = bench.gpu_status()
    if st["gpu_busy"] and not force:
        console.print(f"[yellow]GPU đang bận (trống {st['free_vram_mb']} MB < 2048). Kết quả chỉ mang tính tham khảo "
                      f"(ghi gpu_busy=true); dùng --force để bỏ cảnh báo.[/]")


@bench_app.command("stages")
def bench_stages(
    kind: str = typer.Argument(..., help="chorus | single | notcao"),
    source: str = typer.Argument(...),
    repeats: int = typer.Option(3, "--repeats"),
    out: str = typer.Option("stages", "--out", help="Tên file JSON (không đuôi)"),
    force: bool = typer.Option(False, "--force"),
) -> None:
    from . import bench

    _bench_guard(force)
    p = bench.write_result(out, bench.run_stage_bench(kind, source, repeats))
    console.print(f"Đã ghi {p}")


@bench_app.command("concurrency")
def bench_concurrency(
    kind: str = typer.Argument(...),
    sources: list[str] = typer.Argument(...),
    max_jobs: int = typer.Option(1, "--max-jobs"),
    out: str = typer.Option("", "--out"),
    force: bool = typer.Option(False, "--force"),
) -> None:
    from . import bench

    _bench_guard(force)
    p = bench.write_result(out or f"concurrency-{max_jobs}", bench.run_concurrency_bench(kind, sources, max_jobs))
    console.print(f"Đã ghi {p}")


@bench_app.command("models")
def bench_models(
    out: str = typer.Option("models", "--out"),
    force: bool = typer.Option(False, "--force"),
) -> None:
    from . import bench

    _bench_guard(force)
    data = {**bench.gpu_status(), "models": bench.measure_models()}
    p = bench.write_result(out, data)
    console.print(f"Đã ghi {p}")


@bench_app.command("d3")
def bench_d3(
    source: str = typer.Argument(..., help="File video nguồn (hoặc link)"),
    out: Optional[Path] = typer.Option(None, "--out", help="File JSON kết quả (mặc định bench/d3-<tên nguồn>.json)"),
    kind: str = typer.Option("chorus", "--kind", help="chorus | single | notcao"),
    ratio: list[str] = typer.Option([], "--ratio", help="Tỉ lệ xuất thêm (mặc định 4:5, 1:1, 16:9)"),
    work_dir: Path = typer.Option(_default_dir("AUTOCLIP_WORK", "work"), help="Thư mục cache"),
    out_dir: Path = typer.Option(_default_dir("AUTOCLIP_OUT", "out"), help="Thư mục kết quả"),
) -> None:
    """Nghiệm thu D3: job gốc, chuỗi chỉnh + hoàn tác/làm lại, xuất lạnh/ấm, proxy, API nháp, gc (render thật)."""
    import json

    from . import bench

    if kind not in ("chorus", "single", "notcao"):
        raise typer.BadParameter("--kind phải là chorus | single | notcao")
    ratios = tuple(ratio) or ("4:5", "1:1", "16:9")
    log = lambda m: console.print(m, markup=False)  # noqa: E731
    if kind == "notcao":
        data = bench.run_d3_notcao_bench(source, work_dir, out_dir, ratios=ratios, log=log)
    else:
        data = bench.run_d3_bench(source, work_dir, out_dir, ratios=ratios, kind=kind, log=log)
    if out is None:
        out = bench.BENCH_DIR / f"d3-{kind}-{Path(source).parent.name or Path(source).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    console.print(f"Đã ghi {out}")


discover_app = typer.Typer(help="Tìm nguồn video YouTube (chỉ metadata, luôn chờ duyệt).")
app.add_typer(discover_app, name="discover")


def _discover_searcher():
    from .discover.search import YtDlpSearcher

    return YtDlpSearcher()


def _parse_id_csv(raw: str) -> list[int]:
    try:
        ids = [int(x.strip()) for x in raw.split(",") if x.strip()]
    except ValueError as e:
        raise typer.BadParameter("Danh sách ID phải là số nguyên cách nhau bằng dấu phẩy") from e
    if not ids:
        raise typer.BadParameter("Cần ít nhất một ID ứng viên")
    return ids


@discover_app.command("search")
def discover_search(
    topic: Optional[str] = typer.Argument(None, help="Chủ đề / tên nghệ sĩ / thể loại"),
    url: Optional[str] = typer.Option(None, "--url", help="Link playlist / kênh / video YouTube để mở rộng"),
    min_dur: float = typer.Option(60.0, "--min-dur", help="Thời lượng tối thiểu (giây)"),
    max_dur: float = typer.Option(900.0, "--max-dur", help="Thời lượng tối đa (giây)"),
    need_subs: bool = typer.Option(False, "--need-subs", help="Chỉ giữ video có phụ đề"),
    lang: str = typer.Option("", "--lang", help="Lọc ngôn ngữ (vd vi, en)"),
    min_views: int = typer.Option(0, "--min-views", help="Lượt xem tối thiểu"),
    per_query: int = typer.Option(15, "--per-query", help="Số kết quả tối đa mỗi từ khoá"),
    limit: int = typer.Option(50, "--limit", help="Số mục tối đa khi mở rộng --url"),
    json_out: bool = typer.Option(False, "--json", help="In JSON ra stdout"),
) -> None:
    """Tìm nguồn theo chủ đề hoặc link playlist/kênh; lưu ứng viên chờ duyệt (không tự chạy job)."""
    import json

    from .discover import rank, service

    if bool(topic and topic.strip()) == bool(url and url.strip()):
        typer.echo("Lỗi: cần đúng một trong chủ đề hoặc --url", err=True)
        raise typer.Exit(2)
    flt = rank.Filters(min_dur=min_dur, max_dur=max_dur, need_subs=need_subs, min_views=min_views, lang=lang)
    res = service.discover(topic=topic, url=url, searcher=_discover_searcher(), filters=flt, per_query=per_query, max_items=limit)
    if json_out:
        typer.echo(json.dumps(res, ensure_ascii=False, indent=2))
        return
    from rich.table import Table

    console.print(f"Discovery #[bold]{res['id']}[/] ({res['status']}), từ khoá ({res['keyword_source']}): {', '.join(res['keywords'])}")
    for w in res.get("warnings", []):
        console.print(f"[yellow]•[/] {w}")
    tb = Table("ID", "Điểm", "Thời lượng", "Lượt xem", "Phụ đề", "Trạng thái", "Tiêu đề")
    for c in res.get("candidates", []):
        dur = f"{int(c['duration'])}s" if c.get("duration") else "?"
        views = f"{int(c['views']):,}" if c.get("views") is not None else "?"
        st = "đã dùng" if c.get("already_used") else c.get("status", "")
        tb.add_row(str(c["id"]), str(c["score"]), dur, views, "✓" if c.get("has_subs") else "-", st, str(c["title"])[:60])
    console.print(tb)


@discover_app.command("list")
def discover_list(limit: int = typer.Option(20, "--limit")) -> None:
    """Liệt kê các lần tìm nguồn gần đây."""
    from rich.table import Table

    from .discover import store

    rows = store.list_discoveries(limit)
    tb = Table("ID", "Chủ đề / URL", "Trạng thái", "Ứng viên")
    for r in rows:
        label = r["topic"] or r["source_url"]
        cnt = ", ".join(f"{k}:{v}" for k, v in (r.get("counts") or {}).items()) or "0"
        tb.add_row(str(r["id"]), label[:60], r["status"], cnt)
    console.print(tb)


@discover_app.command("show")
def discover_show(did: int = typer.Argument(..., help="ID lần tìm nguồn")) -> None:
    """Xem chi tiết ứng viên của một lần tìm nguồn."""
    import json

    from .discover import store

    row = store.get_discovery(did)
    if row is None:
        typer.echo(f"Lỗi: không tìm thấy discovery #{did}", err=True)
        raise typer.Exit(2)
    typer.echo(json.dumps(row, ensure_ascii=False, indent=2))


@discover_app.command("approve")
def discover_approve(
    did: int = typer.Argument(..., help="ID lần tìm nguồn"),
    kind: str = typer.Option("chorus", "--kind", help="Loại concept dựng video"),
    ids: str = typer.Option(..., "--ids", help="Danh sách ID ứng viên (vd 1,2,3)"),
    opt: list[str] = typer.Option([], "--opt", "-o", help="Tuỳ chọn concept dạng khoá=giá_trị"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Xác nhận bạn có quyền sử dụng nguồn để duyệt hàng loạt"),
) -> None:
    """Duyệt ứng viên đã chọn để xếp vào hàng đợi tạo video."""
    import sys

    from .discover import service

    cand_ids = _parse_id_csv(ids)
    opts = _parse_kv_opts(kind, opt)
    if not yes:
        if not sys.stdin.isatty():
            typer.echo("Lỗi: môi trường không tương tác cần thêm --yes để xác nhận bản quyền trước khi duyệt.", err=True)
            raise typer.Exit(2)
        typer.confirm("Xác nhận bạn có quyền sử dụng nội dung các nguồn đã chọn?", abort=True)
    try:
        res = service.approve(did, cand_ids, kind, opts)
    except ValueError as e:
        typer.echo(f"Lỗi: {e}", err=True)
        raise typer.Exit(2)
    console.print(f"Đã tạo {len(res['job_ids'])} job: {res['job_ids']} (batch={res['batch'] or '-'})")
    for s in res.get("skipped", []):
        console.print(f"[yellow]Bỏ qua[/] #{s['id']}: {s['reason']}")


@discover_app.command("reject")
def discover_reject(
    did: int = typer.Argument(..., help="ID lần tìm nguồn"),
    ids: str = typer.Option(..., "--ids", help="Danh sách ID ứng viên (vd 4,5)"),
) -> None:
    """Từ chối các ứng viên đã chọn."""
    from .discover import service

    cand_ids = _parse_id_csv(ids)
    n = service.reject(did, cand_ids)
    console.print(f"Đã từ chối {n} ứng viên.")


publish_app = typer.Typer(help="Hàng đợi đăng, duyệt bản quyền và đóng gói ZIP (D6).")
app.add_typer(publish_app, name="publish")


@publish_app.command("create")
def publish_create(
    job_id: int = typer.Argument(..., help="ID job video đã xong"),
    platform: str = typer.Option("export", "--platform", "-p", help="export | youtube | tiktok"),
    title: str = typer.Option("", "--title"),
    description: str = typer.Option("", "--description"),
    hashtags: str = typer.Option("", "--hashtags", help="Cách nhau bằng dấu phẩy hoặc khoảng trắng"),
    at: Optional[str] = typer.Option(None, "--at", help="ISO-8601 hoặc epoch giây"),
) -> None:
    """Tạo bài đăng mới (mặc định trạng thái draft, luôn chờ duyệt)."""
    from .publish import service

    try:
        p = service.create_post(job_id, platform, title=title, description=description, hashtags=hashtags or None, scheduled_at=at)
    except ValueError as e:
        typer.echo(f"Lỗi: {e}", err=True)
        raise typer.Exit(2)
    console.print(f"Đã tạo bài #[bold]{p['id']}[/] ({p['platform']}, {p['status']}): {p['title']}")


@publish_app.command("list")
def publish_list(
    status: str = typer.Option("", "--status"),
    platform: str = typer.Option("", "--platform"),
    limit: int = typer.Option(30, "--limit"),
) -> None:
    """Liệt kê hàng đợi đăng."""
    from rich.table import Table

    from .publish import store

    rows = store.list_posts(status=status, platform=platform, limit=limit)
    tb = Table("ID", "Job", "Nền tảng", "Trạng thái", "Bản quyền", "Tiêu đề")
    for p in rows:
        tb.add_row(str(p["id"]), str(p["job_id"]), p["platform"], p["status"], "✓" if p["copyright_ack"] else "-", p["title"][:50])
    console.print(tb)


@publish_app.command("approve")
def publish_approve(
    post_id: int = typer.Argument(..., help="ID bài đăng"),
    copyright_ack: bool = typer.Option(False, "--copyright-ack", help="Xác nhận có quyền sử dụng/đăng nội dung"),
) -> None:
    """Duyệt bài đăng (bắt buộc --copyright-ack)."""
    from .publish import service

    try:
        p = service.approve_post(post_id, copyright_ack=copyright_ack)
    except ValueError as e:
        typer.echo(f"Lỗi: {e}", err=True)
        raise typer.Exit(2)
    console.print(f"Đã duyệt bài #[bold]{p['id']}[/] -> {p['status']}")


@publish_app.command("schedule")
def publish_schedule(
    post_id: int = typer.Argument(..., help="ID bài đăng"),
    at: str = typer.Argument(..., help="Thời điểm hẹn (ISO-8601 hoặc epoch; '' để bỏ hẹn)"),
) -> None:
    """Hẹn giờ đăng cho bài đã tạo."""
    from .publish import service

    try:
        p = service.schedule_post(post_id, at or None)
    except ValueError as e:
        typer.echo(f"Lỗi: {e}", err=True)
        raise typer.Exit(2)
    console.print(f"Bài #[bold]{p['id']}[/] -> status={p['status']}, scheduled_at={p['scheduled_at']}")


@publish_app.command("export-pack")
def publish_export_pack(post_id: int = typer.Argument(..., help="ID bài đăng đã duyệt")) -> None:
    """Đóng gói file ZIP sẵn sàng đăng (yêu cầu đã duyệt và xác nhận bản quyền)."""
    from .publish import service

    try:
        pack = service.build_export_pack(post_id)
    except ValueError as e:
        typer.echo(f"Lỗi: {e}", err=True)
        raise typer.Exit(2)
    console.print(f"Đã tạo gói ZIP: [bold]{pack}[/]")


@publish_app.command("run")
def publish_run(post_id: int = typer.Argument(..., help="ID bài đăng đã duyệt")) -> None:
    """Thực thi đăng bài hoặc tạo export pack (bắt buộc đã duyệt & bản quyền)."""
    from .publish import PublishError, service

    try:
        p = service.publish_post(post_id)
    except (ValueError, PublishError) as e:
        typer.echo(f"Lỗi: {e}", err=True)
        raise typer.Exit(1 if isinstance(e, PublishError) else 2)
    console.print(f"Bài #[bold]{p['id']}[/] -> {p['status']} {p.get('remote_url') or p.get('export_path')}")


@publish_app.command("stats")
def publish_stats() -> None:
    """Thống kê tổng hợp công việc và hàng đợi đăng."""
    import json

    from .publish import store

    typer.echo(json.dumps(store.stats_summary(), ensure_ascii=False, indent=2))


models_app = typer.Typer(help="Quản lý model ONNX (tách giọng, đo cao độ, tìm mặt)")
app.add_typer(models_app, name="models")


@models_app.command("status")
def models_status_cmd() -> None:
    """Hiển thị trạng thái onnxruntime, swift-f0 và các model ONNX đã cài."""
    from rich.table import Table

    from .analysis import onnx_ai

    st = onnx_ai.models_status()
    console.print(
        f"ONNX Runtime: {'[green]Có[/]' if st['onnx'] else '[yellow]Chưa[/]'}"
        f" (CUDA: {'[green]Sẵn sàng[/]' if st['onnx_gpu'] else '[dim]CPU[/]'}) · "
        f"Swift-F0: {'[green]Có[/]' if st['swift_f0'] else '[yellow]Chưa[/]'}"
    )
    tbl = Table(show_header=True, header_style="bold")
    tbl.add_column("Model")
    tbl.add_column("Trạng thái")
    tbl.add_column("Dung lượng", justify="right")
    tbl.add_column("Đường dẫn")
    for label, key in (("Tách giọng MDX-Net", "mdx_vocal"), ("Đo cao độ FCPE", "fcpe_onnx"), ("Tìm mặt YuNet", "yunet")):
        m = st[key]
        tbl.add_row(
            label,
            "[green]Sẵn sàng[/]" if m["exists"] else "[yellow]Thiếu[/]",
            f"{m['size_mb']} MB" if m["exists"] else "-",
            m["path"],
        )
    console.print(tbl)


@models_app.command("download")
def models_download_cmd(force: bool = typer.Option(False, "--force", help="Tải lại kể cả khi file đã tồn tại")) -> None:
    """Tải UVR-MDX-NET-Voc_FT.onnx, YuNet (và export/tải fcpe.onnx nếu có thể)."""
    import importlib.util
    import os

    from . import config
    from .analysis import faces, onnx_ai

    mdx = onnx_ai.ensure_mdx_vocal(download=True, force=force)
    console.print(f"[green]✓[/] Tách giọng MDX-Net: {mdx} ({mdx.stat().st_size / (1024 * 1024):.1f} MB)")

    yunet = config.MODELS_DIR / faces.YUNET_PATH.name
    if force or not yunet.is_file():
        onnx_ai.download_file([faces.YUNET_URL], yunet, min_bytes=100_000)
    console.print(f"[green]✓[/] Tìm mặt YuNet: {yunet} ({yunet.stat().st_size / 1024:.1f} KB)")

    fcpe = onnx_ai.fcpe_onnx_path()
    if force or not fcpe.is_file():
        if os.environ.get("AUTOCLIP_FCPE_ONNX_URL", "").strip():
            got = onnx_ai.ensure_fcpe_onnx(download=True, force=force)
            if got:
                console.print(f"[green]✓[/] FCPE ONNX: {got} ({got.stat().st_size / (1024 * 1024):.1f} MB)")
        elif importlib.util.find_spec("torchfcpe") is not None and importlib.util.find_spec("onnx") is not None:
            models_export_fcpe_cmd(verify=True)
        else:
            console.print("[yellow]Lưu ý:[/] Chưa có fcpe.onnx — đo cao độ sẽ dùng Swift-F0 ONNX hoặc chạy "
                          "`autoclip-vn models export-fcpe` trên máy có PyTorch/onnx.")
    else:
        console.print(f"[green]✓[/] FCPE ONNX: {fcpe} ({fcpe.stat().st_size / (1024 * 1024):.1f} MB)")


@models_app.command("export-fcpe")
def models_export_fcpe_cmd(verify: bool = typer.Option(True, "--verify/--no-verify", help="Kiểm tra sai số sau khi export")) -> None:
    """Export model FCPE từ torchfcpe sang assets/models/fcpe.onnx."""
    import importlib.util
    import sys

    if importlib.util.find_spec("torchfcpe") is None or importlib.util.find_spec("torch") is None:
        typer.echo("Lỗi: cần cài nhóm dev/gpu (torch + torchfcpe + onnx) để export fcpe.onnx.", err=True)
        raise typer.Exit(2)
    if importlib.util.find_spec("onnx") is None:
        typer.echo("Lỗi: thiếu thư viện `onnx` (chạy `uv pip install onnx`).", err=True)
        raise typer.Exit(2)
    root = str(Path(__file__).resolve().parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    from scripts.export_onnx import export_fcpe_onnx

    out = export_fcpe_onnx(verify=verify)
    console.print(f"[green]✓[/] Đã export {out}")


@app.command("gpu-worker")
def gpu_worker_cmd(
    host: str = typer.Option("0.0.0.0", "--host", help="Địa chỉ bind cho GPU Worker"),
    port: int = typer.Option(8765, "--port", help="Cổng lắng nghe cho GPU Worker"),
    token: str = typer.Option("", "--token", help="Bearer token bảo mật (mặc định tự sinh ngẫu nhiên)"),
    tunnel: bool = typer.Option(True, "--tunnel/--no-tunnel", help="Mở link HTTPS công khai qua Cloudflare / Pinggy"),
    idle_minutes: int = typer.Option(15, "--idle-minutes", help="Tự tắt Worker nếu rảnh quá N phút (0 = tắt hẹn giờ)"),
    allow_no_token: bool = typer.Option(False, "--allow-no-token", help="Cho phép chạy không cần token (chỉ dùng nội bộ)"),
) -> None:
    """Chạy GPU Worker API (dùng trên Kaggle T4 / Colab / Server GPU để tăng tốc Studio tại máy)."""
    import os
    import secrets
    import uvicorn

    from . import gpu_worker

    os.environ["AUTOCLIP_DISABLE_REMOTE_GPU"] = "1"
    eff_token = token.strip() or os.environ.get("AUTOCLIP_WORKER_TOKEN", "").strip()
    if not eff_token and not allow_no_token:
        eff_token = secrets.token_urlsafe(24)
    if eff_token:
        os.environ["AUTOCLIP_WORKER_TOKEN"] = eff_token
    if allow_no_token:
        os.environ["AUTOCLIP_WORKER_ALLOW_NO_TOKEN"] = "1"
    if idle_minutes > 0:
        os.environ["AUTOCLIP_WORKER_IDLE_MIN"] = str(idle_minutes)
        gpu_worker.start_idle_watchdog(float(idle_minutes))

    tunnel_proc = None
    public_url = f"http://{host}:{port}"
    if tunnel:
        console.print("[cyan]Đang mở link HTTPS công khai (cloudflared / Pinggy / localhost.run)…[/]")
        try:
            tunnel_proc, public_url = gpu_worker.start_public_tunnel(port)
        except Exception as exc:
            console.print(f"[red]Lỗi mở tunnel:[/] {exc}")
            raise typer.Exit(2)

    console.print("[bold green]══ AutoClip VN GPU Worker sẵn sàng ══[/]")
    console.print(f"[bold]Worker URL:[/] [cyan]{public_url}[/]")
    if eff_token:
        console.print(f"[bold]Bearer Token:[/] [yellow]{eff_token}[/]")
    console.print("[dim]Dán URL + Token vào Studio -> Cài đặt -> Tăng tốc GPU từ xa (Remote GPU).[/]")

    server = uvicorn.Server(uvicorn.Config(gpu_worker.worker_app, host=host, port=port, log_level="info"))
    gpu_worker.register_runtime(server=server, tunnel_proc=tunnel_proc)
    try:
        server.run()
    finally:
        gpu_worker._stop_tunnel_proc(tunnel_proc)


@app.command()
def doctor(
    json_out: bool = typer.Option(False, "--json", help="Xuất JSON"),
) -> None:
    """Chẩn đoán môi trường chạy AutoClip-VN."""
    import json

    from . import doctor as doctor_mod

    rep = doctor_mod.run_doctor()
    if json_out:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print(doctor_mod.format_doctor_text(rep))
    if rep["summary"]["fail"] > 0:
        raise typer.Exit(1)


@app.command()
def mcp() -> None:
    """Chạy MCP server (JSON-RPC 2.0 qua stdio)."""
    rpc_fd = os.dup(1)
    rpc_out = os.fdopen(rpc_fd, "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    from . import mcp_server

    mcp_server.serve(sys.stdin, rpc_out)


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    app()
