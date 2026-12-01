from __future__ import annotations

from pathlib import Path
from typing import Optional

from .threads import apply_thread_caps, configured

apply_thread_caps(configured())  # trước các import nặng (numpy/torch/cv2) để biến môi trường có hiệu lực

import typer  # noqa: E402
from rich.console import Console  # noqa: E402

from . import trace  # noqa: E402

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
    work_dir: Path = typer.Option(Path("work"), help="Thư mục cache"),
    out_dir: Path = typer.Option(Path("out"), help="Thư mục kết quả"),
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


@app.command()
def notcao(
    source: str = typer.Argument(..., help="Link / 'ytsearch1:...' / file video có giọng hát"),
    duration: float = typer.Option(32.0, "--duration", "-d", help="Độ dài tối thiểu (giây)"),
    pre_roll: float = typer.Option(22.0, help="Số giây dẫn trước nốt cao nhất"),
    brand: str = typer.Option("TÊN KÊNH", help="Tên kênh trên nhãn góc trên"),
    work_dir: Path = typer.Option(Path("work")),
    out_dir: Path = typer.Option(Path("out")),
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
    uvicorn.run("autoclip_vn.studio.app:app", host=host, port=port, log_level="warning")


@app.command()
def analyze(
    source: str = typer.Argument(...),
    duration: float = typer.Option(30.0, "--duration", "-d"),
    work_dir: Path = typer.Option(Path("work")),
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


bench_app = typer.Typer(help="Đo chuẩn hiệu năng (ghi JSON vào docs/superpowers/bench/).")
app.add_typer(bench_app, name="bench")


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


if __name__ == "__main__":
    app()
