"""Nạp nguồn: link (yt-dlp) hoặc file cục bộ -> work/<id>/source.mp4 (+ phụ đề json3 nếu có)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from rich.console import Console

from .cachefs import atomic_replace, build_once, locked
from .media import video_info
from .models import SourceInfo
from .store import source_fingerprint

console = Console()


def _is_url(s: str) -> bool:
    return bool(re.match(r"^(https?://|ytsearch\d*:)", s))


def _safe_id(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", s)[:64]


def ingest(source: str, work_root: Path, report: dict | None = None) -> tuple[SourceInfo, Path]:
    """Trả về (SourceInfo, thư mục làm việc). Có cache: chạy lại không tải lại."""
    work_root.mkdir(parents=True, exist_ok=True)
    if _is_url(source):
        return _ingest_url(source, work_root, report)
    return _ingest_file(Path(source), work_root, report)


ALLOWED_EXT = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".mp3", ".m4a", ".wav", ".flac", ".ogg", ".aac"}


def _ingest_file(path: Path, work_root: Path, report: dict | None = None) -> tuple[SourceInfo, Path]:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() not in ALLOWED_EXT:
        raise ValueError(f"Định dạng file không được hỗ trợ: {path.suffix or '(không đuôi)'}")
    size = path.stat().st_size
    if size <= 0:
        raise ValueError(f"File đầu vào rỗng: {path.name}")
    h = hashlib.sha1()
    with path.open("rb") as f:
        h.update(f.read(8 * 1024 * 1024))
    h.update(str(size).encode())
    sid = f"file_{h.hexdigest()[:12]}"
    work = work_root / sid
    work.mkdir(exist_ok=True)
    dst = work / f"source{path.suffix.lower() or '.mp4'}"
    from .cachefs import build_once

    def copy(tmp):
        if report is not None:
            report["fetched"] = True  # đã chép thật, không dùng lại file có sẵn
        shutil.copy2(path, tmp)

    build_once(dst, copy, valid=lambda p: p.stat().st_size > 0 and p.stat().st_size == size)
    info = video_info(dst)
    return (
        SourceInfo(id=sid, title=path.stem, video_path=str(dst), duration=info["duration"],
                   width=info["width"], height=info["height"], fps=info["fps"],
                   fp=source_fingerprint(dst)),
        work,
    )


def _extract_chapters(raw: dict) -> list[dict]:
    out: list[dict] = []
    for ch in raw.get("chapters") or []:
        if not isinstance(ch, dict):
            continue
        try:
            s = float(ch["start_time"])
            e = float(ch["end_time"])
        except (KeyError, TypeError, ValueError):
            continue
        if e > s >= 0:
            out.append({"title": str(ch.get("title") or ""), "start_time": s, "end_time": e})
    return out


def _extract_heatmap(raw: dict) -> list[dict]:
    out: list[dict] = []
    for hm in raw.get("heatmap") or []:
        if not isinstance(hm, dict):
            continue
        try:
            s = float(hm["start_time"])
            e = float(hm["end_time"])
            v = float(hm.get("value", 0.0))
        except (KeyError, TypeError, ValueError):
            continue
        if e > s >= 0:
            out.append({"start_time": s, "end_time": e, "value": v})
    return out


_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")


def _extract_youtube_id(url: str) -> str | None:
    """Trích YouTube video ID chuẩn hoá từ URL youtube.com / youtu.be."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return None
    host = (parsed.hostname or "").lower()
    vid: str | None = None
    if host in ("youtu.be", "www.youtu.be"):
        parts = [p for p in parsed.path.split("/") if p]
        vid = parts[0] if parts else None
    elif host.endswith("youtube.com") or host.endswith("youtube-nocookie.com"):
        if parsed.path == "/watch":
            vid = (parse_qs(parsed.query).get("v") or [None])[0]
        else:
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2 and parts[0] in ("shorts", "live", "embed", "v"):
                vid = parts[1]
    if vid and _YT_ID_RE.fullmatch(vid):
        return vid
    return None


def _valid_cached_work(work: Path) -> dict | None:
    video = work / "source.mp4"
    meta_path = work / "meta.json"
    if not video.is_file() or video.stat().st_size <= 0 or not meta_path.is_file():
        return None
    return _read_meta(meta_path)


def _find_cached_meta(url: str, work_root: Path) -> tuple[Path, dict] | None:
    """Tìm work/<id>/meta.json khớp URL đã nạp (khi source.mp4 hợp lệ) để tránh gọi yt-dlp lại."""
    if url.lower().startswith("ytsearch"):
        return None

    # Ưu tiên tra cứu O(1) theo YouTube video ID chuẩn hoá.
    yt_id = _extract_youtube_id(url)
    if yt_id:
        for prefix in ("Youtube", "youtube"):
            cand_work = work_root / _safe_id(f"{prefix}_{yt_id}")
            if cand_work.is_dir():
                data = _valid_cached_work(cand_work)
                if data is not None:
                    return cand_work, data

    for mp in sorted(work_root.glob("*/meta.json")):
        work = mp.parent
        data = _valid_cached_work(work)
        if data is None:
            continue
        if data.get("source_url") == url or data.get("webpage_url") == url:
            return work, data
        if yt_id:
            wp_id = _extract_youtube_id(str(data.get("webpage_url") or ""))
            src_id = _extract_youtube_id(str(data.get("source_url") or ""))
            if yt_id in (wp_id, src_id):
                return work, data
    return None


def _read_meta(meta_path: Path) -> dict | None:
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _write_meta(meta_path: Path, payload: dict) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    atomic_replace(meta_path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def _ingest_url(url: str, work_root: Path, report: dict | None = None) -> tuple[SourceInfo, Path]:
    cached = _find_cached_meta(url, work_root)
    if cached is not None:
        work, meta_doc = cached
        video = work / "source.mp4"
        existing_subs = sorted(work.glob("subs*.json3"))
        subtitle = existing_subs[0] if existing_subs else None
        info = video_info(video)
        sid = str(meta_doc.get("id") or work.name)
        return (
            SourceInfo(
                id=sid,
                title=str(meta_doc.get("title") or ""),
                uploader=str(meta_doc.get("uploader") or ""),
                url=meta_doc.get("webpage_url") or url,
                video_path=str(video),
                duration=info["duration"],
                width=info["width"],
                height=info["height"],
                fps=info["fps"],
                subtitle_path=str(subtitle) if subtitle else None,
                fp=source_fingerprint(video),
                chapters=meta_doc.get("chapters") if isinstance(meta_doc.get("chapters"), list) else [],
                heatmap=meta_doc.get("heatmap") if isinstance(meta_doc.get("heatmap"), list) else [],
            ),
            work,
        )

    import yt_dlp

    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noplaylist": True}) as ydl:
        meta = ydl.extract_info(url, download=False)
    if meta.get("_type") == "playlist":
        entries = [e for e in (meta.get("entries") or []) if e]
        if not entries:
            raise RuntimeError("Không tìm thấy kết quả nào cho nguồn này")
        meta = entries[0]
    sid = _safe_id(f"{meta.get('extractor_key', 'web')}_{meta['id']}")
    work = work_root / sid
    work.mkdir(exist_ok=True)
    video = work / "source.mp4"
    meta_path = work / "meta.json"
    chapters = _extract_chapters(meta)
    heatmap = _extract_heatmap(meta)

    with locked(video):  # job khác cùng URL đợi ở đây rồi dùng lại file đã tải
        if not video.is_file() or video.stat().st_size <= 0:
            if report is not None:
                report["fetched"] = True
            _download_video(meta, work, video)
        meta_doc = _read_meta(meta_path)
        if meta_doc is None:
            meta_doc = {
                "id": sid,
                "source_url": url,
                "webpage_url": meta.get("webpage_url") or url,
                "title": meta.get("title", ""),
                "uploader": meta.get("uploader") or meta.get("channel") or "",
                "chapters": chapters,
                "heatmap": heatmap,
            }
            _write_meta(meta_path, meta_doc)
        subtitle = _download_subs(meta, work)
    info = video_info(video)
    return (
        SourceInfo(
            id=sid,
            title=str(meta_doc.get("title") or meta.get("title", "")),
            uploader=str(meta_doc.get("uploader") or meta.get("uploader") or meta.get("channel") or ""),
            url=meta_doc.get("webpage_url") or meta.get("webpage_url"),
            video_path=str(video),
            duration=info["duration"],
            width=info["width"],
            height=info["height"],
            fps=info["fps"],
            subtitle_path=str(subtitle) if subtitle else None,
            fp=source_fingerprint(video),
            chapters=meta_doc.get("chapters") if isinstance(meta_doc.get("chapters"), list) else chapters,
            heatmap=meta_doc.get("heatmap") if isinstance(meta_doc.get("heatmap"), list) else heatmap,
        ),
        work,
    )


def _download_video(meta: dict, work: Path, video: Path) -> None:
    import yt_dlp

    console.print(f"[cyan]Tải:[/] {meta.get('title')}")
    opts = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        # Ưu tiên ≤1080p, mp4/m4a để ghép không cần encode lại.
        "format": "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]/b",
        "merge_output_format": "mp4",
        "outtmpl": str(work / "source.%(ext)s"),
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([meta["webpage_url"]])
    if not video.exists():
        cands = sorted(c for c in work.glob("source.*") if c.suffix != ".part")
        if not cands:
            raise RuntimeError("yt-dlp không tạo ra file video")
        cands[0].rename(video)


def _download_subs(meta: dict, work: Path) -> Path | None:
    existing = sorted(work.glob("subs*.json3"))
    if existing:
        return existing[0]
    langs = list((meta.get("subtitles") or {}).keys()) + list((meta.get("automatic_captions") or {}).keys())
    # Ưu tiên phụ đề thủ công tiếng Việt, sau đó phụ đề tự động gốc tiếng Việt.
    wanted = [l for l in ("vi", "vi-VN", "vi-orig") if l in langs]
    if not wanted:
        return None
    import yt_dlp

    opts = {
        "quiet": True, "no_warnings": True, "skip_download": True,
        "writesubtitles": True, "writeautomaticsub": True,
        "subtitleslangs": wanted[:1], "subtitlesformat": "json3",
        "outtmpl": str(work / "subs.%(ext)s"),
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([meta["webpage_url"]])
    except Exception as e:  # phụ đề là tuỳ chọn
        console.print(f"[yellow]Không tải được phụ đề:[/] {e}")
        return None
    found = sorted(work.glob("subs*.json3"))
    return found[0] if found else None
