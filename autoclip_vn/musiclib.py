"""Thư viện nhạc nền có giấy phép: quét thư mục, kiểm manifest & symlink, chọn bài xác định."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from . import media

EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}
MIN_SECONDS = 5.0


@dataclass(frozen=True)
class Track:
    path: Path
    title: str
    artist: str
    license: str
    source_url: str
    attribution: str
    duration: float


@dataclass
class ScanResult:
    tracks: list[Track]
    rejected: list[tuple[str, str]]


def _load_dir_licenses(root: Path) -> dict[str, dict]:
    p = root / "LICENSES.json"
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, dict] = {}
    items = raw.get("tracks") if isinstance(raw, dict) and isinstance(raw.get("tracks"), list) else raw
    if isinstance(items, list):
        for row in items:
            if isinstance(row, dict) and isinstance(row.get("file"), str):
                out[row["file"]] = row
    elif isinstance(items, dict):
        for k, v in items.items():
            if isinstance(k, str) and isinstance(v, dict):
                out[k] = v
    return out


def _manifest_for(track_path: Path, bulk: dict[str, dict]) -> dict | None:
    side = track_path.with_name(track_path.name + ".license.json")
    if side.is_file():
        try:
            data = json.loads(side.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None
    return bulk.get(track_path.name)


def _audio_duration(path: Path) -> float | None:
    try:
        data = media.probe(path)
    except Exception:  # noqa: BLE001
        return None
    a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if a is None:
        return None
    for src in (a.get("duration"), data.get("format", {}).get("duration")):
        if src is not None:
            try:
                val = float(src)
                if val > 0:
                    return val
            except (TypeError, ValueError):
                pass
    return None


def scan(dir: str | Path) -> ScanResult:
    """Quét một cấp trong `dir`; chỉ nhận track có manifest hợp lệ và không trỏ ra ngoài thư mục."""
    if not dir:
        return ScanResult([], [])
    root = Path(dir)
    if not root.is_dir():
        return ScanResult([], [])
    root_res = root.resolve()
    bulk = _load_dir_licenses(root)
    tracks: list[Track] = []
    rejected: list[tuple[str, str]] = []

    for p in sorted(root.iterdir(), key=lambda x: x.name):
        if p.name.endswith(".license.json") or p.name == "LICENSES.json":
            continue
        if p.is_symlink():
            try:
                resolved = p.resolve()
                if not resolved.is_relative_to(root_res):
                    rejected.append((p.name, "liên kết ra ngoài thư mục"))
                    continue
            except OSError:
                rejected.append((p.name, "liên kết không hợp lệ"))
                continue
        if not p.is_file() or p.suffix.lower() not in EXTS:
            continue
        meta = _manifest_for(p, bulk)
        if not meta:
            rejected.append((p.name, "thiếu giấy phép"))
            continue
        lic = str(meta.get("license") or "").strip()
        title = str(meta.get("title") or "").strip()
        if not lic or not title:
            rejected.append((p.name, "thiếu giấy phép"))
            continue
        dur = _audio_duration(p)
        if dur is None:
            rejected.append((p.name, "không giải mã được"))
            continue
        if dur < MIN_SECONDS:
            rejected.append((p.name, "ngắn hơn 5 s"))
            continue
        tracks.append(Track(
            path=p,
            title=title,
            artist=str(meta.get("artist") or "").strip(),
            license=lic,
            source_url=str(meta.get("source_url") or "").strip(),
            attribution=str(meta.get("attribution") or "").strip(),
            duration=round(dur, 3),
        ))
    return ScanResult(tracks=tracks, rejected=rejected)


def pick(tracks: list[Track], need: float, *, name: str = "", seed: str = "") -> Track | None:
    if not tracks:
        return None
    if name:
        if ".." in name or "/" in name or "\\" in name:
            return None
        return next((t for t in tracks if t.path.name == name), None)
    pool = [t for t in tracks if t.duration >= need]
    if not pool:
        max_d = max(t.duration for t in tracks)
        pool = [t for t in tracks if abs(t.duration - max_d) < 0.05]
    pool.sort(key=lambda t: t.path.name)
    idx = int(hashlib.sha1(seed.encode("utf-8")).hexdigest(), 16) % len(pool)
    return pool[idx]


def manifest_entry(t: Track, used_seconds: float, looped: bool) -> dict:
    return {
        "file": t.path.name,
        "title": t.title,
        "artist": t.artist,
        "license": t.license,
        "source_url": t.source_url,
        "attribution": t.attribution,
        "used_seconds": round(float(used_seconds), 2),
        "looped": bool(looped),
    }
