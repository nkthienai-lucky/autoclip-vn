"""Chọn N đoạn viral từ video dài (YouTube/podcast): phân tích ngữ nghĩa qua LLM + fallback Heatmap/RMS."""

from __future__ import annotations

import json
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from pydantic import BaseModel, Field

from .. import ai_usage, settings
from ..models import LyricLine, SourceInfo

_SYSTEM_PROMPT = """Bạn là biên tập viên video ngắn (TikTok / Reels / Shorts) chuyên cắt các đoạn viral từ podcast, talkshow và video dài tiếng Việt.
Nhiệm vụ: đọc bản ghi lời thoại có mốc thời gian [start-end] và tìm những đoạn độc lập có sức hút cao nhất:
- Mở đầu bằng hook mạnh (câu hỏi gây tò mò, quan điểm sắc bén, tình huống bất ngờ hoặc cảm xúc cao).
- Nội dung trọn vẹn một ý / một câu chuyện trong khoảng thời lượng mục tiêu.
- Không cắt ngang giữa câu.

Chỉ trả về JSON hợp lệ theo đúng cấu trúc:
{
  "clips": [
    {
      "start": 12.5,
      "end": 48.0,
      "virality_score": 8.6,
      "hook_score": 8.8,
      "story_score": 8.4,
      "title": "Tiêu đề ngắn gọn IN HOA được (<= 80 ký tự)",
      "card_dark": "Vế đầu thẻ hook kết thúc bằng dấu hai chấm:",
      "card_highlight": "vế sau giải thích/bình luận tự nhiên, gợi tò mò",
      "caption": "1 câu caption ngắn đăng bài (<= 90 ký tự)",
      "hashtags": ["#podcast", "#xuhuong", "#shorts"],
      "reason": "Lý do đoạn này dễ viral"
    }
  ]
}"""

_JSON_BLOCK_RE = re.compile(r"\{.*\}", flags=re.S)
_FENCE_RE = re.compile(r"^```(?:json)?|```$", flags=re.M)
_ORIG_HTTPX_POST = httpx.post


def _safe_score(v: Any, default: float = 0.0) -> float:
    """Chuyển đổi điểm số từ LLM sang float an toàn, tránh crash khi gặp chuỗi/None/NaN."""
    if v is None:
        return default
    try:
        val = float(v)
    except (TypeError, ValueError):
        return default
    return val if math.isfinite(val) else default


def _fallback_source(tag: str) -> str:
    return "heatmap" if tag == "fallback_heatmap" else "loudness"


class ViralCandidate(BaseModel):
    """Ứng viên clip viral được chọn từ nguồn dài."""

    start: float
    end: float
    virality_score: float = 0.0
    hook_score: float = 0.0
    story_score: float = 0.0
    title: str = ""
    card_dark: str = ""
    card_highlight: str = ""
    caption: str = ""
    hashtags: list[str] = Field(default_factory=list)
    reason: str = ""
    source: str = "llm"


def _iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0.0:
        return 0.0
    union = max(0.0, a_end - a_start) + max(0.0, b_end - b_start) - inter
    return inter / union if union > 0.0 else 0.0


def _dedupe_iou(candidates: list[ViralCandidate], max_clips: int, iou_thresh: float = 0.35) -> list[ViralCandidate]:
    ranked = sorted(candidates, key=lambda c: c.virality_score, reverse=True)
    kept: list[ViralCandidate] = []
    for cand in ranked:
        if any(_iou(cand.start, cand.end, k.start, k.end) > iou_thresh for k in kept):
            continue
        kept.append(cand)
        if len(kept) >= max_clips:
            break
    return kept


def _snap_boundary(t: float, boundaries: list[float], max_delta: float = 1.5) -> float:
    if not boundaries:
        return t
    near = [b for b in boundaries if abs(b - t) <= max_delta]
    return min(near, key=lambda b: abs(b - t)) if near else t


def _snap_candidate(start: float, end: float, lines: list[LyricLine], duration: float,
                    min_s: float, max_s: float, tolerance: float = 1.5) -> tuple[float, float]:
    starts = [ln.start for ln in lines]
    ends = [ln.end for ln in lines]
    s = max(0.0, _snap_boundary(start, starts, tolerance))
    e = min(duration, _snap_boundary(end, ends, tolerance))
    if min_s - 0.1 <= (e - s) <= max_s + 0.1 and e > s:
        return round(s, 3), round(e, 3)
    return round(max(0.0, start), 3), round(min(duration, end), 3)


def _heatmap_bonus(start: float, end: float, heatmap: list[dict]) -> float:
    """Tính điểm thưởng 0..1.0 từ độ tương tác Most Replayed của YouTube."""
    if not heatmap or end <= start:
        return 0.0
    vals = [float(hm.get("value") or 0.0) for hm in heatmap if isinstance(hm, dict)]
    vmax = max(vals) if vals else 0.0
    if vmax <= 0.0:
        return 0.0
    weighted = 0.0
    covered = 0.0
    for hm in heatmap:
        if not isinstance(hm, dict):
            continue
        try:
            hs = float(hm["start_time"])
            he = float(hm["end_time"])
            hv = float(hm.get("value") or 0.0) / vmax
        except (KeyError, TypeError, ValueError):
            continue
        ov = max(0.0, min(end, he) - max(start, hs))
        if ov > 0:
            weighted += ov * max(0.0, min(1.0, hv))
            covered += ov
    if covered <= 0.0:
        return 0.0
    avg = weighted / (end - start)
    return round(min(1.0, avg * 1.2), 2)


def _sliding_windows(
    start: float,
    end: float,
    title: str = "",
    *,
    win_s: float = 300.0,
    overlap: float = 45.0,
) -> list[tuple[float, float, str]]:
    if end <= start:
        return []
    if (end - start) <= win_s:
        return [(round(start, 3), round(end, 3), title)]
    step = max(1.0, win_s - overlap)
    windows: list[tuple[float, float, str]] = []
    cur = start
    while cur < end:
        w_end = min(end, cur + win_s)
        windows.append((round(cur, 3), round(w_end, 3), title))
        if w_end >= end:
            break
        cur += step
    return windows


def _segment_windows(source: SourceInfo, lines: list[LyricLine]) -> list[tuple[float, float, str]]:
    """Tiền phân đoạn: ưu tiên chapters (cắt nhỏ >480s, yêu cầu độ phủ >=80%), không thì trượt cửa sổ 300s (overlap 45s)."""
    dur = max(0.0, float(source.duration))
    if dur <= 0.0:
        if lines:
            dur = max(ln.end for ln in lines)
        else:
            return []

    chapter_windows: list[tuple[float, float, str]] = []
    chapter_intervals: list[tuple[float, float]] = []
    for ch in source.chapters or []:
        if not isinstance(ch, dict):
            continue
        try:
            s = max(0.0, float(ch["start_time"]))
            e = min(dur, float(ch["end_time"]))
        except (KeyError, TypeError, ValueError):
            continue
        if e - s < 15.0:
            continue
        title = str(ch.get("title") or "").strip()
        chapter_intervals.append((s, e))
        if (e - s) > 480.0:
            chapter_windows.extend(_sliding_windows(s, e, title, win_s=300.0, overlap=45.0))
        else:
            chapter_windows.append((round(s, 3), round(e, 3), title))

    if chapter_windows:
        merged: list[list[float]] = []
        for s, e in sorted(chapter_intervals):
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        covered = sum(b - a for a, b in merged)
        if covered >= 0.8 * dur:
            return chapter_windows

    return _sliding_windows(0.0, dur, "", win_s=300.0, overlap=45.0)


def _extract_json_obj(text: str) -> dict[str, Any]:
    cleaned = _FENCE_RE.sub("", (text or "").strip()).strip()
    m = _JSON_BLOCK_RE.search(cleaned)
    if not m:
        raise ValueError("LLM không trả về JSON hợp lệ")
    data = json.loads(m.group(0))
    if not isinstance(data, dict):
        raise ValueError("Phản hồi LLM không phải JSON object")
    return data


def _normalize_hashtags(raw: Any, fallback_title: str) -> list[str]:
    tags: list[str] = []
    if isinstance(raw, list):
        for item in raw:
            s = re.sub(r"\s+", "", str(item or "").strip())
            if not s:
                continue
            if not s.startswith("#"):
                s = f"#{s}"
            if len(s) > 1 and s not in tags:
                tags.append(s[:40])
    if not tags:
        slug_word = re.sub(r"[^A-Za-z0-9]", "", fallback_title)[:20].lower()
        tags = [f"#{slug_word}" if slug_word else "#podcast", "#viral", "#shorts"]
    return tags[:6]


def _default_copy_fields(source: SourceInfo, title: str, snippet: str, idx: int) -> dict[str, Any]:
    clean_title = (title or snippet[:60] or source.title or f"Đoạn hay #{idx + 1}").strip()
    base_name = (source.title or "Video").strip()[:45]
    return {
        "title": clean_title[:80],
        "card_dark": f"{base_name}:",
        "card_highlight": clean_title[:120],
        "caption": clean_title[:90],
        "hashtags": _normalize_hashtags([], clean_title),
    }


def _normalize_rms_curve(curve: np.ndarray, n_bins: int) -> np.ndarray:
    hi = float(np.percentile(curve, 98)) if np.any(curve > 0) else 0.0
    if hi > 1e-9:
        return np.clip(curve / hi, 0.0, 1.0)
    m = float(curve.max()) if len(curve) else 0.0
    return curve / m if m > 1e-9 else np.zeros(n_bins, dtype=np.float32)


def _rms_curve(
    source: SourceInfo,
    n_bins: int,
    dt: float,
    *,
    work_dir: Path | None = None,
    audio_path: Path | None = None,
    precomputed_energy: list[float] | None = None,
) -> np.ndarray:
    """Tính đường cong RMS chuẩn hoá 0..1 theo bước dt giây (stream O(1) RAM)."""
    if precomputed_energy:
        arr = np.asarray(precomputed_energy, dtype=np.float32)
        if len(arr) > 0:
            x_old = np.linspace(0.0, 1.0, len(arr))
            x_new = np.linspace(0.0, 1.0, n_bins)
            interp = np.interp(x_new, x_old, arr)
            m = float(interp.max())
            return interp / m if m > 1e-9 else np.zeros(n_bins, dtype=np.float32)

    candidates: list[Path] = []
    if audio_path is not None:
        candidates.append(Path(audio_path))
    if work_dir is not None:
        candidates.append(Path(work_dir) / "audio22k.wav")
    if source.video_path:
        candidates.append(Path(source.video_path))

    for media_p in candidates:
        if not media_p.is_file():
            continue
        if media_p.suffix.lower() in (".wav", ".flac", ".ogg"):
            try:
                import soundfile as sf

                with sf.SoundFile(str(media_p)) as f:
                    hop = max(1, int(round(int(f.samplerate) * dt)))
                    curve = np.zeros(n_bins, dtype=np.float32)
                    got = False
                    for b in range(n_bins):
                        blk = f.read(frames=hop, dtype="float32", always_2d=True)
                        if len(blk) == 0:
                            break
                        got = True
                        mono = blk.mean(axis=1) if blk.shape[1] > 1 else blk[:, 0]
                        curve[b] = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
                if got:
                    return _normalize_rms_curve(curve, n_bins)
            except Exception:  # noqa: BLE001
                pass

        sr = 8000
        hop = max(1, int(round(sr * dt)))
        curve = np.zeros(n_bins, dtype=np.float32)
        proc = None
        try:
            proc = subprocess.Popen(
                ["ffmpeg", "-v", "error", "-i", str(media_p), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            stdout = proc.stdout
            leftover = b""
            sum_sq = 0.0
            count = 0
            bin_idx = 0
            got_samples = False
            if stdout is not None:
                while True:
                    chunk = stdout.read(65536)
                    if not chunk:
                        break
                    if bin_idx >= n_bins:
                        continue
                    data = leftover + chunk
                    usable = (len(data) // 4) * 4
                    leftover = data[usable:]
                    if usable == 0:
                        continue
                    arr = np.frombuffer(data[:usable], dtype=np.float32)
                    got_samples = True
                    pos = 0
                    n_arr = len(arr)
                    while pos < n_arr and bin_idx < n_bins:
                        take = min(hop - count, n_arr - pos)
                        seg = arr[pos : pos + take]
                        sum_sq += float(np.sum(np.square(seg, dtype=np.float64)))
                        count += take
                        pos += take
                        if count >= hop:
                            curve[bin_idx] = math.sqrt(sum_sq / count)
                            bin_idx += 1
                            sum_sq = 0.0
                            count = 0
            rc = proc.wait(timeout=120)
            if rc == 0 and got_samples:
                if count > 0 and bin_idx < n_bins:
                    curve[bin_idx] = math.sqrt(sum_sq / count)
                return _normalize_rms_curve(curve, n_bins)
        except Exception:  # noqa: BLE001
            if proc is not None:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:  # noqa: BLE001
                    pass
        finally:
            if proc is not None and proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:  # noqa: BLE001
                    pass
    return np.zeros(n_bins, dtype=np.float32)


def fallback_peaks(
    source: SourceInfo,
    lines: list[LyricLine],
    opts: dict[str, Any],
    *,
    work_dir: Path | None = None,
    audio_path: Path | None = None,
    reason: str = "",
) -> tuple[list[ViralCandidate], str]:
    """Fallback khi không có LLM hoặc LLM lỗi 429/5xx/timeout: dùng Heatmap + Audio RMS + snap câu."""
    dur = max(0.0, float(source.duration))
    max_clips = max(1, int(opts.get("max_clips") or 5))
    min_s = float(opts.get("min_clip_s") or 20.0)
    max_s = max(min_s, float(opts.get("max_clip_s") or 60.0))
    if dur < min_s:
        return [], "fallback_loudness"

    dt = 1.0
    n_bins = max(1, int(math.ceil(dur / dt)))

    hm_curve = np.zeros(n_bins, dtype=np.float32)
    for hm in source.heatmap or []:
        if not isinstance(hm, dict):
            continue
        try:
            hs = float(hm["start_time"])
            he = float(hm["end_time"])
            hv = max(0.0, float(hm.get("value") or 0.0))
        except (KeyError, TypeError, ValueError):
            continue
        i0 = max(0, int(hs / dt))
        i1 = min(n_bins, max(i0 + 1, int(math.ceil(he / dt))))
        hm_curve[i0:i1] = np.maximum(hm_curve[i0:i1], hv)
    hm_max = float(hm_curve.max()) if len(hm_curve) else 0.0
    has_heatmap = hm_max > 1e-9
    if has_heatmap:
        hm_curve = hm_curve / hm_max

    rms = _rms_curve(
        source,
        n_bins,
        dt,
        work_dir=work_dir,
        audio_path=audio_path,
        precomputed_energy=opts.get("energy"),
    )
    has_rms = float(rms.max()) > 1e-9

    if has_heatmap and has_rms:
        combined = 0.65 * hm_curve + 0.35 * rms
        src_tag = "fallback_heatmap"
    elif has_heatmap:
        combined = hm_curve
        src_tag = "fallback_heatmap"
    else:
        combined = rms
        src_tag = "fallback_loudness"

    target_dur = min(dur, min(max_s, max(min_s, (min_s + max_s) / 2.0)))
    win_bins = max(1, int(round(target_dur / dt)))
    if win_bins >= n_bins:
        win_scores = [(0, float(combined.mean()) if len(combined) else 0.5)]
    else:
        csum = np.concatenate([[0.0], np.cumsum(combined, dtype=np.float64)])
        win_scores = [
            (i, float((csum[i + win_bins] - csum[i]) / win_bins))
            for i in range(0, n_bins - win_bins + 1)
        ]
        win_scores.sort(key=lambda x: x[1], reverse=True)

    max_ws = max((s for _, s in win_scores), default=1.0)
    raw_cands: list[ViralCandidate] = []
    for idx, (bin_idx, wscore) in enumerate(win_scores):
        s_raw = bin_idx * dt
        e_raw = min(dur, s_raw + target_dur)
        if e_raw - s_raw < min_s:
            s_raw = max(0.0, e_raw - min_s)
        s_snap, e_snap = _snap_candidate(s_raw, e_raw, lines, dur, min_s, max_s, tolerance=2.5)
        if not (min_s - 0.1 <= (e_snap - s_snap) <= max_s + 0.1):
            s_snap, e_snap = round(s_raw, 3), round(e_raw, 3)

        if any(_iou(s_snap, e_snap, c.start, c.end) > 0.35 for c in raw_cands):
            continue

        snippet = " ".join(ln.text for ln in lines if ln.end > s_snap and ln.start < e_snap)[:120]
        rel = (wscore / max_ws) if max_ws > 1e-9 else 0.5
        score = round(min(9.5, max(6.5, 6.5 + 3.0 * rel)), 2)
        copy = _default_copy_fields(source, "", snippet, len(raw_cands))
        why = "Đỉnh tương tác Most Replayed" if src_tag == "fallback_heatmap" else "Đỉnh năng lượng âm thanh (RMS)"
        if reason:
            why = f"{why} ({reason})"
        raw_cands.append(
            ViralCandidate(
                start=s_snap,
                end=e_snap,
                virality_score=score,
                hook_score=score,
                story_score=round(max(6.0, score - 0.3), 2),
                title=copy["title"],
                card_dark=copy["card_dark"],
                card_highlight=copy["card_highlight"],
                caption=copy["caption"],
                hashtags=copy["hashtags"],
                reason=why,
                source=src_tag,
            )
        )
        if len(raw_cands) >= max_clips:
            break

    return raw_cands, src_tag


def select_viral_clips(
    source: SourceInfo,
    lines: list[LyricLine],
    opts: dict[str, Any],
    *,
    work_dir: Path | None = None,
    audio_path: Path | None = None,
) -> tuple[list[ViralCandidate], dict[str, Any]]:
    """Chọn tối đa `max_clips` đoạn viral từ `source` + `lines`, fallback tự động khi LLM không khả dụng."""
    max_clips = max(1, int(opts.get("max_clips") or 5))
    min_s = float(opts.get("min_clip_s") or 20.0)
    max_s = max(min_s, float(opts.get("max_clip_s") or 60.0))
    min_score = float(opts.get("min_score") if opts.get("min_score") is not None else 6.5)

    dur = max(0.0, float(source.duration))
    if dur <= 0.0:
        return [], {"mode": "empty", "fallback": False, "fallback_reason": "", "fallback_source": "", "total_windows": 0}

    llm_cfg = settings.load().get("llm") or {}
    base_url = str(llm_cfg.get("base_url") or "").strip().rstrip("/")
    api_key = str(llm_cfg.get("api_key") or "").strip()
    model = str(llm_cfg.get("model") or "").strip()

    if not (base_url and api_key and model):
        cands, tag = fallback_peaks(source, lines, opts, work_dir=work_dir, audio_path=audio_path, reason="chưa cấu hình LLM")
        return cands, {
            "mode": tag,
            "fallback": True,
            "fallback_reason": "missing_llm_config",
            "fallback_source": _fallback_source(tag),
            "total_windows": 0,
        }

    if not lines:
        cands, tag = fallback_peaks(source, lines, opts, work_dir=work_dir, audio_path=audio_path, reason="không có lời thoại")
        return cands, {
            "mode": tag,
            "fallback": True,
            "fallback_reason": "no_transcript",
            "fallback_source": _fallback_source(tag),
            "total_windows": 0,
        }

    windows = _segment_windows(source, lines)
    llm_candidates: list[ViralCandidate] = []
    fallback_reason = ""

    headers = {"Authorization": f"Bearer {api_key}"}
    with httpx.Client(timeout=60.0) as client:
        post_fn = httpx.post if httpx.post is not _ORIG_HTTPX_POST else client.post
        for w_idx, (ws, we, ch_title) in enumerate(windows):
            win_lines = [ln for ln in lines if ln.end > ws and ln.start < we]
            if not win_lines:
                continue
            transcript_txt = "\n".join(f"[{ln.start:.1f}-{ln.end:.1f}] {ln.text}" for ln in win_lines)
            if len(transcript_txt) > 14000:
                transcript_txt = transcript_txt[:14000]
            user_msg = (
                f"Tiêu đề video: {source.title or 'Không rõ'}\n"
                f"Kênh: {source.uploader or '?'}\n"
                f"Chương/cửa sổ #{w_idx + 1}: {ws:.1f}s - {we:.1f}s"
                + (f" ({ch_title})" if ch_title else "")
                + f"\nĐộ dài mỗi clip mong muốn: {min_s:g}s đến {max_s:g}s.\n"
                f"Chọn tối đa {max_clips} đoạn hay nhất trong cửa sổ này.\n\n"
                f"Lời thoại:\n{transcript_txt}"
            )
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0.4,
            }
            t0 = time.monotonic()
            pt = ct = 0
            try:
                r = post_fn(f"{base_url}/chat/completions", json=payload, headers=headers, timeout=60.0)
                r.raise_for_status()
                data = r.json()
                usage = data.get("usage") if isinstance(data, dict) else None
                if isinstance(usage, dict):
                    pt = int(usage.get("prompt_tokens") or 0)
                    ct = int(usage.get("completion_tokens") or 0)
                content = data["choices"][0]["message"]["content"]
                parsed = _extract_json_obj(content)
                ai_usage.record_usage(
                    "llm_viral",
                    base_url=base_url,
                    model=model,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    ok=True,
                )
            except httpx.HTTPStatusError as e:
                code = e.response.status_code
                ai_usage.record_usage(
                    "llm_viral",
                    base_url=base_url,
                    model=model,
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    ok=False,
                    error=f"HTTP {code}: {e}",
                )
                if code in (401, 403, 404, 429) or code >= 500:
                    fallback_reason = f"http_{code}"
                    break
                continue
            except (httpx.TimeoutException, httpx.RequestError) as e:
                ai_usage.record_usage(
                    "llm_viral",
                    base_url=base_url,
                    model=model,
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    ok=False,
                    error=f"{type(e).__name__}: {e}",
                )
                fallback_reason = type(e).__name__
                break
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as e:
                ai_usage.record_usage(
                    "llm_viral",
                    base_url=base_url,
                    model=model,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    ok=False,
                    error=f"{type(e).__name__}: {e}",
                )
                continue

            raw_clips = parsed.get("clips") if isinstance(parsed, dict) else None
            if not isinstance(raw_clips, list):
                continue
            for c_idx, item in enumerate(raw_clips):
                if not isinstance(item, dict):
                    continue
                try:
                    raw_s = max(0.0, float(item["start"]))
                    raw_e = min(dur, float(item["end"]))
                except (KeyError, TypeError, ValueError):
                    continue
                if raw_e <= raw_s:
                    continue
                s_snap, e_snap = _snap_candidate(raw_s, raw_e, lines, dur, min_s, max_s, tolerance=1.5)
                clip_dur = e_snap - s_snap
                if clip_dur < min_s - 0.1 or clip_dur > max_s + 0.1:
                    continue
                base_score = max(0.0, _safe_score(item.get("virality_score")))
                bonus = _heatmap_bonus(s_snap, e_snap, source.heatmap)
                total_score = min(10.0, round(base_score + bonus, 2))
                if total_score < min_score:
                    continue
                snippet = " ".join(ln.text for ln in lines if ln.end > s_snap and ln.start < e_snap)[:120]
                title_val = str(item.get("title") or ch_title or "").strip()
                defaults = _default_copy_fields(source, title_val, snippet, len(llm_candidates) + c_idx)
                llm_candidates.append(
                    ViralCandidate(
                        start=s_snap,
                        end=e_snap,
                        virality_score=total_score,
                        hook_score=min(10.0, max(0.0, _safe_score(item.get("hook_score"), total_score))),
                        story_score=min(10.0, max(0.0, _safe_score(item.get("story_score"), total_score))),
                        title=defaults["title"],
                        card_dark=str(item.get("card_dark") or defaults["card_dark"]).strip(),
                        card_highlight=str(item.get("card_highlight") or defaults["card_highlight"]).strip(),
                        caption=str(item.get("caption") or defaults["caption"]).strip(),
                        hashtags=_normalize_hashtags(item.get("hashtags"), defaults["title"]),
                        reason=str(item.get("reason") or "").strip(),
                        source="llm",
                    )
                )

    if not llm_candidates:
        reason_text = fallback_reason or "llm_empty"
        cands, tag = fallback_peaks(
            source, lines, opts, work_dir=work_dir, audio_path=audio_path, reason=reason_text
        )
        return cands, {
            "mode": tag,
            "fallback": True,
            "fallback_reason": reason_text,
            "fallback_source": _fallback_source(tag),
            "total_windows": len(windows),
        }

    final = _dedupe_iou(llm_candidates, max_clips=max_clips, iou_thresh=0.35)
    return final, {
        "mode": "llm",
        "fallback": bool(fallback_reason),
        "fallback_reason": fallback_reason,
        "fallback_source": "",
        "total_windows": len(windows),
        "raw_candidates": len(llm_candidates),
    }
