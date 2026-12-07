"""Dịch phụ đề bằng LLM giữ nguyên thời gian + bất biến số dòng, cache qua Store."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

import httpx

from . import ai_usage
from .config import LLMConfig
from .llm import _extract_json
from .models import EditPlan, LyricLine

TRANS_VERSION = 1
MAX_LANGS = 4

SUPPORTED: dict[str, str] = {
    "en": "Tiếng Anh",
    "vi": "Tiếng Việt",
    "ja": "Tiếng Nhật",
    "ko": "Tiếng Hàn",
    "zh": "Tiếng Trung",
    "th": "Tiếng Thái",
    "id": "Tiếng Indonesia",
    "fr": "Tiếng Pháp",
    "es": "Tiếng Tây Ban Nha",
    "ar": "Tiếng Ả Rập",
    "he": "Tiếng Do Thái",
}

PostFn = Callable[[str, dict, dict, float], dict]


@dataclass
class TransResult:
    lines: list[LyricLine] | None
    mode: Literal["batch", "per_line", "partial", "skipped"]
    warnings: list[str] = field(default_factory=list)
    tokens: int = 0


def parse_langs(s: str | None) -> list[str]:
    if not s or not str(s).strip():
        return []
    out: list[str] = []
    seen: set[str] = set()
    for raw in str(s).split(","):
        code = raw.strip().lower()
        if not code:
            continue
        if code not in SUPPORTED:
            raise ValueError(f"Mã ngôn ngữ không hỗ trợ: {code} (hỗ trợ: {', '.join(SUPPORTED)})")
        if code not in seen:
            seen.add(code)
            out.append(code)
    if len(out) > MAX_LANGS:
        raise ValueError(f"Tối đa {MAX_LANGS} ngôn ngữ dịch cùng lúc")
    return out


def _default_post(url: str, headers: dict, payload: dict, timeout: float) -> dict:
    r = httpx.post(url, headers=headers, json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _call_llm(cfg: LLMConfig, messages: list[dict], post: PostFn) -> tuple[dict, int]:
    t0 = time.monotonic()
    pt = 0
    ct = 0
    try:
        data = post(
            f"{cfg.base_url.rstrip('/')}/chat/completions",
            {"Authorization": f"Bearer {cfg.api_key}"},
            {"model": cfg.model, "temperature": 0.2, "messages": messages},
            60.0,
        )
        usage = data.get("usage") or {}
        if isinstance(usage, dict):
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            tokens = int(usage.get("total_tokens") or (pt + ct))
            if pt == 0 and ct == 0 and tokens > 0:
                pt = tokens
        else:
            tokens = 0
        content = data["choices"][0]["message"]["content"]
        parsed = _extract_json(content)
        ai_usage.record_usage(
            "llm_subtrans",
            base_url=cfg.base_url,
            model=cfg.model,
            prompt_tokens=pt,
            completion_tokens=ct,
            latency_ms=int((time.monotonic() - t0) * 1000),
            ok=True,
        )
        return parsed, tokens
    except Exception as e:
        ai_usage.record_usage(
            "llm_subtrans",
            base_url=cfg.base_url,
            model=cfg.model,
            prompt_tokens=pt,
            completion_tokens=ct,
            latency_ms=int((time.monotonic() - t0) * 1000),
            ok=False,
            error=f"{type(e).__name__}: {e}",
        )
        raise


def _parse_batch_response(resp: dict, expected_indices: list[int], src_by_i: dict[int, str]) -> dict[int, str]:
    raw_lines = resp.get("lines")
    if not isinstance(raw_lines, list):
        raise ValueError("Thiếu trường lines")
    mapped: dict[int, str] = {}
    exp_set = set(expected_indices)
    for item in raw_lines:
        if not isinstance(item, dict):
            continue
        idx = item.get("i")
        if isinstance(idx, bool) or not isinstance(idx, int) or idx not in exp_set:
            continue
        txt = item.get("t")
        if txt is None:
            continue
        s = " ".join(str(txt).split())
        if src_by_i[idx].strip() and not s:
            continue
        mapped[idx] = s
    return mapped


def translate_lines(lines: list[LyricLine], src_lang: str, dst_lang: str, cfg: LLMConfig,
                    *, post: PostFn | None = None, batch: int = 40, cache=None) -> TransResult:
    """Dịch danh sách câu hát, giữ nguyên tuyệt đối `start`/`end` và số lượng câu."""
    if not lines:
        return TransResult([], "batch", [])
    if dst_lang == src_lang:
        return TransResult([ln.model_copy(deep=True) for ln in lines], "batch", [])
    if not cfg.enabled:
        return TransResult(None, "skipped", ["Chưa cấu hình LLM để dịch phụ đề"])

    src_hash = hashlib.sha1(json.dumps(
        [{"t": l.text, "s": l.start, "e": l.end} for l in lines], ensure_ascii=False
    ).encode("utf-8")).hexdigest()
    cache_inputs = {"model": cfg.model, "src": src_lang, "dst": dst_lang, "sha1": src_hash, "v": TRANS_VERSION}
    if cache is not None:
        hit = cache.find("subtrans", f"tr_{dst_lang}", TRANS_VERSION, cache_inputs, "lines.json")
        if hit is not None:
            try:
                saved = json.loads(hit.read_text(encoding="utf-8"))
                out_lines = [LyricLine.model_validate(x) for x in saved["lines"]]
                if len(out_lines) == len(lines):
                    return TransResult(out_lines, saved.get("mode", "batch"), list(saved.get("warnings", [])),
                                       int(saved.get("tokens", 0)))
            except Exception:  # noqa: BLE001
                pass

    post_fn = post or _default_post
    dst_name = SUPPORTED.get(dst_lang, dst_lang)
    src_name = SUPPORTED.get(src_lang, src_lang)
    sys_msg = (
        f"Bạn là biên tập viên dịch lời bài hát từ {src_name} ({src_lang}) sang {dst_name} ({dst_lang}). "
        "Giữ tên riêng, không giải thích, KHÔNG gộp hay tách dòng. "
        'Chỉ trả JSON: {"lines": [{"i": <số>, "t": "<bản dịch>"}]}.'
    )

    translated: dict[int, str] = {}
    warnings: list[str] = []
    mode: Literal["batch", "per_line", "partial", "skipped"] = "batch"
    tokens = 0
    nonempty_total = 0
    kept_original = 0

    for off in range(0, len(lines), max(1, batch)):
        chunk = [(off + k, lines[off + k]) for k in range(min(batch, len(lines) - off))]
        req_indices = []
        src_by_i: dict[int, str] = {}
        for idx, ln in chunk:
            if not ln.text.strip():
                translated[idx] = ""
            else:
                nonempty_total += 1
                req_indices.append(idx)
                src_by_i[idx] = ln.text
        if not req_indices:
            continue

        payload = {"lines": [{"i": idx, "t": src_by_i[idx]} for idx in req_indices]}
        got_map: dict[int, str] = {}
        ok = False
        for attempt in range(2):
            hint = ""
            if attempt == 1:
                missing = [i for i in req_indices if i not in got_map]
                hint = f"\nChú ý: lần trước bị thiếu hoặc rỗng các chỉ số {missing}; phải trả đủ đúng tất cả chỉ số."
            try:
                resp, tk = _call_llm(cfg, [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False) + hint},
                ], post_fn)
                tokens += tk
                parsed = _parse_batch_response(resp, req_indices, src_by_i)
                got_map.update(parsed)
                if all(i in got_map for i in req_indices):
                    ok = True
                    break
            except Exception as e:  # noqa: BLE001
                if attempt == 1:
                    warnings.append(f"Lô dịch {dst_lang} lỗi ({type(e).__name__}), thử dịch từng dòng")

        if not ok:
            if mode == "batch":
                mode = "per_line"
            for idx in req_indices:
                if idx in got_map:
                    continue
                try:
                    resp, tk = _call_llm(cfg, [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": json.dumps({"lines": [{"i": idx, "t": src_by_i[idx]}]},
                                                               ensure_ascii=False)},
                    ], post_fn)
                    tokens += tk
                    parsed = _parse_batch_response(resp, [idx], src_by_i)
                    if idx in parsed:
                        got_map[idx] = parsed[idx]
                        continue
                except Exception:  # noqa: BLE001
                    pass
                got_map[idx] = src_by_i[idx]
                kept_original += 1
                mode = "partial"
                warnings.append(f"Dòng {idx} ({dst_lang}) dịch lỗi, giữ nguyên lời gốc")

        for idx in req_indices:
            translated[idx] = got_map[idx]

    if nonempty_total > 0 and kept_original / nonempty_total > 0.5:
        return TransResult(None, "skipped", warnings + [f"Dịch sang {dst_lang} thất bại quá 50% số dòng, bỏ track"],
                           tokens)

    out_lines = [
        LyricLine(text=translated.get(i, ln.text), start=ln.start, end=ln.end)
        for i, ln in enumerate(lines)
    ]
    if cache is not None and mode != "skipped":
        def _save(tmp: Path) -> None:
            tmp.write_text(json.dumps({
                "lines": [l.model_dump() for l in out_lines],
                "mode": mode, "warnings": warnings, "tokens": tokens,
            }, ensure_ascii=False), encoding="utf-8")

        cache.get_or_build("subtrans", f"tr_{dst_lang}", TRANS_VERSION, cache_inputs, _save, filename="lines.json")
    return TransResult(out_lines, mode, warnings, tokens)


def translate_plan(plan: EditPlan, langs: list[str], src_lang: str, cfg: LLMConfig,
                   **kw) -> dict[str, TransResult]:
    return {lang: translate_lines(plan.lines, src_lang, lang, cfg, **kw) for lang in langs}


def write_sidecars(plan: EditPlan, out_dir: Path, src_lang: str = "vi") -> list[dict]:
    """Ghi `subs.<src>.srt` và `subs.<lang>.srt`/`.ass` cho các track đã dịch."""
    from . import aspects, subtitles

    out_dir = Path(out_dir)
    aspect = aspects.for_size(plan.width, plan.height)
    tracks: list[dict] = []
    if plan.lines:
        subtitles.write_srt(plan.lines, out_dir / f"subs.{src_lang}.srt")
    for lang, tlines in plan.tracks.items():
        srt = out_dir / f"subs.{lang}.srt"
        ass = out_dir / f"subs.{lang}.ass"
        subtitles.write_srt(tlines, srt)
        subtitles.write_ass(plan, ass, aspect=aspect, lang=lang)
        tracks.append({"lang": lang, "file": srt.name, "ass": ass.name, "burned": plan.burn_lang == lang})
    return tracks
