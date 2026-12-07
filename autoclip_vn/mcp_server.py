"""MCP (Model Context Protocol) JSON-RPC 2.0 server qua stdio cho AutoClip-VN."""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import os
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from . import ai_usage, config, settings, webhooks
from .concepts import registry
from .discover import service as discover_service
from .discover.search import YtDlpSearcher
from .publish import service as publish_service
from .studio import db, jobs_service, validate
from .webhooks.security import redact_all

SERVER_NAME = "autoclip-vn"
SERVER_VERSION = "0.4.0"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"


def _out_root() -> Path:
    env_out = os.getenv("AUTOCLIP_OUT", "").strip()
    if env_out:
        return Path(env_out).resolve()
    out_cfg = getattr(config, "OUT", None) or config.OUT_DIR
    return Path(out_cfg).resolve()


def _redact_value(obj: Any) -> Any:
    """Che toàn bộ secret đệ quy trong mọi chuỗi của kết quả JSON."""
    if isinstance(obj, str):
        return redact_all(obj)
    if isinstance(obj, list):
        return [_redact_value(item) for item in obj]
    if isinstance(obj, tuple):
        return [_redact_value(item) for item in obj]
    if isinstance(obj, dict):
        return {redact_all(str(k)) if isinstance(k, str) else k: _redact_value(v) for k, v in obj.items()}
    return obj


def _to_json_text(payload: Any) -> str:
    redacted = _redact_value(payload)
    return redact_all(json.dumps(redacted, ensure_ascii=False, default=str))


def _tool_list_concepts(_args: dict[str, Any]) -> dict[str, Any]:
    return {"concepts": [registry.to_public(c) for c in registry.all_concepts()]}


def _tool_doctor(_args: dict[str, Any]) -> dict[str, Any]:
    try:
        from . import doctor
    except ImportError as exc:
        raise RuntimeError(f"Module doctor chưa khả dụng: {exc}") from exc
    res = doctor.run_doctor()
    return res if isinstance(res, dict) else {"result": res}


def _tool_discover(args: dict[str, Any]) -> dict[str, Any]:
    topic = args.get("topic")
    source_url = args.get("source_url")
    content_type = args.get("content_type")
    limit_raw = args.get("limit", 15)
    try:
        limit = max(1, min(200, int(limit_raw)))
    except (TypeError, ValueError) as exc:
        raise ValueError("limit phải là số nguyên dương") from exc

    clean_url: str | None = None
    if source_url is not None and str(source_url).strip():
        clean_url = webhooks.validate_webhook_url(
            str(source_url).strip(),
            max_length=2000,
            block_private=True,
        )
    clean_topic = str(topic).strip()[:200] if topic is not None and str(topic).strip() else None

    kwargs: dict[str, Any] = {
        "topic": clean_topic,
        "url": clean_url,
        "searcher": YtDlpSearcher(),
        "per_query": min(30, limit),
        "max_items": limit,
    }
    sig = inspect.signature(discover_service.discover)
    accepts_ct = "content_type" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_ct and content_type is not None and str(content_type).strip():
        kwargs["content_type"] = str(content_type).strip()

    res = discover_service.discover(**kwargs)
    if isinstance(res, dict) and isinstance(res.get("candidates"), list):
        res = {**res, "candidates": res["candidates"][:limit]}
    return res


def _tool_create_job(args: dict[str, Any]) -> dict[str, Any]:
    kind = args.get("kind")
    sources = args.get("sources")
    options = args.get("options")
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("kind phải là chuỗi không rỗng")
    if not isinstance(sources, list):
        raise ValueError("sources phải là danh sách chuỗi")
    if options is not None and not isinstance(options, dict):
        raise ValueError("options phải là đối tượng JSON")
    return jobs_service.create_jobs_payload(
        kind.strip(),
        sources,
        options or {},
        restrict_remote_sources=True,
    )


def _tool_list_jobs(args: dict[str, Any]) -> dict[str, Any]:
    raw_status = args.get("status")
    status_list: list[str] | None = None
    if isinstance(raw_status, str) and raw_status.strip():
        status_list = [s.strip() for s in raw_status.split(",") if s.strip()]
    elif isinstance(raw_status, list):
        status_list = [str(s).strip() for s in raw_status if str(s).strip()] or None
    elif raw_status is not None and raw_status != "":
        raise ValueError("status phải là chuỗi hoặc danh sách trạng thái")

    limit_raw = args.get("limit", 50)
    try:
        limit = max(1, min(500, int(limit_raw)))
    except (TypeError, ValueError) as exc:
        raise ValueError("limit phải là số nguyên") from exc

    jobs = db.list_jobs(status=status_list, limit=limit)
    return {"jobs": jobs, "count": len(jobs)}


def _tool_get_job(args: dict[str, Any]) -> dict[str, Any]:
    if "job_id" not in args:
        raise ValueError("Thiếu job_id")
    try:
        job_id = int(args["job_id"])
    except (TypeError, ValueError) as exc:
        raise ValueError("job_id phải là số nguyên") from exc
    job = db.get(job_id)
    if job is None:
        raise ValueError(f"Không tìm thấy job #{job_id}")
    candidates = db.list_clip_candidates(job_id)
    out = dict(job)
    if candidates:
        out["candidates"] = candidates
    else:
        out["candidates"] = []
    return out


def _tool_render_candidates(args: dict[str, Any]) -> dict[str, Any]:
    if "parent_job_id" not in args:
        raise ValueError("Thiếu parent_job_id")
    try:
        parent_job_id = int(args["parent_job_id"])
    except (TypeError, ValueError) as exc:
        raise ValueError("parent_job_id phải là số nguyên") from exc

    raw_cids = args.get("candidate_ids")
    if not isinstance(raw_cids, list) or not raw_cids:
        raise ValueError("candidate_ids phải là danh sách số nguyên không rỗng")
    try:
        candidate_ids = list(dict.fromkeys(int(cid) for cid in raw_cids))
    except (TypeError, ValueError) as exc:
        raise ValueError("candidate_ids phải chứa số nguyên hợp lệ") from exc

    parent = db.get(parent_job_id)
    if parent is None:
        raise ValueError(f"Không tìm thấy job gốc #{parent_job_id}")
    source = str(parent.get("source") or "").strip()
    if not source:
        raise ValueError(f"Job gốc #{parent_job_id} không có source")

    all_cands = db.list_clip_candidates(parent_job_id)
    if not all_cands:
        raise ValueError(f"Job #{parent_job_id} không có clip_candidates nào")
    by_id = {int(c["id"]): c for c in all_cands}

    single_spec = registry.get("single")
    allowed_keys = {o.name for o in single_spec.options}
    parent_opts = parent.get("options") if isinstance(parent.get("options"), dict) else {}
    base_opts = {k: v for k, v in parent_opts.items() if k in allowed_keys and k not in ("start", "duration")}

    brand_cfg = settings.load().get("brand") or {}
    if brand_cfg.get("name") and not base_opts.get("brand"):
        base_opts["brand"] = brand_cfg["name"]
    if brand_cfg.get("tagline") and not base_opts.get("tagline"):
        base_opts["tagline"] = brand_cfg["tagline"]

    to_create: list[tuple[dict[str, Any], dict[str, Any]]] = []
    skipped: list[dict[str, Any]] = []
    for cid in candidate_ids:
        cand = by_id.get(cid)
        if cand is None:
            skipped.append({"id": cid, "reason": "không thuộc job gốc này"})
            continue
        if cand.get("status") != "pending" or cand.get("child_job_id") is not None:
            skipped.append({"id": cid, "reason": f"trạng thái '{cand.get('status')}' không thể render"})
            continue
        start = max(0.0, float(cand["start"]))
        end = max(start, float(cand["end"]))
        dur = max(10.0, min(120.0, round(end - start, 2)))
        opts = dict(base_opts)
        opts["start"] = start
        opts["duration"] = dur
        clean_opts = validate.clean_options("single", opts, [source])
        meta = cand.get("meta") if isinstance(cand.get("meta"), dict) else {}
        clean_opts["forced_end"] = end
        clean_opts["out_suffix"] = f"c{int(cand.get('idx', 0)) + 1}"
        if cand.get("title"):
            clean_opts["forced_title"] = str(cand["title"])[:200]
        if meta.get("card_dark"):
            clean_opts["card_dark"] = str(meta["card_dark"])
        if meta.get("card_highlight"):
            clean_opts["card_highlight"] = str(meta["card_highlight"])
        if meta.get("caption"):
            clean_opts["forced_caption"] = str(meta["caption"])
        if isinstance(meta.get("hashtags"), list):
            clean_opts["forced_hashtags"] = list(meta["hashtags"])
        for inherit_key in ("style", "brand_kit_id", "multi_layout", "aspect", "custom_srt"):
            if parent_opts.get(inherit_key):
                clean_opts[inherit_key] = parent_opts[inherit_key]
        to_create.append((cand, clean_opts))

    batch = uuid.uuid4().hex[:8] if len(to_create) > 1 else ""
    job_ids: list[int] = []
    for cand, clean_opts in to_create:
        child_id = db.create(
            "single",
            source,
            clean_opts,
            batch=batch,
            parent=parent_job_id,
            title=str(cand.get("title") or "")[:200],
        )
        db.mark_clip_candidate_queued(int(cand["id"]), child_id)
        job_ids.append(child_id)

    return {
        "parent_job_id": parent_job_id,
        "job_ids": job_ids,
        "batch": batch,
        "skipped": skipped,
    }


def _tool_list_library(args: dict[str, Any]) -> dict[str, Any]:
    limit_raw = args.get("limit", 50)
    try:
        limit = max(1, min(200, int(limit_raw)))
    except (TypeError, ValueError) as exc:
        raise ValueError("limit phải là số nguyên") from exc

    out_root = _out_root()
    items: list[dict[str, Any]] = []
    seen_dirs: set[Path] = set()

    for j in db.list_jobs(["done"], limit=500):
        raw_dir = str(j.get("out_dir") or "").strip()
        if not raw_dir:
            continue
        d = Path(raw_dir).resolve()
        video = d / "video.mp4"
        if d in seen_dirs or not d.is_relative_to(out_root) or not video.is_file():
            continue
        seen_dirs.add(d)
        cap_p = d / "caption.txt"
        caption = cap_p.read_text(encoding="utf-8", errors="replace").strip() if cap_p.is_file() else ""
        items.append({
            "id": j["id"],
            "kind": j["kind"],
            "title": j["title"] or d.name,
            "out_dir": str(d),
            "video": str(video),
            "caption": caption,
            "subtitle_tracks": sorted(p.name for p in d.glob("subs.*.srt")),
            "created": j.get("finished") or video.stat().st_mtime,
        })
        if len(items) >= limit:
            break

    if len(items) < limit and out_root.is_dir():
        for d in sorted(out_root.iterdir(), key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True):
            if not d.is_dir():
                continue
            rd = d.resolve()
            video = rd / "video.mp4"
            if rd in seen_dirs or not video.is_file():
                continue
            seen_dirs.add(rd)
            cap_p = rd / "caption.txt"
            caption = cap_p.read_text(encoding="utf-8", errors="replace").strip() if cap_p.is_file() else ""
            items.append({
                "id": None,
                "kind": "",
                "title": d.name,
                "out_dir": str(rd),
                "video": str(video),
                "caption": caption,
                "subtitle_tracks": sorted(p.name for p in rd.glob("subs.*.srt")),
                "created": video.stat().st_mtime,
            })
            if len(items) >= limit:
                break

    return {"out_dir": str(out_root), "items": items, "count": len(items)}


def _tool_export_pack(args: dict[str, Any]) -> dict[str, Any]:
    if "post_id" not in args:
        raise ValueError("Thiếu post_id")
    try:
        post_id = int(args["post_id"])
    except (TypeError, ValueError) as exc:
        raise ValueError("post_id phải là số nguyên") from exc
    pack = publish_service.build_export_pack(post_id)
    return {"post_id": post_id, "export_path": str(pack)}


def _tool_ai_usage(args: dict[str, Any]) -> dict[str, Any]:
    days_raw = args.get("days", 30)
    try:
        days = int(days_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("days phải là số nguyên") from exc
    return ai_usage.summarize_usage(days=days)


TOOLS: list[dict[str, Any]] = [
    {
        "name": "autoclip_list_concepts",
        "description": "Liệt kê các concept tạo video và tuỳ chọn hỗ trợ.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "autoclip_doctor",
        "description": "Kiểm tra sức khoẻ môi trường AutoClip-VN (ffmpeg, thư mục, dịch vụ).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "autoclip_discover",
        "description": "Tìm kiếm và xếp hạng nguồn video theo chủ đề hoặc URL công khai.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Chủ đề tìm kiếm"},
                "source_url": {"type": "string", "description": "URL playlist/kênh/video công khai"},
                "content_type": {"type": "string", "description": "Loại nội dung (tuỳ chọn)"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 15},
            },
        },
    },
    {
        "name": "autoclip_create_job",
        "description": "Tạo job xử lý video mới (kiểm tra SSRF & giới hạn tệp trong uploads).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "description": "Tên concept (chorus, single, notcao, analyze, ...)"},
                "sources": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "options": {"type": "object", "description": "Tuỳ chọn theo concept"},
            },
            "required": ["kind", "sources"],
        },
    },
    {
        "name": "autoclip_list_jobs",
        "description": "Liệt kê các job gần đây, lọc tuỳ chọn theo trạng thái.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "status": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "queued, running, done, failed, canceled",
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 50},
            },
        },
    },
    {
        "name": "autoclip_get_job",
        "description": "Xem chi tiết một job kèm clip_candidates nếu có.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "integer"}},
            "required": ["job_id"],
        },
    },
    {
        "name": "autoclip_render_candidates",
        "description": "Tạo các job con kind='single' từ danh sách clip_candidates của job gốc.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "parent_job_id": {"type": "integer"},
                "candidate_ids": {"type": "array", "items": {"type": "integer"}, "minItems": 1},
            },
            "required": ["parent_job_id", "candidate_ids"],
        },
    },
    {
        "name": "autoclip_list_library",
        "description": "Liệt kê các video đã hoàn thành trong thư mục đầu ra.",
        "inputSchema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 50}},
        },
    },
    {
        "name": "autoclip_export_pack",
        "description": "Đóng gói ZIP sẵn sàng đăng cho bài viết đã được duyệt bản quyền.",
        "inputSchema": {
            "type": "object",
            "properties": {"post_id": {"type": "integer"}},
            "required": ["post_id"],
        },
    },
    {
        "name": "autoclip_ai_usage",
        "description": "Thống kê số lượt gọi, token, thời lượng audio và chi phí ước tính AI.",
        "inputSchema": {
            "type": "object",
            "properties": {"days": {"type": "integer", "minimum": 1, "maximum": 365, "default": 30}},
        },
    },
]

_TOOL_HANDLERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "autoclip_list_concepts": _tool_list_concepts,
    "autoclip_doctor": _tool_doctor,
    "autoclip_discover": _tool_discover,
    "autoclip_create_job": _tool_create_job,
    "autoclip_list_jobs": _tool_list_jobs,
    "autoclip_get_job": _tool_get_job,
    "autoclip_render_candidates": _tool_render_candidates,
    "autoclip_list_library": _tool_list_library,
    "autoclip_export_pack": _tool_export_pack,
    "autoclip_ai_usage": _tool_ai_usage,
}

RESOURCES: list[dict[str, Any]] = [
    {
        "uri": "autoclip://status",
        "name": "AutoClip-VN Status",
        "description": "Tổng quan trạng thái job và thống kê sử dụng AI.",
        "mimeType": "application/json",
    },
    {
        "uri": "autoclip://concepts",
        "name": "AutoClip-VN Concepts",
        "description": "Danh sách concept và đặc tả tuỳ chọn của AutoClip-VN.",
        "mimeType": "application/json",
    },
]


def _read_status_resource() -> dict[str, Any]:
    jobs = db.list_jobs(limit=200)
    counts: dict[str, int] = {"queued": 0, "running": 0, "done": 0, "failed": 0, "canceled": 0}
    for j in jobs:
        st = str(j.get("status") or "")
        counts[st] = counts.get(st, 0) + 1
    recent = [
        {
            "id": j["id"],
            "kind": j["kind"],
            "status": j["status"],
            "title": j.get("title") or "",
            "created": j.get("created"),
            "finished": j.get("finished"),
        }
        for j in jobs[:10]
    ]
    return {
        "server": {"name": SERVER_NAME, "version": SERVER_VERSION},
        "out_dir": str(_out_root()),
        "jobs": {"counts": counts, "recent": recent},
        "ai_usage": ai_usage.summarize_usage(days=30),
    }


def _read_concepts_resource() -> dict[str, Any]:
    return _tool_list_concepts({})


def _ok_resp(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _err_resp(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": redact_all(message)}}


def handle_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Xử lý một thông điệp JSON-RPC 2.0; trả về None nếu là notification."""
    if not isinstance(msg, dict):
        return _err_resp(None, -32600, "Invalid Request: expected JSON object")

    has_id = "id" in msg
    req_id = msg.get("id")
    method = msg.get("method")
    if not isinstance(method, str) or not method:
        return _err_resp(req_id, -32600, "Invalid Request: missing method") if has_id else None

    params = msg.get("params")
    if params is None:
        params = {}
    elif not isinstance(params, dict):
        return _err_resp(req_id, -32602, "Invalid params: expected object") if has_id else None

    if method == "notifications/initialized" or method.startswith("notifications/"):
        return _ok_resp(req_id, {}) if has_id and req_id is not None else None

    if method == "initialize":
        proto = params.get("protocolVersion")
        ver = proto if isinstance(proto, str) and proto.strip() else DEFAULT_PROTOCOL_VERSION
        return _ok_resp(
            req_id,
            {
                "protocolVersion": ver,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                },
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        )

    if method == "ping":
        return _ok_resp(req_id, {})

    if method == "tools/list":
        return _ok_resp(req_id, {"tools": TOOLS})

    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments")
        if not isinstance(name, str) or name not in _TOOL_HANDLERS:
            return _err_resp(req_id, -32602, f"Unknown tool: {name}")
        if arguments is None:
            arguments = {}
        elif not isinstance(arguments, dict):
            return _err_resp(req_id, -32602, "Invalid tool arguments: expected object")

        handler = _TOOL_HANDLERS[name]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                data = handler(arguments)
            return _ok_resp(
                req_id,
                {"content": [{"type": "text", "text": _to_json_text(data)}], "isError": False},
            )
        except Exception as exc:  # noqa: BLE001
            err_payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            return _ok_resp(
                req_id,
                {"content": [{"type": "text", "text": _to_json_text(err_payload)}], "isError": True},
            )

    if method == "resources/list":
        return _ok_resp(req_id, {"resources": RESOURCES})

    if method == "resources/read":
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri:
            return _err_resp(req_id, -32602, "Invalid params: missing uri")
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                if uri == "autoclip://status":
                    data = _read_status_resource()
                elif uri == "autoclip://concepts":
                    data = _read_concepts_resource()
                else:
                    return _err_resp(req_id, -32002, f"Resource not found: {uri}")
            return _ok_resp(
                req_id,
                {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": _to_json_text(data),
                        }
                    ]
                },
            )
        except Exception as exc:  # noqa: BLE001
            return _err_resp(req_id, -32603, f"Resource read failed: {type(exc).__name__}: {exc}")

    return _err_resp(req_id, -32601, f"Method not found: {method}") if has_id else None


def serve(in_stream: TextIO | None = None, out_stream: TextIO | None = None) -> None:
    """Đọc từng dòng JSON-RPC 2.0 từ in_stream và ghi phản hồi vào out_stream."""
    src = sys.stdin if in_stream is None else in_stream
    dst = sys.stdout if out_stream is None else out_stream

    for raw_line in src:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError as exc:
            resp = _err_resp(None, -32700, f"Parse error: {exc}")
        else:
            resp = handle_message(msg)
        if resp is not None:
            dst.write(json.dumps(resp, ensure_ascii=False) + "\n")
            dst.flush()


def main() -> None:
    serve()


if __name__ == "__main__":
    main()
