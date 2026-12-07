"""Kiểm tra MCP stdio JSON-RPC 2.0 server và hooks ai_usage trong llm, subtrans, tts."""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path

import httpx
import pytest

from autoclip_vn import ai_usage, config, llm, mcp_server, settings, subtrans, tts
from autoclip_vn.models import LyricLine
from autoclip_vn.publish import service as publish_service
from autoclip_vn.studio import db


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "DATA", data_dir)
    monkeypatch.setattr(settings, "SETTINGS_FILE", data_dir / "settings.json")
    monkeypatch.setattr(config, "OUT_DIR", out_dir)
    monkeypatch.setenv("AUTOCLIP_OUT", str(out_dir))
    monkeypatch.setattr(db, "_conn", None)
    yield tmp_path, data_dir, out_dir
    if db._conn is not None:
        db._conn.close()
        monkeypatch.setattr(db, "_conn", None)


def _make_wav_bytes(seconds: float = 1.0, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    nframes = int(seconds * rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x01\x00" * nframes)
    return buf.getvalue()


def _rpc_roundtrip(requests: list[dict | str]) -> list[dict]:
    lines = [r if isinstance(r, str) else json.dumps(r, ensure_ascii=False) for r in requests]
    in_buf = io.StringIO("\n".join(lines) + "\n")
    out_buf = io.StringIO()
    mcp_server.serve(in_buf, out_buf)
    out_lines = [ln for ln in out_buf.getvalue().splitlines() if ln.strip()]
    return [json.loads(ln) for ln in out_lines]


def test_mcp_handshake_tools_and_resources(isolated_env):
    resps = _rpc_roundtrip([
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "autoclip_list_concepts", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 5, "method": "resources/list"},
        {"jsonrpc": "2.0", "id": 6, "method": "resources/read", "params": {"uri": "autoclip://status"}},
        {"jsonrpc": "2.0", "id": 7, "method": "resources/read", "params": {"uri": "autoclip://concepts"}},
    ])
    # notifications/initialized không tạo response
    assert [r["id"] for r in resps] == [1, 2, 3, 4, 5, 6, 7]

    init = resps[0]["result"]
    assert init["protocolVersion"] == "2024-11-05"
    assert init["serverInfo"]["name"] == "autoclip-vn"
    assert "tools" in init["capabilities"] and "resources" in init["capabilities"]

    assert resps[1]["result"] == {}

    tool_names = {t["name"] for t in resps[2]["result"]["tools"]}
    expected_tools = {
        "autoclip_list_concepts",
        "autoclip_doctor",
        "autoclip_discover",
        "autoclip_create_job",
        "autoclip_list_jobs",
        "autoclip_get_job",
        "autoclip_render_candidates",
        "autoclip_list_library",
        "autoclip_export_pack",
        "autoclip_ai_usage",
    }
    assert tool_names == expected_tools
    assert not any("secret" in name or "publish" in name for name in tool_names)

    concepts_call = resps[3]["result"]
    assert concepts_call["isError"] is False
    concepts_data = json.loads(concepts_call["content"][0]["text"])
    assert any(c["kind"] == "chorus" for c in concepts_data["concepts"])

    res_uris = {r["uri"] for r in resps[4]["result"]["resources"]}
    assert res_uris == {"autoclip://status", "autoclip://concepts"}

    status_data = json.loads(resps[5]["result"]["contents"][0]["text"])
    assert "jobs" in status_data and "ai_usage" in status_data
    concepts_res = json.loads(resps[6]["result"]["contents"][0]["text"])
    assert len(concepts_res["concepts"]) >= 5


def test_mcp_protocol_errors_and_ssrf_blocked(isolated_env):
    _, data_dir, _ = isolated_env
    uploads = data_dir / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    ok_file = uploads / "song.mp4"
    ok_file.write_bytes(b"fake-mp4")

    resps = _rpc_roundtrip([
        "{not-valid-json",
        {"jsonrpc": "2.0", "id": 10, "method": "unknown/method"},
        {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "no_such_tool"}},
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {"name": "autoclip_create_job", "arguments": {"kind": "chorus", "sources": ["/etc/passwd"]}},
        },
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "autoclip_create_job",
                "arguments": {"kind": "chorus", "sources": ["http://127.0.0.1:8080/a.mp4"]},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "autoclip_create_job",
                "arguments": {"kind": "chorus", "sources": ["http://169.254.169.254/latest"]},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tools/call",
            "params": {
                "name": "autoclip_discover",
                "arguments": {"source_url": "http://127.0.0.1:9000/playlist"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 16,
            "method": "tools/call",
            "params": {
                "name": "autoclip_create_job",
                "arguments": {"kind": "chorus", "sources": [str(ok_file)]},
            },
        },
    ])

    assert resps[0]["error"]["code"] == -32700
    assert resps[1]["error"]["code"] == -32601
    assert resps[2]["error"]["code"] == -32602

    for r in resps[3:7]:
        assert r["result"]["isError"] is True

    assert db.list_jobs() == [] or len(db.list_jobs()) == 1
    ok_res = json.loads(resps[7]["result"]["content"][0]["text"])
    assert resps[7]["result"]["isError"] is False
    assert len(ok_res["ids"]) == 1


def test_mcp_redact_all_secrets(isolated_env):
    settings.save({"llm": {"base_url": "https://api.example/v1", "api_key": "sk-super-secret-xyz-1234", "model": "m"}})
    jid = db.create("chorus", "ytsearch1:abc", {})
    db.update(jid, status="failed", error="Auth failed with sk-super-secret-xyz-1234 and Bearer tok-abcdef987654")

    resps = _rpc_roundtrip([
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "autoclip_get_job", "arguments": {"job_id": jid}}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "autoclip_list_jobs", "arguments": {"status": "failed"}}},
    ])
    raw1 = resps[0]["result"]["content"][0]["text"]
    raw2 = resps[1]["result"]["content"][0]["text"]
    assert "sk-super-secret-xyz-1234" not in raw1 and "tok-abcdef987654" not in raw1
    assert "sk-super-secret-xyz-1234" not in raw2 and "tok-abcdef987654" not in raw2
    assert "***" in raw1 and "***" in raw2


def test_mcp_job_candidates_library_doctor_discover_export(isolated_env, monkeypatch):
    _, _, out_dir = isolated_env

    # 1) clip_candidates + autoclip_get_job + autoclip_render_candidates
    parent_id = db.create("analyze", "https://youtube.com/watch?v=abc123", {"brand": "TestChannel"})
    cands = db.save_clip_candidates(
        parent_id,
        [
            {"idx": 0, "start": 10.0, "end": 42.0, "score": 9.2, "title": "Điệp khúc 1", "reason": "cao trào"},
            {"idx": 1, "start": 80.0, "end": 115.0, "score": 8.5, "title": "Outro", "reason": "cảm xúc"},
        ],
    )

    # 2) library item
    clip_dir = out_dir / "clip_done"
    clip_dir.mkdir(parents=True, exist_ok=True)
    (clip_dir / "video.mp4").write_bytes(b"\x00\x00\x00\x20ftypmp42" + b"\x00" * 32)
    (clip_dir / "caption.txt").write_text("Nhạc hay #vpop\n", encoding="utf-8")
    done_id = db.create("single", "https://youtube.com/watch?v=xyz999", {}, out_dir=str(clip_dir), title="Clip Done")
    db.update(done_id, status="done", finished=1700000000.0)

    # 3) export pack on approved post
    post = publish_service.create_post(done_id, platform="export", title="Clip Done")
    publish_service.approve_post(post["id"], copyright_ack=True)

    # 4) real lazy doctor + discover mock (giữ kiểm tra content_type)
    seen_discover: list[dict] = []

    def fake_discover(**kw):
        seen_discover.append(kw)
        return {
            "id": 1,
            "status": "done",
            "keywords": [kw.get("topic") or "url"],
            "candidates": [{"video_id": "v1", "title": "Bài 1"}, {"video_id": "v2", "title": "Bài 2"}],
        }

    monkeypatch.setattr(mcp_server.discover_service, "discover", fake_discover)

    resps = _rpc_roundtrip([
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "autoclip_get_job", "arguments": {"job_id": parent_id}}},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "autoclip_render_candidates",
                "arguments": {"parent_job_id": parent_id, "candidate_ids": [cands[0]["id"]]},
            },
        },
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "autoclip_list_library", "arguments": {"limit": 10}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "autoclip_doctor", "arguments": {}}},
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "autoclip_discover",
                "arguments": {"topic": "nhạc trẻ", "content_type": "music", "limit": 1},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "autoclip_export_pack", "arguments": {"post_id": post["id"]}},
        },
    ])

    job_res = json.loads(resps[0]["result"]["content"][0]["text"])
    assert len(job_res["candidates"]) == 2

    render_res = json.loads(resps[1]["result"]["content"][0]["text"])
    assert len(render_res["job_ids"]) == 1
    child = db.get(render_res["job_ids"][0])
    assert child is not None and child["kind"] == "single" and child["parent"] == parent_id
    assert child["options"]["start"] == 10.0 and child["options"]["duration"] == 32.0
    assert child["options"]["forced_end"] == 42.0 and child["options"]["out_suffix"] == "c1"
    assert child["options"]["forced_title"] == "Điệp khúc 1"
    updated_cands = db.list_clip_candidates(parent_id)
    assert updated_cands[0]["status"] == "queued" and updated_cands[0]["child_job_id"] == child["id"]

    lib_res = json.loads(resps[2]["result"]["content"][0]["text"])
    assert lib_res["count"] == 1 and lib_res["items"][0]["id"] == done_id

    doc_res = json.loads(resps[3]["result"]["content"][0]["text"])
    assert "checks" in doc_res and "summary" in doc_res

    disc_res = json.loads(resps[4]["result"]["content"][0]["text"])
    assert len(disc_res["candidates"]) == 1
    assert seen_discover and seen_discover[0].get("content_type") == "music"

    pack_res = json.loads(resps[5]["result"]["content"][0]["text"])
    assert Path(pack_res["export_path"]).is_file()


def test_ai_usage_hooks_llm_subtrans_tts_and_mcp_summary(isolated_env, monkeypatch):
    # 1) llm.write_copy (1 call OK + 1 call fail)
    cfg_llm = config.LLMConfig(base_url="https://api.openai.com/v1", api_key="sk-llm-secret", model="gpt-4o-mini")
    ok_body = {
        "choices": [{
            "message": {
                "content": json.dumps({
                    "song": "Hãy Trao Cho Anh",
                    "artist": "Sơn Tùng M-TP",
                    "card_dark": "Bản hit mùa hè tỷ view:",
                    "card_highlight": "nghe lại điệp khúc này vẫn thấy cuốn không dứt ra được",
                    "segments": [{"title": "HÃY TRAO CHO ANH", "subtitle": "Sơn Tùng M-TP - ĐIỆP KHÚC"}],
                    "caption": "Nghe lại vẫn cuốn",
                    "hashtags": ["#sontungmtp", "#vpop"],
                }, ensure_ascii=False)
            }
        }],
        "usage": {"prompt_tokens": 200, "completion_tokens": 80, "total_tokens": 280},
    }

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self):
            if self.status_code >= 400:
                req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
                resp = httpx.Response(self.status_code, request=req)
                raise httpx.HTTPStatusError("err sk-llm-secret", request=req, response=resp)

        def json(self):
            return self._payload

    monkeypatch.setattr(llm.httpx, "post", lambda *a, **kw: _FakeResp(200, ok_body))
    copy_ok = llm.write_copy(cfg_llm, "Sơn Tùng | Hãy Trao Cho Anh", "MTP", [{"label": "ĐIỆP KHÚC", "position": "1:00", "lyrics": "la la"}])
    assert copy_ok.source == "llm"

    monkeypatch.setattr(llm.httpx, "post", lambda *a, **kw: _FakeResp(500, {}))
    copy_fb = llm.write_copy(cfg_llm, "Sơn Tùng | Hãy Trao Cho Anh", "MTP", [{"label": "ĐIỆP KHÚC", "position": "1:00", "lyrics": "la la"}])
    assert copy_fb.source.startswith("fallback")

    # 2) subtrans._call_llm (via translate_lines)
    cfg_sub = config.LLMConfig(base_url="https://api.groq.com/openai/v1", api_key="sk-groq-secret", model="llama-3.3-70b-versatile")
    lines = [LyricLine(text="Xin chào", start=1.0, end=2.0), LyricLine(text="Tạm biệt", start=2.5, end=3.5)]

    def fake_post(url, headers, body, timeout):
        return {
            "choices": [{"message": {"content": json.dumps({"lines": [{"i": 0, "t": "Hello"}, {"i": 1, "t": "Goodbye"}]})}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75},
        }

    tr = subtrans.translate_lines(lines, "vi", "en", cfg_sub, post=fake_post)
    assert tr.mode == "batch" and tr.tokens == 75

    # 3) tts.OpenAICompatProvider.synth (1 OK + 1 HTTP 401)
    tmp_dir, _, _ = isolated_env
    wav_bytes = _make_wav_bytes(seconds=1.5)
    tr_ok = httpx.MockTransport(lambda req: httpx.Response(200, headers={"content-type": "audio/wav"}, content=wav_bytes))
    prov_ok = tts.OpenAICompatProvider("https://api.openai.com/v1", "sk-tts-secret", "tts-1", transport=tr_ok)
    prov_ok.synth("Xin chào", "vi", tmp_dir / "voice.wav")

    tr_401 = httpx.MockTransport(lambda req: httpx.Response(401, text="bad sk-tts-secret"))
    prov_err = tts.OpenAICompatProvider("https://api.openai.com/v1", "sk-tts-secret", "tts-1", transport=tr_401)
    with pytest.raises(tts.TTSError):
        prov_err.synth("Xin chào", "vi", tmp_dir / "voice_err.wav")

    # 4) Verify summarize_usage & autoclip_ai_usage MCP tool
    summary = ai_usage.summarize_usage(days=30)
    # 1 ok llm_copy + 3 failed attempts in write_copy + 1 llm_subtrans + 1 ok tts_api + 1 failed tts_api = 7 calls
    assert summary["calls"] == 7
    assert summary["failed_calls"] == 4
    assert summary["prompt_tokens"] == 250
    assert summary["completion_tokens"] == 105
    assert summary["total_tokens"] == 355
    assert summary["audio_minutes"] > 0

    purposes = {p["purpose"]: p for p in summary["by_purpose"]}
    assert purposes["llm_copy"]["calls"] == 4
    assert purposes["llm_subtrans"]["calls"] == 1
    assert purposes["tts_api"]["calls"] == 2
    assert purposes["tts_api"]["audio_seconds"] == pytest.approx(1.5, abs=0.1)

    resps = _rpc_roundtrip([
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "autoclip_ai_usage", "arguments": {"days": 30}}},
    ])
    mcp_summary = json.loads(resps[0]["result"]["content"][0]["text"])
    assert mcp_summary["calls"] == 7 and mcp_summary["total_tokens"] == 355

    # 5) Hooks không làm sập khi DB lỗi
    monkeypatch.setattr(db, "conn", lambda: (_ for _ in ()).throw(RuntimeError("db missing")))
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **kw: _FakeResp(200, ok_body))
    assert llm.write_copy(cfg_llm, "T", "U", [{"label": "A", "position": "0:10", "lyrics": "hi"}]).source == "llm"
    assert subtrans.translate_lines(lines, "vi", "en", cfg_sub, post=fake_post).mode == "batch"
    prov_ok.synth("Xin chào", "vi", tmp_dir / "voice2.wav")
