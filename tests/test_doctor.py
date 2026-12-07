"""Kiểm thử module chẩn đoán môi trường `autoclip_vn.doctor`."""

from __future__ import annotations

import json
import shutil
import subprocess
from types import SimpleNamespace

from autoclip_vn import config, doctor, settings
from autoclip_vn.analysis import onnx_ai
from autoclip_vn.publish import secrets as pub_secrets
from autoclip_vn.studio import addons


def _setup_doctor_env(tmp_path, monkeypatch, *, free_bytes: int = 20 * 1024**3, filters_out: str | None = None):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    work_dir = tmp_path / "work"
    for d in (data_dir, out_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "OUT_DIR", out_dir)
    monkeypatch.setattr(config, "WORK_DIR", work_dir)
    monkeypatch.setattr(settings, "DATA", data_dir)
    monkeypatch.setattr(settings, "SETTINGS_FILE", data_dir / "settings.json")

    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}" if name in ("ffmpeg", "ffprobe") else None)
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=100 * 1024**3, used=100 * 1024**3 - free_bytes, free=free_bytes),
    )

    filt_stdout = (
        " ... subtitles V->V ...\n ... ass V->V ...\n"
        if filters_out is None
        else filters_out
    )

    def fake_run(cmd, **kwargs):
        if "-filters" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=filt_stdout, stderr="")
        if "-encoders" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=" V..... libx264\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        addons,
        "list_addons",
        lambda: [{"id": "local-onnx", "name": "ONNX", "installed": True, "details": "ok", "busy": False}],
    )
    monkeypatch.setattr(
        onnx_ai,
        "models_status",
        lambda: {
            "onnx": True,
            "onnx_gpu": False,
            "swift_f0": True,
            "mdx_vocal": {"exists": True, "path": "/tmp/mdx.onnx", "size_mb": 64.0},
            "fcpe_onnx": {"exists": True, "path": "/tmp/fcpe.onnx", "size_mb": 10.0},
            "yunet": {"exists": True, "path": "/tmp/yunet.onnx", "size_mb": 0.3},
        },
    )
    return data_dir, out_dir, work_dir


def test_doctor_happy_path_and_text_format(tmp_path, monkeypatch):
    _setup_doctor_env(tmp_path, monkeypatch)
    settings.save({
        "llm": {"base_url": "https://api.openai.com/v1", "api_key": "sk-supersecret-llm", "model": "gpt-4o-mini"},
        "stt": {"provider": "local", "local_model": "medium", "language": "vi"},
    })
    pub_secrets.save_secret("youtube", {"client_id": "cid", "refresh_token": "1//rtok-supersecret"})

    rep = doctor.run_doctor()
    assert rep["ok"] is True
    assert rep["summary"]["fail"] == 0
    ids = {c["id"] for c in rep["checks"]}
    assert {
        "runtime.python",
        "runtime.paths",
        "media.ffmpeg",
        "media.libass",
        "media.nvenc",
        "ytdlp.package",
        "addons.onnx",
        "integrations.config",
        "storage.writable",
        "storage.disk",
    } <= ids

    txt = doctor.format_doctor_text(rep)
    assert "AutoClip-VN Doctor: OK" in txt
    assert "runtime.python" in txt


def test_doctor_missing_libass_fails(tmp_path, monkeypatch):
    _setup_doctor_env(tmp_path, monkeypatch, filters_out=" ... scale V->V ...\n ... overlay V->V ...\n")
    rep = doctor.run_doctor()
    assert rep["ok"] is False
    assert rep["summary"]["fail"] >= 1
    by_id = {c["id"]: c for c in rep["checks"]}
    assert by_id["media.libass"]["status"] == "fail"
    assert "libass" in by_id["media.libass"]["fix_hint"]


def test_doctor_disk_warn_and_fail(tmp_path, monkeypatch):
    _setup_doctor_env(tmp_path, monkeypatch, free_bytes=2 * 1024**3)
    rep_warn = doctor.run_doctor()
    by_id_w = {c["id"]: c for c in rep_warn["checks"]}
    assert by_id_w["storage.disk"]["status"] == "warn"
    assert rep_warn["ok"] is True

    _setup_doctor_env(tmp_path, monkeypatch, free_bytes=300 * 1024**2)
    rep_fail = doctor.run_doctor()
    by_id_f = {c["id"]: c for c in rep_fail["checks"]}
    assert by_id_f["storage.disk"]["status"] == "fail"
    assert rep_fail["ok"] is False


def test_doctor_no_secrets_leaked_and_long_path_warn(tmp_path, monkeypatch):
    _setup_doctor_env(tmp_path, monkeypatch)
    long_root = tmp_path / ("x" * 210)
    monkeypatch.setattr(config, "ROOT", long_root)

    secret_llm = "sk-never-leak-llm-9999"
    secret_stt = "sk-never-leak-stt-8888"
    secret_yt_cs = "GOCSPX-never-leak-yt-7777"
    secret_yt_rt = "1//never-leak-rtok-6666"
    secret_tg = "12345678:AANeverLeakBotTokenXYZ12345"
    secret_tok = "tok-never-leak-access-5555"

    settings.save({
        "llm": {"base_url": "https://api.openai.com/v1", "api_key": secret_llm, "model": "gpt-4o-mini"},
        "stt": {"provider": "api", "api_key": secret_stt, "model": "whisper-1", "language": "vi"},
        "access_token": secret_tok,
        "automation": {"telegram_enabled": True, "telegram_chat_ids": "123456"},
    })
    pub_secrets.save_secret("youtube", {
        "client_id": "cid-public",
        "client_secret": secret_yt_cs,
        "refresh_token": secret_yt_rt,
    })
    pub_secrets.save_integration_secret("telegram", {"bot_token": secret_tg})

    rep = doctor.run_doctor()
    by_id = {c["id"]: c for c in rep["checks"]}
    assert by_id["runtime.paths"]["status"] == "warn"
    assert "MAX_PATH" in by_id["runtime.paths"]["detail"]

    dumped = json.dumps(rep, ensure_ascii=False) + "\n" + doctor.format_doctor_text(rep)
    for sec in (secret_llm, secret_stt, secret_yt_cs, secret_yt_rt, secret_tg, secret_tok):
        assert sec not in dumped
