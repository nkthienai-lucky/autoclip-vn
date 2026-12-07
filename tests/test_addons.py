from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from autoclip_vn import config
from autoclip_vn.analysis import faces, lyrics, onnx_ai
from autoclip_vn.studio import addons, app as studio_app


def test_addons_catalog_and_api(monkeypatch, tmp_path: Path):
    items = addons.list_addons()
    ids = [a["id"] for a in items]
    assert ids == ["local-onnx", "local-whisper", "modal", "onnx-gpu"]

    monkeypatch.setattr(studio_app.worker, "start", lambda: None)
    monkeypatch.setattr(studio_app.worker, "stop", lambda: None)
    with TestClient(studio_app.app) as tc:
        r = tc.get("/api/addons")
        assert r.status_code == 200
        assert [x["id"] for x in r.json()["addons"]] == ids

        r404 = tc.post("/api/addons/unknown-addon/install")
        assert r404.status_code == 404


def test_install_and_uninstall_addon_with_mocked_subprocess(monkeypatch, tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    monkeypatch.setattr(config, "MODELS_DIR", models_dir)

    cmds: list[list[str]] = []

    def _fake_run(cmd, **kw):
        cmds.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(addons.subprocess, "run", _fake_run)
    monkeypatch.setattr(
        onnx_ai,
        "ensure_mdx_vocal",
        lambda download=True, force=False: (models_dir / onnx_ai.MDX_VOCAL_FILE).write_bytes(b"mdx") or (models_dir / onnx_ai.MDX_VOCAL_FILE),
    )
    monkeypatch.setattr(
        onnx_ai,
        "download_file",
        lambda urls, dest, min_bytes=0: Path(dest).write_bytes(b"yunet"),
    )

    res = addons.install_addon("local-onnx")
    assert res["ok"] is True
    assert cmds and "onnxruntime>=1.19" in cmds[0]
    assert (models_dir / onnx_ai.MDX_VOCAL_FILE).is_file()
    assert (models_dir / faces.YUNET_PATH.name).is_file()

    cmds.clear()
    res_un = addons.uninstall_addon("local-onnx")
    assert res_un["ok"] is True
    assert cmds and "uninstall" in cmds[0]
    assert not (models_dir / onnx_ai.MDX_VOCAL_FILE).exists()

    with pytest.raises(ValueError, match="không hợp lệ"):
        addons.install_addon("bad-id")


def test_missing_faster_whisper_raises_friendly_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(RuntimeError, match="Groq"):
        lyrics._get_whisper_model("small", "cpu", "int8")


def test_studio_settings_official_provider_and_model_dropdowns():
    html = (Path(__file__).resolve().parents[1] / "autoclip_vn" / "studio" / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    for token in (
        'id="llm_preset"',
        'id="llm_model_sel"',
        'id="stt_api_vendor"',
        'id="stt_model_sel"',
        'id="tts_api_vendor"',
        'id="tts_model_sel"',
        "generativelanguage.googleapis.com/v1beta/openai",
        "api.groq.com/openai/v1",
        "gemini-2.5-flash",
        "whisper-large-v3-turbo",
    ):
        assert token in html
