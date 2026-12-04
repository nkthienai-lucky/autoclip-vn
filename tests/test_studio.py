import pytest
from fastapi.testclient import TestClient

from autoclip_vn import settings
from autoclip_vn.studio import db


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "AUTOCLIP_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    from autoclip_vn.studio import app as appmod

    appmod._fails.clear()
    return TestClient(appmod.app)  # không dùng `with` -> không bật worker nền


def test_settings_mask_and_keep_secret(client):
    r = client.put("/api/settings", json={"llm": {"base_url": "https://x/v1/", "api_key": "sk-secret", "model": "m"},
                                          "device": "cpu"})
    d = r.json()
    assert d["llm"]["api_key"] == "***" and d["llm"]["base_url"] == "https://x/v1" and d["device"] == "cpu"
    client.put("/api/settings", json={"llm": {"api_key": "***", "model": "m2"}})  # '***' không ghi đè khoá
    assert settings.load()["llm"]["api_key"] == "sk-secret" and settings.load()["llm"]["model"] == "m2"
    assert (settings.SETTINGS_FILE.stat().st_mode & 0o777) == 0o600


def test_jobs_batch_and_lifecycle(client):
    r = client.post("/api/jobs", json={"kind": "notcao", "sources": ["ytsearch1:a", " ", "https://example.com/b"], "options": {"duration": 30}}).json()
    assert len(r["ids"]) == 2 and r["batch"]
    jobs = client.get("/api/jobs").json()
    assert {j["source"] for j in jobs} == {"ytsearch1:a", "https://example.com/b"} and all(j["status"] == "queued" for j in jobs)
    assert jobs[0]["options"]["duration"] == 30
    assert client.post("/api/jobs", json={"kind": "bad", "sources": ["ytsearch1:a"]}).status_code == 422
    assert client.post("/api/jobs", json={"kind": "single", "sources": []}).status_code == 400
    jid = r["ids"][0]
    assert client.post(f"/api/jobs/{jid}/cancel").json()["canceled"] is True
    assert client.get(f"/api/jobs/{jid}").json()["status"] == "canceled"
    assert client.delete(f"/api/jobs/{jid}").status_code == 200
    assert client.get(f"/api/jobs/{jid}").status_code == 404


def test_auth_token(client):
    client.put("/api/settings", json={"access_token": "abc"})
    assert client.get("/api/jobs").status_code == 401
    assert client.get("/api/auth").json()["required"] is True
    assert client.post("/api/login", json={"token": "bad"}).status_code == 401
    assert client.post("/api/login", json={"token": "abc"}).status_code == 200
    assert client.get("/api/jobs").status_code == 200  # cookie được giữ
    assert client.get("/").status_code == 200


def test_files_path_traversal_blocked(client, tmp_path):
    from autoclip_vn.config import ROOT

    d = ROOT / "out" / "_pytest_proj"
    d.mkdir(parents=True, exist_ok=True)
    try:
        (d / "video.mp4").write_bytes(b"x")
        jid = db.create("single", "ytsearch1:s", {}, out_dir=str(d))
        assert client.get(f"/files/{jid}/video.mp4").status_code == 200
        assert client.get(f"/files/{jid}/..%2F..%2Fpyproject.toml").status_code in (400, 404)
        outside = db.create("single", "s", {}, out_dir=str(tmp_path))
        assert client.get(f"/files/{outside}/video.mp4").status_code == 403
    finally:
        (d / "video.mp4").unlink(missing_ok=True)
        d.rmdir()


def test_stt_dispatch_uses_api_when_configured(monkeypatch, tmp_path):
    from autoclip_vn.analysis import lyrics

    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "s.json")
    settings.save({"stt": {"provider": "api", "base_url": "http://x", "api_key": "k", "model": "whisper-1"}})
    called = {}
    monkeypatch.setattr(lyrics, "words_from_api", lambda wav, b, k, m: called.update(b=b, m=m) or [])
    lyrics.transcribe_words(tmp_path / "a.wav")
    assert called == {"b": "http://x", "m": "whisper-1"}


def test_settings_test_stt_endpoint(client, monkeypatch):
    from autoclip_vn.studio import app as appmod

    # 1. Local STT returns friendly info without calling external API
    r_loc = client.post("/api/settings/test-stt")
    assert r_loc.status_code == 200 and r_loc.json()["provider"] == "local"

    # 2. API STT missing URL/key/model returns 400
    client.put("/api/settings", json={"stt": {"provider": "api", "base_url": "", "api_key": "", "model": ""}})
    r_bad = client.post("/api/settings/test-stt")
    assert r_bad.status_code == 400

    # 3. API STT valid credentials posts WAV to /audio/transcriptions
    client.put("/api/settings", json={
        "stt": {"provider": "api", "base_url": "https://stt.example/v1/", "api_key": "k-stt-123", "model": "whisper-1"}
    })
    seen = {}

    class _FakeResp:
        def raise_for_status(self):
            return None

    def fake_post(url, **kw):
        seen["url"] = url
        seen["auth"] = kw["headers"]["Authorization"]
        seen["model"] = kw["data"]["model"]
        return _FakeResp()

    monkeypatch.setattr(appmod.httpx, "post", fake_post)
    r_ok = client.post("/api/settings/test-stt")
    assert r_ok.status_code == 200 and r_ok.json()["ok"] is True
    assert seen == {"url": "https://stt.example/v1/audio/transcriptions", "auth": "Bearer k-stt-123", "model": "whisper-1"}


def test_webhook_inbound_secret_validation_and_env_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(settings, "_corrupt", False)
    monkeypatch.delenv("AUTOCLIP_INBOUND_SECRET", raising=False)

    # Rejects non-empty secret shorter than 16 chars (and whitespace-only)
    with pytest.raises(ValueError):
        settings.save({"webhook": {"inbound_secret": "too-short-123"}})
    with pytest.raises(ValueError):
        settings.save({"webhook": {"inbound_secret": "   "}})

    # Env fallback ignored if < 16 chars; applied when >= 16 chars and file value empty
    monkeypatch.setenv("AUTOCLIP_INBOUND_SECRET", "short")
    assert settings.load()["webhook"]["inbound_secret"] == ""

    monkeypatch.setenv("AUTOCLIP_INBOUND_SECRET", "  env-secret-0123456789  ")
    loaded = settings.load()
    assert loaded["webhook"]["inbound_secret"] == "env-secret-0123456789"
    assert settings.public(loaded)["webhook"]["inbound_secret"] == "***"

    # Explicit valid secret in file overrides env and masks as '***' in public()
    # Leading/trailing whitespace is stripped on save
    saved_ws = settings.save({"webhook": {"inbound_secret": "  my_secret_16chars!  "}})
    assert saved_ws["webhook"]["inbound_secret"] == "my_secret_16chars!"
    assert settings.load()["webhook"]["inbound_secret"] == "my_secret_16chars!"

    saved = settings.save({"webhook": {"inbound_secret": "file-secret-abcdef123456"}})
    assert saved["webhook"]["inbound_secret"] == "file-secret-abcdef123456"
    assert settings.public()["webhook"]["inbound_secret"] == "***"

    # Submitting '***' or None keeps existing secret rather than failing < 16 validation
    kept = settings.save({"webhook": {"inbound_secret": "***"}, "device": "cpu"})
    assert kept["webhook"]["inbound_secret"] == "file-secret-abcdef123456"
    kept_none = settings.save({"webhook": {"inbound_secret": None}})
    assert kept_none["webhook"]["inbound_secret"] == "file-secret-abcdef123456"

    # Clearing removes saved secret (and without env var resolves to '')
    monkeypatch.delenv("AUTOCLIP_INBOUND_SECRET", raising=False)
    cleared = settings.save({"_clear": ["webhook.inbound_secret"]})
    assert cleared["webhook"]["inbound_secret"] == ""
    assert settings.public(cleared)["webhook"]["inbound_secret"] == ""

    # Corrupt settings.json must ignore AUTOCLIP_INBOUND_SECRET fallback
    monkeypatch.setenv("AUTOCLIP_INBOUND_SECRET", "env-secret-0123456789")
    settings.SETTINGS_FILE.write_text("{bad json", encoding="utf-8")
    settings.SETTINGS_FILE.with_suffix(".bak").unlink(missing_ok=True)
    corrupt_cfg = settings.load()
    assert settings.corrupt() is True
    assert corrupt_cfg["webhook"]["inbound_secret"] == ""


def test_db_nested_transaction_raises_runtime_error(tmp_path, monkeypatch):
    import os

    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(db, "_conn", None)

    c = db.conn()
    assert c.execute("PRAGMA busy_timeout").fetchone()[0] == 30000
    assert c.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert str(c.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
    assert (os.stat(tmp_path / "studio.db").st_mode & 0o777) == 0o600

    with db.transaction() as outer:
        outer.execute(
            "INSERT INTO jobs(kind,source,options,created) VALUES(?,?,?,?)",
            ("single", "ytsearch1:outer1", "{}", 1.0),
        )
        with pytest.raises(RuntimeError, match="lồng"):
            with db.transaction():
                pass
        # Outer transaction must remain intact and commit cleanly
        assert outer.in_transaction
        outer.execute(
            "INSERT INTO jobs(kind,source,options,created) VALUES(?,?,?,?)",
            ("single", "ytsearch1:outer2", "{}", 2.0),
        )

    sources = {j["source"] for j in db.list_jobs()}
    assert {"ytsearch1:outer1", "ytsearch1:outer2"} <= sources

    # Re-opening db.conn() while -wal/-shm exist resets their permissions to 0600 best-effort
    for suf in ("-wal", "-shm"):
        p = tmp_path / f"studio.db{suf}"
        assert p.exists()
        os.chmod(p, 0o644)
    monkeypatch.setattr(db, "_conn", None)
    c2 = db.conn()
    try:
        for suf in ("", "-wal", "-shm"):
            p = tmp_path / f"studio.db{suf}"
            assert p.exists() and (os.stat(p).st_mode & 0o777) == 0o600
    finally:
        c2.close()
        c.close()
        monkeypatch.setattr(db, "_conn", None)
