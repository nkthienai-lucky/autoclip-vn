"""Kiểm tra mở rộng từ khoá và chống JSON rác / rò khoá bí mật."""

from __future__ import annotations

import logging

import httpx
import pytest

from autoclip_vn.config import LLMConfig
from autoclip_vn.discover.expand import expand_keywords, openai_chat


def test_expand_disabled_uses_offline():
    called = []
    kws, src = expand_keywords("Sơn Tùng", LLMConfig("", "", ""), chat=lambda m: called.append(m) or "")
    assert src == "offline" and not called
    assert kws[0] == "Sơn Tùng" and len(kws) <= 6


def test_expand_valid_llm_json():
    cfg = LLMConfig("https://llm.example/v1", "sk-secret", "m1")
    kws, src = expand_keywords("Hoà Minzy", cfg, chat=lambda m: '{"keywords": ["hoà minzy live", "bắc bling"]}')
    assert src == "llm" and kws == ["Hoà Minzy", "hoà minzy live", "bắc bling"]


def test_expand_junk_json_hardening():
    cfg = LLMConfig("https://llm.example/v1", "sk-secret", "m1")
    for junk in (
        "xin chào",
        "{",
        '{"keywords": "x"}',
        '{"keywords": [1, null, {"a": 1}]}',
        '{"keywords": ["http://evil.com", "a\\nb", "' + ("z" * 1000) + '"]}',
    ):
        kws, src = expand_keywords("Đen Vâu", cfg, chat=lambda m, j=junk: j)
        assert kws[0] == "Đen Vâu" and src.startswith("offline (")

    huge = '{"keywords": [' + ",".join(f'"kw {i}"' for i in range(500)) + "]}"
    kws, src = expand_keywords("Đen Vâu", cfg, n=5, chat=lambda m: huge)
    assert src == "llm" and len(kws) == 5 and kws[0] == "Đen Vâu"


def test_expand_error_and_secret_never_leaked(caplog):
    cfg = LLMConfig("https://llm.example/v1", "sk-secret-xyz", "m1")

    def boom(m):
        raise RuntimeError("LLM 429")

    kws, src = expand_keywords("Hà Anh Tuấn", cfg, chat=boom)
    assert src.startswith("offline (") and "sk-secret-xyz" not in src and kws[0] == "Hà Anh Tuấn"

    tr = httpx.MockTransport(lambda req: httpx.Response(401, text="Unauthorized sk-secret-xyz"))
    fn = openai_chat(cfg, transport=tr)
    with caplog.at_level(logging.DEBUG):
        kws2, src2 = expand_keywords("Mỹ Tâm", cfg, chat=fn)
    assert src2.startswith("offline (")
    assert "sk-secret-xyz" not in src2 and "sk-secret-xyz" not in caplog.text


def test_expand_rejects_bad_topic():
    cfg = LLMConfig("", "", "")
    for bad in ("", "   ", "a" * 201, "x\ny"):
        with pytest.raises(ValueError, match="chủ đề"):
            expand_keywords(bad, cfg)
