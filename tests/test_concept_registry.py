import pytest
from fastapi.testclient import TestClient

from autoclip_vn import engine, settings
from autoclip_vn.concepts import registry
from autoclip_vn.studio import db, runner, validate

OLD_NOTCAO = ["1_nap_nguon", "2_phan_tich_nhac", "3_bo_vien_den", "4_lap_chi_muc_loi", "5_tach_giong", "6_do_cao_do",
              "7_chon_doan", "7b_do_lai_chinh_xac", "8_cat_canh_tim_mat", "9_llm", "10_ve_panel",
              "translate_subs", "voiceover", "11_render", "audio_final", "12_qa_bia"]


def test_stages_match_runner():
    assert list(registry.get("notcao").stages) == OLD_NOTCAO == runner.STAGES["notcao"]
    assert runner.STAGES["rerender"] and runner.STAGES["export"]
    assert set(runner.ENGINE_KINDS) == {
        "chorus", "single", "notcao", "analyze", "compare", "toppeaks", "lyricvideo", "viral_clips",
    }
    assert validate.KINDS == {
        "chorus", "single", "notcao", "analyze", "compare", "toppeaks", "lyricvideo", "viral_clips",
        "viral", "podcast", "highlights",
    }


def test_validate_options():
    assert registry.validate_options("notcao", {"duration": 30}) == {"duration": 30.0}
    assert registry.validate_options("notcao", {"duration": None, "brand": ""}) == {}
    with pytest.raises(ValueError, match="Tuỳ chọn không hợp lệ"):
        registry.validate_options("notcao", {"nope": 1})
    with pytest.raises(ValueError, match="duration"):
        registry.validate_options("notcao", {"duration": 999})
    with pytest.raises(ValueError):
        registry.validate_options("single", {"segments": 2})  # single không có segments
    with pytest.raises(ValueError, match="Loại job không hỗ trợ"):
        registry.get("zzz")


def test_engine_concept_chorus_single_same_module():
    assert engine._concept("chorus") is engine._concept("single")
    assert engine._concept("notcao").__name__.endswith("notcao")


def test_alias_resolution():
    c = registry.Concept("zz_alias_t", "t", (), (), "autoclip_vn.concepts.analyze", aliases=("zz_alias_b",))
    registry.register(c)
    try:
        assert registry.get("zz_alias_b") is c
        with pytest.raises(ValueError):
            registry.register(c)
    finally:
        registry._REG.pop("zz_alias_t"); registry._ALIAS.pop("zz_alias_b")


def test_api_concepts(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    monkeypatch.delenv("AUTOCLIP_TOKEN", raising=False)
    from autoclip_vn.studio import app as appmod

    r = TestClient(appmod.app).get("/api/concepts")
    assert r.status_code == 200
    d = {c["kind"]: c for c in r.json()}
    assert {"chorus", "single", "notcao", "analyze"} <= set(d)
    assert all(c["title"] and all(o["name"] for o in c["options"]) for c in d.values())
    assert "pre_roll" in [o["name"] for o in d["notcao"]["options"]]
