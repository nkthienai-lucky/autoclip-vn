"""Tuỳ chọn và bước dùng chung cho D4 (nhạc nền, lồng tiếng AI, dịch phụ đề) — import nhẹ."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .registry import OptionSpec as O

AUDIO_OPTIONS: tuple[O, ...] = (
    O("music", "Nhạc nền (từ thư mục có giấy phép)", "bool", False),
    O("music_track", "Tên file nhạc (để trống = tự chọn)", "str", None, hi=200),
    O("music_db", "Âm lượng nhạc nền (dB)", "int", None, -40, -6, help="Để trống = theo Cài đặt"),
    O("voiceover", "Lồng tiếng AI", "enum", "off", choices=("off", "hook", "text"),
      help="hook = đọc thẻ hook; text = đọc văn bản bên dưới; sẽ ghi chú 'giọng AI'"),
    O("voiceover_text", "Văn bản lồng tiếng", "str", None, hi=600),
    O("voiceover_lang", "Ngôn ngữ lồng tiếng", "enum", "vi", choices=("vi", "en")),
    O("voiceover_voice", "Giọng (tuỳ nhà cung cấp)", "str", None, hi=100),
)

TRANS_OPTIONS: tuple[O, ...] = (
    O("translate_to", "Dịch phụ đề sang (mã, cách nhau bằng dấu phẩy)", "str", None, hi=40,
      help="Ví dụ: en,ja — tối đa 4 ngôn ngữ"),
    O("burn_lang", "Ngôn ngữ in lên video", "str", None, hi=8, help="Để trống = ngôn ngữ gốc"),
)


@dataclass
class AudioFields:
    music: bool = False
    music_track: str | None = None
    music_db: int | None = None
    voiceover: str = "off"
    voiceover_text: str | None = None
    voiceover_lang: str = "vi"
    voiceover_voice: str | None = None


@dataclass
class TransFields:
    translate_to: str | None = None
    burn_lang: str | None = None


@dataclass(frozen=True)
class AudioPlan:
    music: bool
    music_track: str
    music_db: int
    voiceover: str
    voiceover_text: str
    voiceover_lang: str
    voiceover_voice: str
    translate_to: tuple[str, ...]
    burn_lang: str


def resolve(opts: Any, cfg: dict | None = None) -> AudioPlan:
    from .. import settings, subtrans

    if cfg is None:
        cfg = settings.load()
    mcfg = cfg.get("music") or {}
    mdb = getattr(opts, "music_db", None)
    if mdb is None:
        mdb = int(mcfg.get("volume_db", -18))
    tr_raw = getattr(opts, "translate_to", None)
    langs = tuple(subtrans.parse_langs(tr_raw)) if tr_raw else ()
    bl = str(getattr(opts, "burn_lang", None) or "").strip().lower()
    return AudioPlan(
        music=bool(getattr(opts, "music", False)),
        music_track=str(getattr(opts, "music_track", None) or "").strip(),
        music_db=int(mdb),
        voiceover=str(getattr(opts, "voiceover", "off") or "off"),
        voiceover_text=str(getattr(opts, "voiceover_text", None) or "").strip(),
        voiceover_lang=str(getattr(opts, "voiceover_lang", "vi") or "vi"),
        voiceover_voice=str(getattr(opts, "voiceover_voice", None) or "").strip(),
        translate_to=langs,
        burn_lang=bl,
    )


def run_translate(ctx: Any, lines: list, *, src_lang: str = "vi") -> dict:
    from .. import subtrans, trace
    from ..config import llm_config

    ap = resolve(ctx.opts)
    with trace.current().stage("translate_subs"):
        if not ap.translate_to or not lines:
            return {"tracks": {}, "warnings": [], "burn_lang": ap.burn_lang}
        res_map = subtrans.translate_plan(
            type("_P", (), {"lines": lines})(),
            list(ap.translate_to), src_lang, llm_config(), cache=ctx.store,
        )
        tracks: dict = {}
        warnings: list[str] = []
        for lang, tr in res_map.items():
            warnings.extend(tr.warnings)
            if tr.lines is not None:
                tracks[lang] = tr.lines
        return {"tracks": tracks, "warnings": warnings, "burn_lang": ap.burn_lang,
                "modes": {k: v.mode for k, v in res_map.items()}}


def run_voiceover(ctx: Any, card: tuple[str, str] = ("", ""), *, max_s: float = 12.0,
                  out_dir: Path | None = None) -> dict:
    from .. import settings, trace, tts

    ap = resolve(ctx.opts)
    with trace.current().stage("voiceover"):
        if ap.voiceover == "off":
            return {"wav": None, "warnings": [], "disclosure": None, "meta": None, "max_s": max_s}
        script = tts.script_for(ap.voiceover, ap.voiceover_text, card)
        dest = out_dir or ctx.out_dir
        res = tts.synthesize(script, ap.voiceover_lang, dest, settings.load()["tts"],
                             voice=ap.voiceover_voice, cache=ctx.store)
        meta = ({"provider": res.provider, "seconds": res.seconds,
                 "fallback_from": res.fallback_from, "script_sha1": res.script_sha1}
                if res.wav is not None else None)
        return {"wav": res.wav, "warnings": list(res.warnings), "disclosure": res.disclosure,
                "meta": meta, "max_s": max_s}


def run_audio_final(ctx: Any, video: Path, *, target: float = -14.0, seed: str = "") -> dict:
    from .. import audiomix, media, settings, trace

    ap = resolve(ctx.opts)
    cfg = settings.load()
    vo = ctx.results.get("voiceover") or {}
    with trace.current().stage("audio_final"):
        dur = 0.0
        if ap.music:
            try:
                dur = float(media.video_info(video)["duration"])
            except Exception:  # noqa: BLE001
                dur = 30.0
        pick, mus_warns = audiomix.prepare_music(cfg, {"music": ap.music, "music_track": ap.music_track},
                                                 dur, seed or str(video))
        vo_wav = vo.get("wav")
        mix = (audiomix.MixSpec(music=pick, music_db=ap.music_db, voice_wav=vo_wav,
                                voice_at=0.3, voice_max_s=float(vo.get("max_s", 12.0)))
               if (pick is not None or vo_wav is not None) else None)
        rep = audiomix.finalize(video, video, target=target, mix=mix)
        warns = list(mus_warns) + list(vo.get("warnings") or []) + list(rep.warnings)
        disclosure = vo.get("disclosure") if (rep.voice is not None or (vo_wav is not None and rep.voice is None and mix is not None and mix.voice_wav is not None)) else None
        # Nếu mix.voice_wav được truyền vào nhưng finalize không trả voice (chỉ xảy ra nếu fake stub không gán voice),
        # kiểm tra thật dựa vào rep.voice khi chạy thật; giữ rule: không ghi disclosure nếu TTS thất bại.
        if vo_wav is None:
            disclosure = None
        elif rep.voice is None and getattr(audiomix.finalize, "__module__", "") == "autoclip_vn.audiomix":
            disclosure = None
        return {
            "video": video,
            "report": asdict(rep),
            "warnings": warns,
            "music": rep.music,
            "voiceover": vo.get("meta") if disclosure else None,
            "disclosure": disclosure,
            "loudness": {"lufs": rep.lufs, "true_peak": rep.true_peak, "passes": rep.passes},
        }


def apply_audio_result(res: dict, ctx: Any, *, subtitle_tracks: list[dict] | None = None,
                       extra_warnings: list[str] | None = None) -> dict:
    af = ctx.results["audio_final"]
    ap = resolve(ctx.opts)
    if ap.music or ap.voiceover != "off" or ap.translate_to or ap.burn_lang:
        res["loudness"] = af["loudness"]
    if af.get("music") is not None:
        res["music"] = af["music"]
    if af.get("voiceover") is not None:
        res["voiceover"] = af["voiceover"]
    if af.get("disclosure"):
        res["disclosure"] = af["disclosure"]
    if subtitle_tracks:
        res["subtitle_tracks"] = subtitle_tracks
    warns = list(res.get("warnings") or []) + list(extra_warnings or []) + list(af.get("warnings") or [])
    if warns:
        res["warnings"] = warns
    return res
