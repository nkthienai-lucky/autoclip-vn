"""Lồng tiếng AI qua TTS cắm được (espeak-ng, piper, API OpenAI-compatible) + che khoá + ghi chú giọng AI."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import httpx

from . import ai_usage, media

AI_VOICE_NOTE = "Giọng AI: lồng tiếng bằng text-to-speech, không phải giọng người thật."
TTS_VERSION = 1
_CONTROL = re.compile(r"[\x00-\x1f\x7f]+")
_BEARER = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]+", re.I)


class TTSError(RuntimeError):
    """Lỗi tổng hợp giọng nói (thông điệp đã được che khoá bí mật)."""


def redact(msg: str, secrets: list[str] | tuple[str, ...] = ()) -> str:
    out = _BEARER.sub(r"\1***", str(msg))
    for s in secrets:
        if s and len(s) >= 2:
            out = out.replace(s, "***")
    return out


class TTSProvider(Protocol):
    name: str

    def available(self) -> bool: ...
    def synth(self, text: str, lang: str, out_wav: Path, voice: str = "") -> None: ...


def _valid_wav(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 44:
        return False
    try:
        data = media.probe(path)
        return any(s.get("codec_type") == "audio" for s in data.get("streams", []))
    except Exception:  # noqa: BLE001
        return path.read_bytes()[:4] == b"RIFF"


def _wav_duration(path: Path) -> float:
    try:
        data = media.probe(path)
        if "duration" in data.get("format", {}):
            return float(data["format"]["duration"])
        a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), {})
        if a.get("duration"):
            return float(a["duration"])
    except Exception:  # noqa: BLE001
        pass
    import wave

    try:
        with wave.open(str(path), "rb") as wf:
            return wf.getnframes() / float(wf.getframerate() or 22050)
    except Exception:  # noqa: BLE001
        return 0.0


class EspeakProvider:
    name = "espeak"

    def _bin(self) -> str | None:
        return shutil.which("espeak-ng") or shutil.which("espeak")

    def available(self) -> bool:
        return self._bin() is not None

    def synth(self, text: str, lang: str, out_wav: Path, voice: str = "") -> None:
        exe = self._bin()
        if not exe:
            raise TTSError("Chưa cài espeak-ng")
        out_wav = Path(out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_wav.with_name(f".{out_wav.stem}.part{out_wav.suffix}")
        try:
            proc = subprocess.run([exe, "-v", voice or lang or "vi", "-w", str(tmp), text],
                                  capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
            if proc.returncode != 0 or not _valid_wav(tmp):
                raise TTSError(f"espeak-ng lỗi ({proc.returncode}): {(proc.stderr or '').strip()[:200]}")
            os.replace(tmp, out_wav)
        finally:
            tmp.unlink(missing_ok=True)


class PiperProvider:
    name = "piper"

    def __init__(self, piper_model: str = "") -> None:
        self.piper_model = piper_model

    def available(self) -> bool:
        return bool(shutil.which("piper") and self.piper_model and Path(self.piper_model).is_file())

    def synth(self, text: str, lang: str, out_wav: Path, voice: str = "") -> None:
        exe = shutil.which("piper")
        if not exe or not self.piper_model or not Path(self.piper_model).is_file():
            raise TTSError("Chưa cài piper hoặc thiếu model")
        out_wav = Path(out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_wav.with_name(f".{out_wav.stem}.part{out_wav.suffix}")
        try:
            proc = subprocess.run([exe, "--model", self.piper_model, "--output_file", str(tmp)],
                                  input=text, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
            if proc.returncode != 0 or not _valid_wav(tmp):
                raise TTSError(f"piper lỗi ({proc.returncode}): {(proc.stderr or '').strip()[:200]}")
            os.replace(tmp, out_wav)
        finally:
            tmp.unlink(missing_ok=True)


class OpenAICompatProvider:
    name = "api"

    def __init__(self, base_url: str, api_key: str, model: str = "tts-1",
                 *, transport: httpx.BaseTransport | None = None, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model or "tts-1"
        self.transport = transport
        self.timeout = timeout

    def available(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    def synth(self, text: str, lang: str, out_wav: Path, voice: str = "") -> None:
        if not self.available():
            raise TTSError("Chưa cấu hình đủ TTS API")
        out_wav = Path(out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_wav.with_name(f".{out_wav.stem}.part{out_wav.suffix}")
        t0 = time.monotonic()
        try:
            with httpx.Client(transport=self.transport, timeout=self.timeout) as client:
                r = client.post(
                    f"{self.base_url}/audio/speech",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"model": self.model, "input": text, "voice": voice or "alloy", "response_format": "wav"},
                )
                r.raise_for_status()
            ctype = (r.headers.get("content-type") or "").lower()
            if ctype and not ("audio/" in ctype or "octet-stream" in ctype):
                raise TTSError(f"TTS API trả về định dạng không phải audio ({ctype})")
            if len(r.content) <= 44:
                raise TTSError("TTS API trả về dữ liệu âm thanh rỗng")
            tmp.write_bytes(r.content)
            if not _valid_wav(tmp):
                raise TTSError("TTS API trả về WAV không hợp lệ")
            os.replace(tmp, out_wav)
            ai_usage.record_usage(
                "tts_api",
                base_url=self.base_url,
                model=self.model,
                audio_seconds=_wav_duration(out_wav),
                latency_ms=int((time.monotonic() - t0) * 1000),
                ok=True,
            )
        except TTSError as e:
            ai_usage.record_usage(
                "tts_api",
                base_url=self.base_url,
                model=self.model,
                latency_ms=int((time.monotonic() - t0) * 1000),
                ok=False,
                error=redact(str(e), [self.api_key]),
            )
            raise
        except httpx.HTTPStatusError as e:
            msg = redact(f"TTS API HTTP {e.response.status_code}", [self.api_key])
            ai_usage.record_usage(
                "tts_api",
                base_url=self.base_url,
                model=self.model,
                latency_ms=int((time.monotonic() - t0) * 1000),
                ok=False,
                error=msg,
            )
            raise TTSError(msg) from e
        except Exception as e:  # noqa: BLE001
            msg = redact(f"TTS API lỗi: {type(e).__name__}: {e}", [self.api_key])
            ai_usage.record_usage(
                "tts_api",
                base_url=self.base_url,
                model=self.model,
                latency_ms=int((time.monotonic() - t0) * 1000),
                ok=False,
                error=msg,
            )
            raise TTSError(msg) from e
        finally:
            tmp.unlink(missing_ok=True)


@dataclass
class TTSResult:
    wav: Path | None
    provider: str | None
    seconds: float
    fallback_from: str | None
    warnings: list[str] = field(default_factory=list)
    disclosure: str | None = None
    script_sha1: str = ""


def script_for(mode: str, text: str, copy_card: tuple[str, str] = ("", "")) -> str:
    raw = f"{copy_card[0]} {copy_card[1]}" if mode == "hook" else text
    cleaned = " ".join(_CONTROL.sub(" ", str(raw or "")).split())
    return cleaned[:600]


def _providers_from_cfg(cfg: dict) -> list[TTSProvider]:
    pname = str(cfg.get("provider") or "off")
    if pname == "off":
        return []
    out: list[TTSProvider] = []
    if pname == "api":
        out.append(OpenAICompatProvider(cfg.get("base_url", ""), cfg.get("api_key", ""), cfg.get("model", "")))
    elif pname == "piper":
        out.append(PiperProvider(cfg.get("piper_model", "")))
    elif pname == "espeak":
        out.append(EspeakProvider())
    fb = str(cfg.get("fallback") or "none")
    if fb == "espeak" and pname != "espeak":
        out.append(EspeakProvider())
    return out


def synthesize(text: str, lang: str, out_dir: Path, cfg: dict, *, voice: str = "",
               providers: list[TTSProvider] | None = None, cache=None) -> TTSResult:
    """Tổng hợp giọng nói (không bao giờ ném lỗi); thử chính rồi dự phòng; lỗi hết trả wav=None."""
    secrets = [str(cfg.get("api_key") or "")]
    script = script_for("text", text)
    if not script:
        return TTSResult(None, None, 0.0, None, [], None, "")
    sha = hashlib.sha1(script.encode("utf-8")).hexdigest()
    plist = list(providers) if providers is not None else _providers_from_cfg(cfg)
    if not plist:
        return TTSResult(None, None, 0.0, None, ["Chưa bật nhà cung cấp lồng tiếng AI"], None, sha)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_voice = voice or str(cfg.get("voice") or "")
    errs: list[str] = []
    warnings: list[str] = []
    primary_name: str | None = None

    for idx, prov in enumerate(plist):
        pname = getattr(prov, "name", f"provider_{idx}")
        if idx == 0:
            primary_name = pname
        try:
            if not prov.available():
                errs.append(f"{pname}: không khả dụng")
                continue
        except Exception as e:  # noqa: BLE001
            errs.append(redact(f"{pname}: {e}", secrets))
            continue

        target_wav = out_dir / f"voiceover_{sha[:12]}_{pname}.wav"

        def _run_synth(dst: Path) -> None:
            prov.synth(script, lang, dst, use_voice)
            if not _valid_wav(dst):
                raise TTSError(f"{pname}: tạo file WAV rỗng hoặc hỏng")

        try:
            if cache is not None:
                inputs = {"text_sha1": sha, "lang": lang, "voice": use_voice,
                          "provider": pname, "model": str(cfg.get("model") or cfg.get("piper_model") or "")}
                cached_p = cache.get_or_build("tts", "voiceover", TTS_VERSION, inputs, _run_synth,
                                              filename="voiceover.wav")
                shutil.copyfile(cached_p, target_wav)
            else:
                _run_synth(target_wav)
            dur = _wav_duration(target_wav)
            if dur <= 0:
                target_wav.unlink(missing_ok=True)
                raise TTSError(f"{pname}: thời lượng WAV bằng 0")
            fb_from = primary_name if idx > 0 else None
            if fb_from:
                warnings.append(f"TTS '{fb_from}' lỗi ({'; '.join(errs)}), đã chuyển sang '{pname}'")
            return TTSResult(wav=target_wav, provider=pname, seconds=round(dur, 2), fallback_from=fb_from,
                             warnings=warnings, disclosure=AI_VOICE_NOTE, script_sha1=sha)
        except Exception as e:  # noqa: BLE001
            target_wav.unlink(missing_ok=True)
            errs.append(redact(f"{pname}: {e}", secrets))

    return TTSResult(None, None, 0.0, None,
                     [redact(f"Lồng tiếng thất bại: {'; '.join(errs)}", secrets)], None, sha)


def append_disclosure(caption_path: Path) -> None:
    """Thêm ghi chú giọng AI vào caption.txt đúng một lần."""
    caption_path = Path(caption_path)
    cur = caption_path.read_text(encoding="utf-8") if caption_path.is_file() else ""
    if AI_VOICE_NOTE in cur:
        return
    sep = "\n" if cur and not cur.endswith("\n") else ""
    caption_path.write_text(f"{cur}{sep}{AI_VOICE_NOTE}\n", encoding="utf-8")
