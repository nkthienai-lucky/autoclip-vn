"""Lời bài hát theo từng từ: ưu tiên phụ đề YouTube (json3), dự phòng faster-whisper."""

from __future__ import annotations

import json
import re
import time
import unicodedata
from pathlib import Path

from ..models import LyricLine, Word


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


_NOISE = re.compile(r"^\[.*\]$|^\(.*\)$|^♪+$")


def _clean(tok: str) -> str:
    tok = re.sub(r"[♪♫♬♩🎵🎶]", "", nfc(tok)).strip()
    return "" if _NOISE.match(tok) else tok


_BRACKETS = re.compile(r"\[[^\]]*\]|\([^)]*\)|>>|&gt;&gt;")


def strip_annotations(tokens: list[tuple[str, float, float]]) -> list[tuple[str, float, float]]:
    """Bỏ chú thích kiểu [âm nhạc], (vỗ tay), >> kể cả khi bị tách thành nhiều token."""
    out, depth = [], 0
    for tok, s, e in tokens:
        t = tok.strip()
        if t in (">>", "&gt;&gt;"):
            continue
        opened = t.count("[") + t.count("(")
        closed = t.count("]") + t.count(")")
        if depth == 0 and opened == 0 and closed == 0:
            out.append((tok, s, e))
        depth = max(0, depth + opened - closed)
    return out


def words_from_json3(path: Path, start: float, end: float) -> list[Word]:
    """Đọc json3 của YouTube, trả các từ nằm trong [start, end), thời gian tương đối với start."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    words: list[Word] = []
    for ev in data.get("events", []):
        segs = ev.get("segs")
        if not segs or "tStartMs" not in ev:
            continue
        t0 = ev["tStartMs"] / 1000
        dur = ev.get("dDurationMs", 2000) / 1000
        texts = [(s.get("utf8", ""), s.get("tOffsetMs")) for s in segs]
        if len(texts) > 1 and any(off is not None for _, off in texts[1:]):
            # Phụ đề tự động: mỗi seg là 1 từ có offset riêng.
            starts = [t0 + (off or 0) / 1000 for _, off in texts]
            raw = [(txt, starts[i], starts[i + 1] if i + 1 < len(starts) else t0 + dur)
                   for i, (txt, _) in enumerate(texts)]
            for txt, ws, we in strip_annotations(raw):
                tok = _clean(txt)
                if tok:
                    words.append(Word(w=tok, start=ws, end=max(ws + 0.08, we)))
        else:
            # Phụ đề thủ công: cả dòng, chia đều thời gian theo số âm tiết.
            line = _BRACKETS.sub(" ", nfc("".join(t for t, _ in texts).replace("\n", " ")))
            toks = [c for c in (_clean(t) for t in line.split()) if c]
            if not toks:
                continue
            # Dòng kéo dài (ngân, nhạc dạo) không có nghĩa là từ dài -> giới hạn 0.6s/từ.
            per = min(dur / len(toks), 0.6)
            for i, tok in enumerate(toks):
                words.append(Word(w=tok, start=t0 + i * per, end=t0 + (i + 1) * per))
    return shift_words(words, start, end)


def shift_words(words: list[Word], start: float, end: float) -> list[Word]:
    out = []
    for w in words:
        if w.end <= start or w.start >= end:
            continue
        s, e = max(w.start, start) - start, min(w.end, end) - start
        if e - s >= 0.05:
            out.append(Word(w=w.w, start=round(s, 3), end=round(e, 3)))
    return out


_HTML_TAG = re.compile(r"<[^>]+>")


def words_from_sub(sub_path: Path, start: float = 0.0, end: float | None = None) -> tuple[list[LyricLine], list[Word]]:
    """Đọc phụ đề .srt/.vtt/.ass (qua pysubs2) hoặc .json3 -> (lines, words) tương đối với `start`."""
    sub_path = Path(sub_path)
    win_end = 1e12 if end is None else float(end)
    if sub_path.suffix.lower() == ".json3":
        words = words_from_json3(sub_path, start, win_end)
        from ..subtitles import words_to_lines

        return words_to_lines(words), words

    import pysubs2

    subs = pysubs2.load(str(sub_path), encoding="utf-8-sig")
    lines: list[LyricLine] = []
    words: list[Word] = []
    for ev in subs:
        ev_s = ev.start / 1000.0
        ev_e = ev.end / 1000.0
        if ev_e <= start or ev_s >= win_end:
            continue
        s_rel = max(ev_s, start) - start
        e_rel = min(ev_e, win_end) - start
        if e_rel - s_rel < 0.05:
            continue
        raw = _HTML_TAG.sub(" ", ev.plaintext.replace("\r", " ").replace("\n", " "))
        cleaned = _BRACKETS.sub(" ", nfc(raw))
        toks = [c for c in (_clean(t) for t in cleaned.split()) if c]
        if not toks:
            continue
        lines.append(LyricLine(text=" ".join(toks), start=round(s_rel, 3), end=round(e_rel, 3)))
        dur = e_rel - s_rel
        weights = [max(1, len(tok)) for tok in toks]
        total_w = sum(weights)
        cur = s_rel
        for i, (tok, wt) in enumerate(zip(toks, weights)):
            w_end = e_rel if i == len(toks) - 1 else cur + dur * (wt / total_w)
            words.append(Word(w=tok, start=round(cur, 3), end=round(max(cur + 0.02, w_end), 3)))
            cur = w_end
    lines.sort(key=lambda ln: (ln.start, ln.end))
    words.sort(key=lambda w: (w.start, w.end))
    return lines, words


def _is_hallucination(text: str) -> bool:
    t = text.lower()
    bad = ("subscribe", "đăng ký kênh", "cảm ơn các bạn đã theo dõi", "hãy like", "ghiền mì gõ")
    if any(b in t for b in bad):
        return True
    toks = t.split()
    return len(toks) >= 6 and len(set(toks)) / len(toks) < 0.3  # lặp vòng


def preload_cuda_libs() -> None:
    """ctranslate2 cần runtime/cublas/cudnn của CUDA 12 theo đúng thứ tự phụ thuộc."""
    import ctypes
    import glob
    import importlib.util
    import os

    if os.name != "posix":
        return

    rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
    seen: set[str] = set()
    specs = (
        ("nvidia.cuda_runtime", ("libcudart.so*",)),
        ("nvidia.cublas", ("libcublasLt.so*", "libcublas.so*")),
        ("nvidia.curand", ("libcurand.so*",)),
        ("nvidia.cufft", ("libcufft.so*",)),
        ("nvidia.cudnn", ("libcudnn_ops.so*", "libcudnn_cnn.so*", "libcudnn_adv.so*", "libcudnn*.so*")),
    )
    for pkg, patterns in specs:
        try:
            spec = importlib.util.find_spec(pkg)
        except (ImportError, ValueError):  # bản CPU thuần: không có gói `nvidia`
            continue
        if not spec or not spec.submodule_search_locations:
            continue
        for d in spec.submodule_search_locations:
            for pat in patterns:
                for lib in sorted(glob.glob(f"{d}/lib/{pat}")):
                    if lib in seen:
                        continue
                    seen.add(lib)
                    try:
                        ctypes.CDLL(lib, mode=rtld_global)
                    except OSError:
                        pass


def _cpu_kwargs(dev: str) -> dict:
    """cpu_threads chỉ truyền cho đường CPU; 0/không cấu hình -> mặc định của faster-whisper."""
    from ..threads import effective, whisper_cpu_threads

    n = whisper_cpu_threads(effective())
    return {"cpu_threads": n} if dev == "cpu" and n > 0 else {}


_CPU_WHISPER_LOCK = None


def _whisper_lock():
    global _CPU_WHISPER_LOCK
    if _CPU_WHISPER_LOCK is None:
        import threading

        _CPU_WHISPER_LOCK = threading.Lock()
    return _CPU_WHISPER_LOCK


_CPU_WHISPER_LRU: tuple[tuple[str, str, str, int], object] | None = None


def _get_whisper_model(model_size: str, dev: str, ctype: str):
    """Cache LRU-1 trên CPU (hoặc cả CUDA khi AUTOCLIP_CACHE_WHISPER_CUDA=1 ở Remote Worker)."""
    import os
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Chưa cài module Whisper offline (faster-whisper). Hãy bật STT API miễn phí "
            "(Groq whisper-large-v3-turbo) hoặc cài thêm trong Cài đặt -> Quản lý gói mở rộng."
        ) from exc

    kw = _cpu_kwargs(dev)
    cache_cuda = os.environ.get("AUTOCLIP_CACHE_WHISPER_CUDA") == "1"
    if dev != "cpu" and not cache_cuda:
        try:
            return WhisperModel(model_size, device=dev, compute_type=ctype, local_files_only=True, **kw)
        except Exception:  # noqa: BLE001
            return WhisperModel(model_size, device=dev, compute_type=ctype, **kw)

    key = (model_size, dev, ctype, int(kw.get("cpu_threads", 0)))
    global _CPU_WHISPER_LRU
    with _whisper_lock():
        if _CPU_WHISPER_LRU is not None and _CPU_WHISPER_LRU[0] == key:
            return _CPU_WHISPER_LRU[1]
        try:
            m = WhisperModel(model_size, device=dev, compute_type=ctype, local_files_only=True, **kw)
        except Exception:  # noqa: BLE001
            m = WhisperModel(model_size, device=dev, compute_type=ctype, **kw)
        _CPU_WHISPER_LRU = (key, m)
        return m


def _load_whisper_audio(wav: Path):
    if wav.suffix.lower() in (".wav", ".flac"):
        try:
            import numpy as np
            import soundfile as sf

            audio, sr = sf.read(str(wav), dtype="float32")
            if sr == 16000:
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                return np.ascontiguousarray(audio, dtype=np.float32)
        except Exception:  # noqa: BLE001
            pass
    import librosa

    audio, _ = librosa.load(str(wav), sr=16000, mono=True)  # tránh đọc qua PyAV
    return audio


def _resolve_stt_language(language: str | None) -> str:
    if language is None:
        try:
            from .. import settings

            language = settings.load().get("stt", {}).get("language", "vi")
        except Exception:  # noqa: BLE001
            language = "vi"
    return (str(language or "vi").strip().lower()) or "vi"


def _audio_duration_s(media_path: Path, payload: dict | None = None) -> float:
    if isinstance(payload, dict):
        dur = payload.get("duration")
        if isinstance(dur, (int, float)) and dur > 0:
            return float(dur)
    try:
        import soundfile as sf

        return float(sf.info(str(media_path)).duration)
    except Exception:  # noqa: BLE001
        pass
    if isinstance(payload, dict):
        ends = [float(w["end"]) for w in (payload.get("words") or []) if isinstance(w, dict) and "end" in w]
        if ends:
            return max(ends)
    return 0.0


def words_from_whisper(wav: Path, model_size: str = "medium", device: str = "auto",
                       language: str | None = None) -> list[Word]:
    return words_from_whisper_ex(wav, model_size, device, language=language)[0]


def words_from_whisper_ex(wav: Path, model_size: str = "medium", device: str = "auto",
                          language: str | None = None) -> tuple[list[Word], str]:
    """Nhận lời trên đoạn audio (đã cắt theo cửa sổ). Trả (từ, thiết bị THỰC SỰ dùng: 'cuda' | 'cpu')."""
    from . import remote_gpu

    remote_res = remote_gpu.transcribe_remote(wav, model_size=model_size)
    if remote_res is not None:
        return remote_res

    lang = _resolve_stt_language(language)
    preload_cuda_libs()

    from ..config import torch_device

    if device == "auto":
        device = torch_device()
    attempts = [("cuda", "float16"), ("cpu", "int8")] if device == "cuda" else [("cpu", "int8")]
    last_err: Exception | None = None
    audio = None
    for dev, ctype in attempts:
        try:
            import numpy as np

            model = _get_whisper_model(model_size, dev, ctype)
            if audio is None:
                audio = _load_whisper_audio(wav)
            rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0

            def _decode(use_vad: bool, min_lp: float, max_nsp: float) -> list[Word]:
                kw = {"vad_filter": use_vad, "condition_on_previous_text": False, "beam_size": 5, "word_timestamps": True}
                if use_vad:
                    kw["vad_parameters"] = {"threshold": 0.3, "min_silence_duration_ms": 500}
                if lang != "auto":
                    kw["language"] = lang
                segments, _ = model.transcribe(audio, **kw)
                found: list[Word] = []
                for seg in segments:
                    if seg.no_speech_prob > max_nsp or seg.avg_logprob < min_lp or _is_hallucination(seg.text):
                        continue
                    for w in seg.words or []:
                        tok = _clean(w.word)
                        if tok:
                            found.append(Word(w=tok, start=round(w.start, 3), end=round(max(w.end, w.start + 0.08), 3)))
                return found

            words = _decode(True, -1.2, 0.6)
            # Giọng hát ngân/echo dễ bị Silero VAD cắt nhầm -> thử lại không VAD khi audio có tín hiệu
            if not words and rms > 1e-3:
                words = _decode(False, -1.6, 0.75)
            return words, dev
        except Exception as e:  # thiếu CUDA/cuDNN -> ghi rõ lý do trước khi fallback CPU
            last_err = e
            if dev == "cuda":
                print(f"[whisper] CUDA lỗi ({e}) -> chuyển sang CPU", flush=True)
    raise RuntimeError(f"faster-whisper thất bại: {last_err}")


def words_from_api(wav: Path, base_url: str, api_key: str, model: str = "whisper-1",
                   language: str | None = None) -> list[Word]:
    """Nhận lời qua API tương thích OpenAI (/audio/transcriptions, timestamp theo từ)."""
    import httpx

    lang = _resolve_stt_language(language)
    form_data: dict[str, str] = {
        "model": model,
        "response_format": "verbose_json",
        "timestamp_granularities[]": "word",
    }
    if lang != "auto":
        form_data["language"] = lang

    wav_path = Path(wav)
    mime = "audio/mpeg" if wav_path.suffix.lower() == ".mp3" else "audio/wav"
    t0 = time.monotonic()
    try:
        with open(wav_path, "rb") as f:
            r = httpx.post(
                f"{base_url.rstrip('/')}/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key}"},
                files={"file": (wav_path.name, f, mime)},
                data=form_data,
                timeout=180,
            )
        r.raise_for_status()
        payload = r.json()
        dur = _audio_duration_s(wav_path, payload if isinstance(payload, dict) else None)
        try:
            from .. import ai_usage

            ai_usage.record_usage(
                "stt_api",
                base_url=base_url,
                model=model,
                audio_seconds=dur,
                latency_ms=int((time.monotonic() - t0) * 1000),
                ok=True,
            )
        except Exception:  # noqa: BLE001
            pass
    except Exception as e:
        dur = _audio_duration_s(wav_path)
        try:
            from .. import ai_usage

            ai_usage.record_usage(
                "stt_api",
                base_url=base_url,
                model=model,
                audio_seconds=dur,
                latency_ms=int((time.monotonic() - t0) * 1000),
                ok=False,
                error=f"{type(e).__name__}: {e}",
            )
        except Exception:  # noqa: BLE001
            pass
        raise

    out = []
    for w in (payload.get("words") or []) if isinstance(payload, dict) else []:
        tok = _clean(w.get("word", ""))
        if tok:
            out.append(Word(w=tok, start=round(w["start"], 3), end=round(max(w["end"], w["start"] + 0.08), 3)))
    return out


def transcribe_words_ex(wav: Path, local_model: str | None = None) -> tuple[list[Word], str]:
    """Như transcribe_words nhưng trả thêm thiết bị thực dùng ('api' | 'cuda' | 'cpu')."""
    from .. import settings

    stt = settings.load()["stt"]
    if stt["provider"] == "api" and stt["base_url"] and stt["api_key"]:
        return words_from_api(wav, stt["base_url"], stt["api_key"], stt["model"]), "api"
    return words_from_whisper_ex(wav, local_model or stt["local_model"])


def transcribe_words(wav: Path, local_model: str | None = None) -> list[Word]:
    """Dùng nhà cung cấp theo cài đặt: 'local' (faster-whisper) hoặc 'api'."""
    return transcribe_words_ex(wav, local_model)[0]


def transcribe_long_audio(
    media_path: Path,
    *,
    max_chunk_s: float = 1200.0,
    subtitle_path: Path | str | None = None,
    work_dir: Path | None = None,
    lyrics_source_hint: str | None = None,
) -> tuple[list[LyricLine], list[Word], str]:
    """Nhận lời thoại cho video dài (podcast/interview): ưu tiên phụ đề có sẵn, không có thì chia khúc MP3 16kHz 64k."""
    import tempfile

    if subtitle_path and Path(subtitle_path).is_file():
        sub_p = Path(subtitle_path)
        lines, words = words_from_sub(sub_p)
        if words or lines:
            src = lyrics_source_hint or ("custom" if sub_p.suffix.lower() in (".srt", ".vtt") else "youtube")
            return lines, words, src

    from ..cachefs import atomic_replace
    from ..media import probe, run
    from ..subtitles import words_to_lines

    media_path = Path(media_path)
    info = probe(media_path)
    duration = float(info["format"]["duration"])
    if duration <= 0:
        return [], [], "none"

    chunk_len = max(1.0, float(max_chunk_s))
    all_words: list[Word] = []

    def _run_chunks(cdir: Path) -> None:
        cdir.mkdir(parents=True, exist_ok=True)
        offset = 0.0
        idx = 0
        try:
            while offset < duration - 0.05:
                dur = min(chunk_len, duration - offset)
                chunk_mp3 = cdir / f"chunk_{idx:03d}_{int(round(offset))}_{int(round(dur))}.mp3"
                if not chunk_mp3.is_file() or chunk_mp3.stat().st_size == 0:
                    cmd = [
                        "ffmpeg", "-y", "-v", "error",
                        "-ss", f"{offset:.3f}", "-t", f"{dur:.3f}",
                        "-i", str(media_path), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k",
                        "-f", "mp3",
                    ]
                    atomic_replace(chunk_mp3, lambda tmp, c=cmd: run([*c, str(tmp)]))
                try:
                    ws = transcribe_words(chunk_mp3)
                    for w in ws:
                        all_words.append(Word(w=w.w, start=round(w.start + offset, 3), end=round(w.end + offset, 3)))
                except Exception as e:  # noqa: BLE001
                    print(f"[lyrics] Bỏ qua khúc {idx} ({offset:.0f}s): {e}", flush=True)
                finally:
                    chunk_mp3.unlink(missing_ok=True)
                offset += dur
                idx += 1
        finally:
            for leftover in cdir.glob("chunk_*.mp3"):
                leftover.unlink(missing_ok=True)
            locks_dir = cdir / ".locks"
            if locks_dir.is_dir():
                for lf in locks_dir.glob("chunk_*.mp3.lock"):
                    lf.unlink(missing_ok=True)
                try:
                    locks_dir.rmdir()
                except OSError:
                    pass
            try:
                cdir.rmdir()
            except OSError:
                pass

    if work_dir is not None:
        _run_chunks(Path(work_dir) / "stt_chunks")
    else:
        with tempfile.TemporaryDirectory(prefix="stt_chunks_") as tmp:
            _run_chunks(Path(tmp))

    lines = words_to_lines(all_words)
    return lines, all_words, ("whisper" if all_words else "none")
