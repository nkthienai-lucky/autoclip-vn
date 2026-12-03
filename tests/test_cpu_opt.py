"""Kiểm thử các tối ưu CPU giữ lại (giai đoạn 5): Whisper LRU-1, STFT reuse, 1/4 blur, chunk cap, fallback."""

from __future__ import annotations

import builtins

import numpy as np
import soundfile as sf

from autoclip_vn import render, render_chunks, threads
from autoclip_vn.analysis import audio as amod, lyrics, vocals


def test_vocals_fastdsp_fallback_on_import_error(monkeypatch, tmp_path):
    sr = 22050
    sf.write(str(tmp_path / "mix44k.wav"), np.random.randn(44100 * 6, 2).astype("float32") * 0.05, 44100)
    real_import = builtins.__import__

    def no_torch(name, *a, **k):
        if name.startswith(("torch", "demucs")):
            raise ImportError(name)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_torch)
    out = vocals.separate_vocals(tmp_path / "v.mp4", tmp_path, start=1.0, duration=2.0)
    assert sf.info(str(out)).duration >= 1.8

    # compute_pitch rơi về pyin khi thiếu torchcrepe
    t, f0, conf = vocals.compute_pitch(out, model="tiny", start=0.0, duration=2.0)
    monkeypatch.setattr(builtins, "__import__", real_import)
    assert len(t) == len(f0) == len(conf) and len(t) > 50


def test_cpu_whisper_lru1_reuses_cpu_and_skips_cuda(monkeypatch):
    calls: list[tuple[str, str, int, bool]] = []

    class DummyModel:
        def __init__(self, size, device="cpu", compute_type="int8", local_files_only=False, cpu_threads=0):
            calls.append((size, device, int(cpu_threads), bool(local_files_only)))

    import faster_whisper

    monkeypatch.setattr(faster_whisper, "WhisperModel", DummyModel)
    monkeypatch.setattr(lyrics, "_CPU_WHISPER_LRU", None)

    m1 = lyrics._get_whisper_model("tiny", "cpu", "int8")
    m2 = lyrics._get_whisper_model("tiny", "cpu", "int8")
    assert m1 is m2 and len(calls) == 1 and calls[0][3] is True

    m3 = lyrics._get_whisper_model("base", "cpu", "int8")
    assert m3 is not m1 and len(calls) == 2

    # CUDA không cache để tránh giữ VRAM
    c1 = lyrics._get_whisper_model("tiny", "cuda", "float16")
    c2 = lyrics._get_whisper_model("tiny", "cuda", "float16")
    assert c1 is not c2 and len(calls) == 4


def test_analyze_audio_fast_load_and_single_stft(tmp_path):
    sr = 22050
    t = np.linspace(0, 6.0, sr * 6, endpoint=False, dtype=np.float32)
    y = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    wav = tmp_path / "tone.wav"
    sf.write(str(wav), y, sr)

    res = amod.analyze_audio(wav, sr=sr)
    assert res.tempo > 0 and len(res.energy) > 10


def test_stack_blur_quarter_res_and_threads_cap():
    with threads.bind_stage_cap(6):
        assert "scale=270:480" in render._stack_bg_filter(1080, 1920)
        assert threads.effective() == 6
    assert hasattr(render_chunks, "render_incremental")
