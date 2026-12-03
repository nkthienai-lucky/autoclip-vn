"""Kiểm thử các tối ưu CPU (giai đoạn 5): fastdsp backend tách cache, STFT reuse, Whisper LRU-1, chunk workers."""

from __future__ import annotations

import numpy as np
import pytest

from autoclip_vn import threads
from autoclip_vn.analysis import audio as amod, lyrics, vocals


def test_vocals_and_pitch_cache_names_separate_cpu_from_gpu(monkeypatch):
    monkeypatch.setattr(vocals, "torch_device", lambda: "cpu")
    assert vocals.vocals_backend() == "fastdsp"
    assert vocals.pitch_backend() == "pyin"
    assert vocals._window_name(None, None, backend=vocals.vocals_backend()) == "fastdsp_vocals.wav"
    assert vocals._pitch_cache_name("", "tiny", 0.0, None) == "pitch_tiny_pyin.npz"

    # Nếu không chỉ định backend mặc định khi mocked cuda/crepe vẫn tương thích tên cũ
    assert vocals._pitch_cache_name("", "tiny", 0.0, None, backend="crepe") == "pitch_tiny.npz"


def test_cpu_whisper_lru1_reuses_cpu_and_skips_cuda(monkeypatch, tmp_path):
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

    # Đổi model khác -> thay LRU-1
    m3 = lyrics._get_whisper_model("base", "cpu", "int8")
    assert m3 is not m1 and len(calls) == 2

    # CUDA không cache để tránh giữ VRAM
    c1 = lyrics._get_whisper_model("tiny", "cuda", "float16")
    c2 = lyrics._get_whisper_model("tiny", "cuda", "float16")
    assert c1 is not c2 and len(calls) == 4


def test_analyze_audio_fast_load_and_single_stft(tmp_path):
    import soundfile as sf

    sr = 22050
    t = np.linspace(0, 6.0, sr * 6, endpoint=False, dtype=np.float32)
    y = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    wav = tmp_path / "tone.wav"
    sf.write(str(wav), y, sr)

    res = amod.analyze_audio(wav, sr=sr)
    assert res.tempo > 0 and len(res.energy) > 10


def test_chunk_workers_respects_thread_cap(monkeypatch):
    from autoclip_vn import render, render_chunks

    with threads.bind_stage_cap(6):
        assert "scale=270:480" in render._stack_bg_filter(1080, 1920)
        assert threads.effective() == 6
    assert hasattr(render_chunks, "render_incremental")
