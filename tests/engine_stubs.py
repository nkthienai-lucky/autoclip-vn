"""Hàm giả cho các bước nặng (không dùng media thật). Đếm số lần gọi bằng file (dùng được giữa nhiều tiến trình)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from autoclip_vn import engine, llm, trace
from autoclip_vn.models import AudioAnalysis, Clip, Crop, MediaIndex, SourceInfo, Window, Word
from autoclip_vn.res import Budget

QA = {"ok": True, "duration": 50.0, "integrated_lufs": -14.0, "width": 1080, "height": 1920, "issues": []}


def budget(**kw):
    base = dict(gpu_mb=3000, cpu_threads=8, ram_mb=100000, net=4, nvenc=3, gpu_total_mb=3000)
    base.update(kw)
    return lambda: Budget(**base)


def bump(cdir: Path, name: str) -> None:
    with open(Path(cdir) / name, "a") as f:
        f.write("x\n")


def count(cdir: Path, name: str) -> int:
    p = Path(cdir) / name
    return len(p.read_text().split()) if p.exists() else 0


def install(mp, cdir: Path, *, vocals_hang: bool = False, llm_song: str | None = None, delay: float = 0.0,
            whisper_empty_on_cpu: bool = False) -> None:
    """mp: pytest.MonkeyPatch. cdir: thư mục đếm + nơi đặt file nguồn giả."""
    from autoclip_vn import audiomix, highnote, ingest as ingest_mod, pipeline
    from autoclip_vn.analysis import lyrics as lyrics_mod
    from autoclip_vn.concepts import chorus, compare, notcao, toppeaks
    from autoclip_vn import media

    def fake_finalize(video, out, **kw):
        Path(out).write_bytes(b"video")
        mix = kw.get("mix")
        mus = None
        voc = None
        if mix is not None:
            if mix.music is not None:
                from autoclip_vn import musiclib

                mus = musiclib.manifest_entry(mix.music.track, 30.0, mix.music.looped)
            if mix.voice_wav is not None:
                voc = {"seconds": 1.5, "at": mix.voice_at}
        return audiomix.FinalReport(lufs=-14.0, true_peak=-1.5, passes=2, music=mus, voice=voc)

    mp.setattr(audiomix, "finalize", fake_finalize)

    cdir = Path(cdir)
    cdir.mkdir(parents=True, exist_ok=True)
    work_default = cdir / "work"

    def fake_ingest(source, work_root, report=None):
        sid = "vid" if source == "fake.mp4" else "vid_" + "".join(c if c.isalnum() else "_" for c in str(source))[:40]
        work = Path(work_root) / sid
        work.mkdir(parents=True, exist_ok=True)
        video = work / "source.mp4"
        if not video.exists():
            time.sleep(delay)
            video.write_bytes(b"fake video bytes")
            if report is not None:
                report["fetched"] = True
            bump(cdir, "ingest")
        return SourceInfo(id=sid, title="Artist - Song", uploader="Up", video_path=str(video), duration=200.0,
                          width=1920, height=1080, fps=30.0, fp=f"fp_{sid}"), work

    mp.setattr(ingest_mod, "ingest", fake_ingest)

    def fake_index(info, work):
        tr = trace.current()
        bump(cdir, "audio_analysis")
        with tr.stage("2_phan_tich_nhac"):
            time.sleep(0.3 + delay)
        with tr.stage("3_bo_vien_den"):
            pass
        with tr.stage("4_lap_chi_muc_loi"):
            info.content_box = (0, 0, info.width, info.height)
        return MediaIndex(version=2, source=info, audio=AudioAnalysis(
            tempo=120.0, beats=[], downbeats=[], grid_step=0.5, energy=[0.0] * 400, repetition=[0.0] * 400))

    mp.setattr(engine, "_compute_index", fake_index)

    def fake_plan_clips(video, window, box=None, offset=0.0, prefix="c", single_pass=False):
        bump(cdir, "shots_faces")
        bump(cdir, "single_pass" if single_pass else "legacy_pass")
        return ([Clip(id=f"{prefix}1", src_in=window.start, src_out=window.end, start=round(offset, 3),
                      crop=Crop(mode="face", cx=0.5))], [{"shot": [window.start, window.end]}])

    mp.setattr(pipeline, "plan_clips", fake_plan_clips)

    def fake_whisper(wav, local_model=None):
        from autoclip_vn import config

        bump(cdir, "lyrics")
        dev = config.torch_device()
        if whisper_empty_on_cpu and dev == "cpu":
            return [], dev
        return [Word(w=f"w{i}", start=i * 0.5, end=i * 0.5 + 0.4) for i in range(8)], dev

    mp.setattr(lyrics_mod, "transcribe_words_ex", fake_whisper)
    mp.setattr(media, "extract_wav", lambda src, dst, sr=22050, start=None, duration=None: Path(dst).write_bytes(b"w") or dst)

    # --- chorus ---
    mp.setattr(chorus, "select_windows", lambda *a, **k: [Window(start=30.0, end=55.0, score=1.0),
                                                           Window(start=120.0, end=145.0, score=1.0)])
    mp.setattr(chorus, "select_window", lambda *a, **k: Window(start=30.0, end=80.0, score=1.0))

    def fake_copy(cfg, title, uploader, segs):
        bump(cdir, "copy")
        return llm.fallback_copy(title, uploader, [s["label"] for s in segs])

    mp.setattr(chorus, "write_copy", fake_copy)
    mp.setattr(chorus, "hook_card", lambda card, brand, p: (Path(p).write_bytes(b"p") or Path(p), 100))
    mp.setattr(chorus, "frame_overlay", lambda brand, p: Path(p).write_bytes(b"p") or Path(p))
    mp.setattr(chorus, "stack_mask", lambda p: Path(p).write_bytes(b"p") or Path(p))
    mp.setattr(chorus, "write_ass", lambda plan, p, *a, **kw: Path(p).write_text("ass") or Path(p))

    def fake_render(plan, w, h, ass, out, gfx=None):
        bump(cdir, "render")
        Path(out).write_bytes(b"video")
        return Path(out)

    mp.setattr(chorus, "render", fake_render)
    mp.setattr(chorus, "extract_cover", lambda *a, **k: None)
    mp.setattr(chorus.qa, "check", lambda *a, **k: dict(QA))

    # --- notcao ---
    def fake_separate(video, work, start=None, duration=None):
        bump(cdir, "vocals")
        out = Path(work) / ("vocals.wav" if start is None else f"vocals_{start:.2f}_{duration:.2f}.wav")
        if vocals_hang:
            (cdir / "in_vocals").write_text("1")
            time.sleep(120)
        out.write_bytes(b"vocals")
        return out

    mp.setattr(notcao, "separate_vocals", fake_separate)
    mp.setattr(notcao, "extract_wav", lambda src, dst, sr=22050, start=None, duration=None: Path(dst).write_bytes(b"w") or dst)

    def fake_pitch(vocals, model="tiny", start=0.0, duration=None):
        bump(cdir, f"pitch_{model}")
        n = int((duration or 200.0) * 100)
        t = start + np.arange(n) * 0.01
        return t, np.full(n, 440.0), np.ones(n)

    mp.setattr(notcao, "compute_pitch", fake_pitch)

    def fake_panel(d, out, fps=30):
        bump(cdir, "panel")
        Path(out).write_bytes(b"panel")
        return Path(out)

    mp.setattr(notcao, "render_panel", fake_panel)
    real_copy = highnote._copy

    def fake_hn_copy(title, uploader, facts):
        c = real_copy(title, uploader, facts)
        if llm_song:
            c = {**c, "song": llm_song}
        return c

    mp.setattr(notcao, "_copy", fake_hn_copy)
    mp.setattr(notcao, "top_overlay", lambda brand, p, aspect=None: Path(p).write_bytes(b"p") or Path(p))

    def fake_encode(build_cmd, out):
        bump(cdir, "render_nc")
        Path(out).write_bytes(b"video")

    import autoclip_vn.config as config

    mp.setattr(config, "run_with_encoder_fallback", fake_encode)
    mp.setattr(notcao, "extract_cover", lambda *a, **k: None)
    mp.setattr(notcao.qa, "check", lambda *a, **k: dict(QA))

    # --- compare ---
    def fake_render_compare(a, b, out, labels, fps=30):
        bump(cdir, "panel_compare")
        Path(out).write_bytes(b"panel")
        return Path(out)

    mp.setattr(compare, "render_compare", fake_render_compare)
    mp.setattr(compare, "extract_cover", lambda *a, **k: None)
    mp.setattr(compare.qa, "check", lambda *a, **k: dict(QA))

    # --- toppeaks ---
    def fake_concat(cmd):
        bump(cdir, "concat")
        Path(cmd[-1]).write_bytes(b"video")

    mp.setattr(toppeaks, "_ffmpeg", fake_concat)
    mp.setattr(toppeaks, "_probe", lambda p: {"video": {"codec_name": "h264"}, "audio": {"codec_name": "aac"}})
    mp.setattr(toppeaks, "extract_cover", lambda *a, **k: None)
    mp.setattr(toppeaks.qa, "check", lambda *a, **k: dict(QA))
