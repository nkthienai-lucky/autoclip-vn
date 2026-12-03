"""Render lũy tiến theo khối: kế hoạch khối, khoá nội dung, chỉ encode khối đổi, mối nối khớp khung."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from autoclip_vn import aspects, media
from autoclip_vn import render_chunks as RC
from autoclip_vn.models import Brand, Clip, Crop, EditPlan, HookCard, LyricLine, Segment, Window
from autoclip_vn.store import Store
from autoclip_vn.subtitles import build_ass

X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-profile:v", "high"]


def _plan(windows=((10.0, 22.0), (40.0, 52.0)), lines=None, hook_end=5.5, caption="", src="/nguon/src.mp4",
          crops=None, **kw) -> EditPlan:
    segs, t = [], 0.0
    for j, (a, b) in enumerate(windows):
        crop = (crops or {}).get(j, Crop(mode="center"))
        segs.append(Segment(id=f"s{j + 1}", window=Window(start=a, end=b, score=1.0), title="Bài hát",
                            subtitle=f"Ca sĩ - từ {a:g}s", start=round(t, 3),
                            clips=[Clip(id=f"s{j + 1}c1", src_in=a, src_out=b, start=round(t, 3), crop=crop)]))
        t += b - a
    if lines is None:
        lines = [LyricLine(text="Câu một", start=6.0, end=8.0), LyricLine(text="Câu hai", start=13.0, end=15.0),
                 LyricLine(text="Câu ba", start=19.0, end=21.0)]
    return EditPlan(source_path=src, segments=segs, hook_card=HookCard(dark="Nghe lại:", highlight="vẫn cuốn",
                                                                      end=hook_end),
                    brand=Brand(name="Kênh"), lines=lines, caption=caption, **kw)


# ---------- thuần ----------
def test_plan_chunks_frame_aligned():
    plan = _plan(windows=((10.0, 21.37), (40.0, 53.11), (60.0, 64.2)), lines=[])
    fps = plan.fps
    chunks = RC.plan_chunks(plan, 10.0)
    for c in chunks:
        assert abs(c.t0 * fps - round(c.t0 * fps)) < 1e-9 and abs(c.t1 * fps - round(c.t1 * fps)) < 1e-9
        assert c.frames == round(c.t1 * fps) - round(c.t0 * fps) > 0
        assert c.t1 - c.t0 <= 10.0 + 1 / fps
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert all(a.t1 == b.t0 for a, b in zip(chunks, chunks[1:]))
    assert sum(c.frames for c in chunks) == round(plan.duration * fps)
    assert chunks[0].t1 == round(5.5 * fps) / fps  # khối đầu kết thúc đúng ở cuối thẻ hook
    starts = {round(c.t0 * fps) for c in chunks}
    assert all(round(s.start * fps) in starts for s in plan.segments)  # đầu mỗi đoạn là ranh giới
    one = RC.plan_chunks(plan, 0)
    assert len(one) == 1 and one[0].frames == round(plan.duration * fps)


def test_span_cuts_partition_frames_without_overlap():
    # Mốc x.5 khung (7.083 + 2.667 = 9.75 s = 292.5 khung): làm tròn kiểu ngân hàng từng làm hai clip giành
    # cùng một khung -> lệch một khung cho cả phần sau của bản một khối, mối nối không khớp.
    bounds = [127.083, 129.75, 134.958, 135.833]
    clips, t = [], 7.083
    for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
        clips.append(Clip(id=f"c{i}", src_in=a, src_out=b, start=round(t, 3), crop=Crop(mode="center")))
        t += b - a
    plan = EditPlan(source_path="/x.mp4", segments=[
        Segment(id="s0", window=Window(start=0.0, end=7.083, score=1), title="T", start=0.0,
                clips=[Clip(id="z", src_in=0.0, src_out=7.083, start=0.0, crop=Crop(mode="center"))]),
        Segment(id="s1", window=Window(start=bounds[0], end=bounds[-1], score=1), title="T", start=7.083,
                clips=clips)])
    n = RC.frame_at(plan.duration, plan.fps)
    cuts = RC.span_cuts(plan, 0, n)
    assert sum(k for _, _, k in cuts) == n and all(skip == 0 for _, skip, _ in cuts)
    for chunk in RC.plan_chunks(plan, 2.0):
        k0 = RC.frame_at(chunk.t0, plan.fps)
        assert sum(k for _, _, k in RC.span_cuts(plan, k0, k0 + chunk.frames)) == chunk.frames


def test_clips_in_span_cuts_and_shifts_keys():
    face = Crop(mode="face", cx=0.3, keys=[(0.0, 0.3), (1.0, 0.7), (3.0, 0.5)])
    segs = [Segment(id="s1", window=Window(start=2.0, end=9.0, score=1), title="T", start=0.0,
                    clips=[Clip(id="a", src_in=2.0, src_out=6.0, start=0.0, crop=face),
                           Clip(id="b", src_in=6.0, src_out=9.0, start=4.0, crop=Crop(mode="center"))])]
    plan = EditPlan(source_path="/x.mp4", segments=segs)
    got = RC.clips_in_span(plan, 1.5, 5.0)
    assert [c.id for c in got] == ["a", "b"]
    a, b = got
    assert (a.src_in, a.src_out, a.start) == (3.5, 6.0, 0.0)
    assert a.crop.keys == [(0.0, 0.7), (1.5, 0.5)]
    assert (b.src_in, b.src_out, b.start) == (6.0, 7.0, 2.5)
    assert RC.clips_in_span(plan, 0.0, 4.0)[0].crop.keys == face.keys  # không cắt: giữ nguyên
    one = RC.clips_in_span(plan, 3.5, 4.0)[0]
    assert one.crop.keys == [(0.0, 0.5)] and one.crop.cx == 0.5
    assert RC.shift_crop_keys([(0.0, 0.2), (2.0, 0.8)], 2.0) == [(0.0, 0.8)]
    assert RC.shift_crop_keys([(0.0, 0.2), (2.0, 0.8)], 0.0) == [(0.0, 0.2), (2.0, 0.8)]


def _keys(plan: EditPlan, ratio="9:16", gfx=None, fp="fp_a", enc="x264", max_s=10.0) -> list[str]:
    a = aspects.get(ratio)
    gfx = gfx or {"frame.png": "f1", "hook_card.png": "h1", "mask.png": "m1"}
    out = []
    for c in RC.plan_chunks(plan, max_s):
        ass = build_ass(plan, a, span=(c.t0, c.t1)).to_string("ass")
        out.append(RC.chunk_key(RC.chunk_inputs(plan, c, a, ass, gfx, fp, enc)))
    return out


def test_chunk_key_covers_every_pixel_input(monkeypatch):
    face = Crop(mode="face", cx=0.4, keys=[(0.0, 0.4), (2.0, 0.6)])
    base = _plan(crops={0: face})
    k = _keys(base)
    assert len(set(k)) == len(k)  # khối khác nội dung -> khoá khác

    def mutated(fn) -> EditPlan:
        p = base.model_copy(deep=True)
        fn(p)
        return EditPlan.model_validate(p.model_dump())

    def set_cx(p):
        p.segments[0].clips[0].crop.cx = 0.45

    def set_keys(p):
        p.segments[0].clips[0].crop.keys = [(0.0, 0.4), (2.5, 0.6)]

    def shift_src(p):
        c = p.segments[0].clips[0]
        c.src_in, c.src_out = c.src_in + 1, c.src_out + 1

    def stack(p):
        p.layout = "stack"

    def box(p):
        p.content_box = (0, 140, 1920, 800)

    for name, fn in (("crop.cx", set_cx), ("crop.keys", set_keys), ("src_in", shift_src), ("layout", stack),
                     ("content_box", box)):
        assert _keys(mutated(fn))[0] != k[0], name
    assert _keys(aspects.plan_for(base, "4:5"), "4:5")[0] != k[0]  # ratio
    ass_edit = mutated(lambda p: setattr(p.lines[0], "text", "Câu một đã sửa"))
    assert _keys(ass_edit)[1] != k[1]  # ass_text
    assert _keys(base, gfx={"frame.png": "f1", "hook_card.png": "h2", "mask.png": "m1"})[0] != k[0]
    assert _keys(base, gfx={"frame.png": "f2", "hook_card.png": "h1", "mask.png": "m1"})[-1] != k[-1]
    assert _keys(base, enc="nvenc")[0] != k[0]
    assert _keys(base, fp="fp_b")[0] != k[0]
    monkeypatch.setattr(RC, "RENDER_VERSION", RC.RENDER_VERSION + 1)
    assert _keys(base)[0] != k[0]


def test_chunk_key_ignores_caption_and_absolute_time():
    base = _plan()
    k = _keys(base)
    assert _keys(_plan(caption="Caption mới #a", hashtags=["#x", "#y"])) == k
    # Chèn một đoạn 3 s ở đầu: mọi thứ phía sau dời 3 s; các khối của đoạn cuối giữ nguyên khoá.
    lines = [l.model_copy(update={"start": l.start + 3, "end": l.end + 3}) for l in base.lines]
    shifted = _plan(windows=((70.0, 73.0), (10.0, 22.0), (40.0, 52.0)), lines=lines)
    ks = _keys(shifted)
    assert k[-2:] == ks[-2:]
    assert RC.encoder_id(["-c:v", "libx264", "-threads", "8", "-crf", "20"]) == \
        RC.encoder_id(["-c:v", "libx264", "-threads", "4", "-crf", "20"])


# ---------- stub encoder: đếm lệnh ffmpeg ----------
class FakeFF:
    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, cmd, *, capture=True):
        if cmd[0] == "ffprobe":
            if "-count_packets" in cmd:
                n = int(Path(cmd[-1]).read_text())
                out = {"streams": [{"nb_read_packets": str(n)}]}
            else:
                out = {"streams": [{"codec_type": "video", "codec_name": "h264", "profile": "High", "width": 1080,
                                    "height": 1920, "pix_fmt": "yuv420p", "r_frame_rate": "30/1"}], "format": {}}
            return subprocess.CompletedProcess(cmd, 0, json.dumps(out), "")
        if "concat" in cmd:
            kind = "concat"
        elif "-vn" in cmd:
            kind = "audio"
        else:
            kind = "chunk"
        self.calls.append(kind)
        body = cmd[cmd.index("-frames:v") + 1] if kind == "chunk" else "x"
        Path(cmd[-1]).write_text(body)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def take(self) -> dict:
        out = {k: self.calls.count(k) for k in ("chunk", "audio", "concat")}
        self.calls.clear()
        return out


@pytest.fixture()
def fake(monkeypatch, tmp_path):
    ff = FakeFF()
    monkeypatch.setattr(media, "run", ff)
    monkeypatch.setattr(RC, "video_encoder_args", lambda: list(X264))
    store = Store(tmp_path / "store")
    gdir = tmp_path / "gfx"

    def render(plan: EditPlan) -> RC.RenderReport:
        return RC.render_incremental(plan, 1920, 1080, tmp_path / "out" / "video.mp4", store=store,
                                     source_fp="fp_test", gfx_dir=gdir)

    ff.render = render
    ff.gdir = gdir
    return ff


def test_caption_only_edit_encodes_nothing(fake):
    rep = fake.render(_plan())
    assert fake.take() == {"chunk": 4, "audio": 1, "concat": 1} and not any(c["cached"] for c in rep.chunks)
    rep = fake.render(_plan(caption="Mới", hashtags=["#moi"]))
    assert fake.take() == {"chunk": 0, "audio": 0, "concat": 1}
    assert all(c["cached"] for c in rep.chunks) and rep.audio_cached


def test_lyric_edit_encodes_only_overlapping_chunks(fake):
    base = _plan()
    fake.render(base)
    fake.take()
    edited = base.model_copy(deep=True)
    edited.lines[1].text = "Câu hai đã sửa"  # 13–15 s: chỉ nằm trong khối [12, 18)
    rep = fake.render(edited)
    assert fake.take() == {"chunk": 1, "audio": 0, "concat": 1}
    assert [c["index"] for c in rep.chunks if not c["cached"]] == [2]


def test_hook_edit_encodes_only_head_chunk(fake):
    from autoclip_vn.overlay import hook_card

    base = _plan()
    fake.render(base)
    fake.take()
    edited = base.model_copy(deep=True)
    edited.hook_card.highlight = "đoạn này nổi da gà"
    hook_card(edited.hook_card, edited.brand, fake.gdir / "hook_card.png")  # bước 2_do_hoa_sub vẽ lại thẻ
    rep = fake.render(edited)
    assert fake.take() == {"chunk": 1, "audio": 0, "concat": 1}
    assert [c["index"] for c in rep.chunks if not c["cached"]] == [0]


def test_trim_segment_reuses_later_chunks(fake):
    base = _plan()
    rep0 = fake.render(base)
    fake.take()
    lines = [l if l.end <= 10 else l.model_copy(update={"start": l.start - 2, "end": l.end - 2})
             for l in base.lines if not 10 < l.start < 12]
    trimmed = _plan(windows=((10.0, 20.0), (40.0, 52.0)), lines=lines)  # đoạn 1 ngắn đi 2 s
    rep = fake.render(trimmed)
    assert fake.take() == {"chunk": 1, "audio": 1, "concat": 1}
    later = {c["key"] for c in rep0.chunks[-2:]}
    assert later <= {c["key"] for c in rep.chunks if c["cached"]}  # đoạn 2 lệch vị trí vẫn trúng cache
    assert [c["index"] for c in rep.chunks if not c["cached"]] == [1]


def test_undo_edit_hits_cache(fake):
    base = _plan()
    fake.render(base)
    edited = base.model_copy(deep=True)
    edited.lines[2].text = "Khác"
    fake.render(edited)
    fake.take()
    rep = fake.render(base)  # hoàn tác
    assert fake.take() == {"chunk": 0, "audio": 0, "concat": 1} and all(c["cached"] for c in rep.chunks)


def test_short_chunk_output_is_not_cached(fake, monkeypatch):
    real = fake.__call__

    def short(cmd, *, capture=True):
        res = real(cmd, capture=capture)
        if cmd[0] == "ffmpeg" and "-frames:v" in cmd:
            Path(cmd[-1]).write_text("3")  # encoder "thành công" nhưng thiếu khung
        return res

    monkeypatch.setattr(media, "run", short)
    with pytest.raises(RC.ChunkVerifyError):
        fake.render(_plan())
    assert not list((fake.gdir.parent / "store").rglob("manifest.json"))


def test_unverifiable_chunk_fails_closed(fake, monkeypatch):
    monkeypatch.setattr(RC, "_packets", lambda p: None)  # ffprobe lỗi: không xác minh được số khung
    with pytest.raises(RC.ChunkVerifyError):
        fake.render(_plan())
    assert not list((fake.gdir.parent / "store").rglob("manifest.json"))


def test_nvenc_failure_reencodes_all_chunks_with_x264(fake, monkeypatch):
    nv = ["-c:v", "h264_nvenc", "-preset", "p5"]
    monkeypatch.setattr(RC, "video_encoder_args", lambda: list(nv))
    real = fake.__call__
    seen = {"n": 0}

    def flaky(cmd, *, capture=True):
        if cmd[0] == "ffmpeg" and "h264_nvenc" in cmd:
            seen["n"] += 1
            if seen["n"] == 3:
                raise media.FFmpegError("nvenc hết phiên")
        return real(cmd, capture=capture)

    monkeypatch.setattr(media, "run", flaky)
    monkeypatch.setattr(RC, "x264_args", lambda: list(X264))
    rep = fake.render(_plan())
    assert rep.encoder == RC.encoder_id(X264)
    manifests = {m.parent.name: json.loads(m.read_text())
                 for m in (fake.gdir.parent / "store").rglob("vchunk/*/manifest.json")}
    used = [manifests[c["key"]] for c in rep.chunks]
    assert len(used) == 4 and all("libx264" in m["inputs"]["encoder"] for m in used)  # không trộn encoder
    # Khối NVENC đã commit trước khi lỗi vẫn còn nguyên (không xoá ngoài khoá Store); khoá khác nên không lẫn.
    assert sum("h264_nvenc" in m["inputs"]["encoder"] for m in manifests.values()) == 2


def test_nvenc_non_encoder_error_does_not_fall_back(fake, monkeypatch):
    monkeypatch.setattr(RC, "video_encoder_args", lambda: ["-c:v", "h264_nvenc"])
    monkeypatch.setattr(RC, "_packets", lambda p: None)
    calls = []
    monkeypatch.setattr(RC, "x264_args", lambda: calls.append(1) or list(X264))
    with pytest.raises(RC.ChunkVerifyError):
        fake.render(_plan())
    assert calls == []


def test_chunk_key_covers_environment(monkeypatch, tmp_path):
    from autoclip_vn import config

    fonts = tmp_path / "fonts"
    fonts.mkdir()
    (fonts / "A.ttf").write_bytes(b"x")
    monkeypatch.setattr(config, "FONTS_DIR", fonts)
    code = [tmp_path / n for n in ("render.py", "subtitles.py", "render_chunks.py", "aspects.py")]
    for f in code:
        f.write_text("# v1")
    monkeypatch.setattr(RC, "CODE_FILES", tuple(code))
    monkeypatch.setattr(RC, "_ffmpeg_version", lambda: "ffmpeg version 8.0.1")
    base = _keys(_plan())[0]
    (fonts / "A.ttf").write_bytes(b"xy")  # font đổi kích thước
    k_font = _keys(_plan())[0]
    assert k_font != base
    (fonts / "B.ttf").write_bytes(b"z")  # thêm font
    k_font2 = _keys(_plan())[0]
    assert k_font2 != k_font
    monkeypatch.setattr(RC, "_ffmpeg_version", lambda: "ffmpeg version 8.1")
    k_ff = _keys(_plan())[0]
    assert k_ff != k_font2
    prev = k_ff
    for f in code:
        f.write_text(f.read_text() + "\n# sửa")
        k = _keys(_plan())[0]
        assert k != prev, f.name
        prev = k


def test_store_for_missing_source_is_clear_error(tmp_path):
    from autoclip_vn.editing import EditError

    with pytest.raises(EditError, match="Nguồn đã bị dọn"):
        RC.store_for(_plan(src=str(tmp_path / "work" / "id" / "source.mp4")))
    src = tmp_path / "work" / "id" / "source.mp4"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"abc")
    store, fp = RC.store_for(_plan(src=str(src)))
    assert store.root == tmp_path / "work" / ".store" and fp.startswith("fp_")


def test_ass_span_shifts_and_keeps_fade_continuous():
    plan = _plan(lines=[LyricLine(text="Dài qua mối nối", start=10.0, end=14.0)])
    subs = build_ass(plan, span=(12.0, 18.0))
    lyric = [e for e in subs.events if e.style == "Lyric"]
    assert len(lyric) == 1
    ev = lyric[0]
    assert ev.start <= 20 and 1980 <= ev.end <= 2000  # dời về gốc khối, mốc ở giữa hai khung
    assert r"\fad(" not in ev.text and r"\fade(0,0,255," in ev.text  # đã rõ hẳn ở đầu khối: không fade-in lại
    head = [e for e in build_ass(plan, span=(5.5, 12.0)).events if e.style == "Lyric"][0]
    assert re.search(r"\\fade\(255,0,255,0,1\d\d,", head.text)  # vẫn fade-in, không fade-out ở cuối khối


# ---------- ffmpeg thật ----------
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="cần ffmpeg")


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    if shutil.which("ffmpeg") is None:
        pytest.skip("cần ffmpeg")
    base = tmp_path_factory.mktemp("rc")
    src = base / "src.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=20",
                    "-f", "lavfi", "-i", "sine=f=440:d=20:sample_rate=48000", "-c:v", "libx264", "-pix_fmt",
                    "yuv420p", "-c:a", "aac", "-shortest", str(src)], check=True)
    face = Crop(mode="face", cx=0.3, keys=[(0.0, 0.3), (1.0, 0.7)])
    s1 = Segment(id="s1", window=Window(start=2.0, end=8.0, score=1), title="Bài test", subtitle="INTRO", start=0.0,
                 clips=[Clip(id="a", src_in=2.0, src_out=5.0, start=0.0, crop=face),
                        Clip(id="b", src_in=5.0, src_out=8.0, start=3.0, crop=Crop(mode="center"))])
    s2 = Segment(id="s2", window=Window(start=10.0, end=16.0, score=1), title="Bài test", subtitle="OUTRO",
                 start=6.0, clips=[Clip(id="c", src_in=10.0, src_out=16.0, start=6.0, crop=Crop(mode="center"))])
    plan = EditPlan(source_path=str(src), segments=[s1, s2], hook_card=HookCard(dark="Nghe:", highlight="cuốn",
                                                                                 end=2.5),
                    brand=Brand(name="Kênh"),
                    lines=[LyricLine(text="Ngày ấy vẫn nhớ", start=2.6, end=5.0),
                           LyricLine(text="Câu hát qua mối nối", start=7.5, end=11.2)])
    store = Store(base / "store")
    mp = pytest.MonkeyPatch()
    mp.setattr(RC, "video_encoder_args", lambda: list(X264))
    try:
        one = RC.render_incremental(plan, 1280, 720, base / "one.mp4", store=store, source_fp="fp_r",
                                    gfx_dir=base / "gfx", max_s=0)
        many = RC.render_incremental(plan, 1280, 720, base / "many.mp4", store=store, source_fp="fp_r",
                                     gfx_dir=base / "gfx", max_s=4)
    finally:
        mp.undo()
    return plan, one, many


def _frames(p: Path) -> int:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                          "stream=nb_read_frames", "-of", "csv=p=0", str(p)], capture_output=True, text=True)
    return int(out.stdout.strip().strip(","))


def _durations(p: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "json",
                          str(p)], capture_output=True, text=True)
    return {s["codec_type"]: float(s["duration"]) for s in json.loads(out.stdout)["streams"]}


def _psnr(a: Path, b: Path) -> list[float]:
    proc = subprocess.run(["ffmpeg", "-v", "error", "-i", str(a), "-i", str(b), "-lavfi", "psnr=stats_file=-",
                           "-f", "null", "-"], capture_output=True, text=True)
    vals = re.findall(r"psnr_avg:(\S+)", proc.stdout)
    return [99.0 if v == "inf" else float(v) for v in vals]


@needs_ffmpeg
def test_chunk_seams_frame_exact(real):
    plan, one, many = real
    fps = plan.fps
    n = round(plan.duration * fps)
    assert len(many.chunks) > 2
    assert _frames(many.video) == n
    pts = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts",
                          "-of", "csv=p=0", str(many.video)], capture_output=True, text=True).stdout
    pts = [int(x.strip(",")) for x in pts.split()]
    assert len(pts) == n and all(b > a for a, b in zip(pts, pts[1:]))
    err = subprocess.run(["ffmpeg", "-v", "error", "-i", str(many.video), "-f", "null", "-"],
                         capture_output=True, text=True)
    assert err.returncode == 0 and not err.stderr.strip()
    ps = _psnr(one.video, many.video)
    assert len(ps) == n
    seams = [round(c.t0 * fps) for c in RC.plan_chunks(plan, 4)][1:]
    for k in seams:
        for j in (k - 1, k, k + 1):
            assert ps[j] >= 35.0, (j, ps[j])


@needs_ffmpeg
def test_audio_video_duration_within_one_frame(real):
    plan, one, many = real
    for rep in (one, many):
        d = _durations(rep.video)
        assert abs(d["video"] - d["audio"]) <= 1 / plan.fps + 0.001, d
        assert abs(d["video"] - plan.duration) <= 1 / plan.fps


@needs_ffmpeg
def test_single_chunk_fallback_equivalent(real):
    plan, one, many = real
    assert len(one.chunks) == 1
    assert _frames(one.video) == _frames(many.video) == round(plan.duration * plan.fps)
    info_a, info_b = media.video_info(one.video), media.video_info(many.video)
    assert (info_a["width"], info_a["height"]) == (info_b["width"], info_b["height"]) == (1080, 1920)


def test_rerender_replan_goes_through_store(tmp_path, monkeypatch):
    """Kéo đoạn ra rồi kéo lại điểm vào/ra cũ: cắt cảnh/mặt lấy từ Store, không tính lại."""
    import autoclip_vn.pipeline as P

    plan = _plan(src=str(tmp_path / "src.mp4"))
    (tmp_path / "plan.json").write_text(plan.model_dump_json(), encoding="utf-8")
    calls: list[float] = []

    def fake_plan_clips(v, w, box=None, offset=0.0, prefix="c"):
        calls.append(w.end)
        return [Clip(id=f"{prefix}1", src_in=w.start, src_out=w.end, start=offset, crop=Crop(mode="center"))], []

    monkeypatch.setattr(media, "video_info", lambda p: {"width": 1920, "height": 1080, "duration": 100.0,
                                                        "fps": 30, "has_audio": True})
    monkeypatch.setattr(P, "plan_clips", fake_plan_clips)
    monkeypatch.setattr(P, "_regen_words", lambda v, o, j, w: [])
    monkeypatch.setattr(RC, "store_for", lambda p: (Store(tmp_path / ".store"), "fp_t"))
    monkeypatch.setattr(RC, "render_incremental", lambda plan, sw, sh, out, **k: (
        out.write_bytes(b"v"), RC.RenderReport(video=out))[1])
    monkeypatch.setattr(P, "extract_cover", lambda *a, **k: None)
    monkeypatch.setattr(P.qa, "check", lambda *a, **k: {"ok": True})
    for end in (20.0, 22.0, 20.0, 22.0):
        P.rerender(tmp_path, {"segments": [{"id": "s1", "start": 10.0, "end": end}]})
    assert calls == [20.0, 22.0]  # (10, 22) là cửa sổ gốc nhưng chưa từng qua Store: tính một lần


def test_dragging_segment_end_keeps_leading_chunk_keys():
    """Kéo điểm ra của đoạn 2 dài thêm 5s: các khối đầu neo theo đầu đoạn nên giữ nguyên khoá cache."""
    base = _plan(windows=((10.0, 18.0), (30.0, 46.0)), hook_end=5.5,
                 lines=[LyricLine(text="Một", start=9.0, end=11.0)])
    extended = _plan(windows=((10.0, 18.0), (30.0, 51.0)), hook_end=5.5,
                     lines=[LyricLine(text="Một", start=9.0, end=11.0)])
    kb, ke = _keys(base), _keys(extended)
    # Đoạn 1 (0..8s): [0, 5.5), [5.5, 8); Đoạn 2 (8..24s vs 8..29s): khối đầu [8, 18) giữ nguyên ranh giới và khoá
    assert len(kb) == 4 and len(ke) == 5
    assert kb[:3] == ke[:3]


@needs_ffmpeg
def test_libass_path_with_quotes_and_colons(tmp_path):
    """render._q xử lý được đường dẫn có dấu nháy đơn, hai chấm, khoảng trắng và tiếng Việt."""
    from autoclip_vn import render
    from autoclip_vn.config import FONTS_DIR

    d = tmp_path / "don't:break [việt],1"
    d.mkdir()
    ass = d / "sub's:1.ass"
    sub = _plan(windows=((0.0, 1.0),), hook_end=0.0, lines=[LyricLine(text="Thử nháy đơn", start=0.0, end=1.0)])
    from autoclip_vn.subtitles import write_ass

    write_ass(sub, ass)
    res = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=black:s=160x120:r=1:d=1",
         "-vf", f"ass={render._q(ass)}:fontsdir={render._q(FONTS_DIR)}", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr


@needs_ffmpeg
def test_chorus_job_populates_chunk_store_for_first_rerender(tmp_path, monkeypatch):
    """Job chorus gốc render qua render_incremental nên lần sửa đầu tiên (đổi caption) encode 0 khối."""
    import autoclip_vn.pipeline as P
    from autoclip_vn import engine, settings
    from autoclip_vn.concepts import chorus
    from autoclip_vn.models import AudioAnalysis, MediaIndex, SourceInfo
    from autoclip_vn.sched import LeaseClient
    from autoclip_vn.studio import db
    from tests.engine_stubs import budget

    data = tmp_path / "data"
    monkeypatch.setattr(settings, "DATA", data)
    monkeypatch.setattr(settings, "SETTINGS_FILE", data / "settings.json")
    monkeypatch.setattr(db, "_conn", None)
    monkeypatch.setattr(engine, "LeaseClient", lambda p: LeaseClient(p, budget()))
    monkeypatch.setattr(RC, "video_encoder_args", lambda: list(X264))

    work_dir = tmp_path / "work"
    sdir = work_dir / "src1"
    sdir.mkdir(parents=True)
    src = sdir / "source.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=12",
                    "-f", "lavfi", "-i", "sine=f=440:d=12:sample_rate=48000", "-c:v", "libx264",
                    "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src)], check=True)
    info = SourceInfo(id="src1", title="Test", uploader="Up", video_path=str(src), duration=12.0,
                      width=640, height=360, fps=30.0, fp=RC.source_fingerprint(src))
    from autoclip_vn import ingest as ingest_mod, llm
    from autoclip_vn.analysis import lyrics as lyrics_mod

    monkeypatch.setattr(ingest_mod, "ingest", lambda source, root, report=None: (info, sdir))
    monkeypatch.setattr(engine, "_compute_index", lambda i, w: MediaIndex(
        version=2, source=i, audio=AudioAnalysis(tempo=120.0, beats=[], downbeats=[], grid_step=0.5,
                                                 energy=[0.0] * 24, repetition=[0.0] * 24)))
    monkeypatch.setattr(chorus, "select_window", lambda *a, **k: Window(start=0.0, end=8.0, score=1.0))
    monkeypatch.setattr(P, "plan_clips", lambda v, w, box=None, offset=0.0, prefix="c", single_pass=False: (
        [Clip(id=f"{prefix}1", src_in=w.start, src_out=w.end, start=offset, crop=Crop(mode="center"))], []))
    monkeypatch.setattr(lyrics_mod, "transcribe_words_ex", lambda *a, **k: ([], "cpu"))
    monkeypatch.setattr(chorus, "write_copy", lambda cfg, t, u, s: llm.fallback_copy(t, u, [x["label"] for x in s]))

    res = engine.run_job("chorus", str(src), {"work_dir": str(work_dir), "out_dir": str(tmp_path / "out"),
                                               "duration": 10.0, "segments": 1, "lyrics": False})
    re_res = P.rerender(Path(res["out_dir"]), {"caption": "Caption sửa lần đầu"})
    assert re_res["chunks"]["encoded"] == 0
    assert re_res["chunks"]["audio_cached"] is True
