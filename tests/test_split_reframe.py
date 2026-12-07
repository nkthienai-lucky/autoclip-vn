"""Tests cho Track 3: Shot-cut helper, split-screen 2 diễn giả (plan_crop, render, render_chunks)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from autoclip_vn import aspects, render
from autoclip_vn import render_chunks as RC
from autoclip_vn.analysis.faces import FACE_VERSION, plan_crop
from autoclip_vn.analysis.shots import detect_shots, split_into_shots
from autoclip_vn.models import Clip, Crop, EditPlan, Segment, Window


def _make_plan(crop: Crop, *, width: int = 1080, height: int = 1920, layout: str = "fill",
               style: str = "classic", brand_kit_fp: str = "", src: str = "/tmp/src.mp4",
               dur: float = 2.0) -> EditPlan:
    seg = Segment(
        id="s1",
        window=Window(start=0.0, end=dur, score=1.0),
        title="Test",
        start=0.0,
        clips=[Clip(id="c1", src_in=0.0, src_out=dur, start=0.0, crop=crop)],
    )
    return EditPlan(
        source_path=src,
        width=width,
        height=height,
        layout=layout,
        style=style,
        brand_kit_fp=brand_kit_fp,
        segments=[seg],
    )


def test_face_version_bumped():
    assert FACE_VERSION == 2


def test_plan_crop_multi_layouts():
    duo = [(t * 0.33, [(0.22, 0.02, 0.06), (0.78, 0.018, 0.06)]) for t in range(6)]

    # Mặc định "stack" giữ nguyên "multi" để tương thích ngược.
    m = plan_crop(duo, 16 / 9, 0.32)
    assert m.mode == "multi" and m.cx == pytest.approx(0.5, abs=0.02)

    # "split" và "auto" trên khung dọc (crop_frac <= 0.65) trả về split 2 diễn giả.
    for mode in ("split", "auto"):
        s = plan_crop(duo, 16 / 9, 0.32, multi_layout=mode)
        assert s.mode == "split"
        assert s.cx == pytest.approx(0.22)
        assert s.cx2 == pytest.approx(0.78)

    # "follow" bám mặt nổi bật qua _smooth_track.
    shifting = [
        (0.0, [(0.22, 0.03, 0.06), (0.78, 0.015, 0.06)]),
        (0.3, [(0.22, 0.03, 0.06), (0.78, 0.015, 0.06)]),
        (0.6, [(0.22, 0.03, 0.06), (0.78, 0.015, 0.06)]),
        (0.9, [(0.22, 0.015, 0.06), (0.78, 0.03, 0.06)]),
        (1.2, [(0.22, 0.015, 0.06), (0.78, 0.03, 0.06)]),
        (1.5, [(0.22, 0.015, 0.06), (0.78, 0.03, 0.06)]),
    ]
    f = plan_crop(shifting, 16 / 9, 0.32, multi_layout="follow")
    assert f.mode == "face"
    assert len(f.keys) >= 2 and f.keys[0][1] < f.keys[-1][1]


def test_plan_crop_split_fallbacks_to_multi():
    wide_duo = [(t * 0.33, [(0.15, 0.02, 0.06), (0.85, 0.018, 0.06)]) for t in range(6)]
    # Khung ngang (crop_frac > 0.65) dù 2 mặt vẫn tách xa -> fallback multi.
    assert plan_crop(wide_duo, 16 / 9, 0.70, multi_layout="split").mode == "multi"

    # >= 3 mặt dàn đều không tách 2 bên rõ -> fallback multi.
    trio = [(t * 0.33, [(0.2, 0.02, 0.06), (0.5, 0.02, 0.06), (0.8, 0.02, 0.06)]) for t in range(6)]
    assert plan_crop(trio, 16 / 9, 0.32, multi_layout="split").mode == "multi"

    # Hai mặt quá gần nhau (cx_right - cx_left < 0.22) -> fallback multi.
    close = [(t * 0.33, [(0.42, 0.02, 0.06), (0.56, 0.02, 0.06)]) for t in range(6)]
    assert plan_crop(close, 16 / 9, 0.10, multi_layout="split").mode == "multi"

    # < 50% frame multi tách 2 bên rõ -> fallback multi.
    mixed = [
        (0.0, [(0.2, 0.02, 0.06), (0.8, 0.02, 0.06)]),
        (0.3, [(0.2, 0.02, 0.06), (0.5, 0.02, 0.06), (0.8, 0.02, 0.06)]),
        (0.6, [(0.2, 0.02, 0.06), (0.5, 0.02, 0.06), (0.8, 0.02, 0.06)]),
        (0.9, [(0.2, 0.02, 0.06), (0.5, 0.02, 0.06), (0.8, 0.02, 0.06)]),
    ]
    assert plan_crop(mixed, 16 / 9, 0.32, multi_layout="split").mode == "multi"


def test_split_filter_strings_and_style_eq():
    split_crop = Crop(mode="split", cx=0.25, cx2=0.75)

    # 9:16 fill -> vstack, không cần pad vì 2 * 960 == 1920.
    p916 = _make_plan(split_crop, width=1080, height=1920, layout="fill", style="hormozi")
    cmd_full = render.build_command(p916, 1920, 1080, None, Path("/tmp/o.mp4"), with_audio=False,
                                    venc=["-c:v", "libx264"])
    fc_full = cmd_full[cmd_full.index("-filter_complex") + 1]
    assert "vstack=inputs=2" in fc_full
    assert "scale=1080:960" in fc_full
    assert "pad=1080:1920" not in fc_full
    assert "eq=contrast=1.05:saturation=1.12" in fc_full

    cmd_span = render.build_command(p916, 1920, 1080, None, Path("/tmp/o.ts"),
                                    aspect=aspects.get("9:16"), span=(0.0, 2.0),
                                    with_audio=False, venc=["-c:v", "libx264"])
    fc_span = cmd_span[cmd_span.index("-filter_complex") + 1]
    assert "vstack=inputs=2" in fc_span
    assert "eq=contrast=1.05:saturation=1.12" in fc_span

    # 4:5 (1080x1350, H/W = 1.25 < 1.5): fallback không vstack để tránh lặp khung.
    p45 = _make_plan(split_crop, width=1080, height=1350, layout="fill")
    cmd_45 = render.build_command(p45, 1920, 1080, None, Path("/tmp/o45.mp4"),
                                  aspect=aspects.get("4:5"), with_audio=False, venc=["-c:v", "libx264"])
    fc_45 = cmd_45[cmd_45.index("-filter_complex") + 1]
    assert "vstack" not in fc_45

    # Fallback 16:9 (W >= H) -> không vstack, crop quanh cx_mid = 0.5.
    p169 = _make_plan(split_crop, width=1920, height=1080, layout="fill")
    cmd_169 = render.build_command(p169, 1920, 1080, None, Path("/tmp/o169.mp4"),
                                   aspect=aspects.get("16:9"), with_audio=False, venc=["-c:v", "libx264"])
    fc_169 = cmd_169[cmd_169.index("-filter_complex") + 1]
    assert "vstack" not in fc_169

    # Fallback stack layout -> không vstack, dùng bố cục stack.
    pstack = _make_plan(split_crop, width=1080, height=1920, layout="stack")
    cmd_stack = render.build_command(pstack, 1920, 1080, None, Path("/tmp/ostack.mp4"),
                                     with_audio=False, venc=["-c:v", "libx264"])
    fc_stack = cmd_stack[cmd_stack.index("-filter_complex") + 1]
    assert "vstack" not in fc_stack
    assert "boxblur" in fc_stack


def test_render_chunks_crop_doc_and_brand_kit_fp():
    c_plain = Crop(mode="face", cx=0.45)
    assert "cx2" not in RC._crop_doc(c_plain)

    c_split = Crop(mode="split", cx=0.25, cx2=0.75)
    assert RC._crop_doc(c_split)["cx2"] == "0.7500"

    p_no_bk = _make_plan(c_plain, brand_kit_fp="")
    chunk = RC.plan_chunks(p_no_bk)[0]
    a = aspects.get("9:16")
    inp_no_bk = RC.chunk_inputs(p_no_bk, chunk, a, "", {}, "fp1", "x264")
    assert "brand_kit_fp" not in inp_no_bk

    p_bk1 = _make_plan(c_plain, brand_kit_fp="bk_aaa")
    p_bk2 = _make_plan(c_plain, brand_kit_fp="bk_bbb")
    inp_bk1 = RC.chunk_inputs(p_bk1, chunk, a, "", {}, "fp1", "x264")
    inp_bk2 = RC.chunk_inputs(p_bk2, chunk, a, "", {}, "fp1", "x264")
    assert inp_bk1["brand_kit_fp"] == "bk_aaa"
    assert RC.chunk_key(inp_bk1) != RC.chunk_key(inp_no_bk)
    assert RC.chunk_key(inp_bk1) != RC.chunk_key(inp_bk2)

    p_split1 = _make_plan(Crop(mode="split", cx=0.25, cx2=0.75))
    p_split2 = _make_plan(Crop(mode="split", cx=0.25, cx2=0.80))
    k1 = RC.chunk_key(RC.chunk_inputs(p_split1, chunk, a, "", {}, "fp1", "x264"))
    k2 = RC.chunk_key(RC.chunk_inputs(p_split2, chunk, a, "", {}, "fp1", "x264"))
    assert k1 != k2


def test_split_ffmpeg_real_render(tmp_path: Path):
    src = tmp_path / "two_halves.mp4"
    # Nửa trái đỏ (cx=0.25), nửa phải xanh dương (cx2=0.75), kích thước 1280x720, dài 2s.
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=red:s=640x720:d=2:r=30",
            "-f", "lavfi", "-i", "color=c=blue:s=640x720:d=2:r=30",
            "-filter_complex", "[0:v][1:v]hstack=inputs=2[v]",
            "-map", "[v]", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(src),
        ],
        check=True,
    )

    plan = _make_plan(Crop(mode="split", cx=0.25, cx2=0.75), src=str(src), dur=2.0)
    venc = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "28"]

    out_mp4 = tmp_path / "split.mp4"
    cmd = render.build_command(plan, 1280, 720, None, out_mp4, with_audio=False, venc=venc)
    subprocess.run(cmd, check=True)
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000

    cap = cv2.VideoCapture(str(out_mp4))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.shape == (1920, 1080, 3)
    # BGR: nửa trên đỏ (R cao, B thấp), nửa dưới xanh dương (B cao, R thấp).
    top_bgr = frame[480, 540]
    bot_bgr = frame[1440, 540]
    assert int(top_bgr[2]) > 180 and int(top_bgr[0]) < 60
    assert int(bot_bgr[0]) > 180 and int(bot_bgr[2]) < 60

    # Kiểm chứng luôn đường _build_span (render theo khối) ra đúng 60 khung (2s * 30fps).
    out_ts = tmp_path / "chunk.ts"
    cmd_span = render.build_command(plan, 1280, 720, None, out_ts, aspect=aspects.get("9:16"),
                                    span=(0.0, 2.0), with_audio=False, venc=venc)
    subprocess.run(cmd_span, check=True)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "json", str(out_ts)],
        capture_output=True, text=True, check=True,
    )
    assert int(json.loads(probe.stdout)["streams"][0]["nb_read_packets"]) == 60


def test_shots_split_into_shots_helper(tmp_path: Path):
    vid = tmp_path / "cuts.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 25, (160, 90))
    for color in ((200, 30, 30), (30, 200, 30)):
        frame = np.full((90, 160, 3), color, np.uint8)
        for _ in range(50):
            vw.write(frame)
    vw.release()

    shots = split_into_shots(vid)
    assert len(shots) == 2
    assert shots == detect_shots(vid, 0.0, 4.0)
