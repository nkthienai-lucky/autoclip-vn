"""Hậu kỳ âm thanh dùng chung (`audio_final`): loudnorm hai lượt ±1 LU, limiter, nhạc nền ducking, lồng tiếng AI."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import media, qa

DUCK = dict(threshold=0.03, ratio=10, attack=15, release=350, makeup=1)
_LOUDNORM_KEYS = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")


@dataclass
class MusicPick:
    track: Any
    looped: bool = False


@dataclass
class MixSpec:
    music: MusicPick | None = None
    music_db: float = -18.0
    voice_wav: Path | None = None
    voice_at: float = 0.0
    voice_max_s: float = 12.0


@dataclass
class FinalReport:
    lufs: float
    true_peak: float
    passes: int
    warnings: list[str] = field(default_factory=list)
    music: dict | None = None
    voice: dict | None = None


def _run_ffmpeg(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise media.FFmpegError(f"ffmpeg thất bại ({proc.returncode}): {(proc.stderr or '')[-2000:]}")
    return proc


def measure_loudness(audio: Path, target: float = -14.0, tp: float = -1.5, lra: float = 11) -> dict[str, float]:
    """Lượt 1 loudnorm: đo input_i, input_tp, input_lra, input_thresh, target_offset."""
    proc = _run_ffmpeg([
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(audio),
        "-af", f"loudnorm=I={target}:TP={tp}:LRA={lra}:print_format=json",
        "-f", "null", "-",
    ])
    matches = re.findall(r"\{[^{}]*\}", proc.stderr, re.S)
    for raw in reversed(matches):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if all(k in data for k in _LOUDNORM_KEYS):
            out: dict[str, float] = {}
            for k in _LOUDNORM_KEYS:
                val = float(data[k])
                if math.isnan(val):
                    raise media.FFmpegError(f"Giá trị loudnorm không hợp lệ cho {k}: {data[k]!r}")
                out[k] = val
            return out
    raise media.FFmpegError("Không đọc được kết quả JSON từ loudnorm")


def measure_ebur128(audio: Path) -> tuple[float | None, float | None]:
    proc = _run_ffmpeg([
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(audio),
        "-af", "ebur128=peak=true", "-f", "null", "-",
    ])
    parsed = qa.parse_qa_log(proc.stderr)
    return parsed["integrated_lufs"], parsed["true_peak_dbfs"]


def _audio_duration(path: Path) -> float:
    data = media.probe(path)
    if "duration" in data.get("format", {}):
        return float(data["format"]["duration"])
    a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), {})
    return float(a.get("duration") or 0.0)


def normalize_wav(wav_in: Path, wav_out: Path, *, target: float = -14.0, tol: float = 1.0,
                  warnings: list[str] | None = None) -> tuple[float, float, int]:
    """Chuẩn hoá WAV stereo 48kHz về `target` ± `tol` LUFS và true peak ≤ -1.0 dBFS (tối đa 4 lượt)."""
    m = measure_loudness(wav_in, target=target, tp=-1.5, lra=11)
    if math.isinf(m["input_i"]) or m["input_i"] <= -70.0:
        shutil.copyfile(wav_in, wav_out)
        lufs, tp = measure_ebur128(wav_out)
        if warnings is not None:
            warnings.append("Âm thanh gần như im lặng, bỏ qua chuẩn hoá loudnorm")
        return (lufs if lufs is not None else -70.0, tp if tp is not None else -70.0, 1)

    if any(math.isinf(m[k]) for k in _LOUDNORM_KEYS):
        _run_ffmpeg([
            "ffmpeg", "-y", "-v", "error", "-i", str(wav_in),
            "-af", f"loudnorm=I={target}:TP=-1.5:LRA=11,aresample=48000",
            "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(wav_out),
        ])
    else:
        af = (f"loudnorm=I={target}:TP=-1.5:LRA=11:"
              f"measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
              f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
              f"offset={m['target_offset']}:linear=true,aresample=48000")
        _run_ffmpeg([
            "ffmpeg", "-y", "-v", "error", "-i", str(wav_in),
            "-af", af, "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(wav_out),
        ])
    passes = 2
    lufs, tp = measure_ebur128(wav_out)

    while passes < 4 and lufs is not None and (abs(lufs - target) > tol or (tp is not None and tp > -1.0)):
        gain = max(-24.0, min(24.0, target - lufs)) if abs(lufs - target) > tol else 0.0
        nxt = wav_out.with_name(f".fix_{passes}_{wav_out.name}")
        _run_ffmpeg([
            "ffmpeg", "-y", "-v", "error", "-i", str(wav_out),
            "-af", f"volume={gain:.3f}dB,alimiter=limit=0.84:level=false,aresample=48000",
            "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(nxt),
        ])
        os.replace(nxt, wav_out)
        passes += 1
        lufs, tp = measure_ebur128(wav_out)

    if lufs is not None and abs(lufs - target) > tol and warnings is not None:
        warnings.append(f"Âm thanh sau {passes} lượt vẫn lệch mục tiêu: {lufs:.1f} LUFS")
    return (lufs if lufs is not None else target, tp if tp is not None else -1.5, passes)


def normalize_audio_file(audio: Path, out: Path, *, target: float = -14.0, tol: float = 1.0) -> FinalReport:
    """Chuẩn hoá file âm thanh độc lập (như audio.m4a của render_chunks) bằng loudnorm 2 lượt."""
    audio, out = Path(audio), Path(out)
    warnings: list[str] = []
    with tempfile.TemporaryDirectory(prefix=".amix-", dir=out.parent) as td:
        td_p = Path(td)
        wav_in, wav_norm = td_p / "in.wav", td_p / "norm.wav"
        _run_ffmpeg(["ffmpeg", "-y", "-v", "error", "-i", str(audio), "-vn",
                     "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(wav_in)])
        lufs, tp, passes = normalize_wav(wav_in, wav_norm, target=target, tol=tol, warnings=warnings)
        tmp = out.with_name(f".{out.stem}.part{out.suffix}")
        try:
            _run_ffmpeg(["ffmpeg", "-y", "-v", "error", "-i", str(wav_norm),
                         "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(tmp)])
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
    return FinalReport(lufs=round(lufs, 2), true_peak=round(tp, 2), passes=passes,
                       warnings=warnings, music=None, voice=None)


def prepare_music(cfg: dict, opts: dict, need: float, seed: str) -> tuple[MusicPick | None, list[str]]:
    """Chọn track nhạc nền từ thư mục cấu hình khi `opts['music']` bật. Không ném lỗi."""
    if not opts.get("music"):
        return None, []
    from . import musiclib

    mdir = str((cfg.get("music") or {}).get("dir") or "").strip()
    if not mdir:
        return None, ["Chưa chọn thư mục nhạc nền trong Cài đặt"]
    res = musiclib.scan(mdir)
    name = str(opts.get("music_track") or "").strip()
    track = musiclib.pick(res.tracks, need, name=name, seed=seed)
    if track is None:
        if name:
            return None, [f"Không tìm thấy track nhạc hợp lệ '{name}'"]
        return None, ["Không có nhạc nền hợp lệ trong thư mục đã chọn"]
    return MusicPick(track=track, looped=track.duration < need), []


def _prepare_music_wav(track, clip_dur: float, out_wav: Path) -> bool:
    """Giải mã track thành WAV 48kHz stereo, lặp bằng acrossfade 1s nếu ngắn hơn clip. Trả looped."""
    if track.duration >= clip_dur:
        _run_ffmpeg([
            "ffmpeg", "-y", "-v", "error", "-i", str(track.path),
            "-vn", "-t", f"{clip_dur:.3f}", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(out_wav),
        ])
        return False
    xf = min(1.0, max(0.2, track.duration / 4.0))
    step = max(0.5, track.duration - xf)
    copies = max(2, math.ceil((clip_dur + xf) / step))
    copies = min(copies, 32)
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for _ in range(copies):
        cmd += ["-i", str(track.path)]
    fmt = "aresample=48000,aformat=channel_layouts=stereo,asetpts=PTS-STARTPTS"
    parts = [f"[{i}:a]{fmt}[m{i}]" for i in range(copies)]
    cur = "m0"
    for i in range(1, copies):
        nxt = f"x{i}" if i < copies - 1 else "mout"
        parts.append(f"[{cur}][m{i}]acrossfade=d={xf:.2f}:c1=tri:c2=tri[{nxt}]")
        cur = nxt
    cmd += ["-filter_complex", ";".join(parts), "-map", f"[{cur}]",
            "-t", f"{clip_dur:.3f}", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(out_wav)]
    _run_ffmpeg(cmd)
    return True


def _mix_music(voice_wav: Path, music_pick: MusicPick, music_db: float, clip_dur: float,
               out_wav: Path, td_p: Path, warnings: list[str]) -> dict:
    from . import musiclib

    track = music_pick.track
    mus_wav = td_p / "mus.wav"
    looped = _prepare_music_wav(track, clip_dur, mus_wav)
    fi = min(1.5, clip_dur / 3.0)
    fo = min(2.5, clip_dur / 3.0)
    fo_st = max(0.0, clip_dur - fo)
    if media.has_filter("sidechaincompress"):
        fc = (
            f"[0:a]aresample=48000,aformat=channel_layouts=stereo,asplit=2[voice][sc];"
            f"[1:a]aresample=48000,aformat=channel_layouts=stereo,atrim=0:{clip_dur:.3f},"
            f"afade=t=in:st=0:d={fi:.3f},afade=t=out:st={fo_st:.3f}:d={fo:.3f},volume={music_db}dB[mus];"
            f"[mus][sc]sidechaincompress=threshold={DUCK['threshold']}:ratio={DUCK['ratio']}:"
            f"attack={DUCK['attack']}:release={DUCK['release']}:makeup={DUCK['makeup']}[duck];"
            f"[voice][duck]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.84:level=false[aout]"
        )
    else:
        warnings.append("ffmpeg thiếu filter sidechaincompress, hạ nhạc nền cố định -24 dB")
        fc = (
            f"[0:a]aresample=48000,aformat=channel_layouts=stereo[voice];"
            f"[1:a]aresample=48000,aformat=channel_layouts=stereo,atrim=0:{clip_dur:.3f},"
            f"afade=t=in:st=0:d={fi:.3f},afade=t=out:st={fo_st:.3f}:d={fo:.3f},volume=-24dB[mus];"
            f"[voice][mus]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.84:level=false[aout]"
        )
    _run_ffmpeg([
        "ffmpeg", "-y", "-v", "error", "-i", str(voice_wav), "-i", str(mus_wav),
        "-filter_complex", fc, "-map", "[aout]", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(out_wav),
    ])
    return musiclib.manifest_entry(track, clip_dur, looped or music_pick.looped)


def _mix_voiceover(orig_wav: Path, voice_wav: Path, voice_at: float, voice_max_s: float, clip_dur: float,
                   out_wav: Path, warnings: list[str]) -> dict:
    """Trộn giọng lồng tiếng vào âm thanh gốc: delay `voice_at`, rút gọn tối đa `atempo<=1.25` (quá thì cắt),
    hạ giọng gốc ~-12 dB khi TTS nói."""
    tts_dur = _audio_duration(voice_wav)
    avail = max(0.5, min(voice_max_s, clip_dur - voice_at))
    tempo = 1.0
    if tts_dur > avail + 0.05:
        ratio = tts_dur / avail
        if ratio <= 1.25:
            tempo = ratio
        else:
            tempo = 1.25
            warnings.append(f"Lời lồng tiếng dài ({tts_dur:.1f}s > {avail:.1f}s), đã tăng tốc 1.25x và cắt gọn")
    delay_ms = max(0, int(round(voice_at * 1000)))
    tts_chain = "aresample=48000,aformat=channel_layouts=stereo,asetpts=PTS-STARTPTS"
    if tempo > 1.001:
        tts_chain += f",atempo={tempo:.4f}"
    tts_chain += f",atrim=0:{avail:.3f}"
    if delay_ms > 0:
        tts_chain += f",adelay={delay_ms}|{delay_ms}"
    tts_chain += f",apad,atrim=0:{clip_dur:.3f}"

    if media.has_filter("sidechaincompress"):
        fc = (
            f"[0:a]aresample=48000,aformat=channel_layouts=stereo[orig];"
            f"[1:a]{tts_chain},asplit=2[tts][tsc];"
            f"[orig][tsc]sidechaincompress=threshold=0.015:ratio=14:attack=10:release=250:makeup=1[duck];"
            f"[duck][tts]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.84:level=false[aout]"
        )
    else:
        end_t = min(clip_dur, voice_at + min(avail, tts_dur / tempo))
        fc = (
            f"[0:a]aresample=48000,aformat=channel_layouts=stereo,"
            f"volume=enable='between(t,{voice_at:.3f},{end_t:.3f})':volume=-12dB[duck];"
            f"[1:a]{tts_chain}[tts];"
            f"[duck][tts]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.84:level=false[aout]"
        )
    _run_ffmpeg([
        "ffmpeg", "-y", "-v", "error", "-i", str(orig_wav), "-i", str(voice_wav),
        "-filter_complex", fc, "-map", "[aout]", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(out_wav),
    ])
    return {"seconds": round(min(avail, tts_dur / tempo), 2), "at": round(voice_at, 2)}


def finalize(video: Path, out: Path, *, target: float = -14.0, tol: float = 1.0,
             mix: MixSpec | None = None) -> FinalReport:
    """Hậu kỳ âm thanh: trích audio -> (trộn TTS + nhạc nền ducking) -> loudnorm 2 lượt -> ghép lại (-c:v copy)."""
    video, out = Path(video), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    music_meta: dict | None = None
    voice_meta: dict | None = None
    with tempfile.TemporaryDirectory(prefix=".afinal-", dir=out.parent) as td:
        td_p = Path(td)
        orig_wav = td_p / "orig.wav"
        _run_ffmpeg([
            "ffmpeg", "-y", "-v", "error", "-i", str(video), "-vn",
            "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(orig_wav),
        ])
        clip_dur = _audio_duration(orig_wav) or float(media.video_info(video)["duration"])
        mixed_wav = orig_wav
        if mix and mix.voice_wav is not None and Path(mix.voice_wav).is_file():
            v_out = td_p / "with_voice.wav"
            voice_meta = _mix_voiceover(mixed_wav, Path(mix.voice_wav), mix.voice_at, mix.voice_max_s,
                                        clip_dur, v_out, warnings)
            mixed_wav = v_out
        if mix and mix.music is not None:
            mus_out = td_p / "with_music.wav"
            music_meta = _mix_music(mixed_wav, mix.music, mix.music_db, clip_dur, mus_out, td_p, warnings)
            mixed_wav = mus_out
        norm_wav = td_p / "norm.wav"
        lufs, tp, passes = normalize_wav(mixed_wav, norm_wav, target=target, tol=tol, warnings=warnings)
        tmp = out.with_name(f".{out.stem}.part{out.suffix}")
        try:
            _run_ffmpeg([
                "ffmpeg", "-y", "-v", "error", "-i", str(video), "-i", str(norm_wav),
                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart",
                str(tmp),
            ])
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
    return FinalReport(lufs=round(lufs, 2), true_peak=round(tp, 2), passes=passes,
                       warnings=warnings, music=music_meta, voice=voice_meta)
