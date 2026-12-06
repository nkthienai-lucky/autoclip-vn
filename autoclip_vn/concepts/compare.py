"""Concept SO SÁNH HAI GIỌNG (4 hồi đối đầu): Lượt A trọn vẹn -> chuyển lượt VS -> Lượt B (so mốc A) -> Bảng điểm.

DAG: ingest(A) ∥ ingest(B) -> audio_analysis ×2 -> vocals ×2 -> pitch ×2 -> align -> pick_window -> panel_compare
     -> subtitles_gfx -> render -> qa. Hai nhánh A/B chạy song song nhờ Graph; mỗi nhánh dùng một Ctx con
(nguồn/work/vân tay riêng) nên khoá Store là theo từng nguồn và dùng chung cache với concept khác.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pysubs2
from rich.console import Console

from .. import audiomix, config, engine, qa, trace, tts
from ..analysis.lyrics import nfc, words_from_json3
from ..analysis.notes import NoteEvent, grid_range, sustained_notes, voice_stats
from ..compare_panel import render_battle_bar, render_compare
from ..graph import Ctx, Graph, Stage
from ..highnote import pick_window
from ..llm import parse_title
from ..models import Window
from ..pipeline import slug
from ..pitch_panel import PanelData
from ..render import _q, _thread_args, crop_box, extract_cover
from ..res import Res
from ..subtitles import _esc, sentence_groups, words_to_lines
from . import _audio_opts, notcao

console = Console()
CORR_MIN = 0.3  # dưới ngưỡng này: hai bản có thể không cùng bài
LEN_DIFF_RATIO = 0.5  # độ dài hai nguồn chênh quá nửa đoạn chọn -> cảnh báo
ENV_HOP = 0.1  # giây mỗi ô của đường bao giọng
MAX_LAG = 90.0  # độ lệch tối đa tìm kiếm (giây)
TURN_S = 6.0  # mỗi giọng nghe liên tục bao lâu trước khi nhường giọng kia


@dataclass
class Opts(_audio_opts.AudioFields):
    source_b: str = ""
    duration: float = 30.0
    pre_roll: float = 20.0
    work_dir: Path = field(default_factory=lambda: config.default_dir("AUTOCLIP_WORK", "work"))
    out_dir: Path = field(default_factory=lambda: config.default_dir("AUTOCLIP_OUT", "out"))


def make_opts(raw: dict) -> Opts:
    return engine._opts(Opts, raw)


def _norm(s: str) -> str:
    s = (s or "").strip()
    p = Path(s)
    return str(p.resolve()) if p.is_file() else s


def check_sources(opts: Opts, source: str) -> None:
    if not (opts.source_b or "").strip():
        raise ValueError("Cần nguồn thứ hai (source_b)")
    if _norm(opts.source_b) == _norm(source):
        raise ValueError("hai nguồn phải khác nhau")


# ---------- Ctx con cho từng nhánh ----------
_BASE = {"ingest": "ingest", "audio": "audio_analysis", "vocals": "vocals", "pitch": "pitch_scan"}


def _side(ctx: Ctx, side: str) -> Ctx:
    """Ctx riêng của nhánh A/B: nguồn, work, fp, kết quả các bước trước của chính nhánh đó."""
    res = {base: ctx.results[f"{k}_{side}"] for k, base in _BASE.items() if f"{k}_{side}" in ctx.results}
    sub = dataclasses.replace(ctx, source=ctx.source if side == "a" else ctx.opts.source_b, results=res,
                              cached=set())
    if "ingest" in res:
        info, work = res["ingest"]
        sub.work, sub.source_fp = work, info.fp
    return sub


def _branch(k: str, side: str, fn):
    """Chạy bước dùng chung của engine/notcao trên Ctx con rồi báo cache lên Ctx cha."""
    def run(ctx: Ctx):
        sub = _side(ctx, side)
        try:
            return fn(sub)
        finally:
            if _BASE[k] in sub.cached:
                ctx.cached.add(f"{k}_{side}")

    run.__name__ = f"{k}_{side}"
    return run


def _pitch_stage(sub: Ctx):
    info, _ = sub.results["ingest"]
    ts, midi = notcao.pitch_for(sub, info)
    return ts, midi


# ---------- đường bao giọng + căn hai bản ----------
def voiced_envelope(ts: np.ndarray, midi: np.ndarray, total: float, hop: float = ENV_HOP) -> np.ndarray:
    """Tỉ lệ khung có giọng trong mỗi ô `hop` giây, làm mượt nhẹ."""
    n = max(1, int(np.ceil(total / hop)))
    idx = np.clip((np.asarray(ts) / hop).astype(int), 0, n - 1)
    voiced = (~np.isnan(np.asarray(midi))).astype(float)
    num = np.bincount(idx, weights=voiced, minlength=n)[:n]
    den = np.maximum(np.bincount(idx, minlength=n)[:n], 1)
    env = num / den
    k = np.ones(5) / 5
    return np.convolve(env, k, mode="same")


def align_offset(env_a: np.ndarray, env_b: np.ndarray, hop: float = ENV_HOP, max_lag: float = MAX_LAG) -> tuple[float, float]:
    """(offset giây, hệ số tương quan chuẩn hoá): sự kiện ở giây t của A nằm ở giây t+offset của B."""
    a0, b0 = env_a - env_a.mean(), env_b - env_b.mean()
    na, nb = float(np.linalg.norm(a0)), float(np.linalg.norm(b0))
    if na < 1e-9 or nb < 1e-9:
        return 0.0, 0.0
    c = np.correlate(b0, a0, "full") / (na * nb)
    lags = np.arange(len(c)) - (len(a0) - 1)
    keep = np.abs(lags) * hop <= max_lag
    if not keep.any():
        return 0.0, 0.0
    c, lags = c[keep], lags[keep]
    i = int(np.argmax(c))
    return float(lags[i] * hop), float(c[i])


# ---------- các bước ----------
def align_stage(ctx: Ctx) -> dict:
    ia, ib = ctx.results["ingest_a"][0], ctx.results["ingest_b"][0]
    if ia.fp and ia.fp == ib.fp:
        raise ValueError("hai nguồn phải khác nhau")
    with trace.current().stage("7_can_hai_ban"):
        (ta, ma), (tb, mb) = ctx.results["pitch_a"], ctx.results["pitch_b"]
        ea = voiced_envelope(ta, ma, ia.duration)
        eb = voiced_envelope(tb, mb, ib.duration)
        off, corr = align_offset(ea, eb)
        console.print(f"[green]Căn hai bản:[/] B lệch {off:+.1f}s so với A, tương quan {corr:.2f}")
    warnings = []
    if corr < CORR_MIN:
        warnings.append("hai bản có thể không cùng bài (tương quan giọng thấp)")
    return {"offset": round(off, 2), "corr": round(corr, 3), "warnings": warnings}


def fit_window(w: Window, peak: NoteEvent, total: float, duration: float) -> tuple[float, float]:
    """Đoạn dài đúng `duration` (hoặc hết bài) chứa nốt đỉnh; xuất phát từ cửa sổ của pick_window."""
    d = min(duration, total)
    start = w.start
    if peak.end + 1.0 > start + d:
        start = peak.end + 1.0 - d
    start = max(0.0, min(start, total - d))
    return round(start, 3), round(start + d, 3)


def _slice(ts, midi, events, t0: float, d: float) -> tuple[np.ndarray, np.ndarray, list[NoteEvent]]:
    a, b = np.searchsorted(ts, [t0, t0 + d])
    ev = [NoteEvent(e.start - t0, e.end - t0, e.midi) for e in events if t0 <= e.start and e.end <= t0 + d]
    return np.asarray(ts[a:b]) - t0, np.asarray(midi[a:b]), ev


def pick_window_stage(ctx: Ctx) -> dict:
    opts: Opts = ctx.opts
    ia, ib = ctx.results["ingest_a"][0], ctx.results["ingest_b"][0]
    sa = ctx.results["audio_a"].source
    sb = ctx.results["audio_b"].source
    (ta, ma), (tb, mb) = ctx.results["pitch_a"], ctx.results["pitch_b"]
    al = ctx.results["align"]
    warnings = list(al["warnings"])
    with trace.current().stage("8_chon_doan"):
        evs_a, evs_b = sustained_notes(ta, ma), sustained_notes(tb, mb)
        if voice_stats(evs_a).peak is None:
            raise RuntimeError("Không tìm thấy nốt được giữ nào ở bản A — nguồn có giọng hát không?")
        D = round(min(opts.duration, sa.duration) if sa.duration >= 6.0 else sa.duration, 3)
        trans_s = 0.6 if D >= 8.0 else 0.4
        verdict_s = round(min(3.6, max(1.8, D * 0.13)), 3)
        round_d = round(max(2.0, (D - trans_s - verdict_s) / 2.0), 3)
        verdict_s = round(max(1.0, D - trans_s - 2.0 * round_d), 3)
        D = round(2.0 * round_d + trans_s + verdict_s, 3)

        lead = max(15.0, opts.pre_roll * 0.75)
        pre_a = min(opts.pre_roll, round_d * 0.62)
        pk = voice_stats([e for e in evs_a if e.start >= lead]).peak or voice_stats(evs_a).peak
        groups = sentence_groups(words_from_json3(Path(sa.subtitle_path), 0, sa.duration)) if sa.subtitle_path else []
        wa = pick_window(pk, sa.duration, round_d, pre_a, [g[0].start for g in groups])
        ta0, _ = fit_window(wa, pk, sa.duration, round_d)
        ta0 = round(ta0, 3)
        t0, t1 = ta0, round(ta0 + D, 3)

        same_song = al["corr"] >= CORR_MIN
        tb0 = round(ta0 + al["offset"], 3)
        if not same_song:
            pk_b = voice_stats([e for e in evs_b if e.start >= lead]).peak or voice_stats(evs_b).peak
            if pk_b is not None:
                gb = sentence_groups(words_from_json3(Path(sb.subtitle_path), 0, sb.duration)) if sb.subtitle_path else []
                wb = pick_window(pk_b, sb.duration, round_d, pre_a, [g[0].start for g in gb])
                tb0 = round(fit_window(wb, pk_b, sb.duration, round_d)[0], 3)
        if abs(sa.duration - sb.duration) > LEN_DIFF_RATIO * D:
            warnings.append("độ dài hai nguồn chênh lệch lớn so với đoạn chọn")
        if tb0 + round_d > sb.duration or tb0 + round_d <= 0:
            warnings.append("bản B ngắn hơn đoạn tương ứng (thiếu hình/giọng ở cuối hoặc đầu)")
        pa = _slice(ta, ma, evs_a, ta0, round_d)
        pb = _slice(tb, mb, evs_b, tb0, round_d)
        sts = [voice_stats(p[2]) for p in (pa, pb)]
        if sts[1].peak is None:
            warnings.append("không đo được nốt giữ nào ở bản B trong đoạn này")
        lows = [s.low for s in sts if s.low is not None] or [48.0]
        highs = [s.peak.midi for s in sts if s.peak is not None] or [72.0]
        y_lo, y_hi = grid_range(min(lows), max(highs), pad=2.5)
        song, _ = parse_title(sa.title, sa.uploader)
        data = [PanelData(times=p[0], midi=p[1], events=p[2], peak=s.peak, y_lo=y_lo, y_hi=y_hi, song=song, artist="",
                          duration=round_d) for p, s in zip((pa, pb), sts)]
        console.print(f"[green]Đoạn đối đầu ({round_d:.1f}s/lượt):[/] A {ta0:.1f}s→{ta0 + round_d:.1f}s | B {tb0:.1f}s→{tb0 + round_d:.1f}s")
    return {"t0": t0, "t1": t1, "ta0": ta0, "D": D, "round_d": round_d, "trans_s": trans_s,
            "verdict_s": verdict_s, "same_song": same_song, "tb0": tb0, "a": data[0], "b": data[1],
            "warnings": warnings,
            "highest": {"a": sts[0].peak.name if sts[0].peak else "–", "b": sts[1].peak.name if sts[1].peak else "–"}}


def _artist_tag(src) -> str:
    artist, _ = parse_title(src.title, src.uploader)
    if artist and src.uploader and artist.casefold() == src.uploader.casefold():
        return src.uploader
    return artist.title() if artist and artist.isupper() else artist


def _label(sa, sb) -> tuple[str, str]:
    aa, ab = _artist_tag(sa), _artist_tag(sb)
    if aa and ab and aa.casefold() != ab.casefold():
        return aa, ab
    if sa.uploader and sb.uploader and sa.uploader != sb.uploader:
        return sa.uploader, sb.uploader
    return sa.title or "Bản A", sb.title or "Bản B"


def _out_dir(ctx: Ctx) -> Path:
    sa, sb = ctx.results["audio_a"].source, ctx.results["audio_b"].source
    d = Path(ctx.opts.out_dir) / f"compare_{slug(sa.title)[:30]}_{(sa.fp or 'x')[:6]}_vs_{slug(sb.title)[:30]}_{(sb.fp or 'x')[:6]}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _split_ready(sa, sb, tb0: float) -> bool:
    return (sa.width > 0 and sa.height > 0 and sb.width > 0 and sb.height > 0
            and tb0 < sb.duration and Path(sa.video_path).is_file() and Path(sb.video_path).is_file())


def panel_stage(ctx: Ctx) -> dict:
    pw = ctx.results["pick_window"]
    sa, sb = ctx.results["audio_a"].source, ctx.results["audio_b"].source
    labels = _label(sa, sb)
    split = _split_ready(sa, sb, pw["tb0"])
    with trace.current().stage("9_ve_panel"):
        if split:
            path = render_battle_bar(
                pw["a"], pw["b"], _out_dir(ctx) / "panel.mp4", labels,
                round_d=pw["round_d"], trans_s=pw["trans_s"], verdict_s=pw["verdict_s"],
                same_song=pw["same_song"], total_d=pw["D"],
            )
        else:
            path = render_compare(pw["a"], pw["b"], _out_dir(ctx) / "panel.mp4", labels)
    return {"path": path, "labels": labels, "split": split}


def subtitles_gfx_stage(ctx: Ctx) -> dict:
    pw = ctx.results["pick_window"]
    sa, sb = ctx.results["audio_a"].source, ctx.results["audio_b"].source
    split = _split_ready(sa, sb, pw["tb0"])
    warnings = list(pw["warnings"])
    ta0, tb0 = pw["ta0"], pw["tb0"]
    round_d, trans_s = pw["round_d"], pw["trans_s"]
    t_b_start = round_d + trans_s
    t_verdict = t_b_start + round_d

    with trace.current().stage("10_do_hoa_sub"):
        words_a = words_from_json3(Path(sa.subtitle_path), ta0, ta0 + round_d) if sa.subtitle_path else []
        lines_a = words_to_lines(words_a)
        lines_b = []
        if sb.subtitle_path and tb0 + round_d > 0:
            b_lo = max(0.0, tb0)
            b_hi = min(sb.duration, tb0 + round_d)
            if b_hi > b_lo:
                words_b = words_from_json3(Path(sb.subtitle_path), b_lo, b_hi)
                lines_b = words_to_lines(words_b)
        if not lines_a and not lines_b:
            warnings.append("không có lời (nguồn không có phụ đề)")
        out_dir = _out_dir(ctx)
        ass = out_dir / "subs.ass"
        subs = pysubs2.SSAFile()
        subs.info.update({"PlayResX": "1080", "PlayResY": "1920", "WrapStyle": "0", "ScaledBorderAndShadow": "yes"})
        dark = pysubs2.Color(11, 11, 22, 110)
        subs.styles["Hook"] = pysubs2.SSAStyle(
            fontname="Be Vietnam Pro ExtraBold", bold=True, fontsize=36,
            primarycolor=pysubs2.Color(255, 224, 92), outlinecolor=dark, backcolor=dark,
            outline=3, shadow=0, alignment=pysubs2.Alignment.TOP_CENTER, marginl=60, marginr=60, marginv=48)
        subs.styles["Lyric"] = pysubs2.SSAStyle(
            fontname="Be Vietnam Pro", bold=True, fontsize=42, primarycolor=pysubs2.Color(255, 255, 255),
            outlinecolor=dark, backcolor=dark, outline=3, shadow=0, alignment=pysubs2.Alignment.BOTTOM_CENTER,
            marginl=80, marginr=80, marginv=48)

        if split and pw["D"] >= 6.0:
            hook_txt = "CÙNG 1 BÀI · AI HÁT ĐỈNH HƠN?" if pw["same_song"] else "ĐẤU NỐT CAO · AI HÁT ĐỈNH HƠN?"
            subs.append(pysubs2.SSAEvent(start=0, end=int(min(3.5, round_d) * 1000), style="Hook",
                                         text=r"{\fad(150,250)}" + hook_txt))

        for ln in lines_a:
            s, e = max(0.0, ln.start), min(round_d - 0.05, ln.end)
            if e - s >= 0.4:
                subs.append(pysubs2.SSAEvent(start=int(s * 1000), end=int(e * 1000), style="Lyric",
                                             text=r"{\fad(100,100)}" + _esc(nfc(ln.text))))
        b_shift = t_b_start + max(0.0, -tb0)
        for ln in lines_b:
            s, e = b_shift + ln.start, min(t_verdict - 0.05, b_shift + ln.end)
            if e - s >= 0.4:
                subs.append(pysubs2.SSAEvent(start=int(s * 1000), end=int(e * 1000), style="Lyric",
                                             text=r"{\fad(100,100)}" + _esc(nfc(ln.text))))
        subs.save(str(ass), encoding="utf-8")
    return {"ass": ass, "out_dir": out_dir, "warnings": warnings, "lines": len(lines_a) + len(lines_b)}


def render_stage(ctx: Ctx) -> dict:
    from ..config import run_with_encoder_fallback

    pw, pn, g = ctx.results["pick_window"], ctx.results["panel_compare"], ctx.results["subtitles_gfx"]
    sa, sb = ctx.results["audio_a"].source, ctx.results["audio_b"].source
    D, ta0, tb0 = pw["D"], pw["ta0"], pw["tb0"]
    round_d, trans_s, verdict_s = pw["round_d"], pw["trans_s"], pw["verdict_s"]
    t_b_start = round_d + trans_s
    t_verdict = t_b_start + round_d

    cmd = ["ffmpeg", "-y", "-v", "error", "-stats", *_thread_args(),
           "-i", str(pn["path"]),
           "-ss", f"{ta0:.3f}", "-t", f"{round_d + 0.3:.3f}", "-i", sa.video_path]
    delay = 0
    if tb0 >= sb.duration:  # B không có đoạn tương ứng: im lặng thay vì lỗi
        cmd += ["-f", "lavfi", "-t", f"{round_d + verdict_s + 0.5:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
    else:
        if tb0 >= 0:
            cmd += ["-ss", f"{tb0:.3f}"]
        else:
            delay = int(round(-tb0 * 1000))
        cmd += ["-t", f"{round_d + verdict_s + 0.5:.3f}", "-i", sb.video_path]

    # SFX chuyển lượt VS (sub-bass thump + shimmer swoosh).
    vs_expr = "0.28*sin(2*PI*(115*exp(-4.5*t)+44)*t)*exp(-2.8*t)+0.14*sin(2*PI*(360+480*t)*t)*(1-exp(-12*t))*exp(-1.8*t)"
    cmd += ["-f", "lavfi", "-t", f"{trans_s:.3f}", "-i", f"aevalsrc={vs_expr}:c=stereo:s=48000"]

    fmt = "aresample=48000,aformat=channel_layouts=stereo,asetpts=PTS-STARTPTS"
    dl = f",adelay={delay}|{delay}" if delay else ""
    parts: list[str] = []
    if pn.get("split"):
        bxa, bya, bwa, bha = sa.content_box or (0, 0, sa.width, sa.height)
        bxb, byb, bwb, bhb = sb.content_box or (0, 0, sb.width, sb.height)
        pre_a = f"crop={bwa}:{bha}:{bxa}:{bya}," if (bwa, bha) != (sa.width, sa.height) else ""
        pre_b = f"crop={bwb}:{bhb}:{bxb}:{byb}," if (bwb, bhb) != (sb.width, sb.height) else ""
        cwa, cha, xa, ya = crop_box(bwa, bha, 0.5, 1080, 740)
        cwb, chb, xb, yb = crop_box(bwb, bhb, 0.5, 1080, 740)
        stop_pad_a = round(max(0.5, D - round_d + 1.0), 3)
        stop_pad_b = round(max(0.5, verdict_s + 1.5), 3)
        parts += [
            "[0:v]setpts=PTS-STARTPTS[bar]",
            f"[1:v]setpts=PTS-STARTPTS,fps=30,trim=duration={round_d:.3f},setpts=PTS-STARTPTS,"
            f"tpad=stop_mode=clone:stop_duration={stop_pad_a:.3f},trim=duration={D:.3f},setpts=PTS-STARTPTS,"
            f"{pre_a}crop={cwa}:{cha}:{xa}:{ya},scale=1080:740:flags=lanczos,setsar=1,"
            f"eq=brightness='if(lt(t,{round_d:.3f})+gte(t,{t_verdict:.3f}),0.02,-0.24)':"
            f"saturation='if(lt(t,{round_d:.3f})+gte(t,{t_verdict:.3f}),1.12,0.70)':eval=frame,format=yuv420p[va]",
            f"[2:v]setpts=PTS-STARTPTS,fps=30,"
            f"tpad=start_mode=clone:start_duration={t_b_start:.3f}:stop_mode=clone:stop_duration={stop_pad_b:.3f},"
            f"trim=duration={D:.3f},setpts=PTS-STARTPTS,"
            f"{pre_b}crop={cwb}:{chb}:{xb}:{yb},scale=1080:740:flags=lanczos,setsar=1,"
            f"eq=brightness='if(gte(t,{t_b_start:.3f}),0.02,-0.24)':"
            f"saturation='if(gte(t,{t_b_start:.3f}),1.12,0.70)':eval=frame,format=yuv420p[vb]",
            "[va][bar][vb]vstack=inputs=3:shortest=1[st]",
            f"[st]ass={_q(g['ass'])}:fontsdir={_q(_fonts_dir())}[vout]",
        ]
    else:
        parts.append(f"[0:v]setpts=PTS-STARTPTS,ass={_q(g['ass'])}:fontsdir={_q(_fonts_dir())}[vout]")

    a1_out = max(0.05, round_d - 0.30)
    avs_out = max(0.05, trans_s - 0.12)
    a2_fade_st = max(0.05, round_d - 0.15)
    a2_fade_d = max(0.20, verdict_s + 0.15)
    parts += [
        f"[1:a]{fmt},apad,atrim=duration={round_d:.3f},afade=t=in:d=0.15,afade=t=out:st={a1_out:.3f}:d=0.30[a1]",
        f"[3:a]{fmt},apad,atrim=duration={trans_s:.3f},afade=t=in:d=0.03,afade=t=out:st={avs_out:.3f}:d=0.12[avs]",
        f"[2:a]{fmt}{dl},apad,atrim=duration={round_d + verdict_s:.3f},"
        f"afade=t=in:d=0.18,afade=t=out:st={a2_fade_st:.3f}:d={a2_fade_d:.3f}[a2]",
        "[a1][avs][a2]concat=n=3:v=0:a=1,loudnorm=I=-14:TP=-1.5:LRA=11,"
        "alimiter=limit=0.85:attack=3:release=50,aresample=48000[aout]",
    ]
    cmd += ["-filter_complex", ";".join(parts), "-map", "[vout]", "-map", "[aout]"]
    out = g["out_dir"] / "video.mp4"

    def full_cmd(enc, tmp_out):
        return cmd + enc + ["-pix_fmt", "yuv420p", "-r", "30", "-c:a", "aac", "-b:a", "192k", "-t", f"{D:.3f}",
                            "-movflags", "+faststart", str(tmp_out)]

    with trace.current().stage("11_render"):
        run_with_encoder_fallback(full_cmd, out)
    return {"video": out}


def _fonts_dir():
    from ..config import FONTS_DIR

    return FONTS_DIR


def voiceover_stage(ctx: Ctx) -> dict:
    return _audio_opts.run_voiceover(ctx, max_s=12.0, out_dir=_out_dir(ctx))


def audio_final_stage(ctx: Ctx) -> dict:
    sa = ctx.results["audio_a"].source
    video = ctx.results["render"]["video"]
    return _audio_opts.run_audio_final(ctx, video, seed=sa.fp or sa.title)


def qa_stage(ctx: Ctx) -> dict:
    pw, g = ctx.results["pick_window"], ctx.results["subtitles_gfx"]
    af = ctx.results["audio_final"]
    out, D, out_dir = af["video"], pw["D"], g["out_dir"]
    tr = trace.current()
    with tr.stage("12_qa_bia"):
        pk = pw["a"].peak
        extract_cover(out, min(D - 0.5, (pk.start if pk else D / 2) + 0.4), out_dir / "cover.jpg")
        report = qa.check(out, D)
    (out_dir / "qa.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if af.get("disclosure"):
        tts.append_disclosure(out_dir / "caption.txt")
    (out_dir / "debug.json").write_text(json.dumps({
        "window": [pw["t0"], pw["t1"]], "b_start": pw["tb0"], "align": ctx.results["align"],
        "highest": pw["highest"], "warnings": g["warnings"], "timings": dict(tr.timings)},
        ensure_ascii=False, indent=2), encoding="utf-8")
    return {"report": report}


def build_graph(opts: Opts) -> Graph:
    c4 = engine.cpu(4)
    stages = []
    for side in ("a", "b"):
        ing = _branch("ingest", side, engine.ingest_stage)
        voc = _branch("vocals", side, notcao.vocals_stage)
        pit = _branch("pitch", side, _pitch_stage)
        stages += [
            Stage(f"ingest_{side}", ing, res=Res(net=1)),
            Stage(f"audio_{side}", _branch("audio", side, engine.audio_analysis_stage), deps=(f"ingest_{side}",),
                  res=engine.cpu(2)),
            Stage(f"vocals_{side}", voc, deps=(f"ingest_{side}",), res=lambda ctx, s=side: notcao.vocals_res(_side(ctx, s)),
                  cpu_fallback=engine.cpu_variant(voc), cpu_res=c4),
            Stage(f"pitch_{side}", pit, deps=(f"vocals_{side}",),
                  res=lambda ctx, s=side: notcao.pitch_scan_res(_side(ctx, s)),
                  cpu_fallback=engine.cpu_variant(pit), cpu_res=c4),
        ]
    return Graph([
        *stages,
        Stage("align", align_stage, deps=("pitch_a", "pitch_b", "ingest_a", "ingest_b")),
        Stage("pick_window", pick_window_stage, deps=("align", "audio_a", "audio_b")),
        Stage("panel_compare", panel_stage, deps=("pick_window",), res=c4),
        Stage("subtitles_gfx", subtitles_gfx_stage, deps=("pick_window",)),
        Stage("voiceover", voiceover_stage, deps=("pick_window",), res=Res(net=1)),
        Stage("render", render_stage, deps=("subtitles_gfx", "panel_compare"),
              res=engine.render_res()),
        Stage("audio_final", audio_final_stage, deps=("render", "voiceover"), res=engine.cpu(2)),
        Stage("qa", qa_stage, deps=("audio_final",)),
    ])


def result(ctx: Ctx, tracer) -> dict:
    pw, g = ctx.results["pick_window"], ctx.results["subtitles_gfx"]
    res = {"video": str(ctx.results["audio_final"]["video"]), "qa": ctx.results["qa"]["report"],
           "timings": dict(tracer.timings), "highest": pw["highest"], "window": [pw["t0"], pw["t1"]],
           "b_start": pw["tb0"], "offset": ctx.results["align"]["offset"], "corr": ctx.results["align"]["corr"],
           "warnings": list(g["warnings"])}
    return _audio_opts.apply_audio_result(res, ctx)


def job_title(res: dict) -> str:
    return Path(res["video"]).parent.name
