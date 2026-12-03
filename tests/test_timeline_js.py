"""Lõi timeline JS (`<script id="timeline-core">` trong index.html) chạy bằng node, cùng vector với Python.

Không cần trình duyệt: khối script được trích bằng regex và nạp vào `vm` của node.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from autoclip_vn import editing

ROOT = Path(__file__).resolve().parent.parent
HTML = ROOT / "autoclip_vn" / "studio" / "static" / "index.html"
VECTORS = Path(__file__).parent / "data" / "edit_vectors.json"
NODE = shutil.which("node")
CORE_RE = re.compile(r'<script id="timeline-core">(.*?)</script>', re.S)

needs_node = pytest.mark.skipif(NODE is None, reason="cần node để chạy lõi timeline JS")


def core_src() -> str:
    found = CORE_RE.findall(HTML.read_text(encoding="utf-8"))
    assert len(found) == 1, "cần đúng một khối timeline-core"
    return found[0]


def run_node(body: str, data=None):
    """Chạy `body` (JS) với `TL` và `DATA` có sẵn; `body` gán kết quả vào `OUT`."""
    driver = (
        "const vm=require('vm');const fs=require('fs');"
        "const vmctx={module:{exports:{}}};"
        "vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),vmctx);"
        "const TL=vmctx.module.exports;const DATA=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));let OUT=null,WAIT=null;"
        + body + ";Promise.resolve(WAIT).then(()=>process.stdout.write(JSON.stringify(OUT)));"
    )
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        core, dat = Path(td) / "core.js", Path(td) / "data.json"
        core.write_text(core_src(), encoding="utf-8")
        dat.write_text(json.dumps(data), encoding="utf-8")
        r = subprocess.run([NODE, "-e", driver, str(core), str(dat)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def flat(rows):
    return [x for r in rows for x in r]


def cues_eq(got, exp):
    assert [c[2] for c in got] == [c[2] for c in exp]
    assert flat(c[:2] for c in got) == pytest.approx(flat(c[:2] for c in exp))


def make_doc(segments, cues=()):
    return {"timeline": [{"id": f"s{i + 1}", "start": a, "end": b, "title": f"T{i + 1}", "subtitle": ""}
                         for i, (a, b) in enumerate(segments)],
            "cues": [{"start": s, "end": e, "text": t} for s, e, t in cues],
            "hook": {"dark": "a:", "highlight": "b"}, "brand": {"name": "K", "tagline": "", "collection": None},
            "layout": "fill", "caption": "", "hashtags": []}


@needs_node
def test_timeline_core_matches_vectors():
    vectors = json.loads(VECTORS.read_text(encoding="utf-8"))
    cases = [{"name": v["name"], "doc": make_doc(v["plan"]["segments"], v["plan"].get("cues", ())),
              "op": v["op"], "ctx": {"srcDur": v["plan"]["duration_src"]}} for v in vectors]
    got = run_node("OUT=DATA.map(c=>{const r=TL.applyOp(c.doc,c.op,c.ctx);"
                   "return {error:r.error,segments:r.doc.timeline.map(s=>[s.start,s.end]),"
                   "cues:r.doc.cues.map(c=>[c.start,c.end,c.text])}})", cases)
    for v, r in zip(vectors, got):
        exp = v["expect"]
        if not exp["ok"]:
            assert r["error"] and re.search(exp["error"], r["error"]), (v["name"], r)
            continue
        assert r["error"] is None, (v["name"], r)
        if "segments" in exp:
            assert flat(r["segments"]) == pytest.approx(flat(exp["segments"]), abs=1e-6), v["name"]
        if "cues" in exp:
            assert [c[2] for c in r["cues"]] == [c[2] for c in exp["cues"]], v["name"]
            assert [x for c in r["cues"] for x in c[:2]] == pytest.approx(
                [x for c in exp["cues"] for x in c[:2]], abs=1e-6), v["name"]


@needs_node
def test_limits_match_python():
    lim = run_node("OUT=TL.LIMITS")
    assert lim == {"minSeg": editing.MIN_SEG_S, "maxSeg": editing.MAX_SEG_S, "maxSegs": editing.MAX_SEGS,
                   "maxTotal": editing.MAX_TOTAL_S, "minCue": editing.MIN_CUE_S, "maxCue": editing.MAX_CUES,
                   "maxCueChars": editing.MAX_CUE_CHARS}


@needs_node
def test_ripple_cues_on_trim():
    doc = make_doc([(10, 20), (40, 52)], [(1, 3, "a"), (12, 15, "b"), (19, 21, "c")])
    out = run_node(
        "const ctx={srcDur:100};const pick=r=>({e:r.error,w:r.warnings.length,"
        "c:r.doc.cues.map(c=>[c.start,c.end,c.text])});"
        "OUT={inA:pick(TL.applyOp(DATA,{type:'trim',id:'s1',edge:'in',to:12},ctx)),"
        "inB:pick(TL.applyOp(DATA,{type:'trim',id:'s1',edge:'in',to:14},ctx)),"
        "out:pick(TL.applyOp(DATA,{type:'trim',id:'s1',edge:'out',to:15},ctx)),"
        "s2:pick(TL.applyOp(DATA,{type:'trim',id:'s2',edge:'in',to:43},ctx)),"
        "rm:pick(TL.applyOp(DATA,{type:'remove',id:'s1'},ctx)),"
        "mv:pick(TL.applyOp(DATA,{type:'move',id:'s2',index:0},ctx)),"
        "orig:DATA.cues.length}", doc)
    # Cắt đầu s1 2 s: lời bám theo nội dung nguồn, lời của các đoạn sau dời -2 s
    assert out["inA"]["e"] is None
    cues_eq(out["inA"]["c"], [[0, 1, "a"], [10, 13, "b"], [17, 19, "c"]])
    # Cắt 4 s: câu "a" (nguồn 11–13 s) rơi ra ngoài đoạn -> bỏ kèm cảnh báo
    assert [c[2] for c in out["inB"]["c"]] == ["b", "c"] and out["inB"]["w"] >= 1
    assert out["inB"]["c"][0][:2] == pytest.approx([8, 11])
    # Rút đuôi s1 (20 -> 15): lời các đoạn sau dời -5 s
    cues_eq(out["out"]["c"], [[1, 3, "a"], [7, 10, "b"], [14, 16, "c"]])
    # Cắt đầu s2 3 s: "b" (nguồn 42–45) còn 43–45 -> 10–12; "c" dời -3
    cues_eq(out["s2"]["c"], [[1, 3, "a"], [10, 12, "b"], [16, 18, "c"]])
    # Xoá s1: lời của s1 mất, lời s2 dời về đầu
    cues_eq(out["rm"]["c"], [[2, 5, "b"], [9, 11, "c"]])
    # Đổi thứ tự: lời đi theo đoạn
    cues_eq(out["mv"]["c"], [[2, 5, "b"], [9, 11, "c"], [13, 15, "a"]])
    assert out["orig"] == 3  # không sửa tài liệu đầu vào


@needs_node
def test_previewat_hook_fade_and_cue_lookup():
    doc = make_doc([(10, 20), (40, 52)], [(1, 3, "một"), (12, 15, "hai")])
    plan = {"hook": {"start": 0, "end": 5.5},
            "segments": [{"id": "s1", "clips": [{"src_in": 10, "src_out": 20,
                                                  "crop": {"mode": "face", "cx": 0.3, "keys": [[0, 0.3], [4, 0.7]]}}]},
                         {"id": "s2", "clips": [{"src_in": 40, "src_out": 52, "crop": {"mode": "center", "cx": 0.9,
                                                                                         "keys": []}}]}]}
    aspect = {"ratio": "9:16", "w": 1080, "h": 1920, "layouts": ["fill", "stack"], "video_h": 1020,
              "title_y": {"fill": 1250, "stack": 1300}, "lyric_y": {"fill": 835, "stack": 905},
              "title_align": "center", "title_fs": 58, "sub_fs": 52, "lyric_fs": 39, "margin_x": 70,
              "card_y": 1300, "card_w": 744, "card_x": "center", "frame_style": "full"}
    out = run_node(
        "const [d,p,a]=DATA;const at=t=>TL.previewAt(d,p,a,t);"
        "OUT=[0,0.175,2,5.325,6,12,16,3.5,21.9].map(t=>{const r=at(t);return {t,seg:r.segIndex,src:r.srcTime,"
        "alpha:r.hook?r.hook.alpha:null,dark:r.hook?r.hook.dark:null,cue:r.cue?r.cue.text:null,cx:r.cx,"
        "title:r.title,geo:r.geometry}})", [doc, plan, aspect])
    by = {r["t"]: r for r in out}
    assert by[0]["alpha"] == pytest.approx(0, abs=1e-6)
    assert by[0.175]["alpha"] == pytest.approx(0.5)
    assert by[2]["alpha"] == pytest.approx(1) and by[2]["dark"] == "a:"
    assert by[5.325]["alpha"] == pytest.approx(0.5)
    assert by[6]["alpha"] is None
    # như bản render (subtitles.build_ass): lời và tiêu đề không hiện dưới thẻ hook
    assert by[2]["cue"] is None and by[2]["title"] == "" and by[6]["title"] == "T1"
    assert by[3.5]["cue"] is None and by[12]["cue"] == "hai"
    assert by[12]["seg"] == 1 and by[12]["src"] == pytest.approx(42) and by[12]["title"] == "T2"
    assert by[2]["seg"] == 0 and by[2]["src"] == pytest.approx(12)
    assert by[2]["cx"] == pytest.approx(0.3)  # trước keyframe thứ hai: giữ yên
    assert by[16]["cx"] == pytest.approx(0.5)  # chế độ center luôn giữa khung (như render.py)
    assert by[21.9]["seg"] == 1
    assert by[2]["geo"]["lyric_y"] == 835 and by[2]["geo"]["layout"] == "fill"
    # thẻ hook co lại khi video ngắn (0,4 × tổng), như editing.apply_edits
    short = run_node("const [d,p,a]=DATA;const r=TL.previewAt(d,p,a,3.9);OUT=r.hook&&r.hook.alpha",
                     [make_doc([(10, 20)]), plan, aspect])
    assert short == pytest.approx(0.1 / 0.35, abs=1e-3)


@needs_node
def test_preview_update_budget():
    segs = [(i * 30.0, i * 30.0 + 20.0) for i in range(8)]
    cues = [(i * 0.32, i * 0.32 + 0.3, f"lời {i}") for i in range(500)]
    doc = make_doc(segs, cues)
    plan = {"hook": {"start": 0, "end": 5.5}, "segments": [
        {"id": f"s{i + 1}", "clips": [{"src_in": a, "src_out": b, "crop": {"mode": "face", "cx": 0.5,
                                                                           "keys": [[k, 0.1 * (k % 9)] for k in range(20)]}}]}
        for i, (a, b) in enumerate(segs)]}
    aspect = {"ratio": "4:5", "w": 1080, "h": 1350, "layouts": ["fill", "stack"], "video_h": 716,
              "title_y": {"fill": 880}, "lyric_y": {"fill": 587}, "title_align": "center", "title_fs": 52,
              "sub_fs": 44, "lyric_fs": 38, "margin_x": 70, "card_y": 914, "card_w": 744, "card_x": "center",
              "frame_style": "compact"}
    ms = run_node(
        "const [d,p,a]=DATA;const N=10000;for(let i=0;i<500;i++)TL.previewAt(d,p,a,i*0.3);"
        "const t0=process.hrtime.bigint();let n=0;"
        "for(let i=0;i<N;i++){const r=TL.previewAt(d,p,a,(i*0.0161)%160);if(r.cue)n++}"
        "OUT=Number(process.hrtime.bigint()-t0)/1e6/N", [doc, plan, aspect])
    assert ms < 16


def test_html_has_single_script_and_no_external_assets():
    html = HTML.read_text(encoding="utf-8")
    assert not re.search(r"<script[^>]*\ssrc=", html, re.I)
    assert not re.search(r"<link\b", html, re.I)
    assert "@import" not in html
    assert not re.search(r"""(src|href)\s*=\s*["']?(https?:)?//""", html, re.I)
    assert not re.search(r"url\(\s*['\"]?(https?:)?//", html, re.I)
    core = core_src()
    for bad in ("fetch(", "XMLHttpRequest", "document.", "window.location", "innerHTML"):
        assert bad not in core, bad
    # mọi script đều nội tuyến: lõi + ứng dụng
    assert len(re.findall(r"<script\b", html)) == 2


# ---- fix round 1: kiểm nốt/chữ, chọn lời theo danh tính, hàng đợi tuần tự ----
NC = {"kind": "notcao", "window": {"start": 0, "end": 30}, "events": [{"start": 1, "end": 2, "midi": 60}],
      "lines": [], "hook": "", "callout": "", "song": "", "artist": "", "brand": "", "caption": "", "hashtags": []}


@needs_node
def test_notcao_note_and_text_validation():
    out = run_node(
        "const err=v=>TL.applyOp(DATA,{type:'field',path:'events',value:v}).error;"
        "OUT={empty:err([{start:1,end:2,midi:TL.num('')}]),blank:TL.num('  '),zero:TL.num('0'),"
        "rev:err([{start:2,end:1,midi:60}]),short:err([{start:1,end:1.1,midi:60}]),lo:err([{start:1,end:2,midi:35}]),"
        "hi:err([{start:1,end:2,midi:97}]),none:err([]),ok:err([{start:1,end:1.2,midi:96}]),"
        "callout:TL.applyOp(DATA,{type:'field',path:'callout',value:'x'.repeat(61)}).error,"
        "callout60:TL.applyOp(DATA,{type:'field',path:'callout',value:'x'.repeat(60)}).error}", NC)
    assert "ô trống" in out["empty"] and out["blank"] is None and out["zero"] == 0  # NaN -> null qua JSON
    assert "kết thúc phải sau" in out["rev"] and "0.2" in out["short"]
    assert "36..96" in out["lo"] and "36..96" in out["hi"] and "1 đến 200" in out["none"]
    assert out["ok"] is None and "tối đa 60" in out["callout"] and out["callout60"] is None


@needs_node
def test_cue_selection_follows_identity():
    doc = make_doc([(10, 20), (40, 52)], [(1, 3, "a"), (5, 7, "b"), (12, 15, "c")])
    out = run_node(
        "const ctx={srcDur:100};const m=r=>({map:r.cueMap,add:r.newCue,t:r.doc.cues.map(c=>c.text),"
        "keys:r.doc.cues.some(c=>'_k' in c)});"
        "OUT={move:m(TL.applyOp(DATA,{type:'cueMove',i:0,start:8},ctx)),"
        "del:m(TL.applyOp(DATA,{type:'cueDel',i:0},ctx)),"
        "add:m(TL.applyOp(DATA,{type:'cueAdd',at:3.5},ctx)),"
        "reorder:m(TL.applyOp(DATA,{type:'move',id:'s2',index:0},ctx)),"
        "trim:m(TL.applyOp(DATA,{type:'trim',id:'s1',edge:'in',to:14},ctx)),"
        "err:TL.applyOp(DATA,{type:'cueMove',i:0,start:99},ctx).cueMap??null}", doc)
    assert out["move"]["t"] == ["b", "a", "c"] and out["move"]["map"] == {"0": 1, "1": 0, "2": 2}
    assert out["del"]["map"] == {"1": 0, "2": 1}
    assert out["add"]["t"][out["add"]["add"]] == "Lời mới" and out["add"]["map"] == {"0": 0, "1": 2, "2": 3}
    assert out["reorder"]["t"] == ["c", "a", "b"] and out["reorder"]["map"] == {"0": 1, "1": 2, "2": 0}
    assert out["trim"]["t"] == ["b", "c"] and out["trim"]["map"] == {"1": 0, "2": 1}  # "a" bị cắt: không còn khoá
    assert not any(out[k]["keys"] for k in ("move", "del", "add", "reorder", "trim"))  # khoá nội bộ không lọt ra
    assert out["err"] is None


@needs_node
def test_serial_queue_orders_and_isolates_errors():
    out = run_node(
        "WAIT=(async()=>{const Q=TL.makeQueue(),log=[];const wait=ms=>new Promise(r=>setTimeout(r,ms));"
        "const a=Q.run(async()=>{log.push('a0');await wait(30);log.push('a1');return 1});"
        "const b=Q.run(async()=>{log.push('b0');throw new Error('x')});"
        "const c=Q.run(async()=>{log.push('c0');await wait(5);log.push('c1');return 3});"
        "const size=Q.size();const r=await Promise.allSettled([a,b,c]);await Q.idle();"
        "OUT={log,size,after:Q.size(),r:r.map(x=>x.status)}})()", None)
    assert out["log"] == ["a0", "a1", "b0", "c0", "c1"]
    assert out["size"] == 3 and out["after"] == 0 and out["r"] == ["fulfilled", "rejected", "fulfilled"]


@needs_node
def test_previewat_hides_title_and_cue_under_hook_like_render():
    """Cue vắt qua cuối thẻ hook hiện từ lúc thẻ tắt nếu còn ≥0,3 s; còn ít hơn thì bỏ (cùng luật build_ass)."""
    doc = make_doc([(10, 20), (40, 52)], [(4.0, 6.0, "vắt"), (8, 9, "sau")])
    plan = {"hook": {"start": 0, "end": 5.5}, "segments": []}
    aspect = {"ratio": "9:16", "w": 1080, "h": 1920, "layouts": ["fill"], "video_h": 1020,
              "title_y": {"fill": 1250}, "lyric_y": {"fill": 835}, "title_align": "center", "title_fs": 58,
              "sub_fs": 52, "lyric_fs": 39, "margin_x": 70, "card_y": 1300, "card_w": 744, "card_x": "center",
              "frame_style": "full"}
    at = "const [d,p,a]=DATA;OUT=[4.5,5.6,8.5].map(t=>{const r=TL.previewAt(d,p,a,t);" \
         "return [r.cue?r.cue.text:null,r.title,!!r.hook]})"
    out = run_node(at, [doc, plan, aspect])
    assert out == [[None, "", True], ["vắt", "T1", False], ["sau", "T1", False]]
    short = {**doc, "cues": [{"start": 5.0, "end": 5.7, "text": "ngắn"}]}  # chỉ còn 0,2 s sau thẻ: render bỏ
    assert run_node(at, [short, plan, aspect])[1] == [None, "T1", False]
    doc["hook"] = {"dark": "", "highlight": ""}  # không có thẻ: hiện ngay từ đầu
    out = run_node("const [d,p,a]=DATA;const r=TL.previewAt(d,p,a,4.5);OUT=[r.cue&&r.cue.text,r.title]",
                   [doc, plan, aspect])
    assert out == ["vắt", "T1"]
