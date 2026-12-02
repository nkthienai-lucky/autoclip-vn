"""Dọn kho artifact + thư mục kết quả cũ (LRU) và di trú dữ liệu cũ. Không phụ thuộc studio app (import db khi cần)."""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import time
from pathlib import Path

from .store import Store, import_legacy, source_fingerprint

RECENT_S = 30 * 60  # artifact vừa chạm trong 30 phút: không bao giờ xoá
TMP_AGE_S = 3600  # thư mục/file dở dang quá 1 giờ thì được thu dọn bất kể ngân sách
_TMP_RE = re.compile(r"(^\.tmp-)|(\.part(\.|$))")
ACTIVE = ("running", "queued")


class Plan(list):
    """list[Path] nhớ hai gốc để `apply` kiểm tra đường dẫn (chống xoá ngoài kho)."""

    store_root: Path | None = None
    out_root: Path | None = None


def _size(p: Path) -> int:
    """Tổng dung lượng, không đi theo symlink (symlink chỉ tính chính nó)."""
    try:
        st = p.lstat()
    except OSError:
        return 0
    if not os.path.isdir(p) or os.path.islink(p):
        return st.st_size if not os.path.islink(p) else 0
    total = 0
    for dp, dns, fns in os.walk(p, followlinks=False):
        for n in fns + dns:
            try:
                s = os.lstat(os.path.join(dp, n))
            except OSError:
                continue
            if not os.path.isdir(os.path.join(dp, n)) or os.path.islink(os.path.join(dp, n)):
                total += 0 if os.path.islink(os.path.join(dp, n)) else s.st_size
    return total


def _max_mtime(p: Path) -> float:
    try:
        m = p.lstat().st_mtime
    except OSError:
        return 0.0
    if os.path.isdir(p) and not os.path.islink(p):
        for dp, dns, fns in os.walk(p, followlinks=False):
            for n in fns + dns:
                try:
                    m = max(m, os.lstat(os.path.join(dp, n)).st_mtime)
                except OSError:
                    pass
    return m


def _last_access(p: Path, marker: str) -> float:
    """Lần dùng gần nhất: max(atime, mtime) của file dấu (manifest/video) nếu có, không thì của chính thư mục."""
    try:
        if os.path.islink(p):  # atime của symlink không đáng tin: chỉ dùng mtime
            return p.lstat().st_mtime
        else:
            mk = p / marker
            st = mk.stat() if mk.is_file() else p.lstat()
        return max(st.st_atime, st.st_mtime)
    except OSError:
        return 0.0


def _same_or_inside(p: Path, q: Path) -> bool:
    return p == q or q in p.parents


def _units(store_root: Path) -> list[tuple[Path, str]]:
    """(thư mục artifact, fp). Artifact = <fp>/<stage>/<key>; riêng <fp>/legacy là một đơn vị."""
    out: list[tuple[Path, str]] = []
    if not store_root.is_dir():
        return out
    for fp in sorted(store_root.iterdir()):
        if fp.name.startswith(".") or fp.is_symlink() or not fp.is_dir():
            continue
        for stage in sorted(fp.iterdir()):
            if stage.name.startswith("."):
                continue
            if stage.is_symlink() or stage.name == "legacy":
                out.append((stage, fp.name))
            elif stage.is_dir():
                for key in sorted(stage.iterdir()):
                    if not key.name.startswith("."):
                        out.append((key, fp.name))
    return out


def _tmps(root: Path) -> list[Path]:
    found: list[Path] = []
    if not root.is_dir():
        return found
    for dp, dns, fns in os.walk(root, followlinks=False):
        for n in list(dns):
            if _TMP_RE.search(n) and not os.path.islink(os.path.join(dp, n)):
                found.append(Path(dp) / n)
                dns.remove(n)
        found += [Path(dp) / n for n in fns if _TMP_RE.search(n)]
    return found


def _fp_of(path: Path, store_root: Path) -> str:
    try:
        return path.relative_to(store_root).parts[0]
    except (ValueError, IndexError):
        return ""


def _job_fp(source: str, result: dict | None) -> str | None:
    if result and isinstance(result.get("fp"), str):
        return result["fp"]
    try:
        p = Path(source)
        if p.is_file():
            return source_fingerprint(p)
    except (OSError, ValueError):
        pass
    return None


def active_from_conn(c: sqlite3.Connection) -> tuple[set[str], set[str], set[Path]]:
    """(fp của job running/queued, fp của job đang giữ lease, out_dir của job running/queued) từ bảng jobs/leases."""
    c.row_factory = sqlite3.Row
    busy: set[str] = set()
    leased: set[str] = set()
    outs: set[Path] = set()

    def res(row) -> dict | None:
        try:
            return json.loads(row["result"]) if row["result"] else None
        except ValueError:
            return None

    for r in c.execute("SELECT * FROM jobs WHERE status IN ('running','queued')"):
        fp = _job_fp(r["source"], res(r))
        if fp:
            busy.add(fp)
        if r["out_dir"]:
            outs.add(Path(r["out_dir"]))
    for r in c.execute("SELECT j.source AS source, j.result AS result FROM leases l JOIN jobs j ON j.id=l.job_id"):
        fp = _job_fp(r["source"], res(r))
        if fp:
            leased.add(fp)
    return busy, leased, outs


def plan(store_root: Path, out_root: Path, max_gb: float, max_days: int, *, protect: set[Path] | None = None,
         now: float | None = None, busy_fps: set[str] | None = None, leased_fps: set[str] | None = None,
         busy_out: set[Path] | None = None) -> Plan:
    """Danh sách đường dẫn cần xoá, cũ-truy-cập-nhất trước, tới khi ≤ max_gb và không còn gì quá max_days.

    busy_fps/leased_fps/busy_out=None: đọc từ studio.db (lỗi/không có DB -> rỗng). Test truyền trực tiếp.
    """
    store_root, out_root = Path(store_root), Path(out_root)
    now = time.time() if now is None else now
    if busy_fps is None or leased_fps is None or busy_out is None:
        try:
            from .studio import db

            b, l, o = active_from_conn(db.conn())
        except Exception:  # noqa: BLE001 - gc phải chạy được cả khi không có DB
            b, l, o = set(), set(), set()
        busy_fps = b if busy_fps is None else busy_fps
        leased_fps = l if leased_fps is None else leased_fps
        busy_out = o if busy_out is None else busy_out
    prot = {Path(os.path.abspath(p)) for p in (protect or set())} | {Path(os.path.abspath(p)) for p in busy_out}
    held = set(busy_fps) | set(leased_fps)

    def protected(p: Path) -> bool:
        ap = Path(os.path.abspath(p))
        return any(_same_or_inside(ap, q) or _same_or_inside(q, ap) for q in prot)

    cands: list[tuple[float, Path, int]] = []  # (truy cập, đường dẫn, bytes) - xoá được
    total = 0
    tmps: list[Path] = []
    for p in _tmps(store_root):
        if _fp_of(p, store_root) not in held and not protected(p) and now - _max_mtime(p) > TMP_AGE_S:
            tmps.append(p)
    tmp_set = set(tmps)

    def consider(p: Path, fp: str, marker: str) -> None:
        nonlocal total
        sz = _size(p)
        total += sz
        if fp in held or protected(p) or now - _max_mtime(p) < RECENT_S:
            return
        cands.append((_last_access(p, marker), p, sz))

    for p, fp in _units(store_root):
        consider(p, fp, "manifest.json")
    if out_root.is_dir():
        for p in sorted(out_root.iterdir()):
            if p.is_symlink() or (p.is_dir() and (p / "video.mp4").is_file() and not p.name.startswith(".")):
                consider(p, "", "video.mp4")

    total -= sum(_size(t) for t in tmps)
    budget = int(max_gb * (1 << 30)) if max_gb and max_gb > 0 else None
    limit_s = max_days * 86400 if max_days and max_days > 0 else None
    chosen: list[Path] = []
    if budget is not None or limit_s is not None:
        for acc, p, sz in sorted(cands, key=lambda t: (t[0], str(t[1]))):
            too_old = limit_s is not None and now - acc > limit_s
            over = budget is not None and total > budget
            if not (too_old or over):
                if limit_s is None:
                    break
                continue
            chosen.append(p)
            total -= sz
    result = Plan([t for t in tmps if not any(_same_or_inside(t, c) for c in chosen)] + chosen)
    result.store_root, result.out_root = store_root, out_root
    return result


def _under(p: Path, root: Path) -> bool:
    ap, ar = os.path.abspath(p), os.path.abspath(root)
    return ap != ar and os.path.commonpath([ap, ar]) == ar


def apply(plan: list[Path], *, store_root: Path | None = None, out_root: Path | None = None) -> dict:
    """Xoá các đường dẫn trong kế hoạch. ValueError (không xoá gì) nếu có đường dẫn ngoài hai gốc."""
    store_root = Path(store_root) if store_root else getattr(plan, "store_root", None)
    out_root = Path(out_root) if out_root else getattr(plan, "out_root", None)
    roots = [r for r in (store_root, out_root) if r]
    if not roots:
        raise ValueError("apply cần store_root/out_root để kiểm tra đường dẫn")
    for p in plan:
        if not any(_under(p, r) for r in roots):
            raise ValueError(f"từ chối xoá đường dẫn ngoài kho/kết quả: {p}")
    res = {"deleted": 0, "freed_bytes": 0, "errors": []}
    for p in map(Path, plan):
        p = Path(os.path.abspath(p))
        try:
            if not os.path.lexists(p):
                continue
            sz = _size(p)
            if os.path.islink(p) or not os.path.isdir(p):
                p.unlink()
            else:
                shutil.rmtree(p)
            res["deleted"] += 1
            res["freed_bytes"] += sz
            if store_root and _under(p, store_root):
                _prune_parents(p.parent, Path(os.path.abspath(store_root)))
        except OSError as e:
            res["errors"].append(f"{p}: {e}")
    return res


def _prune_parents(d: Path, root: Path) -> None:
    while d != root and root in d.parents:
        try:
            locks = d / ".locks"
            if locks.is_dir() and [x.name for x in d.iterdir()] == [".locks"]:
                shutil.rmtree(locks, ignore_errors=True)
            d.rmdir()
        except OSError:
            return
        d = d.parent


def migrate(work_root: Path, c: sqlite3.Connection) -> dict:
    """Nhập cache cũ work/<id>/ vào work/.store và gắn `runs` cho job đã xong chưa có runs. Idempotent."""
    work_root = Path(work_root)
    store = Store(work_root / ".store")
    dirs = files = 0
    if work_root.is_dir():
        for d in sorted(work_root.iterdir()):
            if d.name.startswith(".") or not d.is_dir():
                continue
            n = import_legacy(d, store)
            if any(d.glob("source.*")):
                dirs += 1
            files += n
    jobs = runs = 0
    c.row_factory = sqlite3.Row
    rows = c.execute("SELECT id,result,started,finished FROM jobs WHERE status='done' AND NOT EXISTS "
                     "(SELECT 1 FROM runs WHERE runs.job_id=jobs.id)").fetchall()
    for r in rows:
        try:
            timings = (json.loads(r["result"]) if r["result"] else {}).get("timings")
        except (ValueError, AttributeError):
            timings = None
        if not isinstance(timings, dict) or not timings:
            continue
        end = r["finished"] or time.time()
        t = r["started"] or end
        for stage, sec in timings.items():
            try:
                sec = float(sec)
            except (TypeError, ValueError):
                continue
            c.execute("INSERT INTO runs(job_id,stage,status,cached,started,finished,seconds) VALUES(?,?,?,?,?,?,?)",
                      (r["id"], str(stage), "done", 0, t, t + sec, sec))
            t += sec
            runs += 1
        jobs += 1
    c.commit()
    return {"legacy_dirs": dirs, "files": files, "jobs": jobs, "runs": runs}
