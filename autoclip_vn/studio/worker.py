"""Hàng đợi: lấy job từ DB, chạy tiến trình con, đọc tiến độ từ stdout."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback

from .. import settings
from ..config import ROOT
from ..sched import LeaseClient
from . import db


def auto_max_jobs() -> int:
    """Số job song song tự động: có GPU -> min(4, nhân//4); không GPU -> min(2, nhân//8); tối thiểu 1."""
    from .. import config

    cores = os.cpu_count() or 1
    try:
        gpu = config.torch_device() == "cuda"
    except Exception:  # noqa: BLE001
        gpu = False
    return max(1, min(4, cores // 4) if gpu else min(2, cores // 8))


def max_jobs() -> int:
    try:
        n = int(settings.load()["max_jobs"])
    except (TypeError, ValueError, KeyError):
        return 1
    return auto_max_jobs() if n <= 0 else min(8, n)


class Worker:
    def __init__(self) -> None:
        self.procs: dict[int, subprocess.Popen] = {}
        self.canceled: set[int] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lockfd = None

    def _acquire_instance_lock(self) -> None:
        """Chỉ một server dùng một thư mục dữ liệu (tránh reset_orphans giết job của server kia)."""
        settings.DATA.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = open(settings.DATA / "server.lock", "w")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            fd.close()
            raise RuntimeError(f"Đã có server khác đang dùng thư mục dữ liệu {settings.DATA}") from e
        self._lockfd = fd

    def start(self) -> None:
        self._acquire_instance_lock()
        self._stop.clear()
        db.reset_orphans()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="job-worker")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        for jid in list(self.procs):
            self.cancel(jid)
        if self._lockfd:
            self._lockfd.close()

    def cancel(self, job_id: int) -> bool:
        p = self.procs.get(job_id)
        if p and p.poll() is None:
            self.canceled.add(job_id)
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            return True
        job = db.get(job_id)
        if job and job["status"] == "queued":
            # Chỉ huỷ nếu vẫn còn queued (worker có thể vừa nhận job này).
            with db._lock:
                cur = db.conn().execute("UPDATE jobs SET status='canceled', finished=? WHERE id=? AND status='queued'",
                                        (time.time(), job_id))
                db.conn().commit()
            if cur.rowcount == 1:
                return True
            return self.cancel(job_id) if job_id in self.procs else False
        return False

    def _loop(self) -> None:
        last_reap = time.monotonic() - 5.0
        while not self._stop.is_set():
            try:
                now = time.monotonic()
                if now - last_reap >= 5.0:
                    last_reap = now
                    LeaseClient(settings.DATA / "studio.db").reap()
                free = max_jobs() - len(self.procs)
                if free > 0:
                    for job in db.queued(free + 8):
                        if free <= 0:
                            break
                        # Không chạy hai job trên cùng một thư mục kết quả (rerender/export/xoá chồng nhau).
                        if job["out_dir"] and db.out_dir_busy(job["out_dir"], exclude=job["id"]):
                            continue
                        if self._launch(job):
                            free -= 1
            except Exception:  # noqa: BLE001  vòng lặp không được chết vì một lỗi
                traceback.print_exc()
            self._stop.wait(1.0)

    def _launch(self, job: dict) -> bool:
        jid = job["id"]
        if not db.claim(jid):  # đã bị huỷ giữa chừng
            return False
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        cfg = settings.load()
        try:
            threads = int(cfg["cpu_threads"])
        except (TypeError, ValueError):
            threads = 0
        if threads > 0:
            env.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
                       AUTOCLIP_CPU_THREADS=str(threads))
        else:
            mj = max_jobs()
            if mj > 1:
                cap = str(max(1, ((os.cpu_count() or 2) - 1) // mj))
                env.update(OMP_NUM_THREADS=cap, MKL_NUM_THREADS=cap, OPENBLAS_NUM_THREADS=cap)
        if cfg["device"] == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""  # ép CPU toàn bộ (Whisper, Demucs, CREPE, NVENC)
        try:
            proc = subprocess.Popen([sys.executable, "-m", "autoclip_vn.studio.runner", str(jid)], cwd=ROOT, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                                    start_new_session=True)
        except OSError as e:
            db.update(jid, status="failed", error=f"Không chạy được tiến trình: {e}", finished=time.time())
            return False
        self.procs[jid] = proc
        db.update(jid, pid=proc.pid)
        threading.Thread(target=self._pump, args=(job, proc), daemon=True, name=f"job-{jid}").start()
        return True

    def _pump(self, job: dict, proc: subprocess.Popen) -> None:
        jid = job["id"]
        marks, result, error, last_stat = 0, None, "", 0.0
        try:
            with open(db.log_path(jid), "w", encoding="utf-8") as log:
                assert proc.stdout is not None
                for line in proc.stdout:
                    line = line.rstrip("\n")
                    try:
                        if line.startswith("@@STAGE "):
                            st = json.loads(line[8:])
                            progress = min(0.97, float(st["progress"]))
                            if st.get("status", "done") != "start":
                                marks += 1
                                log.write(f"[stage] {st['name']} {st['sec']}s\n")
                            db.update(jid, stage=st["name"], marks=marks, progress=progress)
                            continue
                        if line.startswith("@@RESULT "):
                            result = json.loads(line[9:])
                            continue
                        if line.startswith("@@ERROR "):
                            error = str(json.loads(line[8:]))
                            continue
                    except (ValueError, KeyError, TypeError):
                        log.write("[bỏ qua dòng tiến độ hỏng] " + line[:200] + "\n")
                        continue
                    if line.startswith("frame=") or "\r" in line:
                        if time.time() - last_stat > 2:  # ffmpeg -stats rất dày, chỉ ghi thưa
                            log.write(line[-120:] + "\n")
                            last_stat = time.time()
                    else:
                        log.write(line + "\n")
                    log.flush()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, OSError):
                pass
            error = error or "Lỗi nội bộ khi đọc tiến trình"
        finally:
            try:
                code = proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    pass
                code = proc.wait()
            self.procs.pop(jid, None)
            try:
                LeaseClient(settings.DATA / "studio.db").reap()
            except Exception:  # noqa: BLE001
                traceback.print_exc()
            try:
                if jid in self.canceled:
                    self.canceled.discard(jid)
                    db.update(jid, status="canceled", finished=time.time(), error="Đã huỷ")
                elif code == 0 and result is not None:
                    db.update(jid, status="done", progress=1.0, stage="xong", result=result,
                              title=result.get("title", ""), out_dir=result.get("out_dir") or job["out_dir"],
                              finished=time.time())
                else:
                    db.update(jid, status="failed", error=error or f"Tiến trình thoát với mã {code}",
                              finished=time.time())
            except Exception:  # noqa: BLE001
                traceback.print_exc()
