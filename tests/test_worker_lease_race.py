"""Worker._leases() must hand out exactly one LeaseClient, even when the worker
thread and another thread ask for it at the same time.

Regression test for a race seen in CI: the background loop's first
``self._leases().reap()`` and a caller on the main thread both saw
``_lease_client is None``, each built a LeaseClient, and the loser's client was
overwritten without being closed, so stop() closed only the surviving client.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from autoclip_vn import settings
from autoclip_vn.sched import LeaseClient
from autoclip_vn.studio import worker as worker_mod


class SlowLeaseClient(LeaseClient):
    """Widens the check-then-create window so the race is deterministic."""

    def __init__(self, *args, **kwargs) -> None:
        time.sleep(0.2)
        super().__init__(*args, **kwargs)


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(worker_mod, "LeaseClient", SlowLeaseClient)
    return tmp_path


def test_concurrent_leases_calls_share_one_client(data_dir: Path) -> None:
    w = worker_mod.Worker()
    n = 8
    barrier = threading.Barrier(n)
    got: list[LeaseClient] = []
    got_lock = threading.Lock()

    def call() -> None:
        barrier.wait()
        c = w._leases()
        with got_lock:
            got.append(c)

    threads = [threading.Thread(target=call, daemon=True) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not any(t.is_alive() for t in threads)

    assert len(got) == n
    assert len({id(c) for c in got}) == 1, "every caller must get the same LeaseClient"
    assert got[0] is w._lease_client


def test_stop_closes_the_only_client(data_dir: Path) -> None:
    w = worker_mod.Worker()
    clients: list[LeaseClient] = []

    def call() -> None:
        clients.append(w._leases())

    threads = [threading.Thread(target=call, daemon=True) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not any(t.is_alive() for t in threads)
    assert len(clients) == 4
    assert len({id(c) for c in clients}) == 1

    w.stop()
    assert w._lease_client is None
    for c in clients:
        assert c._conns == [], "no LeaseClient may keep an open connection after stop()"
