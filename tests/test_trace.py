import threading

import pytest

from autoclip_vn import trace
from autoclip_vn.trace import StageEvent, Tracer


def test_threads_have_independent_tracers():
    out = {}

    def work(name):
        t = Tracer()
        trace.use(t)
        with trace.current().stage(name):
            pass
        out[name] = dict(t.timings)

    ths = [threading.Thread(target=work, args=(n,)) for n in ("a", "b")]
    [x.start() for x in ths]
    [x.join() for x in ths]
    assert set(out["a"]) == {"a"} and set(out["b"]) == {"b"}


def test_error_event_then_reraise():
    ev = []
    t = Tracer(sink=ev.append)
    with pytest.raises(ValueError):
        with t.stage("x"):
            raise ValueError("boom")
    assert [e.status for e in ev] == ["start", "error"]
    assert isinstance(ev[0], StageEvent)


def test_progress_and_cap():
    t = Tracer(plan=["a", "b", "c", "d"])
    assert t.progress() == 0.0
    for n in "ab":
        with t.stage(n):
            pass
    assert t.progress() == 0.5
    for n in "cd":
        with t.stage(n):
            pass
    assert t.progress() == 0.97


def test_cached_counts_with_zero_time():
    ev = []
    t = Tracer(sink=ev.append, plan=["x", "y"])
    t.cached("x")
    assert t.timings["x"] == 0 and t.progress() == 0.5
    assert ev[-1].status == "cached"


def test_repeated_stage_accumulates():
    t = Tracer(plan=["a", "b"])
    with t.stage("a"):
        pass
    with t.stage("a"):
        pass
    assert t.progress() == 0.5


def test_runner_stage_tables_use_known_names():
    from autoclip_vn.studio.runner import STAGES

    assert set(STAGES) == {"chorus", "single", "notcao", "rerender", "export", "analyze"}
    assert STAGES["notcao"][-1] == "12_qa_bia" and "7b_do_lai_chinh_xac" in STAGES["notcao"]
    assert STAGES["analyze"] == STAGES["chorus"][:4]
