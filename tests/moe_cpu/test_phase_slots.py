"""CPU-only regression tests for the shared MoE handoff bank."""
from types import SimpleNamespace

import pytest
import torch

from exllamav3.model import moe_cpu_host as mh
from exllamav3.model.config import InferParams

pytestmark = pytest.mark.nogpu


def make_host(prefill = None, decode = None):
    params = InferParams()
    params.moe_cpu_prefill_slots = prefill
    params.moe_cpu_decode_slots = decode
    return mh.MoeCpuHost(SimpleNamespace(directory = ".", infer_params = params))


@pytest.mark.parametrize("prefill,decode,expected", [
    (None, None, (3, 3, 3)), (None, 1, (3, 1, 3)), (8, None, (8, 3, 8)),
    (8, 4, (8, 4, 8)), (2, 6, (2, 6, 6)),
])
def test_independent_slot_defaults(monkeypatch, prefill, decode, expected):
    monkeypatch.setattr(mh.TUNING, "num_slots", 3)
    host = make_host(prefill, decode)
    assert (host.prefill_slots, host.decode_slots, host.num_slots) == expected


@pytest.mark.parametrize("value", [0, 9, True, 1.5])
def test_invalid_slots(value):
    with pytest.raises(ValueError, match = "moe_cpu_prefill_slots"):
        make_host(value, 4)
    with pytest.raises(ValueError, match = "moe_cpu_decode_slots"):
        make_host(4, value)


def setup_slots(host, total_rows):
    host.stream_min_rows = 8
    host.cap_rows = 1
    host.next_slot = host.num_slots - 1
    host.v_jobs_head = [0]
    host.v_jobs_tail = [0]
    host.v_jobs = [[0] * (mh.MOE_JOB_SEQ_HI + 1) for _ in range(total_rows)]
    host.gpu_base_ptr = 0
    host.slots = [
        dict(x = torch.empty(1, 1), sel = torch.empty(1, 1), w = torch.empty(1, 1),
             consumed = i, data_ready = i) for i in range(host.num_slots)
    ]


@pytest.mark.parametrize("prefill,decode,rows,tail,width", [
    (8, 4, 7, False, 4), (8, 4, 7, True, 8), (2, 8, 9, False, 2),
    (1, 4, 9, True, 1), (4, 4, 9, False, 4),
])
def test_collect_before_reuse(monkeypatch, prefill, decode, rows, tail, width):
    host = make_host(prefill, decode)
    setup_slots(host, rows)
    live = {}
    def issue(slot, seq):
        assert slot < width and slot not in live
        live[slot] = seq

    def collect(job, *args):
        seq, slot = job[:2]
        assert live.pop(slot) == seq

    monkeypatch.setattr(host, "_collect_one", collect)
    monkeypatch.setattr(mh.ext, "exl3_moe_flag_write", issue)
    monkeypatch.setattr(mh.ext, "exl3_moe_flag_wait", lambda *args: None)
    x = torch.ones(rows, 1)
    jobs, _ = host._issue_compute(0, x, x, x, dict(hi = 1, ho = 1, topk = 1),
                                 x, 1, streamed_tail = tail)
    assert len(live) == len(jobs) == min(rows, width)
    assert host.seq == rows


def test_fused_decode_wraps_prefill_cursor(monkeypatch):
    host = make_host(8, 4)
    host.next_slot = 7
    host.seq = 8
    host.slot_last_seq = list(range(1, 9))
    host.base_ptr = host.gpu_base_ptr = 0
    host.specs = [dict(hi = 1, ho = 1, topk = 1)]
    host.dev_count = {}
    host.slots = [
        dict(sel_dev = i, x_dev = i, w_dev = i, data_ready = i, consumed = i)
        for i in range(8)
    ]
    calls = []

    def issue(*args):
        calls.append(args)
        return True

    monkeypatch.setattr(mh.ext, "exl3_moe_split_issue_fused", issue)
    x = torch.ones(1, 1)
    handle = host.submit_issue_fused(0, x, x.int(), x, None, None, 0)
    assert len(calls) == 1
    assert calls[0][5:7] == (3, 4)  # Slot and its previous sequence.
    assert handle[:2] == (9, 3)
    assert host.next_slot == 0
    assert host.slot_last_seq == [1, 2, 3, 9, 5, 6, 7, 8]


def test_shared_consumption_flags_across_phase_changes(monkeypatch):
    host = make_host(8, 4)
    setup_slots(host, 20)
    host.next_slot = 0
    consumed = {}
    waits = []

    def wait(slot, seq, abort):
        assert consumed[slot] == seq
        waits.append((slot, seq))

    def collect(job, *args):
        seq, slot = job[:2]
        consumed[slot] = seq

    monkeypatch.setattr(mh.ext, "exl3_moe_flag_wait", wait)
    monkeypatch.setattr(mh.ext, "exl3_moe_flag_write", lambda *args: None)
    monkeypatch.setattr(host, "_collect_one", collect)
    for rows in (8, 4, 8):
        x = torch.ones(rows, 1)
        jobs, tmp = host._issue_compute(0, x, x, x, dict(hi = 1, ho = 1, topk = 1), x, 1)
        assert [job[1] for job in jobs] == list(range(rows))
        host._collect_compute(jobs, x, tmp, 1)

    # Decode reuses the first four slots. The second prefill must wait for
    # decode on slots 0..3 and the original prefill on slots 4..7.
    assert waits == [(i, i + 1) for i in range(4)] + [
        (i, i + 9 if i < 4 else i + 1) for i in range(8)
    ]
    assert host.slot_last_seq == list(range(13, 21))


def test_early_collect_stream_ordering(monkeypatch):
    from contextlib import contextmanager

    host = make_host(4, 4)
    setup_slots(host, 6)
    host.next_slot = 0
    trace = []

    class FakeStream:
        def __init__(self, name):
            self.name = name

        def wait_event(self, ev):
            trace.append(("wait_event", self.name, ev.name))

    class FakeEvent:
        def __init__(self, name):
            self.name = name

        def record(self, stream):
            trace.append(("record", self.name, stream.name))

    comp = FakeStream("compute")
    coll = FakeStream("collect")
    cur = [comp]

    @contextmanager
    def use_stream(s):
        prev = cur[0]
        cur[0] = s
        try:
            yield
        finally:
            cur[0] = prev

    monkeypatch.setattr(mh.torch.cuda, "current_stream", lambda: cur[0])
    monkeypatch.setattr(mh.torch.cuda, "stream", use_stream)
    monkeypatch.setattr(
        mh.ext, "exl3_moe_flag_wait",
        lambda slot, seq, abort: trace.append(("wait_consumed", cur[0].name, slot, seq)),
    )
    monkeypatch.setattr(
        mh.ext, "exl3_moe_flag_write",
        lambda slot, seq: trace.append(("data_ready", cur[0].name, slot, seq)),
    )
    monkeypatch.setattr(
        host, "_collect_one",
        lambda job, *args: trace.append(("collect", cur[0].name, job[1], job[0])),
    )

    x = torch.ones(6, 1)
    alloc_ev, ready_ev = FakeEvent("alloc"), FakeEvent("ready")
    jobs, _ = host._issue_compute(
        0, x, x, x, dict(hi = 1, ho = 1, topk = 1), x, 1,
        streamed_tail = True, collect_stream = coll, alloc_ev = alloc_ev, ready_ev = ready_ev,
    )
    assert jobs == []
    # Allocation guard must precede every issue/collect so no cross-stream cycle can form.
    assert trace[:2] == [("record", "alloc", "compute"), ("wait_event", "collect", "alloc")]
    # Every job is issued on compute and immediately collected on collect, including slot reuse.
    assert ("collect", "collect", 0, 1) in trace
    assert trace.index(("collect", "collect", 0, 1)) < trace.index(("wait_consumed", "compute", 0, 1))
    assert trace[-1] == ("record", "ready", "collect")
