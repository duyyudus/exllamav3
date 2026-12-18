"""Unit tests for H5 (PLE decode disk prefetch), H6 (promote-on-miss prior & cold-first
demotion tie-break), H7 (AsyncGenerator worker-thread offload, shutdown ordering, and
per-job mutator error isolation), and ROCm MQA prefill kernel signature compatibility."""
from __future__ import annotations

import asyncio
import inspect
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from exllamav3.generator.async_generator import AsyncGenerator, AsyncJob, _CANCELLED_SENTINEL
from exllamav3.modules import block_sparse_mlp_cpu as bcpu
from exllamav3.modules import ple as ple_mod
from exllamav3.modules.attention_fn import dsa_mqa, dsa_triton
from exllamav3.modules.ngram_embedding import NGramEmbedding
from exllamav3.modules.row_table import RowTable, _PinSet


# ---------------------------------------------------------------------------
# H5: PLELayer decode-time disk prefetch & RowTable ready-pin selection
# ---------------------------------------------------------------------------

def test_h5_ngram_prefetch_threshold_override():
    emb = NGramEmbedding.__new__(NGramEmbedding)
    emb.context_len = 2
    emb.num_heads = 8
    emb.table = MagicMock()
    emb.table.on_disk = True

    hist_decode = torch.zeros((4, 4), dtype = torch.long)  # bsz=4, seq=2 -> n=8
    # Default threshold (256) ignores decode-sized inputs (preserves test_ngram_prefetch contract)
    emb.prefetch(hist_decode)
    emb.table.prefetch.assert_not_called()

    # Explicit min_tokens=1 queues the prefetch
    emb.prefetch(hist_decode, min_tokens = 1)
    emb.table.prefetch.assert_called_once()
    args, kwargs = emb.table.prefetch.call_args
    assert torch.equal(args[0], hist_decode)
    assert args[1] == 8 * 8
    assert kwargs == {"speculative": False}


@pytest.mark.parametrize("on_disk,n_rows,flag,bsz,seq,expect_min_tokens", [
    (True, 10_000_000, True, 2, 2, 1),       # bsz>=2 large on-disk -> decode prefetch active
    (True, 10_000_000, True, 1, 6, None),    # bsz==1 decode -> untouched (zero b1 contention)
    (True, 10_000_000, True, 1, 128, 1),     # bsz==1 short follow-up prefill (n>=64) -> prefetch active
    (True, 1000, True, 4, 2, None),          # small on-disk stub -> default threshold (256)
    (False, 10_000_000, True, 4, 2, None),   # RAM table -> default threshold
    (True, 10_000_000, False, 4, 2, None),   # env toggle disabled -> default threshold
])
def test_h5_ple_prefetch_policy(monkeypatch, on_disk, n_rows, flag, bsz, seq, expect_min_tokens):
    monkeypatch.setattr(ple_mod, "_ple_decode_prefetch", flag)
    monkeypatch.setattr(ple_mod, "_ple_decode_prefetch_min_bytes", 256 << 20)

    layer = ple_mod.PLELayer.__new__(ple_mod.PLELayer)
    layer.mm_token_id = None
    layer.token_map = None
    fake_table = SimpleNamespace(on_disk = on_disk, num_rows = n_rows, row_words = 128, row_dtype = torch.int16)
    calls = []
    layer.ple_embedding = SimpleNamespace(
        table = fake_table,
        context_len = 2,
        eos_token_id = 0,
        prefetch = lambda hist, *, speculative = False, min_tokens = None: calls.append(
            (hist.shape, speculative, min_tokens)
        ),
    )

    ids = torch.zeros((bsz, seq), dtype = torch.long)
    hist = layer.prefetch(ids, {"position": 0})
    assert hist.shape == (bsz, seq + 2)
    assert calls == [((bsz, seq + 2), False, expect_min_tokens)]


def test_h5_row_table_acquire_pin_prefers_ready_event():
    rt = RowTable("k", ["k"])
    rt.row_words = 4
    rt.row_dtype = torch.int16

    busy_pin = _PinSet()
    busy_pin.held = False
    busy_pin.event = SimpleNamespace(query = lambda: False)
    busy_pin.uids = torch.empty(16, dtype = torch.int64)
    busy_pin.packed = torch.empty((16, 4), dtype = torch.int16)
    busy_pin.inverse = torch.empty(16, dtype = torch.int64)
    busy_pin.heads = torch.empty(16, dtype = torch.int32)

    ready_pin = _PinSet()
    ready_pin.held = False
    ready_pin.event = SimpleNamespace(query = lambda: True)
    ready_pin.uids = torch.empty(16, dtype = torch.int64)
    ready_pin.packed = torch.empty((16, 4), dtype = torch.int16)
    ready_pin.inverse = torch.empty(16, dtype = torch.int64)
    ready_pin.heads = torch.empty(16, dtype = torch.int32)

    rt._pins = [busy_pin, ready_pin]
    chosen = rt._acquire_pin(8)
    assert chosen is ready_pin
    assert ready_pin.held and not busy_pin.held


# ---------------------------------------------------------------------------
# H6: Promote-on-miss cold-first tie-break, prior seeding, prefill snap skip
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA required for _PromoteState")
def test_h6_cold_first_demotion_tie_break():
    dev = torch.device("cuda:0")
    E = 10
    first = 7     # GPU slots 0..6, spares=2 -> initial residents r=0..4, cpu r=5..9
    spares = 2

    class DummyHost:
        stream_min_rows = 32
        def __init__(self):
            self.promos = []
            self.demos = []
            self._stream = torch.cuda.Stream(device = dev)
        def promo_stream(self, d):
            return self._stream
        def promote_ready(self, layer_idx, c):
            return True
        def promote_expert(self, layer_idx, c, linears):
            self.promos.append((layer_idx, c))
            ev = torch.cuda.Event()
            ev.record(self._stream)
            return ev
        def demote_expert(self, layer_idx, c, linears):
            self.demos.append((layer_idx, c))
            ev = torch.cuda.Event()
            ev.record(self._stream)
            return ev

    host = DummyHost()
    mp = [r if r < first - spares else first + (r - (first - spares)) for r in range(E)]
    dummy_lin = SimpleNamespace(inner = SimpleNamespace())
    mod = SimpleNamespace(
        device = dev,
        num_experts = E,
        cpu_split_first = first,
        cpu_layer_idx = 0,
        cpu_host = host,
        gated = False,
        gates = None,
        ups = [dummy_lin] * first,
        downs = [dummy_lin] * first,
        _split_spares = spares,
        _split_mp = list(mp),
        _split_map = torch.tensor(mp, dtype = torch.long, device = dev),
        _split_hist = torch.zeros(E, dtype = torch.float, device = dev),
        _split_free_gpu = list(range(first - spares, first)),
        _split_free_cpu = [0, 1],   # 2 free CPU slots -> tests k > 1 tie-break order too
        _split_pending = [],
        _split_promo_n = 0,
        _split_demo_n = 0,
        _split_step_count = 0,
    )
    ip = SimpleNamespace()

    # Step 1 (decode): takes initial snap
    bcpu._split_promote_step(ip, [mod], rows = 4)

    # Step 2 (decode): all residents r=0..4 are quiet and tied at 0.0.
    # Cold-first tie-break must demote r=4 then r=3 (highest indices), NOT r=0, r=1 (hottest)!
    bcpu._split_promote_step(ip, [mod], rows = 4)
    demoted = [t["r"] for t in mod._split_pending if t["kind"] == "d"]
    assert demoted == [4, 3], f"Expected coldest residents [4, 3], got {demoted}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA required for cpu_post_load")
def test_h6_prior_seeding_preserves_zero_floor_and_protects_hot(monkeypatch):
    monkeypatch.setattr(bcpu, "_PROMOTE_PRIOR", True)
    monkeypatch.setattr(bcpu, "_PROMOTE_PRIOR_CAP", 8.0)

    # Simulate a loaded module with hot-to-cold seed counts where even the boundary resident is > 0
    # (like GLM-5.3-Flash where p75=5.16)
    seed = [90.0, 20.0, 10.0, 6.0, 5.0, 4.0, 3.0, 1.0, 0.5, 0.0]
    first = 7
    spares = 2
    res_end = first - spares  # 5 residents: indices 0..4, boundary seed[4] = 5.0

    class _InferParams:
        pass

    m = bcpu.BlockSparseMLP_CPU()
    m.device = torch.device("cuda:0")
    m.num_experts = 10
    m.cpu_split_first = first
    m._split_perm = None
    m._split_dynamic = True
    m._split_spares = spares
    m._split_seed_counts = seed
    m.cpu_component = "text"
    m.config = SimpleNamespace(infer_params = _InferParams())

    m.cpu_post_load()
    hist = m._split_hist.cpu().tolist()
    # Resident 0 (90 - 5 = 85 -> capped at 8.0), resident 3 (6 - 5 = 1.0), boundary resident 4 = 0.0
    assert hist[0] == pytest.approx(8.0)
    assert hist[1] == pytest.approx(8.0)
    assert hist[2] == pytest.approx(5.0)
    assert hist[3] == pytest.approx(1.0)
    assert hist[4] == pytest.approx(0.0)
    # Spares & CPU tail must start at 0.0
    assert all(v == 0.0 for v in hist[res_end:])


# ---------------------------------------------------------------------------
# H7: AsyncGenerator worker-thread offload
# ---------------------------------------------------------------------------

def _make_stub_async_gen(fake_gen):
    """Build an AsyncGenerator wired to a fake synchronous Generator without constructing real Generator."""
    ag = AsyncGenerator.__new__(AsyncGenerator)
    ag.generator = fake_gen
    ag.jobs = {}
    ag.error = None
    ag.condition = asyncio.Condition()
    ag._offload = True
    from concurrent.futures import ThreadPoolExecutor
    ag._executor = ThreadPoolExecutor(max_workers = 1, thread_name_prefix = "test_exl3_gen")
    ag._in_iterate = False
    ag._closing = False
    ag._close_task = None
    ag._pending_enqueues = []
    ag._pending_cancels = []
    ag._pending_mutators = []
    ag._pending_forced_jobs = set()
    ag.iteration_task = asyncio.create_task(ag._run_iteration())
    return ag


def test_h7_event_loop_responsive_during_slow_iterate():
    async def run():
        in_step = threading.Event()
        release = threading.Event()
        iter_threads = []

        class SlowGen:
            job_serial = 0
            pending_jobs = []
            disk_page_cache = None
            def has_idle_work(self): return False
            def enqueue(self, j): self.pending_jobs.append(j)
            def cancel(self, j):
                if j in self.pending_jobs:
                    self.pending_jobs.remove(j)
            def iterate(self):
                iter_threads.append(threading.get_ident())
                in_step.set()
                release.wait(timeout = 2.0)
                j = self.pending_jobs.pop(0) if self.pending_jobs else None
                if j is None:
                    return []
                return [{"job": j, "stage": "streaming", "text": "ok", "eos": True}]
            def close(self): pass

        class _StubJob:
            def __init__(self, name):
                self.name = name

        ag = _make_stub_async_gen(SlowGen())
        aj = AsyncJob.__new__(AsyncJob)
        aj.generator = ag
        aj.job = _StubJob("j1")
        aj.queue = asyncio.Queue()
        aj.cancelled = False
        ag.enqueue(aj)

        # Wait until worker thread is inside iterate(), then verify event loop ticks freely
        t0 = time.perf_counter()
        ticks = 0
        while not in_step.is_set() and time.perf_counter() - t0 < 2.0:
            await asyncio.sleep(0.005)
        assert in_step.is_set()
        for _ in range(10):
            await asyncio.sleep(0.01)
            ticks += 1
        assert ticks == 10
        assert iter_threads[0] != threading.get_ident()

        release.set()
        out = [r async for r in aj]
        assert len(out) == 1 and out[0]["text"] == "ok"
        await ag.close()

    asyncio.run(run())


def test_h7_concurrent_enqueue_cancel_mutator_and_close_ordering():
    async def run():
        in_step = threading.Event()
        release = threading.Event()
        events = []

        class FakeGen:
            job_serial = 1
            pending_jobs = []
            disk_page_cache = None
            def __init__(self):
                self.cancelled = []
                self.step = 0
            def has_idle_work(self): return False
            def enqueue(self, j): self.pending_jobs.append(j)
            def cancel(self, j):
                self.cancelled.append(j)
                if j in self.pending_jobs:
                    self.pending_jobs.remove(j)
            def iterate(self):
                self.step += 1
                events.append(f"iter_start_{self.step}")
                if self.step == 1:
                    in_step.set()
                    release.wait(timeout = 2.0)
                events.append(f"iter_end_{self.step}")
                if self.step == 1:
                    # Keep j1 alive for step 2
                    return [{"job": self.pending_jobs[0], "stage": "streaming", "text": "a", "eos": False}]
                res = [{"job": j, "stage": "streaming", "text": "b", "eos": True} for j in list(self.pending_jobs)]
                self.pending_jobs.clear()
                return res
            def close(self):
                events.append("close")

        fg = FakeGen()
        ag = _make_stub_async_gen(fg)

        class _FakeJob:
            def __init__(self, name, fail_prepare):
                self.name = name
                self.sequences = []
                self.mutated = []
                self._fail = fail_prepare
            def prepare_for_queue(self, gen, serial):
                if self._fail:
                    raise AssertionError("cannot be enqueued")
                self.serial_number = serial
            def set_sampler(self, s):
                self.mutated.append(s)

        def mk_job(name, fail_prepare = False):
            aj = AsyncJob.__new__(AsyncJob)
            aj.generator = ag
            aj.job = _FakeJob(name, fail_prepare)
            aj.mutated = aj.job.mutated
            aj.queue = asyncio.Queue()
            aj.cancelled = False
            return aj

        j1 = mk_job("j1")
        ag.enqueue(j1)
        while not in_step.is_set():
            await asyncio.sleep(0.005)
        assert ag._in_iterate

        # Enqueue invalid job while in iterate -> raises synchronously & leaves ag.jobs clean
        j_bad = mk_job("bad", fail_prepare = True)
        with pytest.raises(AssertionError, match = "cannot be enqueued"):
            ag.enqueue(j_bad)
        assert j_bad.job not in ag.jobs

        # Enqueue j2 and j3 during in-flight iterate; cancel j3 before iterate finishes
        j2 = mk_job("j2")
        j3 = mk_job("j3")
        ag.enqueue(j2)
        ag.enqueue(j3)
        assert j2.job.serial_number == 1 and j3.job.serial_number == 2
        await j3.cancel()
        assert j3.job not in ag.jobs
        assert j3.queue.get_nowait() is _CANCELLED_SENTINEL

        # Queue a mutator on j1 during iterate; should execute after iterate finishes
        j1.set_sampler("S1")
        assert j1.mutated == []

        release.set()
        # Consume j1 and j2
        r1 = [r async for r in j1]
        r2 = [r async for r in j2]
        assert [r["text"] for r in r1] == ["a", "b"]
        assert [r["text"] for r in r2] == ["b"]
        assert j1.mutated == ["S1"]
        # j3 was removed from _pending_enqueues before ever entering generator.cancel
        assert j3.job not in fg.cancelled

        await ag.close()
        assert events[-1] == "close"
        assert events.index("iter_end_1") < events.index("close")

    asyncio.run(run())


def test_h7_close_while_iterate_in_flight_orders_close_after_iterate():
    async def run():
        in_step = threading.Event()
        events = []

        class BlockingGen:
            job_serial = 0
            pending_jobs = []
            disk_page_cache = None
            def has_idle_work(self): return False
            def enqueue(self, j): self.pending_jobs.append(j)
            def cancel(self, j): pass
            def iterate(self):
                events.append("iter_start")
                in_step.set()
                time.sleep(0.1)
                events.append("iter_end")
                return []
            def close(self):
                events.append("close")

        class _Job:
            pass

        ag = _make_stub_async_gen(BlockingGen())
        aj = AsyncJob.__new__(AsyncJob)
        aj.generator = ag
        aj.job = _Job()
        aj.queue = asyncio.Queue()
        aj.cancelled = False
        ag.enqueue(aj)

        while not in_step.is_set():
            await asyncio.sleep(0.005)
        await ag.close()
        assert events == ["iter_start", "iter_end", "close"]

    asyncio.run(run())


def test_h7_shutdown_with_pending_cancel_waits_for_iterate():
    """Reproduces the P1 shutdown race: cancel() queued while iterate() is running, followed
    immediately by close(). Generator.cancel() must NEVER run concurrently with iterate(), and
    iterate_end must strictly precede close()."""
    async def run():
        in_step = threading.Event()
        events = []

        class SlowGen:
            job_serial = 0
            pending_jobs = []
            disk_page_cache = None
            def has_idle_work(self): return False
            def enqueue(self, j): self.pending_jobs.append(j)
            def cancel(self, j):
                events.append("sync_cancel")
            def iterate(self):
                events.append("iter_start")
                in_step.set()
                time.sleep(0.12)
                events.append("iter_end")
                return []
            def close(self):
                events.append("sync_close")

        class _Job:
            pass

        ag = _make_stub_async_gen(SlowGen())
        aj = AsyncJob.__new__(AsyncJob)
        aj.generator = ag
        aj.job = _Job()
        aj.queue = asyncio.Queue()
        aj.cancelled = False
        ag.enqueue(aj)

        while not in_step.is_set():
            await asyncio.sleep(0.005)
        assert ag._in_iterate

        # Queue cancel while iterate() is still running on the worker thread, then immediately close()
        await aj.cancel()
        await ag.close()

        # sync_cancel must NOT have run while iterate() was active (dropped on shutdown),
        # and sync_close must strictly follow iter_end.
        assert "sync_cancel" not in events
        assert events == ["iter_start", "iter_end", "sync_close"]

    asyncio.run(run())


def test_h7_set_filters_during_forced_injection_raises_synchronously():
    """Preserves TabbyAPI's synchronous `except ValueError: return False` contract on set_filters()
    while iterate() is running on the worker thread, without latching the generator."""
    async def run():
        in_step = threading.Event()
        release = threading.Event()

        class TwoJobGen:
            job_serial = 0
            pending_jobs = []
            disk_page_cache = None
            def __init__(self):
                self.step = 0
            def has_idle_work(self): return False
            def enqueue(self, j): self.pending_jobs.append(j)
            def cancel(self, j):
                if j in self.pending_jobs:
                    self.pending_jobs.remove(j)
            def iterate(self):
                self.step += 1
                if self.step == 1:
                    in_step.set()
                    release.wait(timeout = 2.0)
                    return [{"job": j, "stage": "streaming", "text": "t1", "eos": False} for j in list(self.pending_jobs)]
                res = [{"job": j, "stage": "streaming", "text": "t2", "eos": True} for j in list(self.pending_jobs)]
                self.pending_jobs.clear()
                return res
            def close(self): pass

        class _JobWithForced:
            def __init__(self, forced):
                self.forced_ids = forced
                self.generator = SimpleNamespace(tokenizer = None)
                self.filters = []
            def constrain_output_now(self, ids):
                self.forced_ids = ids
            def set_filters(self, f):
                if self.forced_ids is not None:
                    raise ValueError("pending injection")
                self.filters = f

        ag = _make_stub_async_gen(TwoJobGen())
        j_forced = AsyncJob.__new__(AsyncJob)
        j_forced.generator = ag
        j_forced.job = _JobWithForced(torch.tensor([[42]]))
        j_forced.queue = asyncio.Queue()
        j_forced.cancelled = False

        j_other = AsyncJob.__new__(AsyncJob)
        j_other.generator = ag
        j_other.job = _JobWithForced(None)
        j_other.queue = asyncio.Queue()
        j_other.cancelled = False

        ag.enqueue(j_forced)
        ag.enqueue(j_other)
        while not in_step.is_set():
            await asyncio.sleep(0.005)
        assert ag._in_iterate

        # Case 1: forced_ids already set on Job -> must raise ValueError synchronously
        with pytest.raises(ValueError, match = "constrain_output_now"):
            j_forced.set_filters([])

        # Case 2: constrain_output_now queued during _in_iterate, followed immediately by set_filters
        j_other.constrain_output_now(torch.tensor([[7]]))
        with pytest.raises(ValueError, match = "constrain_output_now"):
            j_other.set_filters([])

        release.set()
        r1 = [r async for r in j_forced]
        r2 = [r async for r in j_other]
        assert ag.error is None
        assert [r["text"] for r in r1] == ["t1", "t2"]
        assert [r["text"] for r in r2] == ["t1", "t2"]
        assert torch.equal(j_other.job.forced_ids, torch.tensor([[7]]))
        await ag.close()

    asyncio.run(run())


def test_h7_deferred_mutator_error_isolated_to_owning_job():
    """Even if a deferred mutator unexpectedly raises during _drain_pending(), the error must be
    isolated to its owning job — never latching AsyncGenerator or killing unrelated requests."""
    async def run():
        in_step = threading.Event()
        release = threading.Event()

        class TwoJobGen:
            job_serial = 0
            pending_jobs = []
            disk_page_cache = None
            def __init__(self):
                self.step = 0
                self.cancelled = []
            def has_idle_work(self): return False
            def enqueue(self, j): self.pending_jobs.append(j)
            def cancel(self, j):
                self.cancelled.append(j)
                if j in self.pending_jobs:
                    self.pending_jobs.remove(j)
            def iterate(self):
                self.step += 1
                if self.step == 1:
                    in_step.set()
                    release.wait(timeout = 2.0)
                    return [{"job": j, "stage": "streaming", "text": "a", "eos": False} for j in list(self.pending_jobs)]
                res = [{"job": j, "stage": "streaming", "text": "b", "eos": True} for j in list(self.pending_jobs)]
                self.pending_jobs.clear()
                return res
            def close(self): pass

        class _Job:
            def __init__(self, boom = False):
                self.boom = boom
            def set_sampler(self, s):
                if self.boom:
                    raise RuntimeError("bad sampler for owning job")

        fg = TwoJobGen()
        ag = _make_stub_async_gen(fg)
        j_bad = AsyncJob.__new__(AsyncJob)
        j_bad.generator = ag
        j_bad.job = _Job(boom = True)
        j_bad.queue = asyncio.Queue()
        j_bad.cancelled = False

        j_good = AsyncJob.__new__(AsyncJob)
        j_good.generator = ag
        j_good.job = _Job(boom = False)
        j_good.queue = asyncio.Queue()
        j_good.cancelled = False

        ag.enqueue(j_bad)
        ag.enqueue(j_good)
        while not in_step.is_set():
            await asyncio.sleep(0.005)
        assert ag._in_iterate

        j_bad.set_sampler("X")
        release.set()

        # Unrelated good job must finish completely without error; generator must NOT latch
        good_out = [r async for r in j_good]
        assert [r["text"] for r in good_out] == ["a", "b"]
        assert ag.error is None
        assert j_bad.job in fg.cancelled

        # Owning bad job sees "a" then receives its isolated RuntimeError
        seen = []
        with pytest.raises(RuntimeError, match = "bad sampler for owning job"):
            async for r in j_bad:
                seen.append(r["text"])
        assert seen == ["a"]
        await ag.close()

    asyncio.run(run())


def test_h7_shutdown_propagates_worker_exception_and_aborts_disk():
    """If iterate() raises while close() is waiting for the worker, the worker exception must win
    over CancelledError so AsyncGenerator latches self.error and aborts disk_page_cache before
    Generator.close() flushes anything."""
    async def run():
        in_step = threading.Event()
        release = threading.Event()
        events = []

        class FakeDiskCache:
            def __init__(self):
                self.writes_enabled = True
            def abort(self):
                self.writes_enabled = False
                events.append("disk_abort")

        class FailingGen:
            job_serial = 0
            pending_jobs = []
            def __init__(self):
                self.disk_page_cache = FakeDiskCache()
            def has_idle_work(self): return False
            def enqueue(self, j): self.pending_jobs.append(j)
            def cancel(self, j): pass
            def iterate(self):
                events.append("iterate_start")
                in_step.set()
                release.wait(timeout = 2.0)
                events.append("iterate_fail")
                raise RuntimeError("cuda fault during iterate")
            def close(self):
                events.append(f"sync_close:writes={self.disk_page_cache.writes_enabled}")

        fg = FailingGen()
        ag = _make_stub_async_gen(fg)
        aj = AsyncJob.__new__(AsyncJob)
        aj.generator = ag
        aj.job = object()
        aj.queue = asyncio.Queue()
        aj.cancelled = False
        ag.enqueue(aj)

        while not in_step.is_set():
            await asyncio.sleep(0.005)
        assert ag._in_iterate

        close_task = asyncio.create_task(ag.close())
        await asyncio.sleep(0.02)
        release.set()
        await close_task

        assert isinstance(ag.error, RuntimeError)
        assert "cuda fault during iterate" in str(ag.error)
        assert fg.disk_page_cache.writes_enabled is False
        assert events == ["iterate_start", "iterate_fail", "disk_abort", "sync_close:writes=False"]

        # Active consumer receives the worker error rather than silent cancellation
        with pytest.raises(RuntimeError, match = "cuda fault during iterate"):
            async for _ in aj:
                pass

    asyncio.run(run())


def test_h7_teardown_rejects_enqueue_suppresses_cancel_and_shares_close():
    """During close() teardown (while Generator.close() is running on the worker thread and
    _in_iterate is False), new enqueues and mutators must be rejected, synchronous cancel() must
    be suppressed, and concurrent close() callers must share one teardown completion."""
    async def run():
        in_close = threading.Event()
        release_close = threading.Event()
        events = []

        class SlowCloseGen:
            job_serial = 0
            pending_jobs = []
            disk_page_cache = None
            def __init__(self):
                self.close_calls = 0
                self.cancel_calls = 0
                self.enqueue_calls = 0
            def has_idle_work(self): return False
            def enqueue(self, j):
                self.enqueue_calls += 1
                self.pending_jobs.append(j)
            def cancel(self, j):
                self.cancel_calls += 1
                events.append("sync_cancel")
            def iterate(self):
                return []
            def close(self):
                self.close_calls += 1
                events.append("sync_close_start")
                in_close.set()
                release_close.wait(timeout = 2.0)
                events.append("sync_close_end")

        class _OldJob:
            forced_ids = None
            generator = None
            def set_sampler(self, s): events.append("mut_sampler")
            def set_filters(self, f): events.append("mut_filters")
            def set_banned_strings(self, b): events.append("mut_banned")
            def constrain_output_now(self, o): events.append("mut_constrain")

        fg = SlowCloseGen()
        ag = _make_stub_async_gen(fg)
        j_old = AsyncJob.__new__(AsyncJob)
        j_old.generator = ag
        j_old.job = _OldJob()
        j_old.queue = asyncio.Queue()
        j_old.cancelled = False
        ag.jobs[j_old.job] = j_old

        close1 = asyncio.create_task(ag.close())
        while not in_close.is_set():
            await asyncio.sleep(0.005)
        assert not ag._in_iterate

        # Concurrent close() must wait for the in-flight teardown, not return early or double-close
        close2 = asyncio.create_task(ag.close())
        await asyncio.sleep(0.02)
        assert not close2.done()

        # Enqueue during teardown must fail immediately instead of parking forever
        j_new = AsyncJob.__new__(AsyncJob)
        j_new.generator = ag
        j_new.job = object()
        j_new.queue = asyncio.Queue()
        j_new.cancelled = False
        with pytest.raises(RuntimeError, match = "closing"):
            ag.enqueue(j_new)

        # Mutators during teardown must be rejected rather than racing Generator.close()
        with pytest.raises(RuntimeError, match = "closing"):
            j_old.set_sampler("s")
        with pytest.raises(RuntimeError, match = "closing"):
            j_old.set_filters([])
        with pytest.raises(RuntimeError, match = "closing"):
            j_old.set_banned_strings([])
        with pytest.raises(RuntimeError, match = "closing"):
            j_old.constrain_output_now("x")

        # cancel() during teardown must NOT invoke synchronous Generator.cancel()
        await ag.cancel(j_old)
        assert fg.cancel_calls == 0

        release_close.set()
        await asyncio.gather(close1, close2)
        assert fg.close_calls == 1
        assert fg.enqueue_calls == 0
        assert fg.cancel_calls == 0
        assert events == ["sync_close_start", "sync_close_end"]

        # Repeated close() is idempotent and post-close enqueue still raises
        await ag.close()
        assert fg.close_calls == 1
        with pytest.raises(RuntimeError, match = "closing"):
            ag.enqueue(j_new)

    asyncio.run(run())


# ---------------------------------------------------------------------------
# P2: ROCm MQA prefill kernel argument signature compatibility
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA device required for tensor args")
def test_rocm_prefill_mqa_dispatch_signature(monkeypatch):
    """Ensure dsa_attn() ROCm MQA prefill branch passes exact positional & keyword args matching
    dsa_mqa._dsa_prefill_mqa_kernel (no duplicate H, no unexpected MULTIROW)."""
    dev = torch.device("cuda:0")
    H, D_c, D_r, R, K = 64, 448, 64, 4, 16
    q = torch.zeros((R, H, D_c + D_r), dtype = torch.half, device = dev)
    ring = torch.zeros((16, D_c + D_r), dtype = torch.half, device = dev)
    kv_chunk = torch.zeros((R, D_c + D_r), dtype = torch.half, device = dev)
    pool_c = torch.zeros((32, D_c), dtype = torch.half, device = dev)
    pool_r = torch.zeros((32, D_r), dtype = torch.half, device = dev)
    block_table = torch.zeros((1, 4), dtype = torch.int32, device = dev)
    indices = torch.zeros((R, K), dtype = torch.int32, device = dev)

    captured = {}
    sig = inspect.signature(dsa_mqa._dsa_prefill_mqa_kernel.fn)

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                captured["grid"] = grid
                captured["args"] = args
                captured["kwargs"] = kwargs
            return _launch

    monkeypatch.setattr(dsa_triton, "DSA_MQA", True)
    monkeypatch.setattr(dsa_mqa, "_dsa_prefill_mqa_kernel", _FakeKernel())

    dsa_triton.dsa_attn(
        q, pool_c, pool_r, block_table,
        sinks = None, ring = ring, kv_chunk = kv_chunk,
        win_len = 8, win_floor = 0, ring_beg = 0,
        indices = indices, k_len = K, pool_len = 32,
        q_pos0 = 8, compress_rate = 1, scale = 0.1,
        page_size = 16, n_splits = 1,  # force one-shot prefill branch
    )
    assert "args" in captured, "ROCm MQA prefill branch was not invoked"
    # Bind against the real Triton kernel Python function signature (strip launch kwargs num_warps/num_stages)
    kw = {k: v for k, v in captured["kwargs"].items() if k not in ("num_warps", "num_stages")}
    bound = sig.bind(*captured["args"], **kw)
    assert bound.arguments["H"] == H
    assert "MULTIROW" not in kw
