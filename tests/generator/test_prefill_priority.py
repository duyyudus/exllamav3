"""
Prompt ingestion first (Generator prefill_priority, prefill_slice, decode_slice).

No GPU or model is required: Generator is instantiated via __new__ with stub jobs and stubbed model-facing
steps, so only the scheduling in iterate() is exercised. A fake clock advances by a fixed amount per prefill
chunk and per generation step.
"""

from types import SimpleNamespace
import pytest
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator import generator as generator_module
from exllamav3.generator.generator import Generator
from unittest.mock import Mock, patch

pytestmark = pytest.mark.nogpu

CHUNK = 1024


class Clock:
    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        return self.now


class StubSeq:
    def __init__(self, prompt, cached_pages):
        self.sequence_ids = [0] * (prompt + 1)   # prefill stops one token short of the end
        self.kv_position = 0
        pages = prompt // PAGE_SIZE + 1
        self.allocated_pages = [
            SimpleNamespace(kv_position = PAGE_SIZE if i < cached_pages else 0) for i in range(pages)
        ]


class StubJob:
    """A generating job (prompt 0), or one with a prompt to ingest in CHUNK-token passes"""

    def __init__(self, name, log, clock, prompt = 0, cached_pages = 0):
        self.name = name
        self.log = log
        self.clock = clock
        self.sequences = [StubSeq(prompt, cached_pages)]
        self.chunks = []
        # A generating job has been streaming for a while; a prompt job gets its first token later
        self.time_first_token = 0.0 if prompt == 0 else None

    def is_prefill_done(self):
        seq = self.sequences[0]
        return seq.kv_position == len(seq.sequence_ids) - 1

    def prefill(self, results, chunk_size = None):
        seq = self.sequences[0]
        end = len(seq.sequence_ids) - 1
        if seq.kv_position == end:
            return
        # Cached pages are skipped without a pass, as in Job.prefill
        while seq.kv_position + PAGE_SIZE <= end and \
                seq.allocated_pages[seq.kv_position // PAGE_SIZE].kv_position == PAGE_SIZE:
            seq.kv_position += PAGE_SIZE
        seq.kv_position = min(end, seq.kv_position + (chunk_size or CHUNK))
        self.chunks.append(chunk_size)
        self.log.append(self.name)
        self.clock.now += 1.0


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(generator_module, "time", c)
    return c


def make_generator(jobs, log, clock, prefill_slice = 0.0, decode_slice = 2.0):
    g = Generator.__new__(Generator)
    g.cache = SimpleNamespace(initialized = True, owner_serial = None)
    g.draft_cache = None
    g.pending_jobs = []
    g.active_jobs = list(jobs)
    g.recurrent_cache = None
    g.pipeline = None
    g.draft_model = None
    g.dflash_draft = False
    g.mtp_draft = False
    g.ngram_match_min = 0
    g.hybrid_draft_tokens = 0
    g.visualizer = None
    g.disk_page_cache = None
    g.max_chunk_size = CHUNK
    g.shared_chunk_size = CHUNK // 2
    g.prefill_cooldown = 4
    g.prefill_cooldown_left = 0
    g.prefill_rotation = 0
    g.prefill_priority = True
    g.prefill_slice = prefill_slice
    g.decode_slice = decode_slice
    g.prefill_slice_start = None
    g.decode_turn_end = None
    g.decode_turn_pending = False
    g.iterate_start_jobs = lambda results: None

    def generate(results, draft_tokens = None):
        batch = [job for job in g.active_jobs if job.is_prefill_done()]
        if batch:
            log.append("G")
            for job in batch:
                if job.time_first_token is None:
                    job.time_first_token = clock.now
            clock.now += 0.5
    g.iterate_gen = generate
    return g


def run(g, iterations):
    for _ in range(iterations):
        g.iterate()


def test_generation_pauses_while_a_prompt_is_left_and_chunks_are_full(clock):
    log = []
    a, b = StubJob("a", log, clock), StubJob("b", log, clock, prompt = 3000)
    g = make_generator([a, b], log, clock)
    run(g, 5)
    # Three full chunks with no generation step between them, then generation resumes
    assert log == ["b", "b", "b", "G", "G"]
    assert b.chunks == [None] * 3


def test_paused_iteration_leaves_the_pipeline_running(clock):
    log = []
    a, b = StubJob("a", log, clock), StubJob("b", log, clock, prompt = 2000)
    g = make_generator([a, b], log, clock)
    g.pipeline = Mock(busy = True)
    g.reap_pipeline_failures = Mock()
    run(g, 2)
    g.pipeline.flush.assert_not_called()
    assert g.reap_pipeline_failures.call_count == 2
    run(g, 1)   # nothing left to ingest: the generation step waits for the chunks in flight
    g.pipeline.flush.assert_called_once()
    assert log == ["b", "b", "G"]


def test_one_prompt_at_a_time_fewest_tokens_first(clock):
    log = []
    b = StubJob("b", log, clock, prompt = 4000)
    c = StubJob("c", log, clock, prompt = 1500)
    g = make_generator([b, c], log, clock)
    run(g, 7)
    # c's first token comes right after its prompt; then c pauses while b's prompt goes in, and b's first
    # token (with c's next one) comes after b's
    assert log == ["c", "c", "G", "b", "b", "b", "b", "G"]


def test_finished_prompt_gets_its_first_token_before_the_next_prompt(clock):
    log = []
    a = StubJob("a", log, clock)
    b = StubJob("b", log, clock, prompt = 4000)
    c = StubJob("c", log, clock, prompt = 1500)
    g = make_generator([a, b, c], log, clock)
    run(g, 8)
    # With a generating, c's last chunk runs in a paused iteration; the next one is a step for c's
    # first token (and one for a), with b's pass deferred, then b's prompt goes in
    assert log == ["c", "c", "G", "b", "b", "b", "b", "G"]
    assert c.time_first_token == 2.0


def test_cached_pages_do_not_count_as_prompt_left(clock):
    log = []
    # 4000 tokens with 12 cached pages (3072) leaves 928; 2000 uncached is the longer one
    b = StubJob("b", log, clock, prompt = 4000, cached_pages = 12)
    c = StubJob("c", log, clock, prompt = 2000)
    assert Generator.prefill_left(b) == 4000 - 12 * PAGE_SIZE
    assert Generator.prefill_left(c) == 2000
    g = make_generator([c, b], log, clock)
    run(g, 4)
    assert log == ["b", "G", "c", "c", "G"]


def test_ties_keep_queue_order(clock):
    log = []
    b = StubJob("b", log, clock, prompt = 2000)
    c = StubJob("c", log, clock, prompt = 2000)
    g = make_generator([b, c], log, clock)
    run(g, 5)
    assert log == ["b", "b", "G", "c", "c", "G"]


def test_prefill_slice_gives_generating_jobs_a_turn(clock):
    log = []
    a, b = StubJob("a", log, clock), StubJob("b", log, clock, prompt = 100 * CHUNK)
    g = make_generator([a, b], log, clock, prefill_slice = 3.0, decode_slice = 2.0)
    run(g, 12)
    # Chunks at t = 0, 1, 2; at t = 3 the turn starts, and runs 2 s from the end of its first step (t = 3.5),
    # so steps start at 3, 3.5, 4, 4.5 and 5; at t = 5.5 prompt ingestion resumes for another 3 s
    assert log == ["b"] * 3 + ["G"] * 5 + ["b"] * 3 + ["G"]


def test_turn_state_resets_when_contention_ends(clock):
    log = []
    a, b = StubJob("a", log, clock), StubJob("b", log, clock, prompt = 100 * CHUNK)
    g = make_generator([a, b], log, clock, prefill_slice = 3.0, decode_slice = 2.0)
    run(g, 4)
    assert log == ["b"] * 3 + ["G"]
    g.active_jobs.remove(a)   # the generating job finishes during its turn
    run(g, 5)
    assert log == ["b"] * 3 + ["G"] + ["b"] * 5
    assert g.decode_turn_end is None and not g.decode_turn_pending
    g.active_jobs.append(StubJob("d", log, clock))
    run(g, 4)
    # A fresh contention starts a fresh pause of the full prefill_slice
    assert log[-4:] == ["b", "b", "b", "G"]


def test_no_generating_job_never_pauses_or_starts_a_turn(clock):
    log = []
    b = StubJob("b", log, clock, prompt = 10 * CHUNK)
    g = make_generator([b], log, clock, prefill_slice = 1.0)
    run(g, 5)
    assert log == ["b"] * 5
    assert g.prefill_slice_start is None


def test_prefill_failure_is_contained_and_generation_resumes(clock):
    log = []

    class Failing(StubJob):
        def prefill(self, results, chunk_size = None):
            raise RuntimeError("boom")

    a, b = StubJob("a", log, clock), Failing("b", log, clock, prompt = 2000)
    g = make_generator([a, b], log, clock)
    reaped = []

    def reap(job, e, results):
        reaped.append((job, str(e)))
        g.active_jobs.remove(job)
    g.reap_failed_job = reap
    run(g, 2)
    assert reaped == [(b, "boom")]
    assert log == ["G"]


def make_real_generator(**kwargs):
    model = SimpleNamespace(config = SimpleNamespace(vocab_size = 256), caps = {})
    cache = SimpleNamespace(num_slots = 4, max_history = 0, reset_states = Mock())
    with patch("exllamav3.generator.generator.PageTable", return_value = SimpleNamespace(max_pages = 16)), \
         patch("exllamav3.generator.generator.ThreadPoolExecutor"):
        return Generator(model, cache, tokenizer = None, **kwargs)


def test_constructor_defaults_and_validation():
    g = make_real_generator()
    assert not g.prefill_priority and g.prefill_slice == 0 and g.decode_slice == 2.0
    g = make_real_generator(prefill_priority = True, prefill_slice = 10, decode_slice = 1.5)
    assert g.prefill_priority and g.prefill_slice == 10 and g.decode_slice == 1.5
    with pytest.raises(AssertionError):
        make_real_generator(prefill_priority = True, prefill_slice = -1)
    with pytest.raises(AssertionError):
        make_real_generator(prefill_priority = True, decode_slice = 0)


class FakePipeline:
    """Deterministic pipeline stub with configurable per-chunk (stage0_s, drain_s) timings."""

    def __init__(self, timings: dict[int, tuple[float, float]], clock: Clock):
        self.timings = timings
        self.clock = clock
        self.busy = False
        self.flushes = 0
        self._last_drain = 0.0

    def estimate_pass_times(self, n_tokens: int) -> tuple[float, float]:
        k = min(self.timings, key = lambda c: abs(c - n_tokens))
        s0, dr = self.timings[k]
        scale = n_tokens / k
        return s0 * scale, dr * scale

    def note_chunk(self, n_tokens: int):
        s0, dr = self.estimate_pass_times(n_tokens)
        self.busy = True
        self._last_drain = dr
        return s0

    def flush(self):
        if self.busy:
            self.clock.now += self._last_drain
            self.busy = False
            self.flushes += 1


class TimedStubJob(StubJob):
    def __init__(self, name, log, clock, pipeline: FakePipeline, prompt = 0):
        super().__init__(name, log, clock, prompt = prompt)
        self.pipeline = pipeline

    def prefill(self, results, chunk_size = None):
        seq = self.sequences[0]
        end = len(seq.sequence_ids) - 1
        if seq.kv_position == end:
            return
        step = min(end - seq.kv_position, chunk_size or 4096)
        seq.kv_position += step
        self.chunks.append(chunk_size)
        self.log.append((self.name, step))
        self.clock.now += self.pipeline.note_chunk(step)


def test_prefill_slice_accounts_for_pipeline_drain_and_prevents_overshoot(clock):
    log = []
    pipe = FakePipeline({4096: (1.25, 2.60), 2048: (0.85, 1.65)}, clock)
    a = StubJob("a", log, clock)
    b = TimedStubJob("b", log, clock, pipe, prompt = 100 * 4096)
    g = make_generator([a, b], log, clock, prefill_slice = 8.0, decode_slice = 1.0)
    g.max_chunk_size = 4096
    g.shared_chunk_size = 2048
    g.pipeline = pipe
    g.reap_pipeline_failures = Mock()
    # 2 * 1.25 + 2.60 = 5.10 <= 8.0 -> keeps full 4096 chunks.
    # 4 chunks take 4 * 1.25 = 5.00 s; chunk 5 would finish drain at 6.25 + 2.60 = 8.85 > 8.0,
    # so the slice stops after 4 chunks and flushes at t = 7.60 s (<= 8.0 s budget).
    run(g, 5)
    assert log == [("b", 4096)] * 4 + ["G"]
    assert b.chunks == [None] * 4
    assert pipe.flushes == 1
    assert abs(clock.now - (4 * 1.25 + 2.60 + 0.5)) < 1e-6


def test_prefill_slice_steps_down_to_shared_chunk_when_tight(clock):
    log = []
    pipe = FakePipeline({4096: (1.25, 2.60), 2048: (0.85, 1.65)}, clock)
    a = StubJob("a", log, clock)
    b = TimedStubJob("b", log, clock, pipe, prompt = 100 * 4096)
    g = make_generator([a, b], log, clock, prefill_slice = 4.5, decode_slice = 1.0)
    g.max_chunk_size = 4096
    g.shared_chunk_size = 2048
    g.pipeline = pipe
    g.reap_pipeline_failures = Mock()
    # 2 * 1.25 + 2.60 = 5.10 > 4.5 -> steps down to shared_chunk_size (2048).
    # 3 chunks of 2048 take 2.55 s + 1.65 s drain = 4.20 s <= 4.5 s.
    run(g, 4)
    assert log == [("b", 2048)] * 3 + ["G"]
    assert b.chunks == [2048] * 3
    assert abs(clock.now - (3 * 0.85 + 1.65 + 0.5)) < 1e-6

    # Without a generating job, cold prefill reverts to full max_chunk_size (None).
    g.active_jobs.remove(a)
    b.chunks.clear()
    run(g, 2)
    assert b.chunks == [None, None]


def test_prefill_slice_always_makes_forward_progress_when_tiny(clock):
    log = []
    pipe = FakePipeline({4096: (1.25, 2.60), 2048: (0.85, 1.65)}, clock)
    a = StubJob("a", log, clock)
    b = TimedStubJob("b", log, clock, pipe, prompt = 100 * 4096)
    g = make_generator([a, b], log, clock, prefill_slice = 0.5, decode_slice = 0.5)
    g.max_chunk_size = 4096
    g.shared_chunk_size = 2048
    g.pipeline = pipe
    g.reap_pipeline_failures = Mock()
    # Even though 1 chunk exceeds prefill_slice=0.5, at least 1 chunk runs per slice.
    run(g, 2)
    assert log == [("b", 2048), "G"]


def test_prefill_pipeline_estimate_pass_times():
    import threading
    from exllamav3.model.prefill_pipeline import PrefillPipeline
    p = PrefillPipeline.__new__(PrefillPipeline)
    p.cond = threading.Condition()
    p._s0_hist = {}
    p._tail_hist = {}
    p._flush_hist = {}
    p._active_pass_buckets = []
    assert p.estimate_pass_times(4096) == (0.0, 0.0)
    # Only s0 measured so far -> conservative drain floor == s0
    p._record_timing(p._s0_hist, 4096, 1.2)
    assert p.estimate_pass_times(4096) == (1.2, 1.2)
    # Tail measured -> 0.68 * tail estimate before first flush
    p._record_timing(p._tail_hist, 4096, 4.0)
    s0, dr = p.estimate_pass_times(4096)
    assert s0 == 1.2 and abs(dr - 2.72) < 1e-6
    # Flush measured -> takes precedence over tail heuristic, scales to 2048
    p._record_timing(p._flush_hist, 4096, 2.6)
    assert p.estimate_pass_times(4096) == (1.2, 2.6)
    s0_2k, dr_2k = p.estimate_pass_times(2048)
    assert abs(s0_2k - 0.6) < 1e-6 and abs(dr_2k - 1.3) < 1e-6
    # Cold-compile outlier on a smaller bucket is clamped across the ENTIRE table (both exact
    # and missing intermediate buckets), and lower median recovers immediately on sample 2.
    p._record_timing(p._s0_hist, 2048, 8.1)
    for tok in (2048, 2304, 3072, 3328, 4096):
        assert abs(p.estimate_pass_times(tok)[0] - 1.2) < 1e-6
    p._record_timing(p._s0_hist, 2048, 0.85)
    assert abs(p.estimate_pass_times(2048)[0] - 0.85) < 1e-6
    # Piecewise linear interpolation between adjacent steady-state buckets (2048: 0.85, 4096: 1.20)
    assert abs(p.estimate_pass_times(3072)[0] - 1.025) < 1e-6
    assert abs(p.estimate_pass_times(2560)[0] - 0.9375) < 1e-6
    # Full monotonicity check across the entire token range
    s0_curve = [p.estimate_pass_times(tok)[0] for tok in range(256, 8193, 256)]
    dr_curve = [p.estimate_pass_times(tok)[1] for tok in range(256, 8193, 256)]
    assert all(a <= b + 1e-9 for a, b in zip(s0_curve, s0_curve[1:]))
    assert all(a <= b + 1e-9 for a, b in zip(dr_curve, dr_curve[1:]))


def test_prefill_pipeline_partial_tail_flush_and_tail_preference():
    import queue
    import threading
    import time
    from exllamav3.model.prefill_pipeline import PrefillPipeline, _Item, _worker

    p = PrefillPipeline.__new__(PrefillPipeline)
    p.cond = threading.Condition()
    p._s0_hist = {}
    p._tail_hist = {}
    p._flush_hist = {}
    p._active_pass_buckets = []

    # Reproducing the pf_chunk_2048 replay: a small 768-tok flush alongside full-chunk tail
    # observations must NOT extrapolate 1.405 * 4096 / 768 = 7.49 s for 4096 tokens.
    p._record_timing(p._s0_hist, 4096, 1.25)
    p._record_timing(p._tail_hist, 4096, 3.887)
    p._record_timing(p._flush_hist, 768, 1.405)
    s0_4k, dr_4k = p.estimate_pass_times(4096)
    assert abs(s0_4k - 1.25) < 1e-6
    assert abs(dr_4k - 0.68 * 3.887) < 1e-6
    # Intermediate 2048 interpolates smoothly and monotonically between 768 (1.405) and 4096 (2.643)
    _, dr_2k = p.estimate_pass_times(2048)
    assert 1.405 < dr_2k < dr_4k

    # Live pipeline flush with [2048, 768] in flight must attribute the drain to max=2048, not 768.
    p._flush_hist.clear()
    p.route = ["d0", "d1"]
    p.local = threading.local()
    p.on_idle = None
    p.in_flight = 0
    p.passes = 0
    p.issued = False
    p.failures = []
    p.failed_owners = set()
    p.queues = {d: queue.SimpleQueue() for d in p.route}
    threads = [
        threading.Thread(target = _worker, args = (q, p.local), daemon = True)
        for q in p.queues.values()
    ]
    for t in threads:
        t.start()
    try:
        gate = threading.Event()
        entered_s1 = threading.Event()

        def s1_hold():
            entered_s1.set()
            gate.wait(timeout = 2.0)
            time.sleep(0.02)

        it_full = _Item([lambda: None, s1_hold], owner = "j1", is_pass = True)
        it_full.n_tokens = 2048
        it_tail = _Item([lambda: None, lambda: None], owner = "j1", is_pass = True)
        it_tail.n_tokens = 768
        p._issue(it_full)
        assert entered_s1.wait(timeout = 2.0)
        p._issue(it_tail)

        # Release stage 1 shortly after flush() captures the active pass buckets
        threading.Timer(0.02, gate.set).start()
        p.flush()
        assert 2048 in p._flush_hist and 768 not in p._flush_hist
        assert p._active_pass_buckets == []

        # A stash-only flush (is_pass=False) must not record into _flush_hist
        before_counts = {k: len(v) for k, v in p._flush_hist.items()}
        it_stash = _Item([lambda: None, lambda: None], owner = "j1", is_pass = False)
        p._issue(it_stash)
        p.flush()
        assert {k: len(v) for k, v in p._flush_hist.items()} == before_counts
    finally:
        for q in p.queues.values():
            q.put(None)
        for t in threads:
            t.join(timeout = 2.0)
