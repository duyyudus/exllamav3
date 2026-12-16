"""The lookahead is a hint for one disk-backed layer and never advances recurrent state."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.job import Job
from exllamav3.modules.ple import PLELayer

pytestmark = pytest.mark.nogpu


class Submitted(Exception):
    pass


@pytest.mark.parametrize("case", ["full", "tail", "last", "disabled", "shared", "priority", "reduced", "image"])
def test_predict_next_text_chunk(case):
    pages = {"full": 5, "last": 2}.get(case, 3)
    ids = torch.arange(pages * PAGE_SIZE + 19).view(1, -1)
    job = Job(input_ids = ids)
    job.sequences[0].block_index_tensor = torch.zeros(1, 6, dtype = torch.int32)
    job.recurrent_state = SimpleNamespace(position = 0, target = SimpleNamespace(position = 0))
    pipeline = SimpleNamespace(ngram_prefetch_ahead = case != "disabled", prefill = Mock(side_effect = Submitted))
    job.generator = SimpleNamespace(
        pipeline = pipeline, cache = None, recurrent_cache = object(), model = SimpleNamespace(caps = {}),
        draft_model = None, mtp_draft = False, max_chunk_size = 2 * PAGE_SIZE,
        active_jobs = [job, object()] if case in ("shared", "priority") else [job],
        prefill_priority = case == "priority",
    )
    if case == "image":
        job.embeddings = [object()]
        job.sequences[0].multimodal_mask = torch.zeros(ids.numel(), dtype = torch.bool)
    with pytest.raises(Submitted):
        job.prefill([], PAGE_SIZE if case == "reduced" else None)
    assert "ngram_next_ids" not in pipeline.prefill.call_args.args[1]
    next_ids = pipeline.prefill.call_args.kwargs["next_ids"]
    if case in ("full", "tail", "priority"):
        assert torch.equal(next_ids, ids[:, 2 * PAGE_SIZE : min(4, pages) * PAGE_SIZE])
    else:
        assert next_ids is None


def test_short_chunk_keeps_previous_context():
    embedding = SimpleNamespace(context_len = 3, prefetch = Mock())
    layer = SimpleNamespace(ple_embedding = embedding, _prepare_ids = lambda ids: ids + 100)
    history = torch.tensor([[5, 6, 7, 101, 102]])
    PLELayer.prefetch_next(layer, history, torch.tensor([[3, 4]]))
    assert torch.equal(embedding.prefetch.call_args.args[0], torch.tensor([[7, 101, 102, 103, 104]]))
    assert embedding.prefetch.call_args.kwargs["speculative"]
    assert history.tolist() == [[5, 6, 7, 101, 102]]


@pytest.mark.parametrize("case", ["normal", "disabled", "absent", "ram", "serial", "small"])
def test_pipeline_current_before_next(case):
    from exllamav3.model.prefill_pipeline import PrefillPipeline

    calls = []
    def layer(i):
        return SimpleNamespace(
            can_prefetch_next = case != "ram",
            prefetch = lambda x, params: calls.append((i, "current")) or x,
            prefetch_next = lambda h, x: calls.append((i, "next")),
        )
    layers = [] if case == "absent" else [layer(1), layer(14)]
    model = SimpleNamespace(
        config = SimpleNamespace(infer_params = SimpleNamespace(ngram_prefetch_ahead = case != "disabled")),
        _get_prefetch_layers = layers, fwd_modules = [], last_kv_end = 2,
        prepare_inputs = lambda x, params: x, run_section = lambda x, *args: x,
        prefill = lambda input_ids, params: calls.append(("serial", dict(params))),
    )
    pipeline = PrefillPipeline(model, [(torch.device("cpu"), 0, 2)], None)
    try:
        assert pipeline.ngram_prefetch_ahead == (case not in ("ram", "absent", "disabled"))
        serial = case in ("serial", "small")
        if serial:
            pipeline.ds = SimpleNamespace(force_serial = case == "serial", min_rows = 512, stats = {"serial": 0})
        ids = torch.zeros(1, 256, dtype = torch.long)
        pipeline.prefill(ids, {}, object(), next_ids = ids)
        pipeline.flush()
        if serial:
            assert calls == [("serial", {})]
        else:
            expected = [(1, "current"), (14, "current")] if layers else []
            if case == "normal":
                expected.append((1, "next"))
            assert calls == expected
    finally:
        pipeline.close()


def test_speculation_cannot_retire_a_busy_pin(monkeypatch):
    from exllamav3.modules import row_table as rt

    monkeypatch.setattr(rt, "PREFETCH_ENABLED", True)
    table = rt.RowTable("test", ["test"])
    table.stores = []
    table._pins = [SimpleNamespace(held = True) for _ in range(rt.MAX_PIN_SETS)]
    table._acquire_pin = Mock(side_effect = AssertionError("attempt to retire a pin"))
    table.prefetch(torch.tensor([[1]]), 1, None, speculative = True)
    assert not table._pending


def test_disk_tables_share_fifo(monkeypatch):
    from threading import Event
    from exllamav3.modules import row_table as rt

    if rt._disk_prefetch is None:
        pytest.skip("Platform uses per-table workers")
    monkeypatch.setattr(rt, "PREFETCH_ENABLED", True)
    ready = Event()
    calls = []
    def stage(ids, pin, resolve):
        assert ready.wait(5)
        calls.append(ids.item())
    tables = [rt.RowTable(k, [k]) for k in ("a", "b")]
    try:
        for t in tables:
            t.on_disk = True
            t.stores = []
            t._acquire_pin = lambda n: SimpleNamespace(held = True)
            t._stage = stage
        for i in range(3):
            tables[i % 2].prefetch(torch.tensor([[i]]), 1, None, speculative = i == 2)
        ready.set()
        for t in tables:
            for e in t._pending:
                e["future"].result(timeout = 5)
        assert calls == [0, 1, 2]
    finally:
        ready.set()
        for t in tables:
            t.close()


@pytest.mark.parametrize("unsupported", [False, True])
def test_random_advice_once_per_disk_handle(tmp_path, monkeypatch, unsupported):
    import os
    from exllamav3.loader.safetensors import DiskTensorHandle

    if not hasattr(os, "POSIX_FADV_RANDOM"):
        pytest.skip("OS does not implement posix_fadvise")
    path = tmp_path / "rows"
    path.write_bytes(bytes(range(8)))
    hint = Mock(side_effect = OSError("unsupported") if unsupported else None)
    monkeypatch.setattr(os, "posix_fadvise", hint)
    handle = DiskTensorHandle("table", str(path), 0, [2, 4], torch.uint8)
    try:
        fd = handle._ensure_open()
        assert handle._ensure_open() == fd
        hint.assert_called_once_with(fd, 0, 0, os.POSIX_FADV_RANDOM)
        assert os.pread(fd, 4, 4) == bytes(range(4, 8))
    finally:
        handle.close()


def test_finished_wrong_guess_releases_capacity(monkeypatch):
    from exllamav3.modules import row_table as rt

    monkeypatch.setattr(rt, "PREFETCH_ENABLED", True)
    t = rt.RowTable("test", ["test"])
    t.stores = []
    t._pins = [SimpleNamespace(held = False) for _ in range(rt.MAX_PIN_SETS)]
    def acquire(n):
        pin = next(p for p in t._pins if not p.held)
        pin.held = True
        return pin
    t._acquire_pin = acquire
    t._stage = lambda *args: None
    try:
        t.prefetch(torch.tensor([[1]]), 1, None, speculative = True)
        t._pending[0]["future"].result(timeout = 5)
        t.prefetch(torch.tensor([[2]]), 1, None)
        t.prefetch(torch.tensor([[3]]), 1, None, speculative = True)
        assert [e["ids"].item() for e in t._pending] == [2, 3]
    finally:
        t.close()
