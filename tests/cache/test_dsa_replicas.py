"""
DSA pool replicas (local attention, cache/dsa.py): a replica is counted only once it is allocated, so a load that
runs out of memory while adding it (autosplit then tries the next device) leaves no reader counted that never
loaded; and the CPU page tier sees each replica as a copy of its pool, not as another pool.
"""

from types import SimpleNamespace

import pytest
import torch

import exllamav3.cache.dsa as dsa
from exllamav3.cache.dsa import CacheLayer_dsa


def pool_layer(device = "cuda:0"):
    layer = CacheLayer_dsa.__new__(CacheLayer_dsa)
    layer.device = torch.device(device)
    layer.replicas = {}
    layer.replica_refs = {}
    layer.pool_c = layer.pool_q = layer.pool_s = layer.pool_r = layer.pool_idx = None
    return layer


def test_a_replica_that_fails_to_allocate_is_not_counted(monkeypatch):
    def out_of_memory(primary, device):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(dsa, "DSAReplica", out_of_memory)
    layer = pool_layer()
    with pytest.raises(torch.OutOfMemoryError):
        layer.add_replica("cuda:1")
    assert layer.replica_refs == {}
    assert layer.replicas == {}


def test_replicas_are_counted_per_reader(monkeypatch):
    monkeypatch.setattr(dsa, "DSAReplica", lambda primary, device: SimpleNamespace(device = device))
    layer = pool_layer()
    layer.add_replica("cuda:1")
    layer.add_replica("cuda:1")
    layer.drop_replica("cuda:1")
    assert torch.device("cuda:1") in layer.replicas
    layer.drop_replica("cuda:1")
    assert layer.replicas == {} and layer.replica_refs == {}


def test_page_groups_pair_each_pool_with_its_replicas():
    layer = pool_layer("cpu")
    layer.pool_c = torch.zeros(2, 4, 8)
    layer.pool_r = torch.zeros(2, 4, 2)
    copies = [SimpleNamespace(get_tensors = lambda: [torch.ones(2, 4, 8), torch.ones(2, 4, 2)]) for _ in range(2)]
    layer.replicas = {torch.device(f"cuda:{i + 1}"): r for i, r in enumerate(copies)}
    groups = layer.get_page_groups()
    assert [t.shape[-1] for t, _ in groups] == [8, 2]
    assert all(len(mirrors) == 2 for _, mirrors in groups)
    assert all(m.shape == t.shape for t, mirrors in groups for m in mirrors)
    # get_tensors() still lists every copy, for page copies and defragmentation
    assert len(layer.get_tensors()) == 6


def test_side_streams_are_per_device_pair_and_created_once(device):
    # Readers on different devices pull from one owner in their own prefill threads; one stream per source
    # device made a reader's copy wait behind another reader's wait on a later chunk
    import threading

    src = torch.device(device)
    a = dsa._side_stream(src, "cuda:1")
    assert dsa._side_stream(src, torch.device("cuda", 1)) is a
    assert dsa._side_stream(src, "cuda:2") is not a
    assert a.device == src

    got = []
    barrier = threading.Barrier(8)

    def grab():
        barrier.wait()
        got.append(dsa._side_stream(src, "cuda:7"))

    threads = [threading.Thread(target = grab) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({id(s) for s in got}) == 1


def test_pull_tensor_copies_across_devices():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    t = torch.arange(1024, dtype = torch.float16, device = "cuda:0")
    written = dsa.mark_written(t.device)
    r = dsa.pull_tensor(t, written, torch.device("cuda:1"))
    torch.cuda.synchronize("cuda:1")
    assert r.device == torch.device("cuda:1") and torch.equal(r.cpu(), t.cpu())
