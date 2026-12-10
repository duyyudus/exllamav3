"""
SafetensorsCollection slab-arena rollback past end_deferred_load(keep_snapshot=True): during autosplit loading,
a module can finish its deferred weight load and only fail later in its measuring forward or headroom check.
Keeping arena_snapshot until commit_deferred_load() ensures abort_deferred_load() restores the open-block list
and drops every 128 MiB slab opened exclusively for the rolled-back module.
"""

import gc
from types import SimpleNamespace
import torch
import pytest

from exllamav3.loader.safetensors import SafetensorsCollection, VariantSafetensorsCollection


def _empty_stc():
    stc = SafetensorsCollection.__new__(SafetensorsCollection)
    stc.deferred_mode = False
    stc.deferred_arena = True
    stc.arena_enable = True
    stc.arena = {}
    stc.arena_snapshot = None
    stc.metrics = SimpleNamespace(total_chunks = 0, time_elapsed = 0.0, deferred_passes = 0)
    stc._reset_deferred()
    return stc


@pytest.mark.nogpu
def test_keep_snapshot_rolls_back_after_end_deferred_load():
    stc = _empty_stc()
    dev = torch.device("cpu")

    # Seed an already-committed open block in the arena
    blk0 = torch.empty(1024, dtype = torch.uint8, device = dev)
    stc.arena[dev] = [stc._arena_entry(blk0, 256)]

    # Second module opens a deferred bracket, adds a new block, closes with keep_snapshot=True,
    # then fails post-load and rolls back
    stc.begin_deferred_load(arena = True)
    blk1 = torch.empty(1024, dtype = torch.uint8, device = dev)
    stc.arena[dev][0][1] = 512
    stc.arena[dev].append(stc._arena_entry(blk1, 512))
    stc.end_deferred_load(keep_snapshot = True)
    assert stc.deferred_mode is False
    assert stc.arena_snapshot is not None

    # Simulate post-load headroom failure rollback
    stc.abort_deferred_load()
    assert stc.arena_snapshot is None
    assert len(stc.arena[dev]) == 1
    assert stc.arena[dev][0][0] is blk0
    assert stc.arena[dev][0][1] == 256


def test_gpu_post_load_rollback_frees_arena_slabs(device):
    stc = _empty_stc()
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()

    # Commit a small tensor in slab 0
    stc.begin_deferred_load(arena = True)
    t_live = stc._arena_alloc((1024,), torch.float16, device, zeros = False, enabled = True)
    stc.end_deferred_load(keep_snapshot = True)
    stc.commit_deferred_load()
    base_alloc = torch.cuda.memory_allocated(device)

    # Second module opens multiple extra 128 MiB slabs, finishes end_deferred_load(keep_snapshot=True),
    # then aborts as if the measuring forward or headroom check failed
    stc.begin_deferred_load(arena = True)
    t_tmp = [
        stc._arena_alloc((8 << 20,), torch.uint8, device, zeros = False, enabled = True)
        for _ in range(36)
    ]
    stc.end_deferred_load(keep_snapshot = True)
    peak_alloc = torch.cuda.memory_allocated(device)
    assert peak_alloc >= base_alloc + (256 << 20)

    stc.abort_deferred_load()
    del t_tmp
    gc.collect()
    torch.cuda.empty_cache()
    after_alloc = torch.cuda.memory_allocated(device)
    assert after_alloc == base_alloc, (
        f"post-load rollback leaked {(after_alloc - base_alloc) >> 20} MiB of arena slabs"
    )
    assert t_live.numel() == 1024
    stc.release_arena()


@pytest.mark.nogpu
def test_variant_stc_forwards_keep_snapshot_and_commit():
    v = VariantSafetensorsCollection.__new__(VariantSafetensorsCollection)
    v.main = _empty_stc()
    v.stcs = [(None, None, _empty_stc())]
    v.begin_deferred_load(arena = True)
    v.end_deferred_load(keep_snapshot = True)
    assert v.main.arena_snapshot is not None
    assert v.stcs[0][2].arena_snapshot is not None
    v.commit_deferred_load()
    assert v.main.arena_snapshot is None
    assert v.stcs[0][2].arena_snapshot is None
