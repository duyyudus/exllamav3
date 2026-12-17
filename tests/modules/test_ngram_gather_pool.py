"""Unit tests for lock-free narrow-window GatherPool in ngram_gather_cpu."""

import os
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext


@pytest.mark.skipif(os.name == "nt", reason = "Linux pread GatherPool test")
@pytest.mark.parametrize("pattern", ["single", "decode_16", "prefill_4096", "coalesced_mixed"])
def test_ngram_gather_cpu_bit_exact(tmp_path, monkeypatch, pattern):
    num_rows = 12000
    row_bytes = 256
    base_offset = 664
    rng = torch.Generator().manual_seed(20261217)
    table = torch.randint(0, 256, (num_rows, row_bytes), dtype = torch.uint8, generator = rng)
    path = tmp_path / "engram.bin"
    with open(path, "wb") as f:
        f.write(bytes(base_offset))
        f.write(table.numpy().tobytes())

    if pattern == "single":
        uids = torch.arange(100, 112, dtype = torch.int64)
    elif pattern == "decode_16":
        uids = torch.arange(0, 16 * 17, 17, dtype = torch.int64)
    elif pattern == "prefill_4096":
        uids = torch.arange(0, 4096 * 2, 2, dtype = torch.int64)
    else:
        # Mix of consecutive runs and scattered rows across > 2,000 runs
        parts = []
        pos = 0
        for k in range(2500):
            run = 1 + (k % 3)
            if pos + run >= num_rows:
                break
            parts.append(torch.arange(pos, pos + run, dtype = torch.int64))
            pos += run + 2
        uids = torch.cat(parts)

    uid_base = 1000
    shifted = uids + uid_base
    out = torch.empty((uids.numel(), row_bytes), dtype = torch.uint8)
    fd = os.open(path, os.O_RDONLY)
    try:
        for step in (None, "8", "32"):
            if step is None:
                monkeypatch.delenv("EXL3_NGRAM_GATHER_STEP", raising = False)
            else:
                monkeypatch.setenv("EXL3_NGRAM_GATHER_STEP", step)
            out.zero_()
            ext.ngram_gather_cpu(fd, base_offset, row_bytes, shifted, uid_base, out)
            assert torch.equal(out, table.index_select(0, uids))
    finally:
        os.close(fd)
