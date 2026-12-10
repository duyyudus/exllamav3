"""
Per-component expert stats persistence, draft_moe_cpu_split override, and cross-component pass park/wake:
- save_expert_stats groups modules by (model_dir, num_experts) so an MTP head (e.g. 128 experts) saves and
  reloads its own stats file alongside the main model (e.g. 384 experts)
- draft_moe_cpu_split lets non-text components override or disable moe_cpu_split independently
- exl3_moe_cpu_pass_park / exl3_moe_cpu_pass_wake park an idle worker cleanly without hanging subsequent work
  or shutdown
"""

import json
import os
from types import SimpleNamespace

import pytest
import torch

from exllamav3.model.config import InferParams
from exllamav3.modules import block_sparse_mlp_cpu as bsc
from exllamav3.modules.block_sparse_mlp_cpu import _expert_stats_load, _expert_stats_path, save_expert_stats

pytestmark = pytest.mark.nogpu


def _mod(config, key, num_experts, comp, hist_vals, perm = None, step_count = 0):
    return SimpleNamespace(
        config = config,
        key = key,
        num_experts = num_experts,
        cpu_component = comp,
        _split_hist = torch.tensor(hist_vals, dtype = torch.float32),
        _split_perm = perm,
        _split_step_count = step_count,
    )


def test_save_expert_stats_persists_both_text_and_mtp(monkeypatch, tmp_path):
    monkeypatch.setattr(bsc, "EXPERT_STATS_DIR", str(tmp_path))
    ip = InferParams()
    cfg = SimpleNamespace(directory = str(tmp_path / "model"), infer_params = ip)

    t0 = _mod(cfg, "layers.0.ffn", 6, "text", [10.0, 2.0, 1.0, 0.5, 0.2, 0.1],
              perm = [5, 4, 3, 2, 1, 0], step_count = bsc._STATS_MIN_STEPS)
    m0 = _mod(cfg, "mtp.0.ffn", 4, "mtp", [8.0, 3.0, 1.0, 0.5],
              perm = [3, 1, 2, 0], step_count = 0)
    ip.moe_cpu_swap_modules = [t0, m0]

    save_expert_stats(ip)

    text_loaded = _expert_stats_load(cfg, 6)
    mtp_loaded = _expert_stats_load(cfg, 4)
    assert "layers.0.ffn" in text_loaded
    assert "mtp.0.ffn" in mtp_loaded
    # Counts must be undone back to checkpoint expert order
    assert text_loaded["layers.0.ffn"] == pytest.approx([0.1, 0.2, 0.5, 1.0, 2.0, 10.0])
    assert mtp_loaded["mtp.0.ffn"] == pytest.approx([0.5, 3.0, 1.0, 8.0])
    assert _expert_stats_path(cfg, 6) != _expert_stats_path(cfg, 4)
    with open(_expert_stats_path(cfg, 4)) as f:
        assert json.load(f)["model_dir"] == os.path.abspath(cfg.directory)


def test_draft_moe_cpu_split_override():
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP

    def probe_split(comp, moe_split, draft_split):
        ip = InferParams()
        ip.moe_cpu_component = comp
        ip.moe_cpu_split = moe_split
        ip.draft_moe_cpu_split = draft_split
        m = BlockSparseMLP.__new__(BlockSparseMLP)
        m.config = SimpleNamespace(infer_params = ip)
        m.num_experts = 128
        m.cpu_split_first = None
        m.num_local_experts = 128
        m.routing_first = None
        m.gated = True
        m.activation_fn = "silu"
        called = []
        m.load_cpu_split = lambda device, split_k, **kw: called.append(split_k) or False
        m.cpu_maybe_split_load(torch.device("cuda:0"))
        return called

    assert probe_split("text", 107, 0) == [107]       # draft override does not affect text
    assert probe_split("mtp", 107, None) == [107]     # None inherits moe_cpu_split
    assert probe_split("mtp", 107, 0) == []           # 0 disables split on MTP
    assert probe_split("mtp", 107, 40) == [40]        # explicit per-layer MTP split


def test_pass_park_and_wake_shm_flags():
    import numpy as np
    from exllamav3.ext import exllamav3_ext as ext

    buf = np.zeros(256, dtype = np.uint8)
    u32 = np.frombuffer(buf, dtype = np.uint32)
    base = buf.ctypes.data

    ext.exl3_moe_cpu_pass_park(base)
    assert int(u32[17]) == 1   # pass_park @ 68
    assert int(u32[16]) == 0   # pass_wake @ 64 untouched

    ext.exl3_moe_cpu_pass_wake(base)
    assert int(u32[17]) == 0   # pass_park cleared before wake
    assert int(u32[16]) == 1   # pass_wake incremented
