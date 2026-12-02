"""
BlockSparseMLP's fused decode tier (BC_BlockSparseMLP::run_bszN) runs an EXL3 shared expert as a one-expert fused coop
launch up to exl3_moe_shared_coop_get_max_bsz() rows (EXL3_MOE_SHARED_COOP_MAX_BSZ, default 1) and through
BC_GatedMLP's multi-row graph above it; either way the routed launch merges the result, through the sigmoid gate when
there is one. The module is built from random EXL3 tensors through the real loader. For every row count of the tier,
at both settings, the output must equal the routed-only module plus the standalone shared expert, over three calls
(BC_GatedMLP runs eager, then captures its graph, then replays it). The shared expert is about half the output or
more, so a dropped or ungated shared term cannot pass. A profiler count of coop launches checks that the setting
really switches the path.
"""

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules import BlockSparseMLP, GatedMLP
from exllamav3.modules.block_sparse_mlp import MAX_BSZN

from testlib.checkpoint import module_config
from testlib.exl3 import checkpoint_tensors, generator

pytestmark = pytest.mark.cuda_only

KEY = "model.layers.0.mlp"
H, I, I_SH, E, TOPK, K = 512, 256, 256, 8, 4, 4


def tensors(gated: bool, seed: int) -> dict:
    gen = generator(seed)
    t = {f"{KEY}.gate.weight": (torch.randn((E, H), generator = gen) * 0.1).half()}
    for e in range(E):
        for p, (k, n) in (("gate_proj", (H, I)), ("up_proj", (H, I)), ("down_proj", (I, H))):
            t.update(checkpoint_tensors(f"{KEY}.experts.{e}.{p}", k, n, K, gen))
    for p, (k, n) in (("gate_proj", (H, I_SH)), ("up_proj", (H, I_SH)), ("down_proj", (I_SH, H))):
        t.update(checkpoint_tensors(f"{KEY}.shared_expert.{p}", k, n, K, gen))
    if gated:
        t[f"{KEY}.shared_expert_gate.weight"] = (torch.randn((1, H), generator = gen) * 0.05).half()
    return t


def shared_mlp(config) -> GatedMLP:
    return GatedMLP(config, f"{KEY}.shared_expert", H, I_SH, key_up = "up_proj", key_gate = "gate_proj",
                    key_down = "down_proj", interm_dtype = torch.half, out_dtype = torch.float)


def moe(config, shared: bool, gated: bool) -> BlockSparseMLP:
    return BlockSparseMLP(
        config, KEY, H, I, E, TOPK,
        key_up = "experts.{expert_idx}.up_proj",
        key_gate = "experts.{expert_idx}.gate_proj",
        key_down = "experts.{expert_idx}.down_proj",
        key_routing_gate = "gate",
        key_shared_gate = "shared_expert_gate" if shared and gated else None,
        interm_dtype = torch.half,
        out_dtype = torch.float,
        shared_experts = shared_mlp(config) if shared else None,
    )


def build(tmp_path, device, gated: bool, seed: int):
    """(MoE with shared expert, routed-only MoE, standalone shared expert, shared gate weight or None)"""
    t = tensors(gated, seed)
    config = module_config(t, tmp_path)
    m, r, s = moe(config, True, gated), moe(config, False, gated), shared_mlp(config)
    for module in (m, r, s):
        module.load(device)
    assert m.bc is not None and m.bc_sh_exp and m.shared_coop_ok(), "the shared expert must qualify for sh_coop"
    gw = t[f"{KEY}.shared_expert_gate.weight"].to(device) if gated else None
    return m, r, s, gw


def run(module, x) -> torch.Tensor:
    # forward returns a view of a static buffer that the next layer's call overwrites
    return module.forward(x, {}).float().clone()


@pytest.fixture
def restore_max_bsz():
    saved = ext.exl3_moe_shared_coop_get_max_bsz()
    yield
    ext.exl3_moe_shared_coop_set_max_bsz(saved)


@pytest.mark.parametrize("gated", [False, True])
def test_shared_expert_dispatch(device, tmp_path, restore_max_bsz, gated):
    m, r, s, gw = build(tmp_path, device, gated, seed = 10 + gated)
    torch.manual_seed(20 + gated)
    for max_bsz in (1, MAX_BSZN):
        ext.exl3_moe_shared_coop_set_max_bsz(max_bsz)
        assert ext.exl3_moe_shared_coop_get_max_bsz() == max_bsz
        for rows in range(1, MAX_BSZN + 1):
            x = (torch.randn((1, rows, H), device = device) * 0.5).half()
            routed, shared = run(r, x), run(s, x)
            if gw is not None:
                shared = torch.sigmoid(x.float() @ gw.float().T) * shared
            ref = routed + shared
            assert shared.norm() > 0.3 * ref.norm(), "shared term too small for the check to mean anything"
            for call in range(3):
                y = run(m, x)
                rel = ((y - ref).norm() / ref.norm()).item()
                assert rel < 2e-2, f"max_bsz {max_bsz}, {rows} rows, call {call}: rel err {rel:.2e}"


def test_shared_expert_dispatch_switch(device, tmp_path, restore_max_bsz):
    from torch.profiler import ProfilerActivity, profile
    m, _, _, _ = build(tmp_path, device, False, seed = 30)
    x = (torch.randn((1, 2, H), device = device) * 0.5).half()

    def coop_launches(max_bsz):
        ext.exl3_moe_shared_coop_set_max_bsz(max_bsz)
        run(m, x)
        torch.cuda.synchronize()
        with profile(activities = [ProfilerActivity.CUDA]) as prof:
            run(m, x)
            torch.cuda.synchronize()
        return sum(1 for e in prof.events() if e.device_type.name == "CUDA" and "exl3_moe_coop" in e.name)

    # 2 rows: the shared expert's own coop launch only when 2 <= max_bsz
    assert coop_launches(MAX_BSZN) > coop_launches(1) > 0
