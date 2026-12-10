"""
2-bit (K=2, !half_k) persistent prefill MoE kernel (exl3_moe_v2_kernel_k2): tests variants 1, 2 and 3 across
16 / 32 / 64 / 128-row tiles and dynamic-M dispatch against both the baseline v1 kernel (variant 0) and the
dense reconstruct reference (testlib.moe.expert_mlp_ref).
"""
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from testlib.exl3 import rand_experts
from testlib.moe import contiguous_layout, expert_mlp_ref, expert_ptr_tables, experts_to, moe_buffers

K = 2
CAP = 192


@pytest.mark.parametrize("dims", [(256, 128), (512, 256)])
@pytest.mark.parametrize("variant", [1, 2, 3])
def test_moe_v2_k2_matches_v1_and_ref(device, dims, variant):
    H, I = dims
    counts = [1, 7, 16, 17, 32, 33, 48, 64, 80, 96, 128, 160]
    E = len(counts)
    gen = torch.Generator().manual_seed(23)
    exd = experts_to(rand_experts(E, H, I, K, gen), device)
    tabs = expert_ptr_tables(exd, device)
    A = sum(counts)
    y = (torch.randn((A, H), generator = gen) * 0.05).half().to(device)
    weight_sorted = (torch.rand((A,), generator = gen) * 0.5 + 0.5).half().to(device)
    token_sorted, expert_count, starts = contiguous_layout(counts, device)
    bufs = moe_buffers(H, I, CAP, device)

    ref = torch.empty((A, H), dtype = torch.float, device = device)
    for e in range(E):
        a = int(starts[e])
        rows = slice(a, a + counts[e])
        ref[rows] = expert_mlp_ref(exd, e, y[rows], K, K) * weight_sorted[rows].float().unsqueeze(1)
    scale = ref.abs().max().item()
    assert scale > 0

    def run(var):
        out = torch.zeros((A, H), dtype = torch.float, device = device)
        ext.exl3_moe_set_variant(var)
        try:
            ext.exl3_moe(y, out, expert_count, token_sorted, weight_sorted, *bufs, 0, K, K, K,
                         *tabs["g"], *tabs["u"], *tabs["d"], False, True, False, True, False, True, 0.0, -1,
                         None, None, 1, CAP, 64)
            torch.cuda.synchronize(device)
        finally:
            ext.exl3_moe_set_variant(-1)
        return out

    v1 = run(0)
    v2 = run(variant)
    assert (v2 - ref).abs().max().item() <= 3e-3 * scale, f"k2 v2 (variant={variant}) vs dense ref"
    assert (v2 - v1).abs().max().item() <= 3e-3 * scale, f"k2 v2 (variant={variant}) vs v1"
