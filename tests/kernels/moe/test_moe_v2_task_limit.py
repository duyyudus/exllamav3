"""
The v2 prefill MoE kernel's scheduler keeps a phase's task count in 16 bits (pack_state): an expert range whose
largest expert needs more tasks in a phase runs on the baseline kernel instead (v2_tasks_fit in exl3_moe.cu), with
the same result. Small dimensions, so the over-limit expert is cheap: the HAD_IN / HAD_GUAD phases take 4 rows per
task, and 4 * 65536 rows make 65536 tasks, one past the field.
"""
import torch

from exllamav3.ext import exllamav3_ext as ext
from testlib.exl3 import rand_experts
from testlib.moe import contiguous_layout, expert_ptr_tables, experts_to

H = I = 128
K = 4
ROWS = 4 * 65536


def launch(variant, y, layout, tabs, device):
    expert_count, token_sorted, weight_sorted = layout
    # One expert group: the staging buffers' first dimension is the kernel's concurrency
    bufs = [torch.empty((1, ROWS, dim), dtype = torch.half, device = device) for dim in (H, H, I, I)]
    out = torch.zeros((ROWS, H), dtype = torch.float, device = device)
    ext.exl3_moe_set_variant(variant)
    try:
        ext.exl3_moe(y, out, expert_count, token_sorted, weight_sorted, *bufs, 0, K, K, K,
                     *tabs["g"], *tabs["u"], *tabs["d"], False, True, False, True, False, True, 0.0, -1,
                     None, None, 1, ROWS, 64)
        torch.cuda.synchronize()
    finally:
        ext.exl3_moe_set_variant(-1)   # back to EXL3_MOE_PREFILL_VARIANT / the default
    return out


def test_task_count_past_16_bits_runs_on_the_baseline_kernel(device):
    gen = torch.Generator().manual_seed(0)
    ex = experts_to(rand_experts(1, H, I, K, gen), device)
    y = (torch.randn((ROWS, H), generator = gen) * 0.05).half().to(device)
    weight_sorted = (torch.rand((ROWS,), generator = gen) * 0.5 + 0.5).half().to(device)
    token_sorted, expert_count, _ = contiguous_layout([ROWS], device)
    layout = (expert_count, token_sorted, weight_sorted)
    tabs = expert_ptr_tables(ex, device)

    default = launch(3, y, layout, tabs, device)
    baseline = launch(0, y, layout, tabs, device)
    assert default.abs().max().item() > 0
    assert torch.equal(default, baseline), "an over-limit expert range did not fall back to the baseline kernel"
