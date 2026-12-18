"""Tests for DSpark window-trimmed sampling (H1) and batched NC_BLOCK attention (H4)."""

from types import SimpleNamespace

import pytest
import torch

from exllamav3.modules.arch_specific.dspark import DSparkAttention
from exllamav3.modules.attention_fn.dsa_triton import dsa_attn
from exllamav3.util.rope import yarn_inv_freq
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_dspark_coloc import _make_stub_mtp, _make_fp16_linear


@pytest.mark.parametrize("bsz", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("window", [1, 2, 3, 5, 7])
def test_dspark_sample_window_trim_parity(monkeypatch, bsz, window):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1") if torch.cuda.device_count() >= 2 else dev0

    with torch.inference_mode():
        mtp, target = _make_stub_mtp(dev0, dev1, seed = 41 + bsz)
        monkeypatch.setenv("EXL3_DSPARK_COLOC_MARKOV", "1")
        mtp.attach_to(target)

        # Spy on lm_head input width to confirm trimming actually reduces rows projected
        lm = target.modules[0]
        orig_lm_fwd = lm.forward
        seen_seq = []

        def spy_lm_fwd(x, params):
            seen_seq.append(x.shape[1])
            return orig_lm_fwd(x, params)

        lm.forward = spy_lm_fwd

        g = torch.Generator().manual_seed(100 + bsz * 10 + window)
        s_full = 5
        state = torch.randn((bsz, s_full, 64), generator = g, dtype = torch.half).to(dev0)
        prenorm = torch.randn((bsz, s_full, 64), generator = g, dtype = torch.float).to(dev0)
        seed_ids = torch.randint(0, 128, (bsz, 1), generator = g, dtype = torch.long).pin_memory()

        p_full = {"dspark_seed_ids": seed_ids, "dspark_prenorm": prenorm}
        out_full = mtp.sample_from_state(state, p_full).cpu()
        assert seen_seq[-1] == s_full

        p_trim = {"dspark_seed_ids": seed_ids, "dspark_prenorm": prenorm, "draft_window": window}
        out_trim = mtp.sample_from_state(state, p_trim).cpu()
        expected_s = min(window, s_full)
        assert seen_seq[-1] == expected_s
        assert out_trim.shape == (bsz, expected_s + 1)
        assert torch.equal(out_trim, out_full[:, : expected_s + 1])
        assert p_trim["draft_confidence_len"] == min(p_full["draft_confidence_len"], expected_s)


def test_dspark_sample_window_trim_respects_stats_and_calibrator(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    dev0 = torch.device("cuda:0")
    with torch.inference_mode():
        mtp, target = _make_stub_mtp(dev0, dev0, seed = 55)
        monkeypatch.setenv("EXL3_DSPARK_COLOC_MARKOV", "0")
        mtp.attach_to(target)

        g = torch.Generator().manual_seed(55)
        state = torch.randn((2, 5, 64), generator = g, dtype = torch.half).to(dev0)
        prenorm = torch.randn((2, 5, 64), generator = g, dtype = torch.float).to(dev0)
        seed_ids = torch.randint(0, 128, (2, 1), generator = g, dtype = torch.long)

        # export_draft_conf disables trimming
        p_cal = {
            "dspark_seed_ids": seed_ids,
            "dspark_prenorm": prenorm,
            "draft_window": 1,
            "export_draft_conf": True,
        }
        out_cal = mtp.sample_from_state(state, p_cal)
        assert out_cal.shape == (2, 6)

        # _conf_stats disables trimming
        mtp._conf_stats = []
        p_st = {"dspark_seed_ids": seed_ids, "dspark_prenorm": prenorm, "draft_window": 1}
        out_st = mtp.sample_from_state(state, p_st)
        assert out_st.shape == (2, 6)
        assert len(mtp._conf_stats) == 1 and len(mtp._conf_stats[0]) == 5


@pytest.mark.parametrize("bsz", [1, 2, 3, 4, 8])
def test_dsa_attn_nc_block_multirow_parity(bsz):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    dev = torch.device("cuda:0")
    torch.manual_seed(123 + bsz)

    H, D, rd = 64, 512, 64
    groups = 8
    hpg = H // groups
    s = 5
    sliding_window = 128
    ring_rows = 512
    num_slots = max(bsz + 2, 10)

    q = torch.randn((bsz, s, H, D), dtype = torch.half, device = dev) * 0.25
    kv = torch.randn((bsz, s, D), dtype = torch.half, device = dev) * 0.25
    ring = torch.randn((num_slots, ring_rows, D), dtype = torch.half, device = dev) * 0.25
    sinks = torch.randn((H,), dtype = torch.float, device = dev) * 0.1
    inv_neg = -yarn_inv_freq(rd, 10000.0, dev)
    scale = D ** -0.5

    # Mix empty history (p0=0), partial window, exact window, and shifted ring_beg
    base_cases = [
        (0, 0),
        (17, 0),
        (128, 0),
        (500, 256),
        (384, 256),
        (1024, 768),
        (5, 0),
        (2049, 1792),
    ]
    slots = list(reversed(range(bsz)))  # non-trivial slot permutation
    pos_l, floor_l, beg_l = [], [], []
    max_hist = 0
    for r in range(bsz):
        p0, beg = base_cases[r % len(base_cases)]
        hist = min(sliding_window, p0)
        assert p0 - beg >= hist and p0 - beg <= ring_rows
        pos_l.append(p0)
        floor_l.append(p0 - hist)
        beg_l.append(beg)
        max_hist = max(max_hist, hist)

    pc0 = torch.empty((1, D - rd), dtype = torch.half, device = dev)
    pr0 = torch.empty((1, rd), dtype = torch.half, device = dev)
    bt0 = torch.zeros((1, 1), dtype = torch.int32, device = dev)

    # Serial reference
    ref_outs = []
    for r in range(bsz):
        p0 = pos_l[r]
        hist = min(sliding_window, p0)
        ref_outs.append(
            dsa_attn(
                q[r].contiguous(),
                pc0, pr0, bt0,
                sinks = sinks,
                ring = ring[slots[r]],
                kv_chunk = kv[r].contiguous(),
                win_len = hist + s,
                win_floor = floor_l[r],
                ring_beg = beg_l[r],
                pool_len = 0,
                q_pos0 = p0,
                compress_rate = 1,
                scale = scale,
                derot_inv_freq = inv_neg,
                groups = groups,
                group_major = True,
                nc_block = True,
                out = torch.empty((groups, s, hpg * D), dtype = torch.half, device = dev),
            )
        )
    ref = torch.cat(ref_outs, dim = 1)  # (G, bsz * s, hpg * D)

    # Batched MULTIROW NC_BLOCK
    arr = torch.tensor(
        [pos_l, floor_l, beg_l, [0] * bsz, slots],
        dtype = torch.int32,
        device = dev,
    )
    bat = dsa_attn(
        q.view(bsz * s, H, D).contiguous(),
        pc0, pr0, bt0,
        sinks = sinks,
        ring = ring,
        kv_chunk = kv.view(bsz * s, D).contiguous(),
        win_len = max_hist + s,
        pool_len = 0,
        compress_rate = 1,
        scale = scale,
        derot_inv_freq = inv_neg,
        groups = groups,
        group_major = True,
        nc_block = True,
        multirow = dict(
            q_pos = arr[0],
            win_floor = arr[1],
            ring_beg = arr[2],
            pool_len = arr[3],
            k_len = arr[3],
            slot_ids = arr[4],
            ring_stride = ring_rows * D,
            seq = s,
        ),
    )

    assert bat.shape == ref.shape
    max_diff = (bat.float() - ref.float()).abs().max().item()
    assert max_diff == 0.0, f"bsz={bsz}: NC_BLOCK multirow max_diff={max_diff}"


@pytest.mark.parametrize("bsz", [1, 2, 4, 8])
@pytest.mark.parametrize("q_head_norm", [False, True])
def test_dspark_attention_forward_batched_parity(bsz, q_head_norm):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    dev = torch.device("cuda:0")
    torch.manual_seed(321 + bsz + int(q_head_norm) * 100)

    hidden = 256
    q_lora = 128
    o_lora = 64
    H, D, rd = 16, 128, 64
    groups = 4
    hpg = H // groups
    s = 5
    sliding_window = 64
    ring_rows = 256
    num_slots = max(bsz + 2, 10)

    attn = object.__new__(DSparkAttention)
    attn.key = "mtp.0.attn"
    attn.layer_idx = 0
    attn.layer_type = "sliding"
    attn.hidden_size = hidden
    attn.num_q_heads = H
    attn.head_dim = D
    attn.rope_head_dim = rd
    attn.o_groups = groups
    attn.o_lora_rank = o_lora
    attn.sliding_window = sliding_window
    attn.rms_norm_eps = 1e-6
    attn.out_dtype = torch.float
    attn.sm_scale = D ** -0.5
    attn.q_head_norm = q_head_norm
    attn.tp_mode = False
    attn.device = dev
    attn.wo_a_multi = None
    attn.woa_indices = None
    attn.woa_multi_ready = True  # fp16 stub linears

    attn.sinks = torch.randn((H,), dtype = torch.float, device = dev) * 0.1
    attn.inv_freq_main = yarn_inv_freq(rd, 10000.0, dev)
    attn.inv_freq_main_neg = -attn.inv_freq_main
    attn.kv_norm_w = torch.ones((D,), dtype = torch.half, device = dev)
    attn.q_ones = torch.ones((D,), dtype = torch.half, device = dev)

    attn.q_a = _make_fp16_linear(torch.randn((hidden, q_lora), dtype = torch.half) * 0.05, dev)
    attn.q_b = _make_fp16_linear(torch.randn((q_lora, H * D), dtype = torch.half) * 0.05, dev)
    attn.wkv = _make_fp16_linear(torch.randn((hidden, D), dtype = torch.half) * 0.05, dev)
    attn.wo_a = [
        _make_fp16_linear(torch.randn((hpg * D, o_lora), dtype = torch.half) * 0.05, dev)
        for _ in range(groups)
    ]
    attn.wo_b = _make_fp16_linear(torch.randn((groups * o_lora, hidden), dtype = torch.half) * 0.05, dev)
    _wob_inner = attn.wo_b.inner
    attn.wo_b.forward = lambda x, params, out_dtype = None: _wob_inner.forward(x, params, out_dtype = out_dtype)
    attn.q_norm = SimpleNamespace(
        forward = lambda t, params, out_dtype = None: (
            t.float() * torch.rsqrt(t.float().pow(2).mean(-1, keepdim = True) + 1e-6)
        ).to(out_dtype or t.dtype)
    )

    ring = torch.randn((num_slots, ring_rows, D), dtype = torch.half, device = dev) * 0.25
    rsl = SimpleNamespace(ring = ring, ring_rows = ring_rows)
    cache_stub = SimpleNamespace(get_recurrent_layer = lambda li: rsl)

    pos_beg = [(0, 0), (13, 0), (64, 0), (350, 256), (200, 128), (512, 384), (7, 0), (410, 256)]
    rsg = [
        SimpleNamespace(
            cache = cache_stub,
            slot = (bsz - 1 - r) + 1,
            position = pos_beg[r % len(pos_beg)][0],
            window_beg = pos_beg[r % len(pos_beg)][1],
        )
        for r in range(bsz)
    ]
    seqlens = torch.tensor([rs.position for rs in rsg], dtype = torch.int32)
    x = torch.randn((bsz, s, hidden), dtype = torch.half, device = dev) * 0.25

    with torch.inference_mode():
        y_bat = attn.forward(x, {"recurrent_states": rsg, "cache_seqlens": seqlens})
        refs = [
            attn.forward(
                x[r : r + 1].contiguous(),
                {"recurrent_states": [rsg[r]], "cache_seqlens": seqlens[r : r + 1]},
            )
            for r in range(bsz)
        ]
        y_ref = torch.cat(refs, dim = 0)

    assert y_bat.shape == y_ref.shape
    max_diff = (y_bat.float() - y_ref.float()).abs().max().item()
    # FP16 cuBLAS batched GEMM vs single-row GEMM may differ by ~1e-3 in fp16 accumulation
    assert max_diff < 5e-3, f"bsz={bsz}, q_head_norm={q_head_norm}: max_diff={max_diff}"
