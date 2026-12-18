"""Tests for H3: sync-free candidate-restricted indexer scoring (single-job and MULTIROW)."""

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.attention_fn.dsa_triton import dsa_indexer_scores, dsa_indexer_cand_scores


def _ref_cand_topk(q_idx, wts, idx_pool, cand_idx, bs, ec, pos0, compress_rate, k, block_table=None, epp=0):
    """Reference dense-mask + nonzero() selection from pre-H3 DSV4Attention._indexer_topk."""
    seq = q_idx.shape[0]
    dev = q_idx.device
    nb = ec // bs + 1
    K_pad = -(-k // 32) * 32
    sel = torch.empty((seq, K_pad), dtype = torch.int32, device = dev)
    ninf = -float("inf")
    drop = torch.ones((seq, nb + 1), dtype = torch.bool, device = dev)
    drop.scatter_(1, torch.where(cand_idx < 0, nb, cand_idx).long(), False)
    drop = drop[:, :nb]
    ent = ((~drop).any(dim = 0).nonzero() * bs + torch.arange(bs, device = dev)).flatten()
    ent = ent[ent < ec]
    rows = ent if block_table is None else block_table.reshape(-1)[ent // epp].long() * epp + ent % epp
    scores = dsa_indexer_scores(q_idx, wts, idx_pool[rows], ent.numel() * compress_rate, compress_rate, ent.numel())
    vis = (pos0 + 1 + torch.arange(0, seq, device = dev)) // compress_rate
    scores.masked_fill_(drop[:, ent // bs], ninf)
    scores.masked_fill_(ent >= vis[:, None], ninf)
    ext.dsa_topk(scores, sel, min(k, ent.numel()), None, 0)
    sel.copy_(torch.where(sel < 0, sel, ent.int()[sel.clamp(min = 0)]))
    return sel


def _cand_topk(q_idx, wts, idx_pool, cand_idx, bs, ec, pos0, compress_rate, k, block_table=None, epp=0):
    seq = q_idx.shape[0]
    K_pad = -(-k // 32) * 32
    sel = torch.empty((seq, K_pad), dtype = torch.int32, device = q_idx.device)
    scores = dsa_indexer_cand_scores(
        q_idx, wts, idx_pool, cand_idx, bs, pos0, compress_rate, ec,
        block_table = block_table, epp = epp,
    )
    ext.dsa_topk(scores, sel, min(k, scores.shape[1]), None, 0)
    c_pos = sel.clamp(min = 0)
    blk = torch.gather(cand_idx, 1, (c_pos // bs).long())
    sel.copy_(torch.where(sel < 0, sel, blk * bs + (c_pos % bs).int()))
    return sel


def _make_sorted_cand(seq, nb, k_blk, dev, seed, allow_drops=True):
    g = torch.Generator(device = "cpu").manual_seed(seed)
    rows = []
    for r in range(seq):
        n_keep = k_blk if not allow_drops else max(1, k_blk - (r % 5) * (k_blk // 8))
        n_keep = min(n_keep, nb)
        perm = torch.randperm(nb, generator = g)[:n_keep].sort().values.to(torch.int32)
        row = torch.full((k_blk,), -1, dtype = torch.int32)
        row[:n_keep] = perm
        rows.append(row)
    return torch.stack(rows, dim = 0).to(dev)


@pytest.mark.parametrize("seq", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("ties", [False, True])
def test_cand_fewq_bit_exact_vs_ref(seq, paged, ties):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    dev = torch.device("cuda:0")
    torch.manual_seed(777 + seq + int(paged) * 100 + int(ties) * 1000)

    Hi, Di = 32, 128
    bs = 8
    k_blk = 2048
    k = 512
    ec = 24003  # non-multiple of bs and page_size
    pos0 = ec - seq
    epp = 256 if paged else 0
    num_pages = -(-ec // 256) + 8

    q_idx = torch.randn((seq, Hi, Di), dtype = torch.half, device = dev) * 0.25
    wts = torch.randn((seq, Hi), dtype = torch.half, device = dev) * 0.25
    if paged:
        idx_pool = torch.randn((num_pages * epp, Di), dtype = torch.half, device = dev) * 0.25
        if ties:
            # Force heavy exact FP16 score ties across blocks
            idx_pool[:] = idx_pool[:16].repeat(idx_pool.shape[0] // 16, 1)
        bt = torch.randperm(num_pages, dtype = torch.int32, device = dev).unsqueeze(0)
    else:
        idx_pool = torch.randn((ec, Di), dtype = torch.half, device = dev) * 0.25
        if ties:
            idx_pool[:] = idx_pool[:16].repeat(-(-ec // 16), 1)[:ec]
        bt = None

    nb = ec // bs + 1
    cand_idx = _make_sorted_cand(seq, nb, k_blk, dev, seed = 99 + seq)

    with torch.inference_mode():
        ref = _ref_cand_topk(q_idx, wts, idx_pool, cand_idx, bs, ec, pos0, 1, k, block_table = bt, epp = epp)
        got = _cand_topk(q_idx, wts, idx_pool, cand_idx, bs, ec, pos0, 1, k, block_table = bt, epp = epp)

    assert torch.equal(got, ref), f"Mismatch seq={seq} paged={paged} ties={ties}"


@pytest.mark.parametrize("bsz", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("S", [1, 2, 4])
def test_cand_fewq_multirow_parity(bsz, S):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    dev = torch.device("cuda:0")
    torch.manual_seed(900 + bsz * 10 + S)

    Hi, Di = 32, 128
    bs = 8
    k_blk = 2048
    k = 512
    epp = 256
    ecs = [18000 + j * 1337 + (j % 7) for j in range(bsz)]
    max_ec = max(ecs)
    npr = -(-max_ec // epp) + 2
    num_pages = npr * bsz + 16

    q_idx = torch.randn((bsz, S, Hi, Di), dtype = torch.half, device = dev) * 0.25
    wts = torch.randn((bsz, S, Hi), dtype = torch.half, device = dev) * 0.25
    idx_pool = torch.randn((num_pages * epp, Di), dtype = torch.half, device = dev) * 0.25

    bt_rows = []
    perm = torch.randperm(num_pages, dtype = torch.int32)
    for j in range(bsz):
        bt_rows.append(perm[j * npr : (j + 1) * npr])
    bt = torch.stack(bt_rows, dim = 0).to(dev)

    pos_l = [ecs[j] - S for j in range(bsz)]
    cands = [_make_sorted_cand(S, ecs[j] // bs + 1, k_blk, dev, seed = 500 + j * 17) for j in range(bsz)]
    cand_all = torch.cat(cands, dim = 0)  # (B*S, k_blk)

    with torch.inference_mode():
        refs = [
            _ref_cand_topk(
                q_idx[j], wts[j], idx_pool, cands[j], bs, ecs[j], pos_l[j], 1, k,
                block_table = bt[j : j + 1], epp = epp,
            )
            for j in range(bsz)
        ]
        ref = torch.cat(refs, dim = 0)

        a_pos = torch.tensor(pos_l, dtype = torch.int32, device = dev)
        a_ec = torch.tensor(ecs, dtype = torch.int32, device = dev)
        R = bsz * S
        scores = dsa_indexer_cand_scores(
            q_idx.view(R, Hi, Di), wts.view(R, Hi), idx_pool, cand_all, bs,
            a_pos, 1, a_ec, block_table = bt, epp = epp, multirow_seq = S,
        )
        K_pad = -(-k // 32) * 32
        sel = torch.empty((R, K_pad), dtype = torch.int32, device = dev)
        ext.dsa_topk(scores, sel, min(k, scores.shape[1]), None, 0)
        c_pos = sel.clamp(min = 0)
        blk = torch.gather(cand_all, 1, (c_pos // bs).long())
        sel.copy_(torch.where(sel < 0, sel, blk * bs + (c_pos % bs).int()))

    assert torch.equal(sel, ref), f"MULTIROW mismatch bsz={bsz} S={S}"


def test_cand_fewq_fewer_than_k_valid():
    """When dropped blocks + causal bound leave < k valid entries, extra slots pad with -1."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    dev = torch.device("cuda:0")
    torch.manual_seed(111)
    Hi, Di, bs, k_blk, k, ec = 32, 128, 8, 64, 512, 100
    q_idx = torch.randn((2, Hi, Di), dtype = torch.half, device = dev) * 0.25
    wts = torch.randn((2, Hi), dtype = torch.half, device = dev) * 0.25
    idx_pool = torch.randn((ec, Di), dtype = torch.half, device = dev) * 0.25
    cand_idx = torch.full((2, k_blk), -1, dtype = torch.int32, device = dev)
    cand_idx[0, :3] = torch.tensor([0, 2, 12], dtype = torch.int32, device = dev)  # block 12 has only 4 valid entries (<100)
    cand_idx[1, :1] = torch.tensor([1], dtype = torch.int32, device = dev)
    with torch.inference_mode():
        ref = _ref_cand_topk(q_idx, wts, idx_pool, cand_idx, bs, ec, ec - 2, 1, k)
        got = _cand_topk(q_idx, wts, idx_pool, cand_idx, bs, ec, ec - 2, 1, k)
    assert torch.equal(got, ref)
    assert (got[0] >= 0).sum().item() == 19  # 8 + 8 + 3 (pos0=98 -> vis=99 -> entries 96,97,98)
    assert (got[1] >= 0).sum().item() == 8
