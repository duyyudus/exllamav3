"""
DeepSeek-V4.1 local per-GPU attention regression tests across two GPUs:
- Reusing a params dict across multi-chunk cached forwards (both via model.forward and via direct
  module-by-module calls) refreshes dsv4_shared / rows_pulled and matches fresh-params logits.
- DeepseekV41Model.prepare_inputs replaces dsv4_shared without mutating the old dict (pipelined
  prefill safety) and leaves it intact during quant_preserve conversion passes.
- Direct cached forward without an explicit block_table moves the fallback kl.slot_bt() onto the
  reader's device and matches explicit block_table logits.
- Legacy preserved conversion state ("cand" dense boolean mask) is converted losslessly to
  cand_idx / cand_cols with bit-identical top-k indices.
"""

import json
import os

import pytest
import torch
from safetensors.torch import save_file

from exllamav3 import Config, Model
from exllamav3.architecture.deepseek_v41 import DeepseekV41Model
from exllamav3.cache.cache import Cache

from testlib.tiny_models import DSV4_TINY, dsv4_config_json


def make_dsv41_checkpoint(out_dir, seed: int = 19) -> str:
    torch.manual_seed(seed)
    c = dict(
        DSV4_TINY,
        num_hidden_layers = 4,
        compress_ratios = [1, 1, 1, 1],
        kv_source_layer_ids = [0],
        index_source_layer_ids = [0, 2],
        candidate_source_layer_id = 0,
        candidate_topk_blocks = 4,
        candidate_block_size = 4,
        index_head_dim = 128,
        index_topk = 8,
        num_hash_layers = 0,
        engram_layer_ids = [],
    )
    H = c["hidden_size"]
    hd = c["head_dim"]
    nh = c["num_attention_heads"]
    di = c["index_head_dim"]
    hc = c["hc_mult"]
    t = {}

    def w(name, *shape, scale = 0.02, dtype = torch.bfloat16):
        t[name] = (torch.randn(*shape, dtype = torch.float) * scale).to(dtype)

    def normw(name, dim):
        t[name] = (1.0 + 0.1 * torch.randn(dim)).to(torch.bfloat16)

    w("embed.weight", c["vocab_size"], H)
    w("head.weight", c["vocab_size"], H)
    normw("norm.weight", H)
    w("hc_head_fn", hc, hc * H, scale = 0.02, dtype = torch.float)
    t["hc_head_base"] = (0.1 * torch.randn(hc)).float()
    t["hc_head_scale"] = (1.0 + 0.1 * torch.randn(1)).float()

    for i in range(c["num_hidden_layers"]):
        L = f"layers.{i}"
        w(f"{L}.attn.wq_a.weight", c["q_lora_rank"], H)
        normw(f"{L}.attn.q_norm.weight", c["q_lora_rank"])
        w(f"{L}.attn.wq_b.weight", nh * hd, c["q_lora_rank"])
        w(f"{L}.attn.wkv.weight", hd, H)
        normw(f"{L}.attn.kv_norm.weight", hd)
        w(f"{L}.attn.wo_a.weight", c["o_groups"] * c["o_lora_rank"], nh * hd // c["o_groups"])
        w(f"{L}.attn.wo_b.weight", H, c["o_groups"] * c["o_lora_rank"])
        t[f"{L}.attn.attn_sink"] = (0.5 * torch.randn(nh)).float()
        if i in c["kv_source_layer_ids"]:
            w(f"{L}.attn.compressor.wkv.weight", hd, H)
            w(f"{L}.attn.compressor.wgate.weight", hd, H)
            normw(f"{L}.attn.compressor.norm.weight", hd)
            w(f"{L}.attn.indexer.wk.weight", di, hd)
            normw(f"{L}.attn.indexer.k_norm.weight", di)
        if i in c["index_source_layer_ids"]:
            w(f"{L}.attn.indexer.wq_b.weight", c["index_n_heads"] * di, c["q_lora_rank"])
            w(f"{L}.attn.indexer.weights_proj.weight", c["index_n_heads"], H)
        normw(f"{L}.attn_norm.weight", H)
        normw(f"{L}.ffn_norm.weight", H)
        for tag in ("attn", "ffn"):
            w(f"{L}.hc_{tag}_fn", (2 + hc) * hc, hc * H, scale = 0.02, dtype = torch.float)
            t[f"{L}.hc_{tag}_base"] = (0.1 * torch.randn((2 + hc) * hc)).float()
            t[f"{L}.hc_{tag}_scale"] = (1.0 + 0.1 * torch.randn(3)).float()
        w(f"{L}.ffn.gate.weight", c["n_routed_experts"], H, scale = 0.05)
        t[f"{L}.ffn.gate.bias"] = (0.05 * torch.randn(c["n_routed_experts"])).float()
        for e in range(c["n_routed_experts"]):
            w(f"{L}.ffn.experts.{e}.w1.weight", c["moe_intermediate_size"], H, scale = 0.05)
            w(f"{L}.ffn.experts.{e}.w3.weight", c["moe_intermediate_size"], H, scale = 0.05)
            w(f"{L}.ffn.experts.{e}.w2.weight", H, c["moe_intermediate_size"], scale = 0.05)
        w(f"{L}.ffn.shared_experts.w1.weight", c["moe_intermediate_size"], H, scale = 0.05)
        w(f"{L}.ffn.shared_experts.w3.weight", c["moe_intermediate_size"], H, scale = 0.05)
        w(f"{L}.ffn.shared_experts.w2.weight", H, c["moe_intermediate_size"], scale = 0.05)

    os.makedirs(out_dir, exist_ok = True)
    save_file(t, os.path.join(out_dir, "model.safetensors"))
    tc = dsv4_config_json(c)
    tc.pop("architectures", None)
    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "text_config": tc,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as fp:
        json.dump(cfg, fp, indent = 2)
    return out_dir


def load_two_gpu(model, dev0: torch.device, dev1: torch.device):
    """Place embed + hc_head + layers 0..1 on dev0 and layers 2..3 + norm + head on dev1."""
    split_idx = 4  # embed (0), hc_head (1), layer 0 (2), layer 1 (3) on dev0; layer 2+ on dev1
    for i, m in enumerate(model.modules):
        d = torch.device("cpu") if m.caps.get("prefer_cpu") else (dev0 if i < split_idx else dev1)
        m.load(d)
    model.output_device = model.modules[-1].device
    model.active_devices = [dev0.index, dev1.index]


@pytest.fixture(scope = "module")
def dsv41_two_gpu(tmp_path_factory):
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    d = tmp_path_factory.mktemp("dsv41_local")
    make_dsv41_checkpoint(str(d))
    config = Config.from_directory(str(d))
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens = 2048, max_batch_size = 2)
    load_two_gpu(model, torch.device("cuda:0"), torch.device("cuda:1"))
    yield model, cache
    model.unload()


def _run_chunks(model, cache, ids, chunks, *, reuse_params: bool, with_block_table: bool, direct_modules: bool):
    # Clear primary and replica KV pools between runs so a missed replica copy cannot
    # silently read leftover values written by an earlier run on the same input tokens.
    for layer in cache.layers.values():
        for t in layer.get_tensors():
            t.zero_()
    with torch.inference_mode():
        state = cache.get_new_state()
    try:
        bt = torch.arange(cache.max_num_tokens // 256, dtype = torch.int32).unsqueeze(0)
        shared_params = None
        outs = []
        a = 0
        for size in chunks:
            b = a + size
            if reuse_params and shared_params is not None:
                params = shared_params
            else:
                params = {"attn_mode": "flash_attn", "recurrent_states": [state]}
                if with_block_table:
                    params["block_table"] = bt
                if reuse_params:
                    shared_params = params
            with torch.inference_mode():
                if direct_modules:
                    x = ids[:, a:b]
                    params["input_ids"] = x
                    params["hc_pre"] = None
                    for m in model.modules:
                        x = m.prepare_for_device(x, params)
                        x = m.forward(x, params)
                    logits = x
                else:
                    logits = model.forward(input_ids = ids[:, a:b], params = params)
            outs.append(logits[0].float().cpu())
            if direct_modules:
                state.position += size
                state.post_advance()
            a = b
        return torch.cat(outs, dim = 0)
    finally:
        state.free()


def test_reused_params_matches_fresh_params_on_two_gpus(dsv41_two_gpu):
    """P1: Reusing params across chunks must not skip copying newly compressed KV rows to replicas."""
    model, cache = dsv41_two_gpu
    torch.manual_seed(41)
    ids = torch.randint(0, DSV4_TINY["vocab_size"], (1, 128), dtype = torch.long)
    fresh = _run_chunks(model, cache, ids, [64, 64], reuse_params = False, with_block_table = True, direct_modules = False)
    reused = _run_chunks(model, cache, ids, [64, 64], reuse_params = True, with_block_table = True, direct_modules = False)
    direct = _run_chunks(model, cache, ids, [64, 64], reuse_params = True, with_block_table = True, direct_modules = True)
    assert torch.equal(fresh, reused), f"model.forward reused params maxdiff={(fresh - reused).abs().max().item():.6f}"
    assert torch.equal(fresh, direct), f"direct module loop reused params maxdiff={(fresh - direct).abs().max().item():.6f}"


def test_prepare_inputs_pops_dsv4_shared_without_mutating_old_dict():
    """prepare_inputs must replace dsv4_shared without clearing an earlier pipelined chunk's dict."""
    m = DeepseekV41Model.__new__(DeepseekV41Model)
    m.hc_carry_pre = True
    old_shared = {0: {"rows_pulled": {(0, torch.device("cuda:1"))}}}
    params = {"dsv4_shared": old_shared}
    m.prepare_inputs(torch.zeros((1, 4), dtype = torch.long), params)
    assert "dsv4_shared" not in params
    assert 0 in old_shared and (0, torch.device("cuda:1")) in old_shared[0]["rows_pulled"]

    # Conversion passes preserve dsv4_shared across modules
    conv_params = {"dsv4_shared": old_shared, "quant_preserve": {}}
    m.prepare_inputs(torch.zeros((1, 4), dtype = torch.long), conv_params)
    assert conv_params["dsv4_shared"] is old_shared


def test_direct_cached_forward_without_block_table_on_two_gpus(dsv41_two_gpu):
    """P2: Fallback kl.slot_bt() must move to the reader's device instead of crashing on cross-GPU indexing."""
    model, cache = dsv41_two_gpu
    torch.manual_seed(42)
    ids = torch.randint(0, DSV4_TINY["vocab_size"], (1, 128), dtype = torch.long)
    explicit_bt = _run_chunks(model, cache, ids, [64, 64], reuse_params = False, with_block_table = True, direct_modules = False)
    fallback_bt = _run_chunks(model, cache, ids, [64, 64], reuse_params = False, with_block_table = False, direct_modules = False)
    assert torch.equal(explicit_bt, fallback_bt), (
        f"fallback slot_bt maxdiff={(explicit_bt - fallback_bt).abs().max().item():.6f}"
    )


def test_legacy_cand_mask_checkpoint_compat(dsv41_two_gpu):
    """P2: Resuming an older conversion checkpoint with dense boolean 'cand' converts losslessly to cand_idx."""
    model, _ = dsv41_two_gpu
    reader = model.modules[4].attn  # layer 2: candidate_mode == "use" on cuda:1
    assert reader.candidate_mode == "use"
    dev = reader.device
    seq, ec = 8, 32
    bs = reader.candidate_block_size
    nb = ec // bs + 1
    torch.manual_seed(43)
    x = torch.randn((1, seq, DSV4_TINY["hidden_size"]), dtype = torch.half, device = dev) * 0.1
    q_res = torch.randn((1, seq, DSV4_TINY["q_lora_rank"]), dtype = torch.half, device = dev) * 0.1
    idx_pool = torch.randn((ec, reader.index_head_dim), dtype = torch.half, device = dev) * 0.1

    # Build a dense legacy mask (True = dropped, False = kept) with varying kept counts per row (including 1 and 4)
    cand_cpu = torch.ones((seq, nb), dtype = torch.bool)
    cand_idx_ref = torch.full((seq, reader.candidate_topk_blocks), -1, dtype = torch.int32, device = dev)
    for r in range(seq):
        kept = [0] if r == 0 else [0, (r % (nb - 1)) + 1, min(nb - 1, r + 1)]
        kept = sorted(set(kept))[:reader.candidate_topk_blocks]
        for j, col in enumerate(kept):
            cand_cpu[r, col] = False
            cand_idx_ref[r, j] = col

    sh_new = {"cand_idx": cand_idx_ref, "cand_cols": nb}
    sh_old = {"cand": cand_cpu}  # on CPU, as load_preserves restores it
    with torch.inference_mode():
        idx_new, k_new = reader._indexer_topk(x, {}, q_res, idx_pool, ec, pos0 = ec - seq, shared = sh_new)
        idx_old, k_old = reader._indexer_topk(x, {}, q_res, idx_pool, ec, pos0 = ec - seq, shared = sh_old)

    assert "cand" not in sh_old and "cand_idx" in sh_old and sh_old["cand_cols"] == nb
    assert k_new == k_old and torch.equal(idx_new, idx_old)
