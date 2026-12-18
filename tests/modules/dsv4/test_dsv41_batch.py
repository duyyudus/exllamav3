"""
End-to-end multi-GPU tests for H2: batched DeepSeek-V4.1 attention (_forward_cached_batch),
covering sliding layers, rate-2 gated and rate-1 gateless pool owners, cross-GPU replica
pull_rows, shared top-k, candidate_mode source/use with heterogeneous context lengths in
the same batch, odd/even rate-2 emission, multi-step decode, reused params, and quantized pools.
"""

import json
import os

import pytest
import torch
from safetensors.torch import save_file

from exllamav3 import Config, Model
from exllamav3.cache.cache import Cache
from exllamav3.modules import dsv4 as dsv4_mod

from testlib.tiny_models import DSV4_TINY, dsv4_config_json


def make_full_dsv41_checkpoint(out_dir, seed: int = 29) -> str:
    """7-layer V4.1 checkpoint exercising every layer role in DeepSeek-V4.1-Flash-1214:
      L0: sliding (kv_source=None)
      L1: rate-2 gated KV owner + full indexer (kv_source=1)
      L2: rate-2 shared reader (kv_source=1, placed on GPU 1 -> cross-GPU replica + topk)
      L3: rate-1 gateless KV owner + candidate_mode='source' (kv_source=3)
      L4: rate-1 shared reader (kv_source=3, same GPU as L3)
      L5: rate-1 candidate_mode='use' reader (kv_source=3, placed on GPU 1 -> replica + cand_idx)
      L6: rate-1 shared reader (kv_source=3, GPU 1, shares L5's topk)
    """
    torch.manual_seed(seed)
    c = dict(
        DSV4_TINY,
        num_hidden_layers = 7,
        compress_ratios = [0, 2, 2, 1, 1, 1, 1],
        kv_source_layer_ids = [1, 3],
        index_source_layer_ids = [1, 3, 5],
        candidate_source_layer_id = 3,
        candidate_topk_blocks = 4,
        candidate_block_size = 4,   # cand threshold = 16 entries
        index_head_dim = 128,
        index_topk = 8,
        sliding_window = 16,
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
            if c["compress_ratios"][i] > 1:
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
        # Distinct expert biases so 1-ULP fp16 GEMM diffs don't flip random coin-toss routing
        t[f"{L}.ffn.gate.bias"] = torch.linspace(-1.0, 1.0, c["n_routed_experts"], dtype = torch.float)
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


def _load_split_two_gpu(model, dev0: torch.device, dev1: torch.device):
    # Modules: embed (0), hc_init (1), L0 (2), L1 (3), L2 (4), L3 (5), L4 (6), L5 (7), L6 (8), hc_head (9), norm (10), head (11)
    # Place L0, L1, L3, L4 on dev0 and L2, L5, L6 + tail on dev1 so BOTH L1->L2 and L3->L5,L6 cross GPUs!
    dev1_keys = {"layers.2", "layers.5", "layers.6"}
    for i, m in enumerate(model.modules):
        if m.caps.get("prefer_cpu"):
            d = torch.device("cpu")
        elif m.key in dev1_keys or i >= len(model.modules) - 3:
            d = dev1
        else:
            d = dev0
        m.load(d)
    model.output_device = model.modules[-1].device
    model.active_devices = [dev0.index, dev1.index]


@pytest.fixture(scope = "module")
def dsv41_full_two_gpu(tmp_path_factory):
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    d = tmp_path_factory.mktemp("dsv41_batch")
    make_full_dsv41_checkpoint(str(d))
    config = Config.from_directory(str(d))
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens = 9216, max_batch_size = 9)
    _load_split_two_gpu(model, torch.device("cuda:0"), torch.device("cuda:1"))
    # Verify expected layer properties
    l3_attn = next(m.attn for m in model.modules if m.key == "layers.3")
    assert l3_attn.compressor.wgate is None and l3_attn.candidate_mode == "source"
    l5_attn = next(m.attn for m in model.modules if m.key == "layers.5")
    assert l5_attn.candidate_mode == "use" and l5_attn.device == torch.device("cuda:1")
    yield model, cache
    model.unload()


def _run_batch_scenario(model, cache, prompt_lens, decode_steps, step_len, batch_eager: bool, reuse_params: bool = False):
    """Prefill each job serially to its distinct prompt length, then run `decode_steps`
    batched forward steps of width `step_len` under batch_eager=True or False."""
    for layer in cache.layers.values():
        for t in layer.get_tensors():
            t.zero_()

    B = len(prompt_lens)
    V = model.config.vocab_size
    g = torch.Generator().manual_seed(1234 + B * 10 + step_len)
    prompts = [torch.randint(0, V, (1, plen), generator = g, dtype = torch.long) for plen in prompt_lens]
    steps = [torch.randint(0, V, (B, step_len), generator = g, dtype = torch.long) for _ in range(decode_steps)]

    num_pages = cache.max_num_tokens // 256
    pps = num_pages // max(B, 1)
    states = []
    try:
        with torch.inference_mode():
            for i in range(B):
                st = cache.get_new_state()
                states.append(st)
                bt_i = torch.arange(st.slot * pps, (st.slot + 1) * pps, dtype = torch.int32).unsqueeze(0)
                if prompt_lens[i] > 0:
                    model.forward(
                        input_ids = prompts[i],
                        params = {"attn_mode": "flash_attn", "recurrent_states": [st], "block_table": bt_i},
                    )
            bt_all = torch.stack(
                [torch.arange(st.slot * pps, (st.slot + 1) * pps, dtype = torch.int32) for st in states],
                dim = 0,
            )

            orig = dsv4_mod.dsv4_batch_eager
            dsv4_mod.dsv4_batch_eager = batch_eager
            try:
                outs = []
                shared_params = None
                for step_ids in steps:
                    if reuse_params and shared_params is not None:
                        params = shared_params
                    else:
                        params = {
                            "attn_mode": "flash_attn",
                            "recurrent_states": states,
                            "block_table": bt_all,
                        }
                        if reuse_params:
                            shared_params = params
                    logits = model.forward(input_ids = step_ids, params = params)
                    outs.append(logits.float().cpu())
                return torch.stack(outs, dim = 0)
            finally:
                dsv4_mod.dsv4_batch_eager = orig
    finally:
        for st in states:
            st.free()


@pytest.mark.parametrize(
    "prompt_lens,step_len",
    [
        # Homogeneous short (< index_topk)
        ([4, 4], 1),
        # Mixed dense (<8) + topk (8..16) + candidate (>16) + odd/even rate-2 positions
        ([5, 11, 24, 37], 1),
        ([5, 11, 24, 37], 2),
        # All > candidate threshold (16), speculative verify S=4
        ([20, 31, 48, 65], 4),
        # bsz=3 and bsz=6 (generalizes beyond bsz=4!)
        ([6, 19, 33], 2),
        ([3, 8, 15, 22, 29, 41], 2),
    ],
)
def test_dsv41_batched_vs_serial_two_gpus(dsv41_full_two_gpu, prompt_lens, step_len):
    model, cache = dsv41_full_two_gpu
    ref = _run_batch_scenario(model, cache, prompt_lens, decode_steps = 4, step_len = step_len, batch_eager = False)
    bat = _run_batch_scenario(model, cache, prompt_lens, decode_steps = 4, step_len = step_len, batch_eager = True)
    diff = (bat - ref).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    # FP16 cuBLAS batched GEMM vs bsz=1 GEMM differs by ~1e-3 (occasionally 1 topk tie flip on random weights)
    assert mean_diff < 2e-3 and max_diff < 5e-2, (
        f"lens={prompt_lens} S={step_len}: mean_diff={mean_diff} max_diff={max_diff}"
    )


@pytest.mark.parametrize(
    "prompt_lens,step_len,strict_max",
    [
        # Exceeds BCDsaBatch.MAX_B=8 (fallback chunking)
        ([5, 9, 13, 19, 25, 31, 37, 43, 49], 1, True),
        # Exceeds both MAX_B=8 and x_fan<=32 (36 rows)
        ([5, 9, 13, 19, 25, 31, 37, 43, 49], 4, True),
        # Wide speculative step exceeding x_fan<=32 (36 rows)
        ([7, 18, 29, 44], 9, True),
        # Very wide speculative step (48 rows): a single token can cross a random-weight layer-3
        # MoE router tie from a ~0.004 FP16 input delta, so check greedy argmax parity + p99/mean
        ([11, 24, 39], 16, False),
        # S > 16 exceeding x_fan<=32 (34 rows)
        ([15, 35], 17, True),
    ],
)
def test_dsv41_batched_vs_serial_wide_two_gpus(dsv41_full_two_gpu, prompt_lens, step_len, strict_max):
    """Regression coverage for wide batches / speculative widths past MAX_B=8 and x_fan<=32."""
    model, cache = dsv41_full_two_gpu
    ref = _run_batch_scenario(model, cache, prompt_lens, decode_steps = 2, step_len = step_len, batch_eager = False)
    bat = _run_batch_scenario(model, cache, prompt_lens, decode_steps = 2, step_len = step_len, batch_eager = True)
    diff = (bat - ref).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    p99_diff = torch.quantile(diff.reshape(-1), 0.99).item()
    if strict_max:
        assert torch.equal(bat.argmax(dim = -1), ref.argmax(dim = -1)), (
            f"greedy argmax mismatch for lens={prompt_lens} S={step_len}: max_diff={max_diff}"
        )
        assert mean_diff < 2e-3 and max_diff < 5e-2, (
            f"lens={prompt_lens} S={step_len}: mean_diff={mean_diff} max_diff={max_diff}"
        )
    else:
        assert torch.isfinite(bat).all()
        assert mean_diff < 5e-3 and p99_diff < 5e-2 and max_diff < 0.3, (
            f"lens={prompt_lens} S={step_len}: mean_diff={mean_diff} p99_diff={p99_diff} max_diff={max_diff}"
        )
        # All non-tie predictions (top1 - top2 margin > 0.1) must still match serial argmax
        top2 = ref.topk(2, dim = -1).values
        confident = (top2[..., 0] - top2[..., 1]) > 0.1
        assert confident.any()
        assert torch.equal(bat.argmax(dim = -1)[confident], ref.argmax(dim = -1)[confident])


def test_dsv41_batched_vs_serial_48rows_routing_outlier_two_gpus(dsv41_full_two_gpu):
    """48-row (B=3, S=16, 3 steps) wide speculative regression with lens=[3, 17, 21]:
    retains 144/144 exact greedy argmax parity even when one token crosses a layer-3 MoE router tie."""
    model, cache = dsv41_full_two_gpu
    ref = _run_batch_scenario(model, cache, [3, 17, 21], decode_steps = 3, step_len = 16, batch_eager = False)
    bat = _run_batch_scenario(model, cache, [3, 17, 21], decode_steps = 3, step_len = 16, batch_eager = True)
    diff = (bat - ref).abs()
    assert torch.isfinite(bat).all()
    assert torch.equal(bat.argmax(dim = -1), ref.argmax(dim = -1))
    assert diff.mean().item() < 5e-3 and torch.quantile(diff.reshape(-1), 0.99).item() < 5e-2
    assert diff.max().item() < 0.35


def test_dsv41_batched_reused_params_two_gpus(dsv41_full_two_gpu):
    """Reusing params across batched steps refreshes dsv4_shared_batch cleanly."""
    model, cache = dsv41_full_two_gpu
    lens = [7, 21, 35, 50]
    fresh = _run_batch_scenario(model, cache, lens, decode_steps = 4, step_len = 2, batch_eager = True, reuse_params = False)
    reused = _run_batch_scenario(model, cache, lens, decode_steps = 4, step_len = 2, batch_eager = True, reuse_params = True)
    assert torch.equal(fresh, reused), f"reused params maxdiff={(fresh - reused).abs().max().item():.6f}"


def test_dsv41_batched_ring_shift_boundary(dsv41_full_two_gpu):
    """Verify ring shift (offset + S > ring_rows) in batched mode matches serial."""
    model, cache = dsv41_full_two_gpu
    l0_rsl = cache.get_recurrent_layer((0, 0))
    rr = l0_rsl.ring_rows  # e.g. 768
    # Position jobs right at the ring_rows boundary so step 2 triggers ring shift on some jobs
    lens = [rr - 3, rr - 1, 25, rr - 2]
    ref = _run_batch_scenario(model, cache, lens, decode_steps = 3, step_len = 2, batch_eager = False)
    bat = _run_batch_scenario(model, cache, lens, decode_steps = 3, step_len = 2, batch_eager = True)
    max_diff = (bat - ref).abs().max().item()
    assert max_diff < 1e-2, f"ring shift max_diff={max_diff}"


def test_dsv41_batched_quant_pool_two_gpus(tmp_path):
    """Batched V4.1 path with k_bits=4 quantized DSA pools + cross-GPU replicas."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    from exllamav3.cache import CacheLayer_quant
    make_full_dsv41_checkpoint(str(tmp_path), seed = 73)
    config = Config.from_directory(str(tmp_path))
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens = 4096, max_batch_size = 4, layer_type = CacheLayer_quant, k_bits = 4)
    _load_split_two_gpu(model, torch.device("cuda:0"), torch.device("cuda:1"))
    try:
        lens = [5, 11, 24, 37]
        ref = _run_batch_scenario(model, cache, lens, decode_steps = 3, step_len = 2, batch_eager = False)
        bat = _run_batch_scenario(model, cache, lens, decode_steps = 3, step_len = 2, batch_eager = True)
        max_diff = (bat - ref).abs().max().item()
        assert max_diff < 1e-2, f"quant pool max_diff={max_diff}"
    finally:
        model.unload()


def test_warmup_reachable_shapes_and_strides():
    """Verify reachable batched GEMM buckets, step widths, DSpark rows, and indexer strides."""
    from types import SimpleNamespace
    from exllamav3.modules.dsv4 import (
        _draft_model_variable_width,
        _reachable_batched_shapes,
        _reachable_dspark_rows,
        _reachable_indexer_strides,
    )

    # Larger non-speculative batches (B=9, 16, 20) reach 16- and 32-row exl3_mgemm buckets
    assert _reachable_batched_shapes(9) == ([2, 4, 8, 16], [1])
    assert _reachable_batched_shapes(16) == ([2, 4, 8, 16], [1])
    assert _reachable_batched_shapes(20) == ([2, 4, 8, 16, 32], [1])

    # Hybrid-only drafting (num_draft_tokens=0, hybrid_draft_tokens=7)
    assert _reachable_batched_shapes(4, hybrid_draft_tokens = 7) == ([2, 4, 16, 32], [1, 8])
    assert _reachable_batched_shapes(4, hybrid_draft_tokens = 7, draft_max_rows = 8) == ([2, 4, 8], [1, 2, 4])

    # Dynamic drafting and confidence-capped drafters (e.g. DSpark with draft_conf_threshold=0.5)
    # include intermediate verification widths (S=3 at B=2) even when dynamic_draft=False
    assert _draft_model_variable_width(SimpleNamespace(draft_conf_threshold = 0.5)) is True
    assert _draft_model_variable_width(SimpleNamespace(draft_conf_threshold = 0.0)) is False
    assert _draft_model_variable_width(SimpleNamespace(caps = {"variable_draft_length": True})) is True
    assert _draft_model_variable_width(None) is False
    assert _reachable_batched_shapes(
        4, num_draft_tokens = 5, hybrid_draft_tokens = 7, dynamic_draft = True, draft_max_rows = 8,
    ) == ([2, 4, 8], [1, 2, 3, 4])

    # Individual kernel caps preserved: S > 16 excluded from seq_list, R > 32 excluded from mgemm buckets
    assert _reachable_batched_shapes(4, num_draft_tokens = 20) == ([2, 4], [1])
    assert _reachable_batched_shapes(40) == ([2, 4, 8, 16, 32], [1])

    # DSpark rows respect block_size, draft_max_rows, and R <= 32 across larger batches
    assert _reachable_dspark_rows(4, 5, num_draft_tokens = 4, draft_max_rows = 8) == [10, 20]
    assert _reachable_dspark_rows(16, 2) == [4, 6, 10, 18]

    # Indexer strides cover all reachable power-of-2 pool sizes up to full cache capacity
    # (no artificial 131K ceiling) and respect candidate_mode='use' cap
    cache_512k = SimpleNamespace(max_num_tokens = 524288)
    m_cr2 = SimpleNamespace(
        compress_rate = 2, kv_source = 2, indexer = None, index_topk = 512,
        candidate_mode = None, candidate_topk_blocks = 512, candidate_block_size = 8,
    )
    m_src = SimpleNamespace(
        compress_rate = 1, kv_source = 20, indexer = None, index_topk = 512,
        candidate_mode = "source", candidate_topk_blocks = 512, candidate_block_size = 8,
    )
    m_use = SimpleNamespace(
        compress_rate = 1, kv_source = 20, indexer = None, index_topk = 512,
        candidate_mode = "use", candidate_topk_blocks = 512, candidate_block_size = 8,
    )
    assert _reachable_indexer_strides(m_cr2, cache_512k) == [
        1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144
    ]
    assert _reachable_indexer_strides(m_src, cache_512k) == [
        1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288
    ]
    assert _reachable_indexer_strides(m_use, cache_512k) == [1024, 2048, 4096]


def test_warmup_batched_attention_two_gpus(dsv41_full_two_gpu):
    """Startup batched warmup covers confidence-capped intermediate widths, multiple indexer
    strides, leaves no g_tensor_cache entries, and is a no-op for bsz=1."""
    from types import SimpleNamespace
    from exllamav3.modules.dsv4 import warmup_batched_attention
    from exllamav3.util.tensor import g_tensor_cache

    model, cache = dsv41_full_two_gpu
    empty_stats = {
        "mgemm": 0, "triton": 0, "devices": [],
        "row_buckets": [], "seq_list": [], "fewq_strides": [],
    }
    assert warmup_batched_attention(model, cache = cache, max_batch_size = 1) == empty_stats
    assert warmup_batched_attention(SimpleNamespace(modules = []), max_batch_size = 4) == empty_stats

    keys_before = set(g_tensor_cache.cache.keys())
    # Actual 1214 setup: dynamic_draft=False, but DSpark native confidence head (threshold=0.5)
    # can truncate bsz=2 drafts to 2 tokens -> must still warm intermediate width S=3 ([1, 2, 3, 4]).
    dspark_stub = SimpleNamespace(
        draft_conf_threshold = 0.5,
        caps = {"dflash_draft": True},
        config = SimpleNamespace(dspark_block_size = 5),
        modules = [],
    )
    stats = warmup_batched_attention(
        model,
        dspark_stub,
        cache = cache,
        max_batch_size = 4,
        num_draft_tokens = 5,
        hybrid_draft_tokens = 7,
        dynamic_draft = False,
        draft_max_rows = 8,
    )
    assert stats["devices"] == [0, 1]
    assert stats["triton"] > 0
    assert stats["row_buckets"] == [2, 4, 8]
    assert stats["seq_list"] == [1, 2, 3, 4]
    # Covers multiple power-of-2 indexer strides up to cache capacity
    assert len(stats["fewq_strides"]) > 1 and 128 in stats["fewq_strides"] and 4096 in stats["fewq_strides"]
    # Warmup must NOT pin any new entries in g_tensor_cache
    assert set(g_tensor_cache.cache.keys()) == keys_before

    # Warmup must not perturb subsequent batched vs serial parity
    ref = _run_batch_scenario(model, cache, [7, 21, 35, 50], decode_steps = 2, step_len = 2, batch_eager = False)
    bat = _run_batch_scenario(model, cache, [7, 21, 35, 50], decode_steps = 2, step_len = 2, batch_eager = True)
    assert (bat - ref).abs().max().item() < 1e-2


def test_warmup_batched_attention_exl3_quantized_two_gpus(tmp_path):
    """Real EXL3-quantized multi-GPU warmup exercises ext.exl3_mgemm across x_fan, q_fan,
    qb_multi, and wo_a_multi (including B=9/16 and hybrid-only drafting) with zero g_tensor_cache
    retention."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    from exllamav3.modules.dsv4 import warmup_batched_attention
    from exllamav3.util.tensor import g_tensor_cache
    from testlib.exl3 import checkpoint_tensors, generator as exl3_gen

    torch.manual_seed(101)
    gen = exl3_gen(101)
    c = dict(
        DSV4_TINY,
        hidden_size = 256,
        num_attention_heads = 8,
        head_dim = 128,
        qk_rope_head_dim = 32,
        q_lora_rank = 128,
        o_groups = 4,
        o_lora_rank = 128,
        index_n_heads = 4,
        index_head_dim = 128,
        index_topk = 8,
        sliding_window = 16,
        num_hidden_layers = 4,
        compress_ratios = [0, 2, 1, 1],
        kv_source_layer_ids = [1, 2],
        index_source_layer_ids = [1, 2, 3],
        candidate_source_layer_id = 2,
        candidate_topk_blocks = 4,
        candidate_block_size = 4,
        num_hash_layers = 0,
        engram_layer_ids = [],
    )
    H, hd, nh, di, hc = c["hidden_size"], c["head_dim"], c["num_attention_heads"], c["index_head_dim"], c["hc_mult"]
    t = {}

    def w(name, *shape, scale = 0.02, dtype = torch.bfloat16):
        t[name] = (torch.randn(*shape, dtype = torch.float) * scale).to(dtype)

    def normw(name, dim):
        t[name] = (1.0 + 0.1 * torch.randn(dim)).to(torch.bfloat16)

    def q_lin(key, k_in, n_out, K = 4):
        d = checkpoint_tensors(key, k_in, n_out, K = K, gen = gen, codebook = "mul1")
        d[f"{key}.svh"] = (d[f"{key}.svh"].float() * 0.02).half()
        t.update(d)

    w("embed.weight", c["vocab_size"], H)
    w("head.weight", c["vocab_size"], H)
    normw("norm.weight", H)
    w("hc_head_fn", hc, hc * H, scale = 0.02, dtype = torch.float)
    t["hc_head_base"] = (0.1 * torch.randn(hc)).float()
    t["hc_head_scale"] = (1.0 + 0.1 * torch.randn(1)).float()

    for i in range(c["num_hidden_layers"]):
        L = f"layers.{i}"
        q_lin(f"{L}.attn.wq_a", H, c["q_lora_rank"])
        normw(f"{L}.attn.q_norm.weight", c["q_lora_rank"])
        q_lin(f"{L}.attn.wq_b", c["q_lora_rank"], nh * hd)
        q_lin(f"{L}.attn.wkv", H, hd)
        normw(f"{L}.attn.kv_norm.weight", hd)
        gw = nh * hd // c["o_groups"]
        for g in range(c["o_groups"]):
            q_lin(f"{L}.attn.wo_a.slice.{g}", gw, c["o_lora_rank"])
        q_lin(f"{L}.attn.wo_b", c["o_groups"] * c["o_lora_rank"], H)
        t[f"{L}.attn.attn_sink"] = (0.5 * torch.randn(nh)).float()
        if i in c["kv_source_layer_ids"]:
            q_lin(f"{L}.attn.compressor.wkv", H, hd)
            if c["compress_ratios"][i] > 1:
                q_lin(f"{L}.attn.compressor.wgate", H, hd)
            normw(f"{L}.attn.compressor.norm.weight", hd)
            w(f"{L}.attn.indexer.wk.weight", di, hd)
            normw(f"{L}.attn.indexer.k_norm.weight", di)
        if i in c["index_source_layer_ids"]:
            q_lin(f"{L}.attn.indexer.wq_b", c["q_lora_rank"], c["index_n_heads"] * di)
            w(f"{L}.attn.indexer.weights_proj.weight", c["index_n_heads"], H)
        normw(f"{L}.attn_norm.weight", H)
        normw(f"{L}.ffn_norm.weight", H)
        for tag in ("attn", "ffn"):
            w(f"{L}.hc_{tag}_fn", (2 + hc) * hc, hc * H, scale = 0.02, dtype = torch.float)
            t[f"{L}.hc_{tag}_base"] = (0.1 * torch.randn((2 + hc) * hc)).float()
            t[f"{L}.hc_{tag}_scale"] = (1.0 + 0.1 * torch.randn(3)).float()
        w(f"{L}.ffn.gate.weight", c["n_routed_experts"], H, scale = 0.05)
        t[f"{L}.ffn.gate.bias"] = torch.linspace(-1.0, 1.0, c["n_routed_experts"], dtype = torch.float)
        for e in range(c["n_routed_experts"]):
            w(f"{L}.ffn.experts.{e}.w1.weight", c["moe_intermediate_size"], H, scale = 0.05)
            w(f"{L}.ffn.experts.{e}.w3.weight", c["moe_intermediate_size"], H, scale = 0.05)
            w(f"{L}.ffn.experts.{e}.w2.weight", H, c["moe_intermediate_size"], scale = 0.05)
        w(f"{L}.ffn.shared_experts.w1.weight", c["moe_intermediate_size"], H, scale = 0.05)
        w(f"{L}.ffn.shared_experts.w3.weight", c["moe_intermediate_size"], H, scale = 0.05)
        w(f"{L}.ffn.shared_experts.w2.weight", H, c["moe_intermediate_size"], scale = 0.05)

    tc = dsv4_config_json(c)
    tc.pop("architectures", None)
    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "text_config": tc,
        "quantization_config": {"quant_method": "exl3", "version": "0.0.1", "bits": 4},
    }
    with open(os.path.join(tmp_path, "config.json"), "w") as f:
        json.dump(cfg, f)
    save_file(t, os.path.join(tmp_path, "model.safetensors"))

    config = Config.from_directory(str(tmp_path))
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens = 4096, max_batch_size = 9)
    # Place L0, L1, L2 on cuda:0 and L3 + tail on cuda:1 (cross-GPU replica & candidate_mode='use')
    dev0, dev1 = torch.device("cuda:0"), torch.device("cuda:1")
    for i, m in enumerate(model.modules):
        if m.caps.get("prefer_cpu"):
            d = torch.device("cpu")
        elif m.key == "layers.3" or i >= len(model.modules) - 3:
            d = dev1
        else:
            d = dev0
        m.load(d)
    model.output_device = model.modules[-1].device
    model.active_devices = [dev0.index, dev1.index]
    try:
        keys_before = set(g_tensor_cache.cache.keys())
        # 1) B=9 non-speculative -> hits 16-row exl3_mgemm bucket across x_fan, q_fan, qb_multi, wo_a_multi
        stats_b9 = warmup_batched_attention(model, cache = cache, max_batch_size = 9)
        assert stats_b9["devices"] == [0, 1]
        assert stats_b9["mgemm"] > 0
        assert stats_b9["row_buckets"] == [2, 4, 8, 16]
        assert set(g_tensor_cache.cache.keys()) == keys_before

        # 2) Hybrid-only drafting (num_draft_tokens=0, hybrid_draft_tokens=7) -> 0 bytes extra VRAM on repeat
        alloc_before = [torch.cuda.memory_allocated(d) for d in (0, 1)]
        stats_hyb = warmup_batched_attention(
            model, cache = cache, max_batch_size = 4, hybrid_draft_tokens = 7, draft_max_rows = 8,
        )
        alloc_after = [torch.cuda.memory_allocated(d) for d in (0, 1)]
        assert stats_hyb["mgemm"] > 0
        assert stats_hyb["seq_list"] == [1, 2, 4]
        assert set(g_tensor_cache.cache.keys()) == keys_before
        assert alloc_after == alloc_before

        # Parity preserved on EXL3-quantized checkpoint after warmup, and repeat warmup is bit-exact
        ref = _run_batch_scenario(model, cache, [7, 21, 35, 50], decode_steps = 2, step_len = 2, batch_eager = False)
        bat = _run_batch_scenario(model, cache, [7, 21, 35, 50], decode_steps = 2, step_len = 2, batch_eager = True)
        assert torch.isfinite(bat).all()
        assert (bat - ref).abs().mean().item() < 1e-2
        assert (bat - ref).abs().max().item() < 0.1
        warmup_batched_attention(model, cache = cache, max_batch_size = 9)
        bat2 = _run_batch_scenario(model, cache, [7, 21, 35, 50], decode_steps = 2, step_len = 2, batch_eager = True)
        assert torch.equal(bat, bat2)
    finally:
        model.unload()
