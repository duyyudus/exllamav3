"""Unit tests for DSpark update_kv_from_target pre-transfer window crop and side-stream pull."""

from types import SimpleNamespace
import pytest
import torch

from exllamav3.architecture.deepseek_v4_mtp import DeepseekV4MTPModel
from exllamav3.cache.dsa import DSV4LayerState, DSV4State, mark_written
from exllamav3.modules.arch_specific.dspark import DSparkAttention


class _FakeInputLayer:
    def __init__(self, device, w):
        self.w = w.to(device)
        self.main_proj = SimpleNamespace(device = device)
        self.seen_rows = []

    def project_taps(self, th, params):
        self.seen_rows.append(th.shape[1])
        # Use float64 in the mock linear so cuBLAS TF32/tile selection differences across
        # different sequence lengths never introduce 1-ULP fp16 noise into bit-exact ring checks.
        return torch.matmul(th.double(), self.w.double()).half()


class _FakeDSparkAttn:
    def __init__(self, layer_idx, device, head_dim, rope_head_dim, sliding_window, wkv, rsl):
        self.key = f"mtp.{layer_idx}.attn"
        self.layer_idx = layer_idx
        self.device = device
        self.head_dim = head_dim
        self.rope_head_dim = rope_head_dim
        self.sliding_window = sliding_window
        self.wkv = wkv.to(device)
        self._rsl = rsl

    def _get_rsl(self, rs, key):
        return self._rsl

    def plan_state_rows(self, rsg, positions, lengths, n_default):
        return DSparkAttention.plan_state_rows(self, rsg, positions, lengths, n_default)

    def write_state_rows(self, rsg, plan, kv, skip = 0):
        return DSparkAttention.write_state_rows(self, rsg, plan, kv, skip = skip)

    def project_rows(self, main_x, params):
        # Position-dependent projection (mirrors wkv + position-indexed RoPE)
        pos = params["cache_seqlens"].to(self.device).double().unsqueeze(1)
        arange = torch.arange(main_x.shape[1], device = self.device, dtype = torch.float64).unsqueeze(0)
        p = (pos + arange).unsqueeze(-1) * 1e-3
        kv = torch.matmul(main_x.double(), self.wkv.double()) + p
        return kv.half()


def _make_harness(device, bsz = 1, sliding_window = 128, hidden = 16, head_dim = 8):
    torch.manual_seed(1234)
    w_in = torch.randn(3 * hidden, hidden) * 0.1
    w_kv = torch.randn(hidden, head_dim) * 0.1

    def build_one():
        mod = SimpleNamespace(
            head_dim = head_dim,
            rope_head_dim = 4,
            layer_type = "sliding",
            sliding_window = sliding_window,
            compressor = None,
        )
        rsl = DSV4LayerState(mod, max_batch_size = bsz, max_history = 0, cache_id = 0)
        rsl.alloc(device)
        dummy_cache = SimpleNamespace(get_all_recurrent_layers = lambda: {(0, 0): rsl})
        rsg = [DSV4State(cache = dummy_cache, slot = i, position = 0) for i in range(bsz)]
        attn = _FakeDSparkAttn(0, device, head_dim, 4, sliding_window, w_kv, rsl)
        inp = _FakeInputLayer(device, w_in)
        model = object.__new__(DeepseekV4MTPModel)
        model.input_layer = inp
        model.attn_modules = [attn]
        return model, rsl, rsg, inp

    return build_one(), build_one()


def _reference_update(model, target_hidden, params, lengths = None):
    """Unoptimized reference (copies/projects all rows before rebasing)."""
    rsg = params["recurrent_states"]
    if lengths is not None:
        max_len = max(lengths)
        target_hidden = [t[:, :max_len] for t in target_hidden]
    dev = model.input_layer.main_proj.device
    th = torch.cat([t.to(dev) for t in target_hidden], dim = -1)
    p = dict(params)
    p["dspark_main_x"] = model.input_layer.project_taps(th, {})
    positions = p["cache_seqlens"].tolist()
    plan = model.attn_modules[0].plan_state_rows(rsg, positions, lengths, th.shape[1])
    for attn in model.attn_modules:
        attn.write_state_rows(rsg, plan, attn.project_rows(p["dspark_main_x"], p))
    DSparkAttention.commit_state_rows(rsg, plan)


@pytest.mark.parametrize("chunk_lens", [
    [4096, 4096, 300],     # multi-chunk prefill + short tail
    [128, 256, 512, 1024], # grows past ring_rows=768 mid-stream
    [1, 5, 6, 4],          # decode-sized increments (shift == 0)
])
def test_dspark_update_kv_crop_matches_reference(chunk_lens):
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    (m_ref, rsl_ref, rsg_ref, inp_ref), (m_opt, rsl_opt, rsg_opt, inp_opt) = _make_harness(dev)

    pos = 0
    for n in chunk_lens:
        taps = [torch.randn(1, n, 16, device = dev, dtype = torch.half) for _ in range(3)]
        seqlens = torch.tensor([pos], dtype = torch.int32)
        _reference_update(m_ref, taps, {"cache_seqlens": seqlens, "recurrent_states": rsg_ref})
        m_opt.update_kv_from_target(taps, None, {"cache_seqlens": seqlens, "recurrent_states": rsg_opt})
        pos += n
        assert rsg_opt[0].position == rsg_ref[0].position == pos
        assert rsg_opt[0].window_beg == rsg_ref[0].window_beg
        assert torch.equal(rsl_opt.ring, rsl_ref.ring)

    # For 4096-row chunks, the cropped path only projected 256 rows instead of 4096
    if 4096 in chunk_lens:
        assert inp_ref.seen_rows[0] == 4096
        assert inp_opt.seen_rows[0] == 256


def test_dspark_update_kv_crop_batched_mixed_lengths():
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    (m_ref, rsl_ref, rsg_ref, inp_ref), (m_opt, rsl_opt, rsg_opt, inp_opt) = _make_harness(dev, bsz = 2)

    taps = [torch.randn(2, 2048, 16, device = dev, dtype = torch.half) for _ in range(3)]
    seqlens = torch.tensor([0, 0], dtype = torch.int32)
    lengths = [2048, 1024]
    _reference_update(m_ref, taps, {"cache_seqlens": seqlens, "recurrent_states": rsg_ref}, lengths = lengths)
    m_opt.update_kv_from_target(taps, None, {"cache_seqlens": seqlens, "recurrent_states": rsg_opt}, lengths = lengths)

    for i in range(2):
        assert rsg_opt[i].position == rsg_ref[i].position
        assert rsg_opt[i].window_beg == rsg_ref[i].window_beg
    assert torch.equal(rsl_opt.ring, rsl_ref.ring)
    assert inp_opt.seen_rows[0] < inp_ref.seen_rows[0]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason = "requires >= 2 CUDA devices")
def test_dspark_update_kv_crop_cross_gpu_side_stream_event():
    dst = torch.device("cuda:0")
    src = torch.device("cuda:1")
    (m_ref, rsl_ref, rsg_ref, _), (m_opt, rsl_opt, rsg_opt, inp_opt) = _make_harness(dst)

    taps = [torch.randn(1, 4096, 16, device = src, dtype = torch.half) for _ in range(3)]
    evs = [mark_written(src) for _ in taps]
    seqlens = torch.tensor([0], dtype = torch.int32)
    _reference_update(m_ref, taps, {"cache_seqlens": seqlens, "recurrent_states": rsg_ref})
    m_opt.update_kv_from_target(
        taps, None,
        {"cache_seqlens": seqlens, "recurrent_states": rsg_opt, "export_state_events": evs},
    )
    assert torch.equal(rsl_opt.ring, rsl_ref.ring)
    assert inp_opt.seen_rows[0] == 256


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason = "requires >= 2 CUDA devices")
def test_dspark_update_kv_crop_batched_cross_gpu_delayed_source_stream():
    """Regression test for batched non-contiguous slice race across GPUs: pull_tensor must
    materialize t.contiguous() on the side stream AFTER waiting for the producer write event."""
    dst = torch.device("cuda:0")
    src = torch.device("cuda:1")
    for repeat in range(2):
        torch.manual_seed(500 + repeat)
        (m_ref, rsl_ref, rsg_ref, _), (m_opt, rsl_opt, rsg_opt, inp_opt) = _make_harness(dst, bsz = 2)
        taps_vals = [torch.randn(2, 4096, 16, device = src, dtype = torch.half) for _ in range(3)]
        taps = [torch.full((2, 4096, 16), -99.0, device = src, dtype = torch.half) for _ in range(3)]
        torch.cuda.synchronize(src)
        torch.cuda.synchronize(dst)

        seqlens = torch.tensor([0, 0], dtype = torch.int32)
        _reference_update(m_ref, taps_vals, {"cache_seqlens": seqlens, "recurrent_states": rsg_ref})
        torch.cuda.synchronize(dst)

        # Delay the producer stream before writing taps and recording export_state_events so
        # any work queued on the default stream after mark_written races a side-stream reader.
        with torch.cuda.device(src):
            torch.cuda._sleep(150_000_000)
            evs = []
            for t, v in zip(taps, taps_vals):
                t.copy_(v)
                evs.append(mark_written(src))

        m_opt.update_kv_from_target(
            taps,
            None,
            {"cache_seqlens": seqlens, "recurrent_states": rsg_opt, "export_state_events": evs},
        )
        torch.cuda.synchronize(dst)
        torch.cuda.synchronize(src)
        mismatches = int((rsl_opt.ring != rsl_ref.ring).sum().item())
        assert mismatches == 0, f"repeat {repeat}: {mismatches} incorrect ring elements"
        assert inp_opt.seen_rows[0] == 256
