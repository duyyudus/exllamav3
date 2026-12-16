"""Tests for DSpark markov/confidence co-location on the trunk lm_head device."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from exllamav3.architecture.deepseek_v4_mtp import DeepseekV4MTPModel
from exllamav3.modules.quant.fp16 import LinearFP16


def _make_fp16_linear(weight: torch.Tensor, device: torch.device):
    w = weight.to(device).contiguous()
    inner = LinearFP16(
        in_features = w.shape[0],
        out_features = w.shape[1],
        weight = w,
        bias = None,
        full_in_features = w.shape[0],
        full_out_features = w.shape[1],
    )
    lin = SimpleNamespace(
        device = device,
        quant_type = "fp16",
        inner = inner,
        prepare_for_device = lambda x, params: x.to(lin.device),
        forward = lambda x, params: inner.forward(x, params),
    )
    return lin


def _make_stub_mtp(dev0: torch.device, lm_dev: torch.device, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    H, R, V = 64, 32, 128
    w_lm = torch.randn((H, V), generator = g, dtype = torch.half)
    w_m1 = torch.randn((V, R), generator = g, dtype = torch.bfloat16)
    w_m2 = torch.randn((R, V), generator = g, dtype = torch.half)
    w_cf = torch.randn((H + R, 1), generator = g, dtype = torch.half)

    class _Target:
        def __init__(self, modules):
            self.loaded_tp = False
            self.logit_layer_idx = 0
            self.modules = modules

    lm = _make_fp16_linear(w_lm, lm_dev)
    target = _Target([lm])

    emb = nn.Embedding(V, R)
    emb.weight = nn.Parameter(w_m1.to(dev0), requires_grad = False)

    mtp = object.__new__(DeepseekV4MTPModel)
    mtp.input_layer = SimpleNamespace(attached_model = None)
    mtp.own_head = None
    mtp.attached_model = None
    mtp._markov_w1_dev = None
    mtp._conf_stats = None
    mtp.draft_conf_threshold = 0.5
    mtp.markov_w1 = SimpleNamespace(device = dev0, embedding = emb)
    mtp.markov_w2 = _make_fp16_linear(w_m2, dev0)
    mtp.confidence = _make_fp16_linear(w_cf, dev0)
    return mtp, target


def test_dspark_colocate_markov_parity(monkeypatch):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA devices")
    dev0, dev1 = torch.device("cuda:0"), torch.device("cuda:1")

    with torch.inference_mode():
        mtp_base, tgt_base = _make_stub_mtp(dev0, dev1, seed = 7)
        mtp_coloc, tgt_coloc = _make_stub_mtp(dev0, dev1, seed = 7)

        monkeypatch.setenv("EXL3_DSPARK_COLOC_MARKOV", "0")
        mtp_base.attach_to(tgt_base)
        assert mtp_base.markov_w2.device == dev0
        assert mtp_base.confidence.device == dev0

        monkeypatch.setenv("EXL3_DSPARK_COLOC_MARKOV", "1")
        mtp_coloc.attach_to(tgt_coloc)
        assert mtp_coloc.markov_w1.device == dev1
        assert mtp_coloc.markov_w2.device == dev1
        assert mtp_coloc.confidence.device == dev1
        assert mtp_coloc._markov_w1_dev.device == dev1

        g = torch.Generator().manual_seed(99)
        state = torch.randn((2, 5, 64), generator = g, dtype = torch.half).to(dev0)
        prenorm = torch.randn((2, 5, 64), generator = g, dtype = torch.float).to(dev0)
        seed_ids = torch.randint(0, 128, (2, 1), generator = g, dtype = torch.long).pin_memory()

        p_base = {"dspark_seed_ids": seed_ids, "dspark_prenorm": prenorm}
        p_coloc = {"dspark_seed_ids": seed_ids, "dspark_prenorm": prenorm}
        out_base = mtp_base.sample_from_state(state, p_base).cpu()
        out_coloc = mtp_coloc.sample_from_state(state, p_coloc).cpu()

        assert torch.equal(out_base, out_coloc)
        assert p_base["draft_confidence_len"] == p_coloc["draft_confidence_len"]


def test_dspark_colocate_markov_oom_is_transactional(monkeypatch):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA devices")
    import exllamav3.architecture.deepseek_v4_mtp as mtp_mod

    dev0, dev1 = torch.device("cuda:0"), torch.device("cuda:1")
    with torch.inference_mode():
        mtp, target = _make_stub_mtp(dev0, dev1, seed = 11)
        orig_w1 = mtp.markov_w1.embedding.weight
        orig_w1_ptr = orig_w1.data_ptr()
        orig_w2 = mtp.markov_w2.inner.weight
        orig_cf = mtp.confidence.inner.weight

        real_to_device = mtp_mod.to_device
        calls = {"n": 0}

        def failing_to_device(t, dev, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise torch.cuda.OutOfMemoryError("simulated OOM on markov_w2")
            return real_to_device(t, dev, *args, **kwargs)

        monkeypatch.setenv("EXL3_DSPARK_COLOC_MARKOV", "1")
        monkeypatch.setattr(mtp_mod, "to_device", failing_to_device)
        mtp.attach_to(target)

        # Every head must remain untouched on dev0
        assert calls["n"] == 2
        assert mtp.markov_w1.device == dev0
        assert mtp.markov_w2.device == dev0
        assert mtp.confidence.device == dev0
        assert mtp._markov_w1_dev is None
        assert mtp.markov_w1.embedding.weight is orig_w1
        assert mtp.markov_w1.embedding.weight.data_ptr() == orig_w1_ptr
        assert mtp.markov_w2.inner.weight is orig_w2
        assert mtp.confidence.inner.weight is orig_cf

        # Restore real to_device and verify forward/sample still works cleanly on dev0
        monkeypatch.setattr(mtp_mod, "to_device", real_to_device)
        g = torch.Generator().manual_seed(123)
        state = torch.randn((1, 5, 64), generator = g, dtype = torch.half).to(dev0)
        prenorm = torch.randn((1, 5, 64), generator = g, dtype = torch.float).to(dev0)
        seed_ids = torch.randint(0, 128, (1, 1), generator = g, dtype = torch.long)
        params = {"dspark_seed_ids": seed_ids, "dspark_prenorm": prenorm}
        out = mtp.sample_from_state(state, params)
        assert out.device == dev0
        assert out.shape == (1, 6)


def test_dspark_confidence_threshold_fp32_precision(monkeypatch):
    """CPU prefix length matches GPU float32 comparison even for non-binary thresholds like 0.3."""
    import math
    import struct

    dev0 = torch.device("cuda:0")
    with torch.inference_mode():
        mtp, target = _make_stub_mtp(dev0, dev0, seed = 23)
        monkeypatch.setenv("EXL3_DSPARK_COLOC_MARKOV", "0")
        mtp.attach_to(target)

        # Pick thresholds whose float64 and float32 representations differ (e.g. 0.3, 0.7) and
        # construct exact logits whose sigmoid lands right on the float32 boundary
        for thr in (0.3, 0.6, 0.7):
            thr_f32 = struct.unpack("f", struct.pack("f", thr))[0]
            # Exact logit yielding sigmoid(x) == thr_f32 in float32
            logit_exact = math.log(thr_f32 / (1.0 - thr_f32))
            vals = torch.tensor([[logit_exact, logit_exact, -10.0, 10.0, 10.0]], dtype = torch.float, device = dev0)
            cs_gpu = torch.sigmoid(vals)
            expected = int(torch.cumprod((cs_gpu >= thr).to(torch.int32), dim = 1).sum(dim = 1).max().item())

            mtp.draft_conf_threshold = thr
            mtp.confidence.forward = lambda x, params, _v = vals.unsqueeze(-1): _v
            state = torch.zeros((1, 5, 64), dtype = torch.half, device = dev0)
            prenorm = torch.zeros((1, 5, 64), dtype = torch.float, device = dev0)
            seed_ids = torch.zeros((1, 1), dtype = torch.long)
            params = {"dspark_seed_ids": seed_ids, "dspark_prenorm": prenorm}
            mtp.sample_from_state(state, params)
            assert params["draft_confidence_len"] == expected, (
                f"threshold {thr}: got {params['draft_confidence_len']} != GPU fp32 {expected}"
            )
