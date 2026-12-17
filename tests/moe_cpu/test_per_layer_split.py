"""Unit tests for per-layer CPU MoE split parsing, resolution, and rollback safety."""

from types import SimpleNamespace
import pytest

from exllamav3.model.config import (
    InferParams,
    MAX_MOE_CPU_SPLIT_LAYER_IDX,
    MoeCpuSplitSpec,
    is_moe_cpu_split_enabled,
    parse_moe_cpu_split,
    resolve_moe_cpu_split,
)
from exllamav3.model.moe_cpu_host import MoeCpuHost
from exllamav3.modules.block_sparse_mlp_cpu import BlockSparseMLP_CPU, _split_layer_index


def test_parse_and_resolve_per_layer_split():
    assert parse_moe_cpu_split(0) == 0
    assert parse_moe_cpu_split("115") == 115
    assert resolve_moe_cpu_split(115, 0) == 115
    assert resolve_moe_cpu_split(115, 39) == 115
    assert not is_moe_cpu_split_enabled(0)
    assert is_moe_cpu_split_enabled(115)

    spec = "0-16:98,17-23:142,24-29:115,30-34:78,35-39:98"
    assert is_moe_cpu_split_enabled(spec)
    assert resolve_moe_cpu_split(spec, 0) == 98
    assert resolve_moe_cpu_split(spec, 16) == 98
    assert resolve_moe_cpu_split(spec, 17) == 142
    assert resolve_moe_cpu_split(spec, 23) == 142
    assert resolve_moe_cpu_split(spec, 24) == 115
    assert resolve_moe_cpu_split(spec, 30) == 78
    assert resolve_moe_cpu_split(spec, 39) == 98
    assert resolve_moe_cpu_split(spec, 40) == 0

    spec_wild = "0..1:56, *:96"
    assert resolve_moe_cpu_split(spec_wild, 0) == 56
    assert resolve_moe_cpu_split(spec_wild, 1) == 56
    assert resolve_moe_cpu_split(spec_wild, 2) == 96

    assert resolve_moe_cpu_split([56, 80, 96], 0) == 56
    assert resolve_moe_cpu_split([56, 80, 96], 2) == 96
    assert resolve_moe_cpu_split([56, 80, 96], 3) == 0
    assert not is_moe_cpu_split_enabled("0-2:0")
    assert not is_moe_cpu_split_enabled([0, 0])


@pytest.mark.parametrize("bad", [True, -1, "", "bad", "10-5:10", "0:-2", "0:abc", [1, -1], {0: True}])
def test_parse_moe_cpu_split_rejects_invalid(bad):
    with pytest.raises(ValueError):
        parse_moe_cpu_split(bad)


def test_env_var_per_layer_split(monkeypatch):
    monkeypatch.setenv("EXL3_MOE_CPU_SPLIT", "0-16:98,17-39:115")
    monkeypatch.setenv("EXL3_DRAFT_MOE_CPU_SPLIT", "0:56,1:80,2:96")
    ip = InferParams()
    assert resolve_moe_cpu_split(ip.moe_cpu_split, 16) == 98
    assert resolve_moe_cpu_split(ip.moe_cpu_split, 17) == 115
    assert resolve_moe_cpu_split(ip.draft_moe_cpu_split, 0) == 56
    assert resolve_moe_cpu_split(ip.draft_moe_cpu_split, 2) == 96


def test_split_layer_index_and_per_layer_dispatch():
    assert _split_layer_index("model.layers.17.mlp") == 17
    assert _split_layer_index("mtp.2.ffn") == 2
    assert _split_layer_index("custom.5.moe") == 5
    assert _split_layer_index("no_index") is None

    def probe(comp, key, moe_split, draft_split):
        ip = InferParams()
        ip.moe_cpu_component = comp
        ip.moe_cpu_split = moe_split
        ip.draft_moe_cpu_split = draft_split
        seen = []

        class Dummy(BlockSparseMLP_CPU):
            def load_cpu_split(self, device, split_k, **kwargs):
                seen.append(split_k)
                return True

        m = Dummy()
        m.key = key
        m.config = SimpleNamespace(infer_params = ip)
        m.num_experts = 384 if comp == "text" else 128
        m.num_local_experts = m.num_experts
        m.routing_first = None
        m.cpu_split_first = None
        m.gated = True
        m.activation_fn = "silu"
        m.cpu_maybe_split_load("cuda:0")
        return seen

    assert probe("text", "layers.16.ffn", "0-16:98,17-23:142", None) == [98]
    assert probe("text", "layers.17.ffn", "0-16:98,17-23:142", None) == [142]
    assert probe("text", "layers.24.ffn", "0-16:98,17-23:142", None) == []
    assert probe("mtp", "mtp.0.ffn", "0-16:98", "0:56,1:80,2:96") == [56]
    assert probe("mtp", "mtp.1.ffn", "0-16:98", "0:56,1:80,2:96") == [80]
    assert probe("mtp", "mtp.2.ffn", "0-16:98", "0:56,1:80,2:96") == [96]


def test_register_layer_rollback_guard_rejects_mismatched_split():
    host = object.__new__(MoeCpuHost)
    host.by_key = {"layers.17.ffn": 0}
    host.specs = [
        {
            "gate_keys": ["g0", "g1"],
            "up_keys": ["u0", "u1"],
            "down_keys": ["d0", "d1"],
            "num_experts": 2,
        }
    ]
    host.live_layers = 0
    host.aux = [None]

    # Exact match succeeds (normal cross-device autosplit rollback)
    idx = host.register_layer(
        "layers.17.ffn", ["g0", "g1"], ["u0", "u1"], ["d0", "d1"], 0, 0.0, 64, 64, 2, aux = {"x": 1}
    )
    assert idx == 0
    assert host.live_layers == 1
    assert host.aux[0] == {"x": 1}

    # Mismatched expert list must raise instead of silently returning stale num_experts
    with pytest.raises(RuntimeError, match = "changed offloaded experts"):
        host.register_layer(
            "layers.17.ffn", ["g0"], ["u0"], ["d0"], 0, 0.0, 64, 64, 2, aux = {"x": 2}
        )


def test_parse_moe_cpu_split_compact_and_bounded():
    # Large valid range stays compact as an interval instead of expanding a giant dict
    spec = parse_moe_cpu_split(f"0-{MAX_MOE_CPU_SPLIT_LAYER_IDX}:98")
    assert isinstance(spec, MoeCpuSplitSpec)
    assert len(spec.ranges) == 1
    assert spec.resolve(MAX_MOE_CPU_SPLIT_LAYER_IDX) == 98

    # Oversized ranges and out-of-range layer counts are rejected without allocating
    with pytest.raises(ValueError, match = "exceeds maximum"):
        parse_moe_cpu_split("0-999999999:98")
    with pytest.raises(ValueError, match = "exceeds maximum"):
        parse_moe_cpu_split("0-40:98", max_layers = 40)
    with pytest.raises(ValueError, match = "exceeds max layer count"):
        parse_moe_cpu_split([10] * 41, max_layers = 40)
    with pytest.raises(ValueError, match = "out of range"):
        resolve_moe_cpu_split(parse_moe_cpu_split("0-40:98"), 0, max_layers = 40)


def test_cpu_maybe_split_load_validates_layer_count_and_caches_spec():
    class Dummy(BlockSparseMLP_CPU):
        def load_cpu_split(self, device, split_k, **kwargs):
            self.loaded.append(split_k)
            return True

    def make_mod(ip, key, n_text, n_mtp):
        m = Dummy()
        m.key = key
        m.loaded = []
        m.config = SimpleNamespace(
            infer_params = ip,
            num_hidden_layers = n_text,
            num_mtp_layers = n_mtp,
        )
        m.num_experts = 128
        m.num_local_experts = 128
        m.routing_first = None
        m.cpu_split_first = None
        m.gated = True
        m.activation_fn = "silu"
        return m

    # Text spec normalized once onto ip and reused by subsequent layers
    ip = InferParams()
    ip.moe_cpu_component = "text"
    ip.moe_cpu_split = "0-16:98,17-39:115"
    ip.draft_moe_cpu_split = "0:56,1:80,2:96"
    m0 = make_mod(ip, "layers.0.ffn", 40, 3)
    m0.cpu_maybe_split_load("cuda:0")
    assert isinstance(ip.moe_cpu_split, MoeCpuSplitSpec)
    cached = ip.moe_cpu_split
    m17 = make_mod(ip, "layers.17.ffn", 40, 3)
    m17.cpu_maybe_split_load("cuda:0")
    assert ip.moe_cpu_split is cached
    assert m0.loaded == [98] and m17.loaded == [115]

    # Out-of-bounds text layer index rejected against num_hidden_layers
    ip_bad_text = InferParams()
    ip_bad_text.moe_cpu_component = "text"
    ip_bad_text.moe_cpu_split = "0-40:98"
    ip_bad_text.draft_moe_cpu_split = "0:56"
    with pytest.raises(ValueError):
        make_mod(ip_bad_text, "layers.0.ffn", 40, 3).cpu_maybe_split_load("cuda:0")

    # Out-of-bounds MTP layer index rejected against num_mtp_layers
    ip_bad_mtp = InferParams()
    ip_bad_mtp.moe_cpu_component = "mtp"
    ip_bad_mtp.draft_moe_cpu_split = "0-3:96"
    with pytest.raises(ValueError):
        make_mod(ip_bad_mtp, "mtp.0.ffn", 40, 3).cpu_maybe_split_load("cuda:0")

    # GLM-style MTP layer numbered after text layers (model.layers.61.mlp) is accepted
    ip_glm = InferParams()
    ip_glm.moe_cpu_component = "mtp"
    ip_glm.draft_moe_cpu_split = "61:40"
    m_glm = make_mod(ip_glm, "model.layers.61.mlp", 61, 1)
    m_glm.cpu_maybe_split_load("cuda:0")
    assert m_glm.loaded == [40]
    assert isinstance(ip_glm.draft_moe_cpu_split, MoeCpuSplitSpec)

    # Inherited MTP on DeepSeek-style architectures (separate mtp.0..2 keys) must NOT accept
    # text layer indices >= num_hidden_layers (e.g. 40-42 on a 40-layer model)
    from exllamav3.architecture.deepseek_v4_mtp import DeepseekV4MTPModel
    from exllamav3.architecture.glm5_next_mtp import Glm5NextMTPModel

    for classes in ({}, {"mtp": DeepseekV4MTPModel}):
        ip_ds = InferParams()
        ip_ds.moe_cpu_component = "text"
        ip_ds.moe_cpu_split = "40-42:98"
        ip_ds.draft_moe_cpu_split = None
        m_ds = make_mod(ip_ds, "layers.0.ffn", 40, 3)
        m_ds.config.model_classes = classes
        with pytest.raises(ValueError):
            m_ds.cpu_maybe_split_load("cuda:0")

    # Inherited MTP on GLM-5 / Ling (BailingHybrid) architectures (layers.{N+i}) DOES accept index N
    from exllamav3.architecture.bailing_hybrid_mtp import BailingHybridMTPModel

    for mtp_cls in (Glm5NextMTPModel, BailingHybridMTPModel):
        ip_glm_inh = InferParams()
        ip_glm_inh.moe_cpu_component = "text"
        ip_glm_inh.moe_cpu_split = "0-60:80,61:40"
        ip_glm_inh.draft_moe_cpu_split = None
        m_glm_t = make_mod(ip_glm_inh, "model.layers.0.mlp", 61, 1)
        m_glm_t.config.model_classes = {"mtp": mtp_cls}
        m_glm_t.cpu_maybe_split_load("cuda:0")
        assert m_glm_t.loaded == [80]

        ip_glm_oob = InferParams()
        ip_glm_oob.moe_cpu_component = "text"
        ip_glm_oob.moe_cpu_split = "62:40"
        ip_glm_oob.draft_moe_cpu_split = None
        m_glm_oob = make_mod(ip_glm_oob, "model.layers.0.mlp", 61, 1)
        m_glm_oob.config.model_classes = {"mtp": mtp_cls}
        with pytest.raises(ValueError):
            m_glm_oob.cpu_maybe_split_load("cuda:0")
