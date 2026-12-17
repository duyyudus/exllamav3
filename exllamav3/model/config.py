from __future__ import annotations
from abc import ABC
import os, json, re
import torch
from ..util.backend import INT8_GEMV_MODE
from dataclasses import dataclass
from ..util.rope import RopeSettings, RopeStyle
from ..loader import SafetensorsCollection
from ..util.file import read_dict, no_value, no_default
import uuid

_SPLIT_RANGE_RE = re.compile(r"^(\d+)(?:(?:-|\.\.)(\d+))?$")
MAX_MOE_CPU_SPLIT_LAYER_IDX = 4096


class MoeCpuSplitSpec:
    """Normalized, bounded per-layer CPU MoE split specification stored as intervals."""

    __slots__ = ("ranges", "default", "max_layer_idx")

    def __init__(self, ranges: tuple[tuple[int, int, int], ...], default: int = 0):
        self.ranges = ranges
        self.default = default
        self.max_layer_idx = max((b for _, b, _ in ranges), default = -1)

    def validate_layers(self, num_layers: int | None):
        if num_layers is not None and self.max_layer_idx >= num_layers:
            raise ValueError(
                f"moe_cpu_split layer index {self.max_layer_idx} is out of range for model with "
                f"{num_layers} layers (0..{num_layers - 1})"
            )

    def resolve(self, layer_idx: int | None) -> int:
        if layer_idx is not None:
            for a, b, count in reversed(self.ranges):
                if a <= layer_idx <= b:
                    return count
        return self.default

    def enabled(self) -> bool:
        return self.default > 0 or any(count > 0 for _, _, count in self.ranges)

    def __repr__(self) -> str:
        parts = [f"{a}:{c}" if a == b else f"{a}-{b}:{c}" for a, b, c in self.ranges]
        if self.default:
            parts.append(f"*:{self.default}")
        return f"MoeCpuSplitSpec({','.join(parts)!r})"


def parse_moe_cpu_split(value, max_layers: int | None = None):
    """Parse a uniform or per-layer CPU MoE split spec without expanding ranges.

    Accepted forms:
      - int >= 0 (or numeric string like "115"): uniform tail count for every layer
      - MoeCpuSplitSpec: already normalized (validated against max_layers if given)
      - list[int] / tuple[int, ...]: per-layer counts indexed by layer id (missing layers -> 0)
      - dict[int, int]: explicit per-layer map with optional "*" default
      - str spec: comma-separated entries "idx:count", "a-b:count", "a..b:count" (inclusive),
        or "*:default" for unspecified layers.
    """
    if value is None:
        return None
    if isinstance(value, MoeCpuSplitSpec):
        value.validate_layers(max_layers)
        return value
    if isinstance(value, bool):
        raise ValueError("moe_cpu_split must be a non-negative int, list[int], dict, or per-layer spec string")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"moe_cpu_split must be non-negative, got {value}")
        return value

    upper_bound = (max_layers - 1) if max_layers is not None else MAX_MOE_CPU_SPLIT_LAYER_IDX
    if isinstance(value, (list, tuple)):
        if len(value) - 1 > upper_bound:
            raise ValueError(
                f"moe_cpu_split list length {len(value)} exceeds max layer count {upper_bound + 1}"
            )
        ranges = []
        for idx, item in enumerate(value):
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise ValueError(f"moe_cpu_split list entry {idx} must be a non-negative int, got {item!r}")
            ranges.append((idx, idx, item))
        spec = MoeCpuSplitSpec(tuple(ranges), 0)
        spec.validate_layers(max_layers)
        return spec
    if isinstance(value, dict):
        ranges = []
        default = 0
        for k, v in value.items():
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"moe_cpu_split value for {k!r} must be a non-negative int, got {v!r}")
            if k == "*":
                default = v
                continue
            if isinstance(k, bool) or not isinstance(k, int) or k < 0:
                raise ValueError(f"moe_cpu_split dict key must be non-negative int or '*', got {k!r}")
            if k > upper_bound:
                raise ValueError(f"moe_cpu_split layer index {k} exceeds maximum {upper_bound}")
            ranges.append((k, k, v))
        spec = MoeCpuSplitSpec(tuple(ranges), default)
        spec.validate_layers(max_layers)
        return spec
    if isinstance(value, str):
        s = value.strip()
        if not s:
            raise ValueError("moe_cpu_split string spec cannot be empty")
        if ":" not in s:
            try:
                n = int(s)
            except ValueError as e:
                raise ValueError(f"Invalid moe_cpu_split spec {value!r}") from e
            if n < 0:
                raise ValueError(f"moe_cpu_split must be non-negative, got {n}")
            return n
        ranges = []
        default = 0
        for part in s.split(","):
            part = part.strip()
            if not part:
                raise ValueError(f"Empty segment in moe_cpu_split spec {value!r}")
            if ":" not in part:
                raise ValueError(f"Expected 'layers:count' in moe_cpu_split spec segment {part!r}")
            lhs, rhs = part.split(":", 1)
            lhs, rhs = lhs.strip(), rhs.strip()
            try:
                count = int(rhs)
            except ValueError as e:
                raise ValueError(f"Invalid expert count {rhs!r} in moe_cpu_split spec {value!r}") from e
            if count < 0:
                raise ValueError(f"Negative expert count {count} in moe_cpu_split spec {value!r}")
            if lhs == "*":
                default = count
                continue
            m = _SPLIT_RANGE_RE.match(lhs)
            if not m:
                raise ValueError(f"Invalid layer selector {lhs!r} in moe_cpu_split spec {value!r}")
            a = int(m.group(1))
            b = int(m.group(2)) if m.group(2) is not None else a
            if b < a:
                raise ValueError(f"Reversed layer range {lhs!r} in moe_cpu_split spec {value!r}")
            if b > upper_bound:
                raise ValueError(
                    f"moe_cpu_split layer index {b} in {lhs!r} exceeds maximum {upper_bound}"
                )
            ranges.append((a, b, count))
        spec = MoeCpuSplitSpec(tuple(ranges), default)
        spec.validate_layers(max_layers)
        return spec
    raise ValueError(f"Unsupported moe_cpu_split type: {type(value).__name__}")


def resolve_moe_cpu_split(spec, layer_idx: int | None, max_layers: int | None = None) -> int:
    """Resolve a uniform or per-layer moe_cpu_split spec for one layer index."""
    if spec is None:
        return 0
    parsed = spec if isinstance(spec, (int, MoeCpuSplitSpec)) else parse_moe_cpu_split(spec, max_layers)
    if isinstance(parsed, int):
        if isinstance(parsed, bool) or parsed < 0:
            raise ValueError(f"moe_cpu_split must be a non-negative int, got {parsed!r}")
        return parsed
    parsed.validate_layers(max_layers)
    return parsed.resolve(layer_idx)


def is_moe_cpu_split_enabled(spec) -> bool:
    """True when a uniform or per-layer moe_cpu_split spec offloads at least one expert."""
    if spec is None:
        return False
    parsed = spec if isinstance(spec, (int, MoeCpuSplitSpec)) else parse_moe_cpu_split(spec)
    if isinstance(parsed, int):
        return parsed > 0
    return parsed.enabled()


@dataclass
class InferParams:
    """
    Runtime inference parameters. Configure before loading model/modules
    """

    resolve_moe_cpu_split = staticmethod(resolve_moe_cpu_split)
    is_moe_cpu_split_enabled = staticmethod(is_moe_cpu_split_enabled)

    # Conversion only: keep block-scaled fp4/fp8 checkpoint linears packed as stored and dequantize to fp16 per
    # use (LinearFP16Packed), so a layer of hundreds of fp4 experts costs a quarter of its fp16 footprint
    packed_fp16_source: bool = False

    # Avoid reconstruct path during GEMM. Forces use of low-bsz GEMM/GEMV kernels. Also disables MGEMM path
    no_reconstruct: bool = False

    # Bitrate threshold for enabling MGEMM
    mgemm_K_threshold: int = 0

    # Width threshold for enabling MGEMM regardless of bitrate
    mgemm_n_threshold: int = 0

    def __init__(self):
        # With the int8 GEMV mode (on by default), separate int8 GEMV calls beat the fused MGEMM
        # only when a single matrix is wide enough to fill the GPU on its own (and K is within the
        # int8 gate); narrow same-input pairs stay fused, where batching is what restores
        # utilization. Only pairs the int8 path can take (mul1 codebook) are ever unfused
        # (the int8 mode is off by default on ROCm, see exl3_gemv_int8.cu)
        if INT8_GEMV_MODE > 0:
            self.mgemm_K_threshold = int(os.environ.get("EXL3_MGEMM_K_THRESHOLD", 6))
            self.mgemm_n_threshold = int(os.environ.get("EXL3_MGEMM_N_THRESHOLD", 8192))
        self.mgemm_K_env = "EXL3_MGEMM_K_THRESHOLD" in os.environ
        # Experimental: run the routed experts of the first N block-sparse MoE layers on the CPU
        # (weights in system RAM). Layer-split mode only. Budgets and counters are per component
        # ("text" for the main model; other components, e.g. an MTP head sharing this config, use
        # the draft budget), and each component gets its own worker process so late-loading
        # components never race an already-started worker
        self.moe_cpu_offload = int(os.environ.get("EXL3_MOE_CPU_OFFLOAD", 0))
        self.draft_moe_cpu_offload = 0
        self.moe_cpu_offload_assigned = {}
        # Experimental: per-layer expert split — run the TAIL N routed experts of every
        # eligible block-sparse MoE layer on the CPU worker instead of whole layers, so the
        # CPU GEMMs overlap each layer's own GPU expert compute. Accepts a uniform non-negative
        # int or a per-layer spec ("0-16:98,17-23:142,...", list[int], or dict[int, int]).
        # Mutually exclusive with moe_cpu_offload. Layer-split mode only; requires mul1 experts
        split_env = os.environ.get("EXL3_MOE_CPU_SPLIT")
        self.moe_cpu_split = parse_moe_cpu_split(split_env) if split_env is not None and split_env.strip() != "" else 0
        # Per-component override for draft / MTP heads sharing this config; None inherits
        # moe_cpu_split, 0 keeps the draft/MTP experts on GPU
        draft_split_env = os.environ.get("EXL3_DRAFT_MOE_CPU_SPLIT")
        self.draft_moe_cpu_split = (
            parse_moe_cpu_split(draft_split_env)
            if draft_split_env is not None and draft_split_env.strip() != ""
            else None
        )
        # Pinned expert arena for the CPU worker: the worker's expert weights live in
        # shared chunks the parent maps and page-locks, so streamed prefill DMAs expert blocks
        # straight out of the arena and the per-layer split can promote experts into spare GPU
        # slots on the fly (see moe_cpu_host.MoeCpuTuning). EXL3_MOE_PINNED_ARENA is the default
        self.moe_cpu_pinned_arena = os.environ.get("EXL3_MOE_PINNED_ARENA", "0") != "0"
        self.moe_cpu_component = "text"
        # Worker thread count per component; None defers to EXL3_MOE_CPU_THREADS, then MoeCpuTuning
        # (see moe_cpu_host.MoeCpuTuning)
        self.moe_cpu_threads = None
        # Phase-specific handoff widths. Each unset value inherits EXL3_MOE_CPU_SLOTS.
        self.moe_cpu_prefill_slots = None
        self.moe_cpu_decode_slots = None
        self.draft_moe_cpu_threads = None
        # Store the vision component's linear-layer weights (fp16 weight or EXL3 trellis) in
        # pinned host memory instead of VRAM, computing straight from a zero-copy device alias.
        # Set before loading the vision component
        self.vision_pinned = os.environ.get("EXL3_VISION_PINNED", "0") != "0"
        # Stream an n-gram embedding table (PLE models, e.g. Qwen3.8-Flash-Next) from disk with
        # per-forward row gathers instead of loading the whole table into system RAM (tens of
        # GB). Set before loading the model
        self.ngram_stream_from_disk = os.environ.get("EXL3_NGRAM_STREAM", "1") != "0"
        # Keep separate n-gram scale tables in host RAM even when streaming weight rows.
        self.ngram_scale_ram = False
        # Stage the first disk-backed PLE layer's next chunk during pipelined text prefill.
        self.ngram_prefetch_ahead = False
        # Hold the n-gram table in RAM (implies ngram_stream_from_disk = False) and mlock() it there, so the kernel
        # can neither swap it out nor reclaim it (a swapped row costs a page-in inside the forward). Linux; needs
        # RLIMIT_MEMLOCK to cover the table or CAP_IPC_LOCK. Set before loading the model
        self.ngram_lock = os.environ.get("EXL3_NGRAM_LOCK", "0") != "0"
        # Stream the token embedding table from disk with per-forward row gathers instead of
        # holding it in system RAM. Works for quantized and unquantized tables. Set before
        # loading the model
        self.embed_stream_from_disk = os.environ.get("EXL3_EMBED_STREAM", "0") != "0"

    def use_mgemm(self, K: int, out_features: int, mul1: bool = False, device = None) -> bool:
        # Unfusing only pays when the separate GEMV calls can actually take the int8 path, which
        # requires the mul1 codebook; other tensors always keep the fused MGEMM
        if not mul1:
            return True
        # Fuse when K is at/above the bitrate threshold (int8 GEMV can't take those anyway) or the
        # matrices are too narrow for separate GEMV calls to fill the GPU. The default threshold
        # follows the int8 kernel's per-arch K cap (Hopper takes K = 6 as well, issue #242), unless
        # EXL3_MGEMM_K_THRESHOLD pins it explicitly
        K_thr = self.mgemm_K_threshold
        if K_thr and not self.mgemm_K_env and device is not None:
            import torch
            device = torch.device(device)
            if device.type == "cuda" and device.index is not None:
                from ..ext import exllamav3_ext as ext
                K_thr = ext.exl3_gemv_int8_max_k(device.index) + 1
        return K >= K_thr or (self.mgemm_n_threshold > 0 and out_features < self.mgemm_n_threshold)


class NullConfig:
    def __init__(self):
        self.infer_params = InferParams()


class Config(ABC):
    arch_string = None
    load_isq: bool

    def __init__(
        self,
        directory: str,
        model_classes: dict,
        layer_map: list[int] | str | None = None,
        config_key: str | None = None,
        **kwargs,
    ):
        """
        Read HF model config and prepare it for instantiation and loading

        :param directory:
            Directory containg the model config.json, weights, etc.

        :param layer_map:
            List of layer indices for RYS relayering. Forward passes will traverse the model in this order.
            If layers repeat, attached cache will allocate individual key/value tensors for each instance of
            each layer. Model weights are still loaded in the original layer order.

            Alternatively, can be a string spec, e.g.:
                "0,1,2,3,4,5,6,4,5,6"   list of ints to parse
                "0..6,4..6"             inclusive intervals
                "0..6,4,5,6"            mixed ints and intervals
                "..,4.."                open-ended intervals (limited by model)
        """

        self.directory = directory
        self.model_classes = model_classes
        self.uuid = uuid.uuid4()

        # Verify architecture
        self.config_filename = os.path.join(directory, "config.json")
        with open(self.config_filename, encoding = "utf8") as f:
            self.config_dict = json.load(f)

        assert len(self.config_dict["architectures"]) == 1, \
            f"Multiple architectures defined in {self.config_filename}"

        arch = self.config_dict["architectures"][0]
        assert arch == self.arch_string, \
            f"Unexpected architecture {arch} in {self.config_filename}, should be {self.arch_string}."
        self.architecture = arch

        # Some multimodal wrappers keep the language model's HF config in a named sub-dict.
        # The wrapper architecture is still checked above, while architecture-specific parsers
        # can read model dimensions and layer layouts from the nested language-model config.
        if config_key is not None:
            assert config_key in self.config_dict, \
                f"Missing {config_key!r} in {self.config_filename}"
            # Keep wrapper-level token IDs and shared generation settings available while
            # using the nested config as the source of language-model dimensions.
            self.config_dict = {**self.config_dict[config_key], **self.config_dict}

        # Collect all .safetensors files in directory
        self.stc = SafetensorsCollection(directory, kwargs.get("load_method"), self.get_tensor_name_fixes())

        # Standard params, vocab
        self.bos_token_id = self.read_cfg(int, ["bos_token_id", "text_config->bos_token_id"], None)
        self.eos_token_id = self.read_cfg([int, list], ["eos_token_id", "text_config->eos_token_id"], None)
        self.pad_token_id = self.read_cfg(int, ["pad_token_id", "text_config->pad_token_id"], None)
        # Placeholder token a multimodal prompt carries in place of each image (older configs: image_token_index)
        self.image_token_id = self.read_cfg(int, ["image_token_id", "image_token_index"], None)
        self.vocab_size = self.read_cfg(int, ["vocab_size", "text_config->vocab_size"], None)
        if isinstance(self.eos_token_id, list):
            self.eos_token_id_list = self.eos_token_id
            self.eos_token_id = self.eos_token_id[0]
        else:
            self.eos_token_id_list = [self.eos_token_id]

        # Make sure no None entries in list
        self.eos_token_id_list = [e for e in self.eos_token_id_list if e is not None]

        # Standard params, unused
        self.initializer_range = self.read_cfg(float, "initializer_range", 0.02)

        # Universal params
        self.num_hidden_layers = -1
        self.head_dim = -1
        self.num_q_heads = -1
        self.num_kv_heads = -1
        self.pos_encoding_mode = "NONE"
        # Multimodal configs keep the text model's limit under text_config (Qwen3.5/3.8, Gemma4,
        # Mistral3, GLM-4v/5, Muse, Step3.7 ...); the RoPE settings already read the nested dict,
        # this keeps the public value in step with them
        self.max_position_embeddings = self.read_cfg(
            int,
            ["max_position_embeddings", "text_config->max_position_embeddings"],
            self.default_max_position_embeddings()
        )

        # Main RoPE module (for MRoPE, individual attn layers have their own modules)
        self.g_rope = None

        # Load parameters
        self.load_isq = False

        # Layer map
        if layer_map is None:
            self.layer_map = None
            self.layer_map_str = None
        elif isinstance(layer_map, str):
            self.layer_map = None
            self.layer_map_str = layer_map
        else:
            assert isinstance(layer_map, list), "layer_map must be string or list of ints"
            self.layer_map = layer_map
            self.layer_map_str = None

        # Inference parameters
        self.infer_params = InferParams()


    def get_tensor_name_fixes(self):
        return {}


    def default_max_position_embeddings(self):
        return 8192


    def read_cfg(self, *args):
        """
        Read from config.json, see read()
        """
        return read_dict(self.config_dict, *args)


    def assert_cfg(
        self,
        expected_type: type | list[type],
        keys: str | list[str],
        expected_value = no_value,
        optional = False
    ):
        """
        Read from config.json, see read(). Assert that config item either:
            - has expected value, or
            - has one of the expected values (if expected_value is list), or
            - is not present (if expected_value == no_value), or
        """

        value = self.read_cfg(expected_type, keys, no_value)
        if isinstance(expected_value, list):
            if value not in expected_value:
                raise ValueError(f"Key {keys} expected to be one of {expected_value} but was {value}")
        else:
            if value == no_value and not optional:
                raise ValueError(f"Key {keys} expected but not present.")
            if value != no_value and value != expected_value:
                raise ValueError(f"Key {keys} expected to have value {expected_value} but was {value}")


    @staticmethod
    # def from_directory(directory: str, arch_override: str | None = None, **kwargs) -> Config:
    def from_directory(directory: str, **kwargs) -> Config:
        """
        Create config from the specified directory if it contains a HF model of a supported architecture

        :param directory:
            Directory containing model files

        :param kwargs:
            load_method:
                See exllamav3.loader.safetensors.SafetensorsCollection

        :return:
            Architecture-specific config deriving from Exl2Config
        """

        from exllamav3.architecture.architectures import get_architectures
        architectures = get_architectures()

        config_filename = os.path.join(directory, "config.json")
        with open(config_filename, encoding = "utf8") as f:
            config_dict = json.load(f)

        assert "architectures" in config_dict, f"No architecture defined in {config_filename}"
        archs = config_dict["architectures"]
        assert len(archs) == 1, f"Multiple architectures defined in {config_filename}"
        arch = archs[0]
        assert arch in architectures, f"Unknown architecture {arch} in {config_filename}"

        arch_def = architectures[arch]
        config_class = arch_def["config_class"]
        # config = config_class(directory, arch_override = arch_override, **kwargs)
        config = config_class(directory, **kwargs)
        return config


    def read_rope_settings_default(
        self,
        rope_style: RopeStyle,
        default_rope_theta: float = 10000.0,
        default_partial_rotary_factor: float = 1.0,
        config_dict: dict | None = None,
        theta_key: str | list = None,
        override_type: str = None,
        override_head_dim: int | None = None,
        yarn_mscale_ratio: bool = False
    ):
        if config_dict is None:
            config_dict = self.config_dict

        if theta_key is None:
            theta_key = ["rope_theta", "rope_parameters->rope_theta"]

        return RopeSettings(
            head_dim = override_head_dim or self.head_dim,
            rope_theta = read_dict(
                config_dict,
                float,
                theta_key,
                default_rope_theta,
                wrong_type_as_missing = True
            ),
            rope_scaling = read_dict(config_dict, dict, ["rope_scaling", "rope_parameters"], None),
            rotary_dim = read_dict(config_dict, int, "rotary_dim", None),
            partial_rotary_factor = read_dict(
                config_dict,
                float,
                ["partial_rotary_factor", "rope_parameters->partial_rotary_factor"],
                default_partial_rotary_factor,
                wrong_type_as_missing = True
            ),
            max_position_embeddings = read_dict(config_dict, int, "max_position_embeddings", None),
            original_max_position_embeddings = read_dict(config_dict, int, "original_max_position_embeddings", None),
            rope_style = rope_style,
            override_type = override_type,
            yarn_mscale_ratio = yarn_mscale_ratio
        )


    def override_dynamic_seq_len(self, new_max_position_embeddings: int):
        """
        Override max_position_embeddings from the config. Necessary for some models (like Phi) that have two
        sets of RoPE factors, so the correct set can be loaded as the model is initialized. Changing this after
        the model is created has no effect.
        """
        pass
