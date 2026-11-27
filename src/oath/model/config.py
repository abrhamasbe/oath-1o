"""Configuration, 3-mode thinking contracts, and 512K 4GB VRAM memory physics for Oath 1.o."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path
from typing import Any, Mapping

import yaml


class ThinkingMode(str, Enum):
    """Exact 3 thinking modes supported by Oath 1.o."""

    NONE = "none"
    LOW = "low"
    HIGH = "high"

    @classmethod
    def from_str(cls, value: str | ThinkingMode) -> ThinkingMode:
        if isinstance(value, cls):
            return value
        normalized = value.strip().lower()
        for member in cls:
            if member.value == normalized:
                return member
        raise ValueError(f"Unsupported thinking mode '{value}'. Expected one of: none, low, high.")


@dataclass(frozen=True)
class ThinkingModePolicy:
    """Loop budget, energy threshold, and explicit <think> token contract per mode."""

    mode: ThinkingMode
    special_token: str
    t_min: int
    t_max: int
    epsilon: float
    allow_explicit_think: bool
    max_explicit_think_tokens: int
    max_output_tokens: int


DEFAULT_MODE_POLICIES: dict[ThinkingMode, ThinkingModePolicy] = {
    ThinkingMode.NONE: ThinkingModePolicy(
        mode=ThinkingMode.NONE,
        special_token="<|think_mode:none|>",
        t_min=1,
        t_max=1,
        epsilon=1.0,
        allow_explicit_think=False,
        max_explicit_think_tokens=0,
        max_output_tokens=32768,
    ),
    ThinkingMode.LOW: ThinkingModePolicy(
        mode=ThinkingMode.LOW,
        special_token="<|think_mode:low|>",
        t_min=2,
        t_max=2,
        epsilon=0.08,
        allow_explicit_think=True,
        max_explicit_think_tokens=384,
        max_output_tokens=65536,
    ),
    ThinkingMode.HIGH: ThinkingModePolicy(
        mode=ThinkingMode.HIGH,
        special_token="<|think_mode:high|>",
        t_min=2,
        t_max=4,
        epsilon=0.03,
        allow_explicit_think=True,
        max_explicit_think_tokens=65536,
        max_output_tokens=131072,
    ),
}


@dataclass(frozen=True)
class MemoryBudget512K:
    """Exact physical memory breakdown on 4 GB VRAM (Intel Arc A530M) + 16 GB System RAM."""

    weights_q4_k_m_mb: float
    deltanet_states_fp16_mb: float
    deltanet_conv_fp16_mb: float
    kv_bytes_per_token_q4_0: float
    hot_vram_tokens: int
    hot_vram_kv_mb: float
    runtime_scratch_mb: float
    total_vram_mb: float
    vram_headroom_under_4gb_mb: float
    cold_ram_512k_kv_mb: float
    fits_4gb_vram: bool
    fits_16gb_ram: bool

    @classmethod
    def compute(
        cls,
        config: OathConfig,
        hot_vram_tokens: int = 65536,
        total_context_tokens: int = 524288,
        estimated_text_params: float = 3.52e9,
        q4_k_m_bits_per_weight: float = 4.85,
        runtime_scratch_mb: float = 350.0,
    ) -> MemoryBudget512K:
        weights_bytes = estimated_text_params * (q4_k_m_bits_per_weight / 8.0)
        weights_mb = weights_bytes / (1024.0 * 1024.0)

        num_deltanet = config.num_deltanet_layers
        num_attn = config.num_attention_layers

        # 24 layers x 32 V-heads x 128 x 128 x 2B (FP16) = 25,165,824 B (25.17 MB decimal / 24.0 MiB)
        deltanet_state_bytes = (
            num_deltanet
            * config.linear_num_value_heads
            * config.linear_key_head_dim
            * config.linear_value_head_dim
            * 2
        )
        deltanet_states_mb = deltanet_state_bytes / 1.0e6

        conv_channels = (
            2 * config.linear_num_key_heads * config.linear_key_head_dim
            + config.linear_num_value_heads * config.linear_value_head_dim
        )
        deltanet_conv_bytes = num_deltanet * conv_channels * max(config.linear_conv_kernel_dim - 1, 1) * 2
        deltanet_conv_mb = deltanet_conv_bytes / 1.0e6

        # Q4_0 block: 32 int4 values (16B) + 1 fp16 scale (2B) = 18B per 32 values = 0.5625 B/val
        attn_vals_per_token = num_attn * config.num_key_value_heads * config.head_dim * 2
        kv_bytes_per_token = attn_vals_per_token * (18.0 / 32.0)

        hot_vram_kv_mb = (hot_vram_tokens * kv_bytes_per_token) / 1.0e6
        cold_ram_512k_kv_mb = (total_context_tokens * kv_bytes_per_token) / 1.0e6

        total_vram_mb = (
            weights_mb + deltanet_states_mb + deltanet_conv_mb + hot_vram_kv_mb + runtime_scratch_mb
        )
        vram_limit_mb = 4096.0
        headroom = vram_limit_mb - total_vram_mb

        return cls(
            weights_q4_k_m_mb=round(weights_mb, 2),
            deltanet_states_fp16_mb=round(deltanet_states_mb, 2),
            deltanet_conv_fp16_mb=round(deltanet_conv_mb, 2),
            kv_bytes_per_token_q4_0=round(kv_bytes_per_token, 2),
            hot_vram_tokens=hot_vram_tokens,
            hot_vram_kv_mb=round(hot_vram_kv_mb, 2),
            runtime_scratch_mb=round(runtime_scratch_mb, 2),
            total_vram_mb=round(total_vram_mb, 2),
            vram_headroom_under_4gb_mb=round(headroom, 2),
            cold_ram_512k_kv_mb=round(cold_ram_512k_kv_mb, 2),
            fits_4gb_vram=total_vram_mb <= 3600.0,
            fits_16gb_ram=cold_ram_512k_kv_mb <= 10240.0,
        )


@dataclass
class OathConfig:
    """Full architectural configuration for Oath 1.o (Qwen3.5-4B hybrid text backbone + Contractive mHC)."""

    model_type: str = "oath_1o"
    source_backbone: str = "Qwen/Qwen3.5-4B"
    pinned_revision: str = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    vocab_size: int = 248320
    hidden_size: int = 2560
    intermediate_size: int = 9216
    num_hidden_layers: int = 32
    full_attention_interval: int = 4
    rms_norm_eps: float = 1e-6
    zero_centered_rms_norm: bool = True
    tie_word_embeddings: bool = True

    # Gated Attention (8 layers: indices 3, 7, 11, 15, 19, 23, 27, 31)
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    attention_bias: bool = False
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    attention_dropout: float = 0.0

    # Gated DeltaNet (24 linear attention layers)
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    deltanet_chunk_size: int = 64

    # 3 Physical Zones: Prelude [0:8], Recurrent Core [8:24], Coda [24:32]
    prelude_end: int = 8
    core_end: int = 24

    # Contractive Manifold-Constrained Latent Loop (ContractiveMHCLoop)
    num_streams: int = 4
    max_loop_steps: int = 4
    sinkhorn_iters: int = 10
    sinkhorn_temperature: float = 1.0
    sinkhorn_logit_cap: float = 8.5
    beta_max: float = 0.35
    alpha_scale: float = 0.25
    halting_hidden_dim: int = 256
    halting_eps: float = 1e-6
    gradient_checkpointing: bool = False
    gradient_checkpointing_min_seq_len: int = 2048

    # Native Qwen3.5 Multi-Token Prediction (1 full-attention decoder layer unrolled up to 2 steps)
    mtp_num_hidden_layers: int = 1
    num_mtp_heads: int = 2

    # YaRN 512K Context Scaling (applied ONLY to Gated Attention layers + MTP attention)
    original_max_position_embeddings: int = 262144
    max_position_embeddings: int = 524288
    yarn_enabled: bool = True
    yarn_factor: float = 2.0
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0
    yarn_mscale: float = 1.07

    # Exact Qwen3.5 248,320 Tokenizer IDs (verified against Qwen/Qwen3.5-4B tokenizer_config.json):
    #   248044 = <|endoftext|>, 248045 = <|im_start|>, 248046 = <|im_end|>
    #   248076 = last pretrained special token (<|audio_pad|>) -> slots 248077..248319 are free!
    bos_token_id: int | None = None
    eos_token_id: int = 248046
    eot_token_id: int = 248044
    pad_token_id: int = 248044
    im_start_token_id: int = 248045
    im_end_token_id: int = 248046
    think_start_token_id: int = 248313
    think_end_token_id: int = 248314
    mode_none_token_id: int = 248315
    mode_low_token_id: int = 248316
    mode_high_token_id: int = 248317

    # Stage-0..3 teacher bridge dimensions (discarded at export)
    teacher_hidden_size: int = 3072
    num_teacher_bridges: int = 4

    layer_types: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.layer_types:
            self.layer_types = [
                "full_attention" if (idx + 1) % self.full_attention_interval == 0 else "linear_attention"
                for idx in range(self.num_hidden_layers)
            ]
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types length ({len(self.layer_types)}) must match num_hidden_layers ({self.num_hidden_layers})"
            )
        if not (0 <= self.prelude_end < self.core_end <= self.num_hidden_layers):
            raise ValueError(
                f"Invalid zone boundaries: prelude_end={self.prelude_end}, core_end={self.core_end}, "
                f"num_hidden_layers={self.num_hidden_layers}"
            )
        if self.linear_num_value_heads % self.linear_num_key_heads != 0:
            raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

    @property
    def num_attention_layers(self) -> int:
        return sum(1 for lt in self.layer_types if lt == "full_attention")

    @property
    def num_deltanet_layers(self) -> int:
        return sum(1 for lt in self.layer_types if lt == "linear_attention")

    @property
    def stop_token_ids(self) -> tuple[int, ...]:
        ids = {self.eos_token_id, self.eot_token_id, self.im_end_token_id}
        return tuple(sorted(i for i in ids if i >= 0))

    def policy_for_mode(self, mode: str | ThinkingMode) -> ThinkingModePolicy:
        return DEFAULT_MODE_POLICIES[ThinkingMode.from_str(mode)]

    def infer_mode_from_input_ids(self, input_ids: Any, fallback: ThinkingMode = ThinkingMode.LOW) -> ThinkingMode:
        """Detect explicit thinking mode control token in prompt if present."""
        flat = input_ids.reshape(-1).tolist() if hasattr(input_ids, "reshape") else list(input_ids)
        for tok in reversed(flat):
            if tok == self.mode_none_token_id:
                return ThinkingMode.NONE
            if tok == self.mode_low_token_id:
                return ThinkingMode.LOW
            if tok == self.mode_high_token_id:
                return ThinkingMode.HIGH
        return fallback

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_hf_config(
        cls,
        hf_config: Mapping[str, Any] | Any,
        enable_yarn_512k: bool = True,
        prelude_end: int | None = None,
        core_end: int | None = None,
    ) -> OathConfig:
        """Construct OathConfig directly from a HuggingFace Qwen3.5 `config.json` dict or PretrainedConfig."""
        if isinstance(hf_config, (str, Path)):
            raw: dict[str, Any] = json.loads(Path(hf_config).read_text(encoding="utf-8"))
        elif isinstance(hf_config, Mapping):
            raw = dict(hf_config)
        elif hasattr(hf_config, "to_dict"):
            raw = hf_config.to_dict()
        else:
            raise TypeError(f"Unsupported hf_config object: {type(hf_config)}")

        tc = dict(raw.get("text_config", raw))
        rope = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
        n_layers = int(tc.get("num_hidden_layers", 32))
        p_end = prelude_end if prelude_end is not None else max(1, n_layers // 4)
        c_end = core_end if core_end is not None else max(p_end + 1, (3 * n_layers) // 4)
        orig_max_pos = int(tc.get("max_position_embeddings", 262144))
        vocab_sz = int(tc.get("vocab_size", 248320))

        eos_raw = tc.get("eos_token_id")
        if eos_raw is None:
            eos_raw = 248044 if vocab_sz >= 248320 else (vocab_sz - 1)
        if isinstance(eos_raw, list):
            eot_id = int(eos_raw[0])
            eos_id = int(eos_raw[-1])
        else:
            eot_id = int(eos_raw)
            eos_id = 248046 if vocab_sz >= 248320 else int(eos_raw)

        return cls(
            vocab_size=vocab_sz,
            hidden_size=int(tc.get("hidden_size", 2560)),
            intermediate_size=int(tc.get("intermediate_size", 9216)),
            num_hidden_layers=n_layers,
            full_attention_interval=int(tc.get("full_attention_interval", 4)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            zero_centered_rms_norm=bool(tc.get("zero_centered_rms_norm", True)),
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", raw.get("tie_word_embeddings", True))),
            num_attention_heads=int(tc.get("num_attention_heads", 16)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 4)),
            head_dim=int(tc.get("head_dim", 256)),
            attention_bias=bool(tc.get("attention_bias", False)),
            rope_theta=float(rope.get("rope_theta", tc.get("rope_theta", 10_000_000.0))),
            partial_rotary_factor=float(rope.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))),
            attention_dropout=float(tc.get("attention_dropout", 0.0)),
            linear_num_key_heads=int(tc.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(tc.get("linear_num_value_heads", 32)),
            linear_key_head_dim=int(tc.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(tc.get("linear_value_head_dim", 128)),
            linear_conv_kernel_dim=int(tc.get("linear_conv_kernel_dim", 4)),
            prelude_end=p_end,
            core_end=c_end,
            mtp_num_hidden_layers=int(tc.get("mtp_num_hidden_layers", 1)),
            num_mtp_heads=int(tc.get("num_mtp_heads", 2)),
            original_max_position_embeddings=orig_max_pos,
            max_position_embeddings=orig_max_pos * 2 if enable_yarn_512k else orig_max_pos,
            yarn_enabled=enable_yarn_512k,
            yarn_factor=2.0 if enable_yarn_512k else 1.0,
            yarn_mscale=1.07 if enable_yarn_512k else 1.0,
            eos_token_id=min(eos_id, vocab_sz - 1),
            eot_token_id=min(eot_id, vocab_sz - 1),
            pad_token_id=min(int(tc.get("pad_token_id") or eot_id), vocab_sz - 1),
            im_start_token_id=min(248045, vocab_sz - 6),
            im_end_token_id=min(248046, vocab_sz - 1),
            think_start_token_id=max(0, vocab_sz - 7),
            think_end_token_id=max(0, vocab_sz - 6),
            mode_none_token_id=max(0, vocab_sz - 5),
            mode_low_token_id=max(0, vocab_sz - 4),
            mode_high_token_id=max(0, vocab_sz - 3),
            layer_types=list(tc.get("layer_types") or []),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> OathConfig:
        with Path(path).open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        bb = raw.get("backbone", {})
        attn = bb.get("attention", {})
        delta = bb.get("deltanet", {})
        zones = raw.get("zones", {})
        mhc = raw.get("contractive_mhc", {})
        ctx = raw.get("context_512k", {})
        yarn = ctx.get("yarn", {})
        mtp = bb.get("mtp", {})
        return cls(
            source_backbone=bb.get("source_repo", "Qwen/Qwen3.5-4B"),
            pinned_revision=bb.get("pinned_revision", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
            vocab_size=bb.get("vocab_size", 248320),
            hidden_size=bb.get("hidden_size", 2560),
            intermediate_size=bb.get("intermediate_size", 9216),
            num_hidden_layers=bb.get("num_hidden_layers", 32),
            full_attention_interval=bb.get("full_attention_interval", 4),
            rms_norm_eps=float(bb.get("rms_norm_eps", 1e-6)),
            zero_centered_rms_norm=bool(bb.get("zero_centered_rms_norm", True)),
            tie_word_embeddings=bool(bb.get("tie_word_embeddings", True)),
            num_attention_heads=attn.get("num_attention_heads", 16),
            num_key_value_heads=attn.get("num_key_value_heads", 4),
            head_dim=attn.get("head_dim", 256),
            rope_theta=float(attn.get("rope_theta", 10_000_000.0)),
            partial_rotary_factor=float(attn.get("partial_rotary_factor", 0.25)),
            linear_num_key_heads=delta.get("linear_num_key_heads", 16),
            linear_num_value_heads=delta.get("linear_num_value_heads", 32),
            linear_key_head_dim=delta.get("linear_key_head_dim", 128),
            linear_value_head_dim=delta.get("linear_value_head_dim", 128),
            linear_conv_kernel_dim=delta.get("linear_conv_kernel_dim", 4),
            prelude_end=zones.get("prelude_layers", [0, 8])[1],
            core_end=zones.get("recurrent_core_layers", [8, 24])[1],
            num_streams=mhc.get("num_streams", 4),
            max_loop_steps=mhc.get("max_loop_steps", 4),
            sinkhorn_iters=mhc.get("sinkhorn_iterations", 10),
            sinkhorn_logit_cap=float(mhc.get("sinkhorn_logit_cap", 8.5)),
            beta_max=float(mhc.get("beta_max", 0.35)),
            halting_hidden_dim=mhc.get("halting_head", {}).get("hidden_dim", 256),
            halting_eps=float(mhc.get("halting_head", {}).get("energy_eps", 1e-6)),
            mtp_num_hidden_layers=mtp.get("mtp_num_hidden_layers", 1),
            num_mtp_heads=mtp.get("num_predict_tokens", 2),
            original_max_position_embeddings=ctx.get("original_max_position_embeddings", 262144),
            max_position_embeddings=ctx.get("max_position_embeddings", 524288),
            yarn_enabled=bool(yarn.get("enabled", True)),
            yarn_factor=float(yarn.get("factor", 2.0)),
            yarn_beta_fast=float(yarn.get("beta_fast", 32.0)),
            yarn_beta_slow=float(yarn.get("beta_slow", 1.0)),
            yarn_mscale=float(yarn.get("mscale", 1.07)),
        )

    @classmethod
    def tiny_fixture(
        cls,
        vocab_size: int = 512,
        hidden_size: int = 64,
        intermediate_size: int = 160,
        num_hidden_layers: int = 8,
        prelude_end: int = 2,
        core_end: int = 6,
        teacher_hidden_size: int = 96,
        yarn_enabled: bool = True,
    ) -> OathConfig:
        """Exact hybrid Qwen3.5-topology miniature clone for fast $0 CPU mathematical verification."""
        return cls(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            full_attention_interval=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            partial_rotary_factor=0.25,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            deltanet_chunk_size=8,
            prelude_end=prelude_end,
            core_end=core_end,
            num_streams=4,
            max_loop_steps=4,
            sinkhorn_iters=10,
            halting_hidden_dim=32,
            mtp_num_hidden_layers=1,
            num_mtp_heads=2,
            original_max_position_embeddings=1024,
            max_position_embeddings=4096 if yarn_enabled else 1024,
            yarn_enabled=yarn_enabled,
            yarn_factor=2.0 if yarn_enabled else 1.0,
            yarn_mscale=1.07 if yarn_enabled else 1.0,
            bos_token_id=1,
            eos_token_id=2,
            eot_token_id=2,
            pad_token_id=0,
            im_start_token_id=3,
            im_end_token_id=2,
            think_start_token_id=vocab_size - 7,
            think_end_token_id=vocab_size - 6,
            mode_none_token_id=vocab_size - 5,
            mode_low_token_id=vocab_size - 4,
            mode_high_token_id=vocab_size - 3,
            teacher_hidden_size=teacher_hidden_size,
        )
