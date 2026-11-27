"""Model submodule for Oath 1.o (Octanon Labs)."""

from oath.model.config import MemoryBudget512K, OathConfig, ThinkingMode, ThinkingModePolicy
from oath.model.contractive_loop import ContractiveMHCLoop, HaltingHead, StreamExpansion
from oath.model.layers import (
    GatedAttentionLayer,
    GatedDeltaNetLayer,
    MultiTokenPredictionHead,
    OathDecoderLayer,
    Qwen35MultiTokenPredictor,
    RMSNorm,
    RMSNormGated,
    YaRNRotaryEmbedding,
    chunk_gated_delta_rule,
    recurrent_gated_delta_rule,
)
from oath.model.lora import LoRALinear, build_oath_param_groups, inject_backbone_lora, merge_lora_weights_
from oath.model.oath_for_causal_lm import OathBackboneBaseline, OathForCausalLM, OathHybridCache, OathModelOutput
from oath.model.qat import QATLinearWrapper, disable_stage3_qat, enable_stage3_qat, fake_quant_group_int4
from oath.model.sinkhorn_mhc import (
    BirkhoffStreamRouter,
    sinkhorn_birkhoff_logspace,
    verify_birkhoff_properties,
)
from oath.model.surgery import (
    SurgeryReport,
    pull_and_strip_qwen35_from_hub,
    strip_qwen35_vision_state_dict,
    strip_safetensors_directory,
)

__all__ = [
    "OathConfig",
    "ThinkingMode",
    "ThinkingModePolicy",
    "MemoryBudget512K",
    "RMSNorm",
    "RMSNormGated",
    "YaRNRotaryEmbedding",
    "chunk_gated_delta_rule",
    "recurrent_gated_delta_rule",
    "GatedDeltaNetLayer",
    "GatedAttentionLayer",
    "OathDecoderLayer",
    "Qwen35MultiTokenPredictor",
    "MultiTokenPredictionHead",
    "sinkhorn_birkhoff_logspace",
    "verify_birkhoff_properties",
    "BirkhoffStreamRouter",
    "StreamExpansion",
    "HaltingHead",
    "ContractiveMHCLoop",
    "OathHybridCache",
    "OathModelOutput",
    "OathBackboneBaseline",
    "OathForCausalLM",
    "LoRALinear",
    "inject_backbone_lora",
    "merge_lora_weights_",
    "build_oath_param_groups",
    "fake_quant_group_int4",
    "QATLinearWrapper",
    "enable_stage3_qat",
    "disable_stage3_qat",
    "SurgeryReport",
    "strip_qwen35_vision_state_dict",
    "strip_safetensors_directory",
    "pull_and_strip_qwen35_from_hub",
]
