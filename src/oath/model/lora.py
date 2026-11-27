"""High-Rank Backbone LoRA (r=64, alpha=128) & Differential Optimizer Groups for Oath 1.o.

Implements Section 3.2 against exact Qwen/Qwen3.5-4B parameter names:
- Full unfrozen parameters: `mhc_loop` (router, expansion, step_embeddings, w_read/write/collapse,
  alpha/beta, write_norms, halting_head) + `teacher_bridges` (`lr=6e-4`).
- High-rank LoRA (`r=64, alpha=128, dropout=0.05`) across all 32 hybrid decoder layers AND
  native `mtp` layer (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj_qkv`, `in_proj_z`,
  `in_proj_b`, `in_proj_a`, `out_proj`, `gate_proj`, `up_proj`, `down_proj`, `fc`) at `lr=1.5e-4`,
  plus unfrozen `mtp` LayerNorms so speculative drafting adapts cleanly with zero base-weight drift!
- Zero-initialized `lora_B` preserves exact Step-0 pretrained Qwen3.5-4B logits (`0.0` perturbation).
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "fc",
)


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around `nn.Linear` with exact FP32 merge support."""

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 64,
        lora_alpha: int = 128,
        lora_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}")
        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        # Cap effective rank cleanly when out_features < r (e.g. Qwen3.5 in_proj_a/b have out_features=32)
        eff_r = min(r, self.in_features, self.out_features)
        self.r = eff_r
        self.lora_alpha = lora_alpha
        self.scaling = float(lora_alpha) / float(r)
        self.dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((eff_r, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, eff_r), device=device, dtype=dtype))

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)
        self.merged = False

    def merged_weight(self) -> torch.Tensor:
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        return (self.base_layer.weight.float() + delta).to(self.base_layer.weight.dtype)

    @torch.no_grad()
    def merge_(self) -> nn.Linear:
        if not self.merged:
            self.base_layer.weight.copy_(self.merged_weight())
            self.merged = True
        return self.base_layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if self.merged:
            return base_out
        dropped = self.dropout(x)
        lora_out = F.linear(F.linear(dropped, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out.to(base_out.dtype)


def inject_backbone_lora(
    model: nn.Module,
    r: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.05,
    target_modules: Iterable[str] = DEFAULT_LORA_TARGETS,
) -> int:
    """Freeze pretrained Qwen3.5 backbone weights and inject LoRA across all 32 hybrid layers + MTP."""
    target_set = set(target_modules)
    replaced = 0

    for name, param in model.named_parameters():
        if name.startswith(("layers.", "embed_tokens.", "norm.", "lm_head.")):
            param.requires_grad_(False)
        elif name.startswith("mtp."):
            # Keep MTP norms trainable while wrapping MTP linear layers in LoRA
            param.requires_grad_("norm" in name)
        else:
            param.requires_grad_(True)

    roots_to_wrap: list[nn.Module] = []
    if hasattr(model, "layers"):
        roots_to_wrap.extend(list(model.layers))  # type: ignore[attr-defined]
    if hasattr(model, "mtp") and isinstance(model.mtp, nn.Module):  # type: ignore[attr-defined]
        roots_to_wrap.append(model.mtp)  # type: ignore[attr-defined]

    for root in roots_to_wrap:
        for _parent_name, parent_mod in list(root.named_modules()):
            for child_name, child_mod in list(parent_mod.named_children()):
                if isinstance(child_mod, nn.Linear) and child_name in target_set:
                    setattr(
                        parent_mod,
                        child_name,
                        LoRALinear(
                            base_layer=child_mod,
                            r=r,
                            lora_alpha=lora_alpha,
                            lora_dropout=lora_dropout,
                        ),
                    )
                    replaced += 1
    return replaced


@torch.no_grad()
def merge_lora_weights_(model: nn.Module) -> int:
    """Merge all `LoRALinear` adapters in-place back into plain `nn.Linear` modules."""
    merged_count = 0
    for parent_mod in list(model.modules()):
        for child_name, child_mod in list(parent_mod.named_children()):
            if isinstance(child_mod, LoRALinear):
                plain_linear = child_mod.merge_()
                setattr(parent_mod, child_name, plain_linear)
                merged_count += 1
    return merged_count


def build_oath_param_groups(
    model: nn.Module,
    lr_lora: float = 1.5e-4,
    lr_mhc: float = 6.0e-4,
    weight_decay: float = 0.01,
) -> list[dict[str, object]]:
    """Construct Section 3.2 separate-LR parameter groups (LoRA vs mHC/Halting/Bridges/MTP)."""
    lora_decay: list[nn.Parameter] = []
    mhc_decay: list[nn.Parameter] = []
    mhc_no_decay: list[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_lora = "lora_A" in name or "lora_B" in name
        no_wd = param.ndim < 2 or "norm" in name or "bias" in name or "logits" in name or "gain" in name
        if is_lora:
            lora_decay.append(param)
        elif no_wd:
            mhc_no_decay.append(param)
        else:
            mhc_decay.append(param)

    groups: list[dict[str, object]] = []
    if lora_decay:
        groups.append({"params": lora_decay, "lr": lr_lora, "weight_decay": weight_decay, "group_name": "backbone_lora"})
    if mhc_decay:
        groups.append({"params": mhc_decay, "lr": lr_mhc, "weight_decay": weight_decay, "group_name": "mhc_and_bridges"})
    if mhc_no_decay:
        groups.append({"params": mhc_no_decay, "lr": lr_mhc, "weight_decay": 0.0, "group_name": "mhc_scalars_and_norms"})
    return groups
