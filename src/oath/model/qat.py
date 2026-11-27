"""Stage 3 Group-128 INT4 Quantization-Aware Training (QAT) with Straight-Through Estimator.

Simulates 4-bit block quantization (`Q4_K_M` / `Q4_0` group-128 scale physics) on backbone and
merged Contractive mHC projections during the final 10-15% training steps (`lr = 2e-5`) so
deployment on the 4 GB Intel Arc A530M preserves mathematical and syntactic precision.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from oath.model.lora import LoRALinear


class _GroupInt4STE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        weight: torch.Tensor,
        group_size: int,
        qmin: int,
        qmax: int,
    ) -> torch.Tensor:
        orig_shape = weight.shape
        orig_dtype = weight.dtype
        wf = weight.float().reshape(-1, orig_shape[-1])
        rows, cols = wf.shape

        pad = (group_size - (cols % group_size)) % group_size
        if pad > 0:
            wf_padded = F.pad(wf, (0, pad), value=0.0)
        else:
            wf_padded = wf

        grouped = wf_padded.view(rows, -1, group_size)
        amax = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = amax / float(qmax)

        scaled = grouped / scale
        clipped_mask = (scaled >= float(qmin)) & (scaled <= float(qmax))
        quant = torch.clamp(torch.round(scaled), float(qmin), float(qmax))
        dequant = (quant * scale).reshape(rows, cols + pad)[:, :cols]

        ctx.save_for_backward(clipped_mask.reshape(rows, cols + pad)[:, :cols])
        ctx.orig_shape = orig_shape  # type: ignore[attr-defined]
        return dequant.reshape(orig_shape).to(orig_dtype)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None]:
        (clipped_mask,) = ctx.saved_tensors
        orig_shape = ctx.orig_shape  # type: ignore[attr-defined]
        grad_flat = grad_output.reshape(-1, orig_shape[-1])
        grad_w = torch.where(clipped_mask, grad_flat, torch.zeros_like(grad_flat))
        return grad_w.reshape(orig_shape), None, None, None


def fake_quant_group_int4(
    weight: torch.Tensor,
    group_size: int = 128,
    bits: int = 4,
) -> torch.Tensor:
    """Apply group-wise symmetric INT4 fake quantization with straight-through gradients."""
    if bits != 4:
        raise ValueError(f"Expected 4-bit QAT, got bits={bits}")
    qmax = (1 << (bits - 1)) - 1   # +7
    qmin = -(1 << (bits - 1))      # -8
    return _GroupInt4STE.apply(weight, group_size, qmin, qmax)


class QATLinearWrapper(nn.Module):
    """Wraps either `nn.Linear` or `LoRALinear` with dynamic group-128 INT4 fake-quantized weights."""

    def __init__(self, module: nn.Linear | LoRALinear, group_size: int = 128) -> None:
        super().__init__()
        self.module = module
        self.group_size = group_size
        self.qat_active = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.qat_active:
            return self.module(x)

        if isinstance(self.module, LoRALinear):
            eff_w = self.module.merged_weight()
            bias = self.module.base_layer.bias
        else:
            eff_w = self.module.weight
            bias = self.module.bias

        qw = fake_quant_group_int4(eff_w, group_size=self.group_size)
        return F.linear(x, qw.to(x.dtype), bias)


def enable_stage3_qat(
    model: nn.Module,
    group_size: int = 128,
    skip_names: tuple[str, ...] = ("lm_head", "teacher_bridges", "halting_head"),
) -> int:
    """Enable Stage 3 group-128 INT4 QAT across decoder layers and Contractive mHC stream projections."""
    if group_size <= 0:
        raise ValueError("QAT group size must be positive")

    def wrap_children(parent: nn.Module) -> int:
        wrapped = 0
        for name, child in list(parent.named_children()):
            if name in skip_names or isinstance(child, QATLinearWrapper):
                continue
            if isinstance(child, (nn.Linear, LoRALinear)):
                setattr(parent, name, QATLinearWrapper(child, group_size=group_size))
                wrapped += 1
            else:
                wrapped += wrap_children(child)
        return wrapped

    return wrap_children(model)


def disable_stage3_qat(model: nn.Module) -> int:
    """Unwrap `QATLinearWrapper` modules cleanly prior to Stage 4 BF16 merge & GGUF export."""
    unwrapped = 0
    for parent_mod in list(model.modules()):
        for child_name, child_mod in list(parent_mod.named_children()):
            if isinstance(child_mod, QATLinearWrapper):
                setattr(parent_mod, child_name, child_mod.module)
                unwrapped += 1
    return unwrapped
