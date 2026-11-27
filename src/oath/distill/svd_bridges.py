"""Stage 0 SVD / Orthogonal Procrustes Initialization for Teacher Alignment Bridges W_1..W_4.

Solves the rectangular Orthogonal Procrustes problem across 256 calibration prompts:
    min_{W_b = sigma_b * Q_b, Q_b^T Q_b = I_{d_s}} || H_b W_b^T - Z_b ||_F^2
where student hidden width d_s = 2560 and teacher hidden width d_t in {3072, 4096}.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ProcrustesInitStats:
    """Calibration metrics before and after closed-form SVD Procrustes bridge initialization."""

    bridge_index: int
    num_tokens: int
    cosine_before: float
    cosine_after: float
    singular_energy_ratio: float
    optimal_scale: float


@torch.no_grad()
def solve_rectangular_procrustes(
    student_acts: torch.Tensor,
    teacher_acts: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, float]:
    """Compute semi-orthogonal Procrustes map W in R^{d_t x d_s} aligning student_acts -> teacher_acts.

    Args:
        student_acts: (N, d_s) calibration representations from student loop step b.
        teacher_acts: (N, d_t) calibration representations from teacher depth band b.

    Returns:
        (W_weight [d_t, d_s], singular_energy_ratio)
    """
    x = F.normalize(student_acts.float(), p=2.0, dim=-1, eps=eps)
    y = F.normalize(teacher_acts.float(), p=2.0, dim=-1, eps=eps)

    # Cross-covariance C = Y^T X in R^{d_t x d_s}
    cov = y.transpose(0, 1) @ x
    u, svals, vh = torch.linalg.svd(cov, full_matrices=False)
    q_ortho = u @ vh  # (d_t, d_s): semi-orthogonal (Q^T Q = I when d_t >= d_s)

    # Optimal isotropic gain matching teacher magnitude prior to cosine/MSE objectives
    raw_x_norm2 = student_acts.float().pow(2).sum().clamp(min=eps)
    raw_cross = (teacher_acts.float() * (student_acts.float() @ q_ortho.transpose(0, 1))).sum()
    scale = float((raw_cross / raw_x_norm2).clamp(min=0.05, max=20.0).item())

    fro_norm = float(cov.norm(p="fro").item()) + eps
    energy_ratio = float(svals.sum().item() / (fro_norm * (min(cov.shape) ** 0.5)))
    return q_ortho * scale, energy_ratio


@torch.no_grad()
def initialize_bridges_procrustes(
    bridges: nn.ModuleList,
    student_step_batches: list[torch.Tensor],
    teacher_band_batches: list[torch.Tensor],
    masks: torch.Tensor | None = None,
) -> list[ProcrustesInitStats]:
    """Initialize all 4 teacher alignment bridges W_1..W_4 in-place via SVD Procrustes.

    Args:
        bridges: `model.teacher_bridges` containing 4 `nn.Linear(d_s, d_t, bias=False)` layers.
        student_step_batches: List of 4 tensors, each `(N_total, d_s)` or `(B, L, d_s)` for steps t=1..4.
        teacher_band_batches: List of 4 tensors, each `(N_total, d_t)` or `(B, L, d_t)` for bands Z_1..Z_4.
        masks: Optional boolean/0-1 mask selecting valid tokens.
    """
    if len(bridges) != 4 or len(student_step_batches) != 4 or len(teacher_band_batches) != 4:
        raise ValueError("Expected exactly 4 bridges, 4 student step batches, and 4 teacher band batches.")

    stats: list[ProcrustesInitStats] = []
    flat_mask = masks.bool().reshape(-1) if masks is not None else None

    for b_idx in range(4):
        bridge = bridges[b_idx]
        assert isinstance(bridge, nn.Linear)
        s_raw = student_step_batches[b_idx].reshape(-1, bridge.in_features)
        t_raw = teacher_band_batches[b_idx].reshape(-1, bridge.out_features)
        if flat_mask is not None:
            s_raw = s_raw[flat_mask]
            t_raw = t_raw[flat_mask]

        before_proj = bridge(s_raw.to(bridge.weight.dtype)).float()
        cos_before = float(F.cosine_similarity(before_proj, t_raw.float(), dim=-1).mean().item())

        w_opt, energy_ratio = solve_rectangular_procrustes(s_raw, t_raw)
        bridge.weight.copy_(w_opt.to(device=bridge.weight.device, dtype=bridge.weight.dtype))

        after_proj = bridge(s_raw.to(bridge.weight.dtype)).float()
        cos_after = float(F.cosine_similarity(after_proj, t_raw.float(), dim=-1).mean().item())
        scale_est = float(w_opt.norm(p="fro").item() / (min(w_opt.shape) ** 0.5))

        stats.append(
            ProcrustesInitStats(
                bridge_index=b_idx,
                num_tokens=int(s_raw.shape[0]),
                cosine_before=round(cos_before, 6),
                cosine_after=round(cos_after, 6),
                singular_energy_ratio=round(energy_ratio, 6),
                optimal_scale=round(scale_est, 6),
            )
        )
    return stats
