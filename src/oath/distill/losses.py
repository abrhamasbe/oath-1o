"""Full-Depth Composite Objective for Oath 1.o (Section 3.3).

Implements:
1. Assistant-only masked Cross-Entropy L_CE.
2. Top-128 + exact tail-bucket Skew Reverse-KL:
       KL( p_theta^(128+tail) || (1 - alpha) * p_teacher^(128+tail) + alpha * p_theta^(128+tail) )
   Strictly non-negative, mode-seeking, and bounded above by ln(1 / alpha).
3. Spatial-to-Temporal Trajectory Loss:
       sum_{t=1}^T w_t * [ (1 - cos(W_t h^(t), Z_t)) + gamma * L_CKA(h^(t), Z_t) ]
   with scale- and orthogonal-invariant Linear CKA across unequal hidden widths.
4. Entropy-gated Ponder / Energy Regularizer L_ponder (penalizing extra loops when H(p_T) < 0.3).
5. Native 2-step Multi-Token Prediction (MTP) distillation loss L_MTP.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CompositeDistillLossOutput:
    """Decomposed scalar losses and diagnostics for logging & verification."""

    total_loss: torch.Tensor
    ce_loss: torch.Tensor
    skew_rkl_loss: torch.Tensor
    trajectory_loss: torch.Tensor
    cka_loss: torch.Tensor
    ponder_loss: torch.Tensor
    mtp_loss: torch.Tensor
    active_assistant_tokens: int


def masked_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    assistant_mask: torch.Tensor | None = None,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute causal next-token cross-entropy strictly over assistant-masked positions."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    valid = shift_labels != ignore_index
    if assistant_mask is not None:
        valid = valid & assistant_mask[:, 1:].bool()

    if not bool(valid.any().item()):
        return shift_logits.sum().float() * 0.0

    # Evaluate CE only on active assistant tokens (bounded memory at 64K-131K seq len)
    active_logits = shift_logits[valid].float()
    active_labels = shift_labels[valid]
    return F.cross_entropy(active_logits, active_labels, reduction="mean")


def compute_skew_reverse_kl_topk(
    student_logits: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_logprobs: torch.Tensor,
    assistant_mask: torch.Tensor,
    skew_alpha: float = 0.10,
    eps: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Top-K + exact residual-tail Skew Reverse-KL and teacher entropy per token.

    Forms a proper (K+1)-atom probability partition (top-K indices + complement tail bucket)
    so Gibbs' inequality holds strictly: KL >= 0, finite (<= ln(1/skew_alpha)), and 0 iff equal.

    Returns:
        (scalar_skew_rkl_loss, teacher_entropy_per_token [B, L])
    """
    if not (0.0 < skew_alpha < 1.0):
        raise ValueError(f"skew_alpha must be in (0, 1), got {skew_alpha}")

    # Align causal prediction positions: chunk along L to avoid [B, L, V] FP32 allocation
    seq_len = student_logits.shape[1]
    chunk_size = 1024
    log_p_topk_chunks: list[torch.Tensor] = []
    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        lp_chunk = F.log_softmax(student_logits[:, start:end, :].float(), dim=-1)
        log_p_topk_chunks.append(torch.gather(lp_chunk, dim=-1, index=teacher_topk_ids[:, start:end, :].long()))
    log_p_topk = torch.cat(log_p_topk_chunks, dim=1)  # (B, L, K)
    p_topk = log_p_topk.exp()
    p_tail = (1.0 - p_topk.sum(dim=-1, keepdim=True)).clamp(min=eps)

    q_topk = teacher_topk_logprobs.float().exp().clamp(min=eps)
    q_sum = q_topk.sum(dim=-1, keepdim=True)
    # If teacher top-K already sums >= 1 due to FP16 rounding, renormalize cleanly
    norm_scale = torch.where(q_sum > (1.0 - eps), q_sum + eps, torch.ones_like(q_sum))
    q_topk = q_topk / norm_scale
    q_tail = (1.0 - q_topk.sum(dim=-1, keepdim=True)).clamp(min=eps)

    p_part = torch.cat([p_topk, p_tail], dim=-1)  # (B, L, K+1)
    q_part = torch.cat([q_topk, q_tail], dim=-1)  # (B, L, K+1)

    p_part = p_part / p_part.sum(dim=-1, keepdim=True).clamp(min=eps)
    q_part = q_part / q_part.sum(dim=-1, keepdim=True).clamp(min=eps)

    mix_q = (1.0 - skew_alpha) * q_part + skew_alpha * p_part
    kl_per_tok = (p_part * (torch.log(p_part.clamp(min=eps)) - torch.log(mix_q.clamp(min=eps)))).sum(dim=-1)
    kl_per_tok = kl_per_tok.clamp(min=0.0)

    teacher_entropy = -(q_part * torch.log(q_part.clamp(min=eps))).sum(dim=-1)

    mask_f = assistant_mask.float()
    if float(mask_f.sum().item()) <= 0.0:
        return student_logits.float().sum() * 0.0, teacher_entropy.detach()

    loss = (kl_per_tok * mask_f).sum() / mask_f.sum().clamp(min=1.0)
    return loss, teacher_entropy.detach()


def compute_linear_cka_loss(
    student_h: torch.Tensor,
    teacher_z: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute 1 - LinearCKA(X, Y) across active assistant tokens (works for d_s != d_t).

    Uses feature-covariance identity ||Y_c^T X_c||_F^2 / (||X_c^T X_c||_F * ||Y_c^T Y_c||_F),
    which is invariant to isotropic scaling and right-multiplication by orthogonal matrices.
    """
    if student_h.ndim == 3:
        if mask is not None:
            active = mask.bool().reshape(-1)
            x = student_h.reshape(-1, student_h.shape[-1])[active].float()
            y = teacher_z.reshape(-1, teacher_z.shape[-1])[active].float()
        else:
            x = student_h.reshape(-1, student_h.shape[-1]).float()
            y = teacher_z.reshape(-1, teacher_z.shape[-1]).float()
    else:
        x = student_h.float()
        y = teacher_z.float()

    if x.shape[0] < 2:
        return student_h.float().sum() * 0.0

    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)

    # Feature-space Gram norms: O(N * d_s * d_t)
    yt_x = y.transpose(0, 1) @ x      # (d_t, d_s)
    xt_x = x.transpose(0, 1) @ x      # (d_s, d_s)
    yt_y = y.transpose(0, 1) @ y      # (d_t, d_t)

    num = yt_x.pow(2).sum()
    denom = torch.sqrt(xt_x.pow(2).sum().clamp(min=eps) * yt_y.pow(2).sum().clamp(min=eps))
    cka = (num / (denom + eps)).clamp(min=0.0, max=1.0)
    return 1.0 - cka


def select_teacher_bands_for_depth(
    teacher_bands: list[torch.Tensor],
    num_student_steps: int,
) -> list[torch.Tensor]:
    """Map student loop iterations t=1..T to teacher spatial depth bands (20%, 45%, 70%, 95%).

    T=1 -> [Z_4]
    T=2 -> [Z_2, Z_4]
    T=3 -> [Z_1, Z_2, Z_4]
    T=4 -> [Z_1, Z_2, Z_3, Z_4]
    """
    if len(teacher_bands) != 4:
        raise ValueError(f"Expected 4 teacher depth bands (Z_1..Z_4), got {len(teacher_bands)}")
    mapping = {
        1: [teacher_bands[3]],
        2: [teacher_bands[1], teacher_bands[3]],
        3: [teacher_bands[0], teacher_bands[1], teacher_bands[3]],
        4: [teacher_bands[0], teacher_bands[1], teacher_bands[2], teacher_bands[3]],
    }
    if num_student_steps not in mapping:
        raise ValueError(f"Unsupported student loop count T={num_student_steps}")
    return mapping[num_student_steps]


def compute_spatial_to_temporal_loss(
    student_step_states: list[torch.Tensor],
    bridged_step_states: list[torch.Tensor],
    teacher_bands: list[torch.Tensor],
    assistant_mask: torch.Tensor,
    cka_gamma: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute weighted Cosine + Linear-CKA alignment across student loop steps t=1..T."""
    num_steps = len(student_step_states)
    if num_steps == 0 or len(bridged_step_states) != num_steps:
        zero = assistant_mask.float().sum() * 0.0
        return zero, zero

    selected_z = select_teacher_bands_for_depth(teacher_bands, num_steps)
    mask_f = assistant_mask.float()
    if float(mask_f.sum().item()) <= 0.0:
        zero = student_step_states[0].float().sum() * 0.0
        return zero, zero

    # Emphasize later converged steps progressively while supervising intermediate reasoning trajectory
    raw_weights = [float(t + 1) for t in range(num_steps)]
    w_sum = sum(raw_weights)
    step_weights = [w / w_sum for w in raw_weights]

    total_traj = student_step_states[0].float().sum() * 0.0
    total_cka = student_step_states[0].float().sum() * 0.0

    for w_t, h_t, wh_t, z_t in zip(step_weights, student_step_states, bridged_step_states, selected_z):
        cos_sim = F.cosine_similarity(wh_t.float(), z_t.float(), dim=-1, eps=1e-6)
        cos_loss = ((1.0 - cos_sim) * mask_f).sum() / mask_f.sum().clamp(min=1.0)
        cka_t = compute_linear_cka_loss(h_t, z_t, mask=assistant_mask)
        total_cka = total_cka + (w_t * cka_t)
        total_traj = total_traj + w_t * (cos_loss + cka_gamma * cka_t)

    return total_traj, total_cka


def compute_ponder_loss(
    halting_probs: list[torch.Tensor],
    delta_energies: list[torch.Tensor],
    teacher_entropy: torch.Tensor,
    assistant_mask: torch.Tensor,
    entropy_threshold: float = 0.30,
) -> torch.Tensor:
    """Entropy-gated ponder regularizer (Section 3.3).

    - When teacher entropy H(p_T) < 0.30 (low-uncertainty boilerplate/syntax):
      encourages early halting (p_halt -> 1) and penalizes continuation probability (1 - p_halt) + energy.
    - When teacher entropy H(p_T) >= 0.30 (hard multi-branch math/code reasoning):
      penalizes premature halting on early steps t < T so the student uses full latent depth.
    """
    if len(halting_probs) <= 1:
        return (halting_probs[0].float().sum() * 0.0) if halting_probs else (teacher_entropy.sum() * 0.0)

    mask_f = assistant_mask.float()
    if float(mask_f.sum().item()) <= 0.0:
        return halting_probs[0].float().sum() * 0.0

    easy_mask = (teacher_entropy < entropy_threshold).float() * mask_f
    hard_mask = (teacher_entropy >= entropy_threshold).float() * mask_f

    ponder_accum = halting_probs[0].float().sum() * 0.0
    num_steps = len(halting_probs)
    for t_idx in range(num_steps - 1):
        p_halt = halting_probs[t_idx].float().clamp(min=1e-6, max=1.0 - 1e-6)
        d_energy = delta_energies[t_idx].float()
        # Easy token penalty: continuation (1 - p_halt) + unnecessary latent drift
        easy_term = ((1.0 - p_halt) + 0.5 * d_energy) * easy_mask
        # Hard token penalty on premature steps: discourage p_halt -> 1 before final step
        hard_term = (-torch.log(1.0 - p_halt)) * 0.25 * hard_mask
        step_cost = (easy_term + hard_term).sum() / mask_f.sum().clamp(min=1.0)
        ponder_accum = ponder_accum + step_cost

    return ponder_accum / float(num_steps - 1)


def compute_mtp_distill_loss(
    mtp_logits: list[torch.Tensor],
    labels: torch.Tensor,
    assistant_mask: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Multi-Token Prediction distillation across k=1..K future token heads (t+2, t+3)."""
    if not mtp_logits:
        return labels.float().sum() * 0.0

    accum = mtp_logits[0].float().sum() * 0.0
    valid_heads = 0
    for k_idx, logits_k in enumerate(mtp_logits):
        shift = k_idx + 2  # k_idx=0 predicts t+2; k_idx=1 predicts t+3
        if logits_k.shape[1] <= shift:
            continue
        pred = logits_k[:, :-shift, :].contiguous().float()
        tgt = labels[:, shift:].contiguous()
        valid = (tgt != ignore_index) & assistant_mask[:, shift:].bool()
        if not bool(valid.any().item()):
            continue
        safe_tgt = torch.where(valid, tgt, torch.zeros_like(tgt))
        ce = F.cross_entropy(pred.view(-1, pred.shape[-1]), safe_tgt.view(-1), reduction="none").view_as(safe_tgt)
        accum = accum + (ce * valid.float()).sum() / valid.float().sum().clamp(min=1.0)
        valid_heads += 1

    return accum / float(max(valid_heads, 1))


class OathCompositeLoss(nn.Module):
    """Full Section 3.3 Composite Loss module for Stage 1-3 training."""

    def __init__(
        self,
        lambda_ce: float = 1.0,
        lambda_rkl: float = 1.0,
        skew_alpha: float = 0.10,
        lambda_traj: float = 0.50,
        traj_cka_gamma: float = 0.25,
        lambda_halt: float = 0.05,
        ponder_entropy_gate: float = 0.30,
        lambda_mtp: float = 0.20,
    ) -> None:
        super().__init__()
        self.lambda_ce = lambda_ce
        self.lambda_rkl = lambda_rkl
        self.skew_alpha = skew_alpha
        self.lambda_traj = lambda_traj
        self.traj_cka_gamma = traj_cka_gamma
        self.lambda_halt = lambda_halt
        self.ponder_entropy_gate = ponder_entropy_gate
        self.lambda_mtp = lambda_mtp

    def forward(
        self,
        student_logits: torch.Tensor,
        labels: torch.Tensor,
        assistant_mask: torch.Tensor,
        student_step_states: list[torch.Tensor],
        bridged_step_states: list[torch.Tensor],
        halting_probs: list[torch.Tensor],
        delta_energies: list[torch.Tensor],
        mtp_logits: list[torch.Tensor] | None = None,
        teacher_topk_ids: torch.Tensor | None = None,
        teacher_topk_logprobs: torch.Tensor | None = None,
        teacher_bands: list[torch.Tensor] | None = None,
    ) -> CompositeDistillLossOutput:
        ce = masked_cross_entropy(student_logits, labels, assistant_mask=assistant_mask)

        # Prediction mask aligned with causal shift: position i predicts token i+1
        pred_mask = torch.zeros_like(assistant_mask)
        pred_mask[:, :-1] = assistant_mask[:, 1:] & (labels[:, 1:] != -100)

        if teacher_topk_ids is not None and teacher_topk_logprobs is not None:
            rkl, t_ent = compute_skew_reverse_kl_topk(
                student_logits=student_logits,
                teacher_topk_ids=teacher_topk_ids,
                teacher_topk_logprobs=teacher_topk_logprobs,
                assistant_mask=pred_mask,
                skew_alpha=self.skew_alpha,
            )
        else:
            rkl = ce * 0.0
            with torch.no_grad():
                probs = F.softmax(student_logits.float(), dim=-1)
                t_ent = -(probs * torch.log(probs.clamp(min=1e-8))).sum(dim=-1)

        if teacher_bands is not None and len(bridged_step_states) > 0:
            traj, cka = compute_spatial_to_temporal_loss(
                student_step_states=student_step_states,
                bridged_step_states=bridged_step_states,
                teacher_bands=teacher_bands,
                assistant_mask=pred_mask,
                cka_gamma=self.traj_cka_gamma,
            )
        else:
            traj = ce * 0.0
            cka = ce * 0.0

        ponder = compute_ponder_loss(
            halting_probs=halting_probs,
            delta_energies=delta_energies,
            teacher_entropy=t_ent,
            assistant_mask=pred_mask,
            entropy_threshold=self.ponder_entropy_gate,
        )

        mtp = (
            compute_mtp_distill_loss(mtp_logits, labels=labels, assistant_mask=assistant_mask)
            if mtp_logits
            else (ce * 0.0)
        )

        total = (
            self.lambda_ce * ce
            + self.lambda_rkl * rkl
            + self.lambda_traj * traj
            + self.lambda_halt * ponder
            + self.lambda_mtp * mtp
        )

        return CompositeDistillLossOutput(
            total_loss=total,
            ce_loss=ce.detach(),
            skew_rkl_loss=rkl.detach(),
            trajectory_loss=traj.detach(),
            cka_loss=cka.detach(),
            ponder_loss=ponder.detach(),
            mtp_loss=mtp.detach(),
            active_assistant_tokens=int(pred_mask.sum().item()),
        )
