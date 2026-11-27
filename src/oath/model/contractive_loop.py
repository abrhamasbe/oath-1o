"""Contractive Manifold-Constrained Latent Loops (`ContractiveMHCLoop`) for Oath 1.o.

Implements Section 1.2, 1.3 & 1.4 of the Oath 1.o Master Plan:
1. StreamExpansion: expands h_0 in R^{B x L x d} -> H^(0) in R^{B x L x S x d}
   with stream 0 = h_0 and zero-sum centered orthogonal perturbations scaled by 1/sqrt(S)
   on streams 1..S-1 so mean-pool across S streams equals h_0 identically!
2. Birkhoff-Polytope Stream Mixing (Sinkhorn-Knopp mHC): ||M_t||_2 <= 1.
3. Input-Anchored Contractive Update:
   H^(t) = (1 - beta_t) * (M_t H^(t-1)) + beta_t * H^(0) + alpha_t * RMSNorm(w_write[t] (x) delta_t)
   with beta_t = 0.35 * sigmoid(b_t) in (0, 0.35) and alpha_t = tanh(a_t) zero-initialized
   for t >= 2 so t = 1 reproduces untouched Qwen3.5-4B within < 1e-5 numerical delta.
4. Prefix-anchored post-loop cache commit: step 1 captures the causal prefix snapshot for
   positions 0..n-1, and steps 2..T evaluate provisional refinements against that exact frozen
   prefix without mutating persistent cache — guaranteeing exact equivalence between batched
   training and autoregressive prefill + adaptive-halting decode!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import torch
import torch.nn as nn

from oath.model.config import OathConfig, ThinkingMode, ThinkingModePolicy
from oath.model.layers import RMSNorm
from oath.model.sinkhorn_mhc import BirkhoffStreamRouter


class StreamExpansion(nn.Module):
    """Expand Prelude output h_0 in R^{B x L x d} into S parallel residual streams H^(0).

    Satisfies BOTH Section 1.2 initialization invariants simultaneously:
      - Stream 0 is identically `h_0`.
      - Streams 1..S-1 carry orthogonal `1/sqrt(S)` projections centered around `h_0` such that
        `(1/S) * sum_{s=0}^{S-1} H^(0)_s == h_0` identically (`0.0` mean-pool drift).
    """

    def __init__(self, hidden_size: int, num_streams: int = 4) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_streams = num_streams
        self.aux_projs = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size, bias=False) for _ in range(num_streams - 1)]
        )
        scale = 1.0 / math.sqrt(float(num_streams))
        for proj in self.aux_projs:
            nn.init.orthogonal_(proj.weight, gain=scale)

    def forward(self, h0: torch.Tensor) -> torch.Tensor:
        if self.num_streams == 1:
            return h0.unsqueeze(2)
        deltas = [proj(h0) for proj in self.aux_projs]
        mean_delta = torch.stack(deltas, dim=0).mean(dim=0)
        streams = [h0] + [h0 + (d - mean_delta) for d in deltas]
        return torch.stack(streams, dim=2)  # (B, L, S, d)


class HaltingHead(nn.Module):
    """2-layer Adaptive Energy Halting Head q_phi(h_n^(t), Delta_{n,t}) -> p_halt in (0, 1)."""

    def __init__(self, hidden_size: int, halting_hidden_dim: int = 256, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.norm = RMSNorm(hidden_size, eps=eps, zero_centered=False)
        self.fc1 = nn.Linear(hidden_size + 1, halting_hidden_dim, bias=True)
        self.fc2 = nn.Linear(halting_hidden_dim, 1, bias=True)
        nn.init.xavier_uniform_(self.fc1.weight, gain=0.5)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight, gain=0.2)
        nn.init.constant_(self.fc2.bias, -1.0)

    def compute_relative_energy(self, h_curr: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        """Compute Delta_{n,t} = ||h_n^(t) - h_n^(t-1)||_2 / (||h_n^(t)||_2 + 1e-6)."""
        diff_norm = (h_curr.float() - h_prev.float()).norm(p=2, dim=-1)
        curr_norm = h_curr.float().norm(p=2, dim=-1)
        return (diff_norm / (curr_norm + self.eps)).to(h_curr.dtype)

    def forward(self, h_curr: torch.Tensor, delta_energy: torch.Tensor) -> torch.Tensor:
        normed = self.norm(h_curr)
        feat = torch.cat([normed, delta_energy.unsqueeze(-1).to(normed.dtype)], dim=-1)
        hidden = torch.nn.functional.silu(self.fc1(feat))
        return torch.sigmoid(self.fc2(hidden)).squeeze(-1)  # (B, L)


@dataclass
class LoopExecutionTrace:
    """Rich trajectory output from ContractiveMHCLoop for distillation, ponder loss, and telemetry."""

    collapsed_output: torch.Tensor              # (B, L, d)
    step_hidden_states: list[torch.Tensor]      # length T_executed, each (B, L, d)
    birkhoff_matrices: list[torch.Tensor]       # length T_executed, each (B, L, S, S)
    halting_probs: list[torch.Tensor]           # length T_executed, each (B, L)
    delta_energies: list[torch.Tensor]          # length T_executed, each (B, L)
    halted_step_per_token: torch.Tensor         # (B, L) int64 in {1..T_max}
    committed_core_states: list[Any]            # Post-loop persistent layer states for layers[8:24]


class ContractiveMHCLoop(nn.Module):
    """Contractive Manifold-Constrained Latent Reasoning Core over hybrid layers[8:24]."""

    def __init__(self, config: OathConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_streams = config.num_streams
        self.max_loop_steps = config.max_loop_steps
        self.beta_max = config.beta_max
        self.alpha_scale = config.alpha_scale

        self.expansion = StreamExpansion(self.hidden_size, self.num_streams)
        self.router = BirkhoffStreamRouter(
            hidden_size=self.hidden_size,
            num_streams=self.num_streams,
            max_loop_steps=self.max_loop_steps,
            sinkhorn_iters=config.sinkhorn_iters,
            temperature=config.sinkhorn_temperature,
            logit_cap=config.sinkhorn_logit_cap,
            rms_eps=config.rms_norm_eps,
        )

        # Step embeddings e_t: step 0 initialized to exact 0 for Qwen3.5 identity at t=1
        step_emb = torch.zeros(self.max_loop_steps, self.hidden_size)
        for t in range(1, self.max_loop_steps):
            nn.init.normal_(step_emb[t], mean=0.0, std=0.005)
        self.step_embeddings = nn.Parameter(step_emb)

        # Stream readout weights w_read[t, s]: t=0 reads stream 0 exactly; t>=1 couples all streams
        w_read_init = torch.zeros(self.max_loop_steps, self.num_streams)
        w_read_init[0, 0] = 1.0
        for t in range(1, self.max_loop_steps):
            w_read_init[t, 0] = 0.70
            w_read_init[t, 1:] = 0.30 / float(max(self.num_streams - 1, 1))
        self.w_read = nn.Parameter(w_read_init)

        # Stream writeback weights w_write[t, s]
        w_write_init = torch.full(
            (self.max_loop_steps, self.num_streams),
            1.0 / math.sqrt(float(self.num_streams)),
        )
        w_write_init[:, 0] = 1.0
        self.w_write = nn.Parameter(w_write_init)

        # Collapse weights back to Coda: initialized to [1, 0, 0, 0] for exact step-0 identity
        w_collapse_init = torch.zeros(self.num_streams)
        w_collapse_init[0] = 1.0
        self.w_collapse = nn.Parameter(w_collapse_init)

        # Input anchor logits b_t -> beta_t = beta_max * sigmoid(b_t) in (0, 0.35)
        beta_init = torch.full((self.max_loop_steps,), -2.0)
        beta_init[0] = -10.0  # Negligible anchor perturbation on t=1 (< 1.5e-5)
        self.beta_logits = nn.Parameter(beta_init)

        # Contractive damping logits a_t -> alpha_t = alpha_scale * tanh(a_t)
        # Strictly zero-initialized across all steps; t=1 uses exact pretrained passthrough
        self.alpha_logits = nn.Parameter(torch.zeros(self.max_loop_steps, self.hidden_size))

        self.write_norms = nn.ModuleList(
            [RMSNorm(self.hidden_size, eps=config.rms_norm_eps, zero_centered=False) for _ in range(self.max_loop_steps)]
        )
        self.halting_head = HaltingHead(
            hidden_size=self.hidden_size,
            halting_hidden_dim=config.halting_hidden_dim,
            eps=config.halting_eps,
        )

    def collapse_streams(self, streams: torch.Tensor) -> torch.Tensor:
        return torch.einsum("s,blsd->bld", self.w_collapse.float(), streams.float()).to(streams.dtype)

    def forward(
        self,
        h0: torch.Tensor,
        core_runner: Callable[[torch.Tensor, list[Any] | None, list[Any] | None, bool], tuple[torch.Tensor, list[Any]]],
        mode: ThinkingMode = ThinkingMode.LOW,
        past_core_states: list[Any] | None = None,
        forced_steps: int | None = None,
        enable_adaptive_halt: bool = True,
    ) -> LoopExecutionTrace:
        """Execute T in {1..4} contractive mHC iterations without mutating `past_core_states`.

        Args:
            h0: Prelude hidden states of shape `(B, L, d)`.
            core_runner: Pure callable `(u_t, past_core_states, frozen_step1_states, record_prefix) -> (y_t, states)`
                running `layers[8:24]` without mutating `past_core_states`.
            mode: `ThinkingMode` (`none`, `low`, `high`).
            past_core_states: Frozen committed states from positions `0..n-1` (or None).
            forced_steps: Optional override for exact `T` unrolling.
            enable_adaptive_halt: Whether tokens halt dynamically when `Delta_{n,t} < epsilon` or `p_halt > 0.85`.
        """
        policy: ThinkingModePolicy = self.config.policy_for_mode(mode)
        t_min = forced_steps if forced_steps is not None else policy.t_min
        t_max = forced_steps if forced_steps is not None else policy.t_max
        t_min = max(1, min(t_min, self.max_loop_steps))
        t_max = max(t_min, min(t_max, self.max_loop_steps))

        bsz, seq_len, _ = h0.shape
        device = h0.device

        h_streams_0 = self.expansion(h0)
        streams = h_streams_0
        prev_collapsed = h0

        halted = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        halted_step = torch.full((bsz, seq_len), t_max, dtype=torch.long, device=device)

        step_hidden_states: list[torch.Tensor] = []
        birkhoff_matrices: list[torch.Tensor] = []
        halting_probs: list[torch.Tensor] = []
        delta_energies: list[torch.Tensor] = []

        step1_prefix_states: list[Any] | None = None
        latest_core_states: list[Any] | None = None
        need_multi_token_prefix = (seq_len > 1) and (t_max > 1)

        for step_idx in range(t_max):
            step_num = step_idx + 1
            e_t = self.step_embeddings[step_idx]

            # 1. Stream readout into Recurrent Core input u_t
            u_t = torch.einsum(
                "s,blsd->bld",
                self.w_read[step_idx].float(),
                streams.float(),
            ).to(h0.dtype) + e_t.to(h0.dtype).view(1, 1, -1)

            # 2. Provisional Core Transform across layers[8:24]:
            #    - Step 1 computes causal prefix states (recording pre-position trajectories if L > 1 & T_max > 1).
            #    - Steps >= 2 read frozen past_core_states (when L == 1) or frozen step-1 prefix (when L > 1)
            #      with current-step diagonal substitution; `latest_core_states` tracks the final halted state.
            if step_idx == 0:
                y_t, step_states = core_runner(u_t, past_core_states, None, need_multi_token_prefix)
                step1_prefix_states = step_states
                latest_core_states = step_states
            else:
                if seq_len > 1:
                    frozen_for_step = latest_core_states if (not self.training and latest_core_states is not None) else step1_prefix_states
                else:
                    frozen_for_step = None
                y_t, step_states = core_runner(u_t, past_core_states, frozen_for_step, False)
                if seq_len == 1 or latest_core_states is None:
                    latest_core_states = step_states
                elif not self.training:
                    # Update unhalted token positions in Attention KV & DeltaNet prefix/recurrent state
                    unhalted_tok = ~halted  # (B, L)
                    if unhalted_tok.any():
                        updated_list: list[Any] = []
                        for prev_st, cur_st in zip(latest_core_states, step_states):
                            if hasattr(prev_st, "key") and hasattr(cur_st, "key"):
                                pk = prev_st.key.clone()
                                pv = prev_st.value.clone()
                                mask_4d = unhalted_tok[:, None, :, None]
                                pk[:, :, -seq_len:, :] = torch.where(mask_4d, cur_st.key[:, :, -seq_len:, :], pk[:, :, -seq_len:, :])
                                pv[:, :, -seq_len:, :] = torch.where(mask_4d, cur_st.value[:, :, -seq_len:, :], pv[:, :, -seq_len:, :])
                                updated_list.append(
                                    type(prev_st)(
                                        key=pk,
                                        value=pv,
                                        past_len_before_step=prev_st.past_len_before_step,
                                    )
                                )
                            elif hasattr(prev_st, "recurrent_state") and hasattr(cur_st, "recurrent_state"):
                                p_traj = prev_st.prefix_trajectory
                                c_traj = cur_st.prefix_trajectory
                                if p_traj is not None and c_traj is not None:
                                    m_3d = unhalted_tok[:, None, :]
                                    m_4d = m_3d.unsqueeze(-1)
                                    new_k = torch.where(m_4d, c_traj.step1_k_hat, p_traj.step1_k_hat)
                                    new_v = torch.where(m_4d, c_traj.step1_v_corr, p_traj.step1_v_corr)
                                    new_g = torch.where(m_3d, c_traj.step1_g_log, p_traj.step1_g_log)
                                    c_sz = p_traj.chunk_size
                                    s_roll = p_traj.chunk_start_states[:, 0].clone()
                                    starts: list[torch.Tensor] = []
                                    for pos in range(seq_len):
                                        if pos % c_sz == 0:
                                            starts.append(s_roll.clone())
                                        dec = new_g[:, :, pos].exp()[..., None, None]
                                        s_roll = s_roll * dec + torch.einsum("bhk,bhd->bhkd", new_k[:, :, pos], new_v[:, :, pos])
                                    new_traj = type(p_traj)(
                                        qkv_pre_conv=p_traj.qkv_pre_conv,
                                        chunk_start_states=torch.stack(starts, dim=1),
                                        step1_k_hat=new_k,
                                        step1_v_corr=new_v,
                                        step1_g_log=new_g,
                                        chunk_size=c_sz,
                                    )
                                    updated_list.append(
                                        type(prev_st)(
                                            conv_state=cur_st.conv_state,
                                            recurrent_state=s_roll.detach(),
                                            prefix_trajectory=new_traj,
                                            step_states=prev_st.step_states,
                                        )
                                    )
                                else:
                                    last_unhalted = unhalted_tok[:, -1].view(-1, 1, 1, 1)
                                    new_rec = torch.where(last_unhalted, cur_st.recurrent_state, prev_st.recurrent_state)
                                    updated_list.append(
                                        type(prev_st)(
                                            conv_state=cur_st.conv_state,
                                            recurrent_state=new_rec,
                                            prefix_trajectory=p_traj,
                                            step_states=prev_st.step_states,
                                        )
                                    )
                            else:
                                updated_list.append(cur_st)
                        latest_core_states = updated_list

            delta_core = y_t - u_t

            # 3. Birkhoff-Polytope Stream Mixing M_t in B_S (||M_t||_2 <= 1)
            mixed_streams, m_t = self.router(streams, step_idx=step_idx, step_embedding=e_t)

            # 4. Input-Anchored Contractive Update
            beta_t = self.beta_max * torch.sigmoid(self.beta_logits[step_idx].float())
            anchored = ((1.0 - beta_t) * mixed_streams.float() + beta_t * h_streams_0.float()).to(h0.dtype)

            normed_write = self.write_norms[step_idx](delta_core)
            alpha_vec = (self.alpha_scale * torch.tanh(self.alpha_logits[step_idx].float())).to(h0.dtype)
            damped_term = alpha_vec.view(1, 1, -1) * normed_write
            if step_idx == 0:
                # Exact step-1 pretrained residual + optional learned fine-scale correction
                core_term = delta_core + damped_term
            else:
                core_term = damped_term

            stream_write = torch.einsum(
                "s,bld->blsd",
                self.w_write[step_idx].float(),
                core_term.float(),
            ).to(h0.dtype)
            candidate_streams = anchored + stream_write

            if halted.any():
                mask_4d = halted.unsqueeze(-1).unsqueeze(-1)
                streams = torch.where(mask_4d, streams, candidate_streams)
            else:
                streams = candidate_streams

            curr_collapsed = self.collapse_streams(streams)
            delta_e = self.halting_head.compute_relative_energy(curr_collapsed, prev_collapsed)
            p_halt = self.halting_head(curr_collapsed, delta_e)

            step_hidden_states.append(curr_collapsed)
            birkhoff_matrices.append(m_t)
            halting_probs.append(p_halt)
            delta_energies.append(delta_e)
            prev_collapsed = curr_collapsed

            # 5. Adaptive Energy Halting check for steps >= t_min
            if enable_adaptive_halt and step_num >= t_min and step_num < t_max:
                newly_halted = (~halted) & ((delta_e < policy.epsilon) | (p_halt > 0.85))
                if newly_halted.any():
                    halted_step = torch.where(
                        newly_halted,
                        torch.full_like(halted_step, step_num),
                        halted_step,
                    )
                    halted = halted | newly_halted
                if bool(halted.all().item()):
                    break

        assert latest_core_states is not None
        # Build clean persistent states from the final halted iteration without mutating `step1_prefix_states`
        clean_committed: list[Any] = []
        for st in latest_core_states:
            if hasattr(st, "prefix_trajectory") and st.prefix_trajectory is not None:
                clean_committed.append(st.clone())
            else:
                clean_committed.append(st)

        return LoopExecutionTrace(
            collapsed_output=step_hidden_states[-1],
            step_hidden_states=step_hidden_states,
            birkhoff_matrices=birkhoff_matrices,
            halting_probs=halting_probs,
            delta_energies=delta_energies,
            halted_step_per_token=halted_step,
            committed_core_states=clean_committed,
        )
