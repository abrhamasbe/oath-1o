"""Main 8x AMD MI355X ROCm/RCCL Asymmetric Distillation & QAT Trainer (`trainer_rocm.py`).

Implements the COMPLETE, ZERO-STUB 3.5-hour ($84.00) National Compute execution schedule (Section 3.1-3.4):
- Asymmetric 8-GPU Topology:
  - Rank 0 (`teacher_gpus[0]`): Loads frozen `Qwen/Qwen3.5-122B-A10B` across GPUs `0..1` (or `397B-FP8`
    across GPUs `0..3`) and serves depth-band + top-128 logprob extraction RPCs over RCCL!
  - Auxiliary teacher GPUs (`teacher_gpus[1:]`): Park cleanly with zero duplicate model allocation!
  - Student DDP Subgroup (`student_gpus`, e.g. GPUs `2..7`): Loads real `Qwen/Qwen3.5-4B` weights via
    `OathForCausalLM.from_qwen35_pretrained`, wraps in 6-way `DistributedDataParallel`, and executes:
      * Stage 0 (`0:00 - 0:20`): 256-prompt SVD/Procrustes bridge init (synced across DDP) + 8-example
        overfit gate (hard 15-min abort) + step throughput profiler!
      * Stage 1 (`0:20 - 1:50`): Length-bucketed (`2K -> 8K -> 32K + 5% YaRN 64K-128K`) full-depth
        Spatial-to-Temporal Trajectory + Skew-RKL + Ponder + MTP distillation + periodic checkpoints!
      * Stage 2 (`1:50 - 2:50`): Live `OnPolicyRolloutEngine` rollouts + CPU verifier pool + 1-step
        repairs scored online against the live 100B+ teacher!
      * Stage 3 (`2:50 - 3:10`): Group-128 INT4 Straight-Through QAT polish at `lr = 2e-5`!
      * Stage 4 (`3:10 - 3:25`): Sealed `dev` checkpoint selection, LoRA merge, `.oath` & GGUF v3 export,
        `MODEL_CARD.md`, and `SHA256SUMS`!
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any

from safetensors.torch import load_file, save_file
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from oath.distill.losses import CompositeDistillLossOutput, OathCompositeLoss
from oath.distill.on_policy_rollout import OnPolicyRolloutEngine, RolloutTaskSpec
from oath.distill.svd_bridges import ProcrustesInitStats, initialize_bridges_procrustes
from oath.distill.teacher_server import (
    DistributedTeacherClient,
    DistributedTeacherServer,
    TeacherClientProtocol,
    TeacherDepthExtractor,
    compute_depth_band_indices,
    park_auxiliary_teacher_rank,
)
from oath.model.config import OathConfig, ThinkingMode
from oath.model.lora import build_oath_param_groups, inject_backbone_lora
from oath.model.oath_for_causal_lm import OathForCausalLM
from oath.model.qat import disable_stage3_qat, enable_stage3_qat
from oath.model.surgery import pull_and_strip_qwen35_from_hub


class Stage0SmokeAbortError(RuntimeError):
    """Raised if Stage 0 ROCm forward+backward+overfit smoke fails or exceeds 15-minute deadline."""


@dataclass
class MI355XBudgetGuard:
    """Independent wall-clock and USD burn-rate ledger for National Compute 8xMI355X leases."""

    hourly_rate_usd: float = 24.0
    max_minutes: float = 210.0  # 3.5 hours = $84.00
    smoke_deadline_minutes: float = 15.0
    start_monotonic: float = 0.0

    def start(self) -> None:
        self.start_monotonic = time.monotonic()

    def elapsed_minutes(self) -> float:
        if self.start_monotonic <= 0.0:
            return 0.0
        return (time.monotonic() - self.start_monotonic) / 60.0

    def accrued_cost_usd(self) -> float:
        return (self.elapsed_minutes() / 60.0) * self.hourly_rate_usd

    def remaining_minutes(self) -> float:
        return max(0.0, self.max_minutes - self.elapsed_minutes())

    def assert_smoke_within_deadline(self) -> None:
        elapsed = self.elapsed_minutes()
        if elapsed > self.smoke_deadline_minutes:
            raise Stage0SmokeAbortError(
                f"ABORT AT MINUTE {elapsed:.2f} (> {self.smoke_deadline_minutes}m limit). "
                f"Accrued ${self.accrued_cost_usd():.2f}. Release MI355X node in Marshall immediately!"
            )

    def should_stop_for_budget(self, reserve_export_minutes: float = 20.0) -> bool:
        return self.remaining_minutes() <= reserve_export_minutes


@dataclass
class DistillBatch:
    """Tokenized training batch with assistant loss mask, padding mask, and explicit thinking mode."""

    input_ids: torch.Tensor                        # (B, L)
    labels: torch.Tensor                           # (B, L) with -100 on prompt/padding
    assistant_mask: torch.Tensor                   # (B, L) bool/0-1
    thinking_mode: ThinkingMode
    attention_mask: torch.Tensor | None = None     # (B, L) bool/0-1 (1 = valid token, 0 = pad)


class OathROCmTrainer:
    """End-to-end Stage 0 -> Stage 4 distillation trainer for Oath 1.o (single-GPU or multi-GPU DDP)."""

    def __init__(
        self,
        student: OathForCausalLM,
        teacher: TeacherClientProtocol | None,
        checkpoint_dir: str | Path,
        lr_lora: float = 1.5e-4,
        lr_mhc: float = 6.0e-4,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        warmup_ratio: float = 0.03,
        max_grad_norm: float = 1.0,
        lora_rank: int = 64,
        lora_alpha: int = 128,
        lora_dropout: float = 0.05,
        lora_targets: tuple[str, ...] | list[str] | None = None,
        inject_lora: bool = True,
        criterion: OathCompositeLoss | None = None,
        budget: MI355XBudgetGuard | None = None,
        student_process_group: Any | None = None,
        ddp_device_id: int | None = None,
        is_student_leader: bool = True,
        sync_script_path: str | Path | None = None,
        offnode_mirror: str | None = None,
    ) -> None:
        self.raw_student = student
        self.teacher = teacher
        self.checkpoint_dir = Path(checkpoint_dir)
        if is_student_leader:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.warmup_ratio = warmup_ratio
        self.max_grad_norm = max_grad_norm
        self.student_pg = student_process_group
        self.ddp_device_id = ddp_device_id
        self.is_student_leader = is_student_leader
        self.sync_script_path = Path(sync_script_path) if sync_script_path is not None else None
        self.offnode_mirror = offnode_mirror if offnode_mirror is not None else os.environ.get("OATH_OFFNODE_MIRROR")

        if inject_lora:
            if lora_targets is not None:
                inject_backbone_lora(
                    self.raw_student,
                    r=lora_rank,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    target_modules=lora_targets,
                )
            else:
                inject_backbone_lora(
                    self.raw_student,
                    r=lora_rank,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                )

        self.student_exec: nn.Module
        if self.student_pg is not None and dist.is_initialized() and dist.get_world_size(self.student_pg) > 1:
            dev_ids = [ddp_device_id] if ddp_device_id is not None else None
            # `find_unused_parameters=True` is mandatory because T=1/T=2 steps only activate a subset
            # of W_1..W_4 teacher bridges and step-indexed mHC parameters!
            self.student_exec = DDP(
                self.raw_student,
                device_ids=dev_ids,
                process_group=self.student_pg,
                find_unused_parameters=True,
            )
        else:
            self.student_exec = self.raw_student

        self.param_groups = build_oath_param_groups(
            self.raw_student,
            lr_lora=lr_lora,
            lr_mhc=lr_mhc,
            weight_decay=weight_decay,
        )
        self.optimizer = torch.optim.AdamW(
            self.param_groups,
            betas=betas,
            eps=eps,
        )
        self.criterion = criterion if criterion is not None else OathCompositeLoss()
        self.budget = budget if budget is not None else MI355XBudgetGuard()
        if self.budget.start_monotonic <= 0.0:
            self.budget.start()
        self.global_step = 0
        self._base_lrs = [float(pg["lr"]) for pg in self.optimizer.param_groups]

    @property
    def student(self) -> OathForCausalLM:
        return self.raw_student

    def _rewrap_ddp_if_needed(self) -> None:
        if self.student_pg is not None and dist.is_initialized() and dist.get_world_size(self.student_pg) > 1:
            dev_ids = [self.ddp_device_id] if self.ddp_device_id is not None else None
            self.student_exec = DDP(
                self.raw_student,
                device_ids=dev_ids,
                process_group=self.student_pg,
                find_unused_parameters=True,
            )
        else:
            self.student_exec = self.raw_student

    def sync_should_stop(self, local_should_stop: bool) -> bool:
        """Broadcast `student_leader`'s stop decision across `student_pg` so zero DDP/RPC clock skew occurs."""
        if self.student_pg is None or not dist.is_initialized() or dist.get_world_size(self.student_pg) <= 1:
            return local_should_stop
        dev = next(self.raw_student.parameters()).device
        flag = torch.tensor([1 if local_should_stop else 0], dtype=torch.long, device=dev)
        leader_global_rank = dist.get_process_group_ranks(self.student_pg)[0]
        dist.broadcast(flag, src=leader_global_rank, group=self.student_pg)
        return int(flag.item()) == 1

    def sync_assert_smoke_within_deadline(self) -> None:
        """Synchronize Stage-0 15-minute deadline check across `student_pg` to prevent DDP rank skew."""
        local_expired = self.budget.elapsed_minutes() > self.budget.smoke_deadline_minutes
        if self.sync_should_stop(local_expired):
            elapsed = self.budget.elapsed_minutes()
            raise Stage0SmokeAbortError(
                f"ABORT AT MINUTE {elapsed:.2f} (> {self.budget.smoke_deadline_minutes}m limit). "
                f"Accrued ${self.budget.accrued_cost_usd():.2f}. Release MI355X node in Marshall immediately!"
            )

    def _snapshot_trainable_params(self) -> dict[str, torch.Tensor]:
        return {
            name: param.detach().cpu().clone()
            for name, param in self.raw_student.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def _restore_trainable_params_and_optimizer(self, snapshot: dict[str, torch.Tensor]) -> None:
        for name, param in self.raw_student.named_parameters():
            if name in snapshot:
                param.copy_(snapshot[name].to(device=param.device, dtype=param.dtype))
        self.optimizer.zero_grad(set_to_none=True)
        self.optimizer.state.clear()

    def run_stage0_throughput_profiler(
        self,
        profile_batches: list[DistillBatch],
        profile_steps: int = 30,
        remaining_stage1_minutes: float = 90.0,
        restore_weights_after_profile: bool = True,
    ) -> dict[str, float]:
        """Stage 0 30-step throughput profiler computing exact Stage 1 step budget without polluting weights."""
        if not profile_batches or profile_steps <= 0:
            return {"steps_per_sec": 1.0, "tokens_per_sec": 0.0, "estimated_stage1_steps": 100.0}
        saved_step = self.global_step
        clean_snap = self._snapshot_trainable_params() if restore_weights_after_profile else {}
        total_toks = 0
        t0 = time.monotonic()
        try:
            for p_idx in range(profile_steps):
                self.sync_assert_smoke_within_deadline()
                b = profile_batches[p_idx % len(profile_batches)]
                self.train_step(b, total_steps=max(profile_steps, 100))
                total_toks += int(b.input_ids.numel())
        finally:
            self.global_step = saved_step
            if restore_weights_after_profile and clean_snap:
                self._restore_trainable_params_and_optimizer(clean_snap)
        elapsed = max(1e-6, time.monotonic() - t0)
        steps_s = float(profile_steps) / elapsed
        toks_s = float(total_toks) / elapsed
        est_steps = max(len(profile_batches), int(round(max(1.0, remaining_stage1_minutes * 60.0) * steps_s)))
        if self.student_pg is not None and dist.is_initialized() and dist.get_world_size(self.student_pg) > 1:
            dev = next(self.raw_student.parameters()).device
            est_t = torch.tensor([est_steps], dtype=torch.long, device=dev)
            leader_global = dist.get_process_group_ranks(self.student_pg)[0]
            dist.broadcast(est_t, src=leader_global, group=self.student_pg)
            est_steps = int(est_t.item())
        return {
            "profiled_steps": float(profile_steps),
            "steps_per_sec": round(steps_s, 4),
            "tokens_per_sec": round(toks_s, 2),
            "estimated_stage1_steps": float(est_steps),
        }

    def _update_cosine_lr(self, step: int, total_steps: int) -> None:
        warmup_steps = max(1, int(round(total_steps * self.warmup_ratio)))
        if step < warmup_steps:
            mult = float(step + 1) / float(warmup_steps)
        else:
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            progress = min(max(progress, 0.0), 1.0)
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        for pg, base_lr in zip(self.optimizer.param_groups, self._base_lrs):
            pg["lr"] = base_lr * mult

    def run_stage0_overfit_sanity(
        self,
        eight_example_batch: DistillBatch,
        steps: int = 25,
        required_loss_drop_ratio: float = 0.65,
        restore_weights_after_check: bool = True,
    ) -> tuple[float, float]:
        """Stage 0 Gate: Prove forward + backward + loss drops sharply on 8 examples within 15m,
        then restore clean post-SVD zero-identity weights so Stage 1 starts uncorrupted.
        """
        self.student_exec.train()
        device = next(self.raw_student.parameters()).device
        dtype = next(self.raw_student.parameters()).dtype
        clean_snap = self._snapshot_trainable_params() if restore_weights_after_check else {}

        input_ids = eight_example_batch.input_ids.to(device)
        labels = eight_example_batch.labels.to(device)
        mask = eight_example_batch.assistant_mask.to(device)
        attn_m = (
            eight_example_batch.attention_mask.to(device)
            if eight_example_batch.attention_mask is not None
            else None
        )

        teacher_pkt = None
        if self.teacher is not None:
            teacher_pkt = self.teacher.extract(input_ids, attention_mask=attn_m).to(device=device, dtype=dtype)

        initial_loss: float | None = None
        final_loss: float = float("inf")

        try:
            for _ in range(steps):
                self.sync_assert_smoke_within_deadline()
                self.optimizer.zero_grad(set_to_none=True)

                out = self.student_exec(
                    input_ids=input_ids,
                    attention_mask=attn_m,
                    thinking_mode=eight_example_batch.thinking_mode,
                    forced_loop_steps=2,
                    enable_adaptive_halt=False,
                    mtp_target_ids=input_ids,
                    compute_mtp=True,
                    compute_bridges=(teacher_pkt is not None),
                )
                loss_out = self.criterion(
                    student_logits=out.logits,
                    labels=labels,
                    assistant_mask=mask,
                    student_step_states=out.loop_trace.step_hidden_states,
                    bridged_step_states=out.bridged_trajectories,
                    halting_probs=out.loop_trace.halting_probs,
                    delta_energies=out.loop_trace.delta_energies,
                    mtp_logits=out.mtp_logits,
                    teacher_topk_ids=teacher_pkt.topk_ids if teacher_pkt is not None else None,
                    teacher_topk_logprobs=teacher_pkt.topk_logprobs if teacher_pkt is not None else None,
                    teacher_bands=teacher_pkt.depth_bands if teacher_pkt is not None else None,
                )
                if not torch.isfinite(loss_out.total_loss):
                    raise Stage0SmokeAbortError("Non-finite loss encountered in Stage 0 smoke test!")

                loss_out.total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.raw_student.parameters(), self.max_grad_norm)
                self.optimizer.step()

                cur_val = float(loss_out.total_loss.detach().item())
                if initial_loss is None:
                    initial_loss = cur_val
                final_loss = cur_val
        finally:
            if restore_weights_after_check and clean_snap:
                self._restore_trainable_params_and_optimizer(clean_snap)

        assert initial_loss is not None
        if final_loss > initial_loss * required_loss_drop_ratio:
            raise Stage0SmokeAbortError(
                f"8-example overfit failed to converge sufficiently: {initial_loss:.4f} -> {final_loss:.4f}"
            )
        return initial_loss, final_loss

    @torch.no_grad()
    def run_stage0_svd_bridge_calibration(
        self,
        calibration_batches: list[DistillBatch],
    ) -> list[ProcrustesInitStats]:
        """Collect 4-step student states & 4-band teacher states across calibration prompts and solve SVD."""
        if self.teacher is None or len(self.raw_student.teacher_bridges) != 4 or not calibration_batches:
            return []

        self.raw_student.eval()
        device = next(self.raw_student.parameters()).device
        dtype = next(self.raw_student.parameters()).dtype

        student_accum: list[list[torch.Tensor]] = [[], [], [], []]
        teacher_accum: list[list[torch.Tensor]] = [[], [], [], []]

        for batch in calibration_batches:
            ids = batch.input_ids.to(device)
            attn_m = batch.attention_mask.to(device) if batch.attention_mask is not None else None
            pred_mask = torch.zeros_like(batch.assistant_mask, dtype=torch.bool)
            pred_mask[:, :-1] = batch.assistant_mask[:, 1:].bool()
            mask = pred_mask.to(device).reshape(-1)

            out = self.raw_student(
                input_ids=ids,
                attention_mask=attn_m,
                thinking_mode=ThinkingMode.HIGH,
                forced_loop_steps=4,
                enable_adaptive_halt=False,
                compute_bridges=False,
            )
            t_pkt = self.teacher.extract(ids, attention_mask=attn_m).to(device=device, dtype=dtype)
            for b_idx in range(4):
                s_flat = out.loop_trace.step_hidden_states[b_idx].reshape(-1, self.raw_student.config.hidden_size)
                t_flat = t_pkt.depth_bands[b_idx].reshape(-1, self.raw_student.config.teacher_hidden_size)
                if bool(mask.any().item()):
                    student_accum[b_idx].append(s_flat[mask].cpu())
                    teacher_accum[b_idx].append(t_flat[mask].cpu())
                else:
                    student_accum[b_idx].append(s_flat.cpu())
                    teacher_accum[b_idx].append(t_flat.cpu())

        s_cat = [torch.cat(chunks, dim=0) for chunks in student_accum]
        t_cat = [torch.cat(chunks, dim=0) for chunks in teacher_accum]
        stats = initialize_bridges_procrustes(self.raw_student.teacher_bridges, s_cat, t_cat)

        # Broadcast Student Leader's SVD-initialized bridge weights across all student DDP replicas
        if self.student_pg is not None and dist.is_initialized() and dist.get_world_size(self.student_pg) > 1:
            leader_global_rank = dist.get_process_group_ranks(self.student_pg)[0]
            for bridge in self.raw_student.teacher_bridges:
                dist.broadcast(bridge.weight.data, src=leader_global_rank, group=self.student_pg)

        return stats

    def train_step(
        self,
        batch: DistillBatch,
        total_steps: int,
        forced_steps: int | None = None,
    ) -> CompositeDistillLossOutput:
        """Single full-depth distillation step across `none`, `low`, or `high` mode."""
        self.student_exec.train()
        device = next(self.raw_student.parameters()).device
        dtype = next(self.raw_student.parameters()).dtype

        self._update_cosine_lr(self.global_step, total_steps=total_steps)
        self.optimizer.zero_grad(set_to_none=True)

        ids = batch.input_ids.to(device)
        labels = batch.labels.to(device)
        mask = batch.assistant_mask.to(device)
        attn_m = batch.attention_mask.to(device) if batch.attention_mask is not None else None

        t_pkt = None
        if self.teacher is not None:
            t_pkt = self.teacher.extract(ids, attention_mask=attn_m).to(device=device, dtype=dtype)

        policy = self.raw_student.config.policy_for_mode(batch.thinking_mode)
        steps_to_run = forced_steps if forced_steps is not None else policy.t_max

        out = self.student_exec(
            input_ids=ids,
            attention_mask=attn_m,
            thinking_mode=batch.thinking_mode,
            forced_loop_steps=steps_to_run,
            enable_adaptive_halt=False,
            mtp_target_ids=ids,
            compute_mtp=True,
            compute_bridges=(t_pkt is not None and len(self.raw_student.teacher_bridges) > 0),
        )
        loss_out = self.criterion(
            student_logits=out.logits,
            labels=labels,
            assistant_mask=mask,
            student_step_states=out.loop_trace.step_hidden_states,
            bridged_step_states=out.bridged_trajectories,
            halting_probs=out.loop_trace.halting_probs,
            delta_energies=out.loop_trace.delta_energies,
            mtp_logits=out.mtp_logits,
            teacher_topk_ids=t_pkt.topk_ids if t_pkt is not None else None,
            teacher_topk_logprobs=t_pkt.topk_logprobs if t_pkt is not None else None,
            teacher_bands=t_pkt.depth_bands if t_pkt is not None else None,
        )
        loss_out.total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.raw_student.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self.global_step += 1
        return loss_out

    def run_stage2_on_policy_verified_distill(
        self,
        rollout_tasks: list[RolloutTaskSpec],
        encode_fn: Any,
        decode_fn: Any,
        cpu_workers: int = 32,
        max_rollout_tokens: int = 512,
        stage2_deadline_minutes: float | None = None,
    ) -> dict[str, float]:
        """Stage 2 (Window 1:50 - 2:50): Student rollouts + CPU verifier + 1-step repairs + live Teacher RKL."""
        if rollout_tasks:
            engine = OnPolicyRolloutEngine(
                student_model=self.raw_student,
                encode_fn=encode_fn,
                decode_fn=decode_fn,
                max_cpu_workers=cpu_workers,
                max_rollout_tokens=max_rollout_tokens,
            )
            accepted_all, stats = engine.collect_verified_batch(rollout_tasks, temperature=0.6)
            engine.close()
        else:
            accepted_all = []
            stats = {"accepted_trajectories": 0.0, "distilled_steps": 0.0}

        # Pool 100% of verified trajectories across all student DDP ranks and group by `thinking_mode`
        # so zero verified wins/repairs are dropped AND every DDP step runs identical loop count `T`!
        device = next(self.raw_student.parameters()).device
        if self.student_pg is not None and dist.is_initialized() and dist.get_world_size(self.student_pg) > 1:
            n_rep = dist.get_world_size(self.student_pg)
            pg_ranks = dist.get_process_group_ranks(self.student_pg)
            my_sub_rank = pg_ranks.index(dist.get_rank())
            serial_local = [
                (
                    r.task_id,
                    r.trajectory_kind,
                    r.full_sequence_ids.detach().cpu(),
                    r.assistant_mask.detach().cpu(),
                    r.thinking_mode.value,
                    r.verifier_diagnostic,
                )
                for r in accepted_all
            ]
            gathered_nested: list[list[tuple[str, str, torch.Tensor, torch.Tensor, str, str]]] = [
                [] for _ in range(n_rep)
            ]
            dist.all_gather_object(gathered_nested, serial_local, group=self.student_pg)
            by_mode: dict[str, list[tuple[str, str, torch.Tensor, torch.Tensor, str, str]]] = {}
            for rank_list in gathered_nested:
                for item in rank_list:
                    by_mode.setdefault(item[4], []).append(item)

            padded_global: list[tuple[str, str, torch.Tensor, torch.Tensor, str, str]] = []
            for mode_key in sorted(by_mode.keys()):
                grp = by_mode[mode_key]
                rem = len(grp) % n_rep
                if rem != 0:
                    for pad_i in range(n_rep - rem):
                        grp.append(grp[pad_i % len(grp)])
                padded_global.extend(grp)

            from oath.distill.on_policy_rollout import RolloutVerificationRecord

            local_records = [
                RolloutVerificationRecord(
                    task_id=it[0],
                    trajectory_kind=it[1],
                    full_sequence_ids=it[2].to(device),
                    assistant_mask=it[3].to(device),
                    thinking_mode=ThinkingMode.from_str(it[4]),
                    verifier_diagnostic=it[5],
                )
                for it in padded_global[my_sub_rank::n_rep]
            ]
        else:
            local_records = list(accepted_all)

        distilled_steps = 0
        total_rec = max(len(local_records), 1)
        for rec in local_records:
            time_exceeded = (
                stage2_deadline_minutes is not None and self.budget.elapsed_minutes() >= stage2_deadline_minutes
            ) or self.budget.should_stop_for_budget(reserve_export_minutes=35.0)
            if self.sync_should_stop(time_exceeded):
                break
            seq_ids = rec.full_sequence_ids
            a_mask = rec.assistant_mask
            labels = torch.where(a_mask, seq_ids, torch.full_like(seq_ids, -100))
            batch = DistillBatch(
                input_ids=seq_ids,
                labels=labels,
                assistant_mask=a_mask,
                thinking_mode=rec.thinking_mode,
                attention_mask=torch.ones_like(a_mask, dtype=torch.bool),
            )
            self.train_step(batch, total_steps=total_rec)
            distilled_steps += 1

        stats["distilled_steps"] = float(distilled_steps)
        return stats

    def run_stage3_qat_polish(
        self,
        batches: list[DistillBatch],
        qat_lr: float = 2.0e-5,
        group_size: int = 128,
        target_steps: int | None = None,
        stage3_deadline_minutes: float | None = None,
    ) -> list[float]:
        """Stage 3 (Window 2:50 - 3:10): Group-128 INT4 QAT straight-through polish."""
        if not batches:
            return []
        enable_stage3_qat(self.raw_student, group_size=group_size)
        self._rewrap_ddp_if_needed()

        for pg in self.optimizer.param_groups:
            pg["lr"] = qat_lr
        self._base_lrs = [qat_lr for _ in self.optimizer.param_groups]
        step_before = self.global_step
        self.global_step = 0

        losses: list[float] = []
        planned_total = max(1, target_steps if target_steps is not None else len(batches))
        try:
            for q_idx in range(planned_total):
                local_stop = self.budget.should_stop_for_budget(reserve_export_minutes=15.0) or (
                    stage3_deadline_minutes is not None and self.budget.elapsed_minutes() >= stage3_deadline_minutes
                )
                if self.sync_should_stop(local_stop):
                    break
                batch = batches[q_idx % len(batches)]
                out_loss = self.train_step(batch, total_steps=planned_total)
                losses.append(float(out_loss.total_loss.item()))
        finally:
            disable_stage3_qat(self.raw_student)
            self._rewrap_ddp_if_needed()
            self.global_step = step_before + len(losses)
        return losses

    @torch.no_grad()
    def evaluate_dev_loss(self, dev_batches: list[DistillBatch]) -> float:
        """Evaluate checkpoint strictly on sealed `dev` split (never `test`)."""
        self.raw_student.eval()
        device = next(self.raw_student.parameters()).device
        total_ce = 0.0
        count = 0
        for batch in dev_batches:
            ids = batch.input_ids.to(device)
            labels = batch.labels.to(device)
            mask = batch.assistant_mask.to(device)
            attn_m = batch.attention_mask.to(device) if batch.attention_mask is not None else None
            out = self.raw_student(
                input_ids=ids,
                attention_mask=attn_m,
                thinking_mode=batch.thinking_mode,
                enable_adaptive_halt=True,
                compute_mtp=False,
                compute_bridges=False,
            )
            loss_out = self.criterion(
                student_logits=out.logits,
                labels=labels,
                assistant_mask=mask,
                student_step_states=out.loop_trace.step_hidden_states,
                bridged_step_states=[],
                halting_probs=out.loop_trace.halting_probs,
                delta_energies=out.loop_trace.delta_energies,
            )
            total_ce += float(loss_out.ce_loss.item())
            count += 1
        return total_ce / max(count, 1)

    def save_checkpoint(self, tag: str, metrics: dict[str, Any] | None = None) -> Path:
        ckpt_path = self.checkpoint_dir / f"ckpt_{tag}_step{self.global_step:06d}"
        if not self.is_student_leader:
            return ckpt_path
        ckpt_path.mkdir(parents=True, exist_ok=True)

        tied = self.raw_student.lm_head.weight is self.raw_student.embed_tokens.weight
        tensors = {
            name: value.detach().cpu().contiguous()
            for name, value in self.raw_student.state_dict().items()
            if not (tied and name == "lm_head.weight")
        }
        target = ckpt_path / "model_state.safetensors"
        pending = ckpt_path / "model_state.safetensors.tmp"
        save_file(tensors, str(pending))
        pending.replace(target)

        meta = {
            "step": self.global_step,
            "elapsed_minutes": round(self.budget.elapsed_minutes(), 2),
            "accrued_cost_usd": round(self.budget.accrued_cost_usd(), 2),
            "metrics": metrics or {},
        }
        (ckpt_path / "trainer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        if self.sync_script_path is not None and self.sync_script_path.exists() and self.offnode_mirror:
            destination = f"{self.offnode_mirror.rstrip('/')}/checkpoints/{ckpt_path.name}/"
            sync_cmd = ["timeout", "--kill-after=15s", "600s", "bash", str(self.sync_script_path), str(ckpt_path), destination]
            with (self.checkpoint_dir / f"{ckpt_path.name}.sync.log").open("ab") as log:
                subprocess.Popen(sync_cmd, stdout=log, stderr=subprocess.STDOUT)
        return ckpt_path

    def load_checkpoint(self, checkpoint_dir: Path) -> None:
        state = load_file(str(checkpoint_dir / "model_state.safetensors"), device="cpu")
        if self.raw_student.lm_head.weight is self.raw_student.embed_tokens.weight and "lm_head.weight" not in state:
            state["lm_head.weight"] = state["embed_tokens.weight"]
        self.raw_student.load_state_dict(state, strict=True)


def run_local_cpu_smoke_pipeline(output_dir: str | Path = "artifacts/smoke_pipeline") -> dict[str, Any]:
    """Execute a complete $0 CPU Stage 0 -> Stage 1 -> Stage 2 -> Stage 3 QAT -> Stage 4 Export verification."""
    from oath.data.build_custom_verified import build_verified_counterfactual_corpus
    from oath.data.dedup_and_pack import deduplicate_and_pack_parquet
    from oath.distill.dataset import OathTokenizer, build_curriculum_batches, load_parquet_split_samples
    from oath.export.checksums import generate_model_card, write_sha256_manifest
    from oath.export.merge_and_quantize import export_oath_gguf_bundle

    torch.manual_seed(20261126)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # 0. Build real verified Parquet shards (`train` + `dev` + `test`) and verify loader reads `train`/`dev`
    shards_dir = out_root / "shards"
    records = build_verified_counterfactual_corpus(num_variants_per_family=4)
    deduplicate_and_pack_parquet(records, output_dir=shards_dir, train_ratio=0.65, dev_ratio=0.20)

    student_cfg = OathConfig.tiny_fixture()
    teacher_cfg = OathConfig.tiny_fixture(hidden_size=96, intermediate_size=192, teacher_hidden_size=96)
    tokenizer = OathTokenizer.from_pretrained_or_fallback(student_cfg, allow_byte_fallback_for_tests=True)

    train_samples = load_parquet_split_samples(shards_dir, "train", tokenizer, max_seq_len=256)
    dev_samples = load_parquet_split_samples(shards_dir, "dev", tokenizer, max_seq_len=256)
    train_batches = build_curriculum_batches(train_samples, pad_token_id=student_cfg.pad_token_id, batch_size=2)
    dev_batches = build_curriculum_batches(dev_samples, pad_token_id=student_cfg.pad_token_id, batch_size=2)

    student = OathForCausalLM(student_cfg, include_teacher_bridges=True)
    synthetic_teacher_lm = OathForCausalLM(teacher_cfg, include_teacher_bridges=False).eval()
    teacher_extractor = TeacherDepthExtractor(
        teacher_model=synthetic_teacher_lm,
        num_hidden_layers=teacher_cfg.num_hidden_layers,
        hidden_size=teacher_cfg.hidden_size,
        top_k=32,
        output_dtype=torch.float32,
    )

    trainer = OathROCmTrainer(
        student=student,
        teacher=teacher_extractor,
        checkpoint_dir=out_root / "checkpoints",
        lr_lora=2.5e-3,
        lr_mhc=4.0e-3,
        lora_rank=8,
        lora_alpha=16,
        lora_dropout=0.0,
    )

    # Stage 0: SVD Procrustes bridge initialization + 8-example overfit gate + throughput profiler
    svd_stats = trainer.run_stage0_svd_bridge_calibration(train_batches[:2])
    overfit_batch = train_batches[0]
    loss_init, loss_final = trainer.run_stage0_overfit_sanity(
        overfit_batch, steps=20, required_loss_drop_ratio=0.70
    )
    prof_stats = trainer.run_stage0_throughput_profiler(train_batches[:2], profile_steps=4, remaining_stage1_minutes=1.0)

    # Stage 1: Multi-mode (`none`, `low`, `high`) trajectory distillation over Parquet curriculum batches
    stage1_losses: list[float] = []
    for b_item in train_batches[:4]:
        res = trainer.train_step(b_item, total_steps=max(len(train_batches), 4))
        stage1_losses.append(float(res.total_loss.item()))
    ckpt_s1 = trainer.save_checkpoint("stage1", metrics={"stage1_last_loss": stage1_losses[-1]})

    # Stage 2: On-Policy Rollout + Verifier + Teacher Scoring
    rollout_spec = RolloutTaskSpec(
        task_id="smoke_rollout_0",
        domain="math_physics",
        prompt_text="Provide x + x",
        prompt_ids=train_batches[0].input_ids[0, :8],
        thinking_mode=ThinkingMode.LOW,
        verifier_payload={"kind": "generic"},
    )
    stage2_stats = trainer.run_stage2_on_policy_verified_distill(
        [rollout_spec],
        encode_fn=tokenizer.encode,
        decode_fn=tokenizer.decode,
        cpu_workers=2,
        max_rollout_tokens=16,
    )

    # Stage 3: Group-128 INT4 QAT polish
    qat_losses = trainer.run_stage3_qat_polish(train_batches[:2], qat_lr=5.0e-4, group_size=32)
    ckpt_s3 = trainer.save_checkpoint("stage3_qat", metrics={"qat_last_loss": qat_losses[-1]})

    # Stage 4: Sealed `dev` evaluation across saved checkpoints -> reload best -> merge LoRA -> export
    best_dev_ce = float("inf")
    best_ckpt = ckpt_s3
    for cand_ckpt in (ckpt_s1, ckpt_s3):
        trainer.load_checkpoint(cand_ckpt)
        cand_ce = trainer.evaluate_dev_loss(dev_batches or train_batches[:1])
        if cand_ce <= best_dev_ce:
            best_dev_ce = cand_ce
            best_ckpt = cand_ckpt

    trainer.load_checkpoint(best_ckpt)

    export_dir = out_root / "export"
    exp_summary = export_oath_gguf_bundle(student, export_dir, quant_mode="q4_0")
    generate_model_card(
        export_dir / "MODEL_CARD.md",
        eval_metrics={
            "stage0_loss_init": loss_init,
            "stage0_loss_final": loss_final,
            "dev_ce_loss": best_dev_ce,
        },
    )
    write_sha256_manifest(export_dir)
    teacher_extractor.close()

    return {
        "stage0_svd_cosines_after": [s.cosine_after for s in svd_stats],
        "stage0_overfit_loss_init": round(loss_init, 4),
        "stage0_overfit_loss_final": round(loss_final, 4),
        "stage0_profiler": prof_stats,
        "stage1_mode_losses": [round(v, 4) for v in stage1_losses],
        "stage2_rollout_stats": stage2_stats,
        "stage3_qat_losses": [round(v, 4) for v in qat_losses],
        "stage4_selected_checkpoint": best_ckpt.name,
        "stage4_dev_ce": round(best_dev_ce, 4),
        "oath_artifact": str(exp_summary.oath_file),
        "oath_size_bytes": exp_summary.oath_size_bytes,
    }


def main(argv: list[str] | None = None) -> int:
    """Full 8xMI355X ROCm/RCCL Stage 0 -> Stage 5 Production Entrypoint (`python -m oath.distill.trainer_rocm`)."""
    import argparse
    import yaml

    from oath.distill.dataset import OathTokenizer, build_curriculum_batches, load_parquet_split_samples
    from oath.export.checksums import generate_model_card, write_sha256_manifest
    from oath.export.merge_and_quantize import export_oath_gguf_bundle

    parser = argparse.ArgumentParser(description="Oath 1.o 8xMI355X ROCm/RCCL Full-Depth Distillation Trainer")
    parser.add_argument("--config", type=Path, default=Path("configs/train_mi355x_122b.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_oath_1o_mhc.yaml"))
    parser.add_argument("--shards-dir", type=Path, default=Path("shards/curated_40_40_20"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/mi355x_run"))
    parser.add_argument("--student-model", type=str, default=None, help="Override student HF repo or local path")
    parser.add_argument("--offnode-mirror", type=str, default=None, help="Verified off-node rsync destination (user@host:/absolute/path)")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--smoke-cpu", action="store_true", help="Run off-node CPU Stage 0-4 verification")
    parser.add_argument("--confirm-paid-run", action="store_true", help="Acknowledge paid compute and off-node readiness gates")
    parser.add_argument("--confirm-isolated-verifier-host", action="store_true", help="Attest external OS isolation for generated code; not provided by Oath")
    args = parser.parse_args(argv)

    if args.smoke_cpu:
        report = run_local_cpu_smoke_pipeline(args.output_dir)
        print(json.dumps(report, indent=2))
        return 0

    train_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_cfg = OathConfig.from_yaml(args.model_config)
    teacher_cfg = train_cfg["teacher"]
    cluster_cfg = train_cfg["cluster"]
    topo_cfg = train_cfg["topology"]
    opt_cfg = train_cfg["optimization"]
    obj_cfg = train_cfg["objective"]
    sched_cfg = train_cfg["schedule_windows"]
    curr_cfg = train_cfg["curriculum"]
    qat_cfg = train_cfg["qat_stage3"]

    model_cfg.teacher_hidden_size = int(teacher_cfg["hidden_size"])
    if args.student_model:
        model_cfg.source_backbone = args.student_model

    budget = MI355XBudgetGuard(
        hourly_rate_usd=float(cluster_cfg.get("hourly_node_rate_usd", 24.0)),
        max_minutes=float(cluster_cfg.get("hard_wallclock_cap_minutes", 210.0)),
        smoke_deadline_minutes=float(cluster_cfg.get("smoke_abort_deadline_minutes", 15.0)),
    )
    budget.start()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    global_rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if not args.confirm_paid_run:
        parser.error("Paid training requires --confirm-paid-run. Use --smoke-cpu for the local fixture.")
    if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        parser.error("Production requires AMD ROCm; no CPU or CUDA training fallback is allowed.")
    if world_size != 8 or torch.cuda.device_count() != 8 or not 0 <= local_rank < 8:
        parser.error("Production requires exactly eight local MI355X devices and eight torchrun ranks.")
    if not all("gfx950" in str(getattr(torch.cuda.get_device_properties(i), "gcnArchName", ""))
               for i in range(8)):
        parser.error("Every visible device must have the MI355X/CDNA 4 gfx950 architecture.")
    teacher_devices = [int(g) for g in topo_cfg["teacher_gpus"]]
    student_devices = [int(g) for g in topo_cfg["student_gpus"]]
    if sorted(teacher_devices + student_devices) != list(range(8)) or (len(teacher_devices), len(student_devices)) not in {(2, 6), (4, 4)}:
        parser.error("The teacher/student config must partition all eight GPUs as 2+6 or 4+4.")
    if not args.confirm_isolated_verifier_host:
        parser.error("Stage 2 executes generated code. Do not launch on a credential-bearing node without an external filesystem and network boundary.")
    import re
    if not args.offnode_mirror or not re.fullmatch(r"[A-Za-z0-9_.@-]+:/[^\r\n]+", args.offnode_mirror):
        parser.error("Production requires an off-node rsync destination in user@host:/absolute/path form.")
    if not 0 < budget.max_minutes <= 210 or not 0 < budget.smoke_deadline_minutes <= 15:
        parser.error("Configured deadlines exceed the 210-minute run or 15-minute stage-0 limits.")
    if global_rank == 0:
        from oath.export.checksums import verify_sha256_manifest
        ok, problems = verify_sha256_manifest(args.shards_dir, require_complete=True)
        if not ok:
            parser.error(f"Training shards are not verified: {', '.join(problems[:10])}")
    if not all(any(args.shards_dir.glob(f"{split}_*.parquet")) for split in ("train", "dev")):
        parser.error("Training requires prepacked train and sealed dev Parquet shards.")

    has_gpu = True
    backend = "nccl"
    if not dist.is_initialized():
        if has_gpu:
            torch.cuda.set_device(local_rank)
        pg_timeout = datetime.timedelta(minutes=max(240, int(budget.max_minutes + 30.0)))
        dist.init_process_group(backend=backend, timeout=pg_timeout)

    teacher_gpus: list[int] = [int(g) for g in topo_cfg["teacher_gpus"]]
    student_gpus: list[int] = [int(g) for g in topo_cfg["student_gpus"]]

    # --------------------------------------------------------------------------
    # Topology Branch A: Asymmetric Multi-Rank Cluster (e.g. world_size == 8)
    # --------------------------------------------------------------------------
    asymmetric_mode = (
        world_size > 1
        and len(set(teacher_gpus) & set(student_gpus)) == 0
        and max(teacher_gpus + student_gpus) < world_size
    )

    student_pg: Any | None = None
    if asymmetric_mode:
        # `new_group` is a collective across ALL ranks in world!
        student_pg = dist.new_group(ranks=student_gpus)
        teacher_leader = teacher_gpus[0]
        student_leader = student_gpus[0]
        aux_teacher_ranks = [r for r in teacher_gpus[1:] if r != teacher_leader]

        if global_rank == teacher_leader:
            comm_dev = torch.device(f"cuda:{local_rank}") if has_gpu else torch.device("cpu")
            wire_dt = torch.bfloat16 if has_gpu else torch.float32
            band_indices = [int(x) for x in teacher_cfg.get("depth_band_layers") or compute_depth_band_indices(int(teacher_cfg["num_hidden_layers"]))]
            extractor = TeacherDepthExtractor.load_rocm_huggingface_teacher(
                model_id=teacher_cfg["model_id"],
                revision=teacher_cfg.get("pinned_revision"),
                gpu_ids=teacher_gpus,
                top_k=int(teacher_cfg.get("top_k_logits", 128)),
                band_indices=band_indices,
            )
            server = DistributedTeacherServer(
                extractor=extractor,
                student_ranks=student_gpus,
                teacher_hidden_size=model_cfg.teacher_hidden_size,
                comm_device=comm_dev,
                wire_dtype=wire_dt,
                aux_teacher_ranks=aux_teacher_ranks,
            )
            served = server.serve_until_shutdown()
            print(json.dumps({"role": "teacher_server", "rank": global_rank, "served_batches": served}))
            dist.barrier()
            dist.destroy_process_group()
            return 0

        if global_rank in aux_teacher_ranks:
            # Dedicated HBM3e partner GPU for Rank 0's `device_map="balanced"` teacher:
            # wait cleanly on P2P signal from Rank 0 instead of timing out in an early WORLD barrier!
            comm_dev = torch.device(f"cuda:{local_rank}") if has_gpu else torch.device("cpu")
            park_auxiliary_teacher_rank(teacher_leader_rank=teacher_leader, comm_device=comm_dev)
            dist.barrier()
            dist.destroy_process_group()
            return 0

        # Otherwise `global_rank in student_gpus`:
        student_sub_rank = student_gpus.index(global_rank)
        num_student_replicas = len(student_gpus)
        is_student_leader = (global_rank == student_leader)
        device = torch.device(f"cuda:{local_rank}") if has_gpu else torch.device("cpu")
        dtype = torch.bfloat16 if has_gpu else torch.float32
        teacher_client: TeacherClientProtocol = DistributedTeacherClient(
            teacher_leader_rank=teacher_leader,
            student_leader_rank=student_leader,
            my_rank=global_rank,
            comm_device=device,
            wire_dtype=dtype,
        )
    else:
        # Single-process or symmetric layout fallback
        student_sub_rank = global_rank
        num_student_replicas = world_size
        is_student_leader = (global_rank == 0)
        device = torch.device(f"cuda:{local_rank}") if has_gpu else torch.device("cpu")
        dtype = torch.bfloat16 if has_gpu else torch.float32
        if world_size > 1:
            student_pg = dist.group.WORLD
        band_indices = [int(x) for x in teacher_cfg.get("depth_band_layers") or compute_depth_band_indices(int(teacher_cfg["num_hidden_layers"]))]
        teacher_client = TeacherDepthExtractor.load_rocm_huggingface_teacher(
            model_id=teacher_cfg["model_id"],
            revision=teacher_cfg.get("pinned_revision"),
            gpu_ids=teacher_gpus,
            top_k=int(teacher_cfg.get("top_k_logits", 128)),
            band_indices=band_indices,
        )

    # --------------------------------------------------------------------------
    # Stage 0: Leader-Synchronized Backbone Surgery + Shards + SVD + 8-Ex Overfit + 30-Step Profiler
    # --------------------------------------------------------------------------
    stripped_dir_holder: list[str] = [""]
    if is_student_leader:
        local_stripped_dir, _ = pull_and_strip_qwen35_from_hub(
            repo_id=model_cfg.source_backbone,
            revision=model_cfg.pinned_revision,
            output_dir=args.output_dir / "qwen35_stripped_student",
        )
        stripped_dir_holder[0] = str(local_stripped_dir)

    if student_pg is not None and dist.is_initialized() and dist.get_world_size(student_pg) > 1:
        leader_src = dist.get_process_group_ranks(student_pg)[0]
        dist.broadcast_object_list(stripped_dir_holder, src=leader_src, group=student_pg)

    resolved_student_dir = Path(stripped_dir_holder[0])
    student = OathForCausalLM.from_qwen35_pretrained(
        repo_or_dir=resolved_student_dir,
        revision=model_cfg.pinned_revision,
        model_config=model_cfg,
        include_teacher_bridges=True,
        teacher_hidden_size=model_cfg.teacher_hidden_size,
        enable_yarn_512k=model_cfg.yarn_enabled,
        device=device,
        dtype=dtype,
    )
    tokenizer = OathTokenizer.from_pretrained_or_fallback(
        model_cfg,
        tokenizer_path_or_repo=resolved_student_dir,
    )

    seq_buckets = tuple(int(x) for x in curr_cfg.get("stage1_seq_buckets", [2048, 8192, 32768])) + tuple(
        int(x) for x in curr_cfg.get("yarn_calibration_seq_lengths", [65536, 131072])
    )
    train_samples = load_parquet_split_samples(args.shards_dir, "train", tokenizer, max_seq_len=max(seq_buckets))
    dev_samples = load_parquet_split_samples(args.shards_dir, "dev", tokenizer, max_seq_len=32768)

    train_batches = build_curriculum_batches(
        train_samples,
        pad_token_id=model_cfg.pad_token_id,
        batch_size=args.batch_size,
        seq_buckets=seq_buckets,
        rank=student_sub_rank,
        num_replicas=num_student_replicas,
    )
    dev_batches = build_curriculum_batches(
        dev_samples,
        pad_token_id=model_cfg.pad_token_id,
        batch_size=args.batch_size,
        seq_buckets=seq_buckets,
        rank=0,
        num_replicas=1,
    )
    if not train_batches:
        raise RuntimeError(f"Zero valid training batches built from {args.shards_dir}")

    lora_cfg = opt_cfg["backbone_lora"]
    criterion = OathCompositeLoss(
        lambda_ce=float(obj_cfg.get("lambda_ce", 1.0)),
        lambda_rkl=float(obj_cfg.get("lambda_rkl", 1.0)),
        skew_alpha=float(obj_cfg.get("skew_alpha", 0.10)),
        lambda_traj=float(obj_cfg.get("lambda_traj", 0.50)),
        traj_cka_gamma=float(obj_cfg.get("traj_cka_gamma", 0.25)),
        lambda_halt=float(obj_cfg.get("lambda_halt", 0.05)),
        ponder_entropy_gate=float(obj_cfg.get("ponder_teacher_entropy_gate", 0.30)),
        lambda_mtp=float(obj_cfg.get("lambda_mtp", 0.20)),
    )

    trainer = OathROCmTrainer(
        student=student,
        teacher=teacher_client,
        checkpoint_dir=args.output_dir / "checkpoints",
        lr_lora=float(lora_cfg["lr"]),
        lr_mhc=float(opt_cfg["mhc_and_bridges"]["lr"]),
        weight_decay=float(opt_cfg.get("weight_decay", 0.01)),
        betas=(float(opt_cfg["betas"][0]), float(opt_cfg["betas"][1])),
        eps=float(opt_cfg.get("eps", 1e-8)),
        warmup_ratio=float(opt_cfg.get("warmup_ratio", 0.03)),
        max_grad_norm=float(opt_cfg.get("max_grad_norm", 1.0)),
        lora_rank=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        lora_targets=list(lora_cfg["target_modules"]),
        criterion=criterion,
        budget=budget,
        student_process_group=student_pg,
        ddp_device_id=local_rank if has_gpu else None,
        is_student_leader=is_student_leader,
        sync_script_path=Path("scripts/sync_checkpoints.sh"),
        offnode_mirror=args.offnode_mirror,
    )

    teacher_shutdown_sent = False
    try:
        n_calib = max(
            1,
            min(
                len(train_batches),
                int(opt_cfg.get("svd_procrustes_calibration_prompts", 256)) // max(args.batch_size, 1),
            ),
        )
        svd_stats = trainer.run_stage0_svd_bridge_calibration(train_batches[:n_calib])
        loss_init, loss_final = trainer.run_stage0_overfit_sanity(train_batches[0], steps=20)

        stage1_end_min = float(sched_cfg["stage1_trajectory_distill_minutes"][1])
        rem_stage1_min = max(1.0, stage1_end_min - budget.elapsed_minutes())
        prof_stats = trainer.run_stage0_throughput_profiler(
            train_batches[: min(len(train_batches), 30)],
            profile_steps=min(30, max(4, len(train_batches))),
            remaining_stage1_minutes=rem_stage1_min,
        )
        target_stage1_steps = max(len(train_batches), int(prof_stats["estimated_stage1_steps"]))

        # ----------------------------------------------------------------------
        # Stage 1: Full-Depth Spatial-to-Temporal Trajectory Distillation (Window 20..110m)
        # ----------------------------------------------------------------------
        ckpt_interval_min = float(curr_cfg.get("checkpoint_interval_minutes", 20.0))
        last_ckpt_min = budget.elapsed_minutes()
        saved_ckpts: list[Path] = []

        t_prof_start = time.monotonic()
        epoch_idx = 0
        stop_stage1 = False
        while not stop_stage1 and trainer.global_step < target_stage1_steps:
            epoch_batches = (
                train_batches
                if epoch_idx == 0
                else build_curriculum_batches(
                    train_samples,
                    pad_token_id=model_cfg.pad_token_id,
                    batch_size=args.batch_size,
                    seq_buckets=seq_buckets,
                    rank=student_sub_rank,
                    num_replicas=num_student_replicas,
                    epoch=epoch_idx,
                )
            )
            for batch in epoch_batches:
                local_stop = (
                    budget.elapsed_minutes() >= stage1_end_min
                    or budget.should_stop_for_budget(reserve_export_minutes=55.0)
                    or trainer.global_step >= target_stage1_steps
                )
                if trainer.sync_should_stop(local_stop):
                    stop_stage1 = True
                    break
                out_l = trainer.train_step(batch, total_steps=target_stage1_steps)
                if trainer.sync_should_stop((budget.elapsed_minutes() - last_ckpt_min) >= ckpt_interval_min):
                    saved_ckpts.append(
                        trainer.save_checkpoint("stage1_periodic", metrics={"loss": float(out_l.total_loss.item())})
                    )
                    last_ckpt_min = budget.elapsed_minutes()
            epoch_idx += 1

        stage1_sec = max(1e-6, time.monotonic() - t_prof_start)
        saved_ckpts.append(
            trainer.save_checkpoint("stage1_complete", metrics={"stage1_elapsed_sec": round(stage1_sec, 2)})
        )

        # ----------------------------------------------------------------------
        # Stage 2: On-Policy Rollouts + CPU Verifier Pool + Teacher Scoring (Window 110..170m)
        # ----------------------------------------------------------------------
        stage2_end_min = float(sched_cfg["stage2_on_policy_verified_minutes"][1])
        prioritized_samples = sorted(
            train_samples,
            key=lambda item: (0 if item.verifier_payload_json not in ("{}", "") else 1, item.record_id),
        )
        rollout_slice = prioritized_samples[student_sub_rank::num_student_replicas][:32]

        def _safe_parse_payload(raw_json: str) -> dict[str, Any]:
            try:
                parsed = json.loads(raw_json)
                return dict(parsed) if isinstance(parsed, dict) else {}
            except Exception:
                return {}

        rollout_specs = [
            RolloutTaskSpec(
                task_id=s.record_id,
                domain=s.domain_bucket,
                prompt_text=s.prompt_text,
                prompt_ids=torch.tensor(
                    tokenizer.encode(
                        f"<|im_start|>user\n{model_cfg.policy_for_mode(s.thinking_mode).special_token}\n"
                        f"{s.prompt_text}<|im_end|>\n<|im_start|>assistant\n"
                    ),
                    dtype=torch.long,
                ),
                thinking_mode=s.thinking_mode,
                verifier_payload=_safe_parse_payload(s.verifier_payload_json),
            )
            for s in rollout_slice
        ]
        stage2_stats = trainer.run_stage2_on_policy_verified_distill(
            rollout_specs,
            encode_fn=tokenizer.encode,
            decode_fn=tokenizer.decode,
            cpu_workers=max(4, int(topo_cfg.get("cpu_verifier_workers", 96)) // max(num_student_replicas, 1)),
            max_rollout_tokens=1024,
            stage2_deadline_minutes=stage2_end_min,
        )
        saved_ckpts.append(trainer.save_checkpoint("stage2_onpolicy", metrics=stage2_stats))

        # ----------------------------------------------------------------------
        # Stage 3: Group-128 INT4 QAT Polish (Window 170..190m)
        # ----------------------------------------------------------------------
        stage3_end_min = float(sched_cfg["stage3_qat_int4_polish_minutes"][1])
        qat_fraction = float(qat_cfg.get("fraction_of_total_steps", 0.12))
        qat_target_steps = max(1, int(round(max(trainer.global_step, len(train_batches)) * qat_fraction)))
        qat_losses = trainer.run_stage3_qat_polish(
            train_batches,
            qat_lr=float(qat_cfg.get("lr", 2.0e-5)),
            group_size=int(qat_cfg.get("group_size", 128)),
            target_steps=qat_target_steps,
            stage3_deadline_minutes=stage3_end_min,
        )
        saved_ckpts.append(
            trainer.save_checkpoint("stage3_qat", metrics={"qat_final_loss": qat_losses[-1] if qat_losses else 0.0})
        )

        if isinstance(teacher_client, DistributedTeacherClient):
            if student_pg is not None and dist.is_initialized():
                dist.barrier(group=student_pg)
            teacher_client.shutdown_server()
            teacher_shutdown_sent = True
        else:
            teacher_client.close()
    finally:
        if isinstance(teacher_client, DistributedTeacherClient) and not teacher_shutdown_sent:
            try:
                teacher_client.shutdown_server()
            except Exception:
                pass
        elif not isinstance(teacher_client, DistributedTeacherClient):
            teacher_client.close()

    # --------------------------------------------------------------------------
    # Stage 4: Sealed `dev`-Split Checkpoint Selection, LoRA Merge & `.oath` Export
    # --------------------------------------------------------------------------
    if is_student_leader:
        best_dev_ce = float("inf")
        best_ckpt = None
        if not dev_batches:
            raise RuntimeError("Refusing checkpoint selection without sealed dev batches")
        eval_pool = dev_batches
        for ckpt_dir in saved_ckpts:
            st_file = ckpt_dir / "model_state.safetensors"
            if not st_file.exists():
                continue
            trainer.load_checkpoint(ckpt_dir)
            cand_ce = trainer.evaluate_dev_loss(eval_pool)
            if math.isfinite(cand_ce) and cand_ce <= best_dev_ce:
                best_dev_ce = cand_ce
                best_ckpt = ckpt_dir

        if best_ckpt is None:
            raise RuntimeError("No checkpoint passed finite dev validation; refusing production export")
        trainer.load_checkpoint(best_ckpt)
        export_dir = args.output_dir / "final_export"
        exp_summary = export_oath_gguf_bundle(
            trainer.raw_student,
            export_dir,
            quant_mode="q4_k_m",
            tokenizer_source=resolved_student_dir,
        )
        summary_metrics = {
            "stage0_overfit_init": round(loss_init, 4),
            "stage0_overfit_final": round(loss_final, 4),
            "stage0_steps_per_sec": prof_stats["steps_per_sec"],
            "svd_avg_cosine_after": round(sum(s.cosine_after for s in svd_stats) / max(len(svd_stats), 1), 4),
            "best_dev_ce_loss": round(best_dev_ce, 4),
            "total_elapsed_minutes": round(budget.elapsed_minutes(), 2),
            "accrued_cost_usd": round(budget.accrued_cost_usd(), 2),
        }
        generate_model_card(export_dir / "MODEL_CARD.md", eval_metrics=summary_metrics)
        write_sha256_manifest(export_dir)
        (args.output_dir / "run_ledger.json").write_text(
            json.dumps(
                {
                    "status": "awaiting_offnode_copyback",
                    "selected_dev_checkpoint": best_ckpt.name,
                    "oath_file": str(exp_summary.oath_file),
                    "static_gguf_file": str(exp_summary.static_gguf_file),
                    "metrics": summary_metrics,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        remaining = int((budget.max_minutes - budget.elapsed_minutes()) * 60) - 15
        if remaining <= 0:
            raise RuntimeError("No time remains for verified copy-back. Release any active Marshall lease.")
        subprocess.run(
            ["timeout", "--kill-after=10s", f"{remaining}s", "bash", "scripts/sync_checkpoints.sh",
             str(export_dir), f"{args.offnode_mirror.rstrip('/')}/final_export/"],
            check=True,
        )
        ledger_path = args.output_dir / "run_ledger.json"
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        ledger["status"] = "export_copyback_verified"
        ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "export_copyback_verified", "oath_file": str(exp_summary.oath_file),
                          "metrics": summary_metrics, "action": "Release the Marshall lease and confirm ended"}))

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
