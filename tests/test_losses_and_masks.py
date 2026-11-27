"""Unit Test Suite 4: Composite Losses, Assistant-Only Masks, Linear CKA, & SVD Bridges
(`test_losses_and_masks.py`).

Proves:
1. Assistant-only loss mask completely isolates prompt tokens (perturbing prompt logits produces 0.0 delta).
2. Top-128 + residual-tail Skew Reverse-KL is finite, non-negative, and equals 0.0 when student matches teacher.
3. Linear CKA is invariant to isotropic scaling and orthogonal transformations across unequal widths.
4. Stage-0 Orthogonal Procrustes / SVD bridge initialization strictly boosts cosine alignment.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from oath.distill.losses import (
    OathCompositeLoss,
    compute_linear_cka_loss,
    compute_skew_reverse_kl_topk,
)
from oath.distill.svd_bridges import initialize_bridges_procrustes


def test_assistant_mask_isolates_prompt_tokens() -> None:
    torch.manual_seed(11)
    bsz, seq_len, vocab_sz, top_k = 2, 10, 128, 16
    logits_a = torch.randn(bsz, seq_len, vocab_sz)
    logits_b = logits_a.clone()
    # Wildly corrupt prompt positions 0..2 where assistant_mask[:, 1:] == 0
    logits_b[:, :3, :] += 500.0

    labels = torch.randint(0, vocab_sz, (bsz, seq_len))
    labels[:, :4] = -100
    mask = torch.zeros(bsz, seq_len, dtype=torch.bool)
    mask[:, 4:] = True

    topk_ids = torch.arange(top_k).view(1, 1, top_k).expand(bsz, seq_len, top_k)
    topk_lp = torch.log_softmax(torch.randn(bsz, seq_len, top_k), dim=-1) - 0.25

    student_steps = [torch.randn(bsz, seq_len, 32), torch.randn(bsz, seq_len, 32)]
    bridged_steps = [torch.randn(bsz, seq_len, 48), torch.randn(bsz, seq_len, 48)]
    teacher_bands = [torch.randn(bsz, seq_len, 48) for _ in range(4)]
    halt_probs = [torch.full((bsz, seq_len), 0.4), torch.full((bsz, seq_len), 0.8)]
    energies = [torch.full((bsz, seq_len), 0.12), torch.full((bsz, seq_len), 0.04)]
    mtp_logits = [logits_a.clone(), logits_a.clone()]

    criterion = OathCompositeLoss()
    out_a = criterion(
        student_logits=logits_a,
        labels=labels,
        assistant_mask=mask,
        student_step_states=student_steps,
        bridged_step_states=bridged_steps,
        halting_probs=halt_probs,
        delta_energies=energies,
        mtp_logits=mtp_logits,
        teacher_topk_ids=topk_ids,
        teacher_topk_logprobs=topk_lp,
        teacher_bands=teacher_bands,
    )
    out_b = criterion(
        student_logits=logits_b,
        labels=labels,
        assistant_mask=mask,
        student_step_states=student_steps,
        bridged_step_states=bridged_steps,
        halting_probs=halt_probs,
        delta_energies=energies,
        mtp_logits=mtp_logits,
        teacher_topk_ids=topk_ids,
        teacher_topk_logprobs=topk_lp,
        teacher_bands=teacher_bands,
    )
    assert abs(float((out_a.total_loss - out_b.total_loss).item())) < 1e-6


def test_skew_reverse_kl_properties() -> None:
    torch.manual_seed(21)
    bsz, seq_len, vocab_sz, top_k = 2, 8, 64, 16
    student_logits = torch.randn(bsz, seq_len, vocab_sz, requires_grad=True)
    full_lp = torch.log_softmax(student_logits.detach(), dim=-1)
    exact_teacher_lp, topk_ids = torch.topk(full_lp, k=top_k, dim=-1)
    mask = torch.ones(bsz, seq_len, dtype=torch.bool)

    zero_kl, _ = compute_skew_reverse_kl_topk(
        student_logits, topk_ids, exact_teacher_lp, mask, skew_alpha=0.10
    )
    assert float(zero_kl.item()) < 1e-6

    other_full_lp = torch.log_softmax(torch.randn(bsz, seq_len, vocab_sz), dim=-1)
    other_teacher_lp = torch.gather(other_full_lp, dim=-1, index=topk_ids)
    pos_kl, t_ent = compute_skew_reverse_kl_topk(
        student_logits, topk_ids, other_teacher_lp, mask, skew_alpha=0.10
    )
    assert float(pos_kl.item()) > 0.0
    assert torch.isfinite(t_ent).all() and bool((t_ent >= 0.0).all().item())
    pos_kl.backward()
    assert student_logits.grad is not None and torch.isfinite(student_logits.grad).all()


def test_linear_cka_scale_and_orthogonal_invariance() -> None:
    torch.manual_seed(33)
    x = torch.randn(24, 32)
    q_orth, _ = torch.linalg.qr(torch.randn(48, 48))
    x_padded = torch.nn.functional.pad(x, (0, 16))
    z_transformed = (3.7 * x_padded) @ q_orth

    cka_l = compute_linear_cka_loss(x, z_transformed)
    assert float(cka_l.item()) < 1e-5, f"Linear CKA should be 0 on orthogonally rotated features, got {cka_l.item()}"


def test_svd_procrustes_bridge_initialization() -> None:
    torch.manual_seed(44)
    bridges = nn.ModuleList([nn.Linear(32, 48, bias=False) for _ in range(4)])
    s_batches: list[torch.Tensor] = []
    t_batches: list[torch.Tensor] = []
    for _ in range(4):
        h_s = torch.randn(128, 32)
        q_full, _ = torch.linalg.qr(torch.randn(48, 48))
        true_semi_ortho = q_full[:, :32]  # (48, 32)
        z_t = 1.8 * (h_s @ true_semi_ortho.T) + 0.02 * torch.randn(128, 48)
        s_batches.append(h_s)
        t_batches.append(z_t)

    stats = initialize_bridges_procrustes(bridges, s_batches, t_batches)
    assert len(stats) == 4
    for st in stats:
        assert st.cosine_after > st.cosine_before + 0.40
        assert st.cosine_after > 0.95


def _asymmetric_4rank_worker(rank: int, port: int, ckpt_dir_str: str) -> None:
    import os
    import torch.distributed as dist

    from oath.distill.dataset import TokenizedDistillSample, build_curriculum_batches
    from oath.distill.teacher_server import (
        DistributedTeacherClient,
        DistributedTeacherServer,
        TeacherDepthExtractor,
        park_auxiliary_teacher_rank,
    )
    from oath.distill.trainer_rocm import OathROCmTrainer
    from oath.model.config import OathConfig, ThinkingMode
    from oath.model.oath_for_causal_lm import OathForCausalLM

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=4)
    try:
        student_ranks = [2, 3]
        student_pg = dist.new_group(ranks=student_ranks)
        comm_dev = torch.device("cpu")
        s_cfg = OathConfig.tiny_fixture()
        t_cfg = OathConfig.tiny_fixture(hidden_size=96, intermediate_size=192, teacher_hidden_size=96)

        if rank == 0:
            torch.manual_seed(101)
            t_model = OathForCausalLM(t_cfg, include_teacher_bridges=False).eval()
            ext = TeacherDepthExtractor(t_model, num_hidden_layers=t_cfg.num_hidden_layers, top_k=16, output_dtype=torch.float32)
            srv = DistributedTeacherServer(
                extractor=ext,
                student_ranks=student_ranks,
                teacher_hidden_size=t_cfg.hidden_size,
                comm_device=comm_dev,
                wire_dtype=torch.float32,
                aux_teacher_ranks=[1],
            )
            served = srv.serve_until_shutdown()
            assert served >= 4
            dist.barrier()
            return

        if rank == 1:
            park_auxiliary_teacher_rank(teacher_leader_rank=0, comm_device=comm_dev)
            dist.barrier()
            return

        # Student DDP ranks 2 and 3
        torch.manual_seed(202)
        student = OathForCausalLM(s_cfg, include_teacher_bridges=True)
        client = DistributedTeacherClient(
            teacher_leader_rank=0,
            student_leader_rank=2,
            my_rank=rank,
            comm_device=comm_dev,
            wire_dtype=torch.float32,
        )
        sub_rank = student_ranks.index(rank)
        samples = [
            TokenizedDistillSample(
                record_id=f"s_{i}",
                domain_bucket="code_40",
                prompt_text="x",
                input_ids=[4 + ((i + j) % 40) for j in range(10 + (i % 3))],
                assistant_mask=[0, 0, 0] + [1] * (7 + (i % 3)),
                thinking_mode=(ThinkingMode.NONE if i % 3 == 0 else (ThinkingMode.LOW if i % 3 == 1 else ThinkingMode.HIGH)),
            )
            for i in range(9)
        ]
        batches = build_curriculum_batches(
            samples,
            pad_token_id=s_cfg.pad_token_id,
            batch_size=2,
            rank=sub_rank,
            num_replicas=2,
        )
        trainer = OathROCmTrainer(
            student=student,
            teacher=client,
            checkpoint_dir=ckpt_dir_str,
            lr_lora=2e-3,
            lr_mhc=3e-3,
            lora_rank=4,
            lora_alpha=8,
            lora_dropout=0.0,
            student_process_group=student_pg,
            is_student_leader=(rank == 2),
        )
        trainer.run_stage0_svd_bridge_calibration(batches[:1])
        for b in batches:
            assert not trainer.sync_should_stop(False)
            trainer.train_step(b, total_steps=len(batches))
        dist.barrier(group=student_pg)
        client.shutdown_server()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_asymmetric_4rank_teacher_rpc_aux_park_and_ddp_lockstep(tmp_path) -> None:
    import socket
    import torch.multiprocessing as mp

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free_port = int(s.getsockname()[1])

    mp.spawn(_asymmetric_4rank_worker, args=(free_port, str(tmp_path / "ddp_ckpts")), nprocs=4, join=True)
