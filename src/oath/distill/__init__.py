"""Distillation & ROCm 8xMI355X training submodule for Oath 1.o."""

from oath.distill.dataset import (
    OathTokenizer,
    TokenizedDistillSample,
    build_curriculum_batches,
    load_parquet_split_samples,
)
from oath.distill.losses import (
    CompositeDistillLossOutput,
    OathCompositeLoss,
    compute_linear_cka_loss,
    compute_mtp_distill_loss,
    compute_ponder_loss,
    compute_skew_reverse_kl_topk,
    compute_spatial_to_temporal_loss,
    masked_cross_entropy,
)
from oath.distill.on_policy_rollout import (
    OnPolicyRolloutEngine,
    RolloutTaskSpec,
    RolloutVerificationRecord,
    VerifierOutcome,
    default_domain_verifier,
)
from oath.distill.svd_bridges import (
    ProcrustesInitStats,
    initialize_bridges_procrustes,
    solve_rectangular_procrustes,
)
from oath.distill.teacher_server import (
    DistributedTeacherClient,
    DistributedTeacherServer,
    TeacherBatchPacket,
    TeacherDepthExtractor,
    compute_depth_band_indices,
)
from oath.distill.trainer_rocm import (
    DistillBatch,
    MI355XBudgetGuard,
    OathROCmTrainer,
    Stage0SmokeAbortError,
    run_local_cpu_smoke_pipeline,
)

__all__ = [
    "OathTokenizer",
    "TokenizedDistillSample",
    "load_parquet_split_samples",
    "build_curriculum_batches",
    "CompositeDistillLossOutput",
    "OathCompositeLoss",
    "masked_cross_entropy",
    "compute_skew_reverse_kl_topk",
    "compute_linear_cka_loss",
    "compute_spatial_to_temporal_loss",
    "compute_ponder_loss",
    "compute_mtp_distill_loss",
    "OnPolicyRolloutEngine",
    "RolloutTaskSpec",
    "RolloutVerificationRecord",
    "VerifierOutcome",
    "default_domain_verifier",
    "ProcrustesInitStats",
    "solve_rectangular_procrustes",
    "initialize_bridges_procrustes",
    "TeacherBatchPacket",
    "TeacherDepthExtractor",
    "DistributedTeacherServer",
    "DistributedTeacherClient",
    "compute_depth_band_indices",
    "DistillBatch",
    "MI355XBudgetGuard",
    "Stage0SmokeAbortError",
    "OathROCmTrainer",
    "run_local_cpu_smoke_pipeline",
]
