"""ROCm-Native Multi-GPU Live Teacher Server & Distributed IPC Client (`teacher_server.py`).

Implements Section 3.1 of the Oath 1.o Master Plan with ZERO duplicate teacher OOMs:
- Default Fast Layout (`122b`): Rank 0 owns `Qwen/Qwen3.5-122B-A10B` (`Qwen3_5MoeForConditionalGeneration`
  with vision tower stripped after load) across MI355X GPUs 0-1 (576 GB HBM3e); Rank 1 idles cleanly
  so GPUs 0-1 have zero competing allocations; Ranks 2-7 train Oath 1.o in 6-way DDP and query Rank 0
  over `torch.distributed` tensor RPC!
- High-Capacity Layout (`397b`): Rank 0 owns `Qwen/Qwen3.5-397B-A17B-FP8` in native block-FP8 across
  GPUs 0-3 (1,152 GB HBM3e); Ranks 1-3 idle; Ranks 4-7 train Oath 1.o in 4-way DDP.
- Single-Process / CPU Smoke Mode: `InProcessTeacherClient` wraps `TeacherDepthExtractor` directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


DEPTH_BAND_RATIOS: tuple[float, float, float, float] = (0.20, 0.45, 0.70, 0.95)

# RPC OpCodes between Student Ranks -> Teacher Leader Rank 0
_RPC_EXTRACT = 1
_RPC_HEARTBEAT = 2
_RPC_SHUTDOWN = 99


def compute_depth_band_indices(
    num_hidden_layers: int,
    ratios: tuple[float, float, float, float] = DEPTH_BAND_RATIOS,
) -> list[int]:
    """Compute 0-indexed decoder layer indices for 20%, 45%, 70%, and 95% spatial depths."""
    if num_hidden_layers < 4:
        raise ValueError(f"Teacher must have >= 4 layers, got {num_hidden_layers}")
    indices: list[int] = []
    for ratio in ratios:
        idx = max(0, min(num_hidden_layers - 1, int(round(ratio * num_hidden_layers)) - 1))
        indices.append(idx)
    return indices


@dataclass
class TeacherBatchPacket:
    """Compact teacher distillation payload (~1,940x smaller logits than full 248,320 vocab)."""

    depth_bands: list[torch.Tensor]       # 4 tensors Z_1..Z_4, each (B, L, d_teacher)
    topk_ids: torch.Tensor                # (B, L, K=128) int32
    topk_logprobs: torch.Tensor           # (B, L, K=128) bfloat16/float32

    def to(self, device: torch.device, dtype: torch.dtype | None = None) -> TeacherBatchPacket:
        cast_bands = [
            z.to(device=device, dtype=dtype if dtype is not None else z.dtype)
            for z in self.depth_bands
        ]
        return TeacherBatchPacket(
            depth_bands=cast_bands,
            topk_ids=self.topk_ids.to(device=device),
            topk_logprobs=self.topk_logprobs.to(
                device=device,
                dtype=dtype if dtype is not None else self.topk_logprobs.dtype,
            ),
        )


class TeacherClientProtocol(Protocol):
    """Unified interface implemented by both local `TeacherDepthExtractor` and `DistributedTeacherClient`."""

    def extract(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> TeacherBatchPacket: ...

    def close(self) -> None: ...


class TeacherDepthExtractor:
    """Attach zero-copy forward hooks to a frozen Qwen3.5 teacher to emit Z_1..Z_4 + top-128 logprobs."""

    def __init__(
        self,
        teacher_model: nn.Module,
        num_hidden_layers: int,
        hidden_size: int | None = None,
        top_k: int = 128,
        band_indices: list[int] | None = None,
        output_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.teacher_model = teacher_model.eval()
        for param in self.teacher_model.parameters():
            param.requires_grad_(False)

        self.num_hidden_layers = num_hidden_layers
        self.hidden_size = hidden_size
        self.top_k = top_k
        self.band_indices = band_indices or compute_depth_band_indices(num_hidden_layers)
        self.output_dtype = output_dtype
        self._captured: dict[int, torch.Tensor] = {}
        self._handles: list[Any] = []
        self._register_layer_hooks()

    def _locate_decoder_layers(self) -> nn.ModuleList:
        for attr_path in (
            ("layers",),
            ("model", "layers"),
            ("model", "language_model", "layers"),
            ("language_model", "model", "layers"),
            ("language_model", "layers"),
        ):
            cur: Any = self.teacher_model
            ok = True
            for part in attr_path:
                if hasattr(cur, part):
                    cur = getattr(cur, part)
                else:
                    ok = False
                    break
            if ok and isinstance(cur, nn.ModuleList):
                return cur
        raise AttributeError("Could not locate decoder `layers` ModuleList on teacher_model.")

    def _register_layer_hooks(self) -> None:
        layers = self._locate_decoder_layers()
        for b_idx in self.band_indices:
            layer_mod = layers[b_idx]

            def _make_hook(target_idx: int) -> Any:
                def _hook(_module: nn.Module, _inputs: Any, outputs: Any) -> None:
                    hidden = outputs[0] if isinstance(outputs, tuple) else outputs
                    self._captured[target_idx] = hidden.detach()

                return _hook

            self._handles.append(layer_mod.register_forward_hook(_make_hook(b_idx)))

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._captured.clear()

    @property
    def input_device(self) -> torch.device:
        return next(self.teacher_model.parameters()).device

    @torch.no_grad()
    def extract(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> TeacherBatchPacket:
        self._captured.clear()
        dev = self.input_device
        kwargs: dict[str, Any] = {"input_ids": input_ids.to(dev), "use_cache": False}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask.to(dev)

        raw_out = self.teacher_model(**kwargs)
        logits = raw_out.logits if hasattr(raw_out, "logits") else raw_out[0]

        vocab_sz = logits.shape[-1]
        seq_len = logits.shape[1]
        eff_k = min(self.top_k, vocab_sz)
        chunk_size = 1024
        topk_lp_chunks: list[torch.Tensor] = []
        topk_id_chunks: list[torch.Tensor] = []
        for start in range(0, seq_len, chunk_size):
            end = min(seq_len, start + chunk_size)
            lp_chunk = F.log_softmax(logits[:, start:end, :].float(), dim=-1)
            vals, idx = torch.topk(lp_chunk, k=eff_k, dim=-1, largest=True, sorted=True)
            topk_lp_chunks.append(vals.to(dtype=self.output_dtype))
            topk_id_chunks.append(idx.to(dtype=torch.int32))
        topk_logprobs = torch.cat(topk_lp_chunks, dim=1)
        topk_ids = torch.cat(topk_id_chunks, dim=1)

        bands: list[torch.Tensor] = []
        for idx in self.band_indices:
            if idx not in self._captured:
                raise RuntimeError(f"Teacher hook failed to capture depth band layer {idx}")
            bands.append(self._captured[idx].to(device=logits.device, dtype=self.output_dtype))
        self._captured.clear()

        return TeacherBatchPacket(
            depth_bands=bands,
            topk_ids=topk_ids.to(device=logits.device, dtype=torch.int32),
            topk_logprobs=topk_logprobs.to(device=logits.device, dtype=self.output_dtype),
        )

    @classmethod
    def load_rocm_huggingface_teacher(
        cls,
        model_id: str = "Qwen/Qwen3.5-122B-A10B",
        revision: str | None = None,
        gpu_ids: list[int] | None = None,
        top_k: int = 128,
        band_indices: list[int] | None = None,
    ) -> TeacherDepthExtractor:
        """Load `Qwen3.5-122B-A10B` (BF16) or `Qwen3.5-397B-A17B-FP8` (native FP8) on dedicated MI355X GPUs.

        Correctly resolves `Qwen3_5MoeForConditionalGeneration` / `AutoModelForImageTextToText`
        and drops the unused `visual` encoder immediately to reclaim HBM3e for 128K context distillation.
        """
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM

        assigned_gpus = gpu_ids if gpu_ids is not None else [0, 1]
        max_memory: dict[int | str, str] = {gpu_idx: "276GiB" for gpu_idx in assigned_gpus}

        hf_cfg = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=False)
        text_cfg = getattr(hf_cfg, "text_config", hf_cfg)
        num_layers = int(getattr(text_cfg, "num_hidden_layers"))
        hidden_sz = int(getattr(text_cfg, "hidden_size", 3072))

        has_fp8_quant = bool(getattr(hf_cfg, "quantization_config", None))
        load_dtype: Any = "auto" if has_fp8_quant else torch.bfloat16

        arch_list = getattr(hf_cfg, "architectures", None) or []
        loader_cls: Any = AutoModelForCausalLM
        if arch_list and hasattr(transformers, arch_list[0]):
            loader_cls = getattr(transformers, arch_list[0])
        elif hasattr(transformers, "AutoModelForImageTextToText"):
            loader_cls = getattr(transformers, "AutoModelForImageTextToText")

        teacher = loader_cls.from_pretrained(
            model_id,
            revision=revision,
            dtype=load_dtype,
            device_map="balanced",
            max_memory=max_memory,
            attn_implementation="sdpa",
        )
        # Drop unused vision encoder on VLM MoE checkpoints to save ~4 GB HBM3e
        if hasattr(teacher, "model") and hasattr(teacher.model, "visual"):
            teacher.model.visual = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return cls(
            teacher_model=teacher,
            num_hidden_layers=num_layers,
            hidden_size=hidden_sz,
            top_k=top_k,
            band_indices=band_indices,
            output_dtype=torch.bfloat16,
        )


class DistributedTeacherServer:
    """Runs on `teacher_leader_rank` (Rank 0) servicing extraction RPCs from `student_ranks`."""

    def __init__(
        self,
        extractor: TeacherDepthExtractor,
        student_ranks: list[int],
        teacher_hidden_size: int,
        comm_device: torch.device,
        wire_dtype: torch.dtype = torch.bfloat16,
        aux_teacher_ranks: list[int] | None = None,
    ) -> None:
        self.extractor = extractor
        self.student_ranks = sorted(student_ranks)
        self.teacher_hidden_size = teacher_hidden_size
        self.comm_device = comm_device
        self.wire_dtype = wire_dtype
        self.aux_teacher_ranks = sorted(aux_teacher_ranks or [])

    @torch.no_grad()
    def serve_until_shutdown(self) -> int:
        """Loop servicing synchronized extraction rounds from all student DDP ranks until shutdown."""
        served_batches = 0
        leader_student = self.student_ranks[0]

        while True:
            # Receive [opcode, bsz, seq_len, has_mask] header from student leader rank
            hdr = torch.zeros((4,), dtype=torch.long, device=self.comm_device)
            dist.recv(hdr, src=leader_student)
            opcode = int(hdr[0].item())
            if opcode == _RPC_SHUTDOWN:
                break

            # Service every student rank deterministically in rank order
            for s_rank in self.student_ranks:
                if s_rank != leader_student:
                    s_hdr = torch.zeros((4,), dtype=torch.long, device=self.comm_device)
                    dist.recv(s_hdr, src=s_rank)
                else:
                    s_hdr = hdr

                bsz = int(s_hdr[1].item())
                seq_len = int(s_hdr[2].item())
                has_mask = int(s_hdr[3].item()) == 1

                ids_buf = torch.empty((bsz, seq_len), dtype=torch.long, device=self.comm_device)
                dist.recv(ids_buf, src=s_rank)
                mask_buf: torch.Tensor | None = None
                if has_mask:
                    m_raw = torch.empty((bsz, seq_len), dtype=torch.uint8, device=self.comm_device)
                    dist.recv(m_raw, src=s_rank)
                    mask_buf = m_raw.bool()

                pkt = self.extractor.extract(ids_buf, attention_mask=mask_buf)
                eff_k = pkt.topk_ids.shape[-1]

                meta_reply = torch.tensor([eff_k, self.teacher_hidden_size], dtype=torch.long, device=self.comm_device)
                dist.send(meta_reply, dst=s_rank)

                stacked_bands = torch.stack(pkt.depth_bands, dim=0).to(
                    device=self.comm_device, dtype=self.wire_dtype
                ).contiguous()
                dist.send(stacked_bands, dst=s_rank)
                dist.send(pkt.topk_ids.to(device=self.comm_device, dtype=torch.int32).contiguous(), dst=s_rank)
                dist.send(pkt.topk_logprobs.to(device=self.comm_device, dtype=self.wire_dtype).contiguous(), dst=s_rank)
                served_batches += 1

            # Periodic P2P keepalive to parked partner teacher ranks so RCCL/RoCE sockets never idle out
            if self.aux_teacher_ranks and (served_batches % max(1, 16 * len(self.student_ranks)) == 0):
                hb_sig = torch.tensor([_RPC_HEARTBEAT], dtype=torch.long, device=self.comm_device)
                for aux_rank in self.aux_teacher_ranks:
                    dist.send(hb_sig, dst=aux_rank)

        # Release any parked partner teacher GPU ranks cleanly without collective barrier timeout!
        for aux_rank in self.aux_teacher_ranks:
            done_sig = torch.tensor([_RPC_SHUTDOWN], dtype=torch.long, device=self.comm_device)
            dist.send(done_sig, dst=aux_rank)

        self.extractor.close()
        return served_batches


def park_auxiliary_teacher_rank(teacher_leader_rank: int, comm_device: torch.device) -> None:
    """Park auxiliary HBM3e partner teacher rank cleanly via P2P heartbeats + shutdown signal."""
    sig = torch.zeros((1,), dtype=torch.long, device=comm_device)
    while True:
        dist.recv(sig, src=teacher_leader_rank)
        if int(sig[0].item()) == _RPC_SHUTDOWN:
            break


class DistributedTeacherClient:
    """Runs on each student rank in `student_ranks` to query Rank 0's `DistributedTeacherServer`."""

    def __init__(
        self,
        teacher_leader_rank: int,
        student_leader_rank: int,
        my_rank: int,
        comm_device: torch.device,
        wire_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.teacher_leader_rank = teacher_leader_rank
        self.student_leader_rank = student_leader_rank
        self.my_rank = my_rank
        self.comm_device = comm_device
        self.wire_dtype = wire_dtype

    @torch.no_grad()
    def extract(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> TeacherBatchPacket:
        bsz, seq_len = input_ids.shape
        has_mask = 1 if attention_mask is not None else 0
        hdr = torch.tensor([_RPC_EXTRACT, bsz, seq_len, has_mask], dtype=torch.long, device=self.comm_device)
        dist.send(hdr, dst=self.teacher_leader_rank)

        dist.send(input_ids.to(device=self.comm_device, dtype=torch.long).contiguous(), dst=self.teacher_leader_rank)
        if attention_mask is not None:
            dist.send(
                attention_mask.to(device=self.comm_device, dtype=torch.uint8).contiguous(),
                dst=self.teacher_leader_rank,
            )

        meta_reply = torch.empty((2,), dtype=torch.long, device=self.comm_device)
        dist.recv(meta_reply, src=self.teacher_leader_rank)
        eff_k = int(meta_reply[0].item())
        d_teacher = int(meta_reply[1].item())

        stacked_bands = torch.empty(
            (4, bsz, seq_len, d_teacher), dtype=self.wire_dtype, device=self.comm_device
        )
        topk_ids = torch.empty((bsz, seq_len, eff_k), dtype=torch.int32, device=self.comm_device)
        topk_lp = torch.empty((bsz, seq_len, eff_k), dtype=self.wire_dtype, device=self.comm_device)

        dist.recv(stacked_bands, src=self.teacher_leader_rank)
        dist.recv(topk_ids, src=self.teacher_leader_rank)
        dist.recv(topk_lp, src=self.teacher_leader_rank)

        return TeacherBatchPacket(
            depth_bands=[stacked_bands[i] for i in range(4)],
            topk_ids=topk_ids,
            topk_logprobs=topk_lp,
        )

    def shutdown_server(self) -> None:
        if self.my_rank == self.student_leader_rank:
            hdr = torch.tensor([_RPC_SHUTDOWN, 0, 0, 0], dtype=torch.long, device=self.comm_device)
            dist.send(hdr, dst=self.teacher_leader_rank)

    def close(self) -> None:
        return
