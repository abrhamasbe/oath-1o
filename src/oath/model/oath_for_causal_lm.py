"""Full Oath 1.o Causal Language Model with Post-Loop DeltaNet/KV Commit, Real Qwen3.5 Weight Loading,
and True Multi-Token Speculative Self-Drafting (`OathForCausalLM`).

Zones:
- Prelude:        `layers[0 : prelude_end]`   (default `0..7`)
- Recurrent Core: `layers[prelude_end : core_end]` (default `8..23`, wrapped in `ContractiveMHCLoop`)
- Coda:           `layers[core_end : num_hidden_layers]` (default `24..31`) + `norm` + `lm_head` + `mtp`
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from safetensors.torch import load_file

from oath.model.config import OathConfig, ThinkingMode
from oath.model.contractive_loop import ContractiveMHCLoop, LoopExecutionTrace
from oath.model.layers import (
    AttentionLayerState,
    DeltaNetLayerState,
    OathDecoderLayer,
    Qwen35MultiTokenPredictor,
    RMSNorm,
)
from oath.model.surgery import pull_and_strip_qwen35_from_hub, strip_qwen35_vision_state_dict


@dataclass
class OathHybridCache:
    """Unified persistent cache holding 24 O(1) DeltaNet states + 8 Gated Attention KV states.

    Enforces Section 1.3:
    Looping T=4 times in `layers[8:24]` adds ZERO extra entries or VRAM; each layer holds
    strictly one committed state slot updated only once per token.
    """

    num_layers: int
    seq_length: int = 0
    layer_states: list[DeltaNetLayerState | AttentionLayerState | None] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.layer_states:
            self.layer_states = [None for _ in range(self.num_layers)]

    def get_slice(self, start: int, end: int) -> list[Any]:
        return self.layer_states[start:end]

    def commit_slice(self, start: int, end: int, new_states: list[Any]) -> None:
        if len(new_states) != (end - start):
            raise ValueError(f"Expected {end - start} layer states, got {len(new_states)}")
        for offset, state in enumerate(new_states):
            self.layer_states[start + offset] = state

    def advance_position(self, num_new_tokens: int) -> None:
        self.seq_length += num_new_tokens

    def clone(self) -> OathHybridCache:
        cloned = [st.clone() if st is not None else None for st in self.layer_states]
        return OathHybridCache(
            num_layers=self.num_layers,
            seq_length=self.seq_length,
            layer_states=cloned,
        )

    def rollback_speculative_tail(self, prev_seq_len: int, accepted_new_tokens: int) -> None:
        """Select exact cache prefix after `accepted_new_tokens` out of a speculative verification batch."""
        target_len = prev_seq_len + accepted_new_tokens
        acc_idx = accepted_new_tokens - 1
        for idx, st in enumerate(self.layer_states):
            if isinstance(st, AttentionLayerState):
                self.layer_states[idx] = st.truncate_to_length(target_len)
            elif isinstance(st, DeltaNetLayerState):
                self.layer_states[idx] = st.select_speculative_prefix(acc_idx)
        self.seq_length = target_len


@dataclass
class OathModelOutput:
    """Structured output of `OathForCausalLM` across training, distillation, and inference."""

    logits: torch.Tensor
    coda_hidden_states: torch.Tensor
    prelude_hidden_states: torch.Tensor
    loop_trace: LoopExecutionTrace
    mtp_logits: list[torch.Tensor]
    bridged_trajectories: list[torch.Tensor]
    past_key_values: OathHybridCache | None
    thinking_mode: ThinkingMode


class OathBackboneBaseline(nn.Module):
    """Unlooped text-only Qwen3.5-4B reference forward pass using the exact same weights."""

    def __init__(self, oath_model: OathForCausalLM) -> None:
        super().__init__()
        self.oath_model = oath_model

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        h = self.oath_model.embed_tokens(input_ids)
        for layer in self.oath_model.layers:
            h, _ = layer(h, position_ids=position_ids, past_layer_state=None, attention_mask=attention_mask)
        h = self.oath_model.norm(h)
        return self.oath_model.lm_head(h)


class OathForCausalLM(nn.Module):
    """Oath 1.o by Octanon Labs: Hybrid Gated DeltaNet/Attention + Contractive mHC Latent Core."""

    def __init__(self, config: OathConfig, include_teacher_bridges: bool = True) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [OathDecoderLayer(config, layer_idx=idx) for idx in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            zero_centered=config.zero_centered_rms_norm,
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.mhc_loop = ContractiveMHCLoop(config)
        self.mtp = Qwen35MultiTokenPredictor(config)

        if include_teacher_bridges:
            self.teacher_bridges = nn.ModuleList(
                [
                    nn.Linear(config.hidden_size, config.teacher_hidden_size, bias=False)
                    for _ in range(config.num_teacher_bridges)
                ]
            )
        else:
            self.teacher_bridges = nn.ModuleList()

    @property
    def mtp_head(self) -> Qwen35MultiTokenPredictor:
        """Alias preserving compatibility with callers accessing `model.mtp_head`."""
        return self.mtp

    def discard_teacher_bridges_(self) -> None:
        """Strip training-only teacher bridges prior to local 4 GB export."""
        self.teacher_bridges = nn.ModuleList()

    def load_qwen35_state_dict(
        self,
        raw_or_clean_state_dict: dict[str, torch.Tensor],
        strict_backbone: bool = True,
    ) -> dict[str, int]:
        """Surgically strip any vision keys and load all pretrained Qwen3.5 backbone + MTP weights."""
        clean_sd, report = strip_qwen35_vision_state_dict(
            raw_or_clean_state_dict,
            prelude_end=self.config.prelude_end,
            core_end=self.config.core_end,
            tie_word_embeddings=self.config.tie_word_embeddings,
        )
        has_separate_lm_head = "lm_head.weight" in clean_sd
        incompatible = self.load_state_dict(clean_sd, strict=False)
        unexpected = list(incompatible.unexpected_keys)
        tie_lm_head = self.config.tie_word_embeddings or (not has_separate_lm_head and "embed_tokens.weight" in clean_sd)
        missing_backbone = [
            k
            for k in incompatible.missing_keys
            if not k.startswith(("mhc_loop.", "teacher_bridges.", "mtp."))
            and not (tie_lm_head and k == "lm_head.weight")
        ]
        if strict_backbone and (missing_backbone or unexpected):
            raise RuntimeError(
                f"Qwen3.5 backbone weight mismatch! missing_backbone={missing_backbone[:10]}, "
                f"unexpected={unexpected[:10]}"
            )
        if tie_lm_head:
            self.lm_head.weight = self.embed_tokens.weight
        return {
            "loaded_tensors": report.kept_tensor_count,
            "stripped_vision_tensors": report.stripped_tensor_count,
            "retained_mtp_tensors": report.retained_mtp_tensor_count,
            "missing_mtp_tensors": sum(1 for k in incompatible.missing_keys if k.startswith("mtp.")),
        }

    @classmethod
    def from_qwen35_pretrained(
        cls,
        repo_or_dir: str | Path = "Qwen/Qwen3.5-4B",
        revision: str | None = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        model_config: OathConfig | None = None,
        include_teacher_bridges: bool = True,
        teacher_hidden_size: int = 3072,
        enable_yarn_512k: bool = True,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        cache_dir: str | Path | None = None,
    ) -> OathForCausalLM:
        """Pull/load real `Qwen/Qwen3.5-4B` weights (stripping vision tower) into `OathForCausalLM`."""
        stripped_dir, _ = pull_and_strip_qwen35_from_hub(
            repo_id=str(repo_or_dir),
            revision=revision,
            cache_dir=cache_dir,
        )
        cfg_file = stripped_dir / "config.json"
        if model_config is None:
            if cfg_file.exists():
                raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                model_config = OathConfig.from_hf_config(raw_cfg, enable_yarn_512k=enable_yarn_512k)
            else:
                model_config = OathConfig()
        model_config.teacher_hidden_size = teacher_hidden_size

        model = cls(model_config, include_teacher_bridges=include_teacher_bridges)
        st_path = stripped_dir / "model.safetensors"
        if not st_path.exists():
            shards = sorted(stripped_dir.glob("*.safetensors"))
            merged_sd: dict[str, torch.Tensor] = {}
            for sh in shards:
                merged_sd.update(load_file(str(sh), device="cpu"))
        else:
            merged_sd = load_file(str(st_path), device="cpu")

        model.load_qwen35_state_dict(merged_sd, strict_backbone=True)
        return model.to(device=device, dtype=dtype)

    def _run_layer_zone(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        start_idx: int,
        end_idx: int,
        past_zone_states: list[Any] | None = None,
        attention_mask: torch.Tensor | None = None,
        frozen_zone_states: list[Any] | None = None,
        record_prefix_trajectory: bool = False,
        record_speculative_steps: bool = False,
        allow_layer_checkpoint: bool = False,
    ) -> tuple[torch.Tensor, list[Any]]:
        h = hidden_states
        next_states: list[Any] = []
        use_ckpt = (
            allow_layer_checkpoint
            and self.training
            and torch.is_grad_enabled()
            and past_zone_states is None
            and not record_prefix_trajectory
            and not record_speculative_steps
            and (
                self.config.gradient_checkpointing
                or hidden_states.shape[1] >= self.config.gradient_checkpointing_min_seq_len
            )
        )
        for offset, layer_idx in enumerate(range(start_idx, end_idx)):
            past_st = past_zone_states[offset] if past_zone_states is not None else None
            frozen_st = frozen_zone_states[offset] if frozen_zone_states is not None else None
            layer_mod = self.layers[layer_idx]
            if use_ckpt:
                def _ckpt_layer_fn(
                    h_in: torch.Tensor,
                    _mod: OathDecoderLayer = layer_mod,
                    _fst: Any = frozen_st,
                ) -> torch.Tensor:
                    h_out, _ = _mod(
                        h_in,
                        position_ids=position_ids,
                        past_layer_state=None,
                        attention_mask=attention_mask,
                        frozen_step1_state=_fst,
                        record_prefix_trajectory=False,
                        record_speculative_steps=False,
                    )
                    return h_out

                h = grad_checkpoint(_ckpt_layer_fn, h, use_reentrant=False)
                next_states.append(None)
            else:
                h, next_st = layer_mod(
                    h,
                    position_ids=position_ids,
                    past_layer_state=past_st,
                    attention_mask=attention_mask,
                    frozen_step1_state=frozen_st,
                    record_prefix_trajectory=record_prefix_trajectory,
                    record_speculative_steps=record_speculative_steps,
                )
                next_states.append(next_st)
        return h, next_states

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: OathHybridCache | None = None,
        use_cache: bool = False,
        thinking_mode: str | ThinkingMode | None = None,
        forced_loop_steps: int | None = None,
        enable_adaptive_halt: bool = True,
        mtp_target_ids: torch.Tensor | None = None,
        compute_mtp: bool = False,
        compute_bridges: bool = False,
        record_speculative_steps: bool = False,
    ) -> OathModelOutput:
        """Forward pass with exact batched-training == post-loop-decode causal parity."""
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        resolved_mode = (
            ThinkingMode.from_str(thinking_mode)
            if thinking_mode is not None
            else self.config.infer_mode_from_input_ids(input_ids, fallback=ThinkingMode.LOW)
        )

        cache = past_key_values if past_key_values is not None else (
            OathHybridCache(num_layers=self.config.num_hidden_layers) if use_cache else None
        )
        # In eval/inference with T_max > 1, execute cached prefill token-by-token (for L <= 256)
        # so each token attends to previous tokens' FINAL halted states (matching C++ & Plan 1.3).
        if (
            (not self.training)
            and use_cache
            and cache is not None
            and seq_len > 1
            and seq_len <= 256
            and (forced_loop_steps if forced_loop_steps is not None else self.config.policy_for_mode(resolved_mode).t_max) > 1
            and not compute_bridges
            and mtp_target_ids is None
        ):
            logits_list: list[torch.Tensor] = []
            coda_list: list[torch.Tensor] = []
            prelude_list: list[torch.Tensor] = []
            last_out: OathModelOutput | None = None
            for tok_idx in range(seq_len):
                pos_slice = position_ids[:, tok_idx : tok_idx + 1] if position_ids is not None else None
                mask_slice = attention_mask[:, : (cache.seq_length + 1)] if (attention_mask is not None and attention_mask.ndim == 2) else None
                step_out = self.forward(
                    input_ids=input_ids[:, tok_idx : tok_idx + 1],
                    attention_mask=mask_slice,
                    position_ids=pos_slice,
                    thinking_mode=resolved_mode,
                    past_key_values=cache,
                    use_cache=True,
                    compute_mtp=(compute_mtp and tok_idx + 1 == seq_len),
                    compute_bridges=False,
                    forced_loop_steps=forced_loop_steps,
                    enable_adaptive_halt=enable_adaptive_halt,
                    record_speculative_steps=record_speculative_steps,
                )
                logits_list.append(step_out.logits)
                coda_list.append(step_out.coda_hidden_states)
                prelude_list.append(step_out.prelude_hidden_states)
                last_out = step_out
            assert last_out is not None
            return OathModelOutput(
                logits=torch.cat(logits_list, dim=1),
                coda_hidden_states=torch.cat(coda_list, dim=1),
                prelude_hidden_states=torch.cat(prelude_list, dim=1),
                loop_trace=last_out.loop_trace,
                mtp_logits=last_out.mtp_logits,
                bridged_trajectories=last_out.bridged_trajectories,
                past_key_values=cache,
                thinking_mode=resolved_mode,
            )

        past_len = cache.seq_length if cache is not None else 0

        if position_ids is None:
            position_ids = (
                torch.arange(past_len, past_len + seq_len, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bsz, -1)
            )

        h_embed = self.embed_tokens(input_ids)

        # 1. Prelude Zone: layers[0 : prelude_end]
        past_prelude = cache.get_slice(0, self.config.prelude_end) if cache is not None else None
        h_prelude, next_prelude = self._run_layer_zone(
            h_embed,
            position_ids=position_ids,
            start_idx=0,
            end_idx=self.config.prelude_end,
            past_zone_states=past_prelude,
            attention_mask=attention_mask,
            record_speculative_steps=record_speculative_steps,
            allow_layer_checkpoint=(cache is None),
        )
        if cache is not None:
            cache.commit_slice(0, self.config.prelude_end, next_prelude)

        # 2. Recurrent Reasoning Core: layers[prelude_end : core_end] with ContractiveMHCLoop
        past_core = cache.get_slice(self.config.prelude_end, self.config.core_end) if cache is not None else None

        def _core_runner(
            u_step: torch.Tensor,
            frozen_past: list[Any] | None,
            frozen_step1: list[Any] | None,
            record_prefix: bool,
        ) -> tuple[torch.Tensor, list[Any]]:
            return self._run_layer_zone(
                u_step,
                position_ids=position_ids,
                start_idx=self.config.prelude_end,
                end_idx=self.config.core_end,
                past_zone_states=frozen_past,
                attention_mask=attention_mask,
                frozen_zone_states=frozen_step1,
                record_prefix_trajectory=record_prefix,
                record_speculative_steps=(record_speculative_steps and frozen_step1 is None),
                allow_layer_checkpoint=(cache is None and not record_prefix),
            )

        loop_trace = self.mhc_loop(
            h0=h_prelude,
            core_runner=_core_runner,
            mode=resolved_mode,
            past_core_states=past_core,
            forced_steps=forced_loop_steps,
            enable_adaptive_halt=enable_adaptive_halt,
        )

        # Commit Recurrent Core states strictly ONCE post-loop
        if cache is not None:
            cache.commit_slice(
                self.config.prelude_end,
                self.config.core_end,
                loop_trace.committed_core_states,
            )

        # 3. Coda Zone: layers[core_end : num_hidden_layers] + norm + lm_head
        past_coda = (
            cache.get_slice(self.config.core_end, self.config.num_hidden_layers)
            if cache is not None
            else None
        )
        h_coda, next_coda = self._run_layer_zone(
            loop_trace.collapsed_output,
            position_ids=position_ids,
            start_idx=self.config.core_end,
            end_idx=self.config.num_hidden_layers,
            past_zone_states=past_coda,
            attention_mask=attention_mask,
            record_speculative_steps=record_speculative_steps,
            allow_layer_checkpoint=(cache is None),
        )
        if cache is not None:
            cache.commit_slice(self.config.core_end, self.config.num_hidden_layers, next_coda)
            cache.advance_position(seq_len)

        h_normed = self.norm(h_coda)
        logits = self.lm_head(h_normed)

        mtp_logits: list[torch.Tensor] = []
        if compute_mtp or mtp_target_ids is not None:
            mtp_logits = self.mtp(
                coda_hidden=h_normed,
                embed_tokens=self.embed_tokens,
                lm_head=self.lm_head,
                position_ids=position_ids,
                next_token_ids=mtp_target_ids,
                attention_mask=attention_mask,
            )

        bridged: list[torch.Tensor] = []
        if compute_bridges and len(self.teacher_bridges) > 0:
            num_steps = len(loop_trace.step_hidden_states)
            bridge_indices_map = {
                1: [3],
                2: [1, 3],
                3: [0, 1, 3],
                4: [0, 1, 2, 3],
            }
            chosen = bridge_indices_map.get(num_steps, list(range(min(num_steps, len(self.teacher_bridges)))))
            for step_h, b_idx in zip(loop_trace.step_hidden_states, chosen):
                bridged.append(self.teacher_bridges[b_idx](step_h))

        return OathModelOutput(
            logits=logits,
            coda_hidden_states=h_normed,
            prelude_hidden_states=h_prelude,
            loop_trace=loop_trace,
            mtp_logits=mtp_logits,
            bridged_trajectories=bridged,
            past_key_values=cache,
            thinking_mode=resolved_mode,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        thinking_mode: str | ThinkingMode = ThinkingMode.LOW,
        temperature: float = 0.0,
        use_mtp_drafting: bool = True,
        mtp_num_drafts: int = 2,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Autoregressive generation with post-loop cache commit + true batched MTP speculative verification.

        When `use_mtp_drafting=True` and `temperature == 0.0` (with `batch_size == 1`), verifies
        `[verified_tok, draft_1, ..., draft_K]` in a SINGLE batched `self.forward` pass and rolls back
        rejected tail tokens in O(1), guaranteeing exact lossless greedy equivalence with up to `(K+1)x`
        fewer target model forward passes!
        """
        self.eval()
        mode = ThinkingMode.from_str(thinking_mode)
        cache = OathHybridCache(num_layers=self.config.num_hidden_layers)
        stop_set = set(self.config.stop_token_ids)
        bsz = input_ids.shape[0]
        spec_enabled = use_mtp_drafting and (temperature <= 0.0) and (bsz == 1) and (mtp_num_drafts > 0)

        prefill_out = self.forward(
            input_ids=input_ids,
            past_key_values=cache,
            use_cache=True,
            thinking_mode=mode,
            compute_mtp=False,
        )
        generated = input_ids.clone()
        total_loop_steps = float(prefill_out.loop_trace.halted_step_per_token.float().mean().item())
        target_forwards = 1
        mtp_proposed = 0
        mtp_accepted = 0

        def _sample(step_logits_2d: torch.Tensor) -> torch.Tensor:
            if temperature <= 0.0:
                return step_logits_2d.argmax(dim=-1, keepdim=True)
            probs = torch.softmax(step_logits_2d / temperature, dim=-1)
            return torch.multinomial(probs, num_samples=1)

        next_tok = _sample(prefill_out.logits[:, -1, :])
        last_hidden = prefill_out.coda_hidden_states[:, -1:, :]
        last_pos = torch.tensor([[input_ids.shape[1] - 1]], dtype=torch.long, device=input_ids.device)

        generated = torch.cat([generated, next_tok], dim=1)
        tokens_emitted = 1

        while tokens_emitted < max_new_tokens:
            if all(int(t) in stop_set for t in next_tok.reshape(-1).tolist()):
                break

            remaining = max_new_tokens - tokens_emitted
            eff_drafts = min(mtp_num_drafts, remaining - 1) if spec_enabled else 0

            if eff_drafts > 0:
                # 1. Self-draft K future tokens [d_1, ..., d_K] from (last_hidden, next_tok)
                draft_list = self.mtp.draft_tokens(
                    last_hidden=last_hidden,
                    first_verified_token=next_tok,
                    last_position_id=last_pos,
                    embed_tokens=self.embed_tokens,
                    lm_head=self.lm_head,
                    num_drafts=eff_drafts,
                )
                # 2. Verify [next_tok, d_1, ..., d_K] in ONE single batched target forward pass!
                cand_block = torch.cat([next_tok] + draft_list, dim=1)  # (1, 1 + K)
                prev_cache_len = cache.seq_length
                ver_out = self.forward(
                    input_ids=cand_block,
                    past_key_values=cache,
                    use_cache=True,
                    thinking_mode=mode,
                    compute_mtp=False,
                    record_speculative_steps=True,
                )
                target_forwards += 1
                total_loop_steps += float(ver_out.loop_trace.halted_step_per_token.float().mean().item())

                # Target greedy predictions at positions 0..K
                target_preds = ver_out.logits[0].argmax(dim=-1)  # (1 + K,)
                n_acc = 0
                hit_stop = False
                for k_i in range(eff_drafts):
                    mtp_proposed += 1
                    pred_k = int(target_preds[k_i].item())
                    draft_k = int(draft_list[k_i][0, 0].item())
                    if pred_k == draft_k:
                        mtp_accepted += 1
                        n_acc += 1
                        tok_t = draft_list[k_i]
                        generated = torch.cat([generated, tok_t], dim=1)
                        tokens_emitted += 1
                        if pred_k in stop_set or tokens_emitted >= max_new_tokens:
                            hit_stop = True
                            break
                    else:
                        break

                # Roll back cache to exact accepted prefix length (prev_cache_len + 1 + n_acc)
                cache.rollback_speculative_tail(prev_cache_len, accepted_new_tokens=1 + n_acc)

                if hit_stop or tokens_emitted >= max_new_tokens:
                    break

                # Bonus verified token from target model at index `n_acc` (always 100% exact!)
                bonus_tok = target_preds[n_acc].view(1, 1)
                generated = torch.cat([generated, bonus_tok], dim=1)
                tokens_emitted += 1
                next_tok = bonus_tok
                last_hidden = ver_out.coda_hidden_states[:, n_acc : n_acc + 1, :]
                last_pos = torch.tensor([[cache.seq_length - 1]], dtype=torch.long, device=input_ids.device)
            else:
                step_out = self.forward(
                    input_ids=next_tok,
                    past_key_values=cache,
                    use_cache=True,
                    thinking_mode=mode,
                    compute_mtp=False,
                )
                target_forwards += 1
                total_loop_steps += float(step_out.loop_trace.halted_step_per_token.float().mean().item())
                next_tok = _sample(step_out.logits[:, -1, :])
                last_hidden = step_out.coda_hidden_states[:, -1:, :]
                last_pos = torch.tensor([[cache.seq_length - 1]], dtype=torch.long, device=input_ids.device)
                generated = torch.cat([generated, next_tok], dim=1)
                tokens_emitted += 1

        telemetry = {
            "avg_loop_depth_T": round(total_loop_steps / max(target_forwards, 1), 3),
            "mtp_accept_rate": round(mtp_accepted / max(mtp_proposed, 1), 3) if mtp_proposed > 0 else 0.0,
            "target_forward_calls": float(target_forwards),
            "tokens_per_target_forward": round(tokens_emitted / max(target_forwards, 1), 3),
            "cached_seq_len": float(cache.seq_length),
        }
        return generated, telemetry
