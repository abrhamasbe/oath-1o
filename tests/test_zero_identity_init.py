"""Unit Test Suite 2: Zero-Identity Initialization, Backbone Surgery & 512K Memory Physics
(`test_zero_identity_init.py`).

Proves:
1. Step-0 `OathForCausalLM` (`T=1` / `none` mode) matches untouched `OathBackboneBaseline`
   within `< 1e-4` max absolute difference!
2. `strip_qwen35_vision_state_dict` and `strip_safetensors_directory` cleanly strip `visual.*`
   and multimodal projector tensors while preserving all hybrid layers, tied `embed_tokens`, and `mtp.*`.
3. `MemoryBudget512K.compute(OathConfig())` satisfies the strict 4 GB VRAM (`<= 3.6 GB`) +
   16 GB host RAM (`<= 10 GB` at 512K tokens) contract on Intel Arc A530M.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from oath.model.config import MemoryBudget512K, OathConfig, ThinkingMode
from oath.model.lora import inject_backbone_lora, merge_lora_weights_
from oath.model.oath_for_causal_lm import OathBackboneBaseline, OathForCausalLM
from oath.model.surgery import strip_qwen35_vision_state_dict, strip_safetensors_directory


def test_step0_oath_matches_untouched_qwen_within_1e4() -> None:
    torch.manual_seed(1234)
    cfg = OathConfig.tiny_fixture()
    model = OathForCausalLM(cfg).eval()
    baseline = OathBackboneBaseline(model).eval()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 12))
    with torch.no_grad():
        ref_logits = baseline(input_ids)
        oath_out = model(input_ids=input_ids, thinking_mode=ThinkingMode.NONE)
        max_abs_diff = float((oath_out.logits - ref_logits).abs().max().item())

        # Also verify zero-initialized rank-64 LoRA preserves exact step-0 logits AND merges cleanly
        inject_backbone_lora(model, r=8, lora_alpha=16, lora_dropout=0.0)
        lora_logits = model(input_ids=input_ids, thinking_mode=ThinkingMode.NONE).logits
        lora_diff = float((lora_logits - oath_out.logits).abs().max().item())
        merge_lora_weights_(model)
        merged_logits = model(input_ids=input_ids, thinking_mode=ThinkingMode.NONE).logits
        merged_diff = float((merged_logits - oath_out.logits).abs().max().item())

    assert max_abs_diff < 1e-4, f"Zero-identity init violated! max_abs_diff={max_abs_diff:.6e}"
    assert lora_diff < 1e-6, f"Zero-B LoRA perturbed step-0 output: {lora_diff:.6e}"
    assert merged_diff < 1e-6, f"LoRA merge perturbed output: {merged_diff:.6e}"


def test_surgery_strips_vision_and_retains_mtp(tmp_path: Path) -> None:
    raw_hf_state = {
        "visual.patch_embed.proj.weight": torch.randn(16, 3, 14, 14),
        "model.visual.merger.mlp.0.weight": torch.randn(32, 32),
        "multi_modal_projector.linear.weight": torch.randn(32, 32),
        "model.language_model.embed_tokens.weight": torch.randn(64, 32),
        "model.language_model.layers.0.input_layernorm.weight": torch.ones(32),
        "model.language_model.layers.9.input_layernorm.weight": torch.ones(32),
        "model.language_model.layers.26.input_layernorm.weight": torch.ones(32),
        "model.language_model.norm.weight": torch.ones(32),
        "mtp.fc.weight": torch.randn(32, 64),
        "lm_head.weight": torch.randn(64, 32),
    }
    clean_sd, report = strip_qwen35_vision_state_dict(raw_hf_state, tie_word_embeddings=True)
    assert report.stripped_tensor_count == 3
    assert report.retained_mtp_tensor_count == 1
    assert all("visual" not in k and "projector" not in k for k in clean_sd)
    assert "embed_tokens.weight" in clean_sd
    assert "lm_head.weight" not in clean_sd  # Tied duplicate dropped cleanly
    assert "layers.0.input_layernorm.weight" in clean_sd
    assert "mtp.fc.weight" in clean_sd
    assert report.prelude_param_count == 32
    assert report.recurrent_core_param_count == 32

    # Verify disk safetensors streaming surgery end-to-end
    in_dir = tmp_path / "raw_qwen35"
    out_dir = tmp_path / "stripped_oath"
    in_dir.mkdir()
    save_file(raw_hf_state, str(in_dir / "model.safetensors"))
    (in_dir / "config.json").write_text(
        json.dumps({"vision_config": {"depth": 24}, "text_config": {"hidden_size": 2560, "vocab_size": 248320}}),
        encoding="utf-8",
    )
    disk_rep = strip_safetensors_directory(in_dir, out_dir)
    assert disk_rep.stripped_tensor_count == 3
    saved_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert "vision_config" not in saved_cfg
    assert saved_cfg["model_type"] == "oath_1o"


def test_512k_4gb_vram_memory_budget() -> None:
    full_cfg = OathConfig()
    assert full_cfg.num_deltanet_layers == 24
    assert full_cfg.num_attention_layers == 8

    budget = MemoryBudget512K.compute(full_cfg, hot_vram_tokens=65536, total_context_tokens=524288)
    assert budget.fits_4gb_vram, f"4 GB VRAM budget exceeded: {budget}"
    assert budget.fits_16gb_ram, f"16 GB RAM 512K KV budget exceeded: {budget}"
    assert abs(budget.deltanet_states_fp16_mb - 25.17) < 0.05
    assert abs(budget.kv_bytes_per_token_q4_0 - 9216.0) < 1.0
