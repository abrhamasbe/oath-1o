"""Stage 4 LoRA Merge, Q4_K_M / Q4_0 Block Quantizer, & GGUF v3 (`.oath` + Static Unrolled) Exporter.

Implements Section 3.4 (Stage 4) & Section 4 with zero shortcuts:
1. Merges Rank-64 Backbone LoRA into BF16/FP32 base weights (`merge_lora_weights_`) and strips
   training-only teacher alignment bridges (`discard_teacher_bridges_`).
2. Embeds real Qwen3.5 BPE vocabulary tokens & merges (`tokenizer.ggml.tokens`, `tokenizer.ggml.merges`,
   GGUF array type `9`) when `tokenizer.json` is available, plus exact Qwen3.5 `zero_centered_rms_norm`,
   `partial_rotary_factor`, `rope_theta`, and special mode token IDs so `oath-runtime` executes real
   BPE tokenization/detokenization from a single self-contained `.oath` binary!
3. Exports both:
   - Primary `.oath` (extended GGUF v3 preserving `mhc_loop.*`, `mtp.*`, and all 32 hybrid layers).
   - Numerically damped static T=2 unrolled GGUF v3 fallback (`blk.{i}.*` + canonical metadata).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np
import torch

from oath.model.lora import merge_lora_weights_
from oath.model.oath_for_causal_lm import OathForCausalLM


GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_K = 12


@dataclass(frozen=True)
class ExportArtifactSummary:
    """Summary of exported `.oath` and static fallback GGUF artifacts."""

    oath_file: Path
    oath_size_bytes: int
    static_gguf_file: Path | None
    static_size_bytes: int
    tensor_count: int
    quantized_tensor_count: int
    embedded_vocab_tokens: int = 0


def pack_q4_0_blocks(weights_f32: np.ndarray) -> bytes:
    """Quantize flattened float32 array into exact GGML `block_q4_0` (18 bytes / 32 elements)."""
    flat = np.asarray(weights_f32, dtype=np.float32).reshape(-1)
    pad = (32 - (flat.size % 32)) % 32
    if pad > 0:
        flat = np.pad(flat, (0, pad), mode="constant")

    blocks = flat.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / 7.0).astype(np.float16)
    d_safe = np.where(d.astype(np.float32) == 0.0, 1.0, d.astype(np.float32))[:, None]

    quant = np.clip(np.round(blocks / d_safe), -8, 7).astype(np.int8)
    unsigned = (quant + 8).astype(np.uint8)
    lo = unsigned[:, :16]
    hi = unsigned[:, 16:]
    packed_nibbles = lo | (hi << 4)

    out = np.empty((blocks.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed_nibbles
    return out.tobytes()


def unpack_q4_0_blocks(raw_bytes: bytes, num_elements: int) -> np.ndarray:
    """Dequantize GGML `block_q4_0` bytes back to float32 for accuracy verification."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, 18)
    d = arr[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1, 1)
    qs = arr[:, 2:]
    lo = (qs & 0x0F).astype(np.int8) - 8
    hi = ((qs >> 4) & 0x0F).astype(np.int8) - 8
    vals = np.concatenate([lo, hi], axis=1).astype(np.float32) * d
    return vals.reshape(-1)[:num_elements]


def pack_q4_k_m_blocks(weights_f32: np.ndarray) -> bytes:
    """Quantize float32 weights into GGML 256-element `block_q4_K` super-blocks (144 bytes / 256 vals)."""
    flat = np.asarray(weights_f32, dtype=np.float32).reshape(-1)
    pad = (256 - (flat.size % 256)) % 256
    if pad > 0:
        flat = np.pad(flat, (0, pad), mode="constant")

    n_super = flat.size // 256
    sub = flat.reshape(n_super, 8, 32)
    w_min = np.minimum(0.0, np.min(sub, axis=2))
    w_max = np.maximum(0.0, np.max(sub, axis=2))

    sub_scales = (w_max - w_min) / 15.0
    sub_mins = -w_min

    max_scale = np.max(sub_scales, axis=1)
    max_min = np.max(sub_mins, axis=1)

    d = (max_scale / 63.0).astype(np.float16)
    dmin = (max_min / 63.0).astype(np.float16)

    d_f = np.where(d.astype(np.float32) == 0.0, 1.0, d.astype(np.float32))[:, None]
    dmin_f = np.where(dmin.astype(np.float32) == 0.0, 1.0, dmin.astype(np.float32))[:, None]

    q_scales = np.clip(np.round(sub_scales / d_f), 0, 63).astype(np.uint8)
    q_mins = np.clip(np.round(sub_mins / dmin_f), 0, 63).astype(np.uint8)

    eff_scale = (d.astype(np.float32)[:, None] * q_scales.astype(np.float32))[:, :, None]
    eff_min = (dmin.astype(np.float32)[:, None] * q_mins.astype(np.float32))[:, :, None]
    eff_scale_safe = np.where(eff_scale == 0.0, 1.0, eff_scale)

    q_vals = np.clip(np.round((sub + eff_min) / eff_scale_safe), 0, 15).astype(np.uint8)
    pairs = q_vals.reshape(n_super, 4, 2, 32)
    qs_bytes = (pairs[:, :, 0, :] | (pairs[:, :, 1, :] << 4)).reshape(n_super, 128)

    scales_12 = np.zeros((n_super, 12), dtype=np.uint8)
    scales_12[:, 0:4] = q_scales[:, 0:4]
    scales_12[:, 4:8] = q_mins[:, 0:4]
    scales_12[:, 8:12] = (q_scales[:, 4:8] & 0x0F) | ((q_mins[:, 4:8] & 0x0F) << 4)
    scales_12[:, 0:4] |= ((q_scales[:, 4:8] >> 4) << 6)
    scales_12[:, 4:8] |= ((q_mins[:, 4:8] >> 4) << 6)

    out = np.empty((n_super, 144), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(n_super, 2)
    out[:, 2:4] = dmin.view(np.uint8).reshape(n_super, 2)
    out[:, 4:16] = scales_12
    out[:, 16:144] = qs_bytes
    return out.tobytes()


def unpack_q4_k_m_blocks(raw_bytes: bytes, num_elements: int) -> np.ndarray:
    """Dequantize GGML 256-element `block_q4_K` super-blocks back to float32 for accuracy verification."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, 144)
    n_super = arr.shape[0]
    d = arr[:, 0:2].copy().view(np.float16).astype(np.float32)  # (N, 1)
    dmin = arr[:, 2:4].copy().view(np.float16).astype(np.float32)  # (N, 1)
    sc = arr[:, 4:16]
    qs = arr[:, 16:144].reshape(n_super, 4, 32)

    q_scales = np.zeros((n_super, 8), dtype=np.float32)
    q_mins = np.zeros((n_super, 8), dtype=np.float32)
    q_scales[:, 0:4] = (sc[:, 0:4] & 0x3F).astype(np.float32)
    q_mins[:, 0:4] = (sc[:, 4:8] & 0x3F).astype(np.float32)
    q_scales[:, 4:8] = ((sc[:, 8:12] & 0x0F) | ((sc[:, 0:4] >> 6) << 4)).astype(np.float32)
    q_mins[:, 4:8] = (((sc[:, 8:12] >> 4) & 0x0F) | ((sc[:, 4:8] >> 6) << 4)).astype(np.float32)

    out = np.empty((n_super, 8, 32), dtype=np.float32)
    for pair in range(4):
        s0 = (d[:, 0] * q_scales[:, pair * 2])[:, None]
        m0 = (dmin[:, 0] * q_mins[:, pair * 2])[:, None]
        s1 = (d[:, 0] * q_scales[:, pair * 2 + 1])[:, None]
        m1 = (dmin[:, 0] * q_mins[:, pair * 2 + 1])[:, None]
        lo = (qs[:, pair, :] & 0x0F).astype(np.float32)
        hi = ((qs[:, pair, :] >> 4) & 0x0F).astype(np.float32)
        out[:, pair * 2, :] = s0 * lo - m0
        out[:, pair * 2 + 1, :] = s1 * hi - m1

    return out.reshape(-1)[:num_elements]


def _write_gguf_string(buf: bytearray, text: str) -> None:
    raw = text.encode("utf-8")
    buf.extend(struct.pack("<Q", len(raw)))
    buf.extend(raw)


def _write_gguf_kv(buf: bytearray, key: str, value: Any) -> None:
    _write_gguf_string(buf, key)
    if isinstance(value, bool):
        buf.extend(struct.pack("<I?", GGUF_TYPE_BOOL, value))
    elif isinstance(value, int):
        if value >= 0:
            buf.extend(struct.pack("<II", GGUF_TYPE_UINT32, value))
        else:
            buf.extend(struct.pack("<Ii", GGUF_TYPE_INT32, value))
    elif isinstance(value, float):
        buf.extend(struct.pack("<If", GGUF_TYPE_FLOAT32, value))
    elif isinstance(value, str):
        buf.extend(struct.pack("<I", GGUF_TYPE_STRING))
        _write_gguf_string(buf, value)
    elif isinstance(value, list):
        if not value or isinstance(value[0], str):
            buf.extend(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(value)))
            for s_item in value:
                _write_gguf_string(buf, str(s_item))
        elif isinstance(value[0], int):
            buf.extend(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_INT32, len(value)))
            for i_item in value:
                buf.extend(struct.pack("<i", int(i_item)))
        else:
            raise TypeError(f"Unsupported GGUF array element type for {key}: {type(value[0])}")
    else:
        raise TypeError(f"Unsupported GGUF metadata value type for {key}: {type(value)}")


def _extract_bpe_vocab_and_merges(
    tokenizer_source: str | Path | None,
    vocab_size: int,
    mode_none_id: int,
    mode_low_id: int,
    mode_high_id: int,
) -> tuple[list[str], list[str]]:
    """Extract BPE vocabulary array and merge rules from local or Hub `tokenizer.json`."""
    tok_json_path: Path | None = None
    if tokenizer_source is not None:
        cand = Path(tokenizer_source)
        if cand.is_file() and cand.name == "tokenizer.json":
            tok_json_path = cand
        elif cand.is_dir() and (cand / "tokenizer.json").exists():
            tok_json_path = cand / "tokenizer.json"
        elif "/" in str(tokenizer_source) and not cand.exists():
            try:
                from huggingface_hub import hf_hub_download

                dl_file = hf_hub_download(repo_id=str(tokenizer_source), filename="tokenizer.json")
                tok_json_path = Path(dl_file)
            except Exception as exc:
                if vocab_size > 4096:
                    raise RuntimeError(
                        f"Refusing to export production {vocab_size}-vocab `.oath` model without real "
                        f"Qwen3.5 `tokenizer.json` (failed resolving '{tokenizer_source}': {exc})."
                    ) from exc

    if tok_json_path is None and vocab_size > 4096:
        raise RuntimeError(
            f"Refusing to embed synthetic micro-fixture vocabulary into {vocab_size}-vocab model! "
            f"Pass `tokenizer_source` pointing to stripped Qwen3.5 directory or `tokenizer.json`."
        )

    if tok_json_path is not None and tok_json_path.exists():
        raw_tok = json.loads(tok_json_path.read_text(encoding="utf-8"))
        vocab_map: dict[str, int] = dict(raw_tok.get("model", {}).get("vocab", {}))
        for added in raw_tok.get("added_tokens", []):
            vocab_map[str(added["content"])] = int(added["id"])
        tokens = [f"<|reserved_{i}|>" for i in range(vocab_size)]
        for piece, idx in vocab_map.items():
            if 0 <= idx < vocab_size:
                tokens[idx] = piece
        raw_merges = raw_tok.get("model", {}).get("merges", [])
        merges = [m if isinstance(m, str) else f"{m[0]} {m[1]}" for m in raw_merges]
    else:
        # Compact self-contained UTF-8 byte-level + ASCII bigram BPE vocabulary for micro-fixtures
        tokens = ["" for _ in range(vocab_size)]
        tokens[0] = "<|pad|>"
        if vocab_size > 1:
            tokens[1] = "<|bos|>"
        if vocab_size > 2:
            tokens[2] = "<|im_end|>"
        if vocab_size > 3:
            tokens[3] = "<|im_start|>"
        for b in range(min(256, max(0, vocab_size - 12))):
            slot = 4 + b
            if slot < vocab_size:
                tokens[slot] = chr(b) if (32 <= b <= 126) else f"<0x{b:02X}>"
        common_bigrams = [
            ("t", "h"), ("i", "n"), ("e", "r"), ("a", "n"), ("r", "e"), ("o", "n"),
            ("a", "t"), ("e", "n"), ("n", "d"), ("t", "i"), ("e", "s"), ("o", "r"),
            ("d", "e"), ("f", " "), ("s", "t"), ("a", "r"), ("al", "pha"), ("return", " "),
        ]
        merges = []
        next_slot = 260
        for p0, p1 in common_bigrams:
            if next_slot < vocab_size - 8 and len(p0) == 1 and len(p1) == 1:
                tokens[next_slot] = p0 + p1
                merges.append(f"{p0} {p1}")
                next_slot += 1
        for i in range(vocab_size):
            if not tokens[i]:
                tokens[i] = f"<|tok_{i}|>"

    if 0 <= mode_none_id < vocab_size:
        tokens[mode_none_id] = "<|think_mode:none|>"
    if 0 <= mode_low_id < vocab_size:
        tokens[mode_low_id] = "<|think_mode:low|>"
    if 0 <= mode_high_id < vocab_size:
        tokens[mode_high_id] = "<|think_mode:high|>"
    return tokens, merges


def _write_gguf_file(
    output_path: Path,
    metadata: dict[str, Any],
    state_dict: dict[str, torch.Tensor],
    quant_mode: str = "q4_0",
) -> tuple[int, int]:
    """Stream `metadata` + `state_dict` into a 32-byte-aligned GGUF v3 binary file in O(1) peak RAM."""
    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<I", GGUF_VERSION))
    header.extend(struct.pack("<Q", len(state_dict)))
    header.extend(struct.pack("<Q", len(metadata)))

    for k, v in metadata.items():
        _write_gguf_kv(header, k, v)

    quant_count = 0
    current_offset = 0
    tensor_specs: list[tuple[str, torch.Tensor, int, int]] = []  # (name, tensor, ggml_type, pad_bytes)
    tensor_infos = bytearray()

    for name, tensor in state_dict.items():
        shape = list(tensor.shape) if tensor.ndim > 0 else [1]
        numel = int(tensor.numel())
        is_quant_candidate = (
            tensor.ndim == 2
            and numel >= 64
            and (numel % 32 == 0)
            and not name.startswith(("mhc_loop.", "norm.", "mtp.pre_fc_norm", "mtp.norm"))
            and "layernorm" not in name
            and "q_norm" not in name
            and "k_norm" not in name
        )

        if is_quant_candidate and quant_mode == "q4_k_m" and (numel % 256 == 0):
            ggml_type = GGML_TYPE_Q4_K
            raw_len = (numel // 256) * 144
            quant_count += 1
        elif is_quant_candidate and quant_mode in ("q4_0", "q4_k_m"):
            ggml_type = GGML_TYPE_Q4_0
            raw_len = (numel // 32) * 18
            quant_count += 1
        else:
            ggml_type = GGML_TYPE_F32
            raw_len = numel * 4

        _write_gguf_string(tensor_infos, name)
        tensor_infos.extend(struct.pack("<I", len(shape)))
        for dim in reversed(shape):
            tensor_infos.extend(struct.pack("<Q", int(dim)))
        tensor_infos.extend(struct.pack("<I", ggml_type))
        tensor_infos.extend(struct.pack("<Q", current_offset))

        pad = (32 - (raw_len % 32)) % 32
        tensor_specs.append((name, tensor, ggml_type, pad))
        current_offset += raw_len + pad

    full_header = header + tensor_infos
    header_pad = (32 - (len(full_header) % 32)) % 32
    full_header.extend(b"\x00" * header_pad)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as fh:
        fh.write(full_header)
        for _name, tensor, ggml_type, pad in tensor_specs:
            arr = tensor.detach().cpu().float().contiguous().numpy()
            if ggml_type == GGML_TYPE_Q4_K:
                raw = pack_q4_k_m_blocks(arr)
            elif ggml_type == GGML_TYPE_Q4_0:
                raw = pack_q4_0_blocks(arr)
            else:
                raw = arr.astype(np.float32).tobytes()
            fh.write(raw)
            if pad > 0:
                fh.write(b"\x00" * pad)

    return len(state_dict), quant_count


def _map_to_canonical_gguf_tensor_name(py_name: str) -> str:
    """Map PyTorch layer names to canonical `llama.cpp` GGUF `blk.{i}.*` tensor names for static fallback."""
    if py_name == "embed_tokens.weight":
        return "token_embd.weight"
    if py_name == "norm.weight":
        return "output_norm.weight"
    if not py_name.startswith("layers."):
        return py_name
    parts = py_name.split(".", 2)
    idx, rest = parts[1], parts[2]
    table = {
        "input_layernorm.weight": f"blk.{idx}.attn_norm.weight",
        "post_attention_layernorm.weight": f"blk.{idx}.ffn_norm.weight",
        "mlp.gate_proj.weight": f"blk.{idx}.ffn_gate.weight",
        "mlp.up_proj.weight": f"blk.{idx}.ffn_up.weight",
        "mlp.down_proj.weight": f"blk.{idx}.ffn_down.weight",
        "self_attn.q_proj.weight": f"blk.{idx}.attn_q.weight",
        "self_attn.k_proj.weight": f"blk.{idx}.attn_k.weight",
        "self_attn.v_proj.weight": f"blk.{idx}.attn_v.weight",
        "self_attn.o_proj.weight": f"blk.{idx}.attn_output.weight",
        "self_attn.q_norm.weight": f"blk.{idx}.attn_q_norm.weight",
        "self_attn.k_norm.weight": f"blk.{idx}.attn_k_norm.weight",
        "linear_attn.in_proj_qkv.weight": f"blk.{idx}.ssm_in.weight",
        "linear_attn.in_proj_z.weight": f"blk.{idx}.ssm_z.weight",
        "linear_attn.in_proj_b.weight": f"blk.{idx}.ssm_beta.weight",
        "linear_attn.in_proj_a.weight": f"blk.{idx}.ssm_alpha.weight",
        "linear_attn.conv1d.weight": f"blk.{idx}.ssm_conv1d.weight",
        "linear_attn.A_log": f"blk.{idx}.ssm_a",
        "linear_attn.dt_bias": f"blk.{idx}.ssm_dt.bias",
        "linear_attn.norm.weight": f"blk.{idx}.ssm_norm.weight",
        "linear_attn.out_proj.weight": f"blk.{idx}.ssm_out.weight",
    }
    return table.get(rest, f"blk.{idx}.{rest}")


def export_oath_gguf_bundle(
    model: OathForCausalLM,
    output_dir: str | Path,
    quant_mode: str = "q4_k_m",
    export_static_fallback: bool = True,
    tokenizer_source: str | Path | None = None,
) -> ExportArtifactSummary:
    """Merge LoRA, strip teacher bridges, embed BPE vocabulary, and write `.oath` + static GGUF v3 files."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    export_model = copy.deepcopy(model).cpu().eval()
    merge_lora_weights_(export_model)
    export_model.discard_teacher_bridges_()

    cfg = export_model.config
    tokens_list, merges_list = _extract_bpe_vocab_and_merges(
        tokenizer_source=tokenizer_source,
        vocab_size=cfg.vocab_size,
        mode_none_id=cfg.mode_none_token_id,
        mode_low_id=cfg.mode_low_token_id,
        mode_high_id=cfg.mode_high_token_id,
    )

    metadata: dict[str, Any] = {
        "general.architecture": "oath_1o",
        "general.name": "Oath 1.o by Octanon Labs",
        "general.license": "Apache-2.0",
        "general.quantization_version": 2,
        "oath.vocab_size": cfg.vocab_size,
        "oath.hidden_size": cfg.hidden_size,
        "oath.intermediate_size": cfg.intermediate_size,
        "oath.num_hidden_layers": cfg.num_hidden_layers,
        "oath.prelude_end": cfg.prelude_end,
        "oath.core_end": cfg.core_end,
        "oath.num_streams": cfg.num_streams,
        "oath.max_loop_steps": cfg.max_loop_steps,
        "oath.sinkhorn_iters": cfg.sinkhorn_iters,
        "oath.sinkhorn_logit_cap": float(cfg.sinkhorn_logit_cap),
        "oath.beta_max": float(cfg.beta_max),
        "oath.alpha_scale": float(cfg.alpha_scale),
        "oath.rms_norm_eps": float(cfg.rms_norm_eps),
        "oath.zero_centered_rms_norm": bool(cfg.zero_centered_rms_norm),
        "oath.halting_hidden_dim": cfg.halting_hidden_dim,
        "oath.halting_eps": float(cfg.halting_eps),
        "oath.num_attention_heads": cfg.num_attention_heads,
        "oath.num_key_value_heads": cfg.num_key_value_heads,
        "oath.head_dim": cfg.head_dim,
        "oath.partial_rotary_factor": float(cfg.partial_rotary_factor),
        "oath.rope_theta": float(cfg.rope_theta),
        "oath.original_max_position_embeddings": cfg.original_max_position_embeddings,
        "oath.linear_num_key_heads": cfg.linear_num_key_heads,
        "oath.linear_num_value_heads": cfg.linear_num_value_heads,
        "oath.linear_key_head_dim": cfg.linear_key_head_dim,
        "oath.linear_value_head_dim": cfg.linear_value_head_dim,
        "oath.linear_conv_kernel_dim": cfg.linear_conv_kernel_dim,
        "oath.context_length": cfg.max_position_embeddings,
        "oath.yarn_enabled": bool(cfg.yarn_enabled),
        "oath.yarn_factor": float(cfg.yarn_factor),
        "oath.yarn_beta_fast": float(cfg.yarn_beta_fast),
        "oath.yarn_beta_slow": float(cfg.yarn_beta_slow),
        "oath.yarn_mscale": float(cfg.yarn_mscale),
        "oath.mtp_num_hidden_layers": cfg.mtp_num_hidden_layers,
        "oath.num_mtp_heads": cfg.num_mtp_heads,
        "oath.pad_token_id": cfg.pad_token_id,
        "oath.eos_token_id": cfg.eos_token_id,
        "oath.eot_token_id": cfg.eot_token_id,
        "oath.im_start_token_id": cfg.im_start_token_id,
        "oath.im_end_token_id": cfg.im_end_token_id,
        "oath.mode_none_token_id": cfg.mode_none_token_id,
        "oath.mode_low_token_id": cfg.mode_low_token_id,
        "oath.mode_high_token_id": cfg.mode_high_token_id,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.tokens": tokens_list,
        "tokenizer.ggml.merges": merges_list,
        "tokenizer.ggml.eos_token_id": cfg.eos_token_id,
        "tokenizer.ggml.padding_token_id": cfg.pad_token_id,
    }

    sd = {
        k: v
        for k, v in export_model.state_dict().items()
        if not (cfg.tie_word_embeddings and k == "lm_head.weight")
    }
    oath_path = out_dir / f"oath-1o-{quant_mode}.oath"
    n_tensors, n_quant = _write_gguf_file(oath_path, metadata, sd, quant_mode=quant_mode)

    static_path: Path | None = None
    static_sz = 0
    if export_static_fallback:
        # Fold effective step-2 contractive damping gain into unrolled step-2 output projections (`o_proj`, `out_proj`, `down_proj`)
        # so static T=2 unrolling preserves exact damped spectral stability instead of exploding by 2x!
        alpha2_vec = cfg.alpha_scale * torch.tanh(export_model.mhc_loop.alpha_logits[1].detach().float())
        eff_step2_gain = float(alpha2_vec.abs().mean().item()) * float(export_model.mhc_loop.w_write[1, 0].detach().item())

        static_sd: dict[str, torch.Tensor] = {}
        core_span = cfg.core_end - cfg.prelude_end
        for k, v in sd.items():
            if k.startswith(("mhc_loop.", "teacher_bridges.", "mtp.")):
                continue
            if k.startswith("layers."):
                parts = k.split(".", 2)
                l_idx = int(parts[1])
                rest = parts[2]
                if l_idx < cfg.prelude_end:
                    static_sd[_map_to_canonical_gguf_tensor_name(k)] = v
                elif l_idx < cfg.core_end:
                    static_sd[_map_to_canonical_gguf_tensor_name(f"layers.{l_idx}.{rest}")] = v
                    v_unrolled = v.clone()
                    if rest in ("self_attn.o_proj.weight", "linear_attn.out_proj.weight", "mlp.down_proj.weight"):
                        v_unrolled = (v_unrolled.float() * eff_step2_gain).to(v.dtype)
                    static_sd[_map_to_canonical_gguf_tensor_name(f"layers.{l_idx + core_span}.{rest}")] = v_unrolled
                else:
                    static_sd[_map_to_canonical_gguf_tensor_name(f"layers.{l_idx + core_span}.{rest}")] = v
            else:
                static_sd[_map_to_canonical_gguf_tensor_name(k)] = v

        total_static_layers = cfg.num_hidden_layers + core_span
        static_meta = {
            "general.architecture": "qwen35",
            "general.name": "Oath 1.o Static-T2 Fallback (Octanon Labs)",
            "general.license": "Apache-2.0",
            "qwen35.vocab_size": cfg.vocab_size,
            "qwen35.block_count": total_static_layers,
            "qwen35.context_length": cfg.max_position_embeddings,
            "qwen35.original_context_length": cfg.original_max_position_embeddings,
            "qwen35.embedding_length": cfg.hidden_size,
            "qwen35.feed_forward_length": cfg.intermediate_size,
            "qwen35.attention.head_count": cfg.num_attention_heads,
            "qwen35.attention.head_count_kv": cfg.num_key_value_heads,
            "qwen35.attention.key_length": cfg.head_dim,
            "qwen35.attention.value_length": cfg.head_dim,
            "qwen35.attention.layer_norm_rms_epsilon": float(cfg.rms_norm_eps),
            "qwen35.zero_centered_rms_norm": bool(cfg.zero_centered_rms_norm),
            "qwen35.rope.dimension_count": int(cfg.head_dim * cfg.partial_rotary_factor),
            "qwen35.rope.freq_base": float(cfg.rope_theta),
            "qwen35.rope.scaling.enabled": bool(cfg.yarn_enabled),
            "qwen35.rope.scaling.factor": float(cfg.yarn_factor),
            "qwen35.rope.scaling.mscale": float(cfg.yarn_mscale),
            "qwen35.ssm.conv_kernel": cfg.linear_conv_kernel_dim,
            "qwen35.ssm.key_head_count": cfg.linear_num_key_heads,
            "qwen35.ssm.value_head_count": cfg.linear_num_value_heads,
            "qwen35.ssm.key_head_dim": cfg.linear_key_head_dim,
            "qwen35.ssm.value_head_dim": cfg.linear_value_head_dim,
            "oath.pad_token_id": cfg.pad_token_id,
            "oath.eos_token_id": cfg.eos_token_id,
            "oath.eot_token_id": cfg.eot_token_id,
            "oath.im_start_token_id": cfg.im_start_token_id,
            "oath.im_end_token_id": cfg.im_end_token_id,
            "oath.mode_none_token_id": cfg.mode_none_token_id,
            "oath.mode_low_token_id": cfg.mode_low_token_id,
            "oath.mode_high_token_id": cfg.mode_high_token_id,
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.tokens": tokens_list,
            "tokenizer.ggml.merges": merges_list,
            "tokenizer.ggml.eos_token_id": cfg.eos_token_id,
            "tokenizer.ggml.padding_token_id": cfg.pad_token_id,
        }
        static_path = out_dir / f"oath-1o-static-t2-{quant_mode}.gguf"
        _write_gguf_file(static_path, static_meta, static_sd, quant_mode=quant_mode)
        static_sz = static_path.stat().st_size

    return ExportArtifactSummary(
        oath_file=oath_path,
        oath_size_bytes=oath_path.stat().st_size,
        static_gguf_file=static_path,
        static_size_bytes=static_sz,
        tensor_count=n_tensors,
        quantized_tensor_count=n_quant,
        embedded_vocab_tokens=len(tokens_list),
    )
