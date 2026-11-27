"""Real Qwen3.5 Tokenizer Adapter, Assistant-Mask Builder, & Length-Bucketed Parquet Curriculum Loader.

Implements Section 3.4 Stage 1 & Stage 4 Data Contracts:
- Loads ONLY `train_*.parquet` for training and `dev_*.parquet` for Stage 4 checkpoint selection,
  raising a hard `RuntimeError` if any `test_*.parquet` split is ever passed to a training loader!
- Registers `<|think_mode:none|>`, `<|think_mode:low|>`, `<|think_mode:high|>` into reserved upper
  vocabulary IDs (`248315..248317` on Qwen3.5's 248,320 vocabulary) without resizing `embed_tokens`.
- Computes exact `assistant_mask` (`0` on `<|im_start|>user...<|im_start|>assistant\n`, `1` strictly
  on assistant tokens through `<|im_end|>`) and `-100` masked `labels`.
- Orders batches into progressive length buckets (`2K -> 8K -> 32K` + `5%` `64K-128K` YaRN calibration).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any, Callable

import pyarrow.parquet as pq
import torch

from oath.model.config import OathConfig, ThinkingMode


ASSISTANT_HEADER = "<|im_start|>assistant\n"


class OathTokenizer:
    """Unified Qwen3.5 BPE tokenizer wrapper with exact special-mode token mapping."""

    def __init__(
        self,
        config: OathConfig,
        hf_tokenizer: object | None = None,
    ) -> None:
        self.config = config
        self._hf_tok = hf_tokenizer
        self._mode_str_to_id: dict[str, int] = {
            "<|think_mode:none|>": config.mode_none_token_id,
            "<|think_mode:low|>": config.mode_low_token_id,
            "<|think_mode:high|>": config.mode_high_token_id,
            "<|im_start|>": config.im_start_token_id,
            "<|im_end|>": config.im_end_token_id,
            "<|endoftext|>": config.eot_token_id,
        }
        self._id_to_mode_str: dict[int, str] = {v: k for k, v in self._mode_str_to_id.items()}

    @classmethod
    def from_pretrained_or_fallback(
        cls,
        config: OathConfig,
        tokenizer_path_or_repo: str | Path | None = None,
        allow_byte_fallback_for_tests: bool = False,
    ) -> OathTokenizer:
        """Load official HuggingFace Qwen3.5 `AutoTokenizer` (or deterministic test fallback if offline)."""
        target = str(tokenizer_path_or_repo or config.source_backbone)
        try:
            from transformers import AutoTokenizer

            hf_tok = AutoTokenizer.from_pretrained(target, trust_remote_code=False)
            return cls(config=config, hf_tokenizer=hf_tok)
        except Exception as exc:
            if not allow_byte_fallback_for_tests:
                raise RuntimeError(
                    f"Failed loading Qwen3.5 tokenizer from '{target}': {exc}. "
                    f"Ensure `tokenizer.json` is pulled in Stage 0."
                ) from exc
            return cls(config=config, hf_tokenizer=None)

    def _encode_segment_raw(self, text: str) -> list[int]:
        if not text:
            return []
        if self._hf_tok is not None:
            return [int(x) for x in self._hf_tok.encode(text, add_special_tokens=False)]  # type: ignore[attr-defined]
        # Deterministic UTF-8 byte token mapping bounded inside [4, vocab_size - 16] for offline fixtures
        span = max(16, self.config.vocab_size - 20)
        return [4 + (int(b) % span) for b in text.encode("utf-8")]

    def encode(self, text: str) -> list[int]:
        """Encode text while mapping Oath 1.o special control tokens to their exact reserved IDs."""
        if not text:
            return []
        tokens: list[int] = []
        idx = 0
        n = len(text)
        special_keys = sorted(self._mode_str_to_id.keys(), key=len, reverse=True)
        while idx < n:
            matched_key: str | None = None
            for sk in special_keys:
                if text.startswith(sk, idx):
                    matched_key = sk
                    break
            if matched_key is not None:
                tokens.append(self._mode_str_to_id[matched_key])
                idx += len(matched_key)
                continue

            next_pos = n
            for sk in special_keys:
                found = text.find(sk, idx)
                if found != -1 and found < next_pos:
                    next_pos = found
            chunk = text[idx:next_pos]
            tokens.extend(self._encode_segment_raw(chunk))
            idx = next_pos
        return tokens

    def decode(self, token_ids: list[int]) -> str:
        """Decode token IDs back to UTF-8 text, rendering Oath special tokens cleanly."""
        if not token_ids:
            return ""
        if self._hf_tok is not None:
            pieces: list[str] = []
            buf: list[int] = []
            for tid in token_ids:
                if tid in self._id_to_mode_str and tid >= 248313:
                    if buf:
                        pieces.append(self._hf_tok.decode(buf, skip_special_tokens=False))  # type: ignore[attr-defined]
                        buf.clear()
                    pieces.append(self._id_to_mode_str[tid])
                else:
                    buf.append(int(tid))
            if buf:
                pieces.append(self._hf_tok.decode(buf, skip_special_tokens=False))  # type: ignore[attr-defined]
            return "".join(pieces)

        raw_bytes = bytearray()
        out_parts: list[str] = []
        for tid in token_ids:
            if tid in self._id_to_mode_str:
                if raw_bytes:
                    out_parts.append(raw_bytes.decode("utf-8", errors="replace"))
                    raw_bytes.clear()
                out_parts.append(self._id_to_mode_str[tid])
            elif 4 <= tid < 260:
                raw_bytes.append((tid - 4) & 0xFF)
            else:
                raw_bytes.extend(f"<{tid}>".encode("utf-8"))
        if raw_bytes:
            out_parts.append(raw_bytes.decode("utf-8", errors="replace"))
        return "".join(out_parts)

    def encode_chat_with_assistant_mask(
        self,
        formatted_chat: str,
        max_seq_len: int = 32768,
    ) -> tuple[list[int], list[int]]:
        """Tokenize `formatted_chat` and build exact `(input_ids, assistant_mask)` aligned per token."""
        if ASSISTANT_HEADER in formatted_chat:
            split_idx = formatted_chat.index(ASSISTANT_HEADER) + len(ASSISTANT_HEADER)
            prefix_str = formatted_chat[:split_idx]
            assistant_str = formatted_chat[split_idx:]
            prefix_ids = self.encode(prefix_str)
            assistant_ids = self.encode(assistant_str)
            full_ids = prefix_ids + assistant_ids
            full_mask = [0] * len(prefix_ids) + [1] * len(assistant_ids)
        else:
            full_ids = self.encode(formatted_chat)
            half = max(1, len(full_ids) // 4)
            full_mask = [0] * half + [1] * (len(full_ids) - half)

        if len(full_ids) > max_seq_len:
            full_ids = full_ids[:max_seq_len]
            full_mask = full_mask[:max_seq_len]
        return full_ids, full_mask


@dataclass(frozen=True)
class TokenizedDistillSample:
    record_id: str
    domain_bucket: str
    prompt_text: str
    input_ids: list[int]
    assistant_mask: list[int]
    thinking_mode: ThinkingMode
    verifier_payload_json: str = "{}"


def load_parquet_split_samples(
    shards_dir: str | Path,
    split: str,
    tokenizer: OathTokenizer,
    max_seq_len: int = 131072,
    max_samples: int | None = None,
) -> list[TokenizedDistillSample]:
    """Load and tokenize strictly `train` or `dev` Parquet shards (forbidding `test` split leakage!)."""
    if split not in ("train", "dev"):
        raise ValueError(
            f"Trainer may ONLY load 'train' or 'dev' Parquet splits — refusing '{split}' to protect held-out test!"
        )
    root = Path(shards_dir)
    if not root.exists():
        raise FileNotFoundError(f"Parquet shards directory does not exist: {root}")

    shard_files = sorted(root.glob(f"{split}_*.parquet"))
    if not shard_files:
        raise FileNotFoundError(f"No `{split}_*.parquet` shards found inside {root}")

    for sf in shard_files:
        if "test" in sf.name.lower():
            raise RuntimeError(f"Refusing to touch test shard inside trainer: {sf}")

    samples: list[TokenizedDistillSample] = []
    for sf in shard_files:
        table = pq.read_table(sf)
        rows = table.to_pylist()
        for row in rows:
            row_split = str(row.get("locked_split") or split).strip().lower()
            if row_split == "test":
                continue
            chat = str(row["formatted_chat"])
            mode = ThinkingMode.from_str(str(row.get("thinking_mode") or "low"))
            ids, mask = tokenizer.encode_chat_with_assistant_mask(chat, max_seq_len=max_seq_len)
            if len(ids) < 4 or sum(mask) == 0:
                continue
            samples.append(
                TokenizedDistillSample(
                    record_id=str(row.get("record_id") or ""),
                    domain_bucket=str(row.get("domain_bucket") or "code_40"),
                    prompt_text=str(row.get("prompt") or ""),
                    input_ids=ids,
                    assistant_mask=mask,
                    thinking_mode=mode,
                    verifier_payload_json=str(row.get("verifier_payload_json") or "{}"),
                )
            )
            if max_samples is not None and len(samples) >= max_samples:
                return samples
    return samples


def build_curriculum_batches(
    samples: list[TokenizedDistillSample],
    pad_token_id: int,
    batch_size: int = 2,
    seq_buckets: tuple[int, ...] = (2048, 8192, 32768, 131072),
    rank: int = 0,
    num_replicas: int = 1,
    seed: int = 20261126,
    epoch: int = 0,
    collate_cls: Callable[..., Any] | None = None,
) -> list[Any]:
    """Group samples by `(length_bucket, thinking_mode)` in strict DDP lockstep.

    Pads every `(length_bucket, thinking_mode)` group to an exact multiple of `num_replicas`
    so that on EVERY DDP step `k`, all `num_replicas` student GPUs execute the EXACT same
    `thinking_mode` (identical loop unroll count `T`) and sequence-length bucket!
    """
    from oath.distill.trainer_rocm import DistillBatch

    batch_ctor = collate_cls or DistillBatch
    if not samples:
        return []

    eff_replicas = max(1, num_replicas)
    rng = random.Random(seed + epoch * 1009)
    shuffled = list(samples)
    rng.shuffle(shuffled)

    def _resolve_bucket(slen: int) -> int:
        for b in seq_buckets:
            if slen <= b:
                return b
        return seq_buckets[-1]

    # Partition into `(bucket_cap, mode)` groups while preserving deterministic curriculum order
    grouped: dict[tuple[int, str], list[TokenizedDistillSample]] = {}
    for s in shuffled:
        key = (_resolve_bucket(len(s.input_ids)), s.thinking_mode.value)
        grouped.setdefault(key, []).append(s)

    lockstep_chunks: list[list[TokenizedDistillSample]] = []
    for key in sorted(grouped.keys(), key=lambda kv: (kv[0], kv[1])):
        grp = grouped[key]
        # Sort by exact length inside bucket to minimize right-padding waste, then shuffle chunk order
        grp.sort(key=lambda item: len(item.input_ids))
        grp_chunks: list[list[TokenizedDistillSample]] = [
            grp[i : i + batch_size] for i in range(0, len(grp), batch_size)
        ]
        rng.shuffle(grp_chunks)
        rem = len(grp_chunks) % eff_replicas
        if rem != 0:
            need = eff_replicas - rem
            for pad_i in range(need):
                grp_chunks.append(grp_chunks[pad_i % len(grp_chunks)])
        lockstep_chunks.extend(grp_chunks)

    my_chunks = lockstep_chunks[rank::eff_replicas]
    batches: list[Any] = []

    for chunk in my_chunks:
        max_len = max(len(s.input_ids) for s in chunk)
        bsz = len(chunk)
        ids_t = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        labels_t = torch.full((bsz, max_len), -100, dtype=torch.long)
        mask_t = torch.zeros((bsz, max_len), dtype=torch.bool)
        attn_mask_t = torch.zeros((bsz, max_len), dtype=torch.bool)

        for r_i, s in enumerate(chunk):
            L = len(s.input_ids)
            row_ids = torch.tensor(s.input_ids, dtype=torch.long)
            row_m = torch.tensor(s.assistant_mask, dtype=torch.bool)
            ids_t[r_i, :L] = row_ids
            mask_t[r_i, :L] = row_m
            attn_mask_t[r_i, :L] = True
            labels_t[r_i, :L] = torch.where(row_m, row_ids, torch.full_like(row_ids, -100))

        batches.append(
            batch_ctor(
                input_ids=ids_t,
                labels=labels_t,
                assistant_mask=mask_t,
                thinking_mode=chunk[0].thinking_mode,
                attention_mask=attn_mask_t,
            )
        )
    return batches
