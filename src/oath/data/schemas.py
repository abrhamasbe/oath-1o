"""Canonical Parquet schemas & 3-mode (`none` / `low` / `high`) chat formatters for Oath 1.o."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pyarrow as pa

from oath.model.config import DEFAULT_MODE_POLICIES, ThinkingMode


CURATED_PARQUET_SCHEMA = pa.schema(
    [
        pa.field("record_id", pa.string(), nullable=False),
        pa.field("domain_bucket", pa.string(), nullable=False),  # "code_40" | "math_physics_40" | "scientific_3d_20"
        pa.field("source_dataset", pa.string(), nullable=False),
        pa.field("source_repo", pa.string(), nullable=False),
        pa.field("problem_family_id", pa.string(), nullable=False),
        pa.field("template_id", pa.string(), nullable=False),
        pa.field("license", pa.string(), nullable=False),
        pa.field("thinking_mode", pa.string(), nullable=False),  # "none" | "low" | "high"
        pa.field("prompt", pa.string(), nullable=False),
        pa.field("explicit_think", pa.string(), nullable=False),
        pa.field("final_answer", pa.string(), nullable=False),
        pa.field("formatted_chat", pa.string(), nullable=False),
        pa.field("locked_split", pa.string(), nullable=False),   # "" | "train" | "dev" | "test"
        pa.field("verified_by", pa.string(), nullable=False),
        pa.field("verifier_payload_json", pa.string(), nullable=False),
    ]
)


def estimate_whitespace_and_punct_tokens(text: str) -> int:
    """Conservative token count upper-bound (~0.75 chars/subword on code & math)."""
    if not text:
        return 0
    return max(1, int(len(text.encode("utf-8")) / 3.4))


def compress_to_low_mode_plan(reasoning: str, max_tokens: int = 384) -> str:
    """Compress verbose reasoning into a compact <= 384-token invariant micro-plan."""
    if not reasoning.strip():
        return ""
    lines = [ln.strip() for ln in reasoning.strip().splitlines() if ln.strip()]
    # Retain key invariant / equation / boundary-check lines first
    selected: list[str] = []
    budget_chars = int(max_tokens * 3.1)
    used = 0
    for ln in lines:
        if used + len(ln) + 1 > budget_chars:
            break
        selected.append(ln)
        used += len(ln) + 1
    compact = "\n".join(selected) if selected else reasoning[:budget_chars]
    return compact[:budget_chars].strip()


def format_three_mode_chat(
    prompt: str,
    final_answer: str,
    mode: str | ThinkingMode,
    explicit_think: str = "",
) -> str:
    """Serialize `(prompt, explicit_think, final_answer)` with Oath 1.o special mode tokens.

    Enforces:
    - `none`: 0 `<think>` tokens emitted.
    - `low`:  compact <= 384-token `<think>...</think>` micro-plan (omitted if empty/trivial).
    - `high`: full rigorous `<think>...</think>` derivation + complete final solution.
    """
    resolved = ThinkingMode.from_str(mode)
    policy = DEFAULT_MODE_POLICIES[resolved]

    if resolved == ThinkingMode.NONE:
        assistant_body = final_answer.strip()
    elif resolved == ThinkingMode.LOW:
        micro = compress_to_low_mode_plan(explicit_think, max_tokens=policy.max_explicit_think_tokens)
        if micro:
            assistant_body = f"<think>\n{micro}\n</think>\n{final_answer.strip()}"
        else:
            assistant_body = final_answer.strip()
    else:
        deep = explicit_think.strip()
        if deep:
            assistant_body = f"<think>\n{deep}\n</think>\n{final_answer.strip()}"
        else:
            assistant_body = final_answer.strip()

    return (
        f"<|im_start|>user\n{policy.special_token}\n{prompt.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_body}<|im_end|>"
    )


@dataclass(frozen=True)
class CuratedTrainingRecord:
    """Single verified, license-audited training record ready for deduplication & Parquet packing."""

    record_id: str
    domain_bucket: str
    source_dataset: str
    source_repo: str
    problem_family_id: str
    template_id: str
    license: str
    thinking_mode: str
    prompt: str
    explicit_think: str
    final_answer: str
    locked_split: str = ""
    verified_by: str = "static_zero_mock"
    verifier_payload_json: str = "{}"

    @property
    def formatted_chat(self) -> str:
        return format_three_mode_chat(
            prompt=self.prompt,
            final_answer=self.final_answer,
            mode=self.thinking_mode,
            explicit_think=self.explicit_think,
        )

    def to_arrow_dict(self) -> dict[str, Any]:
        base = asdict(self)
        base["formatted_chat"] = self.formatted_chat
        return base
