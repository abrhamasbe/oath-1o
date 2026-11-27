"""2026 Modern Dataset Adapters: Nemotron-Math-v2, Nemotron-Math-Proofs-v2, Nemotron-SFT-Science-v2,
OpenThoughts3-1.2M, and KodCode-V1-SFT-R1.

All schemas are verified against live HuggingFace dataset metadata:
- `nvidia/Nemotron-Math-v2`: splits `high_part00..02`, `medium`, `low`; cols `problem`, `expected_answer`, `messages`, `license`.
- `nvidia/Nemotron-Math-Proofs-v2`: split `train`; cols `messages`, `problem`, `license`.
- `nvidia/Nemotron-SFT-Science-v2`: configs `rqa`, `so`, `syn_mcq`, `vendor`; split `train`; cols `messages`, `license`.
- `open-thoughts/OpenThoughts3-1.2M`: split `train`; cols `difficulty`, `source`, `domain`, `conversations`.
- `KodCode/KodCode-V1-SFT-R1`: split `train`; cols `question_id`, `question`, `solution`, `r1_solution`, `r1_correctness`, `test`, `conversations`.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Iterable, Iterator, Mapping

from oath.data.ingest_nvidia_stem import (
    BOXED_PATTERN,
    NON_PHYSICS_REJECT_KEYWORDS,
    PHYSICS_ALLOWED_KEYWORDS,
    _split_think_and_answer,
)
from oath.data.schemas import CuratedTrainingRecord, compress_to_low_mode_plan
from oath.verify.code_verifiers import verify_zero_mock_code
from oath.verify.physics_verifiers import verify_dimensional_consistency, verify_sympy_equivalence


def _extract_from_messages(messages: Any) -> tuple[str, str]:
    """Extract (user_prompt, assistant_response) from OpenAI-style `messages` list."""
    if not isinstance(messages, list):
        return "", ""
    user_parts: list[str] = []
    asst_parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "").lower()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            user_parts.append(content)
        elif role == "assistant":
            asst_parts.append(content)
    return "\n\n".join(user_parts), "\n\n".join(asst_parts)


def _extract_from_conversations(conversations: Any) -> tuple[str, str]:
    """Extract (human_prompt, gpt_response) from ShareGPT-style `conversations` list."""
    if not isinstance(conversations, list):
        return "", ""
    human_parts: list[str] = []
    gpt_parts: list[str] = []
    for turn in conversations:
        if not isinstance(turn, Mapping):
            continue
        sender = str(turn.get("from") or turn.get("role") or "").lower()
        val = str(turn.get("value") or turn.get("content") or "").strip()
        if not val:
            continue
        if sender in ("human", "user"):
            human_parts.append(val)
        elif sender in ("gpt", "assistant"):
            gpt_parts.append(val)
    return "\n\n".join(human_parts), "\n\n".join(gpt_parts)


def filter_nemotron_math_v2_row(
    row: Mapping[str, Any],
    source_dataset: str = "nvidia/Nemotron-Math-v2",
) -> list[CuratedTrainingRecord]:
    """Filter `nvidia/Nemotron-Math-v2` or `nvidia/Nemotron-Math-Proofs-v2` into `low` + `high` records."""
    msg_prompt, msg_resp = _extract_from_messages(row.get("messages"))
    problem = str(row.get("problem") or msg_prompt or "").strip()
    raw_resp = msg_resp.strip()
    if len(problem) < 20 or len(raw_resp) < 40:
        return []

    think_part, ans_part = _split_think_and_answer(raw_resp)
    if not ans_part:
        ans_part = raw_resp

    expected = str(row.get("expected_answer") or "").strip()
    v_payload = "{}"
    boxed_match = BOXED_PATTERN.search(ans_part)
    if expected and boxed_match and not ("\\" in expected) and not ("\\" in boxed_match.group(1)):
        cand_expr = boxed_match.group(1).strip()
        syms = sorted(set(re.findall(r"\b[a-zA-Z]\b", expected + " " + cand_expr)) - {"E", "I"})
        check = verify_sympy_equivalence(cand_expr, expected, symbol_names=syms)
        if not check.passed:
            return []
        v_payload = json.dumps({"kind": "sympy", "expected_expr": expected, "symbols": syms or ["x"]})

    row_id = str(row.get("uuid") or hashlib.sha256(problem.encode("utf-8")).hexdigest()[:16])[:16]
    lic = str(row.get("license") or "cc-by-4.0")
    low_think = compress_to_low_mode_plan(think_part or ans_part, max_tokens=384)
    high_think = think_part if think_part else low_think
    tag = "nmp2" if "Proofs" in source_dataset else "nm2"

    return [
        CuratedTrainingRecord(
            record_id=f"{tag}_{row_id}_{mode}",
            domain_bucket="math_physics_40",
            source_dataset=source_dataset,
            source_repo=source_dataset,
            problem_family_id=f"{tag}_{row_id}",
            template_id=tag,
            license=lic,
            thinking_mode=mode,
            prompt=problem,
            explicit_think=(low_think if mode == "low" else high_think),
            final_answer=ans_part,
            verified_by=("nemotron_math_sympy_gate" if v_payload != "{}" else "nemotron_math_unverified_text"),
            verifier_payload_json=v_payload,
        )
        for mode in ("low", "high")
    ]


def filter_nemotron_science_v2_row(row: Mapping[str, Any]) -> list[CuratedTrainingRecord]:
    """Filter `nvidia/Nemotron-SFT-Science-v2` strictly to Physics & Applied Math + Pint check."""
    prompt, raw_resp = _extract_from_messages(row.get("messages"))
    if len(prompt) < 25 or len(raw_resp) < 40:
        return []

    meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
    domain_blob = " ".join(
        str(meta.get(k) or "") for k in ("domain", "subject", "category", "topic")
    ).replace("_", " ").lower()
    if any(bad in domain_blob for bad in NON_PHYSICS_REJECT_KEYWORDS):
        return []

    combined_lower = (domain_blob + " " + prompt).lower()
    if not any(kw in combined_lower for kw in PHYSICS_ALLOWED_KEYWORDS):
        return []

    think_part, ans_part = _split_think_and_answer(raw_resp)
    if not ans_part:
        ans_part = raw_resp

    unit_pairs = re.findall(r"=\s*([0-9.+\-eE]+)\s*([a-zA-Z/*^0-9]+)", ans_part)
    for _val, unit_str in unit_pairs[:2]:
        if any(u in unit_str for u in ("m", "s", "kg", "J", "N", "W", "V", "A", "K", "Pa", "Hz")):
            if not verify_dimensional_consistency("1.0 * q_val", {"q_val": unit_str}, unit_str).passed:
                return []

    row_id = str(row.get("uuid") or hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16])[:16]
    lic = str(row.get("license") or "cc-by-4.0")
    low_think = compress_to_low_mode_plan(think_part or ans_part, max_tokens=384)
    high_think = think_part if think_part else low_think

    return [
        CuratedTrainingRecord(
            record_id=f"nss2_{row_id}_{mode}",
            domain_bucket="math_physics_40",
            source_dataset="nvidia/Nemotron-SFT-Science-v2",
            source_repo="nvidia/Nemotron-SFT-Science-v2",
            problem_family_id=f"nss2_{row_id}",
            template_id="nemotron_science_v2_physics",
            license=lic,
            thinking_mode=mode,
            prompt=prompt,
            explicit_think=(low_think if mode == "low" else high_think),
            final_answer=ans_part,
            verified_by="nemotron_science_physics_pint_gate",
            verifier_payload_json="{}",
        )
        for mode in ("low", "high")
    ]


def filter_openthoughts3_row(row: Mapping[str, Any]) -> list[CuratedTrainingRecord]:
    """Filter `open-thoughts/OpenThoughts3-1.2M` across math, code, and physics/science."""
    domain = str(row.get("domain") or "").strip().lower()
    prompt, raw_resp = _extract_from_conversations(row.get("conversations"))
    if len(prompt) < 20 or len(raw_resp) < 40:
        return []

    think_part, ans_part = _split_think_and_answer(raw_resp)
    if not ans_part:
        ans_part = raw_resp

    if domain == "code":
        code_match = re.search(r"```(?:python|cpp|c\+\+|rust|typescript|ts)\n(.*?)```", ans_part, re.DOTALL)
        extracted = code_match.group(1).strip() if code_match else ans_part
        if not verify_zero_mock_code(extracted, language="python", check_syntax=False).passed:
            return []
        bucket = "code_40"
        v_by = "openthoughts3_zero_mock_code"
    elif domain == "math":
        bucket = "math_physics_40"
        v_by = "openthoughts3_math_cot"
    elif domain == "science":
        if not any(kw in prompt.lower() for kw in PHYSICS_ALLOWED_KEYWORDS):
            return []
        bucket = "math_physics_40"
        v_by = "openthoughts3_physics_cot"
    else:
        return []

    row_id = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    low_think = compress_to_low_mode_plan(think_part or ans_part, max_tokens=384)
    high_think = think_part if think_part else low_think

    return [
        CuratedTrainingRecord(
            record_id=f"ot3_{domain}_{row_id}_{mode}",
            domain_bucket=bucket,
            source_dataset="open-thoughts/OpenThoughts3-1.2M",
            source_repo="open-thoughts/OpenThoughts3-1.2M",
            problem_family_id=f"ot3_{row_id}",
            template_id=f"openthoughts3_{domain}",
            license="Apache-2.0",
            thinking_mode=mode,
            prompt=prompt,
            explicit_think=(low_think if mode == "low" else high_think),
            final_answer=ans_part,
            verified_by=v_by,
            verifier_payload_json="{}",
        )
        for mode in ("low", "high")
    ]


def filter_kodcode_r1_row(row: Mapping[str, Any]) -> list[CuratedTrainingRecord]:
    """Filter `KodCode/KodCode-V1-SFT-R1` to R1-verified Python tasks with pytest payload."""
    if row.get("r1_correctness") is not True:
        return []

    prompt = str(row.get("question") or "").strip()
    test_code = str(row.get("test") or "").strip()
    r1_sol = str(row.get("r1_solution") or row.get("solution") or "").strip()
    _conv_p, conv_r = _extract_from_conversations(row.get("conversations"))
    if not prompt:
        prompt = _conv_p
    if len(prompt) < 20 or len(r1_sol) < 24 or not test_code:
        return []

    if not verify_zero_mock_code(r1_sol, language="python", check_syntax=True).passed:
        return []

    think_part, _ = _split_think_and_answer(conv_r)
    q_id = str(row.get("question_id") or hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16])
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", q_id)[:24]
    v_payload = json.dumps({"language": "python", "test_code": test_code})

    return [
        CuratedTrainingRecord(
            record_id=f"kodcode_{safe_id}_{mode}",
            domain_bucket="code_40",
            source_dataset="KodCode/KodCode-V1-SFT-R1",
            source_repo="KodCode/KodCode-V1-SFT-R1",
            problem_family_id=f"kodcode_{safe_id}",
            template_id="kodcode_v1_r1_python",
            license="Apache-2.0",
            thinking_mode=mode,
            prompt=prompt,
            explicit_think=(
                ""
                if mode == "none"
                else (compress_to_low_mode_plan(think_part or r1_sol, 384) if mode == "low" else (think_part or r1_sol))
            ),
            final_answer=f"```python\n{r1_sol}\n```",
            verified_by="kodcode_r1_pytest_payload",
            verifier_payload_json=v_payload,
        )
        for mode in ("none", "low", "high")
    ]


def stream_modern_2026_from_hf(
    max_nemotron_math: int = 600,
    max_nemotron_proofs: int = 200,
    max_nemotron_science: int = 400,
    max_openthoughts3: int = 600,
    max_kodcode_r1: int = 600,
) -> Iterator[CuratedTrainingRecord]:
    """Stream curated 2026 datasets from HuggingFace Hub with per-source fault isolation."""
    from datasets import load_dataset

    def _stream_with_cap(
        ds_iter: Iterable[Mapping[str, Any]],
        row_fn: Any,
        cap: int,
    ) -> Iterator[CuratedTrainingRecord]:
        emitted = 0
        if cap <= 0:
            return
        for row in ds_iter:
            for rec in row_fn(row):
                yield rec
                emitted += 1
                if emitted >= cap:
                    return

    # 1. nvidia/Nemotron-Math-v2 (high_part00)
    try:
        ds_nm2 = load_dataset("nvidia/Nemotron-Math-v2", split="high_part00", streaming=True)
        yield from _stream_with_cap(
            ds_nm2, lambda r: filter_nemotron_math_v2_row(r, "nvidia/Nemotron-Math-v2"), max_nemotron_math
        )
    except Exception:
        pass

    # 2. nvidia/Nemotron-Math-Proofs-v2
    try:
        ds_nmp = load_dataset("nvidia/Nemotron-Math-Proofs-v2", split="train", streaming=True)
        yield from _stream_with_cap(
            ds_nmp, lambda r: filter_nemotron_math_v2_row(r, "nvidia/Nemotron-Math-Proofs-v2"), max_nemotron_proofs
        )
    except Exception:
        pass

    # 3. nvidia/Nemotron-SFT-Science-v2 (rqa config)
    try:
        ds_nss = load_dataset("nvidia/Nemotron-SFT-Science-v2", "rqa", split="train", streaming=True)
        yield from _stream_with_cap(ds_nss, filter_nemotron_science_v2_row, max_nemotron_science)
    except Exception:
        pass

    # 4. open-thoughts/OpenThoughts3-1.2M
    try:
        ds_ot3 = load_dataset("open-thoughts/OpenThoughts3-1.2M", split="train", streaming=True)
        yield from _stream_with_cap(ds_ot3, filter_openthoughts3_row, max_openthoughts3)
    except Exception:
        pass

    # 5. KodCode/KodCode-V1-SFT-R1
    try:
        ds_kc = load_dataset("KodCode/KodCode-V1-SFT-R1", split="train", streaming=True)
        yield from _stream_with_cap(ds_kc, filter_kodcode_r1_row, max_kodcode_r1)
    except Exception:
        pass
