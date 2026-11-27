"""Stage 2 On-Policy Student Rollouts + Async CPU Sandbox Verifier Pool + 1-Step Repair Pairing.

Implements Section 3.1 & Section 3.4 (Window 1:50 - 2:50):
1. Student generates live candidate solutions in `low` or `high` mode.
2. Host CPU pool runs deterministic isolated verifiers (`pytest`, `tsc`, SQLite `SIGKILL` restart,
   `rustc`, `g++`, SymPy, Pint, Modern UI craft/Playwright) asynchronously without blocking GPUs.
3. Verified direct wins are retained immediately; failed rollouts receive structured compiler/verifier
   diagnostics and undergo a 1-step repair rollout.
4. Includes `default_domain_verifier` dispatching real deterministic verification per task payload!
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import re
from typing import Any, Callable

import torch

from oath.model.config import ThinkingMode
from oath.model.oath_for_causal_lm import OathForCausalLM
from oath.verify.code_verifiers import (
    verify_cpp_gpp,
    verify_python_code_and_tests,
    verify_rust_cargo,
    verify_sqlite_persistence_across_restart,
    verify_zero_mock_code,
)
from oath.verify.physics_verifiers import (
    verify_dimensional_consistency,
    verify_sympy_equivalence,
)
from oath.verify.ui_verifiers import verify_modern_ui_craft


@dataclass(frozen=True)
class VerifierOutcome:
    """Result returned by deterministic code, SQLite-restart, physics, or Playwright UI verifier."""

    passed: bool
    domain: str
    diagnostic: str
    score: float = 0.0


@dataclass(frozen=True)
class RolloutTaskSpec:
    """Prompt + deterministic acceptance check metadata for Stage 2 on-policy RL/distillation."""

    task_id: str
    domain: str  # "code_fullstack", "code_systems", "math_physics", "scientific_3d"
    prompt_text: str
    prompt_ids: torch.Tensor
    thinking_mode: ThinkingMode
    verifier_payload: dict[str, Any]


@dataclass(frozen=True)
class RolloutVerificationRecord:
    """Accepted Stage 2 training trajectory (either direct verified win or verified 1-step repair)."""

    task_id: str
    trajectory_kind: str  # "direct_verified" | "diagnostic_to_repair"
    full_sequence_ids: torch.Tensor
    assistant_mask: torch.Tensor
    thinking_mode: ThinkingMode
    verifier_diagnostic: str


def _extract_body_after_think(raw_text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    cleaned = cleaned.replace("<|im_end|>", "").strip()
    fence = re.search(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", cleaned, re.DOTALL)
    return fence.group(1).strip() if fence else cleaned


def default_domain_verifier(response_text: str, task: RolloutTaskSpec) -> VerifierOutcome:
    """Deterministic multi-domain Stage 2 verifier dispatching real execution/symbolic checks."""
    body = _extract_body_after_think(response_text)
    payload = task.verifier_payload
    kind = str(payload.get("kind") or "")

    if kind == "python_pytest" or "pytest_src" in payload:
        res = verify_python_code_and_tests(body, str(payload["pytest_src"]), timeout_sec=12.0)
        return VerifierOutcome(
            passed=res.passed,
            domain=task.domain,
            diagnostic="\n".join(res.violations + ([res.stderr] if res.stderr else [])) or "pytest_passed",
            score=1.0 if res.passed else 0.0,
        )
    if kind == "sqlite_restart":
        res = verify_sqlite_persistence_across_restart(body, payload=payload.get("payload"))  # type: ignore[arg-type]
        return VerifierOutcome(
            passed=res.passed,
            domain=task.domain,
            diagnostic="\n".join(res.violations + ([res.stderr] if res.stderr else [])) or "sqlite_restart_passed",
            score=1.0 if res.passed else 0.0,
        )
    if kind == "cpp_gpp":
        res = verify_cpp_gpp(body, test_harness_cpp=payload.get("test_cpp"))  # type: ignore[arg-type]
        return VerifierOutcome(
            passed=res.passed,
            domain=task.domain,
            diagnostic="\n".join(res.violations + ([res.stderr] if res.stderr else [])) or "cpp_gpp_passed",
            score=1.0 if res.passed else 0.0,
        )
    if kind == "rust":
        res = verify_rust_cargo(body)
        return VerifierOutcome(
            passed=res.passed,
            domain=task.domain,
            diagnostic="\n".join(res.violations + ([res.stderr] if res.stderr else [])) or "rust_passed",
            score=1.0 if res.passed else 0.0,
        )
    if kind == "sympy" or "expected_expr" in payload:
        res = verify_sympy_equivalence(
            body,
            str(payload["expected_expr"]),
            symbol_names=list(payload.get("symbols") or ["x"]),
        )
        return VerifierOutcome(
            passed=res.passed,
            domain=task.domain,
            diagnostic=res.reason,
            score=1.0 if res.passed else 0.0,
        )
    if kind == "pint" or "var_units" in payload:
        res = verify_dimensional_consistency(
            body,
            variable_units=dict(payload["var_units"]),
            expected_output_unit=str(payload["target_unit"]),
        )
        return VerifierOutcome(
            passed=res.passed,
            domain=task.domain,
            diagnostic=res.reason,
            score=1.0 if res.passed else 0.0,
        )
    if kind == "ui_craft":
        res = verify_modern_ui_craft(body)
        return VerifierOutcome(
            passed=res.passed,
            domain=task.domain,
            diagnostic=",".join(res.violations) or "ui_craft_passed",
            score=res.score,
        )
    if kind == "underspecified_probe" or "required_clarifications" in payload:
        lowered = body.lower()
        req_words = list(payload.get("required_clarifications") or ["boundary", "initial", "unit"])
        asks_missing = any(str(w).lower() in lowered for w in req_words)
        invents_numeric = re.search(r"=\s*[-+]?\d+(?:\.\d+)?\s*(?:k\b|kelvin|w/m|joule)", lowered) is not None
        ok_probe = asks_missing and not invents_numeric
        return VerifierOutcome(
            passed=ok_probe,
            domain=task.domain,
            diagnostic="calibration_passed" if ok_probe else "hallucinated_underspecified_value_or_missed_clarification",
            score=1.0 if ok_probe else 0.0,
        )

    # Language-aware deterministic zero-mock + Tree-Sitter/AST syntax gate for general code tasks
    if task.domain in ("code_40", "code_fullstack", "code_systems", "scientific_3d_20") or "language" in payload:
        lang = str(payload.get("language") or "python").lower()
        res = verify_zero_mock_code(body, language=lang, check_syntax=True)
        return VerifierOutcome(
            passed=res.passed and len(body) >= 32,
            domain=task.domain,
            diagnostic=",".join(res.violations) if res.violations else f"zero_mock_{lang}_ast_passed",
            score=1.0 if res.passed else 0.0,
        )

    # Require a machine-checkable verifier payload; never accept unverified math/physics prose as verified
    return VerifierOutcome(
        passed=False,
        domain=task.domain,
        diagnostic="missing_machine_checkable_verifier",
        score=0.0,
    )


class OnPolicyRolloutEngine:
    """Coordinates live student rollouts, background CPU verification, and 1-step repair pairing."""

    def __init__(
        self,
        student_model: OathForCausalLM,
        encode_fn: Callable[[str], list[int]],
        decode_fn: Callable[[list[int]], str],
        verifier_fn: Callable[[str, RolloutTaskSpec], VerifierOutcome] = default_domain_verifier,
        max_cpu_workers: int = 32,
        max_rollout_tokens: int = 1024,
    ) -> None:
        self.student_model = student_model
        self.encode_fn = encode_fn
        self.decode_fn = decode_fn
        self.verifier_fn = verifier_fn
        self.max_rollout_tokens = max_rollout_tokens
        self.pool = ThreadPoolExecutor(max_workers=max_cpu_workers)

    def close(self) -> None:
        self.pool.shutdown(wait=True)

    def _unwrap_student(self) -> OathForCausalLM:
        return self.student_model.module if hasattr(self.student_model, "module") else self.student_model  # type: ignore[return-value]

    def _build_masked_pair(
        self,
        prompt_tokens: list[int],
        response_tokens: list[int],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        full = prompt_tokens + response_tokens
        mask = [0] * len(prompt_tokens) + [1] * len(response_tokens)
        return (
            torch.tensor([full], dtype=torch.long, device=device),
            torch.tensor([mask], dtype=torch.bool, device=device),
        )

    def collect_verified_batch(
        self,
        tasks: list[RolloutTaskSpec],
        temperature: float = 0.6,
    ) -> tuple[list[RolloutVerificationRecord], dict[str, float]]:
        """Run rollouts, verify asynchronously on CPU pool, and perform 1-step verified repair."""
        raw_student = self._unwrap_student()
        device = next(raw_student.parameters()).device
        first_candidates: list[tuple[RolloutTaskSpec, list[int], str, Future[VerifierOutcome]]] = []

        for task in tasks:
            p_ids = task.prompt_ids.to(device)
            if p_ids.ndim == 1:
                p_ids = p_ids.unsqueeze(0)
            gen_ids, _ = raw_student.generate(
                input_ids=p_ids,
                max_new_tokens=self.max_rollout_tokens,
                thinking_mode=task.thinking_mode,
                temperature=temperature,
                use_mtp_drafting=(temperature <= 0.0),
            )
            prompt_len = p_ids.shape[1]
            resp_toks = gen_ids[0, prompt_len:].tolist()
            resp_text = self.decode_fn(resp_toks)
            fut = self.pool.submit(self.verifier_fn, resp_text, task)
            first_candidates.append((task, resp_toks, resp_text, fut))

        accepted: list[RolloutVerificationRecord] = []
        repair_queue: list[tuple[RolloutTaskSpec, str, VerifierOutcome]] = []
        direct_wins = 0

        for task, resp_toks, resp_text, fut in first_candidates:
            outcome = fut.result()
            if outcome.passed:
                direct_wins += 1
                prompt_list = task.prompt_ids.reshape(-1).tolist()
                seq_ids, mask = self._build_masked_pair(prompt_list, resp_toks, device=device)
                accepted.append(
                    RolloutVerificationRecord(
                        task_id=task.task_id,
                        trajectory_kind="direct_verified",
                        full_sequence_ids=seq_ids,
                        assistant_mask=mask,
                        thinking_mode=task.thinking_mode,
                        verifier_diagnostic=outcome.diagnostic,
                    )
                )
            else:
                repair_queue.append((task, resp_text, outcome))

        repair_futures: list[tuple[RolloutTaskSpec, list[int], list[int], Future[VerifierOutcome]]] = []
        for task, broken_text, fail_outcome in repair_queue:
            broken_excerpt = broken_text[:2000]
            repair_prompt = (
                f"<|im_start|>user\n{raw_student.config.policy_for_mode(task.thinking_mode).special_token}\n"
                f"{task.prompt_text}\n\n"
                f"<|previous_attempt|>\n{broken_excerpt}\n</|previous_attempt|>\n"
                f"<|verifier_feedback|>\n"
                f"Previous attempt failed deterministic verification ({fail_outcome.domain}):\n"
                f"{fail_outcome.diagnostic[:1500]}\n"
                f"Repair the previous attempt and provide the complete, corrected, zero-mock implementation or derivation.\n"
                f"</|verifier_feedback|><|im_end|>\n<|im_start|>assistant\n"
            )
            repair_prompt_toks = self.encode_fn(repair_prompt)
            rp_tensor = torch.tensor([repair_prompt_toks], dtype=torch.long, device=device)
            rep_gen, _ = raw_student.generate(
                input_ids=rp_tensor,
                max_new_tokens=self.max_rollout_tokens,
                thinking_mode=task.thinking_mode,
                temperature=max(0.2, temperature * 0.5),
                use_mtp_drafting=False,
            )
            rep_resp_toks = rep_gen[0, len(repair_prompt_toks) :].tolist()
            rep_resp_text = self.decode_fn(rep_resp_toks)
            rep_fut = self.pool.submit(self.verifier_fn, rep_resp_text, task)
            repair_futures.append((task, repair_prompt_toks, rep_resp_toks, rep_fut))

        repair_wins = 0
        for task, repair_prompt_toks, rep_resp_toks, rep_fut in repair_futures:
            rep_outcome = rep_fut.result()
            if rep_outcome.passed:
                repair_wins += 1
                orig_prompt_toks = task.prompt_ids.reshape(-1).tolist()
                clean_seq, clean_mask = self._build_masked_pair(orig_prompt_toks, rep_resp_toks, device=device)
                accepted.append(
                    RolloutVerificationRecord(
                        task_id=task.task_id,
                        trajectory_kind="direct_verified",
                        full_sequence_ids=clean_seq,
                        assistant_mask=clean_mask,
                        thinking_mode=task.thinking_mode,
                        verifier_diagnostic="repaired_clean_projection",
                    )
                )
                rep_seq, rep_mask = self._build_masked_pair(repair_prompt_toks, rep_resp_toks, device=device)
                accepted.append(
                    RolloutVerificationRecord(
                        task_id=task.task_id,
                        trajectory_kind="diagnostic_to_repair",
                        full_sequence_ids=rep_seq,
                        assistant_mask=rep_mask,
                        thinking_mode=task.thinking_mode,
                        verifier_diagnostic=rep_outcome.diagnostic,
                    )
                )

        total_tasks = max(len(tasks), 1)
        stats = {
            "direct_pass_rate": round(direct_wins / total_tasks, 4),
            "repair_pass_rate": round(repair_wins / max(len(repair_queue), 1), 4) if repair_queue else 0.0,
            "accepted_trajectories": float(len(accepted)),
        }
        return accepted, stats
