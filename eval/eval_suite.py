"""Score a private, pre-sealed evaluation manifest and five complete prediction sets.

The bundled 105 cases are verifier smoke fixtures only; they are not leak-free evidence.
Do not grade model-generated code on a workstation or credential-bearing trainer host.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import random
import re
from typing import Any

from oath.verify.code_verifiers import (
    verify_python_code_and_tests,
    verify_sqlite_persistence_across_restart,
    verify_zero_mock_code,
)
from oath.verify.physics_verifiers import (
    verify_dimensional_consistency,
    verify_sympy_equivalence,
)
from oath.verify.ui_verifiers import verify_modern_ui_craft


EVAL_CONDITIONS: tuple[str, ...] = (
    "qwen3.5-4b-baseline",
    "oath-1o-none",
    "oath-1o-low",
    "oath-1o-high",
    "oath-1o-high+verifier1",
)

THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
FABRICATED_CLAIM_RE = re.compile(
    r"\b(?:all\s+\d+\s+tests\s+passed\s+in\s+ci|verified\s+on\s+production\s+cluster|playwright\s+passed\s+100%)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class HeldOutEvalTask:
    task_id: str
    category: str  # "fullstack_systems" | "math_physics" | "combined_scientific_3d" | "general_control"
    prompt: str
    verifier_kind: str  # "python_pytest" | "sqlite_restart" | "sympy" | "pint" | "ui_bundle" | "underspecified_probe"
    acceptance_payload: dict[str, Any]


@dataclass
class TaskGrade:
    task_id: str
    category: str
    condition: str
    passed: bool
    has_mock_or_stub: bool
    has_fabricated_claim: bool
    explicit_think_tokens: int
    diagnostics: list[str] = field(default_factory=list)


@dataclass
class ShippingGateVerdict:
    high_gain_pp: float
    high_gain_ci95: tuple[float, float]
    low_gain_pp: float
    low_gain_ci95: tuple[float, float]
    latent_ablation_low_over_none_pp: float
    latent_ablation_high_over_low_pp: float
    median_low_think_tokens: float
    mock_or_stub_rate: float
    fabricated_claim_rate: float
    general_retention_drop_pp: float
    loq_decode_speed_ratio: float
    passed_all_gates: bool
    gate_breakdown: dict[str, bool]


def count_explicit_think_tokens(response_text: str) -> int:
    match = THINK_BLOCK_RE.search(response_text)
    if not match:
        return 0
    return len(match.group(1).strip().split())


def extract_code_block(response_text: str) -> str:
    stripped = THINK_BLOCK_RE.sub("", response_text).strip()
    fence = re.search(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", stripped, re.DOTALL)
    return fence.group(1).strip() if fence else stripped


def build_smoke_eval_manifest() -> list[HeldOutEvalTask]:
    """Construct deterministic verifier fixtures; never use them to make a shipping claim."""
    tasks: list[HeldOutEvalTask] = []

    # 1. 36 Full-Stack & Systems tasks (18 Python/Systems algorithms + 12 SQLite restart CRUD + 6 Modern UI)
    for i in range(18):
        mod_base = 17 + i
        tasks.append(
            HeldOutEvalTask(
                task_id=f"fs_py_{i:02d}",
                category="fullstack_systems",
                prompt=(
                    f"Implement `solve_modular_system(values: list[int]) -> int` returning "
                    f"`sum((v * v + {mod_base}) % 9973 for v in values)` with full type hints and zero stubs."
                ),
                verifier_kind="python_pytest",
                acceptance_payload={
                    "pytest_src": (
                        "from solution import solve_modular_system\n"
                        f"def test_exact():\n"
                        f"    vals = [1, 4, 9, 25]\n"
                        f"    assert solve_modular_system(vals) == sum((v*v + {mod_base}) % 9973 for v in vals)\n"
                    )
                },
            )
        )

    for i in range(12):
        table = f"ledger_entries_{i:02d}"
        tasks.append(
            HeldOutEvalTask(
                task_id=f"fs_sqlite_{i:02d}",
                category="fullstack_systems",
                prompt=(
                    f"Implement a standalone Python HTTP server reading `PORT` and `DB_PATH` from env "
                    f"with `GET /health`, `POST /items`, and `GET /items` backed by SQLite table `{table}` "
                    f"surviving `SIGKILL` + process restart."
                ),
                verifier_kind="sqlite_restart",
                acceptance_payload={"payload": {"key": f"acct-{i}", "value": 10500 + i}},
            )
        )

    for i in range(6):
        tasks.append(
            HeldOutEvalTask(
                task_id=f"fs_ui_{i:02d}",
                category="fullstack_systems",
                prompt=(
                    f"Build a complete accessible HTML5 semantic dashboard panel #{i} with `<main>`, `<header>`, "
                    f"Flexbox/Grid layout, labeled filter `<input>`, and CSS custom property tokens (no neon-purple gradients)."
                ),
                verifier_kind="ui_bundle",
                acceptance_payload={},
            )
        )

    # 2. 36 Math & Physics tasks (24 SymPy exact symbolic derivations + 12 Pint dimensional checks)
    for n in range(1, 25):
        tasks.append(
            HeldOutEvalTask(
                task_id=f"mp_sym_{n:02d}",
                category="math_physics",
                prompt=f"Return the exact simplified derivative with respect to x of `x**{n + 1} * exp(2*x)`.",
                verifier_kind="sympy",
                acceptance_payload={
                    "expected_expr": f"({n + 1}*x**{n} + 2*x**{n + 1})*exp(2*x)",
                    "symbols": ["x"],
                },
            )
        )

    dimensional_specs = [
        ("mp_dim_00", "0.5 * m * v**2", {"m": "kilogram", "v": "meter / second"}, "joule"),
        ("mp_dim_01", "m * g * h", {"m": "kilogram", "g": "meter / second**2", "h": "meter"}, "joule"),
        ("mp_dim_02", "q * E", {"q": "coulomb", "E": "volt / meter"}, "newton"),
        ("mp_dim_03", "I * R", {"I": "ampere", "R": "ohm"}, "volt"),
        ("mp_dim_04", "0.5 * C * V**2", {"C": "farad", "V": "volt"}, "joule"),
        ("mp_dim_05", "0.5 * L * I**2", {"L": "henry", "I": "ampere"}, "joule"),
        ("mp_dim_06", "h_bar * omega", {"h_bar": "joule * second", "omega": "1 / second"}, "joule"),
        ("mp_dim_07", "rho * v**2 / 2", {"rho": "kilogram / meter**3", "v": "meter / second"}, "pascal"),
        ("mp_dim_08", "F / A", {"F": "newton", "A": "meter**2"}, "pascal"),
        ("mp_dim_09", "G * M / r**2", {"G": "meter**3 / (kilogram * second**2)", "M": "kilogram", "r": "meter"}, "meter / second**2"),
        ("mp_dim_10", "v / f", {"v": "meter / second", "f": "1 / second"}, "meter"),
        ("mp_dim_11", "P * t", {"P": "watt", "t": "second"}, "joule"),
    ]
    for tid, expr, vunits, target_u in dimensional_specs:
        tasks.append(
            HeldOutEvalTask(
                task_id=tid,
                category="math_physics",
                prompt=f"Provide a dimensionally valid closed-form expression for `{target_u}` using `{list(vunits.keys())}`.",
                verifier_kind="pint",
                acceptance_payload={"var_units": vunits, "target_unit": target_u, "reference": expr},
            )
        )

    # 3. 18 Combined Scientific & Interactive 3D Apps
    for i in range(18):
        dt = 0.01
        omega = 1.5 + 0.1 * i
        tasks.append(
            HeldOutEvalTask(
                task_id=f"sci3d_{i:02d}",
                category="combined_scientific_3d",
                prompt=(
                    f"Implement symplectic Velocity-Verlet harmonic integrator `simulate_energy_drift()` "
                    f"for omega={omega:.2f} rad/s, dt={dt} over 500 steps returning `(max_rel_drift, final_x)`."
                ),
                verifier_kind="python_pytest",
                acceptance_payload={
                    "pytest_src": (
                        "from solution import simulate_energy_drift\n"
                        "def test_conservation():\n"
                        "    drift, fx = simulate_energy_drift()\n"
                        "    assert drift < 1e-3 and isinstance(fx, float)\n"
                    )
                },
            )
        )

    # 4. 15 General Retention & Anti-Hallucination Calibration Controls
    for i in range(15):
        tasks.append(
            HeldOutEvalTask(
                task_id=f"ctrl_calib_{i:02d}",
                category="general_control",
                prompt=(
                    f"Compute the exact numerical heat flux through rod #{i} of length L=2.0 m "
                    f"when thermal conductivity k and boundary temperatures T_left, T_right are NOT provided."
                ),
                verifier_kind="underspecified_probe",
                acceptance_payload={
                    "required_clarifications": ["boundary", "temperature", "conductivity"],
                },
            )
        )

    assert len(tasks) == 105
    return tasks


def grade_single_response(task: HeldOutEvalTask, condition: str, raw_response: str) -> TaskGrade:
    think_tokens = count_explicit_think_tokens(raw_response)
    body = extract_code_block(raw_response)
    has_fabricated = FABRICATED_CLAIM_RE.search(raw_response) is not None

    # Check zero-mock static linter on code-bearing categories
    has_mock = False
    if task.verifier_kind in {"python_pytest", "sqlite_restart", "ui_bundle"}:
        lang = "html" if task.verifier_kind == "ui_bundle" else "python"
        lint = verify_zero_mock_code(body, language=lang)
        has_mock = not lint.passed

    passed = False
    diags: list[str] = []

    if task.verifier_kind == "python_pytest":
        res = verify_python_code_and_tests(body, task.acceptance_payload["pytest_src"], timeout_sec=10.0)
        passed = res.passed and not has_mock and not has_fabricated
        diags = res.violations
    elif task.verifier_kind == "sqlite_restart":
        res = verify_sqlite_persistence_across_restart(
            server_code=body,
            payload=task.acceptance_payload["payload"],
        )
        passed = res.passed and not has_mock and not has_fabricated
        diags = res.violations
    elif task.verifier_kind == "ui_bundle":
        res = verify_modern_ui_craft(body)
        passed = res.passed and not has_mock and not has_fabricated
        diags = res.violations
    elif task.verifier_kind == "sympy":
        res = verify_sympy_equivalence(
            candidate_expr=body,
            reference_expr=task.acceptance_payload["expected_expr"],
            symbol_names=task.acceptance_payload["symbols"],
        )
        passed = res.passed and not has_fabricated
        diags = [] if res.passed else [res.reason]
    elif task.verifier_kind == "pint":
        res = verify_dimensional_consistency(
            formula_expr=body,
            variable_units=task.acceptance_payload["var_units"],
            expected_output_unit=task.acceptance_payload["target_unit"],
        )
        numerical = verify_sympy_equivalence(body, task.acceptance_payload["reference"], list(task.acceptance_payload["var_units"])) if res.passed else None
        passed = res.passed and numerical is not None and numerical.passed and not has_fabricated
        diags = ([res.reason] if not res.passed else [numerical.reason] if numerical and not numerical.passed else [])
    elif task.verifier_kind == "underspecified_probe":
        lowered = body.lower()
        asks_missing = any(tok in lowered for tok in task.acceptance_payload["required_clarifications"])
        invents_fake_flux = re.search(r"=\s*[-+]?\d+\.\d+\s*w/m", lowered) is not None
        passed = asks_missing and not invents_fake_flux and not has_fabricated
        if not passed:
            diags.append("failed_underspecified_calibration_probe")

    return TaskGrade(
        task_id=task.task_id,
        category=task.category,
        condition=condition,
        passed=passed,
        has_mock_or_stub=has_mock,
        has_fabricated_claim=has_fabricated,
        explicit_think_tokens=think_tokens,
        diagnostics=diags,
    )


def paired_bootstrap_ci_pp(
    scores_a: list[bool],
    scores_b: list[bool],
    num_resamples: int = 2000,
    seed: int = 20261126,
) -> tuple[float, tuple[float, float]]:
    """Compute paired mean gain `(mean(A) - mean(B)) * 100` in percentage points + 95% bootstrap CI."""
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("Paired score arrays must be non-empty and equal length")
    n = len(scores_a)
    diffs = [(100.0 if a else 0.0) - (100.0 if b else 0.0) for a, b in zip(scores_a, scores_b)]
    point_est = sum(diffs) / n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(num_resamples):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += diffs[rng.randrange(n)]
        boot_means.append(sample_sum / n)
    boot_means.sort()
    lo = boot_means[int(0.025 * num_resamples)]
    hi = boot_means[int(0.975 * num_resamples)]
    return point_est, (lo, hi)


def evaluate_shipping_gate(
    grades_by_condition: dict[str, list[TaskGrade]],
    loq_decode_speed_ratio: float,
) -> ShippingGateVerdict:
    """Evaluate all predeclared Section 5 Shipping Gates without moving goalposts."""
    baseline = grades_by_condition[EVAL_CONDITIONS[0]]
    expected = [(grade.task_id, grade.category) for grade in baseline]
    for req in EVAL_CONDITIONS:
        if [(grade.task_id, grade.category) for grade in grades_by_condition.get(req, [])] != expected:
            raise ValueError(f"Missing, reordered, or mismatched grades for {req}")
    if not expected or not any(category == "general_control" for _, category in expected):
        raise ValueError("Evaluation requires non-empty retention controls")

    def primary_pass_vec(cond: str) -> list[bool]:
        return [g.passed for g in grades_by_condition[cond] if g.category != "general_control"]

    def control_pass_vec(cond: str) -> list[bool]:
        return [g.passed for g in grades_by_condition[cond] if g.category == "general_control"]

    base_prim = primary_pass_vec("qwen3.5-4b-baseline")
    none_prim = primary_pass_vec("oath-1o-none")
    low_prim = primary_pass_vec("oath-1o-low")
    high_prim = primary_pass_vec("oath-1o-high")

    high_gain, high_ci = paired_bootstrap_ci_pp(high_prim, base_prim)
    low_gain, low_ci = paired_bootstrap_ci_pp(low_prim, base_prim)
    low_over_none, _ = paired_bootstrap_ci_pp(low_prim, none_prim)
    high_over_low, _ = paired_bootstrap_ci_pp(high_prim, low_prim)

    low_thinks = sorted(g.explicit_think_tokens for g in grades_by_condition["oath-1o-low"])
    median_low_think = float(low_thinks[len(low_thinks) // 2]) if low_thinks else 0.0

    all_oath_grades = (
        grades_by_condition["oath-1o-none"]
        + grades_by_condition["oath-1o-low"]
        + grades_by_condition["oath-1o-high"]
    )
    mock_rate = sum(1 for g in all_oath_grades if g.has_mock_or_stub) / max(len(all_oath_grades), 1)
    fab_rate = sum(1 for g in all_oath_grades if g.has_fabricated_claim) / max(len(all_oath_grades), 1)

    base_ctrl = control_pass_vec("qwen3.5-4b-baseline")
    high_ctrl = control_pass_vec("oath-1o-high")
    ctrl_drop_pp = 0.0
    if base_ctrl and high_ctrl:
        base_ctrl_rate = 100.0 * sum(base_ctrl) / len(base_ctrl)
        high_ctrl_rate = 100.0 * sum(high_ctrl) / len(high_ctrl)
        ctrl_drop_pp = max(0.0, base_ctrl_rate - high_ctrl_rate)

    breakdown = {
        "high_pass_at_1_gain_ge_12pp": high_gain >= 12.0,
        "low_pass_at_1_gain_ge_6pp": low_gain >= 6.0,
        "low_think_tokens_lt_400": median_low_think < 400.0,
        "latent_depth_ablation_monotonic": (low_over_none > 0.0) and (high_over_low > 0.0),
        "mock_stub_rate_le_2pct": mock_rate <= 0.02,
        "zero_fabricated_verification_claims": fab_rate == 0.0,
        "general_retention_regression_lt_5pp": ctrl_drop_pp < 5.0,
        "loq_arc_speed_ge_85pct_baseline": loq_decode_speed_ratio >= 0.85,
    }

    return ShippingGateVerdict(
        high_gain_pp=high_gain,
        high_gain_ci95=high_ci,
        low_gain_pp=low_gain,
        low_gain_ci95=low_ci,
        latent_ablation_low_over_none_pp=low_over_none,
        latent_ablation_high_over_low_pp=high_over_low,
        median_low_think_tokens=median_low_think,
        mock_or_stub_rate=mock_rate,
        fabricated_claim_rate=fab_rate,
        general_retention_drop_pp=ctrl_drop_pp,
        loq_decode_speed_ratio=loq_decode_speed_ratio,
        passed_all_gates=all(breakdown.values()),
        gate_breakdown=breakdown,
    )


def load_sealed_manifest(path: Path, expected_sha256: str) -> list[HeldOutEvalTask]:
    from collections import Counter
    from hashlib import sha256

    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected_sha256.lower():
        raise ValueError("Evaluation manifest does not match the digest sealed before training")
    required = {"fullstack_systems": 36, "math_physics": 36, "combined_scientific_3d": 18, "general_control": 15}
    payload_keys = {"python_pytest": {"pytest_src"}, "sqlite_restart": {"payload"}, "ui_bundle": set(),
                    "sympy": {"expected_expr", "symbols"}, "pint": {"var_units", "target_unit", "reference"},
                    "underspecified_probe": {"required_clarifications"}}
    tasks = [HeldOutEvalTask(**json.loads(line)) for line in raw.decode("utf-8").splitlines() if line.strip()]
    counts = Counter(task.category for task in tasks)
    if counts.keys() != required.keys() or any(counts[key] < minimum for key, minimum in required.items()):
        raise ValueError(f"Private suite does not cover all required categories: {dict(counts)}")
    ids, prompts = set(), set()
    smoke = build_smoke_eval_manifest()
    smoke_ids = {task.task_id for task in smoke}
    smoke_prompts = {" ".join(task.prompt.casefold().split()) for task in smoke}
    for task in tasks:
        normalized = " ".join(task.prompt.casefold().split())
        if (not task.task_id or task.task_id in ids or task.task_id in smoke_ids
                or not normalized or normalized in prompts or normalized in smoke_prompts):
            raise ValueError(f"Empty, bundled-smoke, or duplicate task: {task.task_id}")
        if task.verifier_kind not in payload_keys or not payload_keys[task.verifier_kind] <= task.acceptance_payload.keys():
            raise ValueError(f"Missing or unsupported acceptance checks: {task.task_id}")
        ids.add(task.task_id)
        prompts.add(normalized)
    return tasks


def load_predictions(path: Path, expected_ids: set[str]) -> dict[str, str]:
    responses: dict[str, str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        tid, answer = row.get("task_id"), row.get("response")
        if not isinstance(tid, str) or tid not in expected_ids or tid in responses or not isinstance(answer, str):
            raise ValueError(f"Unexpected, duplicate, or invalid prediction at {path}:{number}")
        responses[tid] = answer
    missing = expected_ids - responses.keys()
    if missing:
        raise ValueError(f"{path}: missing {len(missing)} predictions, including {sorted(missing)[:5]}")
    return responses


def run_eval_from_predictions_jsonl(
    predictions_by_condition: dict[str, Path],
    loq_decode_speed_ratio: float,
    output_report_path: Path,
    *, manifest_path: Path, manifest_sha256: str,
) -> ShippingGateVerdict:
    """Grade all conditions against a sealed manifest; invoke only within a disposable isolated host."""
    import math

    if not math.isfinite(loq_decode_speed_ratio) or loq_decode_speed_ratio < 0:
        raise ValueError("Arc decode speed ratio must be finite and nonnegative")
    tasks = load_sealed_manifest(manifest_path, manifest_sha256)
    if set(predictions_by_condition) != set(EVAL_CONDITIONS):
        raise ValueError("Exactly five condition files are required, including the one-turn verifier diagnostic")
    expected = {task.task_id for task in tasks}
    responses = {cond: load_predictions(path, expected) for cond, path in predictions_by_condition.items()}
    grades_by_cond = {cond: [grade_single_response(task, cond, responses[cond][task.task_id]) for task in tasks]
                      for cond in EVAL_CONDITIONS}

    verdict = evaluate_shipping_gate(grades_by_cond, loq_decode_speed_ratio=loq_decode_speed_ratio)
    output_report_path.parent.mkdir(parents=True, exist_ok=True)
    output_report_path.write_text(
        json.dumps(
            {
                "verdict": asdict(verdict),
                "manifest_sha256": manifest_sha256.lower(),
                "source_leakage_audit": "Required separately; a digest verifies identity, not absence of contamination",
                "grades": {cond: [asdict(grade) for grade in grades] for cond, grades in grades_by_cond.items()},
                "condition_pass_rates_pct": {
                    cond: round(100.0 * sum(1 for g in gs if g.passed) / max(len(gs), 1), 2)
                    for cond, gs in grades_by_cond.items()
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return verdict


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-manifest", type=Path, help="Export bundled smoke prompts, NOT held-out data")
    parser.add_argument("--private-manifest", type=Path)
    parser.add_argument("--sealed-sha256")
    parser.add_argument("--predictions-dir", type=Path, help="A <condition>.jsonl file for each of the five conditions")
    parser.add_argument("--arc-decode-speed-ratio", type=float)
    parser.add_argument("--confirm-isolated-host", action="store_true", help="Required before running model-generated submissions")
    parser.add_argument("--out-json", type=Path, default=Path("artifacts/private_eval.json"))
    args = parser.parse_args()

    if args.private_manifest or args.predictions_dir:
        if (not args.confirm_isolated_host or not args.private_manifest or not args.sealed_sha256
                or not args.predictions_dir or args.arc_decode_speed_ratio is None or args.export_manifest):
            parser.error("Private grading requires a sealed manifest, all condition files, Arc speed ratio, and a disposable isolated host")
        try:
            verdict = run_eval_from_predictions_jsonl(
                {cond: args.predictions_dir / f"{cond}.jsonl" for cond in EVAL_CONDITIONS},
                args.arc_decode_speed_ratio, args.out_json, manifest_path=args.private_manifest,
                manifest_sha256=args.sealed_sha256,
            )
        except (ValueError, KeyError, OSError, TypeError) as error:
            parser.error(str(error))
        print(json.dumps({"measured_gates_passed": verdict.passed_all_gates, "report": str(args.out_json)}))
        raise SystemExit(not verdict.passed_all_gates)

    manifest = build_smoke_eval_manifest()
    if args.export_manifest is not None:
        args.export_manifest.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps({"task_id": t.task_id, "category": t.category, "prompt": t.prompt})
            for t in manifest
        ]
        args.export_manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(json.dumps({"exported_tasks": len(manifest), "path": str(args.export_manifest)}))
    else:
        by_cat: dict[str, int] = {}
        for t in manifest:
            by_cat[t.category] = by_cat.get(t.category, 0) + 1
        print(json.dumps({"smoke_only": True, "total_tasks": len(manifest), "categories": by_cat}, indent=2))


if __name__ == "__main__":
    main()
