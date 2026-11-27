"""Symbolic (SymPy), Dimensional (Pint), & Conservation/Limit (RK4/Verlet) Physics Verifiers.

Implements Section 2.2 of the Oath 1.o Master Plan:
- Catches missing dimensionless factors (`1/2`, `2*pi`) via SymPy symbolic + multi-point checks.
- Catches dimensional inhomogeneity (e.g. momentum vs energy, wrong powers of c/hbar/g) via Pint.
- Catches non-conservative integrators (e.g. forward Euler energy blowup) via Hamiltonian drift
  and step-halving convergence order checks against DOP853 high-order integration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np
import pint
import sympy as sp
from scipy.integrate import solve_ivp


_UREG = pint.UnitRegistry()


@dataclass(frozen=True)
class PhysicsVerificationResult:
    """Outcome of symbolic, dimensional, conservation, or asymptotic limit verification."""

    passed: bool
    reason: str
    max_error: float = 0.0
    convergence_order: float | None = None


def verify_sympy_equivalence(
    candidate_expr: str,
    reference_expr: str,
    symbol_names: list[str],
    positive_symbols: bool = True,
    rtol: float = 1e-7,
) -> PhysicsVerificationResult:
    """Verify exact symbolic & numerical equivalence (rejecting wrong constants like missing 1/2 or 2*pi)."""
    assumptions = {"positive": True, "real": True} if positive_symbols else {"real": True}
    local_syms = {name: sp.Symbol(name, **assumptions) for name in symbol_names}
    safe_locals = {
        **local_syms,
        "pi": sp.pi,
        "E": sp.E,
        "I": sp.I,
        "sqrt": sp.sqrt,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "exp": sp.exp,
        "log": sp.log,
        "ln": sp.log,
    }

    try:
        cand = sp.sympify(candidate_expr, locals=safe_locals)
        ref = sp.sympify(reference_expr, locals=safe_locals)
    except (sp.SympifyError, SyntaxError, TypeError) as exc:
        return PhysicsVerificationResult(passed=False, reason=f"sympy_parse_error:{exc}")

    try:
        diff_simplified = sp.simplify(sp.trigsimp(cand - ref))
        if diff_simplified == 0:
            return PhysicsVerificationResult(passed=True, reason="symbolic_exact_zero", max_error=0.0)
    except Exception:
        pass

    # Multi-point deterministic numerical falsification check (catches 1/2, 2*pi, sign errors)
    rng = np.random.default_rng(20261126)
    max_rel_err = 0.0
    syms_ordered = [local_syms[name] for name in symbol_names]
    cand_fn = sp.lambdify(syms_ordered, cand, modules="numpy")
    ref_fn = sp.lambdify(syms_ordered, ref, modules="numpy")

    for _ in range(12):
        vals = rng.uniform(0.35, 2.75, size=len(syms_ordered))
        try:
            c_val = complex(cand_fn(*vals))
            r_val = complex(ref_fn(*vals))
        except Exception as exc:
            return PhysicsVerificationResult(passed=False, reason=f"numeric_eval_error:{exc}")
        if not (np.isfinite(c_val.real) and np.isfinite(c_val.imag)):
            return PhysicsVerificationResult(passed=False, reason="non_finite_candidate_value")
        rel_err = abs(c_val - r_val) / max(abs(r_val), 1e-12)
        max_rel_err = max(max_rel_err, float(rel_err))

    if max_rel_err <= rtol:
        return PhysicsVerificationResult(passed=True, reason="numeric_multipoint_match", max_error=max_rel_err)
    return PhysicsVerificationResult(
        passed=False,
        reason=f"symbolic_and_numeric_mismatch:max_rel_err={max_rel_err:.3e}",
        max_error=max_rel_err,
    )


def verify_dimensional_consistency(
    formula_expr: str,
    variable_units: Mapping[str, str],
    expected_output_unit: str,
) -> PhysicsVerificationResult:
    """Evaluate formula using Pint quantities to verify strict dimensional homogeneity."""
    env: dict[str, object] = {
        "pi": math.pi,
        "sqrt": np.sqrt,
    }
    for idx, (var_name, unit_str) in enumerate(variable_units.items()):
        # Assign distinct prime-ish magnitudes so accidental cancellations don't mask errors
        mag = 1.3 + 0.37 * idx
        try:
            env[var_name] = mag * _UREG.parse_expression(unit_str)
        except Exception as exc:
            return PhysicsVerificationResult(passed=False, reason=f"invalid_var_unit:{var_name}:{exc}")

    try:
        expected_q = 1.0 * _UREG.parse_expression(expected_output_unit)
    except Exception as exc:
        return PhysicsVerificationResult(passed=False, reason=f"invalid_expected_unit:{exc}")

    try:
        result = eval(formula_expr, {"__builtins__": {}}, env)  # noqa: S307
    except pint.DimensionalityError as exc:
        return PhysicsVerificationResult(passed=False, reason=f"dimensionality_error:{exc}")
    except Exception as exc:
        return PhysicsVerificationResult(passed=False, reason=f"formula_eval_error:{exc}")

    if isinstance(result, (int, float)):
        if expected_q.dimensionless:
            return PhysicsVerificationResult(passed=True, reason="dimensionless_consistent")
        return PhysicsVerificationResult(
            passed=False,
            reason=f"expected_{expected_q.dimensionality}_got_dimensionless",
        )

    if not hasattr(result, "dimensionality"):
        return PhysicsVerificationResult(passed=False, reason="non_quantity_result")

    if result.dimensionality != expected_q.dimensionality:
        return PhysicsVerificationResult(
            passed=False,
            reason=f"dimension_mismatch:got={result.dimensionality},expected={expected_q.dimensionality}",
        )
    return PhysicsVerificationResult(passed=True, reason=f"dimensions_verified:{result.dimensionality}")


def verify_hamiltonian_conservation(
    integrator_fn: Callable[[np.ndarray, float, int], np.ndarray],
    energy_fn: Callable[[np.ndarray], float],
    rhs_fn: Callable[[float, np.ndarray], np.ndarray],
    y0: np.ndarray,
    total_time: float = 10.0,
    coarse_steps: int = 500,
    max_relative_energy_drift: float = 1e-3,
    min_convergence_order: float = 1.8,
) -> PhysicsVerificationResult:
    """Verify energy conservation AND numerical convergence order against DOP853 reference.

    Rejects naive Forward Euler (which gains spurious energy on oscillatory Hamiltonians and has p=1).
    """
    dt_coarse = total_time / float(coarse_steps)
    dt_fine = total_time / float(coarse_steps * 2)

    try:
        traj_coarse = np.asarray(integrator_fn(y0.copy(), dt_coarse, coarse_steps), dtype=np.float64)
        traj_fine = np.asarray(integrator_fn(y0.copy(), dt_fine, coarse_steps * 2), dtype=np.float64)
    except Exception as exc:
        return PhysicsVerificationResult(passed=False, reason=f"integrator_runtime_error:{exc}")

    if traj_coarse.shape != (coarse_steps + 1, y0.shape[0]):
        return PhysicsVerificationResult(
            passed=False,
            reason=f"unexpected_trajectory_shape:{traj_coarse.shape}",
        )

    e0 = float(energy_fn(traj_coarse[0]))
    energies = np.array([float(energy_fn(state)) for state in traj_coarse], dtype=np.float64)
    if not np.all(np.isfinite(energies)):
        return PhysicsVerificationResult(passed=False, reason="non_finite_energy")

    max_drift = float(np.max(np.abs(energies - e0)) / max(abs(e0), 1e-12))
    if max_drift > max_relative_energy_drift:
        return PhysicsVerificationResult(
            passed=False,
            reason=f"energy_conservation_violated:drift={max_drift:.3e}>{max_relative_energy_drift:.3e}",
            max_error=max_drift,
        )

    # High-order DOP853 independent numerical reference at T = total_time
    sol = solve_ivp(rhs_fn, (0.0, total_time), y0.copy(), method="DOP853", rtol=1e-12, atol=1e-14)
    y_ref = sol.y[:, -1]

    err_coarse = float(np.linalg.norm(traj_coarse[-1] - y_ref))
    err_fine = float(np.linalg.norm(traj_fine[-1] - y_ref))

    if err_fine < 1e-12 and err_coarse < 1e-10:
        order = 4.0
    else:
        order = math.log2(max(err_coarse, 1e-15) / max(err_fine, 1e-15))

    if order < min_convergence_order:
        return PhysicsVerificationResult(
            passed=False,
            reason=f"convergence_order_too_low:{order:.2f}<{min_convergence_order:.2f}",
            max_error=err_fine,
            convergence_order=round(order, 3),
        )

    return PhysicsVerificationResult(
        passed=True,
        reason="hamiltonian_and_order_verified",
        max_error=max_drift,
        convergence_order=round(order, 3),
    )


def verify_small_angle_pendulum_limit(
    period_fn: Callable[[float, float, float], float],
    length_m: float = 2.45,
    gravity_m_s2: float = 9.80665,
    theta0_rad: float = 1e-3,
    rtol: float = 1e-4,
) -> PhysicsVerificationResult:
    """Verify nonlinear pendulum period Function(L, g, theta0) reduces to 2*pi*sqrt(L/g) as theta0 -> 0."""
    try:
        cand_period = float(period_fn(length_m, gravity_m_s2, theta0_rad))
    except Exception as exc:
        return PhysicsVerificationResult(passed=False, reason=f"period_eval_error:{exc}")

    # Exact 2nd-order elliptic expansion: T = 2*pi*sqrt(L/g) * (1 + theta0^2 / 16)
    analytic = 2.0 * math.pi * math.sqrt(length_m / gravity_m_s2) * (1.0 + (theta0_rad ** 2) / 16.0)
    rel_err = abs(cand_period - analytic) / analytic
    if rel_err > rtol:
        return PhysicsVerificationResult(
            passed=False,
            reason=f"small_angle_limit_failed:got={cand_period:.6f},expected={analytic:.6f}",
            max_error=rel_err,
        )
    return PhysicsVerificationResult(passed=True, reason="small_angle_limit_verified", max_error=rel_err)
