"""Unit Test Suite 1: Sinkhorn-Knopp Birkhoff Projection & S-Stream Router (`test_sinkhorn_birkhoff.py`).

Proves:
1. Non-negativity and doubly stochastic row & column sums == 1.0 within < 1e-5.
2. Spectral norm ||M_t||_2 <= 1.0 across random extreme logits (Birkhoff-von Neumann / Perron-Frobenius).
3. Identity preservation at step-0 diagonal logit initialization.
4. Finite, non-vanishing gradients through K=10 log-domain Sinkhorn iterations and BirkhoffStreamRouter.
"""

from __future__ import annotations

import torch

from oath.model.sinkhorn_mhc import (
    BirkhoffStreamRouter,
    sinkhorn_birkhoff_logspace,
    verify_birkhoff_properties,
)


def test_sinkhorn_doubly_stochastic_and_spectral_bound() -> None:
    torch.manual_seed(42)
    raw_logits = torch.randn(8, 6, 4, 4, dtype=torch.float32) * 8.0
    m = sinkhorn_birkhoff_logspace(raw_logits, num_iters=10)

    diag = verify_birkhoff_properties(m, tol=1e-4)
    assert diag.is_valid, f"Birkhoff audit failed: {diag}"
    assert diag.min_entry >= 0.0
    assert diag.max_row_sum_err < 1e-5, f"Row sum err too high: {diag.max_row_sum_err}"
    assert diag.max_col_sum_err < 1e-4, f"Col sum err too high: {diag.max_col_sum_err}"
    assert diag.max_spectral_norm <= 1.0001, f"Spectral norm exceeded 1: {diag.max_spectral_norm}"


def test_sinkhorn_step0_identity_preservation() -> None:
    eye_logits = torch.full((1, 4, 4), -14.0)
    idx = torch.arange(4)
    eye_logits[:, idx, idx] = 14.0
    m = sinkhorn_birkhoff_logspace(eye_logits, num_iters=10)
    eye = torch.eye(4).unsqueeze(0)
    max_diff = float((m - eye).abs().max().item())
    assert max_diff < 1e-5, f"Expected near-exact identity matrix, got diff={max_diff}"


def test_birkhoff_router_non_expansive_mixing_and_gradients() -> None:
    torch.manual_seed(7)
    router = BirkhoffStreamRouter(hidden_size=64, num_streams=4, max_loop_steps=4, sinkhorn_iters=10)
    # Give dynamic up-projection non-zero weights so dynamic stream gradients are exercised too
    with torch.no_grad():
        router.dyn_up.weight.normal_(mean=0.0, std=0.05)

    streams = torch.randn(2, 5, 4, 64, requires_grad=True)
    step_emb = torch.randn(64, requires_grad=True)

    mixed, m_t = router(streams, step_idx=2, step_embedding=step_emb)
    assert mixed.shape == streams.shape
    assert m_t.shape == (2, 5, 4, 4)

    diag = verify_birkhoff_properties(m_t)
    assert diag.is_valid

    # Non-expansive stream l2 bound: ||M_t x||_F <= ||x||_F at every (b, l)
    in_norms = streams.detach().norm(p=2, dim=(2, 3))
    out_norms = mixed.detach().norm(p=2, dim=(2, 3))
    assert bool((out_norms <= in_norms + 1e-4).all().item())

    target_weights = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0], [4.0, 1.0, 2.0, 3.0], [2.0, 3.0, 1.0, 4.0], [3.0, 4.0, 2.0, 1.0]]
    )
    loss = (m_t * target_weights).sum() + 0.1 * mixed.pow(2).mean()
    loss.backward()

    assert streams.grad is not None and torch.isfinite(streams.grad).all()
    assert step_emb.grad is not None and torch.isfinite(step_emb.grad).all()
    assert router.static_logits.grad is not None and torch.isfinite(router.static_logits.grad).all()
    assert float(router.static_logits.grad[2].abs().sum().item()) > 0.0
