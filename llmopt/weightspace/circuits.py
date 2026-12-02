"""Hyperoctahedral gauge group (Z_2^H x| S_H)^2 and cross-layer circuit invariants
for 1 -> H -> H -> 1 tanh MLPs.

Separates function-preserving symmetries:
  - Hyperoctahedral gauge G(p1, s1, p2, s2): exact function invariance f_G(x) == f(x)
from function-destroying wiring perturbations:
  - Independent row permutation R(p1, p2): preserves all neuron incoming norms and
    WeightReader token sets while breaking cross-layer connectivity.
"""
from __future__ import annotations

import torch


def apply_hyperoctahedral_gauge(
    weights: list[torch.Tensor],
    perm1: torch.Tensor,
    sign1: torch.Tensor,
    perm2: torch.Tensor,
    sign2: torch.Tensor,
) -> list[torch.Tensor]:
    """Apply (Z_2^H x| S_H)^2 hidden-neuron permutation + odd-activation sign gauge."""
    w1, b1, w2, b2, w3, b3 = weights
    s1 = sign1.to(dtype=w1.dtype, device=w1.device)
    s2 = sign2.to(dtype=w2.dtype, device=w2.device)
    return [
        w1[perm1] * s1[:, None],
        b1[perm1] * s1,
        s2[:, None] * w2[perm2][:, perm1] * s1[None, :],
        b2[perm2] * s2,
        w3[:, perm2] * s2[None, :],
        b3.clone(),
    ]


def apply_row_only_perm(
    weights: list[torch.Tensor],
    perm1: torch.Tensor,
    perm2: torch.Tensor,
) -> list[torch.Tensor]:
    """Permute incoming rows without permuting outgoing columns (destroys wiring)."""
    w1, b1, w2, b2, w3, b3 = weights
    return [w1[perm1], b1[perm1], w2[perm2], b2[perm2], w3.clone(), b3.clone()]


def extract_gauge_poly_paths17(weights: list[torch.Tensor]) -> torch.Tensor:
    """17 purely algebraic cross-layer polynomial path contractions on (w1, b1, W2, b2, w3, b3).
    Zero activation evaluations, zero spatial grid points; exact (Z_2^H x| S_H)^2 invariants."""
    w1 = weights[0][:, 0].double()
    b1 = weights[1].double()
    w2 = weights[2].double()
    b2 = weights[3].double()
    w3 = weights[4][0, :].double()
    b3 = weights[5][0].double()

    z_w = w2 @ w1
    z_b = w2 @ b1
    w2t_w3 = w2.T @ w3

    feats = [
        float(b3),
        float(w3 @ b2),
        float(w3 @ z_w),
        float(w3 @ z_b),
        float(w3 @ (w2 @ (w1.pow(3)))),
        float(w3 @ (w2 @ (w1.pow(2) * b1))),
        float(w3 @ (w2 @ (w1 * b1.pow(2)))),
        float(w3 @ (w2 @ (b1.pow(3)))),
        float(w3 @ (z_w.pow(3))),
        float(w3 @ (z_w.pow(2) * b2)),
        float(w3 @ (z_w * b2.pow(2))),
        float((w3.pow(3)) @ z_w),
        float(z_w.norm()),
        float(z_b.norm()),
        float(w2t_w3.norm()),
        float(z_w @ z_b),
        float(z_w @ b2),
    ]
    return torch.tensor(feats, dtype=torch.float32)


def extract_gauge_circuit22(weights: list[torch.Tensor]) -> torch.Tensor:
    """17 polynomial path contractions + 5 origin Maclaurin jet contractions (x = 0 only)."""
    poly17 = extract_gauge_poly_paths17(weights)
    w1 = weights[0][:, 0].double()
    b1 = weights[1].double()
    w2 = weights[2].double()
    b2 = weights[3].double()
    w3 = weights[4][0, :].double()
    b3 = weights[5][0].double()

    t1 = torch.tanh(b1)
    s1 = 1.0 - t1.pow(2)
    q1 = s1 * w1
    q2 = (-2.0 * t1 * s1) * w1.pow(2)
    q3 = (-2.0 * s1 * (1.0 - 3.0 * t1.pow(2))) * w1.pow(3)

    u2_0 = w2 @ t1 + b2
    t2 = torch.tanh(u2_0)
    s2 = 1.0 - t2.pow(2)
    beta2 = -2.0 * t2 * s2
    gamma2 = -2.0 * s2 * (1.0 - 3.0 * t2.pow(2))

    z1 = w2 @ q1
    z2 = w2 @ q2
    z3 = w2 @ q3

    c0 = float(w3 @ t2 + b3)
    c1 = float(w3 @ (s2 * z1))
    c2 = float(0.5 * (w3 @ (beta2 * z1.pow(2) + s2 * z2)))
    c3 = float((1.0 / 6.0) * (w3 @ (gamma2 * z1.pow(3) + 3.0 * beta2 * z1 * z2 + s2 * z3)))
    c_energy = float((s2.sqrt() * z1).norm())

    jet5 = torch.tensor([c0, c1, c2, c3, c_energy], dtype=torch.float32)
    return torch.cat([poly17, jet5], dim=0)
