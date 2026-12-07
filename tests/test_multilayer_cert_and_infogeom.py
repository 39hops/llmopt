from __future__ import annotations

from fractions import Fraction

import numpy as np
import torch

from llmopt.weightspace.multilayer_cert import (
    MultilayerTanhMLP,
    certify_multilayer_sup_diff_zonotope,
    compute_1d_tanh_pullback_metric,
    emit_lean_2layer_pathwise_certificate,
)
from llmopt.weightspace.reduction import propagate_multilayer_tanh_lipschitz_bounds


def test_multilayer_zonotope_tighter_than_naive_lipschitz_and_sound() -> None:
    rng = np.random.default_rng(1206)
    w0 = rng.normal(0.0, 0.9, size=(8, 1))
    b0 = rng.normal(0.0, 0.4, size=(8,))
    w0[1] = w0[0] + 0.015
    b0[1] = b0[0] - 0.01
    w0[3] = -w0[2] + 0.01
    b0[3] = -b0[2] - 0.012
    ws_torch = [
        torch.tensor(w0, dtype=torch.float64),
        torch.tensor(b0, dtype=torch.float64),
        torch.tensor(rng.normal(0.0, 0.85, size=(8, 8)), dtype=torch.float64),
        torch.tensor(rng.normal(0.0, 0.4, size=(8,)), dtype=torch.float64),
        torch.tensor(rng.normal(0.0, 0.85, size=(8, 8)), dtype=torch.float64),
        torch.tensor(rng.normal(0.0, 0.4, size=(8,)), dtype=torch.float64),
        torch.tensor(rng.normal(0.0, 0.7, size=(1, 8)), dtype=torch.float64),
        torch.tensor([0.15], dtype=torch.float64),
    ]

    naive = propagate_multilayer_tanh_lipschitz_bounds(
        weights_orig=ws_torch,
        domain_L=2.0,
        cluster_cos_tol=0.08,
        prune_tol=0.01,
    )
    assert naive["reduced_params"] < naive["orig_params"]

    orig = MultilayerTanhMLP.from_torch_list(ws_torch)
    red = MultilayerTanhMLP.from_torch_list(naive["reduced_weights"])
    zono = certify_multilayer_sup_diff_zonotope(orig, red, domain_half_width=2.0, n_subintervals=32)

    assert zono["coupled_mvt_zonotope_bound"] >= zono["observed_grid_sup_lower"]
    assert zono["shared_affine_zonotope_bound"] >= zono["observed_grid_sup_lower"]
    assert zono["coupled_mvt_zonotope_bound"] < naive["certified_sup_bound"]


def test_2layer_pathwise_lean_certificate_generation() -> None:
    lean_code, eps_q = emit_lean_2layer_pathwise_certificate(
        w1_orig=[Fraction(2), Fraction(201, 100), Fraction(-1), Fraction(-99, 100)],
        b1_orig=[Fraction(1, 2), Fraction(51, 100), Fraction(-1, 3), Fraction(-34, 100)],
        w2_orig=[
            [Fraction(3, 4), Fraction(-1, 2), Fraction(2, 5), Fraction(1, 5)],
            [Fraction(-1, 3), Fraction(2, 3), Fraction(-3, 5), Fraction(1, 4)],
        ],
        b2_orig=[Fraction(1, 10), Fraction(-1, 5)],
        w3_orig=[Fraction(6, 5), Fraction(-4, 5)],
        b3_orig=Fraction(1, 8),
        cluster_of_layer1=[0, 0, 1, 1],
        w1_red=[Fraction(2), Fraction(-1)],
        b1_red=[Fraction(1, 2), Fraction(-1, 3)],
        domain_half_width=Fraction(2),
        theorem_name="unit_2layer_cert",
    )
    assert eps_q > 0
    assert "sorry" not in lean_code
    assert "theorem unit_2layer_cert" in lean_code


def test_pullback_metric_sussmann_nullspace_and_local_vs_global() -> None:
    # Two identical hidden rays `(w1=1.5, b1=0.4)` + one distinct ray `(w1=-2.0, b1=0.3)`:
    # Total params = 3*3 + 1 = 10; intrinsic 2-unit net has 3*2 + 1 = 7 DOF -> exact 3D nullspace!
    # 1 globally exact output-weight split `dw2 = (+1, -1)` + 2 locally-null-only preact splits `dw1`, `db1`!
    w1 = np.array([1.5, 1.5, -2.0], dtype=np.float64)
    b1 = np.array([0.4, 0.4, 0.3], dtype=np.float64)
    w2 = np.array([0.8, 1.2, -0.9], dtype=np.float64)
    b2 = 0.25

    res = compute_1d_tanh_pullback_metric(w1, b1, w2, b2, domain_half_width=2.0, n_quad=64)
    assert res["param_dim"] == 10
    assert res["nullspace_dim"] == 3
    assert res["algebraic_rank"] == 7

    # Verify `local null != global equivalence`: step along `(dw1_0, dw1_1) = (+1/0.8, -1/1.2)`
    # has ZERO first-order directional derivative `v^T G v == 0`, yet NONZERO finite-step L2 function change!
    v_local_only = np.zeros(10, dtype=np.float64)
    v_local_only[0] = 1.0 / 0.8
    v_local_only[1] = -1.0 / 1.2
    quad_form = float(v_local_only @ res["G"] @ v_local_only)
    assert abs(quad_form) < 1e-14

    xs = np.linspace(-2.0, 2.0, 513)
    f0 = w2[0] * np.tanh(w1[0] * xs + b1[0]) + w2[1] * np.tanh(w1[1] * xs + b1[1]) + w2[2] * np.tanh(w1[2] * xs + b1[2]) + b2
    step = 0.3
    w1_step = w1 + step * v_local_only[:3]
    f_step = w2[0] * np.tanh(w1_step[0] * xs + b1[0]) + w2[1] * np.tanh(w1_step[1] * xs + b1[1]) + w2[2] * np.tanh(w1_step[2] * xs + b1[2]) + b2
    l2_diff = float(np.sqrt(np.mean((f_step - f0) ** 2)))
    assert l2_diff > 0.01
