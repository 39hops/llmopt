"""Unit tests for Phase C rigorous outward-rounded `mpmath.iv` 1D/2D multilayer
zonotopes, 2D Lean 4 pathwise certificates, byte-aligned multi-band `WCRD`
containers, and executable two-part `WMDL` residual containers.
"""

from __future__ import annotations

from fractions import Fraction
import math

import numpy as np

from llmopt.weightspace.multilayer_cert import (
    MultilayerTanhMLP,
    certify_2d_sup_diff_adaptive_zonotope,
    certify_multilayer_sup_diff_zonotope,
    emit_lean_2d_2layer_pathwise_certificate,
    reduce_multilayer_tanh_mlp,
)
from llmopt.weightspace.reduction import (
    decode_self_contained_repr,
    decode_twopart_mdl_dataset_container,
    encode_multiband_spectral_container,
    encode_self_contained_repr,
    encode_twopart_mdl_dataset_container,
)


def test_rigorous_1d_zonotope_large_weight_and_narrow_domain_soundness() -> None:
    # Adversarial Case 1: Large-magnitude weights (|W| ~ 60) with near-cancelling rays:
    w1_a = np.array([[55.0], [-55.02], [28.5], [-28.45]], dtype=np.float64)
    b1_a = np.array([1.2, -1.19, -0.4, 0.41], dtype=np.float64)
    w2_a = np.array(
        [
            [42.0, 41.95, -18.0, -18.05],
            [-35.0, -35.02, 22.0, 21.98],
        ],
        dtype=np.float64,
    )
    b2_a = np.array([0.15, -0.25], dtype=np.float64)
    w3_a = np.array([[30.0, 29.8]], dtype=np.float64)
    b3_a = np.array([0.05], dtype=np.float64)
    net_a = MultilayerTanhMLP(weights=(w1_a, w2_a, w3_a), biases=(b1_a, b2_a, b3_a))

    net_b, info = reduce_multilayer_tanh_mlp(net_a, domain_half_width=2.0, cluster_tol=0.25, prune_tol=0.01)
    assert info["reduced_params"] < info["orig_params"]

    cert_large = certify_multilayer_sup_diff_zonotope(
        net_a, net_b, domain_half_width=2.0, n_subintervals=32, include_legacy_f64_comparison=True
    )
    assert cert_large["rigorous_iv"] is True
    assert cert_large["certified_argmax_lower"] <= cert_large["observed_grid_sup_lower"] + 1e-12
    assert cert_large["observed_grid_sup_lower"] <= cert_large["shared_affine_zonotope_bound"]
    assert cert_large["observed_grid_sup_lower"] <= cert_large["coupled_mvt_zonotope_bound"]
    assert "legacy_float64_zonotope_bound" in cert_large

    # Adversarial Case 2: Ultra-narrow domain `L = 1e-8`:
    cert_narrow = certify_multilayer_sup_diff_zonotope(
        net_a, net_b, domain_half_width=1e-8, n_subintervals=8, include_legacy_f64_comparison=True
    )
    xs_fine = np.linspace(-1e-8, 1e-8, 2049)
    fine_sup = float(np.max(np.abs(net_a.eval_np(xs_fine) - net_b.eval_np(xs_fine))))
    assert cert_narrow["certified_argmax_lower"] <= fine_sup + 1e-15
    assert fine_sup <= cert_narrow["shared_affine_zonotope_bound"]
    assert fine_sup <= cert_narrow["coupled_mvt_zonotope_bound"]


def test_2d_adaptive_zonotope_diagonal_ridge_and_cancellation() -> None:
    # 2D 2-hidden-layer network featuring a sharp diagonal ridge `x1 - x2` + radial cancellation:
    w1 = np.array(
        [
            [3.5, -3.5],
            [3.54, -3.47],
            [-2.0, -2.0],
            [2.02, 1.98],
            [0.8, 1.2],
        ],
        dtype=np.float64,
    )
    b1 = np.array([0.1, 0.12, -0.3, 0.31, -0.2], dtype=np.float64)
    w2 = np.array(
        [
            [1.8, 1.6, 1.1, 1.05, -0.4],
            [-1.2, -1.1, 0.9, 0.92, 0.7],
            [0.5, -0.45, -0.6, -0.58, 1.1],
        ],
        dtype=np.float64,
    )
    b2 = np.array([0.05, -0.1, 0.2], dtype=np.float64)
    w3 = np.array([[1.4, -1.1, 0.8]], dtype=np.float64)
    b3 = np.array([-0.05], dtype=np.float64)
    net2d = MultilayerTanhMLP(weights=(w1, w2, w3), biases=(b1, b2, b3))
    assert net2d.input_dim == 2

    red2d, red_info = reduce_multilayer_tanh_mlp(net2d, domain_half_width=1.5, cluster_tol=0.35, prune_tol=0.01)
    assert red_info["reduced_params"] < red_info["orig_params"]

    c2d = certify_2d_sup_diff_adaptive_zonotope(
        net2d,
        red2d,
        domain_half_width=1.5,
        initial_grid_per_axis=4,
        max_boxes=80,
        eval_grid_per_axis=129,
    )
    assert c2d["rigorous_iv"] is True
    assert c2d["certified_lower_bound"] <= c2d["observed_grid_sup_lower"] + 1e-12
    assert c2d["observed_grid_sup_lower"] <= c2d["adaptive_certified_upper"]
    assert c2d["adaptive_certified_upper"] <= c2d["coarse_combined_upper"] + 1e-12
    assert c2d["adaptive_certified_upper"] < c2d["coarse_naive_2d_interval_bound"]


def test_emit_lean_2d_2layer_pathwise_certificate_soundness() -> None:
    w1_orig = [
        (Fraction(3, 2), Fraction(-1, 1)),
        (Fraction(31, 20), Fraction(-19, 20)),
        (Fraction(-1, 2), Fraction(2, 1)),
    ]
    b1_orig = [Fraction(1, 5), Fraction(11, 50), Fraction(-3, 10)]
    cluster = [0, 0, 1]
    w1_red = [(Fraction(61, 40), Fraction(-39, 40)), (Fraction(-1, 2), Fraction(2, 1))]
    b1_red = [Fraction(21, 100), Fraction(-3, 10)]
    w2_orig = [
        [Fraction(4, 5), Fraction(3, 5), Fraction(-1, 2)],
        [Fraction(-3, 10), Fraction(-2, 5), Fraction(7, 10)],
    ]
    b2_orig = [Fraction(1, 10), Fraction(-1, 5)]
    w3_orig = [Fraction(5, 4), Fraction(-3, 4)]
    b3_orig = Fraction(1, 20)

    thm, eps_q = emit_lean_2d_2layer_pathwise_certificate(
        w1_orig=w1_orig,
        b1_orig=b1_orig,
        w2_orig=w2_orig,
        b2_orig=b2_orig,
        w3_orig=w3_orig,
        b3_orig=b3_orig,
        cluster_of_layer1=cluster,
        w1_red=w1_red,
        b1_red=b1_red,
        domain_half_width=Fraction(2),
        theorem_name="test_2d_pathwise_thm",
    )
    assert "sorry" not in thm
    assert "theorem test_2d_pathwise_thm (x1 x2 : ℝ)" in thm
    assert float(eps_q) > 0.0

    # Verify numeric 2D grid difference is strictly bounded by `float(eps_q)`:
    net_o = MultilayerTanhMLP(
        weights=(
            np.array([[float(a), float(b)] for a, b in w1_orig], dtype=np.float64),
            np.array([[float(v) for v in row] for row in w2_orig], dtype=np.float64),
            np.array([[float(v) for v in w3_orig]], dtype=np.float64),
        ),
        biases=(
            np.array([float(v) for v in b1_orig], dtype=np.float64),
            np.array([float(v) for v in b2_orig], dtype=np.float64),
            np.array([float(b3_orig)], dtype=np.float64),
        ),
    )
    w2_red_np = np.zeros((2, 2), dtype=np.float64)
    for j in range(2):
        for i in range(3):
            w2_red_np[j, cluster[i]] += float(w2_orig[j][i])
    net_r = MultilayerTanhMLP(
        weights=(
            np.array([[float(a), float(b)] for a, b in w1_red], dtype=np.float64),
            w2_red_np,
            np.array([[float(v) for v in w3_orig]], dtype=np.float64),
        ),
        biases=(
            np.array([float(v) for v in b1_red], dtype=np.float64),
            np.array([float(v) for v in b2_orig], dtype=np.float64),
            np.array([float(b3_orig)], dtype=np.float64),
        ),
    )
    g = np.linspace(-2.0, 2.0, 81)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    pts = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1)
    sup_emp = float(np.max(np.abs(net_o.eval_np(pts) - net_r.eval_np(pts))))
    assert sup_emp <= float(eps_q) + 1e-12


def test_multiband_wcrd_and_twopart_mdl_containers_exact_roundtrip() -> None:
    # 1. Orthonormal Legendre expansion of `f(x) = 0.5*x^3 - 0.8*x + 0.25` on `[-2, 2]`:
    nodes, weights = np.polynomial.legendre.leggauss(64)
    xs = 2.0 * nodes
    fx = 0.5 * (xs**3) - 0.8 * xs + 0.25
    coeffs = np.array(
        [
            float(np.sum(0.5 * weights * fx * math.sqrt(2 * m + 1) * np.polynomial.legendre.legval(nodes, [0] * m + [1])))
            for m in range(32)
        ],
        dtype=np.float64,
    )
    # Parseval identity check (`||f||_{L2}^2 == sum c_m^2`):
    l2_sq = float(np.sum(0.5 * weights * (fx**2)))
    assert abs(l2_sq - float(np.sum(coeffs**2))) < 1e-13

    # Multi-band allocation with 318 nominal bits (`6*15 + 10*12 + 12*9 = 90 + 120 + 108 = 318 bits` -> `40` payload bytes):
    blob, acc = encode_multiband_spectral_container(
        coeffs,
        bands=[(6, 15), (10, 12), (12, 9), (4, 0)],
        domain_half_width=2.0,
        basis="legendre",
    )
    assert acc["nominal_payload_bits"] == 318
    assert acc["packed_payload_bytes"] == 40
    assert acc["byte_alignment_padding_bits"] == 2
    assert acc["header_bytes"] == 12
    assert acc["band_descriptor_bytes"] == 6 + 6 + 6 + 2
    assert acc["total_container_bytes"] == len(blob) == 12 + 20 + 40

    dec = decode_self_contained_repr(blob)
    x_eval = np.linspace(-2.0, 2.0, 257)
    y_eval = 0.5 * (x_eval**3) - 0.8 * x_eval + 0.25
    rmse = float(np.sqrt(np.mean((dec["eval"](x_eval) - y_eval) ** 2)))
    assert rmse < 5e-4

    # 2. Executable Two-Part `WMDL` Container exact round-trip at `delta_y = 1e-3`:
    rng = np.random.default_rng(20261207)
    x_tr = np.linspace(-2.0, 2.0, 128)
    y_clean = 0.5 * (x_tr**3) - 0.8 * x_tr + 0.25
    y_noisy = y_clean + rng.normal(0.0, 0.02, size=x_tr.shape)

    compact_model = encode_self_contained_repr("legendre_int16", domain_half_width=2.0, coeffs=coeffs[:4])
    mdl_blob, mdl_stats = encode_twopart_mdl_dataset_container(x_tr, y_noisy, compact_model, delta_y=1e-3)
    null_blob, null_stats = encode_twopart_mdl_dataset_container(x_tr, y_noisy, b"", delta_y=1e-3)

    # Compact true degree-3 Legendre hypothesis + residual MUST beat raw data-only null code:
    assert mdl_stats["total_twopart_bytes"] < null_stats["total_twopart_bytes"]

    mdl_dec = decode_twopart_mdl_dataset_container(mdl_blob, x_tr)
    dy_f32 = mdl_dec["delta_y_fp32"]
    expected_qy = np.round(y_noisy / dy_f32).astype(np.int64)
    assert np.array_equal(mdl_dec["q_y"], expected_qy)
    assert np.allclose(mdl_dec["y_quant"], expected_qy.astype(np.float64) * dy_f32, atol=0.0, rtol=0.0)
