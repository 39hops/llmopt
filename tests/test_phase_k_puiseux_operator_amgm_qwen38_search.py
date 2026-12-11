"""Unit tests for Phase K mathematical modules, cold binary codecs (`WRLU\\x01`,
`WQPK\\x01`, `WQOT\\x01`, `WIMP\\x02`), Lean 4 (`v4.33.0-rc2`) certificate specs,
and committed Phase K receipts in `logs/research_2026_12_11k/`.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from llmopt.weightspace.amgm_butterfly_and_qwen38_parity import (
    _block128_quantize_dequantize_fp32_clean,
    _holo_rms_norm_np,
    _nonholo_naive_rms_norm_np,
    cold_unpack_wqpk_block128_bitstream,
    compute_sensitivity_heterogeneity_diagnostics,
    fwht_normalized_np,
    pack_wqpk_block128_bitstream,
    waterfill_integer_bits,
)
from llmopt.weightspace.exact_operator_quotient_irka_and_commutant import (
    cold_decode_wqot_and_evaluate_all_views,
    pack_wqot_quotient_container,
    poly_extgcd_q,
    run_commutant_discovery_and_perturbation_study,
)
from llmopt.weightspace.factorial_jepa_certified_search_dag_and_wimp import (
    cold_decode_and_certify_wimp2,
    encode_wimp2_container,
    run_hierarchical_certified_search_and_epistemic_study,
    sturm_real_root_count_exact_q,
)
from llmopt.weightspace.periodic_width_relu_rank2_and_tradeoff import (
    _fast_verified_farkas_infeasible,
    _pack_wrlu_rational_witness,
    cold_decode_and_verify_wrlu_exact_fraction,
    extract_rank1_width2_relu_obstruction,
)
from llmopt.weightspace.puiseux_pendulum_and_lean_k import (
    _compute_a5_commutator_witness_pairs,
    emit_lean_phase_k_suite,
)

ROOT = Path(__file__).resolve().parents[1]
REC_DIR = ROOT / "logs" / "research_2026_12_11k"


def test_lean_phase_k_12_specs_zero_sorry_zero_native_decide() -> None:
    lean_src, specs = emit_lean_phase_k_suite()
    assert len(specs) == 12
    assert [s.cert_id for s in specs] == [f"PK_CERT_{i}" for i in range(1, 13)]
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
    assert "push_neg" not in lean_src
    a5_pairs = _compute_a5_commutator_witness_pairs()
    assert len(a5_pairs) == 60


def test_rank1_width2_relu_continuous_obstruction_extractor_all_cases() -> None:
    rng = np.random.default_rng(202612)
    for p in (3, 4, 5, 11, 17, 31):
        for trial in range(12):
            alpha = rng.standard_normal(p) + np.pi * rng.uniform(-1.0, 1.0, p)
            beta = rng.standard_normal(p) + np.sqrt(2.0) * rng.uniform(-1.0, 1.0, p)
            if trial % 2 == 1:
                # Force Case 2: (argmin(alpha) + argmin(beta)) % p == (argmax(alpha) + argmax(beta)) % p
                alpha = np.linspace(-2.0, 3.0, p)
                beta = np.linspace(-1.5, 2.5, p)
                # Swap beta[0] and beta[p-1] so (0 + (p-1)) % p == ((p-1) + 0) % p == p - 1!
                beta[0], beta[-1] = -5.0, 6.0
                beta[0], beta[-1] = 6.0, -5.0  # argmin(alpha)=0, argmin(beta)=p-1 -> sum p-1; argmax(alpha)=p-1, argmax(beta)=0 -> sum p-1
            obs = extract_rank1_width2_relu_obstruction(alpha, beta)
            assert obs["type"] in ("DISTINCT_CLASS_TIE", "ALTERNATING_QUADRUPLE")
            if obs["type"] == "ALTERNATING_QUADRUPLE":
                q = obs["quad"]
                sums = [float(alpha[a] + beta[b]) for a, b in q]
                assert sums[0] < sums[1] < sums[2] < sums[3]
                cls = [(a + b) % p for a, b in q]
                assert cls[0] == cls[2] and cls[1] == cls[3] and cls[0] != cls[1]


def test_fast_verified_farkas_and_wrlu_exact_fraction_codec() -> None:
    # System w >= 0, -w1 - w2 >= 1 is strictly infeasible:
    assert _fast_verified_farkas_infeasible([[Fraction(-1), Fraction(-1)]], exact_fallback=True)
    # System w >= 0, w1 >= 1 is strictly feasible:
    assert not _fast_verified_farkas_infeasible([[Fraction(1), Fraction(0)]], exact_fallback=True)

    # Exact p = 2 XOR width-2 1-layer ReLU witness in WRLU\x01:
    u_xor = np.array([[0.0, 0.0], [1.0, -1.0]], dtype=np.float32)
    v_xor = np.array([[0.0, 0.0], [-1.0, 1.0]], dtype=np.float32)
    b0 = np.array([0.0, 0.0], dtype=np.float32)
    w_out = np.array([[-2.0, -2.0], [2.0, 2.0]], dtype=np.float32)
    b_out = np.array([0.5, -0.5], dtype=np.float32)
    blob = _pack_wrlu_rational_witness(2, 1, False, [u_xor, v_xor, b0, w_out, b_out])
    ver = cold_decode_and_verify_wrlu_exact_fraction(blob)
    assert ver["exact_100pct_verified"] is True
    assert ver["min_logit_margin_float"] >= 0.99


def test_amgm_router_fwht_wqpk_and_holomorphic_rmsnorm() -> None:
    # FWHT is symmetric & orthonormal involution:
    x = np.random.default_rng(7).standard_normal((5, 64))
    hx = fwht_normalized_np(x)
    assert np.allclose(np.linalg.norm(hx, axis=-1), np.linalg.norm(x, axis=-1), atol=1e-12)
    assert np.allclose(fwht_normalized_np(hx), x, atol=1e-12)

    # Isotropic sensitivities -> router abstains; 200x skew -> router selects water-filling:
    cnts = np.full(16, 512, dtype=np.int64)
    d_iso = compute_sensitivity_heterogeneity_diagnostics(np.ones(16) * 512.0, cnts, metadata_bytes=32)
    assert d_iso["router_decision"] == "ROUTE_UNIFORM_ABSTAIN"
    s_skew = np.geomspace(1.0, 400.0, 16) * 512.0
    d_skew = compute_sensitivity_heterogeneity_diagnostics(s_skew, cnts, metadata_bytes=32)
    assert d_skew["router_decision"] == "ROUTE_VARIABLE_BIT_WATERFILL"
    bits = waterfill_integer_bits(s_skew, cnts, int(np.sum(cnts)) * 4)
    assert int(np.sum(bits * cnts)) <= int(np.sum(cnts)) * 4

    # Cold WQPK\x01 bit-packing matches float32 block-128 quantizer bit-identically across 3, 4, 6 bits:
    w = torch.randn(8, 256, dtype=torch.float32)
    for b_w in (3, 4, 6):
        ref_deq, _ = _block128_quantize_dequantize_fp32_clean(w, b_w)
        blob = pack_wqpk_block128_bitstream(w, b_w)
        unp = cold_unpack_wqpk_block128_bitstream(blob)
        assert float((ref_deq - unp).abs().max().item()) == 0.0

    # Holomorphic sum(z^2) complex-step vs exact analytical JVP and naive |z|^2 failure:
    xr = np.array([[1.2, -0.7, 0.4, 1.9]], dtype=np.float64)
    v = np.array([[0.3, -0.5, 0.8, -0.2]], dtype=np.float64)
    gw = np.array([1.1, 0.9, 1.3, 0.8], dtype=np.float64)
    h = 1e-12
    jvp_holo = np.imag(_holo_rms_norm_np(xr + 1j * h * v, gw)) / h
    jvp_bad = np.imag(_nonholo_naive_rms_norm_np(xr + 1j * h * v, gw)) / h
    r_val = np.sqrt(np.mean(xr * xr, axis=-1, keepdims=True) + 1e-6)
    jvp_exact = (v / r_val - xr * np.mean(xr * v, axis=-1, keepdims=True) / (r_val**3)) * gw
    assert np.linalg.norm(jvp_holo - jvp_exact) < 1e-14
    assert np.linalg.norm(jvp_bad - jvp_exact) > 1e-2


def test_wqot_quotient_jordan_hermite_and_d4_commutant() -> None:
    # Exact polynomial ExtGCD over Q for m_A(t) = t^2 - 4t + 3 and (t + 1):
    m_a = [Fraction(3), Fraction(-4), Fraction(1)]
    t_p1 = [Fraction(1), Fraction(1)]
    g, u, v = poly_extgcd_q(t_p1, m_a)
    assert g == [Fraction(1)]
    assert u == [Fraction(5, 8), Fraction(-1, 8)]
    assert v == [Fraction(1, 8)]

    # Cold WQOT\x01 on defective 2x2 Jordan block J_2(2.0) = [[2, 1], [0, 2]]:
    a_j = np.array([[2.0, 1.0], [0.0, 2.0]], dtype=np.float64)
    b_j = np.array([0.5, 1.2], dtype=np.float64)
    c_j = np.array([[1.0, -0.4]], dtype=np.float64)
    moms = np.array([c_j @ np.linalg.matrix_power(a_j, k) @ b_j for k in range(2)]).reshape(2, 1)
    # Minimal polynomial (t - 2)^2 = 4 - 4t + t^2:
    blob = pack_wqot_quotient_container(np.array([4.0, -4.0, 1.0]), moms, use_fp64=True)
    dec = cold_decode_wqot_and_evaluate_all_views(blob, [3], [1.0], [0.5])
    assert abs(float(dec["power_preds"][0, 0]) - float((c_j @ np.linalg.matrix_power(a_j, 3) @ b_j)[0])) < 1e-12
    true_exp = math.exp(-1.0) * (c_j @ np.array([[1.0, -0.5], [0.0, 1.0]]) @ b_j)[0]
    assert abs(float(dec["exp_preds"][0, 0]) - float(true_exp)) < 1e-13

    comm = run_commutant_discovery_and_perturbation_study()
    assert comm["linear_commutant_and_group_discovery"]["d4_blindly_discovered_group_order"] == 8
    assert comm["linear_commutant_and_group_discovery"]["d4_discovered_intertwiner_algebra_dim"] == 36


def test_wimp2_three_branch_quintic_and_certified_search_epistemics() -> None:
    # P(z) = z^5 - z - 3/20 has 3 distinct real roots on R:
    p_coeffs = [Fraction(-3, 20), Fraction(-1), Fraction(0), Fraction(0), Fraction(0), Fraction(1)]
    assert sturm_real_root_count_exact_q(p_coeffs) == 3

    bj_terms = [(5, 0, Fraction(1)), (1, 0, Fraction(-1)), (0, 1, Fraction(-1))]
    c_mid = cold_decode_and_certify_wimp2(
        encode_wimp2_container(bj_terms, Fraction(-2, 5), Fraction(2, 5)),
        Fraction(3, 20),
    )
    assert c_mid["certified_unique_branch"] is True
    assert c_mid["certified_max_root_abs_error"] < 1e-15

    c_bad = cold_decode_and_certify_wimp2(
        encode_wimp2_container(bj_terms, Fraction(-6, 5), Fraction(6, 5)),
        Fraction(3, 20),
    )
    assert c_bad["certified_unique_branch"] is False

    srch = run_hierarchical_certified_search_and_epistemic_study()
    assert srch["all_6_epistemic_outcomes_exact"] is True
    ch = srch["ten_strategy_dynamic_rewrite_benchmark"]["S07_Contraction_Hierarchy_Highway_AStar_CertifiedLB"]
    assert ch["solvable_6_global_optimum_found"] == 6
    assert ch["certified_global_optimality_early_terminations"] == 6


def test_phase_k_committed_receipts_strict_json_and_zero_host_paths() -> None:
    expected = [
        "phase_k_reconciliation0_puiseux_monodromy1_lie_poincare1_and_lean67.json",
        "periodic_width1_0_relu_rank2_1_and_width_precision_tradeoff0.json",
        "amgm_isoperimetric0_butterfly0_and_qwen38_parity_hybrid_holo1.json",
        "exact_operator_quotient0_irka1_and_commutant_discovery1.json",
        "factorial_jepa1_predictive_op0_certified_search1_dag1_and_wimp1.json",
    ]
    for fname in expected:
        p = REC_DIR / fname
        assert p.exists(), f"Missing receipt {fname}"
        txt = p.read_text(encoding="utf-8")
        assert "/Users/" not in txt and "/Volumes/" not in txt
        data = json.loads(
            txt,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-strict JSON constant {c} in {fname}")),
        )
        assert data["scipy_imported"] is False
        assert data["baseline_main_sha"] == "711078538bfdd3a3414288c2174aa241bf43c346"
        sp = ROOT / data["script_relpath"]
        assert hashlib.sha256(sp.read_bytes()).hexdigest() == data["script_sha256"], f"script_sha256 mismatch in {fname}"
        for mod_rel, exp_sha in data["module_sha256s"].items():
            mp = ROOT / mod_rel
            assert hashlib.sha256(mp.read_bytes()).hexdigest() == exp_sha, f"module_sha256 mismatch for {mod_rel} in {fname}"
