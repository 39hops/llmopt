"""Unit tests for Phase L mathematical modules, Lean 4 (`v4.33.0-rc2`) `PL_CERT_1..13`
specifications, cold binary containers (`WRPR\\x01`, `WQOT\\x02`), exact rational
Simplicial CAD Bernstein-Farkas & Sturm guards, converged Block Subspace SVD,
and committed Phase L receipts in `logs/research_2026_12_12l/`.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from llmopt.weightspace.cad_mod3_quotient_irka_and_bounds import (
    _verify_bernstein_farkas_triangle_exact_q,
    cold_decode_wqot_v2_companion_rootfree,
    derive_autonomous_admissible_cost_lower_bound,
    pack_wqot_v2_companion_container,
    sturm_count_real_roots_closed_interval_exact_q,
    verify_exact_rational_equivalence_sturm,
    yun_squarefree_factorization_exact_q,
)
from llmopt.weightspace.factorial_jepa_certified_search_dag_and_wimp import (
    _add,
    _c,
    _div,
    _mul,
    _sub,
    _v,
)
from llmopt.weightspace.kl_puiseux_and_lean_l import (
    compute_sensitivity_kl_diagnostics,
    emit_lean_phase_l_suite,
    run_priority_zero_repairs_study,
    solve_exact_discrete_bit_allocation_dp,
)
from llmopt.weightspace.qwen38_multilayer_transport_and_holo_atlas import (
    converged_block_subspace_svd,
)
from llmopt.weightspace.structural_recovery_and_portfolio import (
    cold_unpack_wrpr_container,
    pack_wrpr_container,
)

ROOT = Path(__file__).resolve().parents[1]
REC_DIR = ROOT / "logs" / "research_2026_12_12l"


def test_lean_phase_l_13_specs_zero_sorry_zero_native_decide() -> None:
    lean_src, specs = emit_lean_phase_l_suite()
    assert len(specs) == 13
    assert [s.cert_id for s in specs] == [f"PL_CERT_{i}" for i in range(1, 14)]
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
    assert "linear_combination" not in lean_src


def test_priority_zero_repairs_and_sensitivity_kl_identity() -> None:
    rep = run_priority_zero_repairs_study()
    assert rep["wqot_exp_neg_tA_sign_repair"]["exact_offdiag_entry_negative"] < -0.19
    assert rep["wqot_exp_neg_tA_sign_repair"]["repaired_mpmath_iv_encloses_full_2x2_matrix"] is True
    assert rep["circulant_t2_fft_convention_repair"]["repaired_fft_ifft_rel_err"] < 1e-13
    assert rep["rank1_extractor_oplogp_upgrade"]["all_verified"] is True

    s2 = np.array([0.5, 2.0, 8.0, 32.0], dtype=np.float64)
    n_i = np.array([512, 256, 1024, 256], dtype=np.int64)
    diag = compute_sensitivity_kl_diagnostics(s2, n_i, metadata_bits_total=64.0)
    assert diag["exp_kl_minus_am_gm_abs_diff"] < 1e-13
    dp = solve_exact_discrete_bit_allocation_dp(s2, n_i, mean_bits_target=4.0, metadata_bits_total=64.0)
    assert dp["feasible_within_budget"] is True
    assert dp["payload_plus_meta_bits"] <= 4 * int(np.sum(n_i))


def test_cold_wrpr_container_and_converged_block_subspace_svd() -> None:
    rng = np.random.default_rng(1212)
    u_true = rng.standard_normal((32, 3))
    v_true = rng.standard_normal((3, 64))
    w_orig = 0.2 * rng.standard_normal((32, 64)) + u_true @ v_true
    g_d = np.diag(np.exp(np.linspace(-1.0, 2.0, 32)))
    g_inv = np.diag(np.exp(-np.linspace(-1.0, 2.0, 32)))
    cx_d = np.diag(np.exp(np.linspace(-0.5, 1.5, 64)))
    cx_inv = np.diag(np.exp(-np.linspace(-0.5, 1.5, 64)))

    blob4 = pack_wrpr_container(w_orig, base_bits=4, repair_kind="none", block_size=64)
    blob_rep = pack_wrpr_container(
        w_orig,
        base_bits=4,
        repair_kind="task_lowrank",
        rank_r=4,
        g_sqrt=g_d,
        g_pinv_sqrt=g_inv,
        cx_sqrt=cx_d,
        cx_pinv_sqrt=cx_inv,
        block_size=64,
    )
    w4, _, _ = cold_unpack_wrpr_container(blob4)
    w_rep, _, _ = cold_unpack_wrpr_container(blob_rep)
    err4 = float(np.linalg.norm(g_d @ (w_orig - w4) @ cx_d, "fro"))
    err_rep = float(np.linalg.norm(g_d @ (w_orig - w_rep) @ cx_d, "fro"))
    assert err_rep < 0.65 * err4

    # Converged Block Subspace SVD resolves closely spaced singular values cleanly:
    u_q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    v_q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    s_exact = np.concatenate([np.array([6.2, 4.15, 4.12, 2.55, 2.29, 2.26]), np.linspace(1.5, 0.1, 58)])
    mat = (u_q * s_exact[None, :]) @ v_q.T
    svd_res = converged_block_subspace_svd(
        lambda v: mat @ v, lambda u: mat.T @ u, dim=64, k_top=6, block_b=12, n_iters=18, seed=7
    )
    assert svd_res["strictly_descending"] is True
    assert svd_res["max_rel_forward_residual"] < 1e-10
    assert svd_res["left_orthonormality_frob_err"] < 1e-13
    assert np.max(np.abs(np.array(svd_res["singular_values"]) - s_exact[:6])) < 1e-10


def test_bernstein_farkas_wqot_v2_yun_and_sturm_guards() -> None:
    # 1. Exact Bernstein-Farkas cancellation on a weak-tie diagonal segment [(0,0), (1,1), (0,1)]:
    # G(u, v) = [[u - v], [v - u]]? Even better: G_1(u) = [2*(u - t)], G_2(v) = [t - v]:
    # Vertex 1 = (0, 0): G(V_1) = [[0, 0], [-1, -1]]
    # Vertex 2 = (1, 1): G(V_2) = [[2, -1], [-2, 1]] -> y_1 = [1, 1], y_2 = [1, 1] has all dot products <= 0!
    g1 = [[Fraction(0), Fraction(0)], [Fraction(-1), Fraction(-1)]]
    g2 = [[Fraction(1), Fraction(-1)], [Fraction(-1), Fraction(1)]]
    g3 = [[Fraction(0), Fraction(-1)], [Fraction(0), Fraction(1)]]
    y = [Fraction(1), Fraction(1)]
    assert _verify_bernstein_farkas_triangle_exact_q(g1, g2, g3, y, y, y) is True

    # 2. Root-free WQOT\x02 handles sub-1e-3 clustered distinct eigenvalues AND defective Jordan blocks:
    a_j = np.array([[1.5, 1.0, 0.0], [0.0, 1.5, 1.0], [0.0, 0.0, 1.5]], dtype=np.float64)
    b_j = np.array([1.0, -0.5, 0.8], dtype=np.float64)
    c_j = np.array([[0.7, 1.2, -0.4]], dtype=np.float64)
    # m(t) = (t - 1.5)^3 = -3.375 + 6.75 t - 4.5 t^2 + t^3:
    m_j = np.array([-3.375, 6.75, -4.5, 1.0], dtype=np.float64)
    moms = np.array([c_j @ np.linalg.matrix_power(a_j, k) @ b_j for k in range(3)]).reshape(3, 1)
    blob_v2 = pack_wqot_v2_companion_container(m_j, moms, use_fp64=True)
    dec_v2 = cold_decode_wqot_v2_companion_rootfree(blob_v2, [4], [1.0], [2.0])
    e_true = math.exp(-3.0) * float((c_j @ np.array([[1.0, -2.0, 2.0], [0.0, 1.0, -2.0], [0.0, 0.0, 1.0]]) @ b_j)[0])
    assert abs(float(dec_v2["exp_preds"][0, 0]) - e_true) < 1e-13

    # 3. Exact Yun square-free factorization over Q[t]:
    # (t - 1)^2 * (t + 2) = (1 - 2t + t^2)(2 + t) = 2 - 3t + t^3:
    facs = yun_squarefree_factorization_exact_q([Fraction(2), Fraction(-3), Fraction(0), Fraction(1)])
    assert facs == [(1, [Fraction(2), Fraction(1)]), (2, [Fraction(-1), Fraction(1)])]

    # 4. Exact Sturm root counter catches inter-grid pole 24x - 25 = 0 on [0, 2]:
    assert sturm_count_real_roots_closed_interval_exact_q([Fraction(-25), Fraction(24)], Fraction(0), Fraction(2)) == 1
    x = _v("x")
    pole_e = _div(_mul(_sub(_mul(_c(24), x), _c(25)), _add(x, _c(1))), _sub(_mul(_c(24), x), _c(25)))
    assert verify_exact_rational_equivalence_sturm(pole_e, _add(x, _c(1)), (Fraction(0), Fraction(2))) is False

    safe_e = _div(_sub(_mul(x, x), _c(1)), _sub(x, _c(1)))
    assert verify_exact_rational_equivalence_sturm(safe_e, _add(x, _c(1)), (Fraction(3, 2), Fraction(5, 2))) is True
    lb_safe = derive_autonomous_admissible_cost_lower_bound(safe_e, (Fraction(3, 2), Fraction(5, 2)))
    assert lb_safe["derived_lb"] == 4


def test_phase_l_committed_receipts_strict_json_zero_host_paths_and_sha256_lock() -> None:
    expected = [
        "phase_l_reconciliation0_kl_alloc0_puiseux_class0_and_lean80.json",
        "structural_recovery0_task_repair0_sym_decomp0_and_portfolio0.json",
        "qwen38_multilayer_kl_atlas0_subspace_transport0_and_holo_atlas1.json",
        "cad_mod3_2_robust_embed0_exact_quotient0_large_irka0_and_bounds0.json",
        "law_geometry0_port_hamiltonian0_active_id0_jepa2_and_scaling0.json",
    ]
    for fname in expected:
        p = REC_DIR / fname
        assert p.exists(), f"Missing Phase L receipt {fname}"
        txt = p.read_text(encoding="utf-8")
        assert "/Users/" not in txt and "/Volumes/" not in txt
        data = json.loads(
            txt,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-strict JSON constant {c} in {fname}")),
        )
        scipy_flag = data.get("scipy_imported", data.get("runtime_environment", {}).get("scipy_imported"))
        assert scipy_flag is False
        sp = ROOT / data["script_relpath"]
        assert hashlib.sha256(sp.read_bytes()).hexdigest() == data["script_sha256"], f"script_sha256 mismatch in {fname}"
        for mod_rel, exp_sha in data["module_sha256s"].items():
            mp = ROOT / mod_rel
            assert hashlib.sha256(mp.read_bytes()).hexdigest() == exp_sha, f"module_sha256 mismatch for {mod_rel} in {fname}"
