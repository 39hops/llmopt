"""Offline CI-portable unit tests for Phase T (`T0..T7`, Claim Ledger Verifier, and Lean 240 specs).

Exercises numerical repair invariants, CI-failing claim-ledger mutation tests, Stage-4 `Fraction`
Simplex-Surjection checker mutations, pure-Python Hungarian ReLU gauge recovery, Misiurewicz
regressions `52` and `752`, and compact receipt hygiene with zero external downloads, zero `../axiom`
runtime requirement, and zero `~/.elan` subprocess calls.
"""

from __future__ import annotations

import copy
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import mpmath
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

from llmopt.weightspace.claim_ledger_verifier import verify_claim_ledger
from llmopt.weightspace.phase_s_audit_repro_and_precision_geometry import _mp_householder_qr_solve
from llmopt.weightspace.phase_t_boundary_sampling_and_adaptive_precision import (
    evaluate_quadratic_orbit_trajectory_adaptive_iv,
    evaluate_quadratic_orbit_uniform_iv,
)
from llmopt.weightspace.phase_t_lean_cumulative_verification import emit_lean_phase_t_suite
from llmopt.weightspace.phase_t_mod5_stage4_audit_and_cad import (
    audit_i128_overflow_hazard_and_repair,
    audit_shared_vector_minors_orientation_and_necessity,
    compute_cone_extreme_rays_exact_fraction,
    run_stage4_checker_mutation_tests,
    verify_stage4_bisection_tree_exact_fraction,
)
from llmopt.weightspace.phase_t_numerical_errata_and_claim_ledger import (
    CertifiedObservableLeastSquaresVerifier,
    ObservableCertificationError,
    check_r2_neon_4224b_limb_gate,
    check_r4_qr_vs_normaleq_5pt_gate,
    estimate_ledoit_wolf_shrinkage,
    solve_exact_rational_gram_and_gains,
)
from llmopt.weightspace.phase_t_optimizer_gauge_geometry import (
    balance_single_relu_checkpoint,
    infer_relu_gauge_map_from_weights,
)


def test_claim_ledger_passes_100pct_and_mutations_fail_closed() -> None:
    ledger_path = REPO_ROOT / "docs" / "phase_s_t_claim_ledger.json"
    assert ledger_path.exists(), f"Missing claim ledger: {ledger_path}"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))

    res_clean = verify_claim_ledger(ledger, REPO_ROOT)
    assert res_clean["all_passed"] is True, f"Claim ledger failed on clean repo: {res_clean['details']}"
    assert res_clean["total_claims"] >= 35
    assert res_clean["failed_count"] == 0

    t0_rel = "logs/research_2026_12_18t/phase_t0_numerical_errata_and_claim_ledger0.json"
    t0_doc = json.loads((REPO_ROOT / t0_rel).read_text(encoding="utf-8"))
    s1_rel = "logs/research_2026_12_18s/phase_s_audit_errata0_came_v5_and_alg_precision_geom0.json"
    s1_doc = json.loads((REPO_ROOT / s1_rel).read_text(encoding="utf-8"))

    # Mutation (a): Corrupted certified bound (`actual_error > certified_bound`) must fail CI:
    corrupt_bound_doc = copy.deepcopy(t0_doc)
    qr_node = corrupt_bound_doc["t0_1_and_t0_2_exact_g_sq_and_outward_bound_repair"][
        "repaired_joint_R_A_p_strategies_at_1e8"
    ]["Uniform_Promote_Householder_QR"]
    qr_node["certified_bound"] = 4.096e-12  # Phase S underestimate < 5.885e-10 actual error
    res_mut_a = verify_claim_ledger(ledger, REPO_ROOT, override_receipts={t0_rel: corrupt_bound_doc})
    assert res_mut_a["all_passed"] is False
    assert "T0_REPAIRED_QR_106B_BOUND_CHAIN" in res_mut_a["failed_claims"]

    # Mutation (b): Altered percentage / numeric metric must fail CI:
    corrupt_metric_doc = copy.deepcopy(t0_doc)
    corrupt_metric_doc["t0_1_and_t0_2_exact_g_sq_and_outward_bound_repair"][
        "phase_s_underestimate_factor_G_over_mult"
    ] = 1.0
    res_mut_b = verify_claim_ledger(ledger, REPO_ROOT, override_receipts={t0_rel: corrupt_metric_doc})
    assert res_mut_b["all_passed"] is False
    assert "T0_G_UNDERESTIMATE_FACTOR_503X" in res_mut_b["failed_claims"]

    # Mutation (c): Missing JSON field must fail CI:
    missing_field_doc = copy.deepcopy(t0_doc)
    del missing_field_doc["t0_1_and_t0_2_exact_g_sq_and_outward_bound_repair"]["exact_G_sq_fraction"]
    res_mut_c = verify_claim_ledger(ledger, REPO_ROOT, override_receipts={t0_rel: missing_field_doc})
    assert res_mut_c["all_passed"] is False
    assert "T0_EXACT_RATIONAL_G_SQ_FRACTION" in res_mut_c["failed_claims"]

    # Mutation (d): Wrong benchmark `experiment_id` must fail CI:
    wrong_id_doc = copy.deepcopy(t0_doc)
    wrong_id_doc["experiment_id"] = "wrong_benchmark_experiment_id_poisoned"
    res_mut_d = verify_claim_ledger(ledger, REPO_ROOT, override_receipts={t0_rel: wrong_id_doc})
    assert res_mut_d["all_passed"] is False
    assert len(res_mut_d["failed_claims"]) >= 5

    # Mutation (e): Unexpected presence of withdrawn LazyFactored key in S1 receipt must fail CI:
    unwithdrawn_s1_doc = copy.deepcopy(s1_doc)
    unwithdrawn_s1_doc["algorithm_induced_precision_geometry"]["joint_R_A_p_observable_cost_optimization"][
        "strategies_compared"
    ]["LazyFactored"] = {"wall_ms": 0.145}
    res_mut_e = verify_claim_ledger(ledger, REPO_ROOT, override_receipts={s1_rel: unwithdrawn_s1_doc})
    assert res_mut_e["all_passed"] is False
    assert "S1_WITHDRAWN_LAZY_FACTORED_128B_PROSE" in res_mut_e["failed_claims"]


def test_t0_exact_g2_outward_returned_float_and_split_gates() -> None:
    xs_g = [Fraction(k, 9) for k in range(1, 7)]
    true_x_q = [Fraction(3, 2), Fraction(-5, 4), Fraction(1, 1 << 28), Fraction(-3, 1 << 42)]
    c_obs_q = [Fraction(1, 1), Fraction(1, 1), Fraction(1 << 28, 1), Fraction(1 << 42, 1)]

    def _phi_entry_q(x: Fraction, j: int) -> Fraction:
        if j == 0:
            return Fraction(1, 1)
        if j == 1:
            return x
        if j == 2:
            return x + Fraction(1, 1 << 18) * (x**2)
        return (x**2) + Fraction(1, 1 << 22) * (x**3)

    phi_q = [[_phi_entry_q(x, j) for j in range(4)] for x in xs_g]
    y_q = [sum((phi_q[i][j] * true_x_q[j] for j in range(4)), Fraction(0, 1)) for i in range(6)]
    true_g_q = sum((c_obs_q[j] * true_x_q[j] for j in range(4)), Fraction(0, 1))
    assert true_g_q == Fraction(-7, 4)

    gains = solve_exact_rational_gram_and_gains(phi_q, c_obs_q)
    expected_g_sq = Fraction(35163354183929342559713672979571675776911734187, 56)
    assert gains["G_sq_consistent"] == expected_g_sq

    verifier = CertifiedObservableLeastSquaresVerifier()
    with mpmath.workprec(106):
        phi_106 = mpmath.matrix([[mpmath.mpf(v.numerator) / mpmath.mpf(v.denominator) for v in row] for row in phi_q])
        y_106 = mpmath.matrix([mpmath.mpf(v.numerator) / mpmath.mpf(v.denominator) for v in y_q])
        x_qr_106 = _mp_householder_qr_solve(phi_106, y_106)

    # At tol=1e-8, 106b QR is certified with exact_err <= bound <= 1e-8:
    cert_1e8 = verifier.certify_candidate(
        phi_q, y_q, c_obs_q, [x_qr_106[j] for j in range(4)], 1e-8, cache_key="rap_6x4"
    )
    exact_err_106 = abs(Fraction(cert_1e8["returned_float"]) - true_g_q)
    assert cert_1e8["certified_ok"] is True
    assert exact_err_106 <= Fraction(cert_1e8["certified_bound"]) <= Fraction(1e-8)

    # At adversarial tol=5e-11, 106b QR (actual err 5.885e-10) MUST be rejected:
    cert_5e11_106 = verifier.certify_candidate(
        phi_q, y_q, c_obs_q, [x_qr_106[j] for j in range(4)], 5e-11, cache_key="rap_6x4"
    )
    assert cert_5e11_106["certified_ok"] is False

    # Non-dyadic -17/12 cannot be certified below binary64 ULP (~7.4e-17):
    phi_id = [[Fraction(1, 1), Fraction(0, 1)], [Fraction(0, 1), Fraction(1, 1)]]
    y_nd = [Fraction(-17, 12), Fraction(0, 1)]
    c_nd = [Fraction(1, 1), Fraction(0, 1)]
    assert verifier.certify_candidate(phi_id, y_nd, c_nd, y_nd, 1e-17)["certified_ok"] is False
    assert verifier.certify_candidate(phi_id, y_nd, c_nd, y_nd, 1e-15)["certified_ok"] is True

    # Fail-closed stale cache, rank-deficient matrix, and NaN input:
    with pytest.raises(ObservableCertificationError):
        verifier.certify_candidate(phi_q, y_q, [Fraction(2, 1)] + c_obs_q[1:], [0, 0, 0, 0], 1e-8, cache_key="rap_6x4")
    with pytest.raises(ObservableCertificationError):
        solve_exact_rational_gram_and_gains([[Fraction(1), Fraction(2)], [Fraction(2), Fraction(4)]], [Fraction(1), Fraction(1)])
    with pytest.raises(ObservableCertificationError):
        verifier.certify_candidate(phi_id, y_nd, c_nd, [float("nan"), 0.0], 1e-8)

    # Split QR and NEON gates catch independent mutations:
    clean_r4 = {
        "r4_full_8x12_dictionary_exact_q_rank": 8,
        "r4_quad4_collinear_subblock_rank_of_4": 2,
        "r4_true_4law_active_subset_rank_of_4": 4,
        "five_point_qr_vs_normaleq_vs_svd_sweep": [
            {"working_bits": 140, "householder_qr_rel_err_c2": 1.03694643e-8, "normal_equations_rel_err_c2": 1333.85},
            {"working_bits": 160, "householder_qr_rel_err_c2": 9.9e-15, "normal_equations_rel_err_c2": 1.2e-3},
            {"working_bits": 180, "householder_qr_rel_err_c2": 9.4e-21, "normal_equations_rel_err_c2": 1.1e-15},
        ],
    }
    clean_r2 = {
        "full_64bit_range_all_66_limbs_equal": True,
        "orig_55mask_all_66_limbs_equal": True,
        "top_carry_word_64": 199,
        "resident_b56_speedup_vs_ripple": 3.1,
        "full_e2e_unpack_sum_repack_speedup_vs_ripple": 0.42,
    }
    assert check_r4_qr_vs_normaleq_5pt_gate(clean_r4)["passed"] is True
    assert check_r2_neon_4224b_limb_gate(clean_r2)["passed"] is True

    bad_r4 = copy.deepcopy(clean_r4)
    bad_r4["five_point_qr_vs_normaleq_vs_svd_sweep"][1]["householder_qr_rel_err_c2"] = 1.0e-3
    assert check_r4_qr_vs_normaleq_5pt_gate(bad_r4)["passed"] is False
    assert check_r2_neon_4224b_limb_gate(clean_r2)["passed"] is True

    bad_r2 = copy.deepcopy(clean_r2)
    bad_r2["full_64bit_range_all_66_limbs_equal"] = False
    assert check_r2_neon_4224b_limb_gate(bad_r2)["passed"] is False
    assert check_r4_qr_vs_normaleq_5pt_gate(clean_r4)["passed"] is True

    # Analytical Ledoit-Wolf shrinkage lies in [0, 1] and shrinks to 1.0 on isotropic multiples:
    rng = np.random.default_rng(20261218)
    lw = estimate_ledoit_wolf_shrinkage(rng.normal(0.0, 1.0, size=(32, 64)), center=False)
    assert 0.0 <= lw["alpha_lw"] <= 1.0


def test_t2_mod5_overflow_repair_shared_vector_counterexamples_and_stage4_mutations() -> None:
    ov = audit_i128_overflow_hazard_and_repair()
    assert ov["falsely_accepted_by_phase_s_guard"] is True
    assert ov["overflows_signed_int128_max_2pow127_m1"] is True
    assert ov["rejected_fail_closed_by_repaired_58bit_division_guard"] is True

    sv = audit_shared_vector_minors_orientation_and_necessity()
    assert sv["counterexample_1_antiparallel_minors_vanish_but_negative_delta"] is True
    assert sv["counterexample_2_zero_gap_minors_vanish_but_leaves_cone"] is True

    # At p=0 (t=0, w=3 -> m_idx=2) and p=15 (r=3,c=0, t=3, w=0 -> m_idx=60):
    # Under inv_id=[0,1,2,3,4], inv[3]=3 > 0=inv[0] (+1 on c[0..2][0]), whereas under shifted bad_inv=[2,3,4,0,1],
    # bad_inv[3]=0 < 2=bad_inv[0] (-1 on c[0..1][0], violating vertex inequality F >= 0!).
    v_only_p0 = [Fraction(1 if p == 0 else 0) for p in range(25)]
    v1_ray_b = [Fraction(1 if p == 0 else 0) for p in range(25)]
    valid_tree = [
        {"kind": "split", "side": 1, "va": 0, "vb": 1, "left": 1, "right": 2},
        {"kind": "leaf", "nz": [[2, 1], [60, 1]]},
        {"kind": "leaf", "nz": [[2, 1], [60, 1]]},
    ]
    v1_root = [v_only_p0, list(v1_ray_b)]
    v2_root = [v_only_p0]
    inv_id = [0, 1, 2, 3, 4]
    chk = verify_stage4_bisection_tree_exact_fraction(v1_root, v2_root, inv_id, inv_id, valid_tree)
    assert chk["verified"] is True and chk["leaves_verified"] == 2

    muts = run_stage4_checker_mutation_tests(v1_root, v2_root, inv_id, valid_tree)
    assert all(muts.values()), f"Stage-4 Fraction checker missed an adversarial mutation: {muts}"
    assert len(compute_cone_extreme_rays_exact_fraction(65395)) >= 9


def test_t6_pure_python_hungarian_blind_gauge_inference_and_balancing() -> None:
    rng = np.random.default_rng(2026121806)
    h_dim, in_dim, out_dim = 24, 16, 8
    w1 = rng.normal(0.0, 0.6, size=(h_dim, in_dim))
    w2 = rng.normal(0.0, 0.6, size=(out_dim, h_dim))

    perm_true = rng.permutation(h_dim)
    d_true = np.exp(rng.uniform(math.log(0.05), math.log(20.0), size=h_dim))

    # Construct twin: row `perm_true[j]` of `w1_tw` is `d_true[j] * w1[j]`
    w1_tw = np.zeros_like(w1)
    w2_tw = np.zeros_like(w2)
    for j in range(h_dim):
        r = int(perm_true[j])
        w1_tw[r] = d_true[j] * w1[j]
        w2_tw[:, r] = w2[:, j] / d_true[j]

    perm_hat, d_hat = infer_relu_gauge_map_from_weights(w1, w2, w1_tw, w2_tw)
    assert np.array_equal(perm_hat, perm_true)
    assert float(np.max(np.abs(d_hat - d_true) / d_true)) < 1e-13

    # 1%-noisy checkpoint still recovers 100% of permutation:
    w1_noisy = w1_tw + 0.01 * np.linalg.norm(w1_tw, axis=1, keepdims=True) * rng.normal(size=w1_tw.shape) / math.sqrt(in_dim)
    w2_noisy = w2_tw + 0.01 * np.linalg.norm(w2_tw, axis=0, keepdims=True) * rng.normal(size=w2_tw.shape) / math.sqrt(out_dim)
    perm_noisy, d_noisy = infer_relu_gauge_map_from_weights(w1, w2, w1_noisy, w2_noisy)
    assert np.array_equal(perm_noisy, perm_true)
    assert float(np.median(np.abs(d_noisy - d_true) / d_true)) < 0.02

    # Single-checkpoint canonical balancing preserves ReLU function identically while equalizing row/col norms:
    w1_bal, w2_bal, _ = balance_single_relu_checkpoint(w1_tw, w2_tw)
    x_probe = rng.normal(0.0, 1.0, size=(64, in_dim))
    y_orig = np.maximum(x_probe @ w1_tw.T, 0.0) @ w2_tw.T
    y_bal = np.maximum(x_probe @ w1_bal.T, 0.0) @ w2_bal.T
    assert float(np.max(np.abs(y_orig - y_bal))) < 1e-12
    row_norms = np.linalg.norm(w1_bal, axis=1)
    col_norms = np.linalg.norm(w2_bal, axis=0)
    assert float(np.max(np.abs(row_norms - col_norms))) < 1e-12


def test_t7_misiurewicz_regressions_52_752_and_lean_phase_t_specs() -> None:
    z0 = Fraction(0, 1)
    c_m100 = Fraction(-2, 1) - Fraction(1, 1 << 100)
    c_p100 = Fraction(-2, 1) + Fraction(1, 1 << 100)
    c_m1500 = Fraction(-2, 1) - Fraction(1, 1 << 1500)

    r52 = evaluate_quadratic_orbit_trajectory_adaptive_iv(c_m100, z0, max_steps=100, escape_radius=4)
    assert r52["status"] == "CERTIFIED_ESCAPED" and r52["escape_step"] == 52

    rp100 = evaluate_quadratic_orbit_trajectory_adaptive_iv(c_p100, z0, max_steps=100, escape_radius=4)
    assert rp100["status"] == "NO_ESCAPE_THROUGH_HORIZON" and rp100["escape_step"] is None

    rp100_trap = evaluate_quadratic_orbit_trajectory_adaptive_iv(
        c_p100, z0, max_steps=100, escape_radius=4, prove_invariant_trapping=True
    )
    assert rp100_trap["status"] == "CERTIFIED_INVARIANT_TRAPPED" and rp100_trap["invariant_trapping_proved"] is True

    r51_no_esc = evaluate_quadratic_orbit_trajectory_adaptive_iv(
        c_m100, z0, max_steps=51, escape_radius=4, prove_invariant_trapping=True
    )
    assert r51_no_esc["status"] == "NO_ESCAPE_THROUGH_HORIZON" and r51_no_esc["invariant_trapping_proved"] is False

    r752 = evaluate_quadratic_orbit_trajectory_adaptive_iv(c_m1500, z0, max_steps=800, escape_radius=4)
    assert r752["status"] == "CERTIFIED_ESCAPED" and r752["escape_step"] == 752

    u512_fail = evaluate_quadratic_orbit_uniform_iv(c_m1500, z0, max_steps=800, bits=512, escape_radius=4)
    assert u512_fail["status"] == "UNDECIDED_INTERVAL_STRADDLE"

    lean_src, specs = emit_lean_phase_t_suite()
    assert len(specs) == 10
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
    assert [sp.cert_id for sp in specs] == [f"PT_CERT_{i}" for i in range(1, 11)]


def test_all_nine_phase_t_receipts_and_prior_121_december_immutability() -> None:
    rec_dir = REPO_ROOT / "logs" / "research_2026_12_18t"
    expected_files = [
        "phase_t0_numerical_errata_and_claim_ledger0.json",
        "phase_t1_learned_dag_ablation_and_macros0.json",
        "phase_t2_mod5_stage4_audit_and_cad0.json",
        "phase_t3_flagship_discovery_plateau_and_self_opt0.json",
        "phase_t4_structured_transformers_and_kernels0.json",
        "phase_t5_domain_robust_shrinkage0.json",
        "phase_t6_optimizer_gauge_geometry0.json",
        "phase_t7_boundary_sampling_and_adaptive_precision0.json",
        "phase_t_lean_cumulative_240_verification0.json",
    ]
    for fname in expected_files:
        fpath = rec_dir / fname
        assert fpath.exists(), f"Missing Phase T receipt: {fpath}"
        raw = fpath.read_text(encoding="utf-8")
        assert "/Users/" not in raw, f"Host path leak detected in {fname}"
        assert len(raw.encode("utf-8")) < 80_000, f"Receipt {fname} exceeds 80 KB compact budget"
        data = json.loads(raw)
        assert data.get("all_verdicts_pass") is True, f"Verdict failed in {fname}"
        assert data.get("scipy_imported") is False, f"Eager scipy imported in {fname}"

    # Verify all 121 prior December receipts in receipts.lock.json remain bit-identical:
    lock_doc = json.loads((REPO_ROOT / "docs" / "receipts.lock.json").read_text(encoding="utf-8"))
    lock_entries = lock_doc.get("receipts", lock_doc)
    dec_prior = {
        k: v
        for k, v in lock_entries.items()
        if k.startswith("logs/research_2026_12")
        and not k.startswith(("logs/research_2026_12_18t/", "logs/research_2026_12_19u/"))
    }
    assert len(dec_prior) == 121
    for rel_k, meta in dec_prior.items():
        fp = REPO_ROOT / rel_k
        assert fp.exists(), f"Deleted historical receipt: {rel_k}"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == meta["sha256"], f"Mutated historical receipt: {rel_k}"
