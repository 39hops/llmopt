"""Fast unit tests for Phase M modules:
  1. `functional_quotient_bounds_and_lean_m`: `PM_CERT_1..16` emission (`0` `sorry`, `0` `native_decide`),
     repaired AST lower bound (`1 - x` cost `4` == LB `4`, `0` violations on small-grammar enumeration),
     joint 2D bivariate Bernstein/Sturm moving-pole safety, and `PM_CERT_8` unequal-group greedy gap.
  2. `kl_chain_policy_and_joint_rank`: weighted KL partition chain rule, `WPOL\\x01` cold decode + CRC
     tamper rejection, and `WRPR\\x02` variable-bit + task-SVD + sparse-outlier round-trip.
  3. `qwen38_forced_router_late_wrpr_and_interference`: Two-Sided Golub-Kahan Block Lanczos certifying
     both forward and adjoint singular-triplet residuals + logit KL helper.
  4. `polar_blowup_singularity_fourier_and_walsh`: exact `Fraction` polar sector blow-up (`PM_CERT_14`
     weak-tie corner witness), `WMOD\\x01` cold container execution, and FWHT bent-function flat spectrum.
  5. `blind_law_port_ham_scaling_versionspace_and_meta`: black-box `blind_law_induced_minimize`
     (circulant FFT, `eps`-broken abstention, `S_n` projected Newton vs saddle escape) & Thomas solver.
"""

from __future__ import annotations

from fractions import Fraction
import math

import numpy as np
import pytest
import torch

from llmopt.weightspace.blind_law_port_ham_scaling_versionspace_and_meta import (
    BlackBoxOptOracle,
    _make_quadratic_oracle,
    _solve_tridiag_thomas,
    blind_law_induced_minimize,
)
from llmopt.weightspace.factorial_jepa_certified_search_dag_and_wimp import (
    _add,
    _c,
    _div,
    _expr_cost,
    _sub,
    _v,
)
from llmopt.weightspace.functional_quotient_bounds_and_lean_m import (
    certify_bivariate_poly_nonzero_on_box_exact_q,
    derive_autonomous_admissible_cost_lower_bound_v2,
    emit_lean_phase_m_suite,
    run_exhaustive_small_grammar_bound_audit,
    run_functional_information_quotient_study,
    solve_discrete_bit_allocation_with_provenance,
)
from llmopt.weightspace.kl_chain_policy_and_joint_rank import (
    cold_decode_wpol_policy_container,
    cold_unpack_wrpr_v2_container,
    compute_kl_partition_chain_decomposition,
    pack_wpol_policy_container,
    pack_wrpr_v2_container,
)
from llmopt.weightspace.polar_blowup_singularity_fourier_and_walsh import (
    _verify_edge_blowup_exact_q,
    _verify_polar_sector_blowup_exact_q,
    cold_execute_wmod_container,
    fwht_orthonormal,
    ifwht_from_coeffs,
    pack_wmod_modular_container,
)
from llmopt.weightspace.qwen38_forced_router_late_wrpr_and_interference import (
    _logit_kl_and_top1_agreement,
    two_sided_golub_kahan_block_svd,
)


def test_lean_phase_m_cert_emission_invariants() -> None:
    src, specs = emit_lean_phase_m_suite()
    assert len(specs) == 16
    assert [s.cert_id for s in specs] == [f"PM_CERT_{i}" for i in range(1, 17)]
    assert "sorry" not in src
    assert "native_decide" not in src
    assert "axiom " not in src


def test_repaired_ast_lower_bound_counterexamples_and_small_enum() -> None:
    x_iv = (Fraction(6, 5), Fraction(11, 5))
    a_iv = (Fraction(9, 5), Fraction(13, 5))

    e_1mx = _sub(_c(1), _v("x"))
    assert _expr_cost(e_1mx) == 4
    lb_1mx = derive_autonomous_admissible_cost_lower_bound_v2(e_1mx, x_iv, a_iv)
    assert lb_1mx["sound_certified"] is True
    assert lb_1mx["derived_lb"] == 4

    for expr_cand, exp_cost in (
        (_div(_sub(_c(1), _v("x")), _v("x")), 11),
        (_add(_c(2), _div(_c(1), _v("x"))), 11),
        (_add(_v("x"), _div(_c(1), _v("x"))), 11),
    ):
        assert _expr_cost(expr_cand) == exp_cost
        lb = derive_autonomous_admissible_cost_lower_bound_v2(expr_cand, x_iv, a_iv)
        assert lb["sound_certified"] is True
        assert lb["derived_lb"] <= exp_cost
        assert lb["derived_lb"] == 11

    enum_audit = run_exhaustive_small_grammar_bound_audit(max_cost=7)
    assert enum_audit["repaired_v2_admissibility_violations_count"] == 0
    assert enum_audit["repaired_v2_100pct_sound_across_enumeration"] is True


def test_joint_2d_bivariate_moving_pole_rejection() -> None:
    x_iv = (Fraction(6, 5), Fraction(11, 5))  # [1.2, 2.2]
    a_iv = (Fraction(9, 5), Fraction(13, 5))  # [1.8, 2.6]

    # Moving pole `q(x, a) = x - a + 1`: at fixed `a = 2`, `x - 1 >= 0.2 > 0`,
    # EXCEPT at `(x = 1.3, a = 2.3)` where `1.3 - 2.3 + 1 = 0` inside the 2D box!
    q_moving_pole = {(0, 0): Fraction(1), (1, 0): Fraction(1), (0, 1): Fraction(-1)}
    assert certify_bivariate_poly_nonzero_on_box_exact_q(q_moving_pole, x_iv, a_iv)["certified_nonzero_2d"] is False

    # Strictly positive `q(x, a) = x + a >= 3.0 > 0` on the entire 2D box:
    q_safe = {(1, 0): Fraction(1), (0, 1): Fraction(1)}
    assert certify_bivariate_poly_nonzero_on_box_exact_q(q_safe, x_iv, a_iv)["certified_nonzero_2d"] is True


def test_discrete_allocation_provenance_and_unequal_group_greedy_gap() -> None:
    # PM_CERT_8 witness: n = (2, 3), s^2 = (5, 4) -> a = (10, 12), B = 3 bits (`b_min = 0, b_max = 4`):
    res = solve_discrete_bit_allocation_with_provenance(
        s2=np.array([5.0, 4.0]),
        group_counts=np.array([2, 3]),
        mean_bits_target=3.0 / 5.0,
        metadata_bits_total=0.0,
        b_min=0,
        b_max=4,
    )
    assert res["solver_used"] == "EXACT_INTEGER_DP"
    assert res["exact_optimal_guaranteed"] is True
    assert res["bits"] == [0, 1]
    assert res["distortion"] == pytest.approx(13.0)
    assert res["greedy_bits"] == [1, 0]
    assert res["greedy_distortion"] == pytest.approx(14.5)

    fiq = run_functional_information_quotient_study()
    assert fiq["injective_anisotropic_ranking_reversal"]["strict_injective_reversal_verified"] is True
    assert fiq["shannon_information_separation"]["less_param_info_yet_more_task_info_verified"] is True


def test_kl_chain_rule_wpol_and_wrpr_v2_cold_roundtrip() -> None:
    s2 = np.array([1.0, 9.0, 2.0, 16.0, 0.5, 4.5, 3.0, 12.0])
    cnt = np.array([16, 32, 16, 64, 24, 24, 32, 32])
    gids = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    chain = compute_kl_partition_chain_decomposition(s2, cnt, gids)
    assert chain["chain_rule_abs_residual"] < 1e-14

    blob_pol = pack_wpol_policy_container(10, 8, bytes([0, 3, 4, 6, 2, 5, 4, 8]), min_bits=0, max_bits=8)
    dec_pol = cold_decode_wpol_policy_container(blob_pol)
    assert list(dec_pol) == [0, 3, 4, 6, 2, 5, 4, 8]
    tampered = bytearray(blob_pol)
    tampered[6] ^= 0xFF
    with pytest.raises(ValueError, match="CRC32"):
        cold_decode_wpol_policy_container(bytes(tampered))

    rng = np.random.default_rng(42)
    w_mat = rng.standard_normal((16, 16))
    w_mat[2, 5] = 12.5  # outlier spike
    slices = [(0, 4), (4, 8), (8, 12), (12, 16)]
    g_bits = [0, 3, 4, 6]
    blob_wrpr = pack_wrpr_v2_container(
        w_mat,
        group_row_slices=slices,
        group_bits=g_bits,
        rank_r=4,
        factor_bits=8,
        top_k_sparse=3,
        block_size=32,
    )
    unp = cold_unpack_wrpr_v2_container(blob_wrpr)
    assert unp["group_bits"] == g_bits
    assert np.all(unp["w_base"][0:4, :] == 0.0)
    x_vec = rng.standard_normal((16, 5))
    y_dense = unp["w_repaired"] @ x_vec
    y_fact = unp["w_base"] @ x_vec + unp["e_sparse"] @ x_vec + unp["u_factor"] @ (unp["v_factor"] @ x_vec)
    assert float(np.max(np.abs(y_dense - y_fact))) < 1e-12


def test_two_sided_golub_kahan_block_svd_and_logit_kl() -> None:
    rng = np.random.default_rng(123)
    n = 48
    u_true, _ = np.linalg.qr(rng.standard_normal((n, n)))
    v_true, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s_true = np.geomspace(15.0, 0.2, n)
    a_mat = (u_true * s_true[None, :]) @ v_true.T

    gk = two_sided_golub_kahan_block_svd(
        batch_jvp_fn=lambda v_b: a_mat @ v_b,
        batch_vjp_fn=lambda u_b: a_mat.T @ u_b,
        dim=n,
        k_top=5,
        block_b=6,
        n_steps=8,
    )
    assert gk["strictly_descending"] is True
    assert gk["max_rel_forward_residual"] < 1e-10
    assert gk["max_rel_adjoint_residual"] < 1e-10
    assert gk["left_orthonormality_frob_err"] < 1e-13
    assert gk["right_orthonormality_frob_err"] < 1e-13
    assert np.allclose(gk["singular_values"], s_true[:5], rtol=1e-7)

    logits_ref = torch.from_numpy(rng.standard_normal((10, 32)).astype(np.float32))
    kl0 = _logit_kl_and_top1_agreement(logits_ref, logits_ref)
    assert kl0["mean_kl_nats"] < 1e-7
    assert kl0["top1_argmax_agreement"] == pytest.approx(1.0)


def test_polar_blowup_exact_q_wmod_and_fwht_bent_spectrum() -> None:
    # Weak-tie corner witness `G(V1) = 0`:
    # At V2: col 0 gives `-y1 + 2 y2 <= 0 => y1 >= 2 y2`; at V3: col 1 gives `2 y1 - y2 <= 0 => y2 >= 2 y1`,
    # so NO nonzero constant `y = (y1, y2) >= 0` exists (`y1 = y2 = 0`), whereas polar sector blow-up
    # with `yA = (1, 0), yB = (0, 1)` satisfies all 6 exact 1D Bernstein checks (`-1 <= 0`)!
    g_v1 = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]
    g_v2 = [[Fraction(-1), Fraction(-1)], [Fraction(2), Fraction(-3)]]
    g_v3 = [[Fraction(-3), Fraction(2)], [Fraction(-1), Fraction(-1)]]
    assert _verify_polar_sector_blowup_exact_q(
        g_v1, g_v2, g_v3, [Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]
    ) is True
    assert _verify_polar_sector_blowup_exact_q(
        g_v1, g_v2, g_v3, [Fraction(1), Fraction(0)], [Fraction(1), Fraction(0)]
    ) is False

    # 1D edge-normal blow-up where G vanishes along the entire edge `V1-V2` and points `-1` toward `V3`:
    assert _verify_edge_blowup_exact_q(
        [[Fraction(0)]], [[Fraction(0)]], [[Fraction(-1)]], [Fraction(1)], [Fraction(1)]
    ) is True

    # Cold `WMOD\x01` complete real Fourier simplex on `p = 17`:
    p = 17
    emb = np.zeros((p, p - 1), dtype=np.float64)
    for c in range(p):
        for k in range(1, (p + 1) // 2):
            ang = 2.0 * math.pi * k * c / p
            emb[c, 2 * (k - 1)] = math.cos(ang)
            emb[c, 2 * (k - 1) + 1] = math.sin(ang)
    blob_mod = pack_wmod_modular_container(p, 3, emb.astype(np.float16))
    out_mod = cold_execute_wmod_container(blob_mod)
    aa, bb = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    assert np.array_equal(out_mod["preds"], ((aa + bb) % p).reshape(-1))

    # Maiorana-McFarland bent function on `n = 6` (`64` points, `(-1)^{x1 x4 + x2 x5 + x3 x6}`):
    bits = ((np.arange(64)[:, None] >> np.arange(6)[None, :]) & 1).astype(np.int64)
    parity_ip = (bits[:, 0] * bits[:, 3] + bits[:, 1] * bits[:, 4] + bits[:, 2] * bits[:, 5]) % 2
    f_bent = np.where(parity_ip == 0, 1.0, -1.0)
    coeffs = fwht_orthonormal(f_bent)
    assert np.allclose(np.abs(coeffs), 1.0 / 8.0, atol=1e-14)
    rec = ifwht_from_coeffs(coeffs)
    assert np.allclose(rec, f_bent, atol=1e-13)


def test_blind_law_optimizer_and_thomas_solver() -> None:
    rng = np.random.default_rng(99)
    n = 64
    c_row = np.zeros(n)
    c_row[0] = 4.0
    c_row[1] = -1.2
    c_row[-1] = -1.2
    a_circ = np.array([np.roll(c_row, i) for i in range(n)])
    b_vec = rng.standard_normal(n)

    orc_circ = _make_quadratic_oracle(a_circ, b_vec, np.zeros(n))
    res_circ = blind_law_induced_minimize(orc_circ, tol=1e-10)
    assert res_circ["mechanism"] == "DISCOVERED_CIRCULANT_FFT_EXACT"
    assert res_circ["grad_norm"] < 1e-10

    # Micro `eps = 1e-3` symmetry break must be rejected (never misapplied as circulant FFT!):
    a_broken = a_circ.copy()
    a_broken[0, 0] += 1e-3
    orc_brk = _make_quadratic_oracle(a_broken, b_vec, np.zeros(n))
    res_brk = blind_law_induced_minimize(orc_brk, tol=1e-9)
    assert res_brk["mechanism"].startswith("ABSTAIN")
    assert res_brk["grad_norm"] < 1e-8

    # S_n symmetry-breaking saddle (`f(x) = (sum_i x_i)^2 + sum_i (x_i^2 - 1)^2` at `x0 = 0`):
    orc_sad = BlackBoxOptOracle(
        16,
        np.zeros(16),
        _f_fn=lambda x: float((np.sum(x) ** 2) + np.sum((x * x - 1.0) ** 2)),
        _grad_fn=lambda x: 2.0 * np.sum(x) * np.ones_like(x) + 4.0 * x * (x * x - 1.0),
        _hv_fn=lambda x, v: 2.0 * np.sum(v) * np.ones_like(x) + (12.0 * x * x - 4.0) * v,
    )
    res_sad = blind_law_induced_minimize(orc_sad, tol=1e-9)
    assert res_sad["mechanism"] == "DISCOVERED_SN_SADDLE_SYMMETRY_BREAKING_ESCAPE"
    assert res_sad["f"] < 1.0  # Escaped `f(0) = 16.0` symmetric stationary saddle!

    # Thomas tridiagonal solver parity:
    dl = -0.8 * np.ones(19)
    dm = 2.5 * np.ones(20)
    du = -0.6 * np.ones(19)
    rhs = rng.standard_normal(20)
    x_th = _solve_tridiag_thomas(dl, dm, du, rhs)
    t_dense = np.diag(dm) + np.diag(dl, -1) + np.diag(du, 1)
    assert np.allclose(t_dense @ x_th, rhs, atol=1e-12)
