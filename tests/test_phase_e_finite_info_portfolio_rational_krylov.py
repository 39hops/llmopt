"""Unit tests for Phase E reusable mathematical representation & verification modules:
- `llmopt.weightspace.lean_taylor_cert` (Lean 4 Taylor-model certificates & axiom audit),
- `llmopt.weightspace.rational_krylov` (`WRKR` container, Higham Padé `[6/6]` `expm`,
  Denman-Beavers `sqrtm_inv`, Thomas/banded/2D-DST fast shifted solvers, rational Arnoldi,
  exact rational resolvent certificate, and 2-mode Prony pole identification),
- `llmopt.weightspace.portfolio` (10-class representation registry, `WABS` abstention
  container, deterministic MDL Pareto selector `Arm D`, observation-feature selector `Arm E`,
  and modular compositional `MathIR` synthesizer).
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from llmopt.archive import IntArithDecoder, IntArithEncoder
from llmopt.weightspace.lean_taylor_cert import emit_lean_math_ir_taylor_suite
from llmopt.weightspace.math_ir import (
    eval_contract_3_symbolic_equivalence,
    eval_contract_5_fixed_float,
    parse_raw_to_math_ir,
)
from llmopt.weightspace.portfolio import (
    FAMILY_UNAMORTIZED_DEPENDENCY_BYTES,
    BoundedLearnedPortfolioSelector,
    _fit_1d_candidate_portfolio,
    decode_abstention_container,
    discover_modular_composed_math_ir,
    encode_abstention_container,
    select_portfolio_pareto,
)
from llmopt.weightspace.rational_krylov import (
    build_rational_krylov_operator_fixtures,
    decode_rational_krylov_container,
    encode_rational_krylov_container,
    expm_small_np,
    identify_poles_from_scalar_trajectory_vs_gauge_nonuniqueness,
    polynomial_krylov_arnoldi_eval,
    rational_krylov_arnoldi_eval,
    select_rational_poles_mu,
    sqrtm_inv_small_np,
    verify_exact_rational_spd_resolvent_and_enclosure,
)


def test_lean_taylor_cert_specs_and_rendering() -> None:
    src, specs = emit_lean_math_ir_taylor_suite()
    assert len(specs) == 8
    assert "sorry" not in src
    assert "native_decide" not in src
    assert "#print axioms" in src
    for sp in specs:
        assert sp.theorem_name in src


def test_rational_krylov_fast_structured_solvers_and_matrix_functions() -> None:
    rng = np.random.default_rng(20261208)

    # 1. Higham Padé [6/6] expm and Denman-Beavers A^{-1/2} on SPD matrix:
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    lam = np.array([0.4, 1.1, 2.5, 6.0, 14.0, 30.0])
    a_spd = (q * lam) @ q.T
    ex_ref = (q * np.exp(-0.15 * lam)) @ q.T
    sq_ref = (q * (1.0 / np.sqrt(lam))) @ q.T
    assert np.allclose(expm_small_np(-0.15 * a_spd), ex_ref, atol=1e-12)
    assert np.allclose(sqrtm_inv_small_np(a_spd), sq_ref, atol=1e-11)

    # 2. Fast O(n) Thomas 1D Laplacian, Banded LDL^T pentadiagonal, and O(n log n) 2D-DCT shifted solves:
    fixtures = build_rational_krylov_operator_fixtures(n_dim=64)
    assert len(fixtures) == 6
    b = rng.normal(size=64)
    for key, op in fixtures.items():
        u = op.shifted_solve(b, 1.75)
        assert np.allclose(op.matvec(u) + 1.75 * u, b, atol=1e-10), f"Shifted solve mismatch on {key}"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, llmopt.weightspace.rational_krylov, "
                "llmopt.weightspace.portfolio, llmopt.weightspace.lean_taylor_cert; "
                "assert 'scipy' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_rational_krylov_beats_lanczos_and_wrkr_roundtrips() -> None:
    fixtures = build_rational_krylov_operator_fixtures(n_dim=64)
    op = fixtures["F1_Diag_IllCond_1e4"]
    b = np.ones(64, dtype=np.float64) / 8.0
    t_val = 0.02
    u_exact = np.exp(-t_val * np.diag(op.dense_mat)) * b

    u_poly, _ = polynomial_krylov_arnoldi_eval(op, b, 12, "exp_minus_t", t_val)
    poles = select_rational_poles_mu("log_geometric_spectral", 12, op.lam_min, op.lam_max, "exp_minus_t", t_val)
    u_rk, _ = rational_krylov_arnoldi_eval(op, b, poles, "exp_minus_t", t_val)

    err_poly = float(np.linalg.norm(u_poly - u_exact) / np.linalg.norm(u_exact))
    err_rk = float(np.linalg.norm(u_rk - u_exact) / np.linalg.norm(u_exact))
    assert err_rk < 1e-3
    assert err_rk * 50.0 < err_poly

    # WRKR container CRC-32 round-trip + corruption check:
    weights = np.linspace(-0.5, 0.75, 13)
    blob, stats = encode_rational_krylov_container(1, 2, 64, poles, weights, pole_bits=32, weight_bits=16)
    assert len(blob) == stats["total_container_bytes"]
    dec = decode_rational_krylov_container(blob)
    assert dec["n_dim"] == 64
    assert np.allclose(dec["poles_mu"], poles, rtol=1e-6)
    assert np.allclose(dec["weights_proj"], weights, atol=1e-4)

    corrupted = bytearray(blob)
    corrupted[8] ^= 0xFF
    with pytest.raises(ValueError, match="CRC-32"):
        decode_rational_krylov_container(bytes(corrupted))


def test_exact_rational_resolvent_and_prony_nonuniqueness() -> None:
    cert = verify_exact_rational_spd_resolvent_and_enclosure()
    assert cert["exact_first_resolvent_identity_over_Q"] is True
    assert cert["enclosure_sound"] is True

    pr = identify_poles_from_scalar_trajectory_vs_gauge_nonuniqueness()
    assert pr["pole_recovery_max_abs_err"] < 1e-9
    assert pr["orthogonal_twin_internal_matrix_frob_diff"] > 1.0
    assert pr["orthogonal_twin_trajectory_max_diff"] < 1e-13


def test_portfolio_registry_abstention_and_modular_composition() -> None:
    assert len(FAMILY_UNAMORTIZED_DEPENDENCY_BYTES) == 10
    wabs = encode_abstention_container(3)
    assert len(wabs) == 12
    assert decode_abstention_container(wabs)["reason_code"] == 3

    # 1. Clean cubic polynomial -> deterministic selector picks compact non-null model; random noise -> abstains!
    x = np.linspace(-1.5, 1.5, 48)
    y_cubic = 0.5 * (x**3) - 0.8 * x + 0.25
    cands_poly = _fit_1d_candidate_portfolio(x, y_cubic, domain_hw=1.5, delta_y=2e-3, max_ir_candidates=96)
    sel_poly = select_portfolio_pareto(cands_poly)
    assert not sel_poly.is_abstention
    assert float(np.sqrt(np.mean((sel_poly.eval_fn(x) - y_cubic) ** 2))) < 1e-2

    rng = np.random.default_rng(42)
    y_noise = rng.normal(0.0, 0.9, size=len(x))
    cands_noise = _fit_1d_candidate_portfolio(x, y_noise, domain_hw=1.5, delta_y=2e-3, max_ir_candidates=64)
    sel_noise = select_portfolio_pareto(cands_noise)
    assert sel_noise.is_abstention
    assert sel_noise.family == "Null_Abstention_WABS"

    # 2. Learned meta-selector predicts without labels:
    meta = BoundedLearnedPortfolioSelector.train_on_synthetic_meta_prior(seed=20261208)
    assert meta.predict_family(x, y_noise) == "Null_Abstention_WABS"
    assert meta.predict_family(x, np.abs(x - 0.35) * 1.6) == "Piecewise_Spline_WCRD"
    assert meta.predict_family(x, 1.0 / (1.0 + 16.0 * (x**2))) == "Rational_Pade_WPAD"

    # 3. Modular 2D composition recovers held-out `sin(x0*x1) + x0^2/(1 + x1^2)`:
    x2 = rng.uniform(-1.3, 1.3, size=(120, 2))
    y2 = np.sin(x2[:, 0] * x2[:, 1]) + (x2[:, 0] ** 2) / (1.0 + x2[:, 1] ** 2)
    mod_res = discover_modular_composed_math_ir(x2, y2, var_names=["x0", "x1"])
    prog = mod_res["selected_program"]
    assert prog is not None
    pred2 = eval_contract_5_fixed_float(prog, x2)["values"]
    assert float(np.sqrt(np.mean((pred2 - y2) ** 2))) < 1e-12
    gt_prog = parse_raw_to_math_ir(["sin(x0*x1) + (x0^2)/(1 + x1^2)"], ["x0", "x1"])
    gt_pred2 = eval_contract_5_fixed_float(gt_prog, x2)["values"]
    assert float(np.sqrt(np.mean((pred2 - gt_pred2) ** 2))) < 1e-12
    eq = eval_contract_3_symbolic_equivalence(prog, gt_prog, ["x0", "x1"])
    if str(eq.get("backend", "")).startswith("axiom_sym"):
        assert eq["classification"] == "EXACT_IDENTITY"
    else:
        assert eq["classification"] == "UNRESOLVED" and eq["witness_abs_diff"] == 0.0


def test_roundtrip_prequential_int_arith_coder() -> None:
    rng = np.random.default_rng(1234)
    v_sz = 11
    n_tok = 96
    probs = rng.dirichlet(np.ones(v_sz), size=n_tok)
    toks = np.array([int(rng.choice(v_sz, p=probs[t])) for t in range(n_tok)], dtype=np.int64)

    scale = 16384
    enc = IntArithEncoder()
    cdfs: list[np.ndarray] = []
    for t in range(n_tok):
        freqs = np.maximum(1, np.round(probs[t] * (scale - v_sz)).astype(np.int64))
        freqs[int(np.argmax(freqs))] += scale - int(np.sum(freqs))
        cdf = np.zeros(v_sz + 1, dtype=np.int64)
        cdf[1:] = np.cumsum(freqs)
        cdfs.append(cdf)
        sym = int(toks[t])
        enc.encode_symbol(int(cdf[sym]), int(cdf[sym + 1]), scale)
    blob = enc.finish()
    dec = IntArithDecoder(blob)
    decoded: list[int] = []
    for t in range(n_tok):
        cdf = cdfs[t]
        tgt_cnt = dec.decode_target(scale)
        sym_rec = int(np.searchsorted(cdf[1:], tgt_cnt, side="right"))
        dec.consume_interval(int(cdf[sym_rec]), int(cdf[sym_rec + 1]), scale)
        decoded.append(sym_rec)
    assert decoded == toks.tolist()
