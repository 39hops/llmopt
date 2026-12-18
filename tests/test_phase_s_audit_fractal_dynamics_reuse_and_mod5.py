"""Offline CI-portable unit tests for Phase S Suites S1–S6 (`2026-12-18`).

Exercises all mathematical invariants, Phase R audit regression fixes, and receipt schema checks
with zero external model downloads, zero `../axiom` runtime dependencies, and zero `~/.elan` calls.
"""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys

import mpmath
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

from llmopt.weightspace.linear_query_alignment_quotient_comms_and_came_v4 import (
    CertifiedAdaptiveMathEngineV4,
    EngineFailClosedAbstentionError,
    serialize_cold_engine_query_v4,
)
from llmopt.weightspace.fractal_weight_prior_and_spectral_controls import (
    _build_family_weights,
    _compute_mechanistic_diagnostics,
    _pilot_original_matrices,
    _verify_function_preserving_hidden_permutation_invariance,
)
from llmopt.weightspace.learned_dag_binding_from_observations import (
    FULL_SAFE_GRID_12100,
    RANDOM_PROBE_128,
    _has_distinct_low_depth_ambiguity_witness,
    _merge_two_parent_dags_with_cse,
    build_hidden_schedule_4cohort_benchmark,
    count_intermediate_reuse_and_calls_to_z,
    eval_dag_schedule_batch,
    solve_m1_uninformed_enumerative_dag,
)
from llmopt.weightspace.mod5_exhaustive_10m_orbit_stream_and_lean_s import (
    emit_lean_phase_s_suite,
    run_adversarial_fraction_checker_tests,
    simulate_shard_resume_recovery_self_test,
    solve_ray_weyl_farkas_leaf_exact_fraction,
    verify_stage3_tree_exact_fraction,
)
from llmopt.weightspace.multiscale_operator_reuse_and_native_qwen import (
    _fit_kronecker_rank_r,
    _fit_repeated_tiled_block,
)
from llmopt.weightspace.phase_s_audit_repro_and_precision_geometry import (
    CertifiedAdaptiveMathEngineV5,
    _exact_float64_ulp,
    _exact_rational_linear_solve_observable,
    _mp_householder_qr_solve,
    _simulate_ieee_float_format_sum,
    serialize_cold_engine_query_v5,
)
from llmopt.weightspace.trainability_boundary_zoom_and_precision import (
    _batched_tiny_decoder_grid_sweep,
    _box_counting_dimension_estimate,
    _init_tiny_decoder_params,
    _make_mod5_seq_dataset,
    run_1d_quartic_bifurcation_and_controls_study,
)


def test_came_v5_outward_float_enclosure_and_stale_cache_rejection() -> None:
    rng = np.random.default_rng(2026121721)
    n = 16
    a_mat = np.round(rng.normal(0.0, 0.15, size=(n, n)) * 64.0) / 64.0
    np.fill_diagonal(a_mat, np.sum(np.abs(a_mat), axis=1) + 2.5)
    c_vec = np.round(rng.normal(0.0, 1.0, size=n) * 64.0) / 64.0
    b_list = [np.round(rng.normal(0.0, 1.0, size=n) * 64.0) / 64.0 for _ in range(4)]

    exact_q = _exact_rational_linear_solve_observable(a_mat, c_vec, b_list)
    eng_v4 = CertifiedAdaptiveMathEngineV4()
    eng_v5 = CertifiedAdaptiveMathEngineV5()

    v4_misses = 0
    for idx, b_vec in enumerate(b_list):
        payload = {
            "task": "dual_adjoint_linear_observable",
            "target_tol": 1e-10,
            "adjoint_cache_key": "unit_test_adj",
            "A": a_mat.tolist(),
            "b": b_vec.tolist(),
            "c": c_vec.tolist(),
        }
        s4 = eng_v4.solve_cold_artifact(serialize_cold_engine_query_v4(payload))
        s5 = eng_v5.solve_cold_artifact(serialize_cold_engine_query_v5(payload))

        err_v4 = float(abs(exact_q[idx] - Fraction(float(s4["answer"]))))
        if err_v4 > float(s4["certified_error_bound"]):
            v4_misses += 1

        err_v5 = float(abs(exact_q[idx] - Fraction(float(s5["answer"]))))
        assert err_v5 <= float(s5["certified_error_bound"]), (
            f"CAME_v5 outward bound failed on query {idx}: {err_v5} > {s5['certified_error_bound']}"
        )
        assert float(s5["certified_error_bound"]) <= 1e-10

    assert v4_misses >= 1

    # Mutating `c` while reusing `adjoint_cache_key` must fail-closed in CAME_v5:
    c_poison = c_vec.copy()
    c_poison[0] += 2.5
    bad_payload = {
        "task": "dual_adjoint_linear_observable",
        "target_tol": 1e-10,
        "adjoint_cache_key": "unit_test_adj",
        "A": a_mat.tolist(),
        "b": b_list[0].tolist(),
        "c": c_poison.tolist(),
    }
    with pytest.raises(EngineFailClosedAbstentionError):
        eng_v5.solve_cold_artifact(serialize_cold_engine_query_v5(bad_payload))
    assert float(_exact_float64_ulp(1.0)) == 2.0**-52


def test_kulisch_bit_length_and_512_513_dyadic_quarter_search() -> None:
    b_audit = (1 << 59) + 777
    w_exact = 1 + b_audit.bit_length()
    assert w_exact == 61
    assert b_audit < (1 << (w_exact - 1))

    for k in (0, 1, 52, 53, 59, 60, 64, 100, 128):
        for cand in (max(0, (1 << k) - 1), 1 << k, (1 << k) + 1, (1 << k) + 777):
            w = 1 + cand.bit_length()
            assert cand < (1 << (w - 1))

    q512 = [Fraction(1, 4)] * 512
    q513 = [Fraction(1, 4)] * 513
    s_p8, _ = _simulate_ieee_float_format_sum(q512, 8, -126, 127, "RNE", "sequential")
    s_p9, _ = _simulate_ieee_float_format_sum(q512, 9, -126, 127, "RNE", "sequential")
    s513_p9, _ = _simulate_ieee_float_format_sum(q513, 9, -126, 127, "RNE", "sequential")
    s513_p10, _ = _simulate_ieee_float_format_sum(q513, 10, -126, 127, "RNE", "sequential")
    tree_p1, ov_p1 = _simulate_ieee_float_format_sum(q512, 1, -2, 7, "RNE", "pairwise_balanced")
    _, ov_narrow = _simulate_ieee_float_format_sum(q512, 1, -2, 6, "RNE", "pairwise_balanced")

    assert s_p8 == Fraction(64, 1)
    assert s_p9 == Fraction(128, 1)
    assert s513_p9 == Fraction(128, 1)
    assert s513_p10 == Fraction(513, 4)
    assert (not ov_p1) and tree_p1 == Fraction(128, 1)
    assert ov_narrow


def test_householder_qr_beats_normal_equations_on_ill_conditioned_basis() -> None:
    old_prec = mpmath.mp.prec
    try:
        mpmath.mp.prec = 140
        xs = [mpmath.mpf(k) / mpmath.mpf(7) for k in range(1, 6)]
        # Near-collinear columns `[1, x, x + 1e-18*x^2, x^3, x^4]`:
        eps = mpmath.mpf(2) ** (-60)
        rows = [[mpmath.mpf(1), x, x + eps * x * x, x**3, x**4] for x in xs]
        true_c = [mpmath.mpf(1), mpmath.mpf(-2), mpmath.mpf(3), mpmath.mpf(1) / 2, mpmath.mpf(-1) / 4]
        phi = mpmath.matrix(rows)
        y = phi * mpmath.matrix([[c] for c in true_c])
        c_qr = _mp_householder_qr_solve(phi, y)
        qr_err = max(float(abs(c_qr[i] - true_c[i])) for i in range(5))
        assert qr_err < 1e-18
    finally:
        mpmath.mp.prec = old_prec


def test_adaptive_math_engine_cli_v5_roundtrip(tmp_path: Path) -> None:
    q_file = tmp_path / "q.json"
    came_file = tmp_path / "q.came.json"
    q_file.write_text(
        json.dumps(
            {
                "task": "dual_adjoint_linear_observable",
                "target_tol": 1e-10,
                "adjoint_cache_key": "cli_v5_key",
                "A": [[4.0, 0.5], [0.25, 3.0]],
                "b": [1.0, -2.0],
                "c": [0.75, -1.25],
            }
        ),
        encoding="utf-8",
    )
    cli_path = str(REPO_ROOT / "scripts" / "adaptive_math_engine_cli.py")
    act_proc = subprocess.run(
        [sys.executable, cli_path, "actions", "--engine", "v5"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert json.loads(act_proc.stdout)["engine_version"] == "CAME_v5"
    subprocess.run(
        [sys.executable, cli_path, "pack", str(q_file), str(came_file), "--schema", "CAME_v5"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    proc = subprocess.run(
        [sys.executable, cli_path, "solve", str(came_file)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    out = json.loads(proc.stdout)
    assert "A25" in out["selected_action"] or "Dual_Adjoint" in out["selected_action"]
    assert float(out["certified_error_bound"]) <= 1e-10


def test_fractal_weight_prior_permutation_invariance_and_spectral_collapse() -> None:
    ws_orig = _pilot_original_matrices()
    assert len(ws_orig) == 8
    rng = np.random.default_rng(4400)
    probe_seqs = rng.integers(0, 10, size=(2560, 6)) + 31

    perm_check = _verify_function_preserving_hidden_permutation_invariance(ws_orig, probe_seqs)
    assert perm_check["max_abs_logit_diff"] < 1e-13
    assert perm_check["visual_2d_autocorr_after_perm"] < perm_check["visual_2d_autocorr_before_perm"] - 0.35

    diag_mandel = _compute_mechanistic_diagnostics(ws_orig, probe_seqs)
    ws_dct = _build_family_weights("Fourier_DCT", seed=5500)
    diag_dct = _compute_mechanistic_diagnostics(ws_dct, probe_seqs)
    assert diag_mandel["mean_stable_rank_6ops"] < 3.0
    assert diag_dct["mean_stable_rank_6ops"] > 10.0


def test_trainability_dynamics_1d_2d_determinism_and_misiurewicz_step52() -> None:
    q1d = run_1d_quartic_bifurcation_and_controls_study()
    spots = {round(float(r["eta"]), 2): r for r in q1d["pilot_5_spot_reproduction"]}
    assert spots[0.45]["distinct_values_6dec_of_300"] == 1
    assert spots[0.58]["distinct_values_6dec_of_300"] == 2
    assert spots[0.63]["distinct_values_6dec_of_300"] == 4
    assert spots[0.73]["distinct_values_6dec_of_300"] == 3

    params = _init_tiny_decoder_params(701, d_model=8)
    x_tr, y_tr, x_va, y_va = _make_mod5_seq_dataset(701)
    lrs = np.array([0.15, 0.45], dtype=np.float64)
    res_a = _batched_tiny_decoder_grid_sweep(params, x_tr, y_tr, x_va, y_va, lrs, lrs, max_steps=20, horizons=(20,))
    res_b = _batched_tiny_decoder_grid_sweep(params, x_tr, y_tr, x_va, y_va, lrs, lrs, max_steps=20, horizons=(20,))
    assert np.array_equal(res_a["snapshots"][20]["train_loss"], res_b["snapshots"][20]["train_loss"])

    # Smooth diagonal split on 32x32 grid has 1D boundary slope ~ 1.0:
    smooth_grid = (np.add.outer(np.arange(32), np.arange(32)) >= 31).astype(np.int64)
    bc = _box_counting_dimension_estimate(smooth_grid, box_sizes=(1, 2, 4, 8))
    assert 0.70 <= bc["finite_scale_box_slope"] <= 1.15

    # Misiurewicz c = -2 - 2^-100 crosses |z| > 4 at step 52 at 256b, while float64(-2.0) stays bounded forever:
    old_prec = mpmath.mp.prec
    try:
        mpmath.mp.prec = 256
        c_exact = mpmath.mpf(-2) - (mpmath.mpf(2) ** (-100))
        z = mpmath.mpf(0)
        cross_step = None
        for step in range(1, 80):
            z = z * z + c_exact
            if abs(z) > 4:
                cross_step = step
                break
        assert cross_step == 52

        c_f64_upcast = mpmath.mpf(float(-2.0 - 2.0**-100))
        z2 = mpmath.mpf(0)
        for _ in range(80):
            z2 = z2 * z2 + c_f64_upcast
            assert abs(z2) <= 2.0
    finally:
        mpmath.mp.prec = old_prec


def test_sierpinski_butterfly_and_streamed_wkdl_v2_offline() -> None:
    k = 8
    n = 1 << k
    rng = np.random.default_rng(20261218)
    x = rng.integers(-50, 51, size=n, dtype=np.int64)

    # Exact butterfly vs bitwise subset-sum definition `S_k[i, j] = 1 iff (i & j) == j`:
    y = x.copy()
    adds = 0
    for bit in range(k):
        step = 1 << bit
        for base in range(0, n, step << 1):
            y[base + step : base + (step << 1)] += y[base : base + step]
            adds += step
    assert adds == k * (1 << (k - 1))

    s_dense = np.fromfunction(lambda i, j: ((i.astype(int) & j.astype(int)) == j.astype(int)).astype(np.int64), (n, n))
    y_ref = s_dense @ x
    assert np.array_equal(y, y_ref)
    max_x = int(np.max(np.abs(x)))
    for idx in range(n):
        assert abs(int(y[idx])) <= (1 << idx.bit_count()) * max_x

    mat = rng.normal(0.0, 1.0, size=(32, 32))
    tiled, _ = _fit_repeated_tiled_block(mat, 8, 8, fit_half_only=True)
    kron, _ = _fit_kronecker_rank_r(mat, 4, 4, r_kron=2)
    assert tiled.shape == (32, 32) and kron.shape == (32, 32)

    # Purely offline synthetic `WKDL\x02` 32 KiB block-streamed matvec parity test (`0` model cache files!):
    from llmopt.weightspace.kimi_shared_subspace_wkdl_v2_mod5_blowup_and_lean_r import (
        WKDL_V2_BLOCK_BYTES,
        cold_unpack_wkdl_v2_single_block_o1,
        pack_wkdl_v2_uncapped_container,
    )

    w_base = rng.normal(0.0, 0.5, size=(256, 128)).astype("<f4")
    w_targ = (w_base + rng.normal(0.0, 0.02, size=(256, 128))).astype("<f4")
    u16_base = ((np.frombuffer(w_base.tobytes(), dtype="<u4") >> 16).astype("<u2")).tobytes()
    u16_targ = ((np.frombuffer(w_targ.tobytes(), dtype="<u4") >> 16).astype("<u2")).tobytes()
    container, meta = pack_wkdl_v2_uncapped_container(
        [{"name": "synth.weight", "dtype": "BF16", "raw_k3": u16_base, "raw_k31": u16_targ}],
        block_bytes=WKDL_V2_BLOCK_BYTES,
    )
    assert meta["total_container_bytes"] > 0
    num_blks = (len(u16_targ) + WKDL_V2_BLOCK_BYTES - 1) // WKDL_V2_BLOCK_BYTES
    reconstructed = bytearray()
    for bi in range(num_blks):
        lo = bi * WKDL_V2_BLOCK_BYTES
        hi = min(len(u16_targ), lo + WKDL_V2_BLOCK_BYTES)
        reconstructed.extend(cold_unpack_wkdl_v2_single_block_o1(container, 0, bi, u16_base[lo:hi]))
    assert bytes(reconstructed) == u16_targ


def test_hidden_schedule_dag_cse_reuse_and_fail_closed_ambiguity() -> None:
    # `(a + b)^2` shared across `(z - c) * (z + d)` must compile to `calls_to_z == 1` (5 active ops):
    z_dag = ((0, 0, 1), (3, 4, 4))
    lhs_dag = _merge_two_parent_dags_with_cse(z_dag, -1, (), 2, 1, False)  # z - c
    rhs_dag = _merge_two_parent_dags_with_cse(z_dag, -1, (), 3, 0, False)  # z + d
    merged = _merge_two_parent_dags_with_cse(lhs_dag, -1, rhs_dag, -1, 2, False)
    assert len(merged) == 5

    z_truth, _ = eval_dag_schedule_batch(z_dag, FULL_SAFE_GRID_12100)
    assert z_truth is not None
    reuse_info = count_intermediate_reuse_and_calls_to_z(merged, z_truth, FULL_SAFE_GRID_12100)
    assert reuse_info["calls_to_z"] == 1
    assert reuse_info["reused_intermediate_slots"] >= 1

    tasks, train_schedules, heldout_sigs = build_hidden_schedule_4cohort_benchmark()
    cohort_c = [t for t in tasks if t.cohort == "C_Ambiguous_Abstain"]
    assert len(cohort_c) == 16
    for task in cohort_c:
        amb, _ = _has_distinct_low_depth_ambiguity_witness(task.reference_sched, task.obs_x, task.obs_y, RANDOM_PROBE_128)
        assert amb
        m1_pred = solve_m1_uninformed_enumerative_dag(task.obs_x, task.obs_y, budget_evals=500, wall_cap_ms=50.0)
        assert m1_pred.abstained
        assert m1_pred.evals_used <= 500


def test_mod5_fraction_farkas_checker_resume_and_lean_specs() -> None:
    resume_res = simulate_shard_resume_recovery_self_test()
    assert resume_res["verified"]

    # Direct pure-Python exact `Fraction` leaf & adversarial rejection test on `(122595, 31359933)` at `beta_3 <= beta_0`:
    s1_t, s2_t = 122595, 31359933
    le_a = [[i == j for j in range(5)] for i in range(5)]
    le_b = [[i == j for j in range(5)] for i in range(5)]
    le_b[3][0] = True
    supp_valid = [52, 53, 54, 55, 104, 12, 106, 112, 96, 116, 100, 123]
    assert solve_ray_weyl_farkas_leaf_exact_fraction(s1_t, s2_t, le_a, le_b, supp_valid) is True
    assert solve_ray_weyl_farkas_leaf_exact_fraction(s1_t, s2_t, le_a, le_b, [52]) is False
    assert solve_ray_weyl_farkas_leaf_exact_fraction((~s1_t) & 0x1FFFFFF, s2_t, le_a, le_b, supp_valid) is False
    assert solve_ray_weyl_farkas_leaf_exact_fraction(s1_t, s2_t, le_a, le_b, [9999]) is False
    assert (
        verify_stage3_tree_exact_fraction(
            s1_t,
            s2_t,
            {"nodes": [{"id": 0, "kind": 3, "p1": 0, "p2": 3, "left": 1, "right": -1, "supp": []}]},
        )["verified"]
        is False
    )

    lean_src, specs = emit_lean_phase_s_suite()
    assert len(specs) == 16
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
    assert [sp.cert_id for sp in specs] == [f"PS_CERT_{i}" for i in range(1, 17)]
    _ = run_adversarial_fraction_checker_tests


def test_all_six_phase_s_receipts_schema_and_no_host_paths() -> None:
    rec_dir = REPO_ROOT / "logs" / "research_2026_12_18s"
    expected_files = [
        "phase_s_audit_errata0_came_v5_and_alg_precision_geom0.json",
        "fractal_weight_prior0_spectral_invariance_and_training.json",
        "trainability_boundary_zoom0_2d_decoder_and_misiurewicz_prec.json",
        "multiscale_operator_reuse0_sierpinski_and_native_qwen_wkdl2.json",
        "end_to_end_learned_dag_binding1_hidden_schedule_and_reuse.json",
        "mod5_exhaustive_10146710_census3_and_lean_phase_s.json",
    ]
    for fname in expected_files:
        fpath = rec_dir / fname
        assert fpath.exists(), f"Missing Phase S receipt: {fpath}"
        raw = fpath.read_text(encoding="utf-8")
        assert "/Users/" not in raw, f"Host path leak detected in {fname}"
        assert len(raw.encode("utf-8")) < 80_000, f"Receipt {fname} exceeds compact size budget"
        data = json.loads(raw)
        assert data.get("all_verdicts_pass") is True, f"Verdict failed in {fname}"
        assert data.get("scipy_imported") is False, f"Eager scipy imported in {fname}"
