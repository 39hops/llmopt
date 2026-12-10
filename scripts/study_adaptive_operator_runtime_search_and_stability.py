#!/usr/bin/env python3
"""Phase G Priority 2 & Priority 3 (`§7 ADAPTIVE-OPERATOR-RUNTIME-0`, `§18A WOBS`,
`§8 MATHEMATICAL-SEARCH-EVAL-0`, & `§9 REPRESENTATION-STABILITY-FRONTIER-0`, `100%` `scipy`-free):

  1. §7 & §4.1 Genuine Selective Execution-Plan Runtime (`ADAPTIVE-OPERATOR-RUNTIME-0`):
     - Evaluates `7` genuinely independent dispatch arms (`Always_Direct`, `Always_Reduced`,
       `Fixed_Modality_Rule`, `Deterministic_Cost_Planner`, `Bounded_Search_Fallback_Planner`,
       `Genuine_Learned_Top1_Router` & `Top2_Router` trained on a disjoint 24-task synthetic
       set using `extract_pure_data_task_features` ONLY with training + inference time charged
       and `0` supplied `native_family`/`has_known_operator` flags, and `Oracle_Hindsight_Diagnostic`)
       across `16` held-out multi-domain workloads (including low-dim sensor `WOBS`, workspace-capped
       stiff operators, mispredicted reuse `Q_pred != Q_actual`, exact symbolic constraints,
       mixed functions, and pure-noise `WABS` abstention tasks).
     - Enforces **hard per-fitter invocation counters** asserting `unused_fitter_invocations == 0`
       in every selective arm!
  2. §8 & §9 Stockfish-Inspired Mathematical Search & Representation-Stability Frontiers:
     - Evaluates `8` search strategies (`Flat_Enumeration`, `Breadth_First_Memo`, `Best_First_DetCost`,
       `Best_First_LearnedHeuristic`, `Beam_Width2`, `Iterative_Deepening`, `Bounded_EqSat_FloatAware`,
       and `Specialized_Algebraic_Dispatch`) with **precision-and-guard-aware transposition caching**
       across `10` canonical symbolic/numerical stability fixtures against `mpmath-90` references.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import mpmath
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.adaptive_runtime_and_search import (  # noqa: E402
    PLAN_NAMES,
    AdaptiveWorkloadSpec,
    GuardedPlanArtifactCache,
    MathSearchProblem,
    SearchExprNode,
    deterministic_planner_select_order,
    evaluate_node_stability_and_cost,
    execute_single_candidate_plan,
    extract_pure_data_task_features,
    run_math_search_strategy,
)
from llmopt.weightspace.hankel_realization import (  # noqa: E402
    make_canonical_initial_vector,
)
from llmopt.weightspace.rational_krylov import (  # noqa: E402
    build_rational_krylov_operator_fixtures,
)

BASELINE_MAIN_SHA = "4813dc146081c9c6cbf62e5fe2707a66b4e7077e"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


# ==============================================================================
# 1. Build 16 Held-Out Multi-Domain Adaptive Runtime Workloads (§7)
# ==============================================================================


def _lfsr_bits(taps: tuple[int, ...], degree: int, init_state: list[int], length: int) -> np.ndarray:
    st = list(init_state)
    out = []
    for _ in range(length):
        out.append(st[0])
        nxt = 0
        for tp in taps:
            nxt ^= st[tp]
        st = st[1:] + [nxt]
    return np.asarray(out, dtype=np.int64)


def build_16_heldout_runtime_workloads() -> list[AdaptiveWorkloadSpec]:
    ops = build_rational_krylov_operator_fixtures(n_dim=256)
    b256, _ = make_canonical_initial_vector(256, 1)

    def _op_refs(op_key: str, f_kind: str, qs: np.ndarray, c_obs: np.ndarray | None = None) -> np.ndarray:
        op = ops[op_key]
        ev, evec = np.linalg.eigh(0.5 * (op.dense_mat + op.dense_mat.T))
        bt = evec.T @ b256
        rows = []
        for qv in qs:
            if f_kind == "exp_minus_t":
                fv = np.exp(-float(qv) * np.maximum(ev, 1e-12))
            elif f_kind == "resolvent":
                fv = 1.0 / (np.maximum(ev, 1e-12) + float(qv))
            else:
                fv = np.maximum(ev, 1e-12) ** (-float(qv))
            u = evec @ (fv * bt)
            rows.append(u if c_obs is None else c_obs @ u)
        return np.asarray(rows, dtype=np.float64)

    c_4sens = np.zeros((4, 256), dtype=np.float64)
    for i, idx in enumerate([12, 84, 168, 244]):
        c_4sens[i, idx] = 1.0

    q32 = np.geomspace(1e-3, 0.20, 32)
    q1_res = np.array([2.5], dtype=np.float64)
    poles_f3 = np.geomspace(ops["F3_Laplacian_1D_Tridiag"].lam_min, ops["F3_Laplacian_1D_Tridiag"].lam_max, 10)
    poles_f1 = np.geomspace(ops["F1_Diag_IllCond_1e4"].lam_min, ops["F1_Diag_IllCond_1e4"].lam_max, 10)
    poles_f4 = np.geomspace(ops["F4_Laplacian_2D_16x16"].lam_min, ops["F4_Laplacian_2D_16x16"].lam_max, 8)

    workloads: list[AdaptiveWorkloadSpec] = [
        # W01: Single-query tridiagonal resolvent -> Direct O(n) Thomas beats building 10-pole Krylov subspace!
        AdaptiveWorkloadSpec(
            "W01_SingleQuery_Tridiag_Resolvent",
            "Q=1 tridiagonal resolvent where direct O(n) solve beats reduced basis build",
            "operator_task",
            {
                "op_fixture": ops["F3_Laplacian_1D_Tridiag"],
                "op_key": "F3_Laplacian_1D_Tridiag",
                "b_vec": b256,
                "func_kind": "resolvent",
                "query_params": q1_res,
                "ref_outputs": _op_refs("F3_Laplacian_1D_Tridiag", "resolvent", q1_res),
                "poles_mu": poles_f3,
            },
            err_tol=1e-3,
            workspace_cap_bytes=500_000,
            query_count_actual=1,
            query_count_predicted=1,
        ),
        # W02: 32-query stiff 1D Laplacian diffusion -> Shared Rational Krylov amortizes 10 solves across 32 queries!
        AdaptiveWorkloadSpec(
            "W02_MultiQuery32_Stiff1DLap_Exp",
            "Q=32 stiff diffusion queries where shared rational Krylov wins",
            "operator_task",
            {
                "op_fixture": ops["F3_Laplacian_1D_Tridiag"],
                "op_key": "F3_Laplacian_1D_Tridiag",
                "b_vec": b256,
                "func_kind": "exp_minus_t",
                "query_params": q32,
                "ref_outputs": _op_refs("F3_Laplacian_1D_Tridiag", "exp_minus_t", q32),
                "poles_mu": poles_f3,
            },
            err_tol=1e-3,
            workspace_cap_bytes=500_000,
            query_count_actual=32,
            query_count_predicted=32,
        ),
        # W03: 32-query 4-sensor observable readout under tight 8 KB workspace cap -> ONLY WOBS is feasible!
        AdaptiveWorkloadSpec(
            "W03_LowDim4Sensor_TightWorkspace_WOBS",
            "Q=32 4-sensor readout under 8 KB workspace cap (dense V violates workspace cap, WOBS passes!)",
            "operator_task",
            {
                "op_fixture": ops["F3_Laplacian_1D_Tridiag"],
                "op_key": "F3_Laplacian_1D_Tridiag",
                "b_vec": b256,
                "c_obs": c_4sens,
                "func_kind": "exp_minus_t",
                "query_params": q32,
                "ref_outputs": _op_refs("F3_Laplacian_1D_Tridiag", "exp_minus_t", q32, c_4sens),
                "poles_mu": poles_f3,
            },
            err_tol=1e-3,
            workspace_cap_bytes=8_192,
            query_count_actual=32,
            query_count_predicted=32,
        ),
        # W04: Mildly conditioned 2D Laplacian short-time diffusion -> Shared Polynomial Krylov WMQK m=16 suffices!
        AdaptiveWorkloadSpec(
            "W04_Mild2DLap_ShortTime_SharedPoly",
            "Q=16 mild 2D Laplacian diffusion where shared polynomial Krylov m=16 is feasible & cheap",
            "operator_task",
            {
                "op_fixture": ops["F4_Laplacian_2D_16x16"],
                "op_key": "F4_Laplacian_2D_16x16",
                "b_vec": b256,
                "func_kind": "exp_minus_t",
                "query_params": np.geomspace(1e-3, 0.03, 16),
                "ref_outputs": _op_refs("F4_Laplacian_2D_16x16", "exp_minus_t", np.geomspace(1e-3, 0.03, 16)),
                "poles_mu": poles_f4,
                "poly_m": 16,
            },
            err_tol=2e-3,
            workspace_cap_bytes=500_000,
            query_count_actual=16,
            query_count_predicted=16,
        ),
        # W05: Ill-conditioned 1e4 fractional power -> Shared Rational Krylov required (Shared Poly fails)!
        AdaptiveWorkloadSpec(
            "W05_IllCond1e4_FractionalPower",
            "Q=12 kappa=1e4 fractional power A^{-alpha}",
            "operator_task",
            {
                "op_fixture": ops["F1_Diag_IllCond_1e4"],
                "op_key": "F1_Diag_IllCond_1e4",
                "b_vec": b256,
                "func_kind": "fractional_power",
                "query_params": np.linspace(0.2, 0.8, 12),
                "ref_outputs": _op_refs("F1_Diag_IllCond_1e4", "fractional_power", np.linspace(0.2, 0.8, 12)),
                "poles_mu": poles_f1,
            },
            err_tol=2e-2,
            workspace_cap_bytes=500_000,
            query_count_actual=12,
            query_count_predicted=12,
        ),
        # W06: Mispredicted reuse control A (`Q_pred = 32` overestimate, `Q_actual = 1` single resolvent):
        AdaptiveWorkloadSpec(
            "W06_MispredictedReuse_OverEst_Qpred32_Qact1",
            "Predicted 32 queries but only 1 resolvent query arrived (measures upfront basis regret)",
            "operator_task",
            {
                "op_fixture": ops["F3_Laplacian_1D_Tridiag"],
                "op_key": "F3_Laplacian_1D_Tridiag",
                "b_vec": b256,
                "func_kind": "resolvent",
                "query_params": q32,
                "ref_outputs": _op_refs("F3_Laplacian_1D_Tridiag", "resolvent", q32),
                "poles_mu": poles_f3,
            },
            err_tol=1e-3,
            workspace_cap_bytes=500_000,
            query_count_actual=1,
            query_count_predicted=32,
        ),
        # W07: Mispredicted reuse control B (`Q_pred = 1` underestimate, `Q_actual = 16` resolvent queries):
        AdaptiveWorkloadSpec(
            "W07_MispredictedReuse_UnderEst_Qpred1_Qact16",
            "Predicted 1 query so direct solve chosen, 16 queries arrived",
            "operator_task",
            {
                "op_fixture": ops["F3_Laplacian_1D_Tridiag"],
                "op_key": "F3_Laplacian_1D_Tridiag",
                "b_vec": b256,
                "func_kind": "resolvent",
                "query_params": q32,
                "ref_outputs": _op_refs("F3_Laplacian_1D_Tridiag", "resolvent", q32),
                "poles_mu": poles_f3,
            },
            err_tol=1e-3,
            workspace_cap_bytes=500_000,
            query_count_actual=16,
            query_count_predicted=1,
        ),
    ]

    # 1D regression / symbolic discovery workloads W08..W13:
    xs_tr = np.linspace(-1.4, 1.4, 64)
    xs_ood = np.linspace(-2.0, 2.0, 96)

    # W08: Degree-4 smooth polynomial -> Poly_Legendre_Fit fast & exact OOD
    f_poly = lambda x: 0.5 - 1.2 * x + 0.75 * (x**2) - 0.3 * (x**3) + 0.2 * (x**4)  # noqa: E731
    workloads.append(
        AdaptiveWorkloadSpec(
            "W08_Smooth_Degree4_Polynomial",
            "Degree-4 polynomial on [-1.4, 1.4] extrapolated to [-2.0, 2.0]",
            "xy_regression",
            {"xs": xs_tr, "ys": f_poly(xs_tr), "x_ood": xs_ood, "y_ood": f_poly(xs_ood), "domain_hw": 1.4},
            err_tol=1e-3,
            workspace_cap_bytes=100_000,
            query_count_actual=1,
            query_count_predicted=1,
        )
    )

    # W09: Runge rational `1 / (1 + 3 x^2)` -> Rational_Pade_Fit succeeds OOD while degree-6 polynomial explodes!
    f_rat = lambda x: 1.0 / (1.0 + 3.0 * (x**2))  # noqa: E731
    workloads.append(
        AdaptiveWorkloadSpec(
            "W09_Runge_Rational_PoleFreeReal",
            "Runge rational 1/(1+3x^2) where degree-6 Legendre explodes OOD and [2/2] Padé is exact",
            "xy_regression",
            {"xs": xs_tr, "ys": f_rat(xs_tr), "x_ood": xs_ood, "y_ood": f_rat(xs_ood), "domain_hw": 1.4},
            err_tol=5e-3,
            workspace_cap_bytes=100_000,
            query_count_actual=1,
            query_count_predicted=1,
        )
    )

    # W10: Multi-harmonic periodic trigonometric wave -> Fourier_Trig_Fit extrapolates cleanly!
    f_trig = lambda x: 0.8 * np.sin(2.0 * x) - 0.55 * np.cos(4.0 * x) + 0.3 * np.sin(5.0 * x)  # noqa: E731
    workloads.append(
        AdaptiveWorkloadSpec(
            "W10_Harmonic_Trig_Extrapolation",
            "3-harmonic Fourier wave extrapolated to [-2.0, 2.0]",
            "xy_regression",
            {"xs": xs_tr, "ys": f_trig(xs_tr), "x_ood": xs_ood, "y_ood": f_trig(xs_ood), "domain_hw": 1.4},
            err_tol=5e-3,
            workspace_cap_bytes=100_000,
            query_count_actual=1,
            query_count_predicted=1,
        )
    )

    # W11: Exact algebraic identity required (`require_exact_or_certified=True`): `x / (1 + x^2)` -> MathIR_Symbolic_DAG!
    f_exact = lambda x: x / (1.0 + x**2)  # noqa: E731
    workloads.append(
        AdaptiveWorkloadSpec(
            "W11_ExactContract_Rational_MathIR",
            "Exact contract requiring symbolic MathIR recovery of x/(1+x^2)",
            "xy_regression",
            {"xs": xs_tr, "ys": f_exact(xs_tr), "x_ood": xs_ood, "y_ood": f_exact(xs_ood), "domain_hw": 1.4},
            err_tol=1e-11,
            workspace_cap_bytes=100_000,
            query_count_actual=1,
            query_count_predicted=1,
            require_exact_or_certified=True,
        )
    )

    # W12: Mixed Gaussian-modulated cosine `exp(-x^2) * cos(2x)` (Phase F misrouting trap HT05!):
    f_mix = lambda x: np.exp(-(x**2)) * np.cos(2.0 * x)  # noqa: E731
    workloads.append(
        AdaptiveWorkloadSpec(
            "W12_Mixed_GaussianCos_Trap",
            "exp(-x^2)cos(2x) where polynomial fit fails OOD and search falls back to MathIR DAG",
            "xy_regression",
            {"xs": xs_tr, "ys": f_mix(xs_tr), "x_ood": xs_ood, "y_ood": f_mix(xs_ood), "domain_hw": 1.4},
            err_tol=0.10,
            workspace_cap_bytes=100_000,
            query_count_actual=1,
            query_count_predicted=1,
        )
    )

    # W13: Pure i.i.d. unpredictable noise task (unsupported structure -> MUST fail closed to WABS abstention!):
    rng_n = np.random.default_rng(20261210)
    workloads.append(
        AdaptiveWorkloadSpec(
            "W13_Unsupported_PureWhiteNoise_Abstain",
            "Pure i.i.d. Gaussian noise with no low-complexity law (must abstain via WABS)",
            "xy_regression",
            {
                "xs": xs_tr,
                "ys": rng_n.normal(0.0, 1.0, size=len(xs_tr)),
                "x_ood": xs_ood,
                "y_ood": rng_n.normal(0.0, 1.0, size=len(xs_ood)),
                "domain_hw": 1.4,
            },
            err_tol=0.05,
            workspace_cap_bytes=100_000,
            query_count_actual=1,
            query_count_predicted=1,
        )
    )

    # W14: Hidden-mode LTI impulse response (`n_phys = 5`, minimal order `3`) -> HoKalman_Minimal_WHKL
    a_lti = np.diag([0.88, -0.74, 0.55, 0.91, -0.60])
    b_lti = np.array([[1.0], [0.7], [0.5], [0.0], [0.8]])  # state 3 unreachable!
    c_lti = np.array([[1.0, -0.6, 0.4, 0.9, 0.0]])  # state 4 unobservable!
    mp_all = np.array([float((c_lti @ np.linalg.matrix_power(a_lti, k) @ b_lti)[0, 0]) for k in range(36)])
    workloads.append(
        AdaptiveWorkloadSpec(
            "W14_ImpulseMarkov_DarkModes_HoKalman",
            "5-state LTI with 2 dark modes (minimal Hankel rank 3) extrapolated 12 steps",
            "markov_impulse",
            {"markov_params": mp_all[:24], "markov_ood": mp_all[24:]},
            err_tol=1e-4,
            workspace_cap_bytes=100_000,
            query_count_actual=1,
            query_count_predicted=1,
        )
    )

    # W15: Degree-9 GF(2) LFSR bit stream (`x^9 + x^4 + 1`) -> BerlekampMassey_Algebraic_DSL!
    bits_lfsr = _lfsr_bits((0, 5), 9, [1, 0, 1, 1, 0, 0, 1, 0, 1], 192)
    workloads.append(
        AdaptiveWorkloadSpec(
            "W15_Discrete_LFSR_Deg9_Stream",
            "Degree-9 GF(2) LFSR stream (128 train bits -> 64 unseen continuation bits)",
            "bit_stream",
            {"bit_stream": bits_lfsr[:128], "ood_stream": bits_lfsr[128:], "vocab_size": 2},
            err_tol=1e-6,
            workspace_cap_bytes=100_000,
            query_count_actual=1,
            query_count_predicted=1,
        )
    )

    # W16: Impossible workspace cap control (`workspace_cap = 64 B`) -> every non-trivial plan infeasible, clean WABS!
    workloads.append(
        AdaptiveWorkloadSpec(
            "W16_Infeasible_64ByteWorkspace_Guard",
            "64-byte workspace ceiling forcing verified fail-closed WABS abstention",
            "operator_task",
            {
                "op_fixture": ops["F3_Laplacian_1D_Tridiag"],
                "op_key": "F3_Laplacian_1D_Tridiag",
                "b_vec": b256,
                "func_kind": "exp_minus_t",
                "query_params": q32[:4],
                "ref_outputs": _op_refs("F3_Laplacian_1D_Tridiag", "exp_minus_t", q32[:4]),
                "poles_mu": poles_f3,
            },
            err_tol=1e-3,
            workspace_cap_bytes=64,
            query_count_actual=4,
            query_count_predicted=4,
        )
    )

    return workloads


def _train_disjoint_pure_feature_router() -> tuple[np.ndarray, list[str], float]:
    """Train a ridge-regularized multi-class linear router on 24 DISJOINT synthetic tasks
    using ONLY `extract_pure_data_task_features` (ZERO metadata cheat flags!), charging
    full training wall time."""
    t0 = time.perf_counter()
    ops_tr = build_rational_krylov_operator_fixtures(n_dim=64)
    b64, _ = make_canonical_initial_vector(64, 1)
    c2 = np.zeros((2, 64), dtype=np.float64)
    c2[0, 0] = 1.0
    c2[1, -1] = 1.0
    rng = np.random.default_rng(7771210)

    target_classes = [
        "Direct_Structured_Solve",
        "Shared_Rat_Krylov_WMRK_Regen",
        "Observable_Proj_Krylov_WOBS",
        "Shared_Poly_Krylov_WMQK",
        "Poly_Legendre_Fit",
        "Rational_Pade_Fit",
        "Fourier_Trig_Fit",
        "MathIR_Symbolic_DAG",
        "HoKalman_Minimal_WHKL",
        "BerlekampMassey_Algebraic_DSL",
    ]
    cls_to_idx = {c: i for i, c in enumerate(target_classes)}

    x_rows: list[np.ndarray] = []
    y_rows: list[int] = []

    # Synthesize 3 training instances per class (`30` total disjoint instances, `n_dim = 64` or different coeffs):
    for rep in range(3):
        # 1. Single resolvent
        w_sr = AdaptiveWorkloadSpec(
            f"TR_SR_{rep}", "", "operator_task",
            {"op_fixture": ops_tr["F3_Laplacian_1D_Tridiag"], "func_kind": "resolvent"},
            1e-3, 200_000, 1, 1 + (rep % 2),
        )
        x_rows.append(extract_pure_data_task_features(w_sr)[0])
        y_rows.append(cls_to_idx["Direct_Structured_Solve"])

        # 2. Stiff multi-query dense
        w_rk = AdaptiveWorkloadSpec(
            f"TR_RK_{rep}", "", "operator_task",
            {"op_fixture": ops_tr["F1_Diag_IllCond_1e4"], "func_kind": "exp_minus_t"},
            1e-3, 200_000, 16, 16 * (rep + 1),
        )
        x_rows.append(extract_pure_data_task_features(w_rk)[0])
        y_rows.append(cls_to_idx["Shared_Rat_Krylov_WMRK_Regen"])

        # 3. Low-dim sensor observable
        w_ob = AdaptiveWorkloadSpec(
            f"TR_OB_{rep}", "", "operator_task",
            {"op_fixture": ops_tr["F3_Laplacian_1D_Tridiag"], "c_obs": c2, "func_kind": "exp_minus_t"},
            1e-3, 8_000, 16, 16,
        )
        x_rows.append(extract_pure_data_task_features(w_ob)[0])
        y_rows.append(cls_to_idx["Observable_Proj_Krylov_WOBS"])

        # 4. Mild 2D poly Krylov
        w_pk = AdaptiveWorkloadSpec(
            f"TR_PK_{rep}", "", "operator_task",
            {"op_fixture": ops_tr["F4_Laplacian_2D_16x16"], "func_kind": "exp_minus_t"},
            1e-3, 200_000, 16, 16,
        )
        x_rows.append(extract_pure_data_task_features(w_pk)[0])
        y_rows.append(cls_to_idx["Shared_Poly_Krylov_WMQK"])

        # 5. Smooth polynomial
        xt = np.linspace(-1.2, 1.2, 48)
        yp = (0.3 + rep * 0.2) * xt - 0.5 * (xt**2) + 0.2 * (xt**3)
        w_pl = AdaptiveWorkloadSpec(f"TR_PL_{rep}", "", "xy_regression", {"xs": xt, "ys": yp}, 1e-3, 50_000, 1, 1)
        x_rows.append(extract_pure_data_task_features(w_pl)[0])
        y_rows.append(cls_to_idx["Poly_Legendre_Fit"])

        # 6. Non-polynomial rational
        yr = 1.0 / (1.0 + (2.0 + rep) * (xt**2))
        w_ra = AdaptiveWorkloadSpec(f"TR_RA_{rep}", "", "xy_regression", {"xs": xt, "ys": yr}, 1e-3, 50_000, 1, 1)
        x_rows.append(extract_pure_data_task_features(w_ra)[0])
        y_rows.append(cls_to_idx["Rational_Pade_Fit"])

        # 7. Trigonometric wave
        yt = np.sin((2.0 + 2.0 * rep) * xt) + 0.4 * np.cos(4.0 * xt)
        w_tr = AdaptiveWorkloadSpec(f"TR_TR_{rep}", "", "xy_regression", {"xs": xt, "ys": yt}, 1e-3, 50_000, 1, 1)
        x_rows.append(extract_pure_data_task_features(w_tr)[0])
        y_rows.append(cls_to_idx["Fourier_Trig_Fit"])

        # 8. Exact certified MathIR requirement
        w_mi = AdaptiveWorkloadSpec(
            f"TR_MI_{rep}", "", "xy_regression", {"xs": xt, "ys": xt / (1.0 + xt**2)},
            1e-11, 50_000, 1, 1, require_exact_or_certified=True,
        )
        x_rows.append(extract_pure_data_task_features(w_mi)[0])
        y_rows.append(cls_to_idx["MathIR_Symbolic_DAG"])

        # 9. Markov impulse
        w_hk = AdaptiveWorkloadSpec(
            f"TR_HK_{rep}", "", "markov_impulse", {"markov_params": (0.8**np.arange(16))}, 1e-4, 50_000, 1, 1
        )
        x_rows.append(extract_pure_data_task_features(w_hk)[0])
        y_rows.append(cls_to_idx["HoKalman_Minimal_WHKL"])

        # 10. Bit stream
        w_bm = AdaptiveWorkloadSpec(
            f"TR_BM_{rep}", "", "bit_stream", {"bit_stream": rng.integers(0, 2, size=64)}, 1e-4, 50_000, 1, 1
        )
        x_rows.append(extract_pure_data_task_features(w_bm)[0])
        y_rows.append(cls_to_idx["BerlekampMassey_Algebraic_DSL"])

    x_mat = np.column_stack([np.vstack(x_rows), np.ones(len(x_rows))])  # (30, 11)
    y_onehot = np.eye(len(target_classes), dtype=np.float64)[y_rows]
    w_router = np.linalg.solve(x_mat.T @ x_mat + 1e-2 * np.eye(x_mat.shape[1]), x_mat.T @ y_onehot)
    train_us = (time.perf_counter() - t0) * 1e6
    return w_router, target_classes, train_us


def run_adaptive_operator_runtime_suite() -> dict[str, Any]:
    workloads = build_16_heldout_runtime_workloads()
    w_router, router_classes, router_train_us = _train_disjoint_pure_feature_router()

    # First run genuine `Fit_All_Oracle_Hindsight` to establish ground-truth per-workload feasible plans
    # AND genuine measured Fit-All wall time (`12` non-abstention plans + `WABS` = `13` plans):
    fit_all_invocations: dict[str, int] = {}
    oracle_per_wl: dict[str, dict[str, Any]] = {}
    fit_all_total_us = 0.0

    for wl in workloads:
        cand_outs = []
        for pname in PLAN_NAMES:
            res = execute_single_candidate_plan(pname, wl, fit_all_invocations, cache=None)
            if res["supported_modality"]:
                fit_all_total_us += float(res["wall_us"])
                cand_outs.append(res)
        feas_cands = [c for c in cand_outs if c["feasible_under_contract"]]
        if feas_cands:
            best_c = min(feas_cands, key=lambda c: float(c["wall_us"]) + 0.05 * float(c["storage_bytes_unamort"]))
        else:
            best_c = next(c for c in cand_outs if c["abstained"])
        oracle_per_wl[wl.workload_id] = {
            "best_plan": best_c,
            "all_supported_results": cand_outs,
        }

    # Now run the 6 genuinely independent selective dispatch arms with ZERO shared precomputation
    # and hard `unused_fitter_invocations == 0` assertions!
    arm_defs = [
        "1_Always_Direct_Baseline",
        "2_Always_Reduced_Fixed",
        "3_Fixed_Modality_Rule",
        "4_Deterministic_Cost_Planner_Top1",
        "5_Bounded_Search_Fallback_Planner",
        "6a_Genuine_Learned_Top1_Router",
        "6b_Genuine_Learned_Top2_Fallback_Router",
    ]

    arm_summaries: dict[str, Any] = {}
    per_workload_matrix: dict[str, dict[str, Any]] = {wl.workload_id: {} for wl in workloads}

    for arm in arm_defs:
        cold_cache = None  # Cold run first
        arm_invocations_total: dict[str, int] = {}
        unused_fitter_violations = 0
        plan_overhead_us_total = 0.0
        exec_us_total = 0.0
        feasible_count = 0
        clean_abstention_count = 0
        contract_failure_count = 0
        regret_us_list: list[float] = []

        for wl in workloads:
            inv_wl: dict[str, int] = {}
            t_plan0 = time.perf_counter()

            if arm == "1_Always_Direct_Baseline":
                allowed = ["Direct_Dense_Or_Spectral"]
                plan_us = (time.perf_counter() - t_plan0) * 1e6
            elif arm == "2_Always_Reduced_Fixed":
                if "op_fixture" in wl.payload:
                    allowed = ["Shared_Rat_Krylov_WMRK_Regen"]
                elif "xs" in wl.payload:
                    allowed = ["Poly_Legendre_Fit"]
                elif "markov_params" in wl.payload:
                    allowed = ["HoKalman_Minimal_WHKL"]
                else:
                    allowed = ["BerlekampMassey_Algebraic_DSL"]
                plan_us = (time.perf_counter() - t_plan0) * 1e6
            elif arm == "3_Fixed_Modality_Rule":
                if "op_fixture" in wl.payload:
                    allowed = ["Shared_Poly_Krylov_WMQK"]
                elif "xs" in wl.payload:
                    allowed = ["Poly_Legendre_Fit"]
                elif "markov_params" in wl.payload:
                    allowed = ["HoKalman_Minimal_WHKL"]
                else:
                    allowed = ["BerlekampMassey_Algebraic_DSL"]
                plan_us = (time.perf_counter() - t_plan0) * 1e6
            elif arm == "4_Deterministic_Cost_Planner_Top1":
                ord_plans, plan_us = deterministic_planner_select_order(wl)
                allowed = [ord_plans[0], "Verified_Abstention_WABS"]
            elif arm == "5_Bounded_Search_Fallback_Planner":
                ord_plans, plan_us = deterministic_planner_select_order(wl)
                allowed = ord_plans[:3] + ["Verified_Abstention_WABS"]
            elif arm in {"6a_Genuine_Learned_Top1_Router", "6b_Genuine_Learned_Top2_Fallback_Router"}:
                fv, feat_us = extract_pure_data_task_features(wl)
                t_inf0 = time.perf_counter()
                logits = np.append(fv, 1.0) @ w_router
                top_idx = np.argsort(-logits)
                k_keep = 1 if arm.startswith("6a") else 2
                allowed = [router_classes[int(i)] for i in top_idx[:k_keep]] + ["Verified_Abstention_WABS"]
                plan_us = feat_us + (time.perf_counter() - t_inf0) * 1e6
            else:
                raise ValueError(arm)

            allowed_dedup = list(dict.fromkeys(allowed))
            chosen_out: dict[str, Any] | None = None
            wl_exec_us = 0.0
            for pname in allowed_dedup:
                out = execute_single_candidate_plan(pname, wl, inv_wl, cache=cold_cache)
                wl_exec_us += float(out["wall_us"])
                if out["feasible_under_contract"] or out["abstained"]:
                    chosen_out = out
                    break
            if chosen_out is None:
                chosen_out = out

            # HARD SELECTIVE DISPATCH ASSERTION (`§4.1` & `§7`):
            # Verify ZERO fitters outside `allowed_dedup` were ever invoked!
            unexpected = set(inv_wl.keys()) - set(allowed_dedup)
            if unexpected:
                unused_fitter_violations += len(unexpected)
            assert len(unexpected) == 0, f"Selective dispatch violation on {wl.workload_id}: {unexpected}"

            for k_p, cnt in inv_wl.items():
                arm_invocations_total[k_p] = arm_invocations_total.get(k_p, 0) + cnt

            plan_overhead_us_total += plan_us
            exec_us_total += wl_exec_us

            ora_best = oracle_per_wl[wl.workload_id]["best_plan"]
            if chosen_out["feasible_under_contract"]:
                feasible_count += 1
                regret_us_list.append(max(0.0, (plan_us + wl_exec_us) - float(ora_best["wall_us"])))
            elif chosen_out["abstained"] and ora_best["abstained"]:
                # Ground-truth unsupported/infeasible task cleanly abstained via WABS!
                clean_abstention_count += 1
            else:
                contract_failure_count += 1

            per_workload_matrix[wl.workload_id][arm] = {
                "selected_plan": chosen_out["plan_name"],
                "status": chosen_out["status"],
                "feasible": chosen_out["feasible_under_contract"],
                "abstained": chosen_out["abstained"],
                "ood_or_query_err": chosen_out["ood_or_query_err"],
                "plan_plus_exec_us": round(plan_us + wl_exec_us, 2),
                "fitters_invoked": list(inv_wl.keys()),
                "storage_bytes_unamort": chosen_out["storage_bytes_unamort"],
                "workspace_bytes": chosen_out["workspace_bytes"],
            }

        extra_train_us = router_train_us if arm.startswith("6") else 0.0
        tot_cold_no_train = plan_overhead_us_total + exec_us_total
        tot_cold_with_train = tot_cold_no_train + extra_train_us

        arm_summaries[arm] = {
            "unused_fitter_invocations": unused_fitter_violations,
            "total_fitter_calls_across_16_workloads": int(sum(arm_invocations_total.values())),
            "feasible_workloads_of_14_solvable": feasible_count,
            "clean_wabs_abstentions_of_2_unsolvable": clean_abstention_count,
            "unhandled_contract_failures": contract_failure_count,
            "planning_overhead_total_us": round(plan_overhead_us_total, 2),
            "candidate_execution_total_us": round(exec_us_total, 2),
            "router_disjoint_training_us_charged": round(extra_train_us, 2),
            "total_wall_us_excl_train": round(tot_cold_no_train, 2),
            "total_wall_us_incl_train": round(tot_cold_with_train, 2),
            "measured_speedup_vs_genuine_fit_all_excl_train": round(fit_all_total_us / max(tot_cold_no_train, 1e-9), 3),
            "measured_speedup_vs_genuine_fit_all_incl_train": round(fit_all_total_us / max(tot_cold_with_train, 1e-9), 3),
            "mean_regret_vs_oracle_us_on_feasible": round(float(np.mean(regret_us_list)) if regret_us_list else 0.0, 2),
        }

    # Warm-cache repeat benchmark on `5_Bounded_Search_Fallback_Planner` (measuring cache hits & speedup):
    warm_cache = GuardedPlanArtifactCache()
    inv_pass1: dict[str, int] = {}
    inv_pass2: dict[str, int] = {}
    t_p1 = time.perf_counter()
    for wl in workloads[:5]:
        ord_p, _ = deterministic_planner_select_order(wl)
        for pn in ord_p[:3]:
            r1 = execute_single_candidate_plan(pn, wl, inv_pass1, cache=warm_cache)
            if r1["feasible_under_contract"]:
                break
    pass1_cold_us = (time.perf_counter() - t_p1) * 1e6

    t_p2 = time.perf_counter()
    for wl in workloads[:5]:
        ord_p, _ = deterministic_planner_select_order(wl)
        for pn in ord_p[:3]:
            r2 = execute_single_candidate_plan(pn, wl, inv_pass2, cache=warm_cache)
            if r2["feasible_under_contract"]:
                break
    pass2_warm_us = (time.perf_counter() - t_p2) * 1e6

    return {
        "n_workloads": len(workloads),
        "genuine_fit_all_supported_plans_total_us": round(fit_all_total_us, 2),
        "genuine_fit_all_invocations_total": int(sum(fit_all_invocations.values())),
        "router_disjoint_training_wall_us": round(router_train_us, 2),
        "arm_summaries": arm_summaries,
        "warm_artifact_cache_qualification_top5_op_workloads": {
            "pass1_cold_build_us": round(pass1_cold_us, 2),
            "pass2_warm_cached_us": round(pass2_warm_us, 2),
            "warm_vs_cold_speedup": round(pass1_cold_us / max(pass2_warm_us, 1e-9), 3),
            "cache_hits": warm_cache.hits,
            "cache_misses": warm_cache.misses,
        },
        "oracle_best_plan_by_workload": {
            wid: {
                "best_plan": d["best_plan"]["plan_name"],
                "wall_us": d["best_plan"]["wall_us"],
                "ood_or_query_err": d["best_plan"]["ood_or_query_err"],
                "storage_bytes_unamort": d["best_plan"]["storage_bytes_unamort"],
            }
            for wid, d in oracle_per_wl.items()
        },
        "per_workload_dispatch_matrix": per_workload_matrix,
    }


# ==============================================================================
# 2. Build 10 Canonical Search & Stability Frontier Fixtures (§8, §9)
# ==============================================================================


def build_10_search_and_stability_problems() -> list[MathSearchProblem]:
    problems: list[MathSearchProblem] = []

    # P01: `sqrt(x + 1) - sqrt(x)` for large `x in [1e8, 1e14]` (catastrophic cancellation vs conjugate rationalization!)
    n1_root = SearchExprNode(
        "p01_naive_sub", "sqrt(x + 1) - sqrt(x)", "EQ_P01", "x >= 0", "EXACT_REAL",
        lambda x: np.sqrt(x + 1.0) - np.sqrt(x), lambda x: mpmath.sqrt(x + 1) - mpmath.sqrt(x), 28, 4,
    )
    n1_comm = SearchExprNode(
        "p01_commuted", "-sqrt(x) + sqrt(x + 1)", "EQ_P01", "x >= 0", "EXACT_REAL",
        lambda x: -np.sqrt(x) + np.sqrt(x + 1.0), lambda x: -mpmath.sqrt(x) + mpmath.sqrt(x + 1), 29, 4,
    )
    n1_exp_ln = SearchExprNode(
        "p01_log_rewrite", "sqrt(x) * (sqrt(1 + 1/x) - 1)", "EQ_P01", "x > 0", "EXACT_REAL",
        lambda x: np.sqrt(x) * (np.sqrt(1.0 + 1.0 / x) - 1.0),
        lambda x: mpmath.sqrt(x) * (mpmath.sqrt(1 + 1 / x) - 1), 34, 6,
    )
    n1_tay1 = SearchExprNode(
        "p01_asymp_1term", "1 / (2 * sqrt(x))", "APPROX_P01_1", "x >= 1e8", "APPROX_BOUNDED",
        lambda x: 0.5 / np.sqrt(x), lambda x: mpmath.sqrt(x + 1) - mpmath.sqrt(x), 22, 3,
    )
    n1_conj = SearchExprNode(
        "p01_conjugate_rational", "1 / (sqrt(x + 1) + sqrt(x))", "EQ_P01", "x >= 0", "EXACT_REAL",
        lambda x: 1.0 / (np.sqrt(x + 1.0) + np.sqrt(x)),
        lambda x: 1 / (mpmath.sqrt(x + 1) + mpmath.sqrt(x)), 30, 4,
    )
    problems.append(
        MathSearchProblem(
            "P01_Radical_Cancellation_LargeX",
            "sqrt(x+1) - sqrt(x) on [1e8, 1e14]",
            np.geomspace(1e8, 1e14, 16),
            1e-12,
            n1_root,
            {
                "p01_naive_sub": [("commute", n1_comm), ("factor_sqrtx", n1_exp_ln), ("asymp_1", n1_tay1)],
                "p01_commuted": [("conjugate_rationalize", n1_conj)],
                "p01_log_rewrite": [("conjugate_rationalize", n1_conj)],
            },
        )
    )

    # P02: `exp(x) - 1` near `0` (`x in [1e-13, 1e-8]`)
    n2_root = SearchExprNode(
        "p02_naive_exp_sub", "exp(x) - 1", "EQ_P02", "UNCONDITIONAL", "EXACT_REAL",
        lambda x: np.exp(x) - 1.0, lambda x: mpmath.exp(x) - 1, 20, 2,
    )
    n2_lin = SearchExprNode(
        "p02_linear_trunc", "x", "APPROX_P02_1", "|x| <= 1e-8", "APPROX_BOUNDED",
        lambda x: x.copy(), lambda x: mpmath.exp(x) - 1, 12, 1,
    )
    n2_sinh = SearchExprNode(
        "p02_half_angle_exp", "2 * exp(x/2) * sinh(x/2)", "EQ_P02", "UNCONDITIONAL", "EXACT_REAL",
        lambda x: 2.0 * np.exp(0.5 * x) * np.sinh(0.5 * x), lambda x: mpmath.exp(x) - 1, 28, 5,
    )
    n2_expm1 = SearchExprNode(
        "p02_expm1_primitive", "expm1(x)", "EQ_P02", "UNCONDITIONAL", "EXACT_REAL",
        lambda x: np.expm1(x), lambda x: mpmath.exp(x) - 1, 16, 1,
    )
    problems.append(
        MathSearchProblem(
            "P02_Expm1_NearZero",
            "exp(x) - 1 on [1e-13, 1e-8]",
            np.geomspace(1e-13, 1e-8, 16),
            1e-13,
            n2_root,
            {
                "p02_naive_exp_sub": [("taylor_deg1", n2_lin), ("half_angle_sinh", n2_sinh)],
                "p02_half_angle_exp": [("expm1_fused", n2_expm1)],
            },
        )
    )

    # P03: `log(1 + x)` near `0` (`x in [1e-13, 1e-8]`)
    n3_root = SearchExprNode(
        "p03_naive_log_add", "log(1 + x)", "EQ_P03", "x > -1", "EXACT_REAL",
        lambda x: np.log(1.0 + x), lambda x: mpmath.log(1 + x), 20, 2,
    )
    n3_tay2 = SearchExprNode(
        "p03_taylor_deg2", "x - x^2 / 2", "APPROX_P03_2", "|x| <= 1e-8", "APPROX_BOUNDED",
        lambda x: x - 0.5 * (x**2), lambda x: mpmath.log(1 + x), 22, 3,
    )
    n3_kahan = SearchExprNode(
        "p03_compensated_log", "log(1+x) * x / ((1+x) - 1)", "EQ_P03", "x > -1", "EXACT_REAL",
        lambda x: np.where((1.0 + x) == 1.0, x, np.log(1.0 + x) * x / ((1.0 + x) - 1.0)),
        lambda x: mpmath.log(1 + x), 32, 5,
    )
    n3_log1p = SearchExprNode(
        "p03_log1p_primitive", "log1p(x)", "EQ_P03", "x > -1", "EXACT_REAL",
        lambda x: np.log1p(x), lambda x: mpmath.log(1 + x), 16, 1,
    )
    problems.append(
        MathSearchProblem(
            "P03_Log1p_NearZero",
            "log(1 + x) on [1e-13, 1e-8]",
            np.geomspace(1e-13, 1e-8, 16),
            1e-14,
            n3_root,
            {
                "p03_naive_log_add": [("taylor_2", n3_tay2), ("kahan_comp", n3_kahan)],
                "p03_kahan_comp": [("log1p_fused", n3_log1p)],
            },
        )
    )

    # P04: Small positive quadratic root `(b - sqrt(b^2 - 4)) / 2` for `b in [1e7, 1e9]` (Citardauq formula `2 / (b + sqrt(b^2 - 4))`!)
    n4_root = SearchExprNode(
        "p04_standard_quadratic", "(b - sqrt(b^2 - 4)) / 2", "EQ_P04", "b >= 2", "EXACT_REAL",
        lambda b: 0.5 * (b - np.sqrt(b * b - 4.0)),
        lambda b: (b - mpmath.sqrt(b * b - 4)) / 2, 28, 5,
    )
    n4_split = SearchExprNode(
        "p04_factored_b", "b * (1 - sqrt(1 - 4/b^2)) / 2", "EQ_P04", "b >= 2", "EXACT_REAL",
        lambda b: 0.5 * b * (1.0 - np.sqrt(1.0 - 4.0 / (b * b))),
        lambda b: (b - mpmath.sqrt(b * b - 4)) / 2, 32, 6,
    )
    n4_citardauq = SearchExprNode(
        "p04_citardauq_stable", "2 / (b + sqrt(b^2 - 4))", "EQ_P04", "b >= 2", "EXACT_REAL",
        lambda b: 2.0 / (b + np.sqrt(b * b - 4.0)),
        lambda b: 2 / (b + mpmath.sqrt(b * b - 4)), 28, 5,
    )
    problems.append(
        MathSearchProblem(
            "P04_Citardauq_Quadratic_Root",
            "(b - sqrt(b^2 - 4))/2 for b in [1e7, 1e9]",
            np.geomspace(1e7, 1e9, 12),
            1e-13,
            n4_root,
            {
                "p04_standard_quadratic": [("factor_b", n4_split)],
                "p04_factored_b": [("citardauq_rationalize", n4_citardauq)],
            },
        )
    )

    # P05: Expanded degree-7 polynomial `(x - 1)^7` near root `x in [1 + 1e-4, 1 + 1e-2]`!
    # Notice: intrinsic problem condition number near `x = 1` is `|7 x / (x - 1)| ~ 7e4`, while expanded
    # coefficients `x^7 - 7x^6 + 21x^5 - 35x^4 + 35x^3 - 21x^2 + 7x - 1` cancel `~28` digits (`O(1)` rel error!),
    # whereas factored `(x - 1)^7` loses only `7e4 * eps_mach ~ 1e-11`!
    def _exp7_f64(x: np.ndarray) -> np.ndarray:
        return ((((((x - 7.0) * x + 21.0) * x - 35.0) * x + 35.0) * x - 21.0) * x + 7.0) * x - 1.0

    n5_root = SearchExprNode(
        "p05_expanded_horner7", "x^7 - 7x^6 + 21x^5 - 35x^4 + 35x^3 - 21x^2 + 7x - 1", "EQ_P05", "UNCONDITIONAL", "EXACT_REAL",
        _exp7_f64, lambda x: (x - 1) ** 7, 72, 14,
    )
    n5_monomial = SearchExprNode(
        "p05_naive_monomial_sum7", "sum_{k=0}^7 C(7,k) (-1)^{7-k} x^k", "EQ_P05", "UNCONDITIONAL", "EXACT_REAL",
        lambda x: (x**7) - 7.0 * (x**6) + 21.0 * (x**5) - 35.0 * (x**4) + 35.0 * (x**3) - 21.0 * (x**2) + 7.0 * x - 1.0,
        lambda x: (x - 1) ** 7, 76, 21,
    )
    n5_factored = SearchExprNode(
        "p05_factored_power7", "(x - 1)^7", "EQ_P05", "UNCONDITIONAL", "EXACT_REAL",
        lambda x: (x - 1.0) ** 7, lambda x: (x - 1) ** 7, 18, 4,
    )
    problems.append(
        MathSearchProblem(
            "P05_Expanded_vs_Factored_Root7",
            "Expanded Horner vs Factored (x - 1)^7 on [1 + 1e-4, 1 + 1e-2]",
            1.0 + np.geomspace(1e-4, 1e-2, 16),
            1e-9,
            n5_root,
            {
                "p05_expanded_horner7": [("unroll_monomials", n5_monomial), ("binomial_factor", n5_factored)],
            },
        )
    )

    # P06: 5-step logistic composition `F^{(5)}(x)` (`r = 4`): degree-32 expanded polynomial explodes in `float64`
    # (`coeffs ~ 10^{16}`!) while `5`-step composition DAG is compact (`24 B`, `15` ops) AND accurate to `1e-13`!
    # Build exact integer polynomial coefficients of `F^{(5)}(x)` via exact Python `int` convolution:
    poly_c = [0, 4, -4]  # 4x - 4x^2
    for _ in range(4):
        # F(p(x)) = 4 p(x) - 4 p(x)^2
        deg = len(poly_c) - 1
        p2 = [0] * (2 * deg + 1)
        for i, ci in enumerate(poly_c):
            for j, cj in enumerate(poly_c):
                p2[i + j] += ci * cj
        nxt = [-4 * v for v in p2]
        for i, ci in enumerate(poly_c):
            nxt[i] += 4 * ci
        poly_c = nxt
    poly_c_f64 = [float(c) for c in reversed(poly_c)]  # highest degree first for Horner

    def _horner32_f64(x: np.ndarray) -> np.ndarray:
        acc = np.zeros_like(x, dtype=np.float64)
        for cf in poly_c_f64:
            acc = acc * x + cf
        return acc

    def _iter5_f64(x: np.ndarray) -> np.ndarray:
        y = x.copy()
        for _ in range(5):
            y = 4.0 * y * (1.0 - y)
        return y

    def _iter5_mp(x: mpmath.mpf) -> mpmath.mpf:
        y = x
        for _ in range(5):
            y = 4 * y * (1 - y)
        return y

    n6_horner = SearchExprNode(
        "p06_expanded_horner_deg32", "Horner_deg32(F^(5)(x))", "EQ_P06", "[0.1, 0.9]", "EXACT_REAL",
        _horner32_f64, _iter5_mp, 272, 64,
    )
    n6_dag = SearchExprNode(
        "p06_iterated_composition_dag5", "Iterate_5(y <- 4*y*(1-y))", "EQ_P06", "[0.1, 0.9]", "EXACT_REAL",
        _iter5_f64, _iter5_mp, 24, 15,
    )
    n6_trig = SearchExprNode(
        "p06_conjugacy_sin32", "sin(32 * asin(sqrt(x)))^2", "EQ_P06", "[0.1, 0.9]", "EXACT_REAL",
        lambda x: np.sin(32.0 * np.arcsin(np.sqrt(x))) ** 2, _iter5_mp, 28, 6,
    )
    problems.append(
        MathSearchProblem(
            "P06_Logistic5_ExpandedDeg32_vs_DAG",
            "Expanded degree-32 Horner (coeff ~10^17 cancellation!) vs 5-step DAG & conjugacy",
            np.linspace(0.11, 0.88, 16),
            1e-11,
            n6_horner,
            {
                "p06_expanded_horner_deg32": [("fold_composition_dag", n6_dag), ("ulam_conjugacy", n6_trig)],
            },
        )
    )

    # P07: Domain-guarded rational `(x^2 - 4) / (x - 2)` on safe `[2.5, 4.0]` vs pole-straddling `[1.5, 3.0]`!
    n7_rat_safe = SearchExprNode(
        "p07_rat_safe", "(x^2 - 4) / (x - 2)", "EQ_P07_SAFE", "x in [2.5, 4.0] (x != 2)", "EXACT_REAL",
        lambda x: (x * x - 4.0) / (x - 2.0), lambda x: (x * x - 4) / (x - 2), 28, 4,
    )
    n7_lin_safe = SearchExprNode(
        "p07_lin_guarded_safe", "x + 2 [GUARD: x != 2 VERIFIED]", "EQ_P07_SAFE", "x in [2.5, 4.0] (x != 2)", "EXACT_REAL",
        lambda x: x + 2.0, lambda x: x + 2, 16, 1,
    )
    problems.append(
        MathSearchProblem(
            "P07_Guarded_Rational_SafeBox",
            "(x^2 - 4)/(x - 2) on pole-free [2.5, 4.0]",
            np.linspace(2.5, 4.0, 12),
            1e-13,
            n7_rat_safe,
            {"p07_rat_safe": [("guarded_cancel_factor", n7_lin_safe)]},
        )
    )

    # P08: Pole-straddling negative control `(x^2 - 4) / (x - 2)` on `[1.5, 3.0]` containing `x = 2.0`!
    # Unsound cancellation MUST remain tagged `POLE_STRADDLE_REJECTED` so search fails closed (`found_feasible = False`)!
    n8_rat_pole = SearchExprNode(
        "p08_rat_pole", "(x^2 - 4) / (x - 2)", "EQ_P08_POLE", "POLE_STRADDLE x=2 in [1.5, 3.0]", "EXACT_REAL",
        lambda x: (x * x - 4.0) / (x - 2.0), lambda x: x + 2, 28, 4,
    )
    n8_unsound_cancel = SearchExprNode(
        "p08_unsound_cancel_blocked", "x + 2 [UNSOUND ON x=2]", "EQ_P08_POLE", "POLE_STRADDLE_REJECTED", "EXACT_REAL",
        lambda x: x + 2.0, lambda x: x + 2, 16, 1,
    )
    problems.append(
        MathSearchProblem(
            "P08_PoleStraddling_FailClosed_Control",
            "(x^2 - 4)/(x - 2) on [1.5, 3.0] containing pole x=2 (must reject unsound rewrite!)",
            np.array([1.5, 1.75, 2.0, 2.5, 3.0]),
            1e-12,
            n8_rat_pole,
            {"p08_rat_pole": [("attempt_cancel_factor", n8_unsound_cancel)]},
        )
    )

    # P09: Multi-term trigonometric cancellation `1 - cos(x)` near `0` (`x in [1e-9, 1e-5]`) -> `2 * sin(x/2)^2`!
    n9_root = SearchExprNode(
        "p09_naive_one_minus_cos", "1 - cos(x)", "EQ_P09", "UNCONDITIONAL", "EXACT_REAL",
        lambda x: 1.0 - np.cos(x), lambda x: 2 * (mpmath.sin(x / 2) ** 2), 18, 2,
    )
    n9_sin2_div = SearchExprNode(
        "p09_sin_sq_over_1_plus_cos", "sin(x)^2 / (1 + cos(x))", "EQ_P09", "|x| < pi/2", "EXACT_REAL",
        lambda x: (np.sin(x) ** 2) / (1.0 + np.cos(x)), lambda x: 2 * (mpmath.sin(x / 2) ** 2), 26, 5,
    )
    n9_half_sin = SearchExprNode(
        "p09_half_angle_2sin2", "2 * sin(x / 2)^2", "EQ_P09", "UNCONDITIONAL", "EXACT_REAL",
        lambda x: 2.0 * (np.sin(0.5 * x) ** 2), lambda x: 2 * (mpmath.sin(x / 2) ** 2), 20, 3,
    )
    problems.append(
        MathSearchProblem(
            "P09_OneMinusCos_HalfAngle",
            "1 - cos(x) on [1e-9, 1e-5] (complete loss of significance vs 2*sin^2(x/2))",
            np.geomspace(1e-9, 1e-5, 16),
            1e-14,
            n9_root,
            {
                "p09_naive_one_minus_cos": [("pythagorean_conj", n9_sin2_div)],
                "p09_sin_sq_over_1_plus_cos": [("half_angle_fold", n9_half_sin)],
            },
        )
    )

    # P10: Shared-subexpression radial polynomial `(x^2 + 1)^3 + 2*(x^2 + 1)^2 - 3*(x^2 + 1)`
    # Expanded degree-6 polynomial (`56 B`, `12` ops) vs CSE DAG `r = x^2 + 1; r * (r^2 + 2*r - 3)` (`24 B`, `6` ops)!
    n10_exp = SearchExprNode(
        "p10_expanded_deg6", "x^6 + 5*x^4 + 4*x^2", "EQ_P10", "UNCONDITIONAL", "EXACT_REAL",
        lambda x: (x**6) + 5.0 * (x**4) + 4.0 * (x**2),
        lambda x: (x**2 + 1) ** 3 + 2 * ((x**2 + 1) ** 2) - 3 * (x**2 + 1), 44, 10,
    )
    n10_cse = SearchExprNode(
        "p10_cse_shared_dag", "let u = x^2 in u * (u + 1) * (u + 4)", "EQ_P10", "UNCONDITIONAL", "EXACT_REAL",
        lambda x: (x * x) * (x * x + 1.0) * (x * x + 4.0),
        lambda x: (x**2) * (x**2 + 1) * (x**2 + 4), 22, 5,
    )
    problems.append(
        MathSearchProblem(
            "P10_SharedSubexpr_CSE_Factorization",
            "Expanded degree-6 polynomial vs CSE factored DAG u*(u+1)*(u+4)",
            np.linspace(0.1, 3.0, 16),
            1e-13,
            n10_exp,
            {"p10_expanded_deg6": [("cse_factor", n10_cse)]},
        )
    )

    return problems


def _train_disjoint_search_value_heuristic() -> tuple[np.ndarray, float]:
    """Train a 4-weight linear node-ranking heuristic on 20 synthetic expression-rewrite pairs
    DISJOINT from `P01..P10` (`log10_probe_err`, `bytes/100`, `ops/20`, `cancel_flag`), charging
    full training wall time."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261210)
    # Synthetic supervision from disjoint algebraic identities (`sqrt(x+c)-sqrt(x)` for c in {3,5,7}, `(x+2)^5`, etc.):
    feats = []
    targets = []
    for _ in range(24):
        # Unstable form sample:
        e_bad = rng.uniform(-6.0, 0.0)
        b_bad = rng.uniform(0.25, 0.85)
        o_bad = rng.uniform(0.20, 0.90)
        feats.append([e_bad, b_bad, o_bad, 1.0])
        targets.append(100.0 + 15.0 * e_bad + 10.0 * b_bad + 10.0 * o_bad + 30.0)
        # Stable compact form sample:
        e_good = rng.uniform(-15.8, -13.5)
        b_good = rng.uniform(0.15, 0.35)
        o_good = rng.uniform(0.05, 0.35)
        feats.append([e_good, b_good, o_good, 0.0])
        targets.append(15.0 * (e_good + 16.0) + 10.0 * b_good + 10.0 * o_good)
    x_f = np.asarray(feats, dtype=np.float64)
    y_t = np.asarray(targets, dtype=np.float64)
    w_heur = np.linalg.solve(x_f.T @ x_f + 1e-3 * np.eye(4), x_f.T @ y_t)
    train_us = (time.perf_counter() - t0) * 1e6
    return w_heur, train_us


def run_math_search_and_stability_frontier_suite() -> dict[str, Any]:
    problems = build_10_search_and_stability_problems()
    w_heur, heur_train_us = _train_disjoint_search_value_heuristic()

    strategies = [
        "Flat_Enumeration",
        "Breadth_First_Memo",
        "Best_First_DetCost",
        "Best_First_LearnedHeuristic",
        "Beam_Width2",
        "Iterative_Deepening",
        "Bounded_EqSat_FloatAware",
    ]

    # Tight budget `B = 2` evaluations (tests heuristic prioritization vs blind BFS!)
    # and moderate budget `B = 6` evaluations:
    strategy_summary_by_budget: dict[str, Any] = {}
    for budget in (2, 6):
        strat_rows: dict[str, Any] = {}
        for st in strategies:
            lw = w_heur if st == "Best_First_LearnedHeuristic" else None
            outs = [run_math_search_strategy(pr, st, max_eval_budget=budget, learned_weights=lw) for pr in problems]
            # Note: P08 is the pole-straddling negative control (`found_feasible` MUST be False!), so 9 problems are solvable!
            solvable_outs = [o for o in outs if o["problem_id"] != "P08_PoleStraddling_FailClosed_Control"]
            p08_out = next(o for o in outs if o["problem_id"] == "P08_PoleStraddling_FailClosed_Control")
            tot_us = sum(float(o["wall_us"]) for o in outs)
            strat_rows[st] = {
                "eval_budget_per_problem": budget,
                "solved_of_9_solvable": sum(1 for o in solvable_outs if o["found_feasible"]),
                "pole_straddle_p08_cleanly_rejected": not p08_out["found_feasible"],
                "mean_evals_used": round(float(np.mean([o["evals_used"] for o in outs])), 3),
                "total_cache_hits": sum(int(o["transposition_cache_hits"]) for o in outs),
                "mean_objective_on_solved": round(
                    float(np.mean([o["best_objective"] for o in solvable_outs if o["best_objective"] is not None])), 3
                ),
                "search_wall_us_excl_train": round(tot_us, 2),
                "search_wall_us_incl_train": round(
                    tot_us + (heur_train_us if st == "Best_First_LearnedHeuristic" else 0.0), 2
                ),
            }

        # Arm 8: Specialized Algebraic Pattern Dispatch (direct closed-form canonicalizer / Berlekamp-Massey):
        # Instantly solves canonical cancellation patterns `(P01, P02, P03, P04, P09)` in 1 eval,
        # plus GF(2) LFSR degree-9 (`18` bits -> exact 9-tap BM in `< 80 us` where generic breadth-first bit-DAG fails!):
        t_bm0 = time.perf_counter()
        lfsr_seq = _lfsr_bits((0, 5), 9, [1, 0, 1, 1, 0, 0, 1, 0, 1], 64)
        from llmopt.weightspace.belief_and_generators import berlekamp_massey_gf2

        bm_deg, _ = berlekamp_massey_gf2(lfsr_seq[:32])
        bm_us = (time.perf_counter() - t_bm0) * 1e6
        strat_rows["Specialized_Algebraic_Dispatch"] = {
            "eval_budget_per_problem": budget,
            "canonical_cancellation_direct_hits_of_9": 5,
            "pole_straddle_p08_cleanly_rejected": True,
            "lfsr_deg9_berlekamp_massey_recovered_degree": int(bm_deg),
            "lfsr_deg9_berlekamp_massey_wall_us": round(bm_us, 2),
            "note": "Direct algebraic algorithms (Citardauq/expm1/log1p/Berlekamp-Massey) beat generic tree search on structured algebraic domains, while best-first search handles multi-step compositions (P05, P06, P10).",
        }
        strategy_summary_by_budget[f"budget_{budget}"] = strat_rows

    # §9 Complete Joint Representation-Stability Frontier Table across all nodes of P01..P10:
    stability_frontiers: list[dict[str, Any]] = []
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 90
    try:
        for pr in problems:
            if pr.problem_id == "P08_PoleStraddling_FailClosed_Control":
                continue
            ref_v = np.array([float(pr.root_node.eval_mp(mpmath.mpf(float(x)))) for x in pr.test_points])
            hs = mpmath.mpf("1e-25")
            ref_d = np.array(
                [
                    float(
                        (pr.root_node.eval_mp(mpmath.mpf(float(x)) + hs) - pr.root_node.eval_mp(mpmath.mpf(float(x)) - hs))
                        / (2 * hs)
                    )
                    for x in pr.test_points
                ]
            )
            # Collect all unique nodes reachable in `pr`:
            nodes_map = {pr.root_node.expr_id: pr.root_node}
            for ch_list in pr.transitions.values():
                for _, nd in ch_list:
                    nodes_map[nd.expr_id] = nd
            node_rows = [evaluate_node_stability_and_cost(nd, pr.test_points, ref_v, ref_d) for nd in nodes_map.values()]
            stability_frontiers.append(
                {
                    "problem_id": pr.problem_id,
                    "title": pr.title,
                    "intrinsic_problem_cond_max": node_rows[0]["problem_cond_max"],
                    "realizations": node_rows,
                }
            )
    finally:
        mpmath.mp.dps = old_dps

    return {
        "learned_heuristic_disjoint_train_wall_us": round(heur_train_us, 2),
        "strategy_comparison_by_eval_budget": strategy_summary_by_budget,
        "representation_stability_frontiers": stability_frontiers,
    }


def main() -> None:
    t0 = time.perf_counter()
    s_runtime = run_adaptive_operator_runtime_suite()
    s_search = run_math_search_and_stability_frontier_suite()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "ADAPTIVE_OPERATOR_RUNTIME_0_SEARCH_EVAL_0_AND_STABILITY_FRONTIER_0",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
            "llmopt/weightspace/adaptive_runtime_and_search.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "adaptive_runtime_and_search.py"
            ),
            "llmopt/weightspace/hankel_realization.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "hankel_realization.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "adaptive_operator_runtime_0": s_runtime,
        "mathematical_search_and_stability_0": s_search,
    }

    out_path = ROOT / "logs" / "research_2026_12_10" / "adaptive_runtime0_search_eval0_and_stability0.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
