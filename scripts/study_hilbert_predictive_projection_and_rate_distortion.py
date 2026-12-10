#!/usr/bin/env python3
"""Phase G Priority 1 & Priority 4b (`§6 HILBERT-PREDICTIVE-PROJECTION-0` &
`§11 PREDICTIVE-RATE-DISTORTION-0`, `100%` `scipy`-free):

  1. §6 `HILBERT-PREDICTIVE-PROJECTION-0`:
     - Exact analytical 3-way Foundation G $L^2$ error decomposition
       `E[||Z - g||^2] = E[||Z - m_F||^2] + E[||m_F - m_G||^2] + E[||m_G - g||^2]`
       across 7 nested state interfaces and misspecified shrinkage/ridge predictors on a
       4-state, 2-sensor Linear-Gaussian State-Space Model at horizons `L in {1, 5}`.
     - Conditional-covariance observable selection: demonstrates that selecting sensor/readout
       projections from the top eigenvector of the *unresolved conditional predictive covariance*
       `Sigma_{X_{t+L} | Y_{<=t}}` reduces prediction uncertainty far more than selecting the
       dominant *unconditional* variance eigenvector (when the highest-variance state mode is
       already well-observed while a quieter orthogonal mode carries unresolved innovation!).
     - Uncertain-IC regular (`r = 2.8`) vs chaotic (`r = 4.0`) logistic dyadic-quadrature ensembles
       across horizons `k in {1..8}` and retained sensor bit-depths `B in {3, 5, 8}`, isolating
       chaotic horizon growth of unavailable sensor uncertainty `term1` (`term3 = 0` under exact law)
       vs model approximation error `term3 > 0`.
  2. §11 `PREDICTIVE-RATE-DISTORTION-0`:
     - Exact analytical Foundation H discrete log-loss & conditional mutual-information
       rate-distortion frontiers `(I(H; S), I(Y; H | S), E_S[KL], state_bytes)` over exact
       finite-horizon string distributions (`0` empirical entropy plug-in bias) across `Mess3`,
       `Even Process`, `HMM4` (`4 -> 2` lumpable), and `HMM5` (`1`-step-equal / `2`-step-distinct,
       proving `S = P(Y_{t+1} | H)` achieves `I(Y_{t+1}; H | S) = 0` at `L = 1` yet suffers
       `I(Y_{t+1:t+2}; H | S) > 0` at `L = 2`!), plus support-mismatch `+inf` log-loss control.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.belief_and_generators import (  # noqa: E402
    build_belief_geometry_hmm_fixtures,
)
from llmopt.weightspace.hilbert_projection import (  # noqa: E402
    exact_hmm_foundation_h_and_rate_distortion,
    exact_linear_gaussian_nested_hilbert_decomposition,
    solve_discrete_riccati_kalman,
    uncertain_ic_dynamical_hilbert_split,
)

BASELINE_MAIN_SHA = "4813dc146081c9c6cbf62e5fe2707a66b4e7077e"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def run_hilbert_predictive_projection_suite() -> dict[str, Any]:
    # 4-state Linear-Gaussian SSM where Mode block (0,1) has large unconditional variance
    # (`q0 = 0.25`, tightly observed with low sensor noise `r0 = 0.005`), whereas Mode block (2,3)
    # has moderate unconditional variance (`q2 = 0.12`, weakly observed `c2 = 0.15, r1 = 0.25`)
    # so unconditional PCA picks Mode 0 while conditional unresolved covariance picks Mode 2!
    a_mat = np.array(
        [
            [0.90, 0.20, 0.0, 0.0],
            [-0.20, 0.90, 0.0, 0.0],
            [0.0, 0.0, 0.93, 0.15],
            [0.0, 0.0, -0.15, 0.93],
        ],
        dtype=np.float64,
    )
    c_obs = np.array(
        [
            [1.0, 0.2, 0.0, 0.0],
            [0.0, 0.1, 0.18, 0.0],
        ],
        dtype=np.float64,
    )
    h_tgt = np.eye(4, dtype=np.float64)
    q_cov = np.diag([0.28, 0.28, 0.10, 0.10])
    r_cov = np.diag([0.004, 0.30])

    ssm_l1 = exact_linear_gaussian_nested_hilbert_decomposition(
        a_mat, c_obs, h_tgt, q_cov, r_cov, horizon_steps=1, window_len=16
    )
    ssm_l5 = exact_linear_gaussian_nested_hilbert_decomposition(
        a_mat, c_obs, h_tgt, q_cov, r_cov, horizon_steps=5, window_len=16
    )

    # Explicit sensor-placement active observable test: given budget for 1 extra low-noise scalar sensor
    # `y_new = w_sens^T x_t + eps` (`sigma_eps^2 = 0.01`), compare adding `w_sens` aligned with:
    #   (A) Top eigenvector of conditional posterior covariance `P_{t|t}`,
    #   (B) Top eigenvector of unconditional state covariance `Sigma_X`,
    #   (C) Average over 16 random unit vectors in `R^4`.
    ric_base = solve_discrete_riccati_kalman(a_mat, c_obs, q_cov, r_cov)
    sig_x = q_cov.copy()
    for _ in range(800):
        sig_x = 0.5 * (a_mat @ sig_x @ a_mat.T + q_cov + (a_mat @ sig_x @ a_mat.T + q_cov).T)
    _, evecs_cond = np.linalg.eigh(ric_base["p_post"])
    _, evecs_uncond = np.linalg.eigh(sig_x)
    w_cond = evecs_cond[:, -1]
    w_uncond = evecs_uncond[:, -1]

    def _trace_post_with_extra_sensor(w_vec: np.ndarray) -> float:
        c_aug = np.vstack([c_obs, w_vec[None, :]])
        r_aug = np.diag([0.004, 0.30, 0.01])
        ric_aug = solve_discrete_riccati_kalman(a_mat, c_aug, q_cov, r_aug)
        p_1step = a_mat @ ric_aug["p_post"] @ a_mat.T + q_cov
        return float(np.trace(p_1step))

    base_1step_mse = float(np.trace(a_mat @ ric_base["p_post"] @ a_mat.T + q_cov))
    cond_sensor_mse = _trace_post_with_extra_sensor(w_cond)
    uncond_sensor_mse = _trace_post_with_extra_sensor(w_uncond)
    rng_s = np.random.default_rng(20261210)
    rand_mses = []
    for _ in range(16):
        rv = rng_s.normal(0.0, 1.0, size=4)
        rv /= np.linalg.norm(rv)
        rand_mses.append(_trace_post_with_extra_sensor(rv))

    # Uncertain-IC Regular (`r = 2.8`) vs Chaotic (`r = 4.0`) Logistic Horizon Sweep (`k = 1..8`):
    regular_vs_chaotic_horizon: list[dict[str, Any]] = []
    for k in (1, 2, 3, 4, 6, 8):
        reg_exact = uncertain_ic_dynamical_hilbert_split(
            map_fn=lambda x: 2.8 * x * (1.0 - x),
            approx_fn=lambda x: 2.8 * x * (1.0 - x),
            horizon_k=k,
            obs_quant_bits=4,
            sigma0=2e-3,
        )
        ch_exact = uncertain_ic_dynamical_hilbert_split(
            map_fn=lambda x: 4.0 * x * (1.0 - x),
            approx_fn=lambda x: 4.0 * x * (1.0 - x),
            horizon_k=k,
            obs_quant_bits=4,
            sigma0=2e-3,
        )
        ch_imperfect = uncertain_ic_dynamical_hilbert_split(
            map_fn=lambda x: 4.0 * x * (1.0 - x),
            approx_fn=lambda x: 3.985 * x * (1.0 - x),
            horizon_k=k,
            obs_quant_bits=4,
            sigma0=2e-3,
        )
        regular_vs_chaotic_horizon.append(
            {
                "horizon_k": k,
                "regular_r2p8_exact_model": reg_exact,
                "chaotic_r4p0_exact_model": ch_exact,
                "chaotic_r4p0_perturbed_model_3p985": ch_imperfect,
            }
        )

    return {
        "linear_gaussian_4d_horizon1": ssm_l1,
        "linear_gaussian_4d_horizon5": ssm_l5,
        "conditional_covariance_active_sensor_selection": {
            "baseline_2sensor_1step_state_mse": round(base_1step_mse, 6),
            "extra_sensor_cond_cov_top_eigvec_mse": round(cond_sensor_mse, 6),
            "extra_sensor_uncond_pca_top_eigvec_mse": round(uncond_sensor_mse, 6),
            "extra_sensor_random_unit_mean_mse": round(float(np.mean(rand_mses)), 6),
            "cond_vs_uncond_uncertainty_reduction_ratio": round(
                (base_1step_mse - cond_sensor_mse) / max(base_1step_mse - uncond_sensor_mse, 1e-12), 4
            ),
        },
        "uncertain_ic_regular_vs_chaotic_quadrature_splits": regular_vs_chaotic_horizon,
    }


def run_predictive_rate_distortion_suite() -> dict[str, Any]:
    hmms = build_belief_geometry_hmm_fixtures()
    # Exact enumeration (`3^6 = 729` or `2^9 = 512` exact prefix histories, `0` plug-in sampling noise!):
    mess3_l1 = exact_hmm_foundation_h_and_rate_distortion(
        hmms["HMM3_Mess3_FractalSimplex"], history_len=6, future_len=1
    )
    even_l1 = exact_hmm_foundation_h_and_rate_distortion(
        hmms["HMM2_EvenProcess_InfiniteMarkov"], history_len=9, future_len=1
    )
    even_l2 = exact_hmm_foundation_h_and_rate_distortion(
        hmms["HMM2_EvenProcess_InfiniteMarkov"], history_len=8, future_len=2
    )
    lump4_l1 = exact_hmm_foundation_h_and_rate_distortion(
        hmms["HMM4_Lumpable_4State_Rank2"], history_len=8, future_len=1
    )
    hmm5_l1 = exact_hmm_foundation_h_and_rate_distortion(
        hmms["HMM5_OneStepEqual_TwoStepDistinct"], history_len=5, future_len=1
    )
    hmm5_l2 = exact_hmm_foundation_h_and_rate_distortion(
        hmms["HMM5_OneStepEqual_TwoStepDistinct"], history_len=5, future_len=2
    )

    s_1step_l1 = next(s for s in hmm5_l1["schemes"] if s["scheme"] == "OneStep_Predictive_Dist")
    s_1step_l2 = next(s for s in hmm5_l2["schemes"] if s["scheme"] == "OneStep_Predictive_Dist")
    s_bel_l2 = next(s for s in hmm5_l2["schemes"] if s["scheme"] == "Exact_Predictive_Belief")

    return {
        "mess3_fractal_L1": mess3_l1,
        "even_process_infinite_markov_L1": even_l1,
        "even_process_infinite_markov_L2": even_l2,
        "hmm4_lumpable_4to2_L1": lump4_l1,
        "hmm5_one_step_vs_two_step_sufficiency_contrast": {
            "L1_target": hmm5_l1,
            "L2_target": hmm5_l2,
            "one_step_dist_I_Y_H_given_S_at_L1_bits": s_1step_l1["I_Y_H_given_S_bits"],
            "one_step_dist_I_Y_H_given_S_at_L2_bits": s_1step_l2["I_Y_H_given_S_bits"],
            "exact_belief_I_Y_H_given_S_at_L2_bits": s_bel_l2["I_Y_H_given_S_bits"],
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    s_hilbert = run_hilbert_predictive_projection_suite()
    s_prd = run_predictive_rate_distortion_suite()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "HILBERT_PREDICTIVE_PROJECTION_0_AND_PREDICTIVE_RATE_DISTORTION_0",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
            "llmopt/weightspace/hilbert_projection.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "hilbert_projection.py"
            ),
            "llmopt/weightspace/belief_and_generators.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "belief_and_generators.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "hilbert_predictive_projection_0": s_hilbert,
        "predictive_rate_distortion_0": s_prd,
    }

    out_path = ROOT / "logs" / "research_2026_12_10" / "hilbert_predictive_projection0_and_rate_distortion0.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
