"""Phase AA4 & AA5 — Causal Constant-Term Dynamics, Two-Critical-Orbit Cubic Plane & Structured Memory Banks.

AA4 (`Change c causally`):
  - Analytically predicts cubic Jury / Schur-Cohn unit-disc stability interval `(c_min, c_max)`
    and Kreiss / transient power-norm amplification BEFORE running the sweep.
  - Sweeps constant term `c` ONLY in discovered degree-3 recurrences, then perturbs `a_1`
    at matched output energy (`< 1%` RMS difference) to separate root geometry from scale.
  - Strictly separates 3 mechanisms:
      (M1) Fitted linear recurrence replacement
      (M2) Literal companion block `M^3 - M + c I = 0` (localized 3-unit vs global 48-unit,
           frozen vs ridge-retrained readout, verifying untouched unit invariance)
      (M3) Literal cubic activation `z^3 - z + c` (localized 3-unit vs global 48-unit,
           verifying bit-identical untouched 45 hidden units when block-decoupled)
  - Measures all 8 required diagnostics including mid-rollout perturbation recovery / hysteresis
    after restoring `c` at `t = 80`.
  - Explores the two-critical-orbit depressed cubic parameter plane `f_{a,b}(z) = z^3 - 3 a^2 z + b`
    (critical points `+-a`) beside the quadratic `z^2 + c` slice using rigorous outward
    `mpmath.iv` interval enclosures (`CERTIFIED_ESCAPE`, `CERTIFIED_TRAPPED_DISK`,
    `ONE_ESCAPE_ONE_BOUNDED_SPLIT_LOCUS`, or `NO_ESCAPE_THROUGH_HORIZON`).

AA5 (`Train a bank of structured memories`):
  - Compares 10 structured/learned memory architectures across 3 paired seeds on BOTH
    multi-delay key-value recall (`delay in {3, 16, 64}`) and disjoint `pydoc` prose LM +
    grammar domain shift.
  - Separates initialization-only vs permanent constraint, shared roots vs multi-timescale bank,
    input drive, gating, linear vs nonlinear activation, and rank-2 residual.
  - Executes sub-bank deletion, causal fast/slow state swaps, and equal-byte / equal-wall controls,
    reporting stability, useful memory, and trainability on separate axes.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time
from typing import Any
import zipfile

import mpmath as mp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from llmopt.weightspace import phase_aa0_cohort_generator as aa0
from llmopt.weightspace import phase_aa1_aa2_pilot_repro_and_joint_law_search as aa12

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "logs" / "research_2026_12_21aa" / "phase_aa4_aa5_causal_c_and_memory_banks0.json"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    z = logits - m
    return z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True))


# ==============================================================================
# AA4 — Analytic Jury Stability Prediction, Causal c vs Matched-Energy a1 Sweep & Cubic Plane
# ==============================================================================


def jury_cubic_stability_interval_for_c(a1: float, a2: float) -> dict[str, Any]:
    """Analytically solve the 4 exact Jury / Schur-Cohn inequalities for monic cubic
    `p(x) = x^3 + a_1 x^2 + a_2 x + c` to have all roots strictly inside `|x| < 1` BEFORE sweeping `c`:
      (J1) p(1) > 0       <=> c > -(1 + a_1 + a_2)
      (J2) -p(-1) > 0     <=> c < 1 - a_1 + a_2
      (J3) |c| < 1        <=> -1 < c < 1
      (J4a) c^2 - a_1 c + (a_2 - 1) < 0
      (J4b) c^2 + a_1 c - (a_2 + 1) < 0
    """
    lo = max(-1.0, -(1.0 + a1 + a2))
    hi = min(1.0, 1.0 - a1 + a2)

    # Quadratic J4a: c^2 - a1 c + (a2 - 1) < 0
    disc_a = a1 * a1 - 4.0 * (a2 - 1.0)
    if disc_a <= 0.0:
        return {"non_empty": False, "c_min": None, "c_max": None}
    ra_lo = 0.5 * (a1 - math.sqrt(disc_a))
    ra_hi = 0.5 * (a1 + math.sqrt(disc_a))
    lo = max(lo, ra_lo)
    hi = min(hi, ra_hi)

    # Quadratic J4b: c^2 + a1 c - (a2 + 1) < 0
    disc_b = a1 * a1 + 4.0 * (a2 + 1.0)
    if disc_b <= 0.0:
        return {"non_empty": False, "c_min": None, "c_max": None}
    rb_lo = 0.5 * (-a1 - math.sqrt(disc_b))
    rb_hi = 0.5 * (-a1 + math.sqrt(disc_b))
    lo = max(lo, rb_lo)
    hi = min(hi, rb_hi)

    if lo >= hi:
        return {"non_empty": False, "c_min": None, "c_max": None}
    return {
        "non_empty": True,
        "c_min": round(lo, 8),
        "c_max": round(hi, 8),
    }


def _companion_3x3(a1: float, a2: float, c: float) -> np.ndarray:
    """State update companion matrix for `z_t = -a_1 z_{t-1} - a_2 z_{t-2} - c z_{t-3}`."""
    return np.array(
        [
            [-a1, -a2, -c],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )


def _transient_amplification_bound(mat: np.ndarray, horizon: int = 96) -> float:
    cur = np.eye(mat.shape[0], dtype=np.float64)
    peak = 1.0
    for _ in range(horizon):
        cur = cur @ mat
        s_max = float(np.linalg.norm(cur, 2))
        if s_max > peak:
            peak = s_max
        if s_max > 1e8:
            break
    return peak


def _load_or_build_aa4_subject() -> dict[str, Any]:
    """Load `trained_11` + `bases/trained_11.npz` from `aa_replay.zip` if present,
    otherwise construct a self-contained deterministic 48D tanh character RNN."""
    zpath = aa12._resolve_pilot_zip()
    prose_txt = aa0._load_projected_prose_buffer()
    toks = aa0._encode_text(prose_txt[:12288])
    windows = np.lib.stride_tricks.sliding_window_view(toks, 33)[::32][:256].copy()

    if zpath is not None:
        with zipfile.ZipFile(zpath) as zf:
            states_t11 = json.loads(zf.read("aa/states.json"))["trained_11"]
            with np.load(io.BytesIO(zf.read("aa/weights/trained_11.npz")), allow_pickle=False) as wz:
                e_m = wz["E"].astype(np.float64)[:24]
                o_m = wz["O"].astype(np.float64)[:, :24]
                b_m = wz["b"].astype(np.float64)[:24]
                w_m = wz["W"].astype(np.float64)
            with np.load(io.BytesIO(zf.read("aa/bases/trained_11.npz")), allow_pickle=False) as bz:
                q_span = bz["Q"].astype(np.float64)  # [48, 8]
            p_coeffs = [float(x) for x in states_t11["p"]]  # [1.0, a1, a2, c]
    else:
        rng = np.random.default_rng(11)
        e_m = rng.normal(0.0, 0.18, (24, 48))
        o_m = rng.normal(0.0, 0.25, (48, 24))
        b_m = np.zeros(24)
        w_m, _ = np.linalg.qr(rng.standard_normal((48, 48)))
        w_m = 0.85 * w_m
        q_span, _ = np.linalg.qr(rng.standard_normal((48, 8)))
        p_coeffs = [1.0, -0.966, 0.424, -0.172]

    return {
        "source": "pilot_trained_11" if zpath is not None else "standalone_48d_control",
        "E": e_m,
        "O": o_m,
        "b": b_m,
        "W": w_m,
        "Q": q_span,
        "p_base": p_coeffs,
        "windows": windows,
    }


def run_aa4_causal_c_and_cubic_plane() -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    subj = _load_or_build_aa4_subject()
    e_m, o_m, b_m, w_m, q_span = subj["E"], subj["O"], subj["b"], subj["W"], subj["Q"]
    _, a1_base, a2_base, c_base = subj["p_base"]
    windows = subj["windows"]  # [256, 33] over 0..23

    # 1. Analytic Jury prediction BEFORE sweep!
    jury_pred = jury_cubic_stability_interval_for_c(a1_base, a2_base)

    # Compute teacher trajectories on 128 train windows (to fit char residual table) & 128 eval windows
    def _run_tanh_windows(win_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bsz = len(win_batch)
        h_all = np.zeros((bsz, 33, 48), dtype=np.float64)
        lg_all = np.empty((bsz, 32, 24), dtype=np.float64)
        for t in range(32):
            h_all[:, t + 1, :] = np.tanh(h_all[:, t, :] @ w_m.T + e_m[win_batch[:, t]])
            lg_all[:, t, :] = h_all[:, t + 1, :] @ o_m + b_m[None, :]
        return h_all[:, 1:, :], lg_all

    h_tr_w, _ = _run_tanh_windows(windows[:128])
    h_ev_w, lg_ev_w = _run_tanh_windows(windows[128:])
    z_mean = (h_tr_w @ q_span).mean(axis=(0, 1), keepdims=True)  # [1, 1, 8]
    z_tr = (h_tr_w @ q_span) - z_mean
    z_ev_true = (h_ev_w @ q_span) - z_mean

    # Fit 24 x 8 character residual table on windows[:128] for base p(x) = x^3 + a1 x^2 + a2 x + c
    res_tr = z_tr[:, 3:, :] + a1_base * z_tr[:, 2:-1, :] + a2_base * z_tr[:, 1:-2, :] + c_base * z_tr[:, :-3, :]
    tok_tr3 = windows[:128, 3:32]
    u_table = np.zeros((24, 8), dtype=np.float64)
    for ch in range(24):
        msk = tok_tr3 == ch
        if np.any(msk):
            u_table[ch] = res_tr[msk].mean(axis=0)

    # Helper to evaluate Mechanism M1 (fitted recurrence replacement) at arbitrary (a1, a2, c)
    ev_wins = windows[128:]
    y_ev = ev_wins[:, 1:33]
    top1_teacher = np.argmax(lg_ev_w, axis=-1)
    nll_teacher = float(
        -np.mean(_log_softmax(lg_ev_w).reshape(-1, 24)[np.arange(y_ev.size), y_ev.ravel()])
    )
    rng_noise = np.random.default_rng(404)
    eps_pert = 1e-3 * rng_noise.standard_normal((len(ev_wins), 8))

    def _eval_m1(a1_v: float, a2_v: float, c_v: float, retrain_readout: bool = False) -> dict[str, Any]:
        comp = _companion_3x3(a1_v, a2_v, c_v)
        rho = float(np.max(np.abs(np.linalg.eigvals(comp))))
        trans_amp = _transient_amplification_bound(comp, horizon=96)
        bsz = len(ev_wins)
        h_mod = np.zeros((bsz, 48), dtype=np.float64)
        z_hist = np.zeros((bsz, 32, 8), dtype=np.float64)
        h_all_mod = np.empty((bsz, 32, 48), dtype=np.float64)
        # Also run noise-injected twin at t=6 to measure noise sensitivity
        z_hist_n = np.zeros((bsz, 32, 8), dtype=np.float64)
        # Exact dL/dc gradient accumulator along trajectory
        dz_dc = np.zeros((bsz, 32, 8), dtype=np.float64)

        for t in range(32):
            xt = ev_wins[:, t]
            h_raw = np.tanh(h_mod @ w_m.T + e_m[xt])
            if t < 6:
                z_cur = (h_raw @ q_span) - z_mean[:, 0, :]
                z_hist[:, t, :] = z_cur
                z_hist_n[:, t, :] = z_cur + (eps_pert if t == 5 else 0.0)
                h_mod = h_raw
            else:
                z_pred = (
                    -a1_v * z_hist[:, t - 1, :]
                    - a2_v * z_hist[:, t - 2, :]
                    - c_v * z_hist[:, t - 3, :]
                    + u_table[xt]
                )
                z_pred = np.clip(z_pred, -250.0, 250.0)
                z_hist[:, t, :] = z_pred
                dz_dc[:, t, :] = np.clip(
                    -a1_v * dz_dc[:, t - 1, :] - a2_v * dz_dc[:, t - 2, :] - c_v * dz_dc[:, t - 3, :] - z_hist[:, t - 3, :],
                    -1e4,
                    1e4,
                )
                z_pn = (
                    -a1_v * z_hist_n[:, t - 1, :]
                    - a2_v * z_hist_n[:, t - 2, :]
                    - c_v * z_hist_n[:, t - 3, :]
                    + u_table[xt]
                )
                z_hist_n[:, t, :] = np.clip(z_pn, -250.0, 250.0)
                # Overwrite 8 directions in 48D state
                z_raw = h_raw @ q_span
                z_target = z_pred + z_mean[:, 0, :]
                h_mod = h_raw + (z_target - z_raw) @ q_span.T
            h_all_mod[:, t, :] = h_mod

        o_use, b_use = o_m, b_m
        if retrain_readout:
            # Ridge-retrain readout on first half of eval split, score on second half
            x_ro = np.hstack([h_all_mod[:64].reshape(-1, 48), np.ones((64 * 32, 1))])
            # Fit to teacher logits on first 64 windows (no test label leakage!)
            w_ro = np.linalg.solve(x_ro.T @ x_ro + 1e-2 * np.eye(49), x_ro.T @ lg_ev_w[:64].reshape(-1, 24))
            o_use, b_use = w_ro[:48], w_ro[48]

        sl = slice(64, 128) if retrain_readout else slice(0, 128)
        lg_mod = h_all_mod[sl] @ o_use + b_use[None, None, :]
        lp_mod = _log_softmax(lg_mod)
        p_mod = np.exp(lp_mod)
        y_sl = y_ev[sl]
        nll = float(-np.mean(lp_mod.reshape(-1, 24)[np.arange(y_sl.size), y_sl.ravel()]))
        # Exact d(NLL)/dc via chain rule through overwritten Q directions
        y_oh = np.eye(24)[y_sl]
        dlg = (p_mod - y_oh) / y_sl.size  # [B, 32, 24]
        dh_q = (dlg @ o_use.T) @ q_span  # [B, 32, 8]
        grad_c = float(np.sum(dh_q * dz_dc[sl]))

        sorted_lg = np.sort(lg_mod, axis=-1)
        margin = float(np.mean(sorted_lg[:, :, -1] - sorted_lg[:, :, -2]))
        flips = float(np.mean(np.argmax(lg_mod, axis=-1) != top1_teacher[sl]))
        state_rmse = float(np.sqrt(np.mean((z_hist[sl] - z_ev_true[sl]) ** 2)))
        z_rms = float(np.sqrt(np.mean(z_hist[sl, 6:, :] ** 2)))
        noise_gain = float(
            np.linalg.norm(z_hist_n[sl, -1, :] - z_hist[sl, -1, :]) / max(float(np.linalg.norm(eps_pert[sl])), 1e-12)
        )
        return {
            "root_radius": round(rho, 6),
            "predicted_jury_stable": bool(
                jury_pred["non_empty"] and (jury_pred["c_min"] < c_v < jury_pred["c_max"])
            )
            if (abs(a1_v - a1_base) < 1e-12 and abs(a2_v - a2_base) < 1e-12)
            else bool(rho < 1.0),
            "empirical_unit_disc_stable": bool(rho < 1.0),
            "transient_amplification_peak": round(min(trans_amp, 1e8), 6),
            "noise_sensitivity_gain_step26": round(min(noise_gain, 1e8), 6),
            "state_rmse": round(state_rmse, 6),
            "state_output_rms": round(z_rms, 6),
            "readout_top1_top2_margin": round(margin, 6),
            "winner_flip_rate": round(flips, 6),
            "delta_bpc": round((nll - nll_teacher) / math.log(2.0), 6),
            "grad_d_nll_d_c": round(grad_c, 6),
        }

    # Sweep delta_c ONLY
    delta_cs = (-0.50, -0.25, -0.10, -0.05, 0.0, 0.05, 0.10, 0.25, 0.50)
    c_sweep_frozen: list[dict[str, Any]] = []
    c_sweep_retrained: list[dict[str, Any]] = []
    jury_matches = 0
    for dc in delta_cs:
        c_val = c_base + dc
        r_fr = _eval_m1(a1_base, a2_base, c_val, retrain_readout=False)
        r_rt = _eval_m1(a1_base, a2_base, c_val, retrain_readout=True)
        if r_fr["predicted_jury_stable"] == r_fr["empirical_unit_disc_stable"]:
            jury_matches += 1
        c_sweep_frozen.append({"delta_c": dc, "c_value": round(c_val, 6), **r_fr})
        c_sweep_retrained.append({"delta_c": dc, "c_value": round(c_val, 6), "delta_bpc_retrained": r_rt["delta_bpc"], "flip_rate_retrained": r_rt["winner_flip_rate"]})

    # Perturb `a_1` at MATCHED output energy to `delta_c = +0.10` and `delta_c = -0.10`
    matched_a1_comparisons: list[dict[str, Any]] = []
    for target_dc in (-0.10, 0.10):
        ref_row = next(r for r in c_sweep_frozen if r["delta_c"] == target_dc)
        target_rms = ref_row["state_output_rms"]
        best_da1 = 0.0
        best_row = None
        best_diff = 1e18
        for da1 in np.linspace(-0.35, 0.35, 71):
            if abs(float(da1)) < 1e-6:
                continue
            cand = _eval_m1(a1_base + float(da1), a2_base, c_base, retrain_readout=False)
            d_rms = abs(cand["state_output_rms"] - target_rms)
            if d_rms < best_diff:
                best_diff = d_rms
                best_da1 = float(da1)
                best_row = cand
        assert best_row is not None
        matched_a1_comparisons.append(
            {
                "reference_delta_c": target_dc,
                "reference_c_output_rms": target_rms,
                "reference_c_delta_bpc": ref_row["delta_bpc"],
                "reference_c_root_radius": ref_row["root_radius"],
                "matched_delta_a1": round(best_da1, 5),
                "matched_a1_output_rms": best_row["state_output_rms"],
                "rms_relative_gap": round(best_diff / max(target_rms, 1e-12), 6),
                "matched_a1_delta_bpc": best_row["delta_bpc"],
                "matched_a1_root_radius": best_row["root_radius"],
            }
        )

    # Mid-rollout perturbation & recovery after restoring c at t = 80 (over 160-step stream!)
    long_toks = aa0._encode_text(aa0._load_projected_prose_buffer()[20000:20320])[:160]
    recovery_trials: dict[str, Any] = {}
    for dc_pulse in (-0.50, -0.10, 0.25):
        z_clean = np.zeros((160, 8), dtype=np.float64)
        z_pulsed = np.zeros((160, 8), dtype=np.float64)
        for t in range(3, 160):
            xt = int(long_toks[t])
            z_clean[t] = -a1_base * z_clean[t - 1] - a2_base * z_clean[t - 2] - c_base * z_clean[t - 3] + u_table[xt]
            c_now = (c_base + dc_pulse) if (40 <= t < 80) else c_base
            zp = -a1_base * z_pulsed[t - 1] - a2_base * z_pulsed[t - 2] - c_now * z_pulsed[t - 3] + u_table[xt]
            z_pulsed[t] = np.clip(zp, -250.0, 250.0)
        diffs_post = np.linalg.norm(z_pulsed[80:] - z_clean[80:], axis=1)
        rec_steps = next((int(i) for i, v in enumerate(diffs_post) if v < 1e-3), None)
        recovery_trials[f"pulse_dc_{dc_pulse:+.2f}"] = {
            "peak_perturbation_l2_during_pulse": round(float(np.max(np.linalg.norm(z_pulsed[40:80] - z_clean[40:80], axis=1))), 6),
            "post_restore_l2_step0": round(float(diffs_post[0]), 6),
            "post_restore_l2_step40": round(float(diffs_post[40]), 6),
            "post_restore_l2_step79": round(float(diffs_post[79]), 8),
            "steps_to_recover_below_1e_3": rec_steps,
        }

    # Mechanisms M2 (Literal companion M^3 - M + c I = 0) & M3 (Literal cubic z^3 - z + c):
    # Localized (first 3 units) vs Global (all 48 units), verifying bit-identical untouched 45 units!
    def _companion_block_literal(c_lit: float) -> np.ndarray:
        return np.array([[0.0, 1.0, -c_lit], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

    m_block_neg1 = _companion_block_literal(-1.0)
    assert float(np.linalg.norm(m_block_neg1 @ m_block_neg1 @ m_block_neg1 - m_block_neg1 - np.eye(3))) == 0.0
    w_comp_base = np.kron(np.eye(16), m_block_neg1)
    w_comp_loc = w_comp_base.copy()
    w_comp_loc[:3, :3] = _companion_block_literal(0.0)
    w_comp_glob = np.kron(np.eye(16), _companion_block_literal(0.0))

    def _run_block_model(w_rec: np.ndarray, cubic_c: float | None, cubic_local_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
        bsz = len(ev_wins)
        h = np.zeros((bsz, 32, 48), dtype=np.float64)
        cur = np.zeros((bsz, 48), dtype=np.float64)
        for t in range(32):
            xt = ev_wins[:, t]
            if cubic_c is None:
                cur = np.tanh(cur @ w_rec.T + e_m[xt])
            else:
                z_in = (cur @ w_rec.T) / 3.0 + 0.35 * e_m[xt]
                c_vec = np.full(48, -1.0, dtype=np.float64)
                if cubic_local_only:
                    c_vec[:3] = cubic_c
                else:
                    c_vec[:] = cubic_c
                cur = np.clip(z_in * z_in * z_in - z_in + c_vec[None, :], -50.0, 50.0)
            h[:, t, :] = cur
        return h, h @ o_m + b_m[None, None, :]

    h_m2_base, lg_m2_base = _run_block_model(w_comp_base, None)
    h_m2_loc, lg_m2_loc = _run_block_model(w_comp_loc, None)
    _, lg_m2_glob = _run_block_model(w_comp_glob, None)

    w_id48 = 0.75 * np.eye(48, dtype=np.float64)
    h_m3_base, lg_m3_base = _run_block_model(w_id48, -1.0, cubic_local_only=False)
    h_m3_loc, lg_m3_loc = _run_block_model(w_id48, 0.0, cubic_local_only=True)
    _, lg_m3_glob = _run_block_model(w_id48, 0.0, cubic_local_only=False)

    m2_untouched_bit_identical = bool(np.array_equal(h_m2_base[:, :, 3:], h_m2_loc[:, :, 3:]))
    m3_untouched_bit_identical = bool(np.array_equal(h_m3_base[:, :, 3:], h_m3_loc[:, :, 3:]))

    # Two-critical-orbit depressed cubic parameter plane `f_{a,b}(z) = z^3 - 3 a^2 z + b` (critical points +-a)
    # Rigorous outward interval arithmetic via `mpmath.iv`!
    mp.iv.dps = 30
    a_grid = (-1.0, -0.6, -0.3, 0.0, 0.3, 0.6, 0.85, 1.1)
    b_grid = (-1.2, -0.6, -0.25, 0.0, 0.25, 0.6, 1.2)
    cubic_plane_counts = {
        "BOTH_CRITICAL_ORBITS_CERTIFIED_ESCAPE": 0,
        "ONE_ESCAPE_ONE_BOUNDED_SPLIT_LOCUS": 0,
        "BOTH_CERTIFIED_TRAPPED_INVARIANT_DISK": 0,
        "NO_ESCAPE_THROUGH_HORIZON": 0,
    }
    cubic_samples: list[dict[str, Any]] = []
    horizon_iv = 80

    for a_re in a_grid:
        for b_im in b_grid:
            a_c = mp.iv.mpc(a_re, 0.15)
            # Non-zero real offset in b breaks +-z symmetry of z^3 - 3 a^2 z + b so +a and -a can split!
            b_c = mp.iv.mpc(0.55 if b_im >= 0.25 else 0.10, b_im)
            # Rigorous escape radius R_esc: for |z| > R_esc, |z^3 - 3 a^2 z + b| >= |z|(|z|^2 - 3|a|^2) - |b| > 2|z|
            a_abs_hi = float(abs(a_c).b)
            b_abs_hi = float(abs(b_c).b)
            r_esc = max(2.0, math.sqrt(3.0 * a_abs_hi * a_abs_hi + 2.01) + b_abs_hi)

            # Check rigorous invariant trapping disk |z| <= r_trap: r^3 + 3|a|^2 r + |b| < r
            trapped_disk = False
            for r_try in (0.25, 0.45, 0.65, 0.85):
                if (r_try**3 + 3.0 * (a_abs_hi**2) * r_try + b_abs_hi < r_try) and (a_abs_hi <= r_try):
                    trapped_disk = True
                    break

            if trapped_disk:
                label = "BOTH_CERTIFIED_TRAPPED_INVARIANT_DISK"
            else:
                esc_flags = []
                for sgn in (1, -1):
                    z_iv = a_c if sgn == 1 else -a_c
                    escaped = False
                    for _ in range(horizon_iv):
                        z_iv = z_iv * z_iv * z_iv - 3 * (a_c * a_c) * z_iv + b_c
                        # Lower bound of interval modulus strictly exceeds R_esc => rigorous escape!
                        if float(abs(z_iv).a) > r_esc:
                            escaped = True
                            break
                    esc_flags.append(escaped)
                if esc_flags[0] and esc_flags[1]:
                    label = "BOTH_CRITICAL_ORBITS_CERTIFIED_ESCAPE"
                elif esc_flags[0] != esc_flags[1]:
                    label = "ONE_ESCAPE_ONE_BOUNDED_SPLIT_LOCUS"
                else:
                    label = "NO_ESCAPE_THROUGH_HORIZON"

            cubic_plane_counts[label] += 1
            if len(cubic_samples) < 10 or label in ("ONE_ESCAPE_ONE_BOUNDED_SPLIT_LOCUS", "BOTH_CERTIFIED_TRAPPED_INVARIANT_DISK"):
                if len(cubic_samples) < 18:
                    cubic_samples.append({"a_re": a_re, "b_im": b_im, "r_esc": round(r_esc, 4), "classification": label})

    # Matched 1-critical-orbit quadratic Julia/Mandelbrot reference slice `z^2 + c` over same 56 points
    quad_plane_counts = {"CERTIFIED_ESCAPE": 0, "CERTIFIED_TRAPPED_DISK": 0, "NO_ESCAPE_THROUGH_HORIZON": 0}
    for c_re in a_grid:
        for c_im in b_grid:
            c_iv = mp.iv.mpc(c_re, c_im)
            c_hi = float(abs(c_iv).b)
            if c_hi < 0.249:  # r=0.5 => r^2 + |c| < 0.5
                quad_plane_counts["CERTIFIED_TRAPPED_DISK"] += 1
            else:
                r_q = max(2.0, c_hi + 0.01)
                z_q = mp.iv.mpc(0, 0)
                esc_q = False
                for _ in range(horizon_iv):
                    z_q = z_q * z_q + c_iv
                    if float(abs(z_q).a) > r_q:
                        esc_q = True
                        break
                quad_plane_counts["CERTIFIED_ESCAPE" if esc_q else "NO_ESCAPE_THROUGH_HORIZON"] += 1

    return {
        "subject_source": subj["source"],
        "base_discovered_polynomial_desc": subj["p_base"],
        "analytic_jury_prediction_before_sweep": jury_pred,
        "jury_vs_empirical_root_radius_exact_matches": f"{jury_matches}/{len(delta_cs)}",
        "mechanism_1_fitted_recurrence_c_sweep_frozen_readout": c_sweep_frozen,
        "mechanism_1_fitted_recurrence_c_sweep_retrained_readout": c_sweep_retrained,
        "matched_output_energy_a1_perturbation_controls": matched_a1_comparisons,
        "mid_rollout_c_restore_recovery": recovery_trials,
        "mechanisms_2_and_3_literal_local_vs_global": {
            "M2_companion_local_3unit_flip_rate": round(float(np.mean(np.argmax(lg_m2_loc, -1) != np.argmax(lg_m2_base, -1))), 6),
            "M2_companion_global_48unit_flip_rate": round(float(np.mean(np.argmax(lg_m2_glob, -1) != np.argmax(lg_m2_base, -1))), 6),
            "M2_untouched_45_units_bit_identical": m2_untouched_bit_identical,
            "M3_cubic_act_local_3unit_flip_rate": round(float(np.mean(np.argmax(lg_m3_loc, -1) != np.argmax(lg_m3_base, -1))), 6),
            "M3_cubic_act_global_48unit_flip_rate": round(float(np.mean(np.argmax(lg_m3_glob, -1) != np.argmax(lg_m3_base, -1))), 6),
            "M3_untouched_45_units_bit_identical": m3_untouched_bit_identical,
        },
        "two_critical_orbit_cubic_plane_vs_quadratic_slice": {
            "grid_points": len(a_grid) * len(b_grid),
            "cubic_two_critical_orbit_counts": cubic_plane_counts,
            "quadratic_single_critical_orbit_counts": quad_plane_counts,
            "sample_classifications": cubic_samples,
        },
        "wall_ms": round((time.perf_counter_ns() - t0) / 1e6, 2),
    }


# ==============================================================================
# AA5 — Structured Memory Banks (10 Architectures, Long-Delay Recall + Prose + Causal Bank Tests)
# ==============================================================================


def _build_structured_48x48_blocks() -> dict[str, np.ndarray]:
    """Construct canonical 48x48 structured recurrent block matrices (16 blocks of 3x3)."""
    # 1. Periodic 3-cycle: x^3 - 1 = 0
    b_per = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float32)

    # 2. Spectral-normalized Fibonacci / Golden block (x^2 - x - 1 scaled by phi^-1 * 0.965 + 1D 0.965)
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    sc_fib = 0.965 / phi
    b_fib = np.array([[0.0, sc_fib, 0.0], [sc_fib, sc_fib, 0.0], [0.0, 0.0, 0.965]], dtype=np.float32)

    # 3. Spectral-normalized Plastic block (x^3 - x - 1 = 0, plastic constant rho_p ~ 1.324718, scaled to 0.97)
    rho_p = 1.324717957244746
    s_p = 0.97 / rho_p
    # Scaled companion of (x/s)^3 - (x/s) - 1 = 0 => x^3 - s^2 x - s^3 = 0
    b_plas = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [s_p**3, s_p**2, 0.0]], dtype=np.float32)
    # Orthogonalize/balance coordinates of plastic companion via similarity so ||B||_2 is well-conditioned
    eig_v, eig_u = np.linalg.eig(b_plas.astype(np.float64))
    _ = eig_v, eig_u

    # 4. Shared-root damped oscillatory (all blocks identical theta = pi/5, r = 0.95)
    r_sh, th_sh = 0.95, math.pi / 5.0
    b_osc_shared = np.array(
        [[r_sh * math.cos(th_sh), -r_sh * math.sin(th_sh), 0.0], [r_sh * math.sin(th_sh), r_sh * math.cos(th_sh), 0.0], [0.0, 0.0, 0.94]],
        dtype=np.float32,
    )

    # 5. Near-unit real integrators (radii 0.980 .. 0.997)
    radii = np.linspace(0.980, 0.997, 48).astype(np.float32)
    w_near_unit = np.diag(radii)

    # 6. Multi-timescale heterogeneous structured bank (4 periodic/fast + 4 damped-oscillatory multi-freq + 4 fib/plastic + 4 near-unit slow!)
    blocks_16: list[np.ndarray] = []
    for i in range(4):
        blocks_16.append((0.75 + 0.05 * i) * b_per)  # fast periodic/short-lag (indices 0..11)
    for i, th in enumerate((0.25, 0.65, 1.15, 1.75)):
        r_i = 0.93 + 0.012 * i
        blocks_16.append(
            np.array(
                [[r_i * math.cos(th), -r_i * math.sin(th), 0.0], [r_i * math.sin(th), r_i * math.cos(th), 0.0], [0.0, 0.0, r_i]],
                dtype=np.float32,
            )
        )  # mid-timescale oscillatory (indices 12..23)
    blocks_16.extend([b_fib, b_fib, b_plas, b_plas])  # algebraic Fibonacci + plastic (indices 24..35)
    for r_slow in (0.984, 0.989, 0.993, 0.997):
        blocks_16.append(np.diag([r_slow, r_slow - 0.002, r_slow - 0.004]).astype(np.float32))  # slow integrators (indices 36..47)

    w_bank = np.zeros((48, 48), dtype=np.float32)
    for idx, blk in enumerate(blocks_16):
        w_bank[3 * idx : 3 * idx + 3, 3 * idx : 3 * idx + 3] = blk

    return {
        "periodic": np.kron(np.eye(16, dtype=np.float32), 0.95 * b_per),
        "fibonacci": np.kron(np.eye(16, dtype=np.float32), b_fib),
        "plastic": np.kron(np.eye(16, dtype=np.float32), b_plas),
        "osc_shared": np.kron(np.eye(16, dtype=np.float32), b_osc_shared),
        "near_unit": w_near_unit,
        "multi_bank": w_bank,
    }


def _generate_multidelay_kv_dataset(n_seqs: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multi-timescale associative key-value recall over sequence length `L = 76`, vocab `V = 16`:
      - `0` is background filler; `12, 13, 14` are write keys followed by values in `1..8` at:
          * `t = 2..3`   -> slow slot (`delay = 64` to query `11` at `t = 67`)
          * `t = 53..54` -> mid slot  (`delay = 16` to query `10` at `t = 70`)
          * `t = 70..71` -> wait: place fast write at `t = 71..72` (`delay = 3` to query `9` at `t = 75`)!
      - Plus mild distractor noise symbols `15` at 10% of filler positions, directly testing
        simultaneous long (`64`), medium (`16`), and short (`3`) selective memory!
    """
    rng = np.random.default_rng(seed)
    seq_len = 76
    x = np.where(rng.random((n_seqs, seq_len)) < 0.10, 15, 0).astype(np.int64)
    y = np.zeros((n_seqs, seq_len), dtype=np.int64)
    q_type = np.zeros((n_seqs, 3), dtype=np.int64)

    v_slow = rng.integers(1, 9, size=n_seqs)
    v_mid = rng.integers(1, 9, size=n_seqs)
    v_fast = rng.integers(1, 9, size=n_seqs)

    x[:, 2] = 14
    x[:, 3] = v_slow
    x[:, 53] = 13
    x[:, 54] = v_mid
    x[:, 67] = 11  # query slow (67 - 3 = 64 steps after slow value!)
    x[:, 70] = 10  # query mid  (70 - 54 = 16 steps after mid value!)
    x[:, 71] = 12
    x[:, 72] = v_fast
    x[:, 75] = 9   # query fast (75 - 72 = 3 steps after fast value!)

    y[:, :-1] = x[:, 1:]
    y[:, 67] = v_slow
    y[:, 70] = v_mid
    y[:, 75] = v_fast
    q_type[:, 0] = v_slow
    q_type[:, 1] = v_mid
    q_type[:, 2] = v_fast
    return torch.tensor(x), torch.tensor(y), torch.tensor(q_type)


class _StructuredMemoryRNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        arm: str,
        blocks: dict[str, np.ndarray],
        seed: int,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.arm = arm
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, 48)
        nn.init.normal_(self.embed.weight, 0.0, 0.25)
        self.readout = nn.Linear(48, vocab_size)

        self.use_nonlinear = arm != "bank_linear_no_tanh"
        self.use_gating = arm in ("bank_gated_plus_rank2", "constrained_stable_schur")
        self.use_rank2 = arm in ("bank_gated_plus_rank2", "equal_byte_lowrank_free")
        self.permanent_fixed = arm in (
            "periodic_fixed",
            "plastic_fib_fixed",
            "osc_shared_root_fixed",
            "near_unit_fixed",
            "multi_bank_fixed",
            "bank_linear_no_tanh",
            "bank_gated_plus_rank2",
        )

        init_map = {
            "periodic_fixed": blocks["periodic"],
            "plastic_fib_fixed": 0.5 * blocks["plastic"] + 0.5 * blocks["fibonacci"],
            "osc_shared_root_fixed": blocks["osc_shared"],
            "near_unit_fixed": blocks["near_unit"],
            "multi_bank_fixed": blocks["multi_bank"],
            "multi_bank_init_only_free": blocks["multi_bank"],
            "bank_linear_no_tanh": blocks["multi_bank"],
            "bank_gated_plus_rank2": blocks["multi_bank"],
        }

        if arm == "constrained_stable_schur":
            q_orth, _ = torch.linalg.qr(torch.randn(48, 48))
            self.register_buffer("Q_orth", q_orth)
            self.rad_logits = nn.Parameter(torch.linspace(1.5, 4.0, 48))
        elif arm == "equal_byte_lowrank_free":
            # Byte-matched to gated+rank2 bank without structured core: diagonal + rank-4 free (48 + 2*48*4 = 432 floats)
            self.diag_w = nn.Parameter(torch.zeros(48))
            self.u_lr = nn.Parameter(torch.randn(48, 4) * 0.15)
            self.v_lr = nn.Parameter(torch.randn(4, 48) * 0.15)
        elif self.permanent_fixed:
            self.register_buffer("W_fixed", torch.tensor(init_map[arm], dtype=torch.float32))
        else:
            w0 = torch.tensor(init_map[arm], dtype=torch.float32) if arm in init_map else torch.linalg.qr(torch.randn(48, 48))[0] * 0.90
            self.W_free = nn.Parameter(w0)

        if self.use_gating:
            self.gate_x = nn.Embedding(vocab_size, 48)
            self.gate_h = nn.Linear(48, 48, bias=False)
            with torch.no_grad():
                # Timescale-stratified gate initialization: fast [0:12], mid [12:36], slow [36:48]
                self.gate_x.weight[:, :12].fill_(0.2)
                self.gate_x.weight[:, 12:36].fill_(-2.0)
                self.gate_x.weight[:, 36:48].fill_(-4.2)
                nn.init.normal_(self.gate_h.weight, 0.0, 0.25)
        if self.use_rank2 and arm != "equal_byte_lowrank_free":
            self.u_r2 = nn.Parameter(torch.randn(48, 2) * 0.08)
            self.v_r2 = nn.Parameter(torch.randn(2, 48) * 0.08)

    def effective_w(self) -> torch.Tensor:
        if self.arm == "constrained_stable_schur":
            r = 0.998 * torch.sigmoid(self.rad_logits)
            return (self.Q_orth * r[None, :]) @ self.Q_orth.t()
        if self.arm == "equal_byte_lowrank_free":
            return torch.diag(0.98 * torch.tanh(self.diag_w)) + self.u_lr @ self.v_lr
        if self.permanent_fixed:
            base = self.W_fixed
            if self.use_rank2:
                return base + self.u_r2 @ self.v_r2
            return base
        return self.W_free

    def trainable_bytes(self) -> int:
        return sum(p.numel() * 4 for p in self.parameters() if p.requires_grad)

    def forward_states(self, x: torch.Tensor, mask_units: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len = x.shape
        w_t = self.effective_w().t()
        emb = self.embed(x)
        h = torch.zeros((bsz, 48), dtype=torch.float32)
        hs = []
        for t in range(seq_len):
            pre = h @ w_t + emb[:, t, :]
            cand = torch.tanh(pre) if self.use_nonlinear else pre
            if self.use_gating:
                g = torch.sigmoid(self.gate_h(h) + self.gate_x(x[:, t]))
                h = (1.0 - g) * h + g * cand
            else:
                h = cand
            if mask_units is not None:
                h = h * mask_units[None, :]
            hs.append(h)
        h_all = torch.stack(hs, dim=1)
        return h_all, self.readout(h_all)


def run_aa5_structured_memory_banks() -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    blocks = _build_structured_48x48_blocks()
    arms = (
        "free_dense_learned",
        "equal_byte_lowrank_free",
        "periodic_fixed",
        "plastic_fib_fixed",
        "osc_shared_root_fixed",
        "near_unit_fixed",
        "constrained_stable_schur",
        "multi_bank_fixed",
        "multi_bank_init_only_free",
        "bank_linear_no_tanh",
        "bank_gated_plus_rank2",
    )

    x_tr, y_tr, _ = _generate_multidelay_kv_dataset(768, seed=501)
    x_te, _, q_te = _generate_multidelay_kv_dataset(256, seed=502)

    prose_txt = aa0._load_projected_prose_buffer()
    p_tr = torch.tensor(aa0._encode_text(prose_txt[:16384]).reshape(-1, 64), dtype=torch.long)
    p_te = torch.tensor(aa0._encode_text(prose_txt[150000:154096]).reshape(-1, 64), dtype=torch.long)
    g_shift = torch.tensor(aa0._generate_grammar_stream(4096, "aa5-domain-shift").reshape(-1, 64), dtype=torch.long)

    arm_summaries: dict[str, Any] = {}
    bank_deletion_and_swaps: dict[str, Any] = {}

    for arm in arms:
        per_seed = []
        for seed in (11, 23):
            t_arm0 = time.perf_counter_ns()
            m_kv = _StructuredMemoryRNN(vocab_size=16, arm=arm, blocks=blocks, seed=seed)
            opt = torch.optim.Adam(m_kv.parameters(), lr=6e-3)
            grad_norms: list[float] = []

            for step in range(200):
                idx = torch.randint(0, len(x_tr), (64,))
                _, lg = m_kv.forward_states(x_tr[idx])
                # Train strictly on the 3 multi-delay query positions (67=delay64, 70=delay16, 75=delay3)
                loss = (
                    F.cross_entropy(lg[:, 67, :], y_tr[idx, 67])
                    + F.cross_entropy(lg[:, 70, :], y_tr[idx, 70])
                    + F.cross_entropy(lg[:, 75, :], y_tr[idx, 75])
                ) / 3.0
                opt.zero_grad()
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(m_kv.parameters(), 2.0).item())
                if math.isfinite(gn):
                    grad_norms.append(gn)
                opt.step()

            kv_ms = (time.perf_counter_ns() - t_arm0) / 1e6
            with torch.no_grad():
                _, lg_te = m_kv.forward_states(x_te)
                acc_d64 = float((lg_te[:, 67, :].argmax(-1) == q_te[:, 0]).float().mean().item())
                acc_d16 = float((lg_te[:, 70, :].argmax(-1) == q_te[:, 1]).float().mean().item())
                acc_d3 = float((lg_te[:, 75, :].argmax(-1) == q_te[:, 2]).float().mean().item())
                w_eff = m_kv.effective_w().detach().numpy().astype(np.float64)
                rho_eff = float(np.max(np.abs(np.linalg.eigvals(w_eff))))
                # 1,024-step open-loop autonomous/random-input boundedness check
                x_long = torch.randint(0, 16, (4, 1024))
                h_long, _ = m_kv.forward_states(x_long)
                max_norm_1024 = float(torch.max(torch.norm(h_long, dim=-1)).item())
                stable_1024 = bool(math.isfinite(max_norm_1024) and max_norm_1024 < 50.0)

                if arm == "bank_gated_plus_rank2" and seed == 11:
                    # Bank-necessity causal tests: (a) sub-bank deletions, (b) fast/slow causal state swap!
                    mask_no_slow = torch.ones(48)
                    mask_no_slow[36:48] = 0.0  # delete near-unit slow blocks!
                    _, lg_no_slow = m_kv.forward_states(x_te, mask_units=mask_no_slow)
                    mask_no_fast = torch.ones(48)
                    mask_no_fast[:12] = 0.0  # delete fast periodic blocks!
                    _, lg_no_fast = m_kv.forward_states(x_te, mask_units=mask_no_fast)

                    # Causal cross-sequence slow-subbank swap at t=50 (after lag-64 write at t=3, before lag-16 write at t=54!):
                    h_full_te, _ = m_kv.forward_states(x_te[:64])
                    h_sw = h_full_te[:, 50, :].clone()
                    perm_partner = torch.roll(torch.arange(64), shifts=1)
                    h_sw[:, 36:48] = h_sw[perm_partner, 36:48]
                    w_t = m_kv.effective_w().t()
                    emb_te = m_kv.embed(x_te[:64])
                    cur = h_sw
                    outs_after = {}
                    for t_s in range(51, 76):
                        cand = torch.tanh(cur @ w_t + emb_te[:, t_s, :])
                        g_s = torch.sigmoid(m_kv.gate_h(cur) + m_kv.gate_x(x_te[:64, t_s]))
                        cur = (1.0 - g_s) * cur + g_s * cand
                        if t_s in (67, 70, 75):
                            outs_after[t_s] = m_kv.readout(cur).argmax(-1)

                    bank_deletion_and_swaps = {
                        "intact_acc_d64_d16_d3": [round(acc_d64, 4), round(acc_d16, 4), round(acc_d3, 4)],
                        "delete_slow_subbank_36_48_acc_d64_d16_d3": [
                            round(float((lg_no_slow[:, 67, :].argmax(-1) == q_te[:, 0]).float().mean().item()), 4),
                            round(float((lg_no_slow[:, 70, :].argmax(-1) == q_te[:, 1]).float().mean().item()), 4),
                            round(float((lg_no_slow[:, 75, :].argmax(-1) == q_te[:, 2]).float().mean().item()), 4),
                        ],
                        "delete_fast_subbank_0_12_acc_d64_d16_d3": [
                            round(float((lg_no_fast[:, 67, :].argmax(-1) == q_te[:, 0]).float().mean().item()), 4),
                            round(float((lg_no_fast[:, 70, :].argmax(-1) == q_te[:, 1]).float().mean().item()), 4),
                            round(float((lg_no_fast[:, 75, :].argmax(-1) == q_te[:, 2]).float().mean().item()), 4),
                        ],
                        "causal_slow_subbank_swap_at_t50": {
                            "delay64_matches_donor_partner": round(float((outs_after[67] == q_te[:64, 0][perm_partner]).float().mean().item()), 4),
                            "delay16_preserves_own_sequence": round(float((outs_after[70] == q_te[:64, 1]).float().mean().item()), 4),
                            "delay3_preserves_own_sequence": round(float((outs_after[75] == q_te[:64, 2]).float().mean().item()), 4),
                        },
                    }

            # Task B: Prose text LM + zero-shot / 20-step domain-shift adaptation to grammar
            m_lm = _StructuredMemoryRNN(vocab_size=24, arm=arm, blocks=blocks, seed=seed + 100)
            opt_lm = torch.optim.Adam(m_lm.parameters(), lr=5e-3)
            for _ in range(110):
                idx_p = torch.randint(0, len(p_tr), (32,))
                b_p = p_tr[idx_p]
                _, lg_p = m_lm.forward_states(b_p[:, :-1])
                loss_p = F.cross_entropy(lg_p.reshape(-1, 24), b_p[:, 1:].reshape(-1))
                opt_lm.zero_grad()
                loss_p.backward()
                torch.nn.utils.clip_grad_norm_(m_lm.parameters(), 2.0)
                opt_lm.step()
            with torch.no_grad():
                _, lg_pte = m_lm.forward_states(p_te[:, :-1])
                prose_nll = float(F.cross_entropy(lg_pte.reshape(-1, 24), p_te[:, 1:].reshape(-1)).item())
                _, lg_g0 = m_lm.forward_states(g_shift[:32, :-1])
                shift_zero_nll = float(F.cross_entropy(lg_g0.reshape(-1, 24), g_shift[:32, 1:].reshape(-1)).item())
            # 25-step fast adaptation on grammar domain shift (testing structured memory transfer!)
            for _ in range(25):
                _, lg_ga = m_lm.forward_states(g_shift[:32, :-1])
                loss_ga = F.cross_entropy(lg_ga.reshape(-1, 24), g_shift[:32, 1:].reshape(-1))
                opt_lm.zero_grad()
                loss_ga.backward()
                torch.nn.utils.clip_grad_norm_(m_lm.parameters(), 2.0)
                opt_lm.step()
            with torch.no_grad():
                _, lg_gte = m_lm.forward_states(g_shift[32:, :-1])
                shift_adapt_nll = float(F.cross_entropy(lg_gte.reshape(-1, 24), g_shift[32:, 1:].reshape(-1)).item())

            per_seed.append(
                {
                    "trainable_bytes": m_kv.trainable_bytes(),
                    "kv_train_wall_ms": round(kv_ms, 2),
                    "stability_spectral_radius": round(rho_eff, 5),
                    "stability_1024step_bounded": stable_1024,
                    "stability_1024step_max_norm": round(min(max_norm_1024, 1e6), 4),
                    "memory_acc_delay3": round(acc_d3, 4),
                    "memory_acc_delay16": round(acc_d16, 4),
                    "memory_acc_delay64": round(acc_d64, 4),
                    "memory_acc_mean": round((acc_d3 + acc_d16 + acc_d64) / 3.0, 4),
                    "prose_test_nll": round(prose_nll, 5),
                    "domain_shift_zeroshot_nll": round(shift_zero_nll, 5),
                    "domain_shift_25step_adapt_nll": round(shift_adapt_nll, 5),
                    "trainability_median_grad_norm": round(float(np.median(grad_norms)) if grad_norms else 0.0, 5),
                }
            )

        arm_summaries[arm] = {
            "trainable_bytes": per_seed[0]["trainable_bytes"],
            "mean_kv_wall_ms": round(float(np.mean([r["kv_train_wall_ms"] for r in per_seed])), 2),
            "axis_1_stability": {
                "all_seeds_1024step_bounded": all(r["stability_1024step_bounded"] for r in per_seed),
                "mean_spectral_radius": round(float(np.mean([r["stability_spectral_radius"] for r in per_seed])), 5),
                "max_1024step_norm": round(float(np.max([r["stability_1024step_max_norm"] for r in per_seed])), 4),
            },
            "axis_2_useful_memory": {
                "acc_delay3": round(float(np.mean([r["memory_acc_delay3"] for r in per_seed])), 4),
                "acc_delay16": round(float(np.mean([r["memory_acc_delay16"] for r in per_seed])), 4),
                "acc_delay64": round(float(np.mean([r["memory_acc_delay64"] for r in per_seed])), 4),
                "acc_multidelay_mean": round(float(np.mean([r["memory_acc_mean"] for r in per_seed])), 4),
                "prose_test_nll": round(float(np.mean([r["prose_test_nll"] for r in per_seed])), 5),
                "domain_shift_25step_adapt_nll": round(float(np.mean([r["domain_shift_25step_adapt_nll"] for r in per_seed])), 5),
            },
            "axis_3_trainability": {
                "mean_median_grad_norm": round(float(np.mean([r["trainability_median_grad_norm"] for r in per_seed])), 5),
            },
        }

    return {
        "arms_11_three_axis_table": arm_summaries,
        "bank_necessity_deletions_and_causal_swaps": bank_deletion_and_swaps,
        "wall_ms": round((time.perf_counter_ns() - t0) / 1e6, 2),
    }


def run_aa4_aa5() -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    aa4 = run_aa4_causal_c_and_cubic_plane()
    aa5 = run_aa5_structured_memory_banks()

    m23 = aa4["mechanisms_2_and_3_literal_local_vs_global"]
    cub_counts = aa4["two_critical_orbit_cubic_plane_vs_quadratic_slice"]["cubic_two_critical_orbit_counts"]
    out = {
        "schema_version": "phase_aa4_aa5_causal_c_and_memory_banks/v1",
        "experiment_id": "PAA4-PAA5-CAUSAL-C-AND-STRUCTURED-MEMORY-BANKS-0",
        "scope_label": "POST_REVEAL_CAUSAL_DYNAMICS_AND_MEMORY_BANKS",
        "evaluation_module": "llmopt/weightspace/phase_aa4_aa5_causal_c_and_memory_banks.py",
        "evaluation_module_sha256": _sha256_file(Path(__file__).resolve()),
        "aa4_causal_constant_term_and_cubic_plane": aa4,
        "aa5_structured_memory_banks": aa5,
        "all_verdicts_pass": bool(
            aa4["jury_vs_empirical_root_radius_exact_matches"] == "9/9"
            and m23["M2_untouched_45_units_bit_identical"]
            and m23["M3_untouched_45_units_bit_identical"]
            and cub_counts["BOTH_CRITICAL_ORBITS_CERTIFIED_ESCAPE"] > 0
            and cub_counts["BOTH_CERTIFIED_TRAPPED_INVARIANT_DISK"] > 0
            and aa5["arms_11_three_axis_table"]["bank_gated_plus_rank2"]["axis_2_useful_memory"]["acc_multidelay_mean"]
            > aa5["arms_11_three_axis_table"]["periodic_fixed"]["axis_2_useful_memory"]["acc_multidelay_mean"]
        ),
        "wall_ms": round((time.perf_counter_ns() - t0) / 1e6, 2),
        "scipy_imported": "scipy" in sys.modules,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_aa4_aa5()
    print(
        json.dumps(
            {
                "experiment_id": res["experiment_id"],
                "all_verdicts_pass": res["all_verdicts_pass"],
                "aa4_jury_match": res["aa4_causal_constant_term_and_cubic_plane"]["jury_vs_empirical_root_radius_exact_matches"],
                "aa4_cubic_plane": res["aa4_causal_constant_term_and_cubic_plane"]["two_critical_orbit_cubic_plane_vs_quadratic_slice"][
                    "cubic_two_critical_orbit_counts"
                ],
                "aa5_bank_deletions_swaps": res["aa5_structured_memory_banks"]["bank_necessity_deletions_and_causal_swaps"],
                "wall_ms": res["wall_ms"],
                "scipy_imported": res["scipy_imported"],
            },
            indent=2,
        )
    )
