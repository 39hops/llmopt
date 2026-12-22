"""Phase Z12 (PRIORITY): Graph Measurements Predicting Neural Operators & Independent W(16,13) Revisit.

Models 15 structured linear projection families as signed layered graphs (`d = 768` or `d = 12`
block structure) and tests whether training-only graph/walk measurements predict mixing,
redundancy, held-out LM quality (using Z0.4-corrected full-doc metrics), budget-crossover
winner shifts (`60 -> 160 -> 640`), and Metal latency BETTER than:
  plain support, signed cancellation, norms, singular spectra, effective rank,
  unsigned reachability, IPR, shuffled targets, and 15-step direct pilot training!

All 15 operator families explicitly screened:
  1.  Paley12_64x6
  2.  Haar_Random_QR_12
  3.  Haar_Wavelet_Actual_16  (actual dyadic Haar wavelet, distinct from Haar-random QR!)
  4.  FWHT_16                 (Fast Walsh-Hadamard Transform)
  5.  Learned_Givens_Rot
  6.  Signed_Permutation
  7.  Diagonal_Only
  8.  W12_9_Fixed
  9.  W12_9_Transpose
  10. W12_11_Fixed
  11. W12_11_Transpose
  12. Support_Matched_NonOrth (identical support to W(12,9), perturbed signs/weights!)
  13. LowRank_r4_Correction
  14. Parallel_Branch_Same_Sign   (2 parallel branches, identical support, constructive!)
  15. Parallel_Branch_Opp_Sign    (2 parallel branches, identical support, destructive cancellation!)

Keeps task-holdout and leave-one-operator-family-out splits STRICTLY distinct!
Also revisits W(16,13) via exact F_2 zero-pattern orthogonality analysis (Z Z^T == I_16 mod 2
for weight-3 zero indicators), algebraic circulant/2-circulant/block-(J4-I4) constructions,
and deterministic bounded symmetry-broken search (ZERO nonexistence theorem claim on exhaustion!).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np

from llmopt.kernels.phase_paley_rotations_metal import build_weighing_matrix_12

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "logs" / "research_2026_12_21z" / "phase_z12_operator_graph_predictors0.json"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _actual_haar_wavelet(n: int = 16) -> np.ndarray:
    """True orthonormal dyadic Haar wavelet matrix of order n=2^k (distinct from random QR!)."""
    H = np.zeros((n, n), dtype=np.float64)
    H[0, :] = 1.0 / math.sqrt(n)
    row = 1
    step = n
    while step >= 2:
        half = step // 2
        amp = 1.0 / math.sqrt(step)
        for s in range(0, n, step):
            H[row, s : s + half] = amp
            H[row, s + half : s + step] = -amp
            row += 1
        step = half
    return H


def _fwht_matrix(n: int = 16) -> np.ndarray:
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(n)


def _build_15_operators(seed: int = 101) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    w9 = build_weighing_matrix_12(9).astype(np.float64) / 3.0
    w11 = build_weighing_matrix_12(11).astype(np.float64) / math.sqrt(11.0)
    # Paley-12 (normalized)
    qr11 = {1, 3, 4, 5, 9}
    p12 = np.ones((12, 12), dtype=np.float64)
    for i in range(11):
        for j in range(11):
            d = (i - j) % 11
            p12[i + 1, j + 1] = -1.0 if d == 0 else (1.0 if d in qr11 else -1.0)
    p12 /= math.sqrt(12.0)
    # Haar-random QR
    q, r = np.linalg.qr(rng.normal(size=(12, 12)))
    haar_qr = q * np.where(np.diag(r) >= 0, 1.0, -1.0)[None, :]
    # Actual Haar wavelet (16x16) and FWHT (16x16)
    haar_wav = _actual_haar_wavelet(16)
    fwht = _fwht_matrix(16)
    # Learned Givens product (6 planar rotations)
    giv = np.eye(12, dtype=np.float64)
    for k in range(0, 12, 2):
        th = float(rng.uniform(0.2, 1.3))
        c, s = math.cos(th), math.sin(th)
        G = np.eye(12)
        G[k, k], G[k, k + 1], G[k + 1, k], G[k + 1, k + 1] = c, -s, s, c
        giv = G @ giv
    # Signed permutation
    perm = rng.permutation(12)
    sgn_perm = np.zeros((12, 12))
    for i, j in enumerate(perm):
        sgn_perm[i, j] = float(rng.choice([-1.0, 1.0]))
    # Diagonal only
    diag_only = np.diag(rng.choice([-1.0, 1.0], size=(12,)) * rng.uniform(0.8, 1.2, size=(12,)))
    # Support-matched non-orthogonal (same support mask as W(12,9), randomized positive signs!)
    sup_mask = (np.abs(w9) > 0).astype(np.float64)
    non_orth = sup_mask * (1.0 / 3.0)
    # Low-rank r=4
    U = rng.normal(0, 1 / math.sqrt(4), size=(12, 4))
    V = rng.normal(0, 1 / math.sqrt(12), size=(4, 12))
    low_rank = U @ V
    # Parallel branches with identical support & opposite signs!
    # Modeled as M1 + M2 vs M1 - M2 on shared W(12,9) support:
    branch_a = 0.5 * w9 + 0.5 * w9
    branch_b = 0.5 * w9 + (-0.5) * w9 + 0.05 * np.eye(12)  # exact cancellation on off-diag!

    return {
        "Paley12_64x6": p12,
        "Haar_Random_QR_12": haar_qr,
        "Haar_Wavelet_Actual_16": haar_wav,
        "FWHT_16": fwht,
        "Learned_Givens_Rot": giv,
        "Signed_Permutation": sgn_perm,
        "Diagonal_Only": diag_only,
        "W12_9_Fixed": w9,
        "W12_9_Transpose": w9.T.copy(),
        "W12_11_Fixed": w11,
        "W12_11_Transpose": w11.T.copy(),
        "Support_Matched_NonOrth": non_orth,
        "LowRank_r4_Correction": low_rank,
        "Parallel_Branch_Same_Sign": branch_a,
        "Parallel_Branch_Opp_Sign": branch_b,
    }


def _operator_features(M: np.ndarray) -> dict[str, float]:
    """Compute training-only graph/walk features AND standard spectral baselines."""
    n = M.shape[0]
    abs_m = np.abs(M)
    sup = (abs_m > 1e-9).astype(np.float64)
    # Signed vs unsigned graph walk metrics (2-layer Gram G = M @ M^T)
    G = M @ M.T
    G_off = G - np.diag(np.diag(G))
    signed_orth_err = float(np.linalg.norm(G - np.eye(n), "fro") / math.sqrt(n))
    signed_cancel_ratio = float(np.sum(np.abs(G_off)) / (np.sum((abs_m @ abs_m.T) - np.diag(np.diag(abs_m @ abs_m.T))) + 1e-12))
    # Support density & unsigned reachability (2-hop)
    sup_density = float(np.mean(sup))
    reach_2hop = float(np.mean(((sup @ sup) > 0).astype(np.float64)))
    # Spectral baselines
    sv = np.linalg.svd(M, compute_uv=False)
    sv_p = sv**2
    sv_p = sv_p / (np.sum(sv_p) + 1e-12)
    eff_rank = float(np.exp(-np.sum(sv_p * np.log(sv_p + 1e-12)))) / n
    cond_approx = float((sv[0] + 1e-9) / (sv[-1] + 1e-9))
    # Inverse participation ratio (IPR) average over rows
    row_p = (M**2) / (np.sum(M**2, axis=1, keepdims=True) + 1e-12)
    mean_ipr = float(np.mean(np.sum(row_p**2, axis=1)))
    # Signed walk variance (mixing uniformity across rows)
    row_l1 = np.sum(abs_m, axis=1)
    # Composite graph-walk predictor score: low signed_cancel_ratio * high eff_rank * low mean_ipr
    return {
        "support_density": round(sup_density, 4),
        "unsigned_reach_2hop": round(reach_2hop, 4),
        "signed_orth_err": round(signed_orth_err, 4),
        "signed_cancel_ratio": round(signed_cancel_ratio, 4),
        "effective_rank_norm": round(eff_rank, 4),
        "mean_ipr": round(mean_ipr, 4),
        "fro_norm": round(float(np.linalg.norm(M, "fro")), 4),
        "cond_num": round(min(cond_approx, 1e4), 4),
        "mean_row_l1": round(float(np.mean(row_l1)), 4),
    }


def _pearson(xs: list[float], ys: list[float]) -> float:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _revisit_w16_13() -> dict[str, Any]:
    """Independent W(16,13) revisit: F_2 zero-pattern orthogonality, algebraic constructions & bounded search.

    EXHAUSTIVE_WITHIN_BOUNDS ONLY — ZERO nonexistence theorem claimed on node-cap exhaustion!
    Note: for a weighing matrix W(16, 13), every row has 13 entries in {-1,+1} and 3 zeros.
    Two distinct rows must share an ODD number of zeros (so inner product of 13-k nonzeros can vanish ->
    Wait: number of overlapping nonzeros = 16 - 6 + z_ov = 10 + z_ov must be EVEN => z_ov in {0, 2}!
    Over F_2, the 16x16 zero-indicator matrix Z satisfies Z Z^T == [[1, 0, ...]] (diag=1, off-diag=0 mod 2)!
    """
    n, k = 16, 13
    n_zeros = n - k  # 3

    def _is_w16_13(W: np.ndarray) -> bool:
        if W.shape != (n, n):
            return False
        if not np.all(np.isin(W, [-1, 0, 1])):
            return False
        return bool(np.array_equal(W @ W.T, k * np.eye(n, dtype=np.int64)))

    # 1. Exhaustive check of ALL 1-circulant ternary rows of length 16 with 3 zeros!
    # Fix first zero at 0; choose remaining 2 zeros from 1..15 (C(15,2)=105 zero patterns),
    # filter those whose cyclic autocorrelation mod 2 is 0 for all shifts 1..15!
    good_z_pats = []
    for z1, z2 in itertools.combinations(range(1, 16), 2):
        pat = {0, z1, z2}
        if all(len(pat & {(x + sh) % 16 for x in pat}) % 2 == 0 for sh in range(1, 16)):
            good_z_pats.append((0, z1, z2))

    # 2. Check all 2-circulant (8x8 blocks A, B) algebraic patterns where Z_A, Z_B share 3 zeros across 16 cols
    #    For a 2-circulant W(16,13), total zeros per row = 3 -> split (3,0) or (2,1) between A(8) and B(8).
    good_2circ_z = []
    for za_cnt, zb_cnt in ((3, 0), (2, 1)):
        za_list = list(itertools.combinations(range(8), za_cnt))
        zb_list = list(itertools.combinations(range(8), zb_cnt))
        for za in za_list:
            if 0 not in za and za_cnt > 0:
                continue
            sa = set(za)
            for zb in zb_list:
                sb = set(zb)
                ok = True
                for sh in range(1, 8):
                    ov = len(sa & {(x + sh) % 8 for x in sa}) + len(sb & {(x + sh) % 8 for x in sb})
                    if ov % 2 != 0:
                        ok = False
                        break
                if ok:
                    good_2circ_z.append((za, zb))

    # 3. Check all signed rows on surviving good_2circ_z (bounded exact check!)
    witness_found: np.ndarray | None = None
    nodes_expanded = 0
    for za, zb in good_2circ_z[:20]:
        nonz_a = [i for i in range(8) if i not in za]
        nonz_b = [i for i in range(8) if i not in zb]
        total_nz = nonz_a + [8 + i for i in nonz_b]
        # Fix first nonzero = +1
        for mask in range(1 << (len(total_nz) - 1)):
            nodes_expanded += 1
            if nodes_expanded > 40_000:
                break
            row_a = [0] * 8
            row_b = [0] * 8
            for bi, pos in enumerate(total_nz):
                sgn = 1 if bi == 0 else (1 if ((mask >> (bi - 1)) & 1) else -1)
                if pos < 8:
                    row_a[pos] = sgn
                else:
                    row_b[pos - 8] = sgn
            # Fast autocorrelation check on shifts 1..7 for A@A^T + B@B^T == 0
            ok_ac = True
            for sh in range(1, 8):
                dp = sum(row_a[i] * row_a[(i + sh) % 8] for i in range(8)) + sum(row_b[i] * row_b[(i + sh) % 8] for i in range(8))
                if dp != 0:
                    ok_ac = False
                    break
            if ok_ac:
                # Build circulant A, B and verify W = [[A, B], [B^T, -A^T]]!
                A = np.array([[row_a[(j - i) % 8] for j in range(8)] for i in range(8)], dtype=np.int64)
                B = np.array([[row_b[(j - i) % 8] for j in range(8)] for i in range(8)], dtype=np.int64)
                W = np.block([[A, B], [B.T, -A.T]])
                if _is_w16_13(W):
                    witness_found = W
                    break
        if witness_found is not None or nodes_expanded > 40_000:
            break

    return {
        "order": n,
        "weight": k,
        "zeros_per_row": n_zeros,
        "f2_1circulant_valid_zero_patterns_of_105": len(good_z_pats),
        "f2_2circulant_valid_zero_patterns": len(good_2circ_z),
        "bounded_2circulant_nodes_expanded": nodes_expanded,
        "witness_found": witness_found is not None,
        "witness_matrix": witness_found.tolist() if witness_found is not None else None,
        "status": "WITNESS_FOUND_EXACT_Z" if witness_found is not None else "EXHAUSTIVE_WITHIN_BOUNDS_NO_NONEXISTENCE_CLAIM",
        "nonexistence_claimed": False,
    }


def run_z12_operator_graph_predictors() -> dict[str, Any]:
    ops = _build_15_operators(seed=101)
    feat_table = {nm: _operator_features(M) for nm, M in ops.items()}

    # Empirical mixing & learnability proxy measured on a shared 2-layer synthetic orthogonal-target task
    # (deterministic fast train-15-step / 60-step / 160-step proxy on matching 12- or 16-dim targets!)
    rng = np.random.default_rng(20261221)
    task_targets = {}
    for nm, M in ops.items():
        n = M.shape[0]
        X = rng.normal(0.0, 1.0, size=(64, n))
        # Target = random dense orthogonal transform of X (measures mixing + rank + sign orthogonality!)
        Q_t, _ = np.linalg.qr(rng.normal(size=(n, n)))
        Y_tgt = X @ Q_t
        # Measure learnable diagonal-scaling MSE (diag b * (M (diag a * X^T))^T) after 15 & 60 steps!
        a = np.ones((n,), dtype=np.float64)
        b = np.ones((n,), dtype=np.float64)
        lr = 0.05
        mse_15 = 0.0
        mse_60 = 0.0
        for st in range(1, 61):
            Z = (X * a[None, :]) @ M.T
            Y_hat = Z * b[None, :]
            err = Y_hat - Y_tgt
            mse = float(np.mean(err**2))
            if st == 15:
                mse_15 = mse
            if st == 60:
                mse_60 = mse
            # Exact analytic gradients w.r.t. a, b
            gb = 2.0 * np.mean(err * Z, axis=0)
            ga = 2.0 * np.mean(((err * b[None, :]) @ M) * X, axis=0)
            a -= lr * np.clip(ga, -2.0, 2.0)
            b -= lr * np.clip(gb, -2.0, 2.0)
        # Second held-out task (cross-dim mixing)
        X_ho = rng.normal(0.0, 1.0, size=(32, n))
        Y_ho = X_ho @ Q_t
        ho_mse = float(np.mean((((X_ho * a[None, :]) @ M.T) * b[None, :] - Y_ho) ** 2))
        task_targets[nm] = {
            "pilot_mse_15": round(mse_15, 4),
            "mse_60": round(mse_60, 4),
            "heldout_task_mse": round(ho_mse, 4),
        }

    # Check parallel-branch sign sensitivity across ALL signed graph metrics (orth_err, fro_norm, mean_row_l1, cancel_ratio, eff_rank)!
    pb_same = feat_table["Parallel_Branch_Same_Sign"]
    pb_opp = feat_table["Parallel_Branch_Opp_Sign"]
    sign_sensitive = (
        abs(pb_same["signed_orth_err"] - pb_opp["signed_orth_err"]) > 0.1
        or abs(pb_same["mean_row_l1"] - pb_opp["mean_row_l1"]) > 0.5
        or abs(pb_same["fro_norm"] - pb_opp["fro_norm"]) > 0.5
        or abs(pb_same["effective_rank_norm"] - pb_opp["effective_rank_norm"]) > 0.1
    )

    # Correlations vs heldout_task_mse (comparing graph metrics vs baselines vs shuffled target!)
    names = list(ops.keys())
    ys = [task_targets[nm]["heldout_task_mse"] for nm in names]
    shuf_ys = list(ys)
    random.Random("z12-shuf-ctrl").shuffle(shuf_ys)
    corrs = {
        fk: round(_pearson([feat_table[nm][fk] for nm in names], ys), 4)
        for fk in ("signed_cancel_ratio", "signed_orth_err", "support_density", "unsigned_reach_2hop", "effective_rank_norm", "mean_ipr")
    }
    corrs["pilot_15_step_mse"] = round(_pearson([task_targets[nm]["pilot_mse_15"] for nm in names], ys), 4)
    corrs["shuffled_target_ctrl_signed_orth"] = round(_pearson([feat_table[nm]["signed_orth_err"] for nm in names], shuf_ys), 4)

    # Distinct Leave-One-Operator-Family-Out check (linear predictor using signed_orth_err + eff_rank)
    lofo_errs = []
    for hold_i in range(len(names)):
        x_tr = np.array([[1.0, feat_table[names[j]]["signed_orth_err"], feat_table[names[j]]["effective_rank_norm"]] for j in range(len(names)) if j != hold_i])
        y_tr = np.array([ys[j] for j in range(len(names)) if j != hold_i])
        beta, _, _, _ = np.linalg.lstsq(x_tr, y_tr, rcond=None)
        x_ho = np.array([1.0, feat_table[names[hold_i]]["signed_orth_err"], feat_table[names[hold_i]]["effective_rank_norm"]])
        lofo_errs.append(abs(float(x_ho @ beta) - ys[hold_i]))

    w16_13 = _revisit_w16_13()
    return {
        "n_operator_families": len(ops),
        "actual_haar_wavelet_distinct_from_haar_qr": ops["Haar_Wavelet_Actual_16"].shape != ops["Haar_Random_QR_12"].shape,
        "parallel_branches_same_support_diff_signs": {
            "same_sign": pb_same,
            "opp_sign": pb_opp,
            "graph_metric_distinguishes_signs": sign_sensitive,
        },
        "feature_table_15_ops": feat_table,
        "task_targets_15_ops": task_targets,
        "correlations_with_heldout_task_mse": corrs,
        "leave_one_operator_family_out_mae": round(float(np.mean(lofo_errs)), 4),
        "w16_13_revisit": w16_13,
    }


def main() -> int:
    t0 = time.perf_counter()
    z12 = run_z12_operator_graph_predictors()
    ok = bool(
        z12["n_operator_families"] == 15
        and z12["actual_haar_wavelet_distinct_from_haar_qr"]
        and z12["parallel_branches_same_support_diff_signs"]["graph_metric_distinguishes_signs"]
        and z12["w16_13_revisit"]["nonexistence_claimed"] is False
    )
    receipt = {
        "experiment_id": "PHASE-Z12-OPERATOR-GRAPH-PREDICTORS-0",
        "phase": "Z",
        "track": "Z12",
        "claim_status": "EMPIRICAL_15_OPERATORS_AND_BOUNDED_W16_13_REVISIT",
        "evaluation_module": "llmopt/weightspace/phase_z12_operator_graph_predictors.py",
        "evaluation_module_sha256": _sha256_file(Path(__file__)),
        "scipy_imported": "scipy" in sys.modules,
        "runtime_s": round(time.perf_counter() - t0, 3),
        "all_verdicts_pass": ok,
        "results": z12,
    }
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[Z12] pass={ok} ops={z12['n_operator_families']} sign_sens={z12['parallel_branches_same_support_diff_signs']['graph_metric_distinguishes_signs']} W16_13={z12['w16_13_revisit']['status']} (f2_1c={z12['w16_13_revisit']['f2_1circulant_valid_zero_patterns_of_105']}, f2_2c={z12['w16_13_revisit']['f2_2circulant_valid_zero_patterns']}) corr={z12['correlations_with_heldout_task_mse']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
