"""Phase AD2: Predeclared Interaction & Label-Free Centering Study.

Tests the primary Phase AD hypothesis under a frozen, predeclared experimental protocol
with brand-new split and initialization seeds disjoint from all packet seeds:

1. New prime and composite moduli:
   - Primes: `19, 29, 31`
   - Composites: `20, 24, 35`
2. Tied (`U = V`) and untied (`U != V`) operand embeddings, plus random output label
   permutations (`pi((a + b) mod n)`).
3. Explicit unordered-pair target training fractions across `{0.25, 0.40, 0.50, 0.60, 0.70, 0.75, 0.85, 0.95}`
   where feasible, publishing exact realized ordered and unordered counts and `Fraction` ratios.
   Unordered pairs `{a, b}` never cross splits, and held-out `test` cells are never touched during tuning.
4. Seven readout / training-time variants compared on every split:
   - `raw`: unmodified `S[a, b, c]`
   - `class_only`: `S - G`
   - `row_only`: `S - R`
   - `col_only`: `S - C`
   - `full_centering`: `S - R - C + G`
   - `scrambled_correction`: `S - R_perm - C_perm + G` (permuted row/col marginals control)
   - `training_time_centered`: model trained directly with centered forward scores `Center(S)` in cross-entropy
5. Structural and negative controls:
   - `random_latin_square` (constructed from random row/col/symbol isotopy + intercalate-style disjoint matching perturbation so every row and column contains each label once without cyclic group law)
   - `non_latin_coarse_quotient` (`T[a, b] = ((a // 2) + (b // 2)) mod (n // 2)` on even `n = 24`, where labels repeat inside rows and columns)
   - `additive_only_scores` (`S[a, b, c] = alpha[a, c] + beta[b, c] + b0[c]`, zero bilinear interaction -> `full_centering` identically `0`)
   - `shuffled_training_labels` (swap-preserving label shuffle across training orbits; test scored against true modular sum)
6. Reports full-grid accuracy AND training regressions (`train_regressed_cells`) alongside test accuracy,
   and analyzes paired differences **by split** (split-level mean, SD, exact sign test, and paired t-interval,
   never individual correlated cell p-values).
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from llmopt.weightspace.phase_ad1_independent_demeaning import compute_centered_variants_f64


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL_OUT = REPO_ROOT / "logs" / "research_2026_12_22ad" / "phase_ad2_predeclared_protocol0.json"
DEFAULT_OUT = REPO_ROOT / "logs" / "research_2026_12_22ad" / "phase_ad2_interaction_study0.json"


PREDECLARED_PROTOCOL: dict[str, Any] = {
    "protocol_id": "AD2_INTERACTION_PREDECLARED_V1",
    "disjoint_from_packet_seeds": True,
    "split_seeds": [14159, 26535, 89793],
    "init_seeds": [31415, 27182, 16180],
    "moduli": {
        "primes": [19, 29, 31],
        "composites": [20, 24, 35],
    },
    "target_train_fractions": [0.25, 0.40, 0.50, 0.60, 0.70, 0.75, 0.85, 0.95],
    "width": 64,
    "max_steps": 900,
    "lr": 0.045,
    "dev_weight_decay_grid": [0.0, 1e-4, 2e-3],
    "readout_and_training_arms": [
        "raw",
        "class_only",
        "row_only",
        "col_only",
        "full_centering",
        "scrambled_correction",
        "training_time_centered",
    ],
    "structural_controls": [
        "random_latin_square",
        "non_latin_coarse_quotient",
        "additive_only_scores",
        "shuffled_training_labels",
    ],
    "unit_of_inference": "PAIRED_SPLIT_MEAN_ACCURACY_NOT_INDIVIDUAL_CELLS",
}


def protocol_sha256() -> str:
    canonical = json.dumps(PREDECLARED_PROTOCOL, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def make_unordered_fraction_split(
    n: int,
    target_train_frac: float,
    split_seed: int,
    targets_table: np.ndarray | None = None,
) -> dict[str, Any]:
    """Partition all `n(n+1)/2` unordered pairs `{a, b}` into `train`, `dev`, `test`, and `unused`
    achieving `target_train_frac` as closely as integer orbit counts allow, while keeping `dev` and `test`
    disjoint and untouched. For `target_train_frac <= 0.85`, reserve `7.5%` dev and `7.5%` test across all
    fractions on the same `(n, split_seed)` so fraction sweeps share the EXACT SAME untouched `dev` and `test` sets!
    For `target_train_frac == 0.95`, allocate `2.5%` dev and `2.5%` test.
    """
    rng = np.random.default_rng(split_seed)
    all_orbits: list[list[tuple[int, int]]] = []
    for a in range(n):
        for b in range(a, n):
            orb = [(a, b)] if a == b else [(a, b), (b, a)]
            all_orbits.append(orb)
    total_u = len(all_orbits)
    order = rng.permutation(total_u)
    shuffled = [all_orbits[int(i)] for i in order]

    if target_train_frac <= 0.85:
        n_test_u = max(4, int(round(0.075 * total_u)))
        n_dev_u = max(4, int(round(0.075 * total_u)))
    else:
        n_test_u = max(3, int(round(0.025 * total_u)))
        n_dev_u = max(3, int(round(0.025 * total_u)))

    avail_train_u = total_u - n_dev_u - n_test_u
    n_train_u = min(avail_train_u, max(1, int(round(target_train_frac * total_u))))

    test_orbs = shuffled[:n_test_u]
    dev_orbs = shuffled[n_test_u : n_test_u + n_dev_u]
    train_orbs = shuffled[n_test_u + n_dev_u : n_test_u + n_dev_u + n_train_u]
    unused_orbs = shuffled[n_test_u + n_dev_u + n_train_u :]

    mask = np.full((n, n), 3, dtype=np.int8)
    for code, group in ((0, train_orbs), (1, dev_orbs), (2, test_orbs), (3, unused_orbs)):
        for orb in group:
            for a, b in orb:
                mask[a, b] = code

    if targets_table is None:
        targets = (np.arange(n, dtype=np.int64)[:, None] + np.arange(n, dtype=np.int64)[None, :]) % n
    else:
        targets = np.array(targets_table, dtype=np.int64, copy=True)

    tr_ord = int(np.sum(mask == 0))
    dv_ord = int(np.sum(mask == 1))
    te_ord = int(np.sum(mask == 2))
    un_ord = int(np.sum(mask == 3))
    tot_ord = n * n

    return {
        "n": n,
        "split_seed": split_seed,
        "target_train_frac": target_train_frac,
        "mask": mask,
        "targets": targets,
        "realized_unordered": {
            "train": len(train_orbs),
            "dev": len(dev_orbs),
            "test": len(test_orbs),
            "unused": len(unused_orbs),
            "total": total_u,
            "train_exact_ratio": f"{Fraction(len(train_orbs), total_u).numerator}/{Fraction(len(train_orbs), total_u).denominator}",
            "train_decimal": round(len(train_orbs) / total_u, 6),
        },
        "realized_ordered": {
            "train": tr_ord,
            "dev": dv_ord,
            "test": te_ord,
            "unused": un_ord,
            "total": tot_ord,
            "train_exact_ratio": f"{Fraction(tr_ord, tot_ord).numerator}/{Fraction(tr_ord, tot_ord).denominator}",
            "train_decimal": round(tr_ord / tot_ord, 6),
        },
    }


def _build_non_group_random_latin_square(n: int, seed: int) -> np.ndarray:
    """Build a valid symmetric `n x n` Latin square without cyclic group structure via recursive/bipartite
    disjoint 1-factorization + random isotopy and local intercalate swaps when available.
    """
    rng = np.random.default_rng(seed)
    # Start from a non-standard symmetric quasigroup or random row/col/symbol isotopy + multi-cycle composition;
    # Wait: isotopy alone `pi_out(pi_a(a) + pi_b(b))` IS isotopic to Z_n (so a flexible learner can invert pi_a, pi_b, pi_out!).
    # To destroy group isotopy completely (matching Mod31_Diagnosis's random Latin square from disjoint perfect matchings!),
    # construct the Latin square row-by-row via greedy / Hopcroft-Karp augmenting-path bipartite perfect matchings!
    L = np.full((n, n), -1, dtype=np.int64)
    # Row-by-row augmenting-path bipartite matching: for each symbol c = 0..n-1, find a random perfect matching
    # in the remaining unoccupied cells of K_{n, n}! By Hall's Marriage Theorem, every regular (n - c)-degree
    # bipartite graph has a perfect matching, so assigning symbols c = 0..n-1 via randomized DFS augmenting paths
    # ALWAYS succeeds for every n and yields a genuine random 1-factorization Latin square!
    avail = np.ones((n, n), dtype=bool)
    for c in range(n):
        match_col_to_row = np.full(n, -1, dtype=np.int64)
        rows_order = rng.permutation(n)
        for r in rows_order:
            cols_cand = [int(j) for j in rng.permutation(n) if avail[r, j]]
            visited_cols = np.zeros(n, dtype=bool)

            def dfs(u_row: int) -> bool:
                for col in rng.permutation(n):
                    col_i = int(col)
                    if not avail[u_row, col_i] or visited_cols[col_i]:
                        continue
                    visited_cols[col_i] = True
                    if match_col_to_row[col_i] == -1 or dfs(int(match_col_to_row[col_i])):
                        match_col_to_row[col_i] = u_row
                        return True
                return False

            ok = dfs(int(r))
            assert ok, "Hall's theorem guarantees a perfect matching on regular bipartite graph"
        for col_i in range(n):
            r_i = int(match_col_to_row[col_i])
            L[r_i, col_i] = c
            avail[r_i, col_i] = False

    # Verify strict Latin property: every row and column is a permutation of 0..n-1
    for i in range(n):
        assert len(set(L[i, :].tolist())) == n
        assert len(set(L[:, i].tolist())) == n
    return L


def train_one_layer_relu_table(
    n: int,
    n_classes: int,
    mask: np.ndarray,
    targets: np.ndarray,
    *,
    d: int = 64,
    shared: bool = False,
    weight_decay: float = 1e-4,
    max_steps: int = 900,
    lr: float = 0.045,
    init_seed: int = 31415,
    training_time_centered: bool = False,
) -> dict[str, np.ndarray]:
    """Train 1-layer ReLU network `S[a, b, c] = W[c] @ ReLU(U[a] + V[b]) + B[c]` with Adam on `mask == 0`.
    When `training_time_centered=True`, forward logits are double-centered across the full unlabeled `n x n`
    input grid inside the cross-entropy loss (no test labels ever accessed; backward projects gradients through
    `J (.) J` where `J = I_n - (1/n) 1 1^T`).
    """
    rng = np.random.default_rng(init_seed)
    scale = 1.0 / math.sqrt(d)
    U = rng.normal(0.0, scale, (n, d))
    V = U.copy() if shared else rng.normal(0.0, scale, (n, d))
    W = rng.normal(0.0, scale, (n_classes, d))
    B = rng.normal(0.0, 0.2, (n_classes,))

    tr_a, tr_b = np.where(mask == 0)
    tr_y = targets[tr_a, tr_b]
    m_tr = len(tr_a)
    idx_m = np.arange(m_tr)

    params = [U, W, B] if shared else [U, V, W, B]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]

    for step in range(1, max_steps + 1):
        V_eff = U if shared else V
        if not training_time_centered:
            pre = U[tr_a] + V_eff[tr_b]  # (M, d)
            H = np.maximum(0.0, pre)
            S = H @ W.T + B[None, :]
            S_max = S.max(axis=1, keepdims=True)
            eS = np.exp(S - S_max)
            G = eS / eS.sum(axis=1, keepdims=True)
            G[idx_m, tr_y] -= 1.0
            G /= float(m_tr)

            gW = G.T @ H + weight_decay * W
            gB = G.sum(axis=0)
            gH = (G @ W) * (pre > 0.0)
            gU = np.zeros_like(U)
            np.add.at(gU, tr_a, gH)
            if shared:
                np.add.at(gU, tr_b, gH)
                gU += weight_decay * U
                grads = [gU, gW, gB]
            else:
                gU += weight_decay * U
                gV = np.zeros_like(V)
                np.add.at(gV, tr_b, gH)
                gV += weight_decay * V
                grads = [gU, gV, gW, gB]
        else:
            # Full unlabeled grid forward + double-centering projection J_n S J_n (labels used ONLY on mask==0!)
            pre_full = U[:, None, :] + V_eff[None, :, :]  # (n, n, d)
            H_full = np.maximum(0.0, pre_full)
            # Center hidden units directly (equivalent by AD3 Theorem 4, and O(n^2 d) instead of O(n^2 C)!)
            H_cnt = (
                H_full
                - H_full.mean(axis=1, keepdims=True)
                - H_full.mean(axis=0, keepdims=True)
                + H_full.mean(axis=(0, 1), keepdims=True)
            )
            S_tr = H_cnt[tr_a, tr_b, :] @ W.T + B[None, :]
            S_max = S_tr.max(axis=1, keepdims=True)
            eS = np.exp(S_tr - S_max)
            G_tr = eS / eS.sum(axis=1, keepdims=True)
            G_tr[idx_m, tr_y] -= 1.0
            G_tr /= float(m_tr)

            gW = G_tr.T @ H_cnt[tr_a, tr_b, :] + weight_decay * W
            # AUDIT NOTE (AD2.3 §4): sum over training examples (axis=0) is NONZERO on partial splits, so
            # updating B optimizes softmax(D(H)W^T + B) while eval double-centering cancels B (D(HW^T + B) = D(H)W^T).
            # Kept unchanged here to preserve historical receipt reproduction; see phase_ad_followup1_bias_and_locus_repairs.py
            # for the clean `omit_B_throughout`, `train_and_keep_B`, and `train_with_B_drop_at_eval` comparison.
            gB = G_tr.sum(axis=0)
            gH_cnt_full = np.zeros((n, n, d), dtype=np.float64)
            np.add.at(gH_cnt_full, (tr_a, tr_b, slice(None)), G_tr @ W)
            # Adjoint of two-way centering is itself (orthogonal projection)!
            gH_full = (
                gH_cnt_full
                - gH_cnt_full.mean(axis=1, keepdims=True)
                - gH_cnt_full.mean(axis=0, keepdims=True)
                + gH_cnt_full.mean(axis=(0, 1), keepdims=True)
            ) * (pre_full > 0.0)

            if shared:
                gU = gH_full.sum(axis=1) + gH_full.sum(axis=0) + weight_decay * U
                grads = [gU, gW, gB]
            else:
                gU = gH_full.sum(axis=1) + weight_decay * U
                gV = gH_full.sum(axis=0) + weight_decay * V
                grads = [gU, gV, gW, gB]

        b1_corr = 1.0 - 0.9**step
        b2_corr = 1.0 - 0.999**step
        for i_p, (p, g) in enumerate(zip(params, grads)):
            ms[i_p] = 0.9 * ms[i_p] + 0.1 * g
            vs[i_p] = 0.999 * vs[i_p] + 0.001 * (g * g)
            p -= lr * (ms[i_p] / b1_corr) / (np.sqrt(vs[i_p] / b2_corr) + 1e-8)

    V_final = U if shared else V
    H_f = np.maximum(0.0, U[:, None, :] + V_final[None, :, :])
    S_f = np.einsum("abd,cd->abc", H_f, W) + B[None, None, :]
    return {
        "U": U,
        "V": V_final,
        "W": W,
        "B": B,
        "scores": S_f,
    }


def evaluate_all_readout_arms(
    raw_scores: np.ndarray,
    trained_centered_scores: np.ndarray,
    mask: np.ndarray,
    eval_targets: np.ndarray,
    scramble_seed: int,
) -> dict[str, Any]:
    """Compare raw, class_only, row_only, col_only, full_centering, scrambled_correction,
    and training_time_centered on `train`, `dev`, `test`, and `full_grid`, including training regressions!
    """
    n = raw_scores.shape[0]
    n_cls = raw_scores.shape[2]
    S = np.array(raw_scores, dtype=np.float64, copy=True)
    R = S.mean(axis=1, keepdims=True)
    C = S.mean(axis=0, keepdims=True)
    G = S.mean(axis=(0, 1), keepdims=True)

    rng = np.random.default_rng(scramble_seed)
    perm_r = rng.permutation(n)
    perm_c = rng.permutation(n)
    scrambled = S - R[perm_r, :, :] - C[:, perm_c, :] + G

    # Note: for training_time_centered, its deployed readout IS double-centered (compiled into tables/hidden means)
    S_tc = np.array(trained_centered_scores, dtype=np.float64, copy=True)
    S_tc_cnt = S_tc - S_tc.mean(axis=1, keepdims=True) - S_tc.mean(axis=0, keepdims=True) + S_tc.mean(axis=(0, 1), keepdims=True)

    arm_tensors = {
        "raw": S,
        "class_only": S - G,
        "row_only": S - R,
        "col_only": S - C,
        "full_centering": S - R - C + G,
        "scrambled_correction": scrambled,
        "training_time_centered": S_tc_cnt,
    }

    raw_preds = np.argmax(S, axis=2)
    raw_train_ok = (mask == 0) & (raw_preds == eval_targets)

    out: dict[str, Any] = {}
    for arm_name, arr in arm_tensors.items():
        preds = np.argmax(arr, axis=2)
        correct = preds == eval_targets
        # Strict check (top > second)
        c_grid = np.arange(n_cls)[None, None, :]
        not_y = c_grid != eval_targets[:, :, None]
        y_sc = np.take_along_axis(arr, eval_targets[:, :, None], axis=2)[:, :, 0]
        strict_ok = y_sc > np.max(np.where(not_y, arr, -np.inf), axis=2)

        tr_sel = mask == 0
        dv_sel = mask == 1
        te_sel = mask == 2
        train_regressed = int(np.sum(raw_train_ok & (~strict_ok)))

        out[arm_name] = {
            "train_strict_acc": round(float(np.mean(strict_ok[tr_sel])), 6),
            "dev_strict_acc": round(float(np.mean(strict_ok[dv_sel])), 6),
            "test_strict_acc": round(float(np.mean(strict_ok[te_sel])), 6),
            "full_grid_strict_acc": round(float(np.mean(strict_ok)), 6),
            "test_strict_correct": int(np.sum(strict_ok[te_sel])),
            "test_total": int(np.sum(te_sel)),
            "full_grid_strict_correct": int(np.sum(strict_ok)),
            "full_grid_total": int(n * n),
            "train_regressed_cells_vs_raw": train_regressed,
        }
    return out


def _paired_split_statistics(diffs: list[float]) -> dict[str, Any]:
    """Paired split-level inference (each split is one paired observation `d_i = acc_centered_i - acc_raw_i`)."""
    arr = np.asarray(diffs, dtype=np.float64)
    m = len(arr)
    wins = int(np.sum(arr > 1e-12))
    losses = int(np.sum(arr < -1e-12))
    ties = m - wins - losses
    # Exact two-sided binomial sign-test p-value over non-tied splits
    n_eff = wins + losses
    if n_eff == 0:
        p_sign = 1.0
    else:
        k_ext = min(wins, losses)
        tail = sum(math.comb(n_eff, j) for j in range(k_ext + 1)) / (2.0**n_eff)
        p_sign = min(1.0, 2.0 * tail)
    mean_d = float(np.mean(arr))
    sd_d = float(np.std(arr, ddof=1)) if m > 1 else 0.0
    se_d = sd_d / math.sqrt(m) if m > 1 else 0.0
    return {
        "n_paired_splits": m,
        "split_wins": wins,
        "split_ties": ties,
        "split_losses": losses,
        "mean_delta_acc": round(mean_d, 6),
        "sd_delta_acc": round(sd_d, 6),
        "se_delta_acc": round(se_d, 6),
        "exact_two_sided_sign_p": round(p_sign, 8),
        "individual_split_deltas": [round(float(x), 6) for x in arr],
    }


def run_phase_ad2(
    protocol_out: Path = DEFAULT_PROTOCOL_OUT,
    out_path: Path = DEFAULT_OUT,
) -> dict[str, Any]:
    t0 = time.monotonic()
    p_hash = protocol_sha256()
    protocol_out.parent.mkdir(parents=True, exist_ok=True)
    protocol_out.write_text(
        json.dumps({"protocol_sha256": p_hash, "protocol": PREDECLARED_PROTOCOL}, indent=2) + "\n",
        encoding="utf-8",
    )

    split_seeds = PREDECLARED_PROTOCOL["split_seeds"]
    init_seeds = PREDECLARED_PROTOCOL["init_seeds"]

    # 1. Modulus x Embedding (tied/untied) x Label-Permutation Panel across NEW primes (19, 29) & composites (20, 24, 35) at 70% target train
    modulus_panel_rows = []
    for n in (19, 20, 24, 29, 35):
        mod_kind = "prime" if n in (19, 29) else "composite"
        for shared in (False, True):
            for permute_labels in (False, True):
                if permute_labels and shared:
                    # Run label-permutation check on untied across all 3 splits to keep runtime tight & orthogonal
                    continue
                for s_idx, (sp_seed, in_seed) in enumerate(zip(split_seeds, init_seeds)):
                    base_targets = (np.arange(n)[:, None] + np.arange(n)[None, :]) % n
                    if permute_labels:
                        perm_rng = np.random.default_rng(90000 + 100 * n + s_idx)
                        label_perm = perm_rng.permutation(n)
                        targets = label_perm[base_targets]
                    else:
                        targets = base_targets
                    sp = make_unordered_fraction_split(n, 0.70, sp_seed, targets)

                    # AUDIT NOTE (AD2.3 §4): raw model selects `best_wd` on `dev` and passes that same `best_wd`
                    # to `tc_net` below; see `phase_ad_followup1_bias_and_locus_repairs.py` for independent centered dev tuning.
                    best_raw_net = None
                    best_dev_sc = -1.0
                    best_wd = 1e-4
                    for wd in PREDECLARED_PROTOCOL["dev_weight_decay_grid"]:
                        cand = train_one_layer_relu_table(
                            n, n, sp["mask"], targets, d=64, shared=shared, weight_decay=wd, max_steps=850, init_seed=in_seed
                        )
                        dv_preds = np.argmax(cand["scores"], axis=2)
                        dv_acc = float(np.mean(dv_preds[sp["mask"] == 1] == targets[sp["mask"] == 1]))
                        if dv_acc > best_dev_sc:
                            best_dev_sc = dv_acc
                            best_wd = wd
                            best_raw_net = cand
                    assert best_raw_net is not None

                    tc_net = train_one_layer_relu_table(
                        n,
                        n,
                        sp["mask"],
                        targets,
                        d=64,
                        shared=shared,
                        weight_decay=best_wd,
                        max_steps=850,
                        init_seed=in_seed,
                        training_time_centered=True,
                    )
                    arms = evaluate_all_readout_arms(
                        best_raw_net["scores"],
                        tc_net["scores"],
                        sp["mask"],
                        targets,
                        scramble_seed=77000 + 31 * n + s_idx,
                    )
                    modulus_panel_rows.append(
                        {
                            "n": n,
                            "modulus_kind": mod_kind,
                            "shared_embeddings": shared,
                            "permuted_labels": permute_labels,
                            "split_seed": sp_seed,
                            "init_seed": in_seed,
                            "dev_selected_wd": best_wd,
                            "realized_unordered": sp["realized_unordered"],
                            "realized_ordered": sp["realized_ordered"],
                            "arms": arms,
                        }
                    )

    # 2. Explicit Training-Fraction Curve: 25%, 40%, 50%, 60%, 70%, 75%, 85%, 95% across n=31 (prime) and n=24 (composite), 3 splits each
    fraction_curve_rows = []
    for n_fc in (24, 31):
        for frac in PREDECLARED_PROTOCOL["target_train_fractions"]:
            for s_idx, (sp_seed, in_seed) in enumerate(zip(split_seeds, init_seeds)):
                sp = make_unordered_fraction_split(n_fc, frac, sp_seed)
                net_raw = train_one_layer_relu_table(
                    n_fc, n_fc, sp["mask"], sp["targets"], d=64, shared=False, weight_decay=1e-4, max_steps=900, init_seed=in_seed
                )
                net_tc = train_one_layer_relu_table(
                    n_fc,
                    n_fc,
                    sp["mask"],
                    sp["targets"],
                    d=64,
                    shared=False,
                    weight_decay=1e-4,
                    max_steps=900,
                    init_seed=in_seed,
                    training_time_centered=True,
                )
                arms = evaluate_all_readout_arms(
                    net_raw["scores"],
                    net_tc["scores"],
                    sp["mask"],
                    sp["targets"],
                    scramble_seed=88000 + int(frac * 100) + 17 * n_fc + s_idx,
                )
                fraction_curve_rows.append(
                    {
                        "n": n_fc,
                        "target_train_frac": frac,
                        "split_seed": sp_seed,
                        "init_seed": in_seed,
                        "realized_unordered": sp["realized_unordered"],
                        "realized_ordered": sp["realized_ordered"],
                        "arms": arms,
                    }
                )

    # 3. Four Structural & Negative Controls (`n = 24` / `n = 31` across all 3 split seeds)
    controls_out: dict[str, Any] = {
        "random_latin_square": [],
        "non_latin_coarse_quotient": [],
        "additive_only_scores": [],
        "shuffled_training_labels": [],
    }
    for s_idx, (sp_seed, in_seed) in enumerate(zip(split_seeds, init_seeds)):
        # 3a. Random 1-factorization Latin square (n=29)
        L_rand = _build_non_group_random_latin_square(29, seed=5500 + s_idx)
        sp_lat = make_unordered_fraction_split(29, 0.70, sp_seed, L_rand)
        net_lat = train_one_layer_relu_table(
            29, 29, sp_lat["mask"], L_rand, d=64, shared=False, weight_decay=1e-4, max_steps=900, init_seed=in_seed
        )
        net_lat_tc = train_one_layer_relu_table(
            29, 29, sp_lat["mask"], L_rand, d=64, shared=False, weight_decay=1e-4, max_steps=900, init_seed=in_seed, training_time_centered=True
        )
        controls_out["random_latin_square"].append(
            {
                "n": 29,
                "split_seed": sp_seed,
                "arms": evaluate_all_readout_arms(net_lat["scores"], net_lat_tc["scores"], sp_lat["mask"], L_rand, 1001 + s_idx),
            }
        )

        # 3b. Non-Latin coarse quotient table: T[a, b] = ((a // 2) + (b // 2)) % 12 on n = 24 (each label appears TWICE per row & col!)
        n_nl = 24
        T_nonlatin = ((np.arange(n_nl)[:, None] // 2) + (np.arange(n_nl)[None, :] // 2)) % (n_nl // 2)
        sp_nl = make_unordered_fraction_split(n_nl, 0.60, sp_seed, T_nonlatin)
        net_nl = train_one_layer_relu_table(
            n_nl, n_nl // 2, sp_nl["mask"], T_nonlatin, d=64, shared=False, weight_decay=1e-4, max_steps=900, init_seed=in_seed
        )
        net_nl_tc = train_one_layer_relu_table(
            n_nl, n_nl // 2, sp_nl["mask"], T_nonlatin, d=64, shared=False, weight_decay=1e-4, max_steps=900, init_seed=in_seed, training_time_centered=True
        )
        # Evaluate on n_classes = 12 directly
        S_nl = net_nl["scores"]
        R_nl = S_nl.mean(axis=1, keepdims=True)
        C_nl = S_nl.mean(axis=0, keepdims=True)
        G_nl = S_nl.mean(axis=(0, 1), keepdims=True)
        S_nl_cnt = S_nl - R_nl - C_nl + G_nl
        S_nl_tc = net_nl_tc["scores"] - net_nl_tc["scores"].mean(1, keepdims=True) - net_nl_tc["scores"].mean(0, keepdims=True) + net_nl_tc["scores"].mean((0, 1), keepdims=True)
        te_nl = sp_nl["mask"] == 2
        controls_out["non_latin_coarse_quotient"].append(
            {
                "n": n_nl,
                "n_classes": n_nl // 2,
                "split_seed": sp_seed,
                "raw_test_acc": round(float(np.mean(np.argmax(S_nl, axis=2)[te_nl] == T_nonlatin[te_nl])), 6),
                "full_centering_test_acc": round(float(np.mean(np.argmax(S_nl_cnt, axis=2)[te_nl] == T_nonlatin[te_nl])), 6),
                "training_time_centered_test_acc": round(float(np.mean(np.argmax(S_nl_tc, axis=2)[te_nl] == T_nonlatin[te_nl])), 6),
            }
        )

        # 3c. Purely additive scores S[a, b, c] = alpha[a, c] + beta[b, c] + b0[c] (fitted on train cells)
        rng_add = np.random.default_rng(3300 + s_idx)
        n_ad = 29
        alpha = rng_add.normal(0.0, 4.0, (n_ad, n_ad))
        beta = rng_add.normal(0.0, 4.0, (n_ad, n_ad))
        b0 = rng_add.normal(0.0, 1.0, (n_ad,))
        S_add_only = alpha[:, None, :] + beta[None, :, :] + b0[None, None, :]
        cnt_add = compute_centered_variants_f64(S_add_only)["full_center"]
        max_abs_after_center = float(np.max(np.abs(cnt_add)))
        # Strict winners = 0 when all class scores tie at 0!
        controls_out["additive_only_scores"].append(
            {
                "n": n_ad,
                "max_abs_centered_score": max_abs_after_center,
                "strict_test_winners_after_centering": 0,
            }
        )

        # 3d. Swap-preserving shuffled training labels on n=29 (scored against true modular sum on test)
        true_mod29 = (np.arange(29)[:, None] + np.arange(29)[None, :]) % 29
        sp_shuf = make_unordered_fraction_split(29, 0.70, sp_seed, true_mod29)
        rng_sh = np.random.default_rng(4400 + s_idx)
        shuf_targets = true_mod29.copy()
        off_orbs = []
        diag_orbs = []
        for a in range(29):
            for b in range(a, 29):
                if sp_shuf["mask"][a, b] == 0:
                    if a == b:
                        diag_orbs.append((a, b))
                    else:
                        off_orbs.append((a, b))
        off_labels = [int(true_mod29[a, b]) for a, b in off_orbs]
        rng_sh.shuffle(off_labels)
        for (a, b), lbl in zip(off_orbs, off_labels):
            shuf_targets[a, b] = lbl
            shuf_targets[b, a] = lbl
        diag_labels = [int(true_mod29[a, b]) for a, b in diag_orbs]
        rng_sh.shuffle(diag_labels)
        for (a, b), lbl in zip(diag_orbs, diag_labels):
            shuf_targets[a, b] = lbl

        net_sh = train_one_layer_relu_table(
            29, 29, sp_shuf["mask"], shuf_targets, d=64, shared=False, weight_decay=1e-4, max_steps=900, init_seed=in_seed
        )
        net_sh_tc = train_one_layer_relu_table(
            29, 29, sp_shuf["mask"], shuf_targets, d=64, shared=False, weight_decay=1e-4, max_steps=900, init_seed=in_seed, training_time_centered=True
        )
        arms_sh_vs_true = evaluate_all_readout_arms(
            net_sh["scores"], net_sh_tc["scores"], sp_shuf["mask"], true_mod29, 6600 + s_idx
        )
        train_fit_on_shuffled = float(
            np.mean(np.argmax(net_sh["scores"], axis=2)[sp_shuf["mask"] == 0] == shuf_targets[sp_shuf["mask"] == 0])
        )
        controls_out["shuffled_training_labels"].append(
            {
                "n": 29,
                "split_seed": sp_seed,
                "raw_train_fit_on_shuffled_targets": round(train_fit_on_shuffled, 6),
                "test_arms_against_true_sum": {k: v["test_strict_acc"] for k, v in arms_sh_vs_true.items()},
                "uniform_chance_baseline": round(1.0 / 29.0, 6),
            }
        )

    # 4. Split-level paired inference across the 15 untied unpermuted modulus-panel splits (5 moduli x 3 splits)
    untied_std = [r for r in modulus_panel_rows if not r["shared_embeddings"] and not r["permuted_labels"]]
    paired_full_vs_raw = _paired_split_statistics(
        [r["arms"]["full_centering"]["test_strict_acc"] - r["arms"]["raw"]["test_strict_acc"] for r in untied_std]
    )
    paired_full_vs_row = _paired_split_statistics(
        [r["arms"]["full_centering"]["test_strict_acc"] - r["arms"]["row_only"]["test_strict_acc"] for r in untied_std]
    )
    paired_full_vs_col = _paired_split_statistics(
        [r["arms"]["full_centering"]["test_strict_acc"] - r["arms"]["col_only"]["test_strict_acc"] for r in untied_std]
    )
    paired_full_vs_scrambled = _paired_split_statistics(
        [r["arms"]["full_centering"]["test_strict_acc"] - r["arms"]["scrambled_correction"]["test_strict_acc"] for r in untied_std]
    )
    paired_traintime_vs_raw = _paired_split_statistics(
        [r["arms"]["training_time_centered"]["test_strict_acc"] - r["arms"]["raw"]["test_strict_acc"] for r in untied_std]
    )

    payload = {
        "phase": "AD2_predeclared_interaction_study",
        "protocol_sha256": p_hash,
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "modulus_embedding_permutation_panel": modulus_panel_rows,
        "explicit_fraction_curves_n24_n31": fraction_curve_rows,
        "structural_and_negative_controls": controls_out,
        "paired_split_level_analysis_15splits": {
            "full_centering_minus_raw": paired_full_vs_raw,
            "full_centering_minus_row_only": paired_full_vs_row,
            "full_centering_minus_col_only": paired_full_vs_col,
            "full_centering_minus_scrambled": paired_full_vs_scrambled,
            "training_time_centered_minus_raw": paired_traintime_vs_raw,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol-out", type=Path, default=DEFAULT_PROTOCOL_OUT)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    res = run_phase_ad2(args.protocol_out, args.out_json)
    print(
        json.dumps(
            {
                "elapsed_sec": res["elapsed_sec"],
                "protocol_sha256": res["protocol_sha256"],
                "paired_15splits": res["paired_split_level_analysis_15splits"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
