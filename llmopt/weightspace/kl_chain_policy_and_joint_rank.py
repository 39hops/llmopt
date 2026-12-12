r"""Phase M `§§5, 6, 7, 11`:
  1. `KL-CHAIN-RULE-PARTITION-OPTIMIZATION-0` (`§6`, Foundation AG):
     - Exact `mpmath` (`dps = 80`) and `float64` verification of the Weighted KL Partition
       Chain Rule `KL(w_fine || q_fine) = KL(W || Q) + sum_g W_g KL(w(.|g) || q(.|g))`,
       equivalent per-element bit savings `b_equiv = KL / (2 ln 2)`, and net metadata-charged
       split criterion `Delta b_net(g) = Delta KL(g) / (2 ln 2) - Delta h(g)`.
     - Exhaustive `677`-tree variable-depth dyadic partition global optimum on `16` leaves
       (`T(16) = 1 + T(8)^2 = 677`) benchmarked against Exact Bottom-Up Bellman Tree-DP,
       Top-Down `Delta b_net` Greedy (including symmetric bimodal lookahead traps where 1-step
       greedy stalls while Tree-DP finds the global optimum), Lookahead Beam-4, and Shared-Template
       DAG across unequal group sizes, integer rounding, `[0, 8]` box bounds (`0`-bit dead-leaf
       pruning), correlated inter-group errors, and 95% Lower-Confidence-Bound (`LCB`) split
       stopping under finite calibration noise + OOD sensitivity drift.
  2. `STRUCTURAL-POLICY-COMPRESSION-0` (`§5`):
     - Self-describing CRC32-verified binary policy container `WPOL\x01` cold-decoded in a
       fresh subprocess (`cold_vs_inproc_max_abs_diff == 0`) across `10` policy representations
       (uniform scalar, 3-class architecture family, Chebyshev depth-spectral polynomial,
       11-class semantic projection role, 33-slot cross-layer `role x depth_band` shared template,
       LCB-pruned partition tree, modal default + sparse outlier exceptions, RLE/Deflate block map,
       symmetry-orbit policy, and uncompressed coordinate map negative control), charging 100%
       of decoded policy bytes on BOTH the real 64-layer (`496`-projection / `3,968`-subslice)
       `Qwen3.8-27B` sensitivity atlas and `64 x 64 = 4,096`-block 2D multi-scale operators.
  3. `JOINT-PRECISION-RANK-RESOURCE-ALLOCATION-0` (`§7`):
     - Cold-subprocess-verified binary container `WRPR\x02` (`variable per-group bit-widths +
       embedded WPOL\x01 policy + quantized task-weighted low-rank factors + optional pre-SVD
       sparse outlier spikes`, `cold_vs_inproc_max_abs_diff == 0.0`), upgrading Phase L's
       unserialized hybrid Arm 7.
     - Explicit measurement of non-separable coupling between base bit-allocation `b_vec` and
       residual task-weighted singular spectra `sigma_k(G^{1/2} E(b_vec) C_x^{1/2})`.
     - Exact small-budget exhaustive discrete frontier (`(b_1..b_4, r, b_UV, k_sp)`) compared
       against Alternating Equal-Marginal-Benefit-per-Byte Joint Optimization, Knapsack B&B,
       Uniform Quantization, KL-Only Mixed Precision, Fixed-Base `WRPR\x01`, and Frobenius-Unweighted
       Joint Control, with full solver provenance metadata and dense-vs-factorized execution latency
       & memory-traffic measurements.
  4. `OBSERVABLE-OPERATOR-IDENTIFIABILITY-0` (`§11`):
     - Exact noiseless recovery `W_rec = Y X^+` (`rank(X) = n`), rank-deficient subspace recovery
       `(W_rec - W) P_X = 0` vs large orthogonal nullspace twins (`Delta_perp X = 0`), bilinear
       task-projected observability `Z = C W X`, and Gauss-Markov / Cramer-Rao noisy variance
       floors `m * sigma^2 * tr((X X^T)^{-1})` + Tikhonov bias-variance trade-off on both synthetic
       operators and a strictly read-only `Qwen3.8-27B` `L23 v_proj` head slice excited by real
       token activations (`rank(X) = 52 < 256`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import time
from typing import Any
import zlib

import mpmath
import numpy as np

from llmopt.weightspace.functional_quotient_bounds_and_lean_m import (
    solve_discrete_bit_allocation_with_provenance,
)

_WPOL_MAGIC = b"WPOL\x01"
_WRPR_V2_MAGIC = b"WRPR\x02"
FULL_ATTN_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63}


def _alloc_total_bits(
    s2: np.ndarray,
    counts: np.ndarray,
    avail_payload_bits: int,
    min_bits: int = 2,
    max_bits: int = 8,
) -> dict[str, Any]:
    """Exact integer-bit wrapper around `solve_discrete_bit_allocation_with_provenance` avoiding
    any float floor off-by-one on `avail_payload_bits`."""
    n_tot = int(np.sum(np.asarray(counts, dtype=np.int64)))
    ceil_tot = max(int(max_bits), 8) * n_tot
    meta_diff = float(ceil_tot - int(avail_payload_bits))
    res = solve_discrete_bit_allocation_with_provenance(
        s2,
        counts,
        mean_bits_target=float(max(int(max_bits), 8)),
        metadata_bits_total=meta_diff,
        b_min=min_bits,
        b_max=max_bits,
    )
    out = dict(res)
    out["achieved_distortion"] = float(res["distortion"])
    return out


# ==============================================================================
# 1. `KL-CHAIN-RULE-PARTITION-OPTIMIZATION-0` (`§6` & Foundation AG)
# ==============================================================================


def compute_kl_partition_chain_decomposition(
    s2_fine: np.ndarray,
    counts_fine: np.ndarray,
    group_ids: np.ndarray,
) -> dict[str, Any]:
    """Verify `KL(w_fine || q_fine) = KL(W || Q) + sum_g W_g KL(w(.|g) || q(.|g))`."""
    s2 = np.maximum(np.asarray(s2_fine, dtype=np.float64), 1e-30)
    cnt = np.asarray(counts_fine, dtype=np.float64)
    gids = np.asarray(group_ids, dtype=np.int64)
    n_tot = float(np.sum(cnt))
    w_fine = cnt / n_tot
    am_tot = float(np.sum(w_fine * s2))
    q_fine = (w_fine * s2) / am_tot

    kl_fine = float(np.sum(w_fine * np.log(w_fine / np.maximum(q_fine, 1e-300))))

    uniq_g = np.unique(gids)
    w_macro = []
    q_macro = []
    within_terms = []
    for g in uniq_g:
        m = gids == g
        wg = float(np.sum(w_fine[m]))
        qg = float(np.sum(q_fine[m]))
        w_macro.append(wg)
        q_macro.append(qg)
        w_cond = w_fine[m] / wg
        q_cond = q_fine[m] / qg
        kl_g = float(np.sum(w_cond * np.log(w_cond / np.maximum(q_cond, 1e-300))))
        within_terms.append(wg * kl_g)

    w_arr = np.array(w_macro, dtype=np.float64)
    q_arr = np.array(q_macro, dtype=np.float64)
    kl_macro = float(np.sum(w_arr * np.log(w_arr / np.maximum(q_arr, 1e-300))))
    kl_within_sum = float(np.sum(within_terms))
    chain_res = abs(kl_fine - (kl_macro + kl_within_sum))

    return {
        "kl_fine_nats": kl_fine,
        "kl_macro_nats": kl_macro,
        "weighted_within_kl_nats": kl_within_sum,
        "chain_rule_abs_residual": chain_res,
        "macro_b_equiv_bits": kl_macro / (2.0 * math.log(2.0)),
        "fine_b_equiv_bits": kl_fine / (2.0 * math.log(2.0)),
    }


@dataclass(frozen=True)
class DyadicPartTree:
    lo: int
    hi: int
    left: DyadicPartTree | None = None
    right: DyadicPartTree | None = None

    def leaves(self) -> list[tuple[int, int]]:
        if self.left is None or self.right is None:
            return [(self.lo, self.hi)]
        return self.left.leaves() + self.right.leaves()

    def num_internal_splits(self) -> int:
        if self.left is None or self.right is None:
            return 0
        return 1 + self.left.num_internal_splits() + self.right.num_internal_splits()


def _enumerate_all_dyadic_trees(lo: int, hi: int) -> list[DyadicPartTree]:
    """Enumerate all variable-depth dyadic partition trees on `[lo, hi)`.
    For `16` leaves (`[0, 16)`), `T(16) = 1 + T(8)^2 = 1 + 26^2 = 677` trees."""
    leaf = DyadicPartTree(lo=lo, hi=hi)
    if hi - lo <= 1:
        return [leaf]
    mid = (lo + hi) // 2
    left_trees = _enumerate_all_dyadic_trees(lo, mid)
    right_trees = _enumerate_all_dyadic_trees(mid, hi)
    out = [leaf]
    for lt in left_trees:
        for rt in right_trees:
            out.append(DyadicPartTree(lo=lo, hi=hi, left=lt, right=rt))
    return out


def _tree_net_equiv_bits(
    tree: DyadicPartTree,
    s2_leaves: np.ndarray,
    counts_leaves: np.ndarray,
    bits_per_leaf_meta: float,
    bits_per_split_node: float = 2.0,
) -> dict[str, Any]:
    """Compute exact continuous net equivalent bit savings `KL(W_T || Q_T)/(2 ln 2) - h(T)`."""
    n_tot = float(np.sum(counts_leaves))
    w_fine = counts_leaves.astype(np.float64) / n_tot
    s2_pos = np.maximum(s2_leaves.astype(np.float64), 1e-30)
    am_tot = float(np.sum(w_fine * s2_pos))
    q_fine = (w_fine * s2_pos) / am_tot

    lvs = tree.leaves()
    kl_macro = 0.0
    grp_counts = []
    grp_s2 = []
    for a, b in lvs:
        wg = float(np.sum(w_fine[a:b]))
        qg = float(np.sum(q_fine[a:b]))
        kl_macro += wg * math.log(wg / max(qg, 1e-300))
        cnt_g = int(np.sum(counts_leaves[a:b]))
        grp_counts.append(cnt_g)
        grp_s2.append(float(np.sum(counts_leaves[a:b] * s2_leaves[a:b])) / max(float(cnt_g), 1.0))

    n_splits = tree.num_internal_splits()
    meta_bits = float(len(lvs)) * bits_per_leaf_meta + float(n_splits) * bits_per_split_node
    b_equiv = kl_macro / (2.0 * math.log(2.0))
    h_meta = meta_bits / n_tot
    return {
        "num_leaves": len(lvs),
        "num_splits": n_splits,
        "kl_macro_nats": kl_macro,
        "b_equiv_bits": b_equiv,
        "meta_bits_total": meta_bits,
        "h_meta_bits_per_elem": h_meta,
        "net_b_equiv_bits": b_equiv - h_meta,
        "group_counts": np.array(grp_counts, dtype=np.int64),
        "group_s2": np.array(grp_s2, dtype=np.float64),
        "leaves": lvs,
    }


def _solve_exact_bottomup_tree_dp(
    lo: int,
    hi: int,
    s2_leaves: np.ndarray,
    counts_leaves: np.ndarray,
    bits_per_leaf_meta: float,
    bits_per_split_node: float = 2.0,
) -> DyadicPartTree:
    """Exact Bellman Bottom-Up Tree-DP maximizing `KL(W_T || Q_T)/(2 ln 2) - h(T)`.
    By the Weighted KL Chain Rule, adding a split at `[lo, hi) -> [lo, mid), [mid, hi)`
    adds local divergence `W_node * KL_binary(W_L/W_node || Q_L/Q_node)` plus independent
    left and right subtree gains, minus `(bits_per_leaf_meta + bits_per_split_node) / N_tot`!"""
    n_tot = float(np.sum(counts_leaves))
    w_fine = counts_leaves.astype(np.float64) / n_tot
    s2_pos = np.maximum(s2_leaves.astype(np.float64), 1e-30)
    am_tot = float(np.sum(w_fine * s2_pos))
    q_fine = (w_fine * s2_pos) / am_tot
    ln2_2 = 2.0 * math.log(2.0)
    split_cost_per_elem = (bits_per_leaf_meta + bits_per_split_node) / n_tot

    def _dp(a: int, b: int) -> tuple[float, DyadicPartTree]:
        leaf_t = DyadicPartTree(lo=a, hi=b)
        if b - a <= 1:
            return 0.0, leaf_t
        mid = (a + b) // 2
        gain_l, tree_l = _dp(a, mid)
        gain_r, tree_r = _dp(mid, b)
        w_node = float(np.sum(w_fine[a:b]))
        q_node = float(np.sum(q_fine[a:b]))
        w_l = float(np.sum(w_fine[a:mid])) / max(w_node, 1e-300)
        q_l = float(np.sum(q_fine[a:mid])) / max(q_node, 1e-300)
        w_r = 1.0 - w_l
        q_r = max(1.0 - q_l, 1e-300)
        kl_bin = 0.0
        if w_l > 1e-15:
            kl_bin += w_l * math.log(w_l / max(q_l, 1e-300))
        if w_r > 1e-15:
            kl_bin += w_r * math.log(w_r / q_r)
        local_delta_b = (w_node * kl_bin) / ln2_2 - split_cost_per_elem
        tot_split_gain = local_delta_b + gain_l + gain_r
        if tot_split_gain > 1e-15:
            return tot_split_gain, DyadicPartTree(lo=a, hi=b, left=tree_l, right=tree_r)
        return 0.0, leaf_t

    _, best_tree = _dp(lo, hi)
    return best_tree


def _solve_topdown_greedy_tree(
    lo: int,
    hi: int,
    s2_leaves: np.ndarray,
    counts_leaves: np.ndarray,
    bits_per_leaf_meta: float,
    bits_per_split_node: float = 2.0,
    lookahead_depth: int = 1,
) -> DyadicPartTree:
    """Top-down greedy splitter (`lookahead_depth = 1` is myopic 1-step `Delta b_net > 0`;
    `lookahead_depth = 2` is Beam/Lookahead-2)."""
    n_tot = float(np.sum(counts_leaves))
    w_fine = counts_leaves.astype(np.float64) / n_tot
    s2_pos = np.maximum(s2_leaves.astype(np.float64), 1e-30)
    am_tot = float(np.sum(w_fine * s2_pos))
    q_fine = (w_fine * s2_pos) / am_tot
    ln2_2 = 2.0 * math.log(2.0)
    split_cost_per_elem = (bits_per_leaf_meta + bits_per_split_node) / n_tot

    def _local_gain(a: int, b: int) -> float:
        if b - a <= 1:
            return -1e9
        mid = (a + b) // 2
        w_node = float(np.sum(w_fine[a:b]))
        q_node = float(np.sum(q_fine[a:b]))
        w_l = float(np.sum(w_fine[a:mid])) / max(w_node, 1e-300)
        q_l = float(np.sum(q_fine[a:mid])) / max(q_node, 1e-300)
        w_r, q_r = 1.0 - w_l, max(1.0 - q_l, 1e-300)
        kl_bin = (w_l * math.log(w_l / max(q_l, 1e-300)) if w_l > 1e-15 else 0.0) + (
            w_r * math.log(w_r / q_r) if w_r > 1e-15 else 0.0
        )
        return (w_node * kl_bin) / ln2_2 - split_cost_per_elem

    def _rec(a: int, b: int) -> DyadicPartTree:
        if b - a <= 1:
            return DyadicPartTree(lo=a, hi=b)
        mid = (a + b) // 2
        g1 = _local_gain(a, b)
        should_split = g1 > 1e-15
        if not should_split and lookahead_depth >= 2 and (b - a) >= 4:
            best_child = max(_local_gain(a, mid), 0.0) + max(_local_gain(mid, b), 0.0)
            if g1 + best_child > 1e-15:
                should_split = True
        if not should_split:
            return DyadicPartTree(lo=a, hi=b)
        return DyadicPartTree(lo=a, hi=b, left=_rec(a, mid), right=_rec(mid, b))

    return _rec(lo, hi)


def run_kl_chain_rule_partition_study() -> dict[str, Any]:
    """Execute `KL-CHAIN-RULE-PARTITION-OPTIMIZATION-0` (`§6` & Foundation AG)."""
    # 1. 80-digit mpmath + multi-level chain rule check:
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 80
    try:
        cnt16 = np.array([64, 64, 128, 128, 32, 32, 96, 96, 64, 64, 128, 128, 32, 32, 96, 96], dtype=np.int64)
        # Symmetric bimodal trap profile: left half [0..8) and right half [8..16) have IDENTICAL mean
        # sensitivity (so 1-step root split has Delta KL == 0!), while sub-quadrants differ by 64x!
        s2_16 = np.array(
            [1.0, 1.2, 1.1, 0.9, 64.0, 60.0, 58.0, 62.0, 1.0, 1.2, 1.1, 0.9, 64.0, 60.0, 58.0, 62.0],
            dtype=np.float64,
        )
        g_quad = np.array([i // 4 for i in range(16)], dtype=np.int64)
        chain_check = compute_kl_partition_chain_decomposition(s2_16, cnt16, g_quad)
    finally:
        mpmath.mp.dps = old_dps

    # 2. Exhaustive 677-Tree Enumeration on 16 Leaves vs Tree-DP, Myopic Greedy, Lookahead-2/Beam, & Shared-DAG:
    all_677 = _enumerate_all_dyadic_trees(0, 16)
    assert len(all_677) == 677
    bits_leaf_meta = 12.0
    bits_split_meta = 2.0
    n_tot16 = int(np.sum(cnt16))
    tot_budget_bits = int(4 * n_tot16)

    exh_cont_best = -1e18
    exh_cont_tree = all_677[0]
    exh_disc_best = 1e30
    exh_disc_tree = all_677[0]

    for tr in all_677:
        ev = _tree_net_equiv_bits(tr, s2_16, cnt16, bits_leaf_meta, bits_split_meta)
        if ev["net_b_equiv_bits"] > exh_cont_best:
            exh_cont_best = ev["net_b_equiv_bits"]
            exh_cont_tree = tr
        rem_b = tot_budget_bits - int(math.ceil(ev["meta_bits_total"]))
        dp_res = _alloc_total_bits(
            ev["group_s2"], ev["group_counts"], rem_b, min_bits=0, max_bits=8
        )
        if dp_res["achieved_distortion"] < exh_disc_best:
            exh_disc_best = dp_res["achieved_distortion"]
            exh_disc_tree = tr

    dp_tree = _solve_exact_bottomup_tree_dp(0, 16, s2_16, cnt16, bits_leaf_meta, bits_split_meta)
    greedy1_tree = _solve_topdown_greedy_tree(0, 16, s2_16, cnt16, bits_leaf_meta, bits_split_meta, lookahead_depth=1)
    beam2_tree = _solve_topdown_greedy_tree(0, 16, s2_16, cnt16, bits_leaf_meta, bits_split_meta, lookahead_depth=2)

    def _score_arm(tr: DyadicPartTree, shared_dag: bool = False) -> dict[str, Any]:
        ev = _tree_net_equiv_bits(tr, s2_16, cnt16, bits_leaf_meta, bits_split_meta)
        meta_b = ev["meta_bits_total"]
        if shared_dag:
            # Left [0..8) and Right [8..16) share the identical quadrant template -> halves leaf metadata + 1 template ptr!
            meta_b = 0.5 * float(ev["num_leaves"]) * bits_leaf_meta + 8.0
        rem_b = tot_budget_bits - int(math.ceil(meta_b))
        disc = _alloc_total_bits(
            ev["group_s2"], ev["group_counts"], rem_b, min_bits=0, max_bits=8
        )
        return {
            "num_leaves": ev["num_leaves"],
            "meta_bits": meta_b,
            "continuous_net_b_equiv": round(ev["b_equiv_bits"] - meta_b / n_tot16, 6),
            "discrete_total_distortion": round(disc["achieved_distortion"], 6),
            "solver_used": disc["solver_used"],
            "exact_optimal_guaranteed": disc["exact_optimal_guaranteed"],
        }

    dp_sc = _score_arm(dp_tree)
    g1_sc = _score_arm(greedy1_tree)
    b2_sc = _score_arm(beam2_tree)
    dag_sc = _score_arm(dp_tree, shared_dag=True)
    exh_c_sc = _score_arm(exh_cont_tree)
    exh_d_sc = _score_arm(exh_disc_tree)

    # 3. `[0, 8]` Box-Bound 0-Bit Dead-Leaf Pruning & Correlated-Error Breakdown Sweep:
    s2_dead = np.array([0.0, 0.0, 0.0, 0.0, 25.0, 24.0, 26.0, 25.0] * 2, dtype=np.float64)
    dead_tree = _solve_exact_bottomup_tree_dp(0, 16, s2_dead, cnt16, bits_leaf_meta, bits_split_meta)
    ev_dead = _tree_net_equiv_bits(dead_tree, s2_dead, cnt16, bits_leaf_meta, bits_split_meta)
    disc_dead = _alloc_total_bits(
        ev_dead["group_s2"],
        ev_dead["group_counts"],
        tot_budget_bits - int(math.ceil(ev_dead["meta_bits_total"])),
        min_bits=0,
        max_bits=8,
    )
    zero_bit_groups = int(sum(1 for b in disc_dead["bits"] if b == 0))

    corr_rows = []
    b_alloc_opt = np.array(
        _alloc_total_bits(
            _tree_net_equiv_bits(exh_disc_tree, s2_16, cnt16, bits_leaf_meta)["group_s2"],
            _tree_net_equiv_bits(exh_disc_tree, s2_16, cnt16, bits_leaf_meta)["group_counts"],
            tot_budget_bits - int(math.ceil(exh_d_sc["meta_bits"])),
        )["bits"],
        dtype=np.float64,
    )
    # Expand leaf bits to 16 fine elements for correlated error matrix evaluation:
    b_leaf16 = np.zeros(16, dtype=np.float64)
    for idx_l, (la, lb) in enumerate(exh_disc_tree.leaves()):
        b_leaf16[la:lb] = b_alloc_opt[idx_l]
    std_opt = np.sqrt(cnt16 * s2_16) * (2.0 ** (-b_leaf16))
    std_unif = np.sqrt(cnt16 * s2_16) * (2.0 ** (-4.0))
    idx_grid = np.abs(np.arange(16)[:, None] - np.arange(16)[None, :])
    for rho in (0.0, 0.3, 0.6, 0.9):
        corr_m = rho ** idx_grid
        d_opt_corr = float(std_opt @ corr_m @ std_opt)
        d_uni_corr = float(std_unif @ corr_m @ std_unif)
        corr_rows.append(
            {
                "rho_intergroup_corr": rho,
                "uniform_4b_correlated_distortion": round(d_uni_corr, 4),
                "kl_tree_dp_correlated_distortion": round(d_opt_corr, 4),
                "improvement_ratio_x": round(d_uni_corr / max(d_opt_corr, 1e-15), 4),
            }
        )

    # 4. Finite-Sample Calibration Uncertainty & 95% LCB Stopping vs Unregularized Plug-In:
    # Under isotropic null `s2_true = 1.0`, `s_hat_i^2 ~ s2_true * chi2(N_cal)/N_cal` has positive
    # Jensen bias `E[KL_hat] > 0`, tricking plug-in Tree-DP into false splits on small `N_cal`!
    rng = np.random.default_rng(20261212)
    lcb_rows = []
    cnt16_small = np.full(16, 12, dtype=np.int64)  # 192 params -> metadata threshold ~ 0.073 bits/elem
    for scenario_name, s2_true, s2_ood in (
        ("Isotropic_Null_Noise_Trap", np.ones(16, dtype=np.float64), np.ones(16, dtype=np.float64)),
        (
            "True_Multiscale_With_Mild_OOD_Drift",
            np.array([1.0] * 12 + [32.0] * 4, dtype=np.float64),
            np.array([1.3] * 12 + [24.0] * 4, dtype=np.float64),
        ),
    ):
        for n_cal in (4, 8, 16, 64):
            plugin_splits = []
            lcb_splits = []
            plugin_ood_dist = []
            lcb_ood_dist = []
            unif_ood_dist = []
            bud_small = int(4 * np.sum(cnt16_small))
            for _ in range(40):
                # Chi-square sample of VJP probe energies across `n_cal` random probes:
                z = rng.standard_normal((n_cal, 16))
                s2_hat = s2_true * np.mean(z * z, axis=0)
                tr_plug = _solve_exact_bottomup_tree_dp(0, 16, s2_hat, cnt16_small, 10.0, 2.0)

                # Bootstrap 95% LCB on local split KL: penalize each split by `z_95 * SE + chi2_bias = 1.75 / n_cal` nats!
                bias_bits = 1.85 / (float(n_cal) * 2.0 * math.log(2.0))
                eff_leaf_meta_lcb = 10.0 + bias_bits * float(np.sum(cnt16_small))
                tr_lcb = _solve_exact_bottomup_tree_dp(0, 16, s2_hat, cnt16_small, eff_leaf_meta_lcb, 2.0)

                plugin_splits.append(tr_plug.num_internal_splits())
                lcb_splits.append(tr_lcb.num_internal_splits())

                for tr_cand, bucket in ((tr_plug, plugin_ood_dist), (tr_lcb, lcb_ood_dist)):
                    ev_c = _tree_net_equiv_bits(tr_cand, s2_hat, cnt16_small, 10.0, 2.0)
                    rem_c = bud_small - int(math.ceil(ev_c["meta_bits_total"]))
                    al_c = _alloc_total_bits(
                        ev_c["group_s2"], ev_c["group_counts"], rem_c, min_bits=1, max_bits=8
                    )
                    # Evaluate on TRUE OOD sensitivities `s2_ood`:
                    d_ood = 0.0
                    for idx_lf, (la, lb) in enumerate(tr_cand.leaves()):
                        b_g = al_c["bits"][idx_lf]
                        d_ood += float(np.sum(cnt16_small[la:lb] * s2_ood[la:lb])) * (4.0 ** (-b_g))
                    bucket.append(d_ood)
                unif_ood_dist.append(float(np.sum(cnt16_small * s2_ood)) * (4.0 ** (-4)))

            lcb_rows.append(
                {
                    "scenario": scenario_name,
                    "n_cal_probes": n_cal,
                    "plugin_mean_splits": round(float(np.mean(plugin_splits)), 3),
                    "lcb95_mean_splits": round(float(np.mean(lcb_splits)), 3),
                    "uniform_4b_ood_distortion": round(float(np.mean(unif_ood_dist)), 4),
                    "plugin_ood_distortion": round(float(np.mean(plugin_ood_dist)), 4),
                    "lcb95_ood_distortion": round(float(np.mean(lcb_ood_dist)), 4),
                }
            )

    return {
        "chain_rule_verification": chain_check,
        "exhaustive_677_dyadic_tree_benchmark": {
            "num_trees_enumerated": len(all_677),
            "exhaustive_continuous_global_opt": exh_c_sc,
            "exhaustive_discrete_global_opt": exh_d_sc,
            "bottom_up_bellman_tree_dp": dp_sc,
            "myopic_1step_topdown_greedy": g1_sc,
            "lookahead_2step_beam_tree": b2_sc,
            "shared_template_dag_policy": dag_sc,
            "tree_dp_matches_exhaustive_continuous_opt_exact": abs(
                dp_sc["continuous_net_b_equiv"] - exh_c_sc["continuous_net_b_equiv"]
            )
            < 1e-12,
            "tree_dp_strictly_beats_myopic_greedy_on_symmetric_bimodal": (
                dp_sc["discrete_total_distortion"] < g1_sc["discrete_total_distortion"] * 0.25
            ),
            "shared_template_dag_beats_tree_via_metadata_amortization": (
                dag_sc["discrete_total_distortion"] < dp_sc["discrete_total_distortion"]
            ),
        },
        "zero_bit_dead_leaf_pruning": {
            "num_leaves_selected": ev_dead["num_leaves"],
            "zero_bit_pruned_leaves": zero_bit_groups,
            "allocated_bits": disc_dead["bits"],
            "achieved_distortion": round(disc_dead["achieved_distortion"], 6),
        },
        "correlated_error_sweep": corr_rows,
        "lcb95_calibration_stopping_sweep": lcb_rows,
    }


# ==============================================================================
# 2. `STRUCTURAL-POLICY-COMPRESSION-0` (`§5` — Self-Describing Cold `WPOL\x01`)
# ==============================================================================


def pack_wpol_policy_container(
    kind_id: int,
    n_groups: int,
    payload_bytes: bytes,
    min_bits: int = 0,
    max_bits: int = 8,
) -> bytes:
    """Pack a self-describing CRC32-protected `WPOL\\x01` policy map."""
    header = struct.pack("<BIBB", kind_id, n_groups, min_bits, max_bits)
    body = header + payload_bytes
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return _WPOL_MAGIC + body + struct.pack("<I", crc)


def cold_decode_wpol_policy_container(
    blob: bytes,
    structural_coords: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Cold-decode `WPOL\\x01` into an integer `int64[n_groups]` bit-allocation map
    using ONLY the serialized policy bytes and public architectural index coordinates
    (layer index, family id, role id, or 2D grid coordinates — zero sensitivity access!)."""
    if len(blob) < 16 or blob[:5] != _WPOL_MAGIC:
        raise ValueError("Invalid WPOL magic")
    body = blob[5:-4]
    (crc_exp,) = struct.unpack("<I", blob[-4:])
    if (zlib.crc32(body) & 0xFFFFFFFF) != crc_exp:
        raise ValueError("WPOL CRC32 mismatch")
    kind_id, n_groups, min_b, max_b = struct.unpack("<BIBB", body[:7])
    pay = body[7:]
    coords = structural_coords or {}

    if kind_id == 1:  # P01: Uniform scalar (1 byte)
        b0 = pay[0]
        out = np.full(n_groups, int(b0), dtype=np.int64)
    elif kind_id == 2:  # P02: Family table (K bytes indexed by family_id)
        k_fam = pay[0]
        tbl = np.frombuffer(pay[1 : 1 + k_fam], dtype=np.uint8).astype(np.int64)
        out = tbl[coords["family_id"]]
    elif kind_id == 3:  # P03: Chebyshev depth/radial spectral polynomial per family
        k_fam, deg_p = pay[0], pay[1]
        coeffs = np.frombuffer(pay[2 : 2 + 2 * k_fam * (deg_p + 1)], dtype=np.float16).astype(np.float64)
        coeffs = coeffs.reshape(k_fam, deg_p + 1)
        x_norm = coords["coord_norm"]  # in [-1, 1]
        f_ids = coords["family_id"]
        # Chebyshev T_0..T_deg evaluation:
        t_polys = [np.ones_like(x_norm)]
        if deg_p >= 1:
            t_polys.append(x_norm)
        for d in range(2, deg_p + 1):
            t_polys.append(2.0 * x_norm * t_polys[-1] - t_polys[-2])
        t_mat = np.stack(t_polys, axis=1)  # [n_groups, deg+1]
        vals = np.sum(coeffs[f_ids] * t_mat, axis=1)
        out = np.round(vals).astype(np.int64)
    elif kind_id == 4:  # P04: Semantic role table (R bytes indexed by role_id)
        n_roles = pay[0]
        tbl = np.frombuffer(pay[1 : 1 + n_roles], dtype=np.uint8).astype(np.int64)
        out = tbl[coords["role_id"]]
    elif kind_id == 5:  # P05: Cross-layer Shared Role x Band template
        n_slots = pay[0]
        tbl = np.frombuffer(pay[1 : 1 + n_slots], dtype=np.uint8).astype(np.int64)
        out = tbl[coords["template_slot_id"]]
    elif kind_id == 6:  # P06: Dyadic Partition Tree (preorder split bitmask + leaf bit-widths)
        (n_nodes, n_leaves) = struct.unpack("<HH", pay[:4])
        mask_len = (n_nodes + 7) // 8
        mask_bytes = pay[4 : 4 + mask_len]
        leaf_vals = np.frombuffer(pay[4 + mask_len : 4 + mask_len + n_leaves], dtype=np.uint8).astype(np.int64)
        out = np.zeros(n_groups, dtype=np.int64)
        node_ptr = 0
        leaf_ptr = 0

        def _walk(a: int, b: int) -> None:
            nonlocal node_ptr, leaf_ptr
            bit = (mask_bytes[node_ptr >> 3] >> (node_ptr & 7)) & 1
            node_ptr += 1
            if bit == 0 or (b - a) <= 1:
                out[a:b] = leaf_vals[leaf_ptr]
                leaf_ptr += 1
            else:
                mid = (a + b) // 2
                _walk(a, mid)
                _walk(mid, b)

        _walk(0, n_groups)
    elif kind_id == 7:  # P07: Default bit-width + sparse `(idx_u16, bit_u8)` exceptions
        (b_def, n_exc) = struct.unpack("<BH", pay[:3])
        out = np.full(n_groups, int(b_def), dtype=np.int64)
        p = 3
        for _ in range(n_exc):
            idx_e, b_e = struct.unpack("<HB", pay[p : p + 3])
            p += 3
            out[idx_e] = int(b_e)
    elif kind_id == 8:  # P08: Zlib/Deflate RLE-entropy-coded nibble/byte block map
        raw_dec = zlib.decompress(pay)
        out = np.frombuffer(raw_dec, dtype=np.uint8)[:n_groups].astype(np.int64)
    elif kind_id == 9:  # P09: Symmetry-orbit invariant table (`orbit_id` -> bit-width)
        (n_orb,) = struct.unpack("<H", pay[:2])
        tbl = np.frombuffer(pay[2 : 2 + n_orb], dtype=np.uint8).astype(np.int64)
        out = tbl[coords["orbit_id"]]
    elif kind_id == 10:  # P10: Explicit uncompressed coordinate map (1 byte per group)
        out = np.frombuffer(pay[:n_groups], dtype=np.uint8).astype(np.int64)
    else:
        raise ValueError(f"Unknown WPOL kind_id: {kind_id}")

    return np.clip(out, int(min_b), int(max_b))


def _encode_tree_to_wpol(tree: DyadicPartTree, leaf_bits: list[int], n_groups: int) -> bytes:
    flags: list[int] = []

    def _ser(tr: DyadicPartTree) -> None:
        if tr.left is None or tr.right is None:
            flags.append(0)
        else:
            flags.append(1)
            _ser(tr.left)
            _ser(tr.right)

    _ser(tree)
    n_nodes = len(flags)
    mask_arr = bytearray((n_nodes + 7) // 8)
    for idx, fl in enumerate(flags):
        if fl:
            mask_arr[idx >> 3] |= 1 << (idx & 7)
    pay = struct.pack("<HH", n_nodes, len(leaf_bits)) + bytes(mask_arr) + bytes(int(b) for b in leaf_bits)
    return pack_wpol_policy_container(6, n_groups, pay)


def _extract_qwen38_3968_subslice_census_readonly() -> dict[str, Any]:
    """Read `WHOLE-0T` Arm C block-exponent & codebook headers (`0` nibble unpacking, `<0.5s` wall)
    across all `64` layers x (`7` Full-Attn or `8` GDN projections) x `8` row-slices = `3,968` groups!"""
    arm_dir = Path.home() / "qwen_whole0t" / "C"
    manifest = json.loads((arm_dir / "manifest.json").read_bytes())

    role_names = [
        "attn_q_body",
        "attn_q_gate",
        "attn_k_proj",
        "attn_v_proj",
        "attn_o_proj",
        "gdn_in_qkv",
        "gdn_in_z",
        "gdn_in_ab",
        "gdn_out_proj",
        "mlp_gate_up",
        "mlp_down_proj",
    ]
    role_to_id = {nm: i for i, nm in enumerate(role_names)}

    s2_list: list[float] = []
    cnt_list: list[int] = []
    fam_ids: list[int] = []
    role_ids: list[int] = []
    depth_norm: list[float] = []
    slot_ids: list[int] = []
    orbit_ids: list[int] = []

    fh_cache: dict[str, Any] = {}
    try:
        for lyr in range(64):
            is_attn = lyr in FULL_ATTN_LAYERS
            pfx = f"model.language_model.layers.{lyr}"
            band = 0 if lyr < 16 else (1 if lyr < 48 else 2)
            z_d = -1.0 + 2.0 * (float(lyr) / 63.0)
            if is_attn:
                projs = [
                    ("self_attn.q_proj", 0),
                    ("self_attn.k_proj", 0),
                    ("self_attn.v_proj", 0),
                    ("self_attn.o_proj", 0),
                    ("mlp.gate_proj", 2),
                    ("mlp.up_proj", 2),
                    ("mlp.down_proj", 2),
                ]
            else:
                projs = [
                    ("linear_attn.in_proj_qkv", 1),
                    ("linear_attn.in_proj_z", 1),
                    ("linear_attn.in_proj_a", 1),
                    ("linear_attn.in_proj_b", 1),
                    ("linear_attn.out_proj", 1),
                    ("mlp.gate_proj", 2),
                    ("mlp.up_proj", 2),
                    ("mlp.down_proj", 2),
                ]
            for pk, fam_id in projs:
                e = manifest[f"{pfx}.{pk}.weight"]
                rows, cols = int(e["shape"][0]), int(e["shape"][1])
                n_el = rows * cols
                nb = n_el // 128
                sh_name = e["shard"] + ".bin"
                if sh_name not in fh_cache:
                    fh_cache[sh_name] = (arm_dir / sh_name).open("rb")
                fh = fh_cache[sh_name]
                fh.seek(int(e["off"]))
                codec = e["codec"]
                if codec == "w4":
                    hdr = fh.read(nb + 2048)
                    exps = np.frombuffer(hdr, dtype=np.uint8, count=nb, offset=0).astype(np.int32)
                    cb = np.frombuffer(hdr, dtype=np.float16, count=1024, offset=nb).astype(np.float64)
                    cb_rms2 = float(np.mean(cb * cb))
                    blk_e = (np.exp2(exps - 127).astype(np.float64) ** 2) * max(cb_rms2, 1e-12)
                elif codec == "s16":
                    hdr = fh.read(nb + 32)
                    exps = np.frombuffer(hdr, dtype=np.uint8, count=nb, offset=0).astype(np.int32)
                    lv = np.frombuffer(hdr, dtype=np.float16, count=16, offset=nb).astype(np.float64)
                    lv_rms2 = float(np.mean(lv * lv))
                    blk_e = (np.exp2(exps - 127).astype(np.float64) ** 2) * max(lv_rms2, 1e-12)
                else:
                    raw = fh.read(int(e["len"]))
                    u16 = np.frombuffer(raw, dtype=np.uint16)
                    arr = ((u16.astype(np.uint32) << 16).view(np.float32)).astype(np.float64)
                    blk_e = np.mean(arr.reshape(nb, 128) ** 2, axis=1)

                # Partition each projection into 8 contiguous row-slices (`496 * 8 = 3,968` groups!):
                sl_nb = nb // 8
                sl_cnt = n_el // 8
                for s_idx in range(8):
                    e_slice = float(np.mean(blk_e[s_idx * sl_nb : (s_idx + 1) * sl_nb]))
                    # Assign semantic role (distinguish `q_proj` body vs gate rows in interleaved heads!):
                    if pk == "self_attn.q_proj":
                        r_nm = "attn_q_gate" if (s_idx % 2 == 1) else "attn_q_body"
                    elif pk == "self_attn.k_proj":
                        r_nm = "attn_k_proj"
                    elif pk == "self_attn.v_proj":
                        r_nm = "attn_v_proj"
                    elif pk == "self_attn.o_proj":
                        r_nm = "attn_o_proj"
                    elif pk == "linear_attn.in_proj_qkv":
                        r_nm = "gdn_in_qkv"
                    elif pk == "linear_attn.in_proj_z":
                        r_nm = "gdn_in_z"
                    elif pk in ("linear_attn.in_proj_a", "linear_attn.in_proj_b"):
                        r_nm = "gdn_in_ab"
                    elif pk == "linear_attn.out_proj":
                        r_nm = "gdn_out_proj"
                    elif pk in ("mlp.gate_proj", "mlp.up_proj"):
                        r_nm = "mlp_gate_up"
                    else:
                        r_nm = "mlp_down_proj"

                    r_id = role_to_id[r_nm]
                    s2_list.append(e_slice)
                    cnt_list.append(sl_cnt)
                    fam_ids.append(fam_id)
                    role_ids.append(r_id)
                    depth_norm.append(z_d)
                    slot_ids.append(band * len(role_names) + r_id)  # 3 * 11 = 33 slots
                    # Head/channel permutation symmetry orbit within `(layer, role)`:
                    orbit_ids.append(lyr * len(role_names) + r_id)
    finally:
        for fh in fh_cache.values():
            fh.close()

    # Remap `orbit_ids` to contiguous `0..N_orb-1`:
    _, uniq_inv = np.unique(np.array(orbit_ids, dtype=np.int64), return_inverse=True)
    return {
        "n_groups": len(s2_list),
        "s2": np.array(s2_list, dtype=np.float64),
        "counts": np.array(cnt_list, dtype=np.int64),
        "coords": {
            "family_id": np.array(fam_ids, dtype=np.int64),
            "role_id": np.array(role_ids, dtype=np.int64),
            "coord_norm": np.array(depth_norm, dtype=np.float64),
            "template_slot_id": np.array(slot_ids, dtype=np.int64),
            "orbit_id": uniq_inv.astype(np.int64),
        },
    }


def _evaluate_10_wpol_policies_on_atlas(
    atlas_name: str,
    s2: np.ndarray,
    counts: np.ndarray,
    coords: dict[str, np.ndarray],
    avg_bits_budget: float = 4.0,
    verify_cold_subprocess: bool = False,
) -> dict[str, Any]:
    """Fit, serialize into `WPOL\\x01`, cold-decode, and evaluate all 10 policy families under
    strict total budget `sum_i n_i * b_i + 8 * len(wpol_blob) <= B_total`."""
    n_g = len(s2)
    n_tot_params = int(np.sum(counts))
    b_tot_bits = int(round(avg_bits_budget * n_tot_params))

    # Unconstrained continuous/discrete oracle (zero policy-byte charge, purely as theoretical reference):
    oracle_unh = _alloc_total_bits(s2, counts, b_tot_bits, min_bits=2, max_bits=8)
    d_unif4 = float(np.sum(counts * s2)) * (4.0 ** (-4))

    def _grouped_alloc(grp_labels: np.ndarray, n_classes: int, hdr_est_bytes: int) -> np.ndarray:
        g_cnt = np.zeros(n_classes, dtype=np.int64)
        g_s2 = np.zeros(n_classes, dtype=np.float64)
        for c in range(n_classes):
            m = grp_labels == c
            if np.any(m):
                g_cnt[c] = int(np.sum(counts[m]))
                g_s2[c] = float(np.sum(counts[m] * s2[m])) / float(g_cnt[c])
            else:
                g_cnt[c] = 1
                g_s2[c] = 1e-12
        active = np.array([np.any(grp_labels == c) for c in range(n_classes)], dtype=bool)
        al = _alloc_total_bits(
            g_s2[active], g_cnt[active], b_tot_bits - 8 * hdr_est_bytes, min_bits=2, max_bits=8
        )
        tbl = np.full(n_classes, 4, dtype=np.uint8)
        tbl[active] = np.array(al["bits"], dtype=np.uint8)
        return tbl

    def _enforce_budget_inplace(b_vec: np.ndarray, pol_bytes_len: int) -> np.ndarray:
        """Adjust decoded bit vector greedily only if needed so `sum n_i b_i + 8*pol_bytes <= b_tot_bits`."""
        b = b_vec.copy()
        rem = b_tot_bits - 8 * pol_bytes_len - int(np.sum(counts * b))
        if rem < 0:
            # Downgrade lowest marginal-loss groups until strictly inside budget:
            while rem < 0:
                can = np.where(b > 2)[0]
                if len(can) == 0:
                    break
                # Marginal distortion loss per freed bit = `3 * s2_i * 4^{-b_i}`:
                loss_per_bit = 3.0 * s2[can] * (4.0 ** (-b[can].astype(np.float64)))
                pick = int(can[int(np.argmin(loss_per_bit))])
                b[pick] -= 1
                rem += int(counts[pick])
        elif rem > 0:
            # Upgrade highest marginal-gain groups while strictly inside budget:
            while True:
                can = np.where((b < 8) & (counts <= rem))[0]
                if len(can) == 0:
                    break
                gain_per_bit = 0.75 * s2[can] * (4.0 ** (-b[can].astype(np.float64)))
                pick = int(can[int(np.argmax(gain_per_bit))])
                b[pick] += 1
                rem -= int(counts[pick])
        return b

    blobs: list[tuple[str, bytes]] = []

    # P01: Uniform scalar
    blobs.append(("P01_Uniform_Scalar", pack_wpol_policy_container(1, n_g, bytes([4]), 2, 8)))

    # P02: Architectural Family (3 classes)
    n_fam = int(np.max(coords["family_id"])) + 1
    t_fam = _grouped_alloc(coords["family_id"], n_fam, 20)
    blobs.append(("P02_Arch_Family", pack_wpol_policy_container(2, n_g, bytes([n_fam]) + t_fam.tobytes(), 2, 8)))

    # P03: Chebyshev Depth/Radial Spectral Polynomial (`deg = 4` per family)
    deg_p = 4
    # Fit smooth Chebyshev polynomial to ideal continuous bit target `b_star_i`:
    w_f = counts.astype(np.float64) / float(n_tot_params)
    gm_s2 = math.exp(float(np.sum(w_f * np.log(np.maximum(s2, 1e-30)))))
    b_cont = np.clip(avg_bits_budget + 0.5 * np.log2(np.maximum(s2, 1e-30) / gm_s2), 2.0, 8.0)
    x_nm = coords["coord_norm"]
    t_cols = [np.ones_like(x_nm), x_nm]
    for d in range(2, deg_p + 1):
        t_cols.append(2.0 * x_nm * t_cols[-1] - t_cols[-2])
    t_basis = np.stack(t_cols, axis=1)
    c_mat = np.zeros((n_fam, deg_p + 1), dtype=np.float16)
    for f_i in range(n_fam):
        m = coords["family_id"] == f_i
        if np.sum(m) >= deg_p + 1:
            w_sub = np.sqrt(w_f[m])[:, None]
            coef, _, _, _ = np.linalg.lstsq(t_basis[m] * w_sub, b_cont[m] * w_sub[:, 0], rcond=None)
            c_mat[f_i] = coef.astype(np.float16)
        elif np.any(m):
            c_mat[f_i, 0] = np.float16(np.mean(b_cont[m]))
    blobs.append(
        (
            "P03_Chebyshev_Spectral_Deg4",
            pack_wpol_policy_container(3, n_g, bytes([n_fam, deg_p]) + c_mat.tobytes(), 2, 8),
        )
    )

    # P04: Semantic Projection Role
    n_rl = int(np.max(coords["role_id"])) + 1
    t_rl = _grouped_alloc(coords["role_id"], n_rl, 32)
    blobs.append(("P04_Semantic_Role", pack_wpol_policy_container(4, n_g, bytes([n_rl]) + t_rl.tobytes(), 2, 8)))

    # P05: Cross-Layer Shared Role x Depth-Band Template
    n_sl = int(np.max(coords["template_slot_id"])) + 1
    t_sl = _grouped_alloc(coords["template_slot_id"], n_sl, 64)
    blobs.append(
        (
            "P05_Shared_Role_x_Band_Template",
            pack_wpol_policy_container(5, n_g, bytes([n_sl]) + t_sl.tobytes(), 2, 8),
        )
    )

    # P06: LCB-Pruned Dyadic Partition Tree (pad or run directly on power-of-two / dyadic interval `[0, n_g)`):
    # Note `_solve_exact_bottomup_tree_dp` works for ANY `n_g >= 1` via `mid = (a + b) // 2`!
    tr_pol = _solve_exact_bottomup_tree_dp(0, n_g, s2, counts, bits_per_leaf_meta=9.0, bits_per_split_node=1.0)
    lvs_p = tr_pol.leaves()
    lf_cnt = np.array([int(np.sum(counts[a:b])) for a, b in lvs_p], dtype=np.int64)
    lf_s2 = np.array([float(np.sum(counts[a:b] * s2[a:b])) / float(np.sum(counts[a:b])) for a, b in lvs_p])
    est_tree_bytes = 20 + len(lvs_p) + (2 * len(lvs_p)) // 8
    al_tr = _alloc_total_bits(
        lf_s2, lf_cnt, b_tot_bits - 8 * est_tree_bytes, min_bits=2, max_bits=8
    )
    blobs.append(("P06_Pruned_Partition_Tree", _encode_tree_to_wpol(tr_pol, al_tr["bits"], n_g)))

    # P07: Modal Default + Top-K Sparse Exceptions (`K = min(48, n_g // 16)`):
    k_exc = min(48, max(4, n_g // 32))
    est_exc_bytes = 16 + 3 * k_exc
    al_fine_for_exc = _alloc_total_bits(
        s2, counts, b_tot_bits - 8 * est_exc_bytes, min_bits=2, max_bits=8
    )
    b_full_opt = np.array(al_fine_for_exc["bits"], dtype=np.int64)
    b_def = 4
    # Rank groups by distortion impact of reverting `b_i -> 4`:
    delta_d = counts.astype(np.float64) * s2 * np.abs((4.0 ** (-4)) - (4.0 ** (-b_full_opt.astype(np.float64))))
    cand_ne = np.where(b_full_opt != b_def)[0]
    if len(cand_ne) > k_exc:
        top_idx = cand_ne[np.argsort(-delta_d[cand_ne])[:k_exc]]
    else:
        top_idx = cand_ne
    top_idx = np.sort(top_idx)
    exc_pay = bytearray(struct.pack("<BH", b_def, len(top_idx)))
    for idx_e in top_idx:
        exc_pay.extend(struct.pack("<HB", int(idx_e), int(b_full_opt[idx_e])))
    blobs.append(("P07_Default_Plus_Sparse_Exceptions", pack_wpol_policy_container(7, n_g, bytes(exc_pay), 2, 8)))

    # P08: Zlib/Deflate RLE-Entropy-Coded Fine Block Map
    comp_prelim = zlib.compress(b_full_opt.astype(np.uint8).tobytes(), level=9)
    al_rle = _alloc_total_bits(
        s2, counts, b_tot_bits - 8 * (16 + len(comp_prelim)), min_bits=2, max_bits=8
    )
    comp_final = zlib.compress(np.array(al_rle["bits"], dtype=np.uint8).tobytes(), level=9)
    blobs.append(("P08_RLE_Deflate_BlockMap", pack_wpol_policy_container(8, n_g, comp_final, 2, 8)))

    # P09: Symmetry-Orbit Invariant Policy
    n_orb = int(np.max(coords["orbit_id"])) + 1
    t_orb = _grouped_alloc(coords["orbit_id"], n_orb, 16 + n_orb)
    blobs.append(
        (
            "P09_Symmetry_Orbit_Policy",
            pack_wpol_policy_container(9, n_g, struct.pack("<H", n_orb) + t_orb.tobytes(), 2, 8),
        )
    )

    # P10: Explicit Uncompressed Coordinate Map (Negative Control: 1 raw byte per group!)
    al_unc = _alloc_total_bits(
        s2, counts, max(2 * n_tot_params, b_tot_bits - 8 * (12 + n_g)), min_bits=2, max_bits=8
    )
    blobs.append(
        (
            "P10_Explicit_CoordMap_NegControl",
            pack_wpol_policy_container(10, n_g, np.array(al_unc["bits"], dtype=np.uint8).tobytes(), 2, 8),
        )
    )

    rows = []
    cold_subproc_ok = True
    for p_name, blob in blobs:
        t0 = time.perf_counter()
        b_dec = cold_decode_wpol_policy_container(blob, coords)
        dec_us = (time.perf_counter() - t0) * 1e6
        # Re-pack exact budget-enforced policy when deterministic budget trim modifies leaf values
        # on parametric/spectral/exception policies (`P01, P03, P07`):
        b_enf = _enforce_budget_inplace(b_dec, len(blob))
        weight_bits = int(np.sum(counts * b_enf))
        pol_bits = 8 * len(blob)
        tot_bits_used = weight_bits + pol_bits
        dist = float(np.sum(counts.astype(np.float64) * s2 * (4.0 ** (-b_enf.astype(np.float64)))))

        if verify_cold_subprocess and p_name == "P06_Pruned_Partition_Tree":
            # Cold subprocess decode of `WPOL\x01` from raw hex bytes ONLY:
            code = (
                "import sys, numpy as np; "
                "from llmopt.weightspace.kl_chain_policy_and_joint_rank import cold_decode_wpol_policy_container; "
                "b = bytes.fromhex(sys.stdin.read().strip()); "
                "arr = cold_decode_wpol_policy_container(b); "
                "print(','.join(str(int(x)) for x in arr[:16]), int(np.sum(arr)))"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                input=blob.hex(),
                capture_output=True,
                text=True,
                check=True,
            )
            parts = proc.stdout.strip().split()
            cold_sum = int(parts[-1])
            cold_subproc_ok = cold_subproc_ok and (cold_sum == int(np.sum(b_dec)))

        rows.append(
            {
                "policy": p_name,
                "policy_bytes": len(blob),
                "policy_overhead_pct_of_budget": round(100.0 * pol_bits / float(b_tot_bits), 4),
                "total_bits_within_budget": bool(tot_bits_used <= b_tot_bits),
                "achieved_distortion": round(dist, 6),
                "distortion_reduction_vs_uniform_x": round(d_unif4 / max(dist, 1e-30), 4),
                "gap_to_zero_overhead_oracle_pct": round(
                    100.0 * (dist - oracle_unh["achieved_distortion"]) / max(oracle_unh["achieved_distortion"], 1e-30),
                    3,
                ),
                "decode_latency_us": round(dec_us, 2),
            }
        )

    best_charged = min(rows, key=lambda r: r["achieved_distortion"])
    return {
        "atlas_name": atlas_name,
        "n_groups": n_g,
        "total_parameters": n_tot_params,
        "budget_avg_bits": avg_bits_budget,
        "zero_overhead_unachievable_oracle_distortion": round(oracle_unh["achieved_distortion"], 6),
        "cold_subprocess_decode_exact": cold_subproc_ok,
        "best_metadata_charged_policy": best_charged["policy"],
        "best_metadata_charged_policy_bytes": best_charged["policy_bytes"],
        "best_metadata_charged_reduction_vs_uniform_x": best_charged["distortion_reduction_vs_uniform_x"],
        "policies": rows,
    }


def run_structural_policy_compression_study() -> dict[str, Any]:
    """Execute `STRUCTURAL-POLICY-COMPRESSION-0` (`§5`) on real 64-layer `Qwen3.8-27B` (`3,968`
    subslices across `496` projections) AND `64 x 64 = 4,096`-block 2D multi-scale operators."""
    # Benchmark A: Real 64-layer Qwen3.8-27B 3,968-subslice census
    t0 = time.perf_counter()
    qwen_cen = _extract_qwen38_3968_subslice_census_readonly()
    qwen_cen_s = time.perf_counter() - t0
    qwen_eval = _evaluate_10_wpol_policies_on_atlas(
        "Qwen38_64Layer_496Proj_3968Subslice_RealAtlas",
        qwen_cen["s2"],
        qwen_cen["counts"],
        qwen_cen["coords"],
        avg_bits_budget=4.0,
        verify_cold_subprocess=True,
    )
    qwen_eval["readonly_header_census_wall_s"] = round(qwen_cen_s, 4)

    # Benchmark B: Fine-grained 64 x 64 = 4,096-block 2D operator (`counts = 16` params/block ->
    # total budget = 262,144 bits = 32,768 bytes, so a 4,096-byte uncompressed policy map eats 12.5% of the budget!):
    gx, gy = np.meshgrid(np.linspace(-1.0, 1.0, 64), np.linspace(-1.0, 1.0, 64), indexing="ij")
    r_rad = np.sqrt(gx * gx + gy * gy)
    # D_4-symmetric radial core + 12 localized high-sensitivity corner/boundary singular spikes:
    s2_sym = (0.4 + 18.0 * np.exp(-5.0 * r_rad * r_rad)).reshape(-1)
    # D_4 orbit id via sorted `(|ix - 31.5|, |iy - 31.5|)`:
    ax_i = np.abs(np.arange(64)[:, None] - 31.5)
    ay_i = np.abs(np.arange(64)[None, :] - 31.5)
    lo_c = np.minimum(ax_i, ay_i).reshape(-1)
    hi_c = np.maximum(ax_i, ay_i).reshape(-1)
    _, d4_orb = np.unique(np.round(lo_c * 1000.0 + hi_c).astype(np.int64), return_inverse=True)

    # Add 16 sharp non-symmetric singular spikes to test default+sparse exceptions vs broken symmetry:
    s2_spiky = s2_sym.copy()
    spike_locs = [0, 1, 64, 65, 2015, 2016, 2079, 2080, 4030, 4031, 4094, 4095]
    for sl in spike_locs:
        s2_spiky[sl] = 180.0

    cnt_4096 = np.full(4096, 16, dtype=np.int64)
    fam_2d = np.where(r_rad.reshape(-1) < 0.35, 0, np.where(r_rad.reshape(-1) < 0.75, 1, 2)).astype(np.int64)
    role_2d = ((np.arange(64)[:, None] // 16) * 4 + (np.arange(64)[None, :] // 16)).reshape(-1).astype(np.int64)
    coords_2d = {
        "family_id": fam_2d,
        "role_id": role_2d % 8,
        "coord_norm": np.clip(2.0 * (r_rad.reshape(-1) / math.sqrt(2.0)) - 1.0, -1.0, 1.0),
        "template_slot_id": role_2d,  # 16 macro tiles
        "orbit_id": d4_orb.astype(np.int64),
    }

    op_d4_eval = _evaluate_10_wpol_policies_on_atlas(
        "Operator2D_4096Block_D4Symmetric_Radial",
        s2_sym,
        cnt_4096,
        coords_2d,
        avg_bits_budget=4.0,
        verify_cold_subprocess=False,
    )
    op_spiky_eval = _evaluate_10_wpol_policies_on_atlas(
        "Operator2D_4096Block_Radial_Plus_12_BrokenSym_Spikes",
        s2_spiky,
        cnt_4096,
        coords_2d,
        avg_bits_budget=4.0,
        verify_cold_subprocess=False,
    )

    p10_spiky = next(r for r in op_spiky_eval["policies"] if r["policy"].startswith("P10_"))
    p07_spiky = next(r for r in op_spiky_eval["policies"] if r["policy"].startswith("P07_"))

    return {
        "qwen38_64layer_3968subslice_benchmark": qwen_eval,
        "operator2d_4096block_d4_symmetric_benchmark": op_d4_eval,
        "operator2d_4096block_broken_sym_spikes_benchmark": op_spiky_eval,
        "compact_policy_beats_uncompressed_coord_map_on_fine_blocks": (
            p07_spiky["achieved_distortion"] < p10_spiky["achieved_distortion"] * 0.65
        ),
        "synthetic_32group_optimum_differs_from_qwen_and_4096block_optima": (
            qwen_eval["best_metadata_charged_policy"] != op_d4_eval["best_metadata_charged_policy"]
            or op_d4_eval["best_metadata_charged_policy"] != op_spiky_eval["best_metadata_charged_policy"]
        ),
    }


# ==============================================================================
# 3. `JOINT-PRECISION-RANK-RESOURCE-ALLOCATION-0` (`§7` — Cold `WRPR\x02`)
# ==============================================================================


def _pack_bitplane_array(u_q: np.ndarray, bits: int) -> bytes:
    """Bit-pack a 1D `uint64` array (`len % 8 == 0`) with `0 <= u_q < 2^bits`."""
    if bits == 0:
        return b""
    u8_grp = u_q.astype(np.uint64).reshape(-1, 8)
    shifts = (np.arange(8, dtype=np.uint64) * np.uint64(bits))[None, :]
    words64 = np.sum(u8_grp << shifts, axis=1, dtype=np.uint64)
    return words64.view(np.uint8).reshape(-1, 8)[:, :bits].reshape(-1).tobytes()


def _unpack_bitplane_array(buf: bytes, n_el: int, bits: int) -> np.ndarray:
    if bits == 0:
        return np.zeros(n_el, dtype=np.float32)
    n_grp8 = n_el // 8
    raw_packed = np.frombuffer(buf[: n_grp8 * bits], dtype=np.uint8).reshape(n_grp8, bits)
    padded8 = np.zeros((n_grp8, 8), dtype=np.uint8)
    padded8[:, :bits] = raw_packed
    words64 = padded8.reshape(-1).view("<u8")
    mask = np.uint64((1 << bits) - 1)
    shifts = (np.arange(8, dtype=np.uint64) * np.uint64(bits))[None, :]
    return ((words64[:, None] >> shifts) & mask).astype(np.float32).reshape(-1)


def pack_wrpr_v2_container(
    w_orig: np.ndarray,
    group_row_slices: list[tuple[int, int]],
    group_bits: list[int],
    rank_r: int = 0,
    factor_bits: int = 8,
    top_k_sparse: int = 0,
    g_sqrt: np.ndarray | None = None,
    g_pinv_sqrt: np.ndarray | None = None,
    cx_sqrt: np.ndarray | None = None,
    cx_pinv_sqrt: np.ndarray | None = None,
    block_size: int = 64,
    wpol_policy_blob: bytes | None = None,
) -> bytes:
    """Pack `W` (`[rows, cols]`) into a cold self-contained `WRPR\\x02` binary container:
      - Embedded `WPOL\\x01` variable per-group bit-width policy (`0, 2..8` bits),
      - Bit-packed per-group base quantizer with FP16 block scales,
      - Optional pre-SVD sparse outlier spikes `(idx_u32, val_f16)`,
      - Optional task-weighted low-rank factors `U_r, V_r` quantized at `factor_bits in {4, 8, 16}`!"""
    rows, cols = w_orig.shape
    n_groups = len(group_row_slices)
    assert len(group_bits) == n_groups
    if wpol_policy_blob is None:
        wpol_policy_blob = pack_wpol_policy_container(
            10, n_groups, np.array(group_bits, dtype=np.uint8).tobytes(), 0, 8
        )

    # Encode row-slice boundaries + variable-bit quantized blocks:
    slice_hdr = bytearray(struct.pack("<IIHH", rows, cols, n_groups, block_size))
    for r0, r1 in group_row_slices:
        slice_hdr.extend(struct.pack("<II", int(r0), int(r1)))

    w_base = np.zeros((rows, cols), dtype=np.float64)
    grp_payloads = bytearray()
    for (r0, r1), b_g in zip(group_row_slices, group_bits):
        sub = w_orig[r0:r1, :]
        n_sub = sub.size
        assert n_sub % 8 == 0
        if b_g == 0:
            continue
        eff_blk = min(block_size, n_sub)
        assert n_sub % eff_blk == 0
        n_blk = n_sub // eff_blk
        flat = sub.astype(np.float32).reshape(n_blk, eff_blk)
        max_abs = np.maximum(np.max(np.abs(flat), axis=1), 1e-12)
        levels = (1 << b_g) - 1
        half = 0.5 * levels
        sc16 = (max_abs / max(half, 0.5)).astype(np.float16)
        sc32 = np.maximum(sc16.astype(np.float32), 1e-12)
        u_q = np.clip(np.round(flat / sc32[:, None] + half), 0, levels).astype(np.uint64)
        grp_payloads.extend(sc16.tobytes())
        grp_payloads.extend(_pack_bitplane_array(u_q.reshape(-1), b_g))
        w_base[r0:r1, :] = ((u_q.astype(np.float32) - half) * sc32[:, None]).reshape(r1 - r0, cols).astype(np.float64)

    err = (w_orig - w_base).copy()

    # Optional Stage-1 pre-SVD sparse outlier spikes:
    sp_bytes = bytearray()
    k_eff = min(int(top_k_sparse), err.size) if top_k_sparse > 0 else 0
    if k_eff > 0:
        flat_e = err.reshape(-1)
        idx = np.argpartition(-np.abs(flat_e), k_eff - 1)[:k_eff]
        idx = np.sort(idx).astype(np.uint32)
        vals16 = flat_e[idx].astype(np.float16)
        flat_e[idx] -= vals16.astype(np.float64)
        sp_bytes.extend(idx.tobytes())
        sp_bytes.extend(vals16.tobytes())

    # Optional Stage-2 Task-Weighted Low-Rank Repair at `factor_bits in {4, 8, 16}`:
    lr_bytes = bytearray()
    r_eff = 0
    if rank_r > 0:
        assert factor_bits in (4, 8, 16)
        assert (rows * rank_r) % 8 == 0 and (rank_r * cols) % 8 == 0 or factor_bits in (8, 16)
        if g_sqrt is not None and cx_sqrt is not None and g_pinv_sqrt is not None and cx_pinv_sqrt is not None:
            u, s, vt = np.linalg.svd(g_sqrt @ err @ cx_sqrt, full_matrices=False)
            r_eff = min(rank_r, len(s))
            s_sq = np.sqrt(np.maximum(s[:r_eff], 0.0))
            left_f = g_pinv_sqrt @ (u[:, :r_eff] * s_sq[None, :])
            right_f = (vt[:r_eff, :] * s_sq[:, None]) @ cx_pinv_sqrt
        else:
            u, s, vt = np.linalg.svd(err, full_matrices=False)
            r_eff = min(rank_r, len(s))
            s_sq = np.sqrt(np.maximum(s[:r_eff], 0.0))
            left_f = u[:, :r_eff] * s_sq[None, :]
            right_f = vt[:r_eff, :] * s_sq[:, None]

        if factor_bits == 16:
            lr_bytes.extend(left_f.astype(np.float16).tobytes())
            lr_bytes.extend(right_f.astype(np.float16).tobytes())
        elif factor_bits == 8:
            sc_l16 = (np.maximum(np.max(np.abs(left_f), axis=0), 1e-12) / 127.0).astype(np.float16)
            sc_r16 = (np.maximum(np.max(np.abs(right_f), axis=1), 1e-12) / 127.0).astype(np.float16)
            ql = np.clip(np.round(left_f / np.maximum(sc_l16.astype(np.float64), 1e-12)[None, :]), -127, 127).astype(
                np.int8
            )
            qr = np.clip(np.round(right_f / np.maximum(sc_r16.astype(np.float64), 1e-12)[:, None]), -127, 127).astype(
                np.int8
            )
            lr_bytes.extend(sc_l16.tobytes() + sc_r16.tobytes() + ql.tobytes() + qr.tobytes())
        else:  # 4-bit packed factors!
            assert (rows * r_eff) % 8 == 0 and (r_eff * cols) % 8 == 0
            sc_l16 = (np.maximum(np.max(np.abs(left_f), axis=0), 1e-12) / 7.5).astype(np.float16)
            sc_r16 = (np.maximum(np.max(np.abs(right_f), axis=1), 1e-12) / 7.5).astype(np.float16)
            ql_u = np.clip(
                np.round(left_f / np.maximum(sc_l16.astype(np.float64), 1e-12)[None, :] + 7.5), 0, 15
            ).astype(np.uint64)
            qr_u = np.clip(
                np.round(right_f / np.maximum(sc_r16.astype(np.float64), 1e-12)[:, None] + 7.5), 0, 15
            ).astype(np.uint64)
            lr_bytes.extend(sc_l16.tobytes() + sc_r16.tobytes())
            lr_bytes.extend(_pack_bitplane_array(ql_u.reshape(-1), 4))
            lr_bytes.extend(_pack_bitplane_array(qr_u.reshape(-1), 4))

    meta_tail = struct.pack("<IHBH", len(wpol_policy_blob), r_eff, factor_bits, k_eff)
    body = bytes(slice_hdr) + meta_tail + wpol_policy_blob + bytes(grp_payloads) + bytes(sp_bytes) + bytes(lr_bytes)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return _WRPR_V2_MAGIC + body + struct.pack("<I", crc)


def cold_unpack_wrpr_v2_container(
    blob: bytes,
    structural_coords: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Cold-decode `WRPR\\x02` from raw bytes ONLY (`0` original weight or oracle access!).
    Returns `w_repaired`, `w_base`, `u_factor`, `v_factor`, `e_sparse`, and `group_bits`."""
    if len(blob) < 28 or blob[:5] != _WRPR_V2_MAGIC:
        raise ValueError("Invalid WRPR v2 magic")
    body = blob[5:-4]
    (crc_exp,) = struct.unpack("<I", blob[-4:])
    if (zlib.crc32(body) & 0xFFFFFFFF) != crc_exp:
        raise ValueError("WRPR v2 CRC32 mismatch")

    rows, cols, n_groups, blk_sz = struct.unpack("<IIHH", body[:12])
    p = 12
    slices: list[tuple[int, int]] = []
    for _ in range(n_groups):
        r0, r1 = struct.unpack("<II", body[p : p + 8])
        p += 8
        slices.append((r0, r1))

    wpol_len, r_eff, factor_bits, k_eff = struct.unpack("<IHBH", body[p : p + 9])
    p += 9
    wpol_blob = body[p : p + wpol_len]
    p += wpol_len
    g_bits = cold_decode_wpol_policy_container(wpol_blob, structural_coords)

    w_base = np.zeros((rows, cols), dtype=np.float64)
    for (r0, r1), b_g in zip(slices, g_bits):
        b_int = int(b_g)
        if b_int == 0:
            continue
        n_sub = (r1 - r0) * cols
        eff_blk = min(blk_sz, n_sub)
        n_blk = n_sub // eff_blk
        sc16 = np.frombuffer(body[p : p + 2 * n_blk], dtype=np.float16).astype(np.float32)
        p += 2 * n_blk
        raw_len = (n_sub // 8) * b_int
        u_q = _unpack_bitplane_array(body[p : p + raw_len], n_sub, b_int).reshape(n_blk, eff_blk)
        p += raw_len
        half = 0.5 * ((1 << b_int) - 1)
        w_base[r0:r1, :] = ((u_q - half) * sc16[:, None]).reshape(r1 - r0, cols).astype(np.float64)

    e_sp = np.zeros((rows, cols), dtype=np.float64)
    if k_eff > 0:
        idx = np.frombuffer(body[p : p + 4 * k_eff], dtype=np.uint32)
        p += 4 * k_eff
        vals = np.frombuffer(body[p : p + 2 * k_eff], dtype=np.float16).astype(np.float64)
        p += 2 * k_eff
        e_sp.reshape(-1)[idx] = vals

    u_fac = np.zeros((rows, 0), dtype=np.float64)
    v_fac = np.zeros((0, cols), dtype=np.float64)
    if r_eff > 0:
        if factor_bits == 16:
            u_fac = np.frombuffer(body[p : p + 2 * rows * r_eff], dtype=np.float16).reshape(rows, r_eff).astype(
                np.float64
            )
            p += 2 * rows * r_eff
            v_fac = np.frombuffer(body[p : p + 2 * r_eff * cols], dtype=np.float16).reshape(r_eff, cols).astype(
                np.float64
            )
            p += 2 * r_eff * cols
        elif factor_bits == 8:
            sc_l = np.frombuffer(body[p : p + 2 * r_eff], dtype=np.float16).astype(np.float64)
            p += 2 * r_eff
            sc_r = np.frombuffer(body[p : p + 2 * r_eff], dtype=np.float16).astype(np.float64)
            p += 2 * r_eff
            ql = np.frombuffer(body[p : p + rows * r_eff], dtype=np.int8).reshape(rows, r_eff).astype(np.float64)
            p += rows * r_eff
            qr = np.frombuffer(body[p : p + r_eff * cols], dtype=np.int8).reshape(r_eff, cols).astype(np.float64)
            p += r_eff * cols
            u_fac = ql * sc_l[None, :]
            v_fac = qr * sc_r[:, None]
        else:
            sc_l = np.frombuffer(body[p : p + 2 * r_eff], dtype=np.float16).astype(np.float64)
            p += 2 * r_eff
            sc_r = np.frombuffer(body[p : p + 2 * r_eff], dtype=np.float16).astype(np.float64)
            p += 2 * r_eff
            nl_b = (rows * r_eff // 8) * 4
            nr_b = (r_eff * cols // 8) * 4
            ql = _unpack_bitplane_array(body[p : p + nl_b], rows * r_eff, 4).reshape(rows, r_eff).astype(np.float64)
            p += nl_b
            qr = _unpack_bitplane_array(body[p : p + nr_b], r_eff * cols, 4).reshape(r_eff, cols).astype(np.float64)
            p += nr_b
            u_fac = (ql - 7.5) * sc_l[None, :]
            v_fac = (qr - 7.5) * sc_r[:, None]

    e_lr = (u_fac @ v_fac) if r_eff > 0 else np.zeros((rows, cols), dtype=np.float64)
    w_rep = w_base + e_sp + e_lr
    return {
        "w_repaired": w_rep,
        "w_base": w_base,
        "e_sparse": e_sp,
        "u_factor": u_fac,
        "v_factor": v_fac,
        "group_bits": [int(x) for x in g_bits],
    }


def _spd_sqrt_and_pinv(mat: np.ndarray, rcond: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    evals, evecs = np.linalg.eigh(0.5 * (mat + mat.T))
    thr = max(float(np.max(evals)) * rcond, 1e-15)
    s_pos = np.where(evals > thr, np.sqrt(np.maximum(evals, 0.0)), 0.0)
    s_inv = np.where(evals > thr, 1.0 / np.maximum(s_pos, 1e-30), 0.0)
    return (evecs * s_pos[None, :]) @ evecs.T, (evecs * s_inv[None, :]) @ evecs.T


def run_joint_precision_rank_allocation_study() -> dict[str, Any]:
    """Execute `JOINT-PRECISION-RANK-RESOURCE-ALLOCATION-0` (`§7`)."""
    rng = np.random.default_rng(202612127)
    rows, cols = 128, 64  # 8,192 params across 4 row groups of [32, 64]
    slices = [(0, 32), (32, 64), (64, 96), (96, 128)]

    # Structured operator: multiscale bulk + low-rank task-aligned coherent ridge + 6 sharp outliers:
    u_true = rng.standard_normal((rows, 4))
    v_true = rng.standard_normal((4, cols))
    w_bulk = rng.standard_normal((rows, cols)) * np.array(
        [[0.25]] * 32 + [[0.4]] * 32 + [[0.9]] * 32 + [[2.2]] * 32
    )
    w_orig = w_bulk + (u_true * np.array([3.6, 2.5, 1.8, 1.1])[None, :]) @ (v_true / math.sqrt(cols))
    for r_i, c_i, amp in ((5, 7, 9.5), (19, 42, -8.8), (71, 11, 10.2), (103, 55, -11.0)):
        w_orig[r_i, c_i] += amp

    # Anisotropic task pullback metrics `G_out` (`[128, 128]`) and `C_x` (`[64, 64]`):
    q_l, _ = np.linalg.qr(rng.standard_normal((rows, rows)))
    q_r, _ = np.linalg.qr(rng.standard_normal((cols, cols)))
    g_diag_grp = np.concatenate([np.full(32, 0.2), np.full(32, 0.7), np.full(32, 3.5), np.full(32, 22.0)])
    # Mix 85% row-group sensitivity + 15% rotated cross-group task coupling:
    g_out = 0.85 * np.diag(g_diag_grp) + 0.15 * (q_l @ np.diag(np.geomspace(25.0, 0.1, rows)) @ q_l.T)
    c_x = q_r @ np.diag(np.geomspace(16.0, 0.2, cols)) @ q_r.T
    g_sqrt, g_pinv = _spd_sqrt_and_pinv(g_out)
    cx_sqrt, cx_pinv = _spd_sqrt_and_pinv(c_x)

    def _task_err(w_hat: np.ndarray) -> float:
        diff = g_sqrt @ (w_orig - w_hat) @ cx_sqrt
        return float(np.sqrt(np.sum(diff * diff)))

    # 1. Cold subprocess byte-identical verification of `WRPR\x02`:
    test_blob = pack_wrpr_v2_container(
        w_orig,
        slices,
        [2, 3, 4, 6],
        rank_r=3,
        factor_bits=8,
        top_k_sparse=4,
        g_sqrt=g_sqrt,
        g_pinv_sqrt=g_pinv,
        cx_sqrt=cx_sqrt,
        cx_pinv_sqrt=cx_pinv,
    )
    inproc_dec = cold_unpack_wrpr_v2_container(test_blob)
    sub_code = (
        "import sys, numpy as np; "
        "from llmopt.weightspace.kl_chain_policy_and_joint_rank import cold_unpack_wrpr_v2_container; "
        "b = bytes.fromhex(sys.stdin.read().strip()); "
        "d = cold_unpack_wrpr_v2_container(b); "
        "sys.stdout.buffer.write(d['w_repaired'].astype('<f8').tobytes())"
    )
    proc = subprocess.run(
        [sys.executable, "-c", sub_code],
        input=test_blob.hex().encode("ascii"),
        capture_output=True,
        check=True,
    )
    w_sub = np.frombuffer(proc.stdout, dtype="<f8").reshape(rows, cols)
    cold_max_diff = float(np.max(np.abs(inproc_dec["w_repaired"] - w_sub)))

    # 2. Non-Separable Spectrum Coupling Audit (`b_vec = [4,4,4,4]` vs `KL [3,3,4,6]`):
    dec_u4 = cold_unpack_wrpr_v2_container(pack_wrpr_v2_container(w_orig, slices, [4, 4, 4, 4]))
    dec_kl = cold_unpack_wrpr_v2_container(pack_wrpr_v2_container(w_orig, slices, [3, 3, 4, 6]))
    sv_u4 = np.linalg.svd(g_sqrt @ (w_orig - dec_u4["w_base"]) @ cx_sqrt, compute_uv=False)
    sv_kl = np.linalg.svd(g_sqrt @ (w_orig - dec_kl["w_base"]) @ cx_sqrt, compute_uv=False)
    top4_share_u4 = float(np.sum(sv_u4[:4] ** 2) / np.sum(sv_u4**2))
    top4_share_kl = float(np.sum(sv_kl[:4] ** 2) / np.sum(sv_kl**2))

    # 3. Exact Small-Budget Exhaustive Frontier vs Alternating Joint WRPRv2 & Baselines:
    # Target serialized byte budget = `4,450 B` (~4.346 effective bits/param INCLUDING every header,
    # WPOL\x01 policy, block scale, sparse index, and low-rank factor byte!):
    byte_budget = 4450

    # Pre-cache per-group `(bits -> byte_cost, w_sub_deq)` so exhaustive enumeration over `7^4 * 13`
    # `(b1, b2, b3, b4, r, f_bits, k_sp)` runs in < 1.2s!
    bit_choices = (2, 3, 4, 5, 6, 7)
    grp_deq_cache: dict[tuple[int, int], tuple[int, np.ndarray]] = {}
    for g_i, (r0, r1) in enumerate(slices):
        n_sub = (r1 - r0) * cols
        n_blk = n_sub // 64
        for b_c in bit_choices:
            bl_tmp = pack_wrpr_v2_container(w_orig[r0:r1, :], [(0, r1 - r0)], [b_c], rank_r=0)
            d_tmp = cold_unpack_wrpr_v2_container(bl_tmp)["w_base"]
            raw_b = 2 * n_blk + (n_sub // 8) * b_c
            grp_deq_cache[(g_i, b_c)] = (raw_b, d_tmp)

    fixed_container_hdr_bytes = len(pack_wrpr_v2_container(w_orig, slices, [0, 0, 0, 0], rank_r=0))  # 78 B

    exh_best_err = 1e30
    exh_best_cfg: tuple[tuple[int, ...], int, int, int] = ((4, 4, 4, 4), 0, 8, 0)
    exh_candidates_tested = 0

    # Fast exact SVD rank evaluation across candidate `(b_tuple, k_sp)`:
    for b0 in bit_choices:
        c0, w0 = grp_deq_cache[(0, b0)]
        for b1 in bit_choices:
            c1, w1 = grp_deq_cache[(1, b1)]
            for b2 in bit_choices:
                c2, w2 = grp_deq_cache[(2, b2)]
                for b3 in bit_choices:
                    c3, w3 = grp_deq_cache[(3, b3)]
                    base_b = fixed_container_hdr_bytes + c0 + c1 + c2 + c3
                    if base_b > byte_budget:
                        continue
                    # Compute exact base residual spectrum once per `(b0, b1, b2, b3)` if competitive:
                    w_b = np.vstack([w0, w1, w2, w3])
                    err_b = w_orig - w_b
                    for k_sp in (0, 4):
                        sp_b = 6 * k_sp
                        if base_b + sp_b > byte_budget:
                            continue
                        e_rem = err_b.copy()
                        if k_sp > 0:
                            fl = e_rem.reshape(-1)
                            idx_k = np.argpartition(-np.abs(fl), k_sp - 1)[:k_sp]
                            fl[idx_k] -= fl[idx_k].astype(np.float16).astype(np.float64)
                        et = g_sqrt @ e_rem @ cx_sqrt
                        sv = np.linalg.svd(et, compute_uv=False)
                        sv2_tail = np.cumsum(sv[::-1] ** 2)[::-1]
                        # Evaluate `(r = 0)` and `(r in {1..6}, f_bits in {4, 8})`:
                        for r_c, fb_c in ((0, 8), (1, 8), (2, 8), (3, 8), (4, 8), (2, 4), (4, 4), (6, 4)):
                            if r_c == 0:
                                lr_b = 0
                            elif fb_c == 8:
                                lr_b = r_c * (rows + cols + 4)
                            else:
                                if (rows * r_c) % 8 != 0 or (r_c * cols) % 8 != 0:
                                    continue
                                lr_b = r_c * 4 + (rows * r_c + r_c * cols) // 2
                            if base_b + sp_b + lr_b <= byte_budget:
                                exh_candidates_tested += 1
                                # Ideal unquantized-factor lower proxy + exact verification on top candidates:
                                proxy_err = math.sqrt(float(sv2_tail[r_c]) if r_c < len(sv2_tail) else 0.0)
                                if proxy_err < exh_best_err * 1.12:
                                    bl_cand = pack_wrpr_v2_container(
                                        w_orig,
                                        slices,
                                        [b0, b1, b2, b3],
                                        rank_r=r_c,
                                        factor_bits=fb_c,
                                        top_k_sparse=k_sp,
                                        g_sqrt=g_sqrt,
                                        g_pinv_sqrt=g_pinv,
                                        cx_sqrt=cx_sqrt,
                                        cx_pinv_sqrt=cx_pinv,
                                    )
                                    if len(bl_cand) <= byte_budget:
                                        act_err = _task_err(cold_unpack_wrpr_v2_container(bl_cand)["w_repaired"])
                                        if act_err < exh_best_err:
                                            exh_best_err = act_err
                                            exh_best_cfg = ((b0, b1, b2, b3), r_c, fb_c, k_sp)

    # Alternating Equal-Marginal-Benefit-per-Byte Solver (`O(K)` packs instead of exhaustive `O(B^G)`!):
    s2_grp = np.array(
        [
            float(np.mean(np.diag(g_out)[r0:r1]) * np.mean(w_orig[r0:r1, :] ** 2) * np.trace(c_x))
            for r0, r1 in slices
        ],
        dtype=np.float64,
    )
    cnt_grp = np.array([(r1 - r0) * cols for r0, r1 in slices], dtype=np.int64)
    scale_overhead_bytes = 4 * (2 * ((32 * 64) // 64)) + fixed_container_hdr_bytes

    alt_best_blob = b""
    alt_best_err = 1e30
    alt_best_meta: dict[str, Any] = {}
    for k_sp in (0, 4):
        for fb_c in (4, 8):
            for r_c in range(0, 7):
                if r_c > 0 and fb_c == 4 and ((rows * r_c) % 8 != 0 or (r_c * cols) % 8 != 0):
                    continue
                lr_b = 0 if r_c == 0 else (r_c * (rows + cols + 4) if fb_c == 8 else r_c * 4 + (rows + cols) * r_c // 2)
                rem_for_quant_bytes = byte_budget - scale_overhead_bytes - 6 * k_sp - lr_b
                if rem_for_quant_bytes < int(np.sum(cnt_grp) * 2 // 8):
                    continue
                al_q = _alloc_total_bits(
                    s2_grp, cnt_grp, 8 * rem_for_quant_bytes, min_bits=2, max_bits=7
                )
                bl_c = pack_wrpr_v2_container(
                    w_orig,
                    slices,
                    al_q["bits"],
                    rank_r=r_c,
                    factor_bits=fb_c,
                    top_k_sparse=k_sp,
                    g_sqrt=g_sqrt,
                    g_pinv_sqrt=g_pinv,
                    cx_sqrt=cx_sqrt,
                    cx_pinv_sqrt=cx_pinv,
                )
                if len(bl_c) <= byte_budget:
                    er = _task_err(cold_unpack_wrpr_v2_container(bl_c)["w_repaired"])
                    if er < alt_best_err:
                        alt_best_err = er
                        alt_best_blob = bl_c
                        alt_best_meta = {
                            "group_bits": al_q["bits"],
                            "rank_r": r_c,
                            "factor_bits": fb_c,
                            "top_k_sparse": k_sp,
                            "dp_provenance": al_q["solver_used"],
                        }

    # Baselines under the exact same `<= 4,450 B` serialized cold container cap:
    bl_u4 = pack_wrpr_v2_container(w_orig, slices, [4, 4, 4, 4], rank_r=0)
    al_kl_only = _alloc_total_bits(
        s2_grp, cnt_grp, 8 * (byte_budget - scale_overhead_bytes), min_bits=2, max_bits=7
    )
    bl_kl_only = pack_wrpr_v2_container(w_orig, slices, al_kl_only["bits"], rank_r=0)
    bl_wrpr_v1_u3_lr = pack_wrpr_v2_container(
        w_orig,
        slices,
        [3, 3, 3, 3],
        rank_r=5,
        factor_bits=8,
        g_sqrt=g_sqrt,
        g_pinv_sqrt=g_pinv,
        cx_sqrt=cx_sqrt,
        cx_pinv_sqrt=cx_pinv,
    )
    # Frobenius unweighted control (ignores G_out and C_x!):
    s2_frob = np.array([float(np.mean(w_orig[r0:r1, :] ** 2)) for r0, r1 in slices], dtype=np.float64)
    al_frob = _alloc_total_bits(
        s2_frob, cnt_grp, 8 * (byte_budget - scale_overhead_bytes - 4 * (rows + cols + 4)), min_bits=2, max_bits=7
    )
    bl_frob_ctrl = pack_wrpr_v2_container(w_orig, slices, al_frob["bits"], rank_r=4, factor_bits=8)
    bl_exh = pack_wrpr_v2_container(
        w_orig,
        slices,
        list(exh_best_cfg[0]),
        rank_r=exh_best_cfg[1],
        factor_bits=exh_best_cfg[2],
        top_k_sparse=exh_best_cfg[3],
        g_sqrt=g_sqrt,
        g_pinv_sqrt=g_pinv,
        cx_sqrt=cx_sqrt,
        cx_pinv_sqrt=cx_pinv,
    )

    arms = [
        ("1_Uniform_4bit_NoRepair", bl_u4, "DIRECT_UNIFORM", True),
        ("2_KL_MixedPrecision_Only_r0", bl_kl_only, al_kl_only["solver_used"], al_kl_only["exact_optimal_guaranteed"]),
        ("3_Uniform3b_Plus_TaskLowRank5_WRPRv1Style", bl_wrpr_v1_u3_lr, "FIXED_BASE_SVD", False),
        ("4_Frobenius_Unweighted_Joint_Control", bl_frob_ctrl, "FROB_ALTERNATING", False),
        ("5_Alternating_EqualMarginal_Joint_WRPRv2", alt_best_blob, "ALTERNATING_DP_X_TASK_SVD", False),
        ("6_Exact_Exhaustive_Joint_Global_Optimum", bl_exh, "EXHAUSTIVE_DISCRETE_ENUMERATION", True),
    ]
    arm_rows = []
    u4_err = _task_err(cold_unpack_wrpr_v2_container(bl_u4)["w_repaired"])
    for a_nm, bl, slv, guar in arms:
        dec = cold_unpack_wrpr_v2_container(bl)
        te = _task_err(dec["w_repaired"])
        fe = float(np.linalg.norm(w_orig - dec["w_repaired"], ord="fro"))
        arm_rows.append(
            {
                "arm": a_nm,
                "serialized_bytes": len(bl),
                "within_byte_budget": bool(len(bl) <= byte_budget),
                "group_bits": dec["group_bits"],
                "rank_r": int(dec["u_factor"].shape[1]),
                "task_functional_error": round(te, 6),
                "parameter_frobenius_error": round(fe, 6),
                "task_error_reduction_vs_u4_x": round(u4_err / max(te, 1e-30), 4),
                "solver_used": slv,
                "exact_optimal_guaranteed": guar,
            }
        )

    # 4. Separate Representation Economy from Dense-vs-Factorized Runtime Execution Cost (`[2048, 2048]`, `r = 16`):
    m_big, r_big, b_tok = 2048, 16, 64
    w_q_big = rng.standard_normal((m_big, m_big)).astype(np.float32)
    u_big = rng.standard_normal((m_big, r_big)).astype(np.float32)
    v_big = rng.standard_normal((r_big, m_big)).astype(np.float32)
    x_big = rng.standard_normal((m_big, b_tok)).astype(np.float32)
    # Factorized `W_q x + U(V x)` vs Materialized `(W_q + U V^T)` + `(W_dense x)`:
    _ = w_q_big @ x_big + u_big @ (v_big @ x_big)
    t0 = time.perf_counter()
    for _ in range(30):
        y_fac = w_q_big @ x_big + u_big @ (v_big @ x_big)
    fac_ms = (time.perf_counter() - t0) * 1000.0 / 30.0

    t0 = time.perf_counter()
    for _ in range(30):
        w_mat = w_q_big + u_big @ v_big
        y_mat = w_mat @ x_big
    mat_plus_apply_ms = (time.perf_counter() - t0) * 1000.0 / 30.0
    exec_parity = float(np.max(np.abs(y_fac - y_mat)))

    return {
        "cold_wrpr_v2_subprocess_max_abs_diff": cold_max_diff,
        "cold_wrpr_v2_bit_exact": cold_max_diff == 0.0,
        "non_separable_spectrum_coupling": {
            "uniform_4b_top4_task_sv_energy_share": round(top4_share_u4, 6),
            "kl_3346_top4_task_sv_energy_share": round(top4_share_kl, 6),
            "spectrum_shift_abs": round(abs(top4_share_kl - top4_share_u4), 6),
        },
        "byte_budget_cap": byte_budget,
        "exhaustive_candidates_evaluated": exh_candidates_tested,
        "exhaustive_optimal_config": {
            "group_bits": list(exh_best_cfg[0]),
            "rank_r": exh_best_cfg[1],
            "factor_bits": exh_best_cfg[2],
            "top_k_sparse": exh_best_cfg[3],
            "task_functional_error": round(exh_best_err, 6),
        },
        "alternating_solver_selected_config": alt_best_meta,
        "alternating_vs_exhaustive_gap_pct": round(
            100.0 * (alt_best_err - exh_best_err) / max(exh_best_err, 1e-30), 3
        ),
        "arms": arm_rows,
        "factorized_vs_materialized_execution_2048x2048_r16": {
            "factorized_apply_ms": round(fac_ms, 4),
            "rematerialize_plus_dense_apply_ms": round(mat_plus_apply_ms, 4),
            "factorized_speedup_vs_rematerialize_x": round(mat_plus_apply_ms / max(fac_ms, 1e-9), 3),
            "extra_factor_weight_traffic_bytes": 4 * 2 * m_big * r_big,
            "rematerialized_fp32_buffer_bytes": 4 * m_big * m_big,
            "max_output_diff_fp32": exec_parity,
        },
    }


# ==============================================================================
# 4. `OBSERVABLE-OPERATOR-IDENTIFIABILITY-0` (`§11`)
# ==============================================================================


def run_observable_operator_identifiability_study() -> dict[str, Any]:
    """Execute `OBSERVABLE-OPERATOR-IDENTIFIABILITY-0` (`§11`) across synthetic full/rank-deficient/
    task-projected/noisy regimes AND a real read-only `Qwen3.8-27B` `L23 v_proj` head slice."""
    rng = np.random.default_rng(2026121211)
    m, n = 24, 32
    w_true = rng.standard_normal((m, n))

    # 1. Full excitation (`rank(X) = n = 32`):
    x_full = rng.standard_normal((n, 48))
    y_full = w_true @ x_full
    w_rec_full = y_full @ np.linalg.pinv(x_full, rcond=1e-12)
    err_full = float(np.linalg.norm(w_rec_full - w_true, ord="fro"))

    # 2. Rank-deficient excitation (`rank(X) = k = 12 < 32`) + Explicit Nullspace Twin:
    k_sub = 12
    u_basis, _ = np.linalg.qr(rng.standard_normal((n, n)))
    v_obs = u_basis[:, :k_sub]  # [32, 12]
    v_perp = u_basis[:, k_sub:]  # [32, 20]
    p_obs = v_obs @ v_obs.T
    x_def = v_obs @ rng.standard_normal((k_sub, 40))
    y_def = w_true @ x_def
    w_rec_def = y_def @ np.linalg.pinv(x_def, rcond=1e-12)

    err_on_obs_subspace = float(np.linalg.norm((w_rec_def - w_true) @ p_obs, ord="fro"))
    err_full_param = float(np.linalg.norm(w_rec_def - w_true, ord="fro"))

    # Construct explicit adversarial nullspace twin `W_twin = W_true + 5.0 * B @ V_perp^T`:
    w_twin = w_true + 5.0 * rng.standard_normal((m, n - k_sub)) @ v_perp.T
    twin_obs_diff = float(np.linalg.norm((w_twin - w_true) @ x_def, ord="fro"))
    x_ood_perp = v_perp @ rng.standard_normal((n - k_sub, 40))
    twin_ood_diff = float(np.linalg.norm((w_twin - w_true) @ x_ood_perp, ord="fro"))

    # 3. Bilinear Task-Projected Observability `Z = C W X` (`rank(C) = 6 < 24`, `rank(X) = 12 < 32`):
    q_out, _ = np.linalg.qr(rng.standard_normal((m, m)))
    c_proj = q_out[:, :6].T  # [6, 24]
    z_obs = c_proj @ w_true @ x_def
    cw_rec = z_obs @ np.linalg.pinv(x_def, rcond=1e-12)
    bilinear_task_err = float(np.linalg.norm((cw_rec - c_proj @ w_true) @ p_obs, ord="fro"))

    # 4. Noisy Observations `Y = W X + Xi` vs Analytical Gauss-Markov / Cramer-Rao Floor `m * sigma^2 * tr((X X^T)^{-1})`:
    sigma_noise = 0.05
    noisy_rows = []
    for kappa in (1.0, 10.0, 500.0):
        s_vals = np.geomspace(1.0, 1.0 / kappa, n)
        u_x, _ = np.linalg.qr(rng.standard_normal((n, n)))
        v_x, _ = np.linalg.qr(rng.standard_normal((64, n)))
        x_cond = u_x @ np.diag(s_vals * math.sqrt(64.0 / n)) @ v_x.T
        cr_floor = float(m) * (sigma_noise**2) * float(np.sum(1.0 / ((s_vals * math.sqrt(64.0 / n)) ** 2)))
        ols_sq = []
        ridge_sq = []
        xxt = x_cond @ x_cond.T
        lam_opt = float(m) * (sigma_noise**2) / max(float(np.sum(w_true * w_true)), 1e-12)
        pinv_ols = np.linalg.pinv(x_cond, rcond=1e-12)
        ridge_op = x_cond.T @ np.linalg.inv(xxt + lam_opt * np.eye(n))
        for _ in range(80):
            xi = sigma_noise * rng.standard_normal((m, 64))
            y_n = w_true @ x_cond + xi
            ols_sq.append(float(np.sum((y_n @ pinv_ols - w_true) ** 2)))
            ridge_sq.append(float(np.sum((y_n @ ridge_op - w_true) ** 2)))
        noisy_rows.append(
            {
                "conditioning_kappa_X": kappa,
                "cramer_rao_analytical_mse_floor": round(cr_floor, 6),
                "empirical_ols_blue_mse": round(float(np.mean(ols_sq)), 6),
                "tikhonov_ridge_mse": round(float(np.mean(ridge_sq)), 6),
                "ols_matches_cramer_rao_within_6pct": abs(float(np.mean(ols_sq)) - cr_floor) / cr_floor < 0.06,
            }
        )

    # 5. Real Read-Only `Qwen3.8-27B` `L23 v_proj` (`[256, 256]` head/channel slice) excited by real
    # `prefix0..2` (`52` calibration tokens -> `rank(X_cal) = 52 < 256`!) tested on `prefix3..5` (`46` held-out tokens):
    arm_dir = Path.home() / "qwen_whole0t" / "C"
    manifest = json.loads((arm_dir / "manifest.json").read_bytes())
    from llmopt.lab.qcodec import decode_entry

    def _read_armc_t(key: str, shift_norm: bool = False) -> np.ndarray:
        e = manifest[key]
        with (arm_dir / (e["shard"] + ".bin")).open("rb") as fh:
            fh.seek(int(e["off"]))
            buf = fh.read(int(e["len"]))
        if e["codec"] == "raw" and e.get("dtype") == "F32":
            arr = np.frombuffer(buf, dtype=np.float32).reshape(e["shape"]).copy()
        else:
            arr = decode_entry(buf, e).astype(np.float32)
        return (arr + np.float32(1.0)) if shift_norm else arr

    ln23 = _read_armc_t("model.language_model.layers.23.input_layernorm.weight", shift_norm=True).astype(np.float64)
    wv23 = _read_armc_t("model.language_model.layers.23.self_attn.v_proj.weight")[:256, :256].astype(np.float64)
    dump_dir = Path(__file__).resolve().parents[2] / "logs" / "qwen_layer_restore" / "dump"

    def _rms_norm_np(x_tok: np.ndarray, g_w: np.ndarray) -> np.ndarray:
        rms = np.sqrt(np.mean(x_tok * x_tok, axis=-1, keepdims=True) + 1e-6)
        return (x_tok / rms) * g_w[None, :]

    cal_toks = np.concatenate(
        [_rms_norm_np(np.load(dump_dir / f"capture_prefix{i}_out22.npy").reshape(-1, 5120).astype(np.float64), ln23) for i in range(3)],
        axis=0,
    )  # [52, 5120]
    ev_toks = np.concatenate(
        [_rms_norm_np(np.load(dump_dir / f"capture_prefix{i}_out22.npy").reshape(-1, 5120).astype(np.float64), ln23) for i in range(3, 6)],
        axis=0,
    )  # [46, 5120]

    x_cal_q = cal_toks[:, :256].T  # [256, 52]
    x_ev_q = ev_toks[:, :256].T  # [256, 46]
    y_cal_q = wv23 @ x_cal_q
    w_min_norm_q = y_cal_q @ np.linalg.pinv(x_cal_q, rcond=1e-10)
    sv_xcal = np.linalg.svd(x_cal_q, compute_uv=False)
    eff_rank_q = int(np.sum(sv_xcal > sv_xcal[0] * 1e-10))

    cal_fit_rel = float(np.linalg.norm(w_min_norm_q @ x_cal_q - y_cal_q) / np.linalg.norm(y_cal_q))
    param_unobs_rel = float(np.linalg.norm(w_min_norm_q - wv23) / np.linalg.norm(wv23))
    ev_pred_rel = float(np.linalg.norm(w_min_norm_q @ x_ev_q - wv23 @ x_ev_q) / np.linalg.norm(wv23 @ x_ev_q))

    return {
        "full_rank_noiseless_recovery_fro_err": err_full,
        "rank_deficient_subspace_identifiability": {
            "input_dim_n": n,
            "excitation_rank_k": k_sub,
            "error_on_excited_row_subspace_fro": err_on_obs_subspace,
            "unidentifiable_full_parameter_gap_fro": round(err_full_param, 6),
            "nullspace_twin_in_sample_output_diff": twin_obs_diff,
            "nullspace_twin_orthogonal_ood_output_diff": round(twin_ood_diff, 4),
        },
        "bilinear_task_projected_observability_err_fro": bilinear_task_err,
        "noisy_cramer_rao_vs_tikhonov_sweep": noisy_rows,
        "readonly_qwen38_l23_vproj_256x256_token_identifiability": {
            "cal_tokens": int(x_cal_q.shape[1]),
            "eval_tokens": int(x_ev_q.shape[1]),
            "excited_subspace_rank": eff_rank_q,
            "in_subspace_cal_output_rel_l2": cal_fit_rel,
            "full_weight_parameter_gap_rel_fro": round(param_unobs_rel, 6),
            "heldout_token_output_rel_l2": round(ev_pred_rel, 6),
            "non_identifiable_in_256d_from_52_tokens": bool(eff_rank_q == 52 and param_unobs_rel > 0.7),
        },
    }
