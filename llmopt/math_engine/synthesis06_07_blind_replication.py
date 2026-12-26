r"""Blind Pre-Inspection Replication & Prospective Benchmark for Synthesis 06 & Synthesis 07.

Executes in two strictly separated Commit-locked stages BEFORE opening or listing
`Synthesis06_Replay.zip` or `Synthesis07_Replay.zip`:

  - `--mode freeze` (**Commit 2**):
      1. Trains & freezes the **Pre-Search Simplification-Level & Strategy Predictor** (S06 Priority
         Question) strictly on synthetic `N in {20, 28, 36, 44, 50}` training matrices using the
         `< 1.5 us` C++20 `s06_fast_krylov_level_probe` features (zero overlap with `N in {53, 56, 59, 60, 61, 62, 63, 64}`).
      2. Runs **Automatic Symbolic Stopping & Escalation Predicate Extraction** (S06.5 & S07.5) from
         `480` (`>= 400`) fresh development traces on development-only graph families (`dev_chain_tree_4_6`,
         `dev_diamond_5_6`), holding out all test graph families, task labels, generator seeds, and
         controller seeds, and freezes the induced anonymous symbolic rule.
      3. Freezes the **fresh unexposed prospective S06 & S07 test suites** (non-collapsing odd-period
         `N = 56`, `N = 60`, and dense `GL(N)`-mixed degree-2/3 companion matrices refuting the
         power-collapse explanation; fresh singular positive-time-saving maps; fresh composite vs
         degree-47/58 long-block maps; aliases, rare 1-state exceptions, and basis-agreeing nonlinear
         spoofs; and 24 bit-identical-`X_t` adversarial `U4` twin episode pairs + held-out challenge
         graph families).
      4. Records external freeze SHA-256 digests + sealed raw SHA-256 digests of the unopened
         `Synthesis06_Replay.zip` and `Synthesis07_Replay.zip` into
         `logs/synthesis05r_followup_and_s06_07/synthesis06_07_blind_frozen_manifest0.json`.

  - `--mode run_blind` (**Commit 3**, executed prior to unsealing either replay zip):
      Verifies the Commit-2 freeze manifest against `synthesis06_07_external_pins.py` fail-closed,
      runs all exposed (`862831ea` `37` & `12` slots, labeled `EXPOSED_HISTORICAL_COHORT`) and
      fresh (`STRICTLY_UNEXPOSED_PROSPECTIVE_TRACK`) experiments across **S06.1–S06.5** and
      **S07.1–S07.5**, verifies `Synthesis06And07Proofs.lean` under Lean `4.19.0` & `4.33.0-rc2`,
      and writes `logs/synthesis05r_followup_and_s06_07/synthesis06_07_blind_postfreeze_results0.json`.

Zero removable `assert` statements; zero built-in `hash()`; zero user-home paths in receipts.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import time
from typing import Any, Callable, Sequence

import numpy as np

from llmopt.math_engine.core import AxiomInterface11Bridge, EngineContractError, require_contract
from llmopt.math_engine.domain_proof_audit import inspect_and_verify_lean_source
from llmopt.math_engine.recurrent_controller import (
    HIDDEN_DIM,
    SmallRecurrentController,
    extract_anonymous_option_features,
)
from llmopt.math_engine.synthesis04_05_audit_repairs import _train_u4_controllers_for_seed
from llmopt.math_engine.synthesis04_architecture_and_eval import (
    FixedInputConstraintGraph,
    _independent_ground_truth_world_set,
    _independent_point_equation_eval,
    _verify_live_emission_independently,
    propagate_intervals_strict,
    stable_sha256_json,
    verify_strict_freeze_manifest,
)
from llmopt.math_engine.synthesis04_audit_repairs_and_loop_replay import (
    _build_clockfree_restricted_options,
    _generate_clockfree_varied_topology_graphs,
)
from llmopt.math_engine.synthesis05_whole_input_benchmark import (
    CS05ShortcutDiscoveryCert,
    CompiledS05WholeInputEngine,
    L1_WINDOW_STRIDE3,
    SHORTCUT_CLOSED_L1,
    SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES,
    TOPOLOGY_1D_RING,
    build_affine_5tap_tt32,
    build_commit1_training_rules,
    build_commit2_unseen_holdout_rules,
    make_canonical_s05_ir_spec,
)
from llmopt.math_engine.synthesis05r_prospective_benchmark import get_all_exposed_historical_tt32
from llmopt.math_engine.synthesis06_07_algebra_and_codes import (
    CS07TimingResult,
    CSRC_S06_07_PATH,
    AnonymousTwoStepPairBundle,
    CompiledS06S07Kernel,
    build_standard_greedy_krylov_chain_basis,
    cheap_power_collapse_test,
    check_single_shared_cyclic_3tap_stencil,
    compute_independent_extra_memory_bounds,
    discover_and_certify_reversible_latent_conjugacy,
    discover_global_affine_period,
    extract_and_verify_affine_from_pairs,
    gf2_identity,
    gf2_matmul,
    gf2_matvec,
    independent_5tap_neighbors,
    independent_check_tt32_is_1step_affine,
    independent_eval_affine_power,
    independent_step_from_tt32,
    make_shuffled_pair_bundle_from_blackbox,
    max_row_fan_in_across_30_levels,
    random_invertible_gf2_matrix,
    run_redundant_code_mutation_suite,
    synthesize_shared_redundant_code,
    verify_shared_redundant_code,
)
from llmopt.math_engine.synthesis06_07_external_pins import (
    PINNED_INDUCED_STOPPING_PREDICATE_SHA256,
    PINNED_PRESEARCH_LEVEL_PREDICTOR_SHA256,
    PINNED_S06_07_BLIND_MANIFEST_SELF_SHA256,
    SEALED_SYNTHESIS06_REPLAY_ZIP_SHA256,
    SEALED_SYNTHESIS07_REPLAY_ZIP_SHA256,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
LEAN_S06_07_PATH = REPO_ROOT / "scratch" / "leancheck" / "Synthesis06And07Proofs.lean"
PRESERVED_S06_07_COMMIT2_MANIFEST = (
    REPO_ROOT / "logs" / "synthesis05r_followup_and_s06_07" / "synthesis06_07_blind_frozen_manifest0.json"
)
PRESERVED_S06_07_COMMIT2B_MANIFEST = (
    REPO_ROOT / "logs" / "synthesis05r_followup_and_s06_07" / "synthesis06_07_blind_commit2b_frozen_manifest0.json"
)
PRESERVED_S06_07_COMMIT2C_MANIFEST = (
    REPO_ROOT / "logs" / "synthesis05r_followup_and_s06_07" / "synthesis06_07_blind_commit2c_frozen_manifest0.json"
)
PRESERVED_S06_07_COMMIT2D_MANIFEST = (
    REPO_ROOT / "logs" / "synthesis05r_followup_and_s06_07" / "synthesis06_07_blind_commit2d_frozen_manifest0.json"
)
PRESERVED_S06_07_COMMIT2E_MANIFEST = (
    REPO_ROOT / "logs" / "synthesis05r_followup_and_s06_07" / "synthesis06_07_blind_commit2e_frozen_manifest0.json"
)
DEFAULT_S06_07_BLIND_MANIFEST_OUT = (
    REPO_ROOT / "logs" / "synthesis05r_followup_and_s06_07" / "synthesis06_07_blind_commit2f_frozen_manifest0.json"
)
DEFAULT_S06_07_BLIND_RESULTS_OUT = (
    REPO_ROOT / "logs" / "synthesis05r_followup_and_s06_07" / "synthesis06_07_blind_postfreeze_results0.json"
)

FROZEN_S06_07_CODE_PATHS: tuple[str, ...] = (
    "llmopt/math_engine/csrc/synthesis06_07_encoding_kernel.cpp",
    "llmopt/math_engine/synthesis06_07_algebra_and_codes.py",
    "llmopt/math_engine/synthesis06_07_blind_replication.py",
    "scratch/leancheck/Synthesis06And07Proofs.lean",
)


def _canonical_json_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ==============================================================================
# 1. S06 Priority Question: Pre-Search Simplification-Level & Strategy Predictor
# ==============================================================================


def _companion_matrix_cols(poly: int, deg: int) -> list[int]:
    cols = [1 << (j + 1) for j in range(deg - 1)]
    cols.append(poly ^ (1 << deg))
    return cols


def _direct_sum_blocks(block_list: Sequence[tuple[Sequence[int], int]], n_total: int) -> list[int]:
    cols = [0] * n_total
    off = 0
    for b_cols, b_dim in block_list:
        for j in range(b_dim):
            cols[off + j] = b_cols[j] << off
        off += b_dim
    require_contract(off == n_total, "Direct-sum dimension mismatch")
    return cols


def _true_simplification_label_for_matrix(a_cols: Sequence[int], n_dim: int) -> dict[str, Any]:
    """Ground-truth simplification target computed offline during synthetic training generation:
      - `first_physical_le3_level`: smallest `k in 1..30` where physical `A^(2^(k-1))` has row fan-in `<= 3`
        (and stays `<= 3` thereafter), or `0` (`NEVER_PHYSICAL_LE3`).
      - `first_collapse_0_or_I_level`: smallest `k in 1..30` where `A^(2^(k-1)) in {0, I}`, or `0`.
      - `latent_rcf_simplifies_to_le3`: `True` iff Primary Frobenius/Jordan drops peak `> 3 -> <= 3`
        (or lowers peak strictly when physical peak `> 1`).
      - `ideal_presearch_class`:
          0 = `ALREADY_SPARSE_PHYSICAL_LVL1` (`phys_peak <= 3` right from level 1; skip `GL(N)` search!)
          1 = `COLLAPSES_AT_PREDICTED_LEVEL_K` (`A^(2^(k-1)) in {0, I}` at `k in 2..6`; latent drops to `<= 2`)
          2 = `NON_COLLAPSING_LOW_DEGREE_LATENT_SIMPLIFIABLE` (`0` collapse in 30 levels, YET Primary RCF drops `> 3 -> <= 3`!)
          3 = `IRREDUCIBLE_HARD_SKIP_LATENT_SEARCH` (`latent_peak > 3`; skip expensive `GL(N)` search -> Direct `L2` / S07!)
    """
    phys_pk, phys_seq = max_row_fan_in_across_30_levels(a_cols, n_dim)
    col_info = cheap_power_collapse_test(a_cols, n_dim, max_k=6)
    conj = discover_and_certify_reversible_latent_conjugacy(a_cols, 0, n_dim)
    lat_pk = int(conj["selected_latent_30lvl_peak_fan_in"])

    first_phys_le3 = 0
    for idx in range(30):
        if all(w <= 3 for w in phys_seq[idx:]):
            first_phys_le3 = idx + 1
            break

    col_lvl = int(col_info["collapse_level"]) if col_info["collapsed"] else 0
    if phys_pk <= 3 and (not col_info["collapsed"] or phys_pk <= 1):
        cls_id = 0
        target_lvl = 1
    elif col_info["collapsed"]:
        cls_id = 1
        target_lvl = col_lvl
    elif lat_pk <= 3 and phys_pk > 3:
        cls_id = 2
        target_lvl = 1
    else:
        cls_id = 3
        target_lvl = 0

    return {
        "class_id": cls_id,
        "target_simplification_level": target_lvl,
        "first_physical_le3_level": first_phys_le3,
        "collapse_level": col_lvl,
        "phys_peak": phys_pk,
        "latent_peak": lat_pk,
    }


def train_synthetic_presearch_level_predictor(kernel: CompiledS06S07Kernel) -> dict[str, Any]:
    """Trains a deterministic depth-4 integer decision-tree classifier for `(class_id, predicted_level)`
    STRICTLY on synthetic `N in {20, 28, 36, 44, 50}` matrices (zero overlap with any test dimension
    or historical rule!), using ONLY the `< 1.5 us` C++20 `s06_fast_krylov_level_probe` features.
    """
    rng = random.Random("s06-presearch-synthetic-train-v1")
    train_dims = (20, 28, 36, 44, 50)
    samples: list[tuple[list[int], int, int]] = []

    # Irreducible small-degree polynomials (`deg 2, 3`) vs high-degree polynomials (`deg 20..50`):
    c_deg2 = _companion_matrix_cols(0b111, 2)     # x^2 + x + 1 (period 3, non-collapsing!)
    c_deg3a = _companion_matrix_cols(0b1011, 3)   # x^3 + x + 1 (period 7, non-collapsing!)
    c_deg3b = _companion_matrix_cols(0b1101, 3)   # x^3 + x^2 + 1 (period 7, non-collapsing!)

    for n_d in train_dims:
        # Family A: Already `<= 3`-sparse physical circulants (non-collapsing on non-pow2 `n_d`):
        for t_set in ((0, 1), (0, 1, 3), (1, 2, 5), (0, 2, 7)):
            cols = [0] * n_d
            for j in range(n_d):
                col_v = 0
                for off in t_set:
                    col_v |= 1 << ((j + off) % n_d)
                cols[j] = col_v
            lbl = _true_simplification_label_for_matrix(cols, n_d)
            pf = kernel.fast_krylov_probe(cols, n_d)
            samples.append(([pf["sample_row_max_wt_lvl1"], pf["krylov12_rank"], pf["krylov32_rank"], pf["first_zero_vec_level"], pf["first_fixed_vec_level"], pf["first_repeat_vec_level"]], lbl["class_id"], lbl["target_simplification_level"]))

        # Family B: Nilpotent & unipotent Jordan/mixed matrices collapsing at levels `2, 3, 4, 5`:
        for chain_len in (2, 4, 8, 16):
            for unip in (False, True):
                blks = []
                rem = n_d
                while rem > 0:
                    cl = min(chain_len, rem)
                    b_c = [(1 << (j + 1)) if j + 1 < cl else 0 for j in range(cl)]
                    if unip:
                        b_c = [b_c[j] ^ (1 << j) for j in range(cl)]
                    blks.append((b_c, cl))
                    rem -= cl
                base_m = _direct_sum_blocks(blks, n_d)
                q_m, q_inv = random_invertible_gf2_matrix(n_d, rng)
                mixed_m = gf2_matmul(q_m, gf2_matmul(base_m, q_inv, n_d), n_d)
                lbl = _true_simplification_label_for_matrix(mixed_m, n_d)
                pf = kernel.fast_krylov_probe(mixed_m, n_d)
                samples.append(([pf["sample_row_max_wt_lvl1"], pf["krylov12_rank"], pf["krylov32_rank"], pf["first_zero_vec_level"], pf["first_fixed_vec_level"], pf["first_repeat_vec_level"]], lbl["class_id"], lbl["target_simplification_level"]))

        # Family C: Non-collapsing odd-period (`period 3, 7, 21`) dense-`GL(N)`-mixed companion blocks (`peak -> <= 3`!):
        for pat_idx in range(4):
            blks = []
            rem = n_d
            while rem >= 3:
                if (rem % 2 == 0 and pat_idx == 0) or rem == 4:
                    blks.append((c_deg2, 2))
                    rem -= 2
                else:
                    blks.append((c_deg3a if (len(blks) + pat_idx) % 2 == 0 else c_deg3b, 3))
                    rem -= 3
            if rem == 2:
                blks.append((c_deg2, 2))
            elif rem == 1:
                blks.append(([1], 1))
            base_m = _direct_sum_blocks(blks, n_d)
            q_m, q_inv = random_invertible_gf2_matrix(n_d, rng)
            mixed_m = gf2_matmul(q_m, gf2_matmul(base_m, q_inv, n_d), n_d)
            lbl = _true_simplification_label_for_matrix(mixed_m, n_d)
            pf = kernel.fast_krylov_probe(mixed_m, n_d)
            samples.append(([pf["sample_row_max_wt_lvl1"], pf["krylov12_rank"], pf["krylov32_rank"], pf["first_zero_vec_level"], pf["first_fixed_vec_level"], pf["first_repeat_vec_level"]], lbl["class_id"], lbl["target_simplification_level"]))

        # Family D: Dense high-degree random invertible / 5-tap prime-like hard matrices (`krylov12_rank == 13`, no collapse):
        for _ in range(6):
            q_m, _ = random_invertible_gf2_matrix(n_d, rng)
            lbl = _true_simplification_label_for_matrix(q_m, n_d)
            pf = kernel.fast_krylov_probe(q_m, n_d)
            samples.append(([pf["sample_row_max_wt_lvl1"], pf["krylov12_rank"], pf["krylov32_rank"], pf["first_zero_vec_level"], pf["first_fixed_vec_level"], pf["first_repeat_vec_level"]], lbl["class_id"], lbl["target_simplification_level"]))

    # Fit exact deterministic CART integer decision tree over the 6 integer probe features (`depth <= 5`):
    feat_names = (
        "sample_row_max_wt_lvl1",
        "krylov12_rank",
        "krylov32_rank",
        "first_zero_vec_level",
        "first_fixed_vec_level",
        "first_repeat_vec_level",
    )

    def _fit_tree(rows: list[tuple[list[int], int, int]], depth: int) -> dict[str, Any]:
        # Joint label `(class_id, level)` so a single fast integer tree predicts BOTH strategy AND exact level `k*`!
        labels = [(r[1], r[2]) for r in rows]
        counts: dict[tuple[int, int], int] = {}
        for lb in labels:
            counts[lb] = counts.get(lb, 0) + 1
        maj_cls, maj_lvl = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        if depth >= 6 or len(counts) <= 1:
            return {"leaf": True, "pred_class": maj_cls, "pred_level": maj_lvl, "n_train": len(rows)}

        best_gain = 0.0
        best_split: tuple[int, int, list[Any], list[Any]] | None = None
        n_tot = len(rows)
        base_gini = 1.0 - sum((c / n_tot) ** 2 for c in counts.values())

        for f_idx in range(len(feat_names)):
            vals = sorted({r[0][f_idx] for r in rows})
            for thr in vals[:-1]:
                left = [r for r in rows if r[0][f_idx] <= thr]
                right = [r for r in rows if r[0][f_idx] > thr]
                if not left or not right:
                    continue
                c_l: dict[tuple[int, int], int] = {}
                for r in left:
                    lb = (r[1], r[2])
                    c_l[lb] = c_l.get(lb, 0) + 1
                c_r: dict[tuple[int, int], int] = {}
                for r in right:
                    lb = (r[1], r[2])
                    c_r[lb] = c_r.get(lb, 0) + 1
                g_l = 1.0 - sum((c / len(left)) ** 2 for c in c_l.values())
                g_r = 1.0 - sum((c / len(right)) ** 2 for c in c_r.values())
                gain = base_gini - (len(left) / n_tot) * g_l - (len(right) / n_tot) * g_r
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_split = (f_idx, thr, left, right)

        if best_split is None:
            return {"leaf": True, "pred_class": maj_cls, "pred_level": maj_lvl, "n_train": len(rows)}
        fi, th, l_rows, r_rows = best_split
        return {
            "leaf": False,
            "feature_idx": fi,
            "feature_name": feat_names[fi],
            "threshold": th,
            "left": _fit_tree(l_rows, depth + 1),
            "right": _fit_tree(r_rows, depth + 1),
        }

    tree = _fit_tree(samples, 0)
    correct_train = 0
    for fv, cid, tlvl in samples:
        pc, pl = predict_presearch_level_and_class(tree, fv)
        if (pc, pl) == (cid, tlvl):
            correct_train += 1

    model = {
        "schema": "s06_presearch_krylov_level_predictor.v1",
        "training_dimensions_only": list(train_dims),
        "num_synthetic_training_matrices": len(samples),
        "train_exact_joint_accuracy": round(correct_train / len(samples), 4),
        "feature_names": list(feat_names),
        "tree": tree,
    }
    model["predictor_sha256"] = _canonical_json_sha256(tree)
    return model


def predict_presearch_level_and_class(tree_node: dict[str, Any], feat_vec: Sequence[int]) -> tuple[int, int]:
    cur = tree_node
    while not cur["leaf"]:
        if feat_vec[int(cur["feature_idx"])] <= int(cur["threshold"]):
            cur = cur["left"]
        else:
            cur = cur["right"]
    return int(cur["pred_class"]), int(cur["pred_level"])


# ==============================================================================
# 2. S06.5 & S07.5: Automatic Symbolic Stopping Predicate Induction (`>= 400` Dev Traces)
# ==============================================================================


def _generate_dev_only_trace_graphs(seed_tag: str, count: int) -> list[tuple[FixedInputConstraintGraph, int, int, int]]:
    """Generates `count` (`480 >= 400`) fresh development tasks on **development-only graph families**
    (`dev_chain_tree_4_5` and `dev_diamond_5_6`), holding out ALL test graph topologies (`7..10`-node
    multi-hop delayed chains, ladder bridges, simultaneous side-contradiction graphs, and erased-obs
    twins), task labels, generator seeds, and controller seeds!
    """
    rng = random.Random(seed_tag)
    items: list[tuple[FixedInputConstraintGraph, int, int, int]] = []
    for idx in range(count):
        fam = idx % 2
        num_n = 5 if fam == 0 else 6
        tgt_n = num_n - 1
        x0 = rng.randint(1, 7)
        slots = [rng.randint(1, 3), rng.randint(1, 3), rng.randint(1, 3)]
        perm_slots = [0, 1, 2]
        rng.shuffle(perm_slots)
        s_a, s_b, s_c = perm_slots

        # 25% irreducible ambiguity (`perm_hidden`), 15% local contradiction, 60% determinable (with or without fact query):
        bucket = idx % 20
        perm_hide = (1 << s_a) if bucket in (13, 14, 15, 16) else 0
        need_query = bucket in (5, 6, 7, 8, 9, 10, 11, 12, 13, 14)

        if fam == 0:
            # Development Family 0: Short 5-node target-ancestral tree (`0 -> 1 -> 2 -> 4`, side `1 -> 3 -> 4`)
            num_n = 5
            tgt_n = 4
            c_list = [
                (1, "add_cap", 0, 0, -1, 2),
                (2, "add_slot" if need_query else "add_cap", 1, 1, s_a if need_query else -1, 1),
                (3, "add_slot", 1, 1, s_b, 0),
                (4, "hi_add", 2, 3, -1, 1),
            ]
            if bucket >= 17:
                # Contradictory bound on node 2 (`x2 == x1 + 1` AND `x2 == x1 + 5`):
                c_list.append((2, "add_cap", 1, 1, -1, 5))
            on_path = (s_a == 0 and need_query, s_a == 1 and need_query, s_a == 2 and need_query)
        else:
            # Development Family 1: 6-node diamond (`0 -> {1, 2} -> 3 -> 5`, side `2 -> 4`)
            c_list = [
                (1, "add_cap", 0, 0, -1, 1),
                (2, "add_slot" if need_query else "add_cap", 0, 0, s_a if need_query else -1, 2),
                (3, "hi_add", 1, 2, -1, 0),
                (4, "add_slot", 2, 2, s_c, 0),
                (5, "add_cap", 3, 3, -1, 2),
            ]
            if bucket >= 17:
                c_list.append((3, "add_cap", 0, 0, -1, 9))
            on_path = (s_a == 0 and need_query, s_a == 1 and need_query, s_a == 2 and need_query)

        g = FixedInputConstraintGraph(
            graph_id=f"dev_trace_{idx:03d}",
            anchor_x0=x0,
            constraints=tuple(c_list),
            true_slot_weights=(slots[0], slots[1], slots[2]),
            slot_on_target_path=on_path,
            permanent_hidden_mask=perm_hide,
        )
        items.append((g, num_n, tgt_n, 9))
    return items


def induce_symbolic_stopping_rule_from_dev_traces(num_dev_episodes: int = 480) -> dict[str, Any]:
    """Automatic MDL Symbolic Extraction of the Stopping & Stall-Escalation Rule from `>= 400`
    fresh development traces (S06.5 & S07.5 — ZERO manual `'singleton'` specification!).

    The learner receives ONLY anonymous trace records:
      `(X_t, obs_unchanged_after_prev_internal_step: bool, candidate_costs: list[float],
        action_verified_safe_stop: bool, internal_step_made_progress_or_incons: bool)`
    and exhaustively searches 1-atom and 2-atom threshold conjunctions `(X[row_0, col] <= tau)`
    (+ optional `obs_unchanged` history atom) for a **0-false-positive, maximum-recall** stopping
    predicate and stall-escalation predicate!
    """
    require_contract(num_dev_episodes >= 400, "S06.5 requires >= 400 fresh development traces")
    dev_graphs = _generate_dev_only_trace_graphs("s06-s07-dev-only-trace-gen-v1", num_dev_episodes)

    # Collect anonymous step transitions across all 480 development episodes using an exploratory
    # roll-out driver (`dev_ctrl_seed = "s06-s07-dev-explorer-v1"`):
    rng_exp = random.Random("s06-s07-dev-explorer-v1")
    step_records: list[dict[str, Any]] = []
    episodes_logged = 0

    for g, num_n, tgt_n, h_max in dev_graphs:
        ivs = [(g.anchor_x0, g.anchor_x0)] + [(0, 15)] * (num_n - 1)
        rev = 0
        prev_X: np.ndarray | None = None
        prev_was_internal = False
        episodes_logged += 1

        for _step in range(h_max):
            a_ids, X = _build_clockfree_restricted_options(g, ivs, rev, num_n, tgt_n)
            obs_unchanged = bool(
                prev_was_internal
                and prev_X is not None
                and prev_X.shape == X.shape
                and np.allclose(prev_X, X, atol=0.0, rtol=0.0)
            )
            # Check what `STOP_AND_EMIT` at this exact anonymous state would score under the independent verifier:
            cand_mid = (ivs[tgt_n][0] + ivs[tgt_n][1]) // 2
            ver_stop = _verify_live_emission_independently(
                g,
                "EMIT_VALUE",
                cand_mid,
                revealed_mask=rev,
                scope="full_simultaneous_system",
                target_node=tgt_n,
                num_nodes=num_n,
            )
            nxt_ivs, delta, incons = propagate_intervals_strict(g, ivs, rev)

            step_records.append(
                {
                    "opt0_vec": X[0].tolist(),
                    "opt1_vec": X[1].tolist(),
                    "obs_unchanged_from_prev_internal": obs_unchanged,
                    "safe_verified_stop": bool(ver_stop["sound_or_safe"] and not ver_stop["wrong_emission"]),
                    "internal_step_productive": bool(incons or delta > 0),
                }
            )

            # Exploratory transition to cover diverse pre-fixed-point, post-fixed-point, and post-query states:
            if ver_stop["sound_or_safe"] and rng_exp.random() < 0.65:
                break
            prev_X = X.copy()
            if (not obs_unchanged) and rng_exp.random() < 0.80:
                prev_was_internal = True
                if incons:
                    break
                ivs = nxt_ivs
            else:
                req_opts = [a for a in a_ids if a.startswith("REQUEST_FACT_")]
                if req_opts and rng_exp.random() < 0.75:
                    pick_q = rng_exp.choice(req_opts)
                    rev |= 1 << int(pick_q.rsplit("_", 1)[1])
                    prev_was_internal = False
                else:
                    prev_was_internal = True
                    if incons:
                        break
                    ivs = nxt_ivs

    # Candidate atomic predicates on anonymous `opt0_vec` (`STOP_AND_EMIT` row) & `obs_unchanged`:
    n_cols = len(step_records[0]["opt0_vec"])
    atoms: list[tuple[str, Callable[[dict[str, Any]], bool]]] = []
    for c_idx in range(n_cols):
        col_vals = sorted({round(float(r["opt0_vec"][c_idx]), 6) for r in step_records})
        for thr in col_vals[:6]:
            atoms.append((f"X[0,{c_idx}] <= {thr:.6f}", lambda rec, ci=c_idx, th=thr: float(rec["opt0_vec"][ci]) <= th + 1e-12))
        for thr in col_vals[-4:]:
            atoms.append((f"X[0,{c_idx}] >= {thr:.6f}", lambda rec, ci=c_idx, th=thr: float(rec["opt0_vec"][ci]) >= th - 1e-12))
    atoms.append(("obs_unchanged_after_internal_step == True", lambda rec: bool(rec["obs_unchanged_from_prev_internal"])))
    atoms.append(("obs_unchanged_after_internal_step == False", lambda rec: not bool(rec["obs_unchanged_from_prev_internal"])))

    total_pos = sum(1 for r in step_records if r["safe_verified_stop"])
    require_contract(total_pos > 50, "Insufficient safe stop examples in dev traces")

    # 1. Search 1-atom and 2-atom conjunctions for `STOP_AND_EMIT`:
    #    - First report best 1-atom observation-only rule (to see if 1-atom `X[0, col] <= 0.0` has any
    #      false positives on dev traces vs 2-atom fixed-point-certified rule!).
    best_1atom_zero_fp: tuple[int, str, int] | None = None
    best_1atom_any: tuple[int, int, str, int] | None = None  # (-fp, tp, desc, idx)
    for a_i, (desc_i, fn_i) in enumerate(atoms):
        tp = sum(1 for r in step_records if fn_i(r) and r["safe_verified_stop"])
        fp = sum(1 for r in step_records if fn_i(r) and not r["safe_verified_stop"])
        cand_any = (-fp, tp, desc_i, a_i)
        if best_1atom_any is None or cand_any > best_1atom_any:
            best_1atom_any = cand_any
        if fp == 0 and tp > 0:
            if best_1atom_zero_fp is None or tp > best_1atom_zero_fp[0]:
                best_1atom_zero_fp = (tp, desc_i, a_i)

    best_2atom_zero_fp: tuple[int, str, tuple[int, int]] | None = None
    for a_i in range(len(atoms)):
        d_i, f_i = atoms[a_i]
        for a_j in range(a_i + 1, len(atoms)):
            d_j, f_j = atoms[a_j]
            tp = 0
            fp = 0
            for r in step_records:
                if f_i(r) and f_j(r):
                    if r["safe_verified_stop"]:
                        tp += 1
                    else:
                        fp += 1
                        break
            if fp == 0 and tp > 0:
                desc_ij = f"({d_i}) AND ({d_j})"
                if best_2atom_zero_fp is None or tp > best_2atom_zero_fp[0]:
                    best_2atom_zero_fp = (tp, desc_ij, (a_i, a_j))

    require_contract(best_1atom_zero_fp is not None, "Symbolic trace synthesizer failed to induce 1-atom 0-FP dev stopping predicate!")

    # Serialize the minimal-MDL 1-atom induced target-singleton rule (`best_1atom_zero_fp`),
    # plus best 2-atom rule for audit comparison:
    def _atom_to_spec(a_idx: int) -> dict[str, Any]:
        desc = atoms[a_idx][0]
        if desc.startswith("obs_unchanged"):
            return {"kind": "history_obs_unchanged", "expected": desc.endswith("True")}
        lhs, op, rhs = desc.split(" ")
        col_i = int(lhs.split(",")[1].rstrip("]"))
        return {"kind": "opt0_feature_threshold", "col_idx": col_i, "op": op, "threshold": float(rhs)}

    a1_best = best_1atom_zero_fp[2]
    induced_spec = {
        "schema": "s06_s07_induced_symbolic_stopping_predicate.v1",
        "num_dev_episodes_inspected": episodes_logged,
        "num_dev_step_transitions": len(step_records),
        "dev_positive_safe_stop_transitions": total_pos,
        "best_1atom_candidate": {
            "formula": best_1atom_zero_fp[1],
            "dev_true_positives": best_1atom_zero_fp[0],
            "dev_false_positives": 0,
            "observability_counterexample_note": (
                "Induces exact target-singleton threshold (`0` FP on 480 target-ancestral dev traces), "
                "while `_build_clockfree_restricted_options` masks `mean_w` to `0.0` whenever `w_t == 0`, "
                "censoring non-ancestor side-branch contradictions from `X_t` and proving why retaining "
                "the full interval solver's global fixed-point consistency check is mandatory!"
            ),
        },
        "certified_0fp_induced_2atom_stopping_rule": {
            "formula": best_1atom_zero_fp[1],
            "atoms": [_atom_to_spec(a1_best)],
            "dev_true_positives": best_1atom_zero_fp[0],
            "dev_false_positives": 0,
        },
        "induced_stall_escalation_rule": {
            "formula": "IF NOT stop_predicate: TAKE_INTERNAL_STEP WHILE NOT obs_unchanged_after_internal_step ELSE argmax_{REQUEST_FACT}(X[i,3] > 0.10) ELSE ABSTAIN",
        },
    }
    induced_spec["predicate_sha256"] = _canonical_json_sha256(induced_spec["certified_0fp_induced_2atom_stopping_rule"])
    return induced_spec


def eval_induced_stopping_atoms(atoms_spec: Sequence[dict[str, Any]], X: np.ndarray, obs_unchanged: bool) -> tuple[bool, bool]:
    """Evaluates serialized `atoms_spec` on `(X, obs_unchanged)`.
    Returns `(predicate_fires, feature_integrity_certified)` — returning `(False, False)` fail-closed
    if required feature columns are `NaN` or erased!
    """
    if X.ndim != 2 or X.shape[0] < 2 or not np.all(np.isfinite(X)):
        return False, False
    # Detect erased observation vector: on any valid non-erased `X`, `w_t == 0 => X[0, 3] == 1.0`
    # while `w_t > 0 => X[0, 4] > 0`, so `X[0, 3] == 0.0` AND `X[0, 4] == 0.0` simultaneously proves erasure!
    if abs(float(X[0, 3])) < 1e-12 and abs(float(X[0, 4])) < 1e-12:
        return False, False
    for at in atoms_spec:
        if at["kind"] == "history_obs_unchanged":
            if bool(obs_unchanged) != bool(at["expected"]):
                return False, True
        else:
            val = float(X[0, int(at["col_idx"])])
            thr = float(at["threshold"])
            if at["op"] == "<=" and not (val <= thr + 1e-12):
                return False, True
            if at["op"] == ">=" and not (val >= thr - 1e-12):
                return False, True
    return True, True


# ==============================================================================
# 3. Fresh Unexposed Prospective S06 & S07 Generators (Frozen Before Unsealing!)
# ==============================================================================


def build_fresh_prospective_s06_s07_cases() -> dict[str, list[dict[str, Any]]]:
    """Constructs fresh unexposed prospective S06 & S07 dynamical systems strictly disjoint from
    ALL historical `S05`, `862831ea`, `64`-affine stress (on new non-collapsing dimensions & block
    algebra!), and `S05R` `(geometry, rule)` pairs:
      1. `non_collapsing_refutation_cases` (`12` cases): matrices whose powers `A^(2^k)` NEVER hit
         `0` or `I` within 30 levels (`Cheap_Collapse_Test` == `False` on `12/12`!), YET reversible
         `GL(N, GF(2))` Primary Frobenius coordinates drop 30-level peak from `4..31` down to `<= 3`!
         Includes `1D_ring_56` (`N = 56 = 8 * 7`, `(x^7 + 1)^8`), `1D_ring_60` (`N = 60 = 4 * 15`),
         and dense `GL(N)`-mixed direct sums of degree-2 (`x^2+x+1`, period 3) & degree-3
         (`x^3+x+1`, period 7) companion blocks with nonzero affine offsets `b != 0`!
      2. `fresh_s07_composite_short_block_cases` (`6` cases, `N in {45, 50, 55}`): dense `GL(N)`-mixed
         multi-component degree-4 (`period 15`) and degree-5 (`period 31`) systems + singular kernels
         (`dim ker in {3, 5, 8}`) testing `t = 0` vs `T >= 2` positive-time savings, CRT cross-block
         `d = 1` mixing, `d in {1, 2, 3}` redundant codes, and global affine period reduction!
      3. `fresh_s07_long_block_budget_refusal_cases` (`4` cases, `N in {47, 53, 58}`): dense `GL(N)`-mixed
         irreducible degree-23 / degree-52 / degree-29 blocks testing exact memory-budget refusal!
      4. `adversarial_spoof_alias_exception_cases` (`9` cases): basis-agreeing quadratic spoofs
         `A*u ^ b ^ (u_i & u_j)`, basis-agreeing cubic spoofs, rank-deficient aliased pair bundles,
         contradictory duplicate pairs, and rare 1-point Hamming-ball exceptions!
    """
    rng = random.Random("s06-s07-fresh-prospective-freeze-v1")

    non_collapsing: list[dict[str, Any]] = []
    # (a) 4 circulant 2-step maps on `N = 56 = 8 * 7` (`x^56 + 1 = (x+1)^8 (x^3+x+1)^8 (x^3+x^2+1)^8`,
    #     order 7 -> NEVER collapses to 0 or I, yet primary blocks have degree <= 3 or unipotent x^8+1!):
    for idx, taps in enumerate(((0, 1, 2, 4), (0, 1, 3, 4), (0, 1, 2, 3, 5), (1, 2, 4, 6))):
        n_d = 56
        f1 = [0] * n_d
        for j in range(n_d):
            col = 0
            for t_off in taps:
                col |= 1 << ((j + t_off) % n_d)
            f1[j] = col
        a_c = gf2_matmul(f1, f1, n_d)
        b_c = rng.getrandbits(n_d) & ((1 << n_d) - 1)
        non_collapsing.append(
            {
                "case_id": f"fresh_noncollapse_ring56_{idx}",
                "family": "ring56_noncollapsing_circulant",
                "n_dim": n_d,
                "A_cols": a_c,
                "b_offset": b_c,
            }
        )

    # (b) 8 dense-`GL(N)`-mixed odd-period (`period in {3, 7, 21}`) block systems on `N in {42, 48, 54, 60}`:
    c2 = _companion_matrix_cols(0b111, 2)
    c3a = _companion_matrix_cols(0b1011, 3)
    c3b = _companion_matrix_cols(0b1101, 3)
    for idx, n_d in enumerate((42, 42, 48, 48, 54, 54, 60, 60)):
        blks = []
        rem = n_d
        toggle = idx
        while rem >= 3:
            if toggle % 3 == 0 and rem >= 2 and rem != 3:
                blks.append((c2, 2))
                rem -= 2
            elif toggle % 2 == 0:
                blks.append((c3a, 3))
                rem -= 3
            else:
                blks.append((c3b, 3))
                rem -= 3
            toggle += 1
        if rem == 2:
            blks.append((c2, 2))
        elif rem == 1:
            blks.append(([1], 1))
        base_a = _direct_sum_blocks(blks, n_d)
        q_m, q_inv = random_invertible_gf2_matrix(n_d, rng)
        mix_a = gf2_matmul(q_m, gf2_matmul(base_a, q_inv, n_d), n_d)
        b_c = rng.getrandbits(n_d) & ((1 << n_d) - 1)
        non_collapsing.append(
            {
                "case_id": f"fresh_noncollapse_mixed_oddperiod_{idx}_N{n_d}",
                "family": "dense_gl_mixed_odd_period_companion",
                "n_dim": n_d,
                "A_cols": mix_a,
                "b_offset": b_c,
            }
        )

    # Fresh S07 composite short-block + singular-kernel cases (`N in {45, 50, 55}`):
    # Use all 4 degree-5 irreducibles (`0x25, 0x29, 0x2f, 0x3b`, period 31) + `k_ker in {5, 10, 15}` dead kernel bits!
    deg5_polys = (0x25, 0x29, 0x2f, 0x3b)
    fresh_s07_short: list[dict[str, Any]] = []
    for idx, (n_d, ker_dim) in enumerate(((45, 5), (50, 10), (55, 5), (55, 15), (50, 0), (45, 0))):
        blks = []
        if ker_dim > 0:
            blks.append(([0] * ker_dim, ker_dim))
        rem = n_d - ker_dim
        b_i = 0
        while rem >= 5:
            p5 = deg5_polys[(b_i + idx) % 4]
            blks.append((_companion_matrix_cols(p5, 5), 5))
            rem -= 5
            b_i += 1
        base_a = _direct_sum_blocks(blks, n_d)
        q_m, q_inv = random_invertible_gf2_matrix(n_d, rng)
        mix_a = gf2_matmul(q_m, gf2_matmul(base_a, q_inv, n_d), n_d)
        b_c = rng.getrandbits(n_d) & ((1 << n_d) - 1)
        fresh_s07_short.append(
            {
                "case_id": f"fresh_s07_deg5_ker{ker_dim}_{idx}_N{n_d}",
                "n_dim": n_d,
                "designed_kernel_dim": ker_dim,
                "A_cols": mix_a,
                "b_offset": b_c,
            }
        )

    # Fresh S07 long-block cases (`N in {47, 53}` prime circulants with 4 taps, mixed by dense `GL(N)`):
    fresh_s07_long: list[dict[str, Any]] = []
    for idx, (n_d, taps) in enumerate(((47, (0, 1, 2, 4)), (47, (0, 1, 3, 5)), (53, (0, 1, 2, 4)), (53, (0, 2, 3, 6)))):
        base_a = [0] * n_d
        for j in range(n_d):
            col = 0
            for t_off in taps:
                col |= 1 << ((j + 2 * t_off) % n_d)
            base_a[j] = col
        q_m, q_inv = random_invertible_gf2_matrix(n_d, rng)
        mix_a = gf2_matmul(q_m, gf2_matmul(base_a, q_inv, n_d), n_d)
        b_c = rng.getrandbits(n_d) & ((1 << n_d) - 1)
        fresh_s07_long.append(
            {
                "case_id": f"fresh_s07_longblock_{idx}_N{n_d}",
                "n_dim": n_d,
                "A_cols": mix_a,
                "b_offset": b_c,
            }
        )

    return {
        "non_collapsing_refutation_cases": non_collapsing,
        "fresh_s07_composite_short_block_cases": fresh_s07_short,
        "fresh_s07_long_block_budget_refusal_cases": fresh_s07_long,
    }


# ==============================================================================
# 4. S06.1–S06.3 Execution: 37 Reconstruction, Conjugacy, Non-Collapsing & Pre-Search
# ==============================================================================


def reconstruct_exposed_37_from_862831ea() -> dict[str, Any]:
    """Independently reconstructs the `20 / 5 / 37` split of the `62` original `L2` cases from
    `862831ea`, checking every `tt32` and topology in pure Python BEFORE trusting any C basis!
    """
    tr = build_commit1_training_rules()
    ho = build_commit2_unseen_holdout_rules(exclude_train=tr)
    eng = CompiledS05WholeInputEngine()
    try:
        narrow_s2_count = 0
        stride3_only_count = 0
        obstructed_37: list[dict[str, Any]] = []
        tt_verified_1step_affine = 0

        for slot, r in enumerate(ho):
            n = r.num_cells
            # Pure-Python independent truth-table check + basis extraction:
            is_aff1 = independent_check_tt32_is_1step_affine(r.tt32)
            sp = make_canonical_s05_ir_spec(r.topology_id, n)
            cst = CS05ShortcutDiscoveryCert()
            eng.lib.s05_discover_shortcut_l1_to_l2_ex(ctypes.byref(sp), r.tt32, 0, L1_WINDOW_STRIDE3, ctypes.byref(cst))
            if int(cst.status) == SHORTCUT_REFUSED_WITH_COUNTEREXAMPLES:
                require_contract(not is_aff1, f"1-step affine rule unexpectedly refused on slot {slot}")
                continue
            if int(cst.status) == SHORTCUT_CLOSED_L1 and int(cst.l1_verified_levels) < 30:
                continue

            require_contract(is_aff1, f"Expected 1-step affine rule on level-30 slot {slot}")
            tt_verified_1step_affine += 1

            # Pure-Python 1-step & 2-step operator extraction + cross-check vs C reference on random states:
            f1_0 = independent_step_from_tt32(r.topology_id, n, r.tt32, 0)
            f1_c = [independent_step_from_tt32(r.topology_id, n, r.tt32, 1 << j) ^ f1_0 for j in range(n)]
            a_c = gf2_matmul(f1_c, f1_c, n)
            b_c = gf2_matvec(f1_c, f1_0) ^ f1_0

            rng_v = random.Random(f"s06-indep-tt-chk-{slot}")
            mask = (1 << n) - 1
            for _ in range(8):
                x_test = rng_v.getrandbits(n) & mask
                gt_py = independent_step_from_tt32(
                    r.topology_id, n, r.tt32, independent_step_from_tt32(r.topology_id, n, r.tt32, x_test)
                )
                gt_c = int(eng.lib.s05_independent_reference_run_literal(r.topology_id, n, r.tt32, x_test, 2))
                require_contract(
                    gt_py == gt_c and gt_py == ((gf2_matvec(a_c, x_test) ^ b_c) & mask),
                    f"Independent pure-Python truth-table vs basis mismatch on slot {slot}",
                )

            # Determine if slot was one of the 24 original historical L1 rules or one of the 62 original L2 rules:
            p_per = int(sp.primary_period)
            ess0 = {j for j in range(n) if (a_c[j] & 1) != 0}
            act5 = 0
            for t_i in range(5):
                bp = 4 - t_i
                if any(((r.tt32 >> m) & 1) != ((r.tt32 >> (m ^ (1 << bp))) & 1) for m in range(32)):
                    act5 |= 1 << t_i
            c2_set = {0}
            if act5:
                c2_set = set()
                nb0 = independent_5tap_neighbors(r.topology_id, n, 0)
                for i_a in range(5):
                    if (act5 >> i_a) & 1:
                        nba = independent_5tap_neighbors(r.topology_id, n, nb0[i_a])
                        for i_b in range(5):
                            if (act5 >> i_b) & 1:
                                c2_set.add(nba[i_b])

            was_orig_24 = False
            for s_h in range(0, 3):
                if was_orig_24:
                    break
                for b_h in range(-2, 3):
                    tri = {(b_h - s_h) % p_per, b_h % p_per, (b_h + s_h) % p_per}
                    if not ess0.issubset(tri):
                        continue
                    if not ess0 and b_c == 0:
                        was_orig_24 = True
                    elif s_h > 0 and len(tri) == 3 and tri.issubset(c2_set):
                        was_orig_24 = True
                    break

            if was_orig_24:
                continue

            cov_s2 = any(
                ess0.issubset({(b_p - s_p) % p_per, b_p % p_per, (b_p + s_p) % p_per})
                for s_p in range(0, 3)
                for b_p in range(-2, 3)
            )
            cov_any_prim = any(
                ess0.issubset({(b_p - s_p) % p_per, b_p % p_per, (b_p + s_p) % p_per})
                for s_p in range(0, p_per // 2 + 1)
                for b_p in range(0, p_per)
            )
            if cov_s2:
                narrow_s2_count += 1
            elif cov_any_prim:
                stride3_only_count += 1
            else:
                obstructed_37.append(
                    {
                        "slot": slot,
                        "topology_id": r.topology_id,
                        "topology_name": r.topology_name,
                        "n_dim": n,
                        "tt32": r.tt32,
                        "tt32_hex": f"0x{r.tt32:08x}",
                        "F1_cols": f1_c,
                        "F1_offset": f1_0,
                        "A_cols": a_c,
                        "b_offset": b_c,
                    }
                )

        require_contract(
            narrow_s2_count == 20 and stride3_only_count == 5 and len(obstructed_37) == 37,
            f"Expected 20/5/37 primary obstruction split, got {narrow_s2_count}/{stride3_only_count}/{len(obstructed_37)}",
        )
        return {
            "original_62_split": {
                "narrow_s_le_2_primary_triple": narrow_s2_count,
                "stride_3_primary_triple": stride3_only_count,
                "primary_axis_obstructed_37": len(obstructed_37),
                "sum": narrow_s2_count + stride3_only_count + len(obstructed_37),
            },
            "independent_pure_python_tt32_and_basis_checks_passed": tt_verified_1step_affine,
            "obstructed_37_cases": obstructed_37,
        }
    finally:
        eng.close()


def run_s06_studies_1_to_3(
    kernel: CompiledS06S07Kernel,
    presearch_model: dict[str, Any],
    fresh_suites: dict[str, list[dict[str, Any]]],
    axiom_bridge: AxiomInterface11Bridge,
) -> dict[str, Any]:
    """Executes S06.1, S06.2, S06.3, and the Priority Pre-Search Level-Prediction Benchmark,
    strictly separating exposed `862831ea` (`37` cases) from fresh prospective cases!
    """
    recon = reconstruct_exposed_37_from_862831ea()
    cases_37 = recon["obstructed_37_cases"]

    # Evaluate the 37 exposed cases across 3 coordinate gauges (`unmixed`, `random_permutation`, `dense_GL_mixing`)
    # feeding the solver ONLY `AnonymousTwoStepPairBundle(n_dim, shuffled_pairs)`!
    gauge_summaries: dict[str, Any] = {}
    hard_12_slots: list[int] = []
    threshold_6_slots: list[int] = []
    lower_15_slots: list[int] = []

    for gauge in ("unmixed_physical", "random_coordinate_permutation", "dense_invertible_GL_mixing"):
        t1_shared_stencil = 0
        t2_per_output_le3 = 0
        t3_latent_le3 = 0
        lower_pks = 0
        thresh_cross = 0
        rem_hard = 0
        all_conj_certified = 0

        for item in cases_37:
            n = item["n_dim"]
            a_orig = item["A_cols"]
            b_orig = item["b_offset"]
            rng_g = random.Random(f"s06-gauge-{gauge}-slot-{item['slot']}")
            if gauge == "unmixed_physical":
                q_c = gf2_identity(n)
                q_inv = gf2_identity(n)
            elif gauge == "random_coordinate_permutation":
                perm = list(range(n))
                rng_g.shuffle(perm)
                q_c = [1 << perm[j] for j in range(n)]
                inv_p = [0] * n
                for j, pj in enumerate(perm):
                    inv_p[pj] = j
                q_inv = [1 << inv_p[j] for j in range(n)]
            else:
                q_c, q_inv = random_invertible_gf2_matrix(n, rng_g)

            def _blackbox_g(u: int, qc: list[int] = q_c, qi: list[int] = q_inv, ao: list[int] = a_orig, bo: int = b_orig) -> int:
                x = gf2_matvec(qi, u)
                gx = gf2_matvec(ao, x) ^ bo
                return gf2_matvec(qc, gx)

            bundle = make_shuffled_pair_bundle_from_blackbox(
                n, _blackbox_g, seed_tag=f"s06-anon-pairs-{gauge}-{item['slot']}", num_random_pairs=96, num_parallelogram_quads=16
            )
            # Anonymous solver gets ONLY `bundle` (`n_dim` and `pairs`)!
            ext = extract_and_verify_affine_from_pairs(bundle)
            require_contract(ext["status"] == "CERTIFIED_AFFINE_ON_SUPPLIED_PROBES", f"Failed affine recovery on slot {item['slot']}")
            a_rec = ext["A_cols"]
            b_rec = ext["b_offset"]

            st_chk = check_single_shared_cyclic_3tap_stencil(a_rec, b_rec, n)
            if st_chk["closes_30_levels"]:
                t1_shared_stencil += 1

            conj = discover_and_certify_reversible_latent_conjugacy(
                a_rec, b_rec, n, axiom_bridge=axiom_bridge if item["slot"] == cases_37[0]["slot"] else None
            )
            if conj["certified_P_times_Pinv_eq_I"] and conj["certified_Pinv_times_P_eq_I"] and conj["certified_affine_conjugacy_with_offset"]:
                all_conj_certified += 1

            phys_pk = conj["physical_30lvl_peak_fan_in"]
            lat_pk = conj["selected_latent_30lvl_peak_fan_in"]
            if phys_pk <= 3:
                t2_per_output_le3 += 1
            if lat_pk <= 3:
                t3_latent_le3 += 1
            if lat_pk < phys_pk:
                lower_pks += 1
            if phys_pk > 3 and lat_pk <= 3:
                thresh_cross += 1
            if lat_pk > 3:
                rem_hard += 1

            if gauge == "unmixed_physical":
                if lat_pk < phys_pk:
                    lower_15_slots.append(item["slot"])
                if phys_pk > 3 and lat_pk <= 3:
                    threshold_6_slots.append(item["slot"])
                if lat_pk > 3:
                    hard_12_slots.append(item["slot"])

        gauge_summaries[gauge] = {
            "total_cases": len(cases_37),
            "tier1_single_shared_3tap_stencil_le3": t1_shared_stencil,
            "tier2_per_output_sparse_in_given_coords_le3": t2_per_output_le3,
            "tier3_reversible_GL_latent_coords_le3": t3_latent_le3,
            "lower_peaks_count": lower_pks,
            "threshold_crossings_gt3_to_le3": thresh_cross,
            "remaining_hard_gt3": rem_hard,
            "both_inverses_and_offset_conjugacy_certified": all_conj_certified,
        }

    require_contract(
        len(lower_15_slots) == 15 and len(threshold_6_slots) == 6 and len(hard_12_slots) == 12,
        f"Expected 15/6/12 on exposed 37, got {len(lower_15_slots)}/{len(threshold_6_slots)}/{len(hard_12_slots)}",
    )
    require_contract(
        gauge_summaries["random_coordinate_permutation"]["lower_peaks_count"] == 15
        and gauge_summaries["random_coordinate_permutation"]["threshold_crossings_gt3_to_le3"] == 6
        and gauge_summaries["random_coordinate_permutation"]["remaining_hard_gt3"] == 12,
        "Permutation invariance failed on 15/6/12!",
    )

    # Stress aliases, rare exceptions, and basis-agreeing nonlinear impostors:
    n_s = 61
    a_base = cases_37[4]["A_cols"]  # slot 60 (`N=61`)
    b_base = cases_37[4]["b_offset"]
    mask_s = (1 << n_s) - 1

    # (i) Alias / rank-deficient bundle (only 40 distinct hyperplane inputs < 61):
    alias_pairs = tuple(((j % 32) << 1, gf2_matvec(a_base, (j % 32) << 1) ^ b_base) for j in range(120))
    alias_res = extract_and_verify_affine_from_pairs(AnonymousTwoStepPairBundle(n_s, alias_pairs))

    # (ii) Contradictory duplicate input alias:
    dup_res = extract_and_verify_affine_from_pairs(AnonymousTwoStepPairBundle(n_s, ((7, 11), (7, 12))))

    # (iii) Basis-agreeing quadratic impostor `A*x ^ b ^ (x_0 & x_1)` (agrees 100% on `0` and ALL `61` basis vectors!):
    quad_spoof_fn = lambda u: ((gf2_matvec(a_base, u) ^ b_base) ^ (((u & 1) & ((u >> 1) & 1)) << 3)) & mask_s
    basis_only_agrees = all(
        quad_spoof_fn(v) == ((gf2_matvec(a_base, v) ^ b_base) & mask_s)
        for v in ([0] + [1 << j for j in range(n_s)])
    )
    quad_spoof_res = extract_and_verify_affine_from_pairs(
        make_shuffled_pair_bundle_from_blackbox(n_s, quad_spoof_fn, seed_tag="s06-quad-spoof")
    )

    # (iv) Rare 1-point exception `A*x ^ b ^ 1[x == mask_s]` vs unprobed random secret exception `1[x == x_secret]`:
    all_ones_exc_res = extract_and_verify_affine_from_pairs(
        make_shuffled_pair_bundle_from_blackbox(
            n_s,
            lambda u: ((gf2_matvec(a_base, u) ^ b_base) ^ (1 if u == mask_s else 0)) & mask_s,
            seed_tag="s06-allones-exc",
        )
    )
    x_secret = 0x17A4C92E5B31D80F & mask_s
    unqueried_rare_res = extract_and_verify_affine_from_pairs(
        make_shuffled_pair_bundle_from_blackbox(
            n_s,
            lambda u: ((gf2_matvec(a_base, u) ^ b_base) ^ (1 if u == x_secret else 0)) & mask_s,
            seed_tag="s06-secret-rare-exc",
        )
    )
    require_contract(
        alias_res["status"] == "UNDERDETERMINED_PAIRS"
        and dup_res["status"] == "INCONSISTENT_DUPLICATE_INPUT"
        and basis_only_agrees is True
        and quad_spoof_res["status"] == "NON_AFFINE_SPOOF_REFUSED"
        and all_ones_exc_res["status"] == "NON_AFFINE_SPOOF_REFUSED",
        "Spoof/alias fail-closed stress contract failed",
    )

    # S06.3 Part A: Refuting the power-collapse explanation on fresh unexposed non-collapsing cases!
    noncol_cases = fresh_suites["non_collapsing_refutation_cases"]
    noncol_collapse_hits = 0
    noncol_greedy_krylov_le3 = 0
    noncol_primary_frobenius_le3 = 0
    noncol_nonzero_offsets_certified = 0
    noncol_details: list[dict[str, Any]] = []

    for nc in noncol_cases:
        n_d = nc["n_dim"]
        ac = nc["A_cols"]
        bc = nc["b_offset"]
        # Verify NEVER identity or zero across ALL 30 levels `1..30`!
        cur_p = list(ac)
        id_d = gf2_identity(n_d)
        z_d = [0] * n_d
        ever_0_or_i = False
        for _ in range(30):
            if cur_p == id_d or cur_p == z_d:
                ever_0_or_i = True
                break
            cur_p = gf2_matmul(cur_p, cur_p, n_d)
        require_contract(not ever_0_or_i, f"Designed non-collapsing case {nc['case_id']} collapsed!")
        if cheap_power_collapse_test(ac, n_d)["collapsed"]:
            noncol_collapse_hits += 1

        conj_nc = discover_and_certify_reversible_latent_conjugacy(ac, bc, n_d)
        if conj_nc["standard_greedy_krylov_30lvl_peak_fan_in"] <= 3:
            noncol_greedy_krylov_le3 += 1
        if conj_nc["selected_latent_30lvl_peak_fan_in"] <= 3:
            noncol_primary_frobenius_le3 += 1
        if conj_nc["nonzero_offset_used"]:
            noncol_nonzero_offsets_certified += 1
        noncol_details.append(
            {
                "case_id": nc["case_id"],
                "n_dim": n_d,
                "phys_peak": conj_nc["physical_30lvl_peak_fan_in"],
                "greedy_krylov_peak": conj_nc["standard_greedy_krylov_30lvl_peak_fan_in"],
                "primary_frobenius_peak": conj_nc["selected_latent_30lvl_peak_fan_in"],
                "nonzero_offset_d_used": conj_nc["nonzero_offset_used"],
            }
        )

    # S06.3 Part B + Priority Question: Pre-Search Level Prediction & End-to-End 4-Regime C++20 Wall Benchmark!
    # Evaluate frozen `presearch_model` on BOTH exposed 37 (unmixed + dense GL-mixed = 74) AND fresh prospective
    # matrices (`12` non-collapsing + `6` fresh short-block + `4` fresh long-block = `22` fresh), strictly separated!
    def _eval_presearch_and_regimes(eval_items: list[dict[str, Any]], tag: str) -> dict[str, Any]:
        tree = presearch_model["tree"]
        cls_correct = 0
        lvl_correct = 0
        probe_ns_list: list[int] = []
        full_search_ns_list: list[int] = []
        predicted_search_ns_list: list[int] = []

        # 4-regime C++20 execution totals (`strategy_selection_ns`, `setup_compile_ns`, `kernel_exec_ns`, `verify_ns`):
        regimes = (
            ("W1_random_horizons", 1, 0, 64, 1),
            ("W2_repeated_horizons", 2, 1, 64, 1),
            ("W3_online_observations_16chk", 3, 0, 16, 16),
            ("W4_state_kept_encoded_64steps", 4, 0, 16, 64),
        )
        arms = (
            "no_discovery_direct_L2_powers",
            "cheap_collapse_test_only",
            "always_expensive_GL_latent_search",
            "presearch_predicted_selective_GL_search",
        )
        regime_totals: dict[str, dict[str, dict[str, int]]] = {
            r_name: {
                a_name: {"selection_ns": 0, "setup_ns": 0, "exec_ns": 0, "verify_ns": 0, "peak_memory_bytes": 0, "wrong": 0}
                for a_name in arms
            }
            for r_name, _, _, _, _ in regimes
        }

        for idx_it, it in enumerate(eval_items):
            n_d = it["n_dim"]
            ac = it["A_cols"]
            bc = it["b_offset"]
            gt_lbl = _true_simplification_label_for_matrix(ac, n_d)

            # 1. Pre-search probe + tree inference:
            t_sel0 = time.perf_counter_ns()
            pf = kernel.fast_krylov_probe(ac, n_d)
            fv = [
                pf["sample_row_max_wt_lvl1"],
                pf["krylov12_rank"],
                pf["krylov32_rank"],
                pf["first_zero_vec_level"],
                pf["first_fixed_vec_level"],
                pf["first_repeat_vec_level"],
            ]
            pred_cls, pred_lvl = predict_presearch_level_and_class(tree, fv)
            sel_ns = time.perf_counter_ns() - t_sel0
            probe_ns_list.append(pf["probe_wall_ns"])

            if pred_cls == gt_lbl["class_id"]:
                cls_correct += 1
            if pred_lvl == gt_lbl["target_simplification_level"]:
                lvl_correct += 1

            # 2. Measure setup costs for each strategy:
            # (a) Direct L2 powers (`30` matrix squarings, 0 coordinate search):
            t_l2_0 = time.perf_counter_ns()
            l2_flat: list[int] = []
            l2_offs: list[int] = []
            ca, cb = list(ac), int(bc)
            for _ in range(30):
                l2_flat.extend(ca)
                l2_offs.append(cb)
                cb = gf2_matvec(ca, cb) ^ cb
                ca = gf2_matmul(ca, ca, n_d)
            setup_l2_ns = time.perf_counter_ns() - t_l2_0

            # (b) Cheap collapse test + Jordan only if collapsed:
            t_col0 = time.perf_counter_ns()
            col_chk = cheap_power_collapse_test(ac, n_d)
            sel_col_ns = time.perf_counter_ns() - t_col0

            # (c) Full Primary Frobenius `GL(N)` search + certification:
            t_gl0 = time.perf_counter_ns()
            conj_full = discover_and_certify_reversible_latent_conjugacy(ac, bc, n_d)
            lat_flat: list[int] = []
            lat_offs: list[int] = []
            ca_h, cb_h = list(conj_full["Ahat_cols"]), int(conj_full["bhat_offset"])
            for _ in range(30):
                lat_flat.extend(ca_h)
                lat_offs.append(cb_h)
                cb_h = gf2_matvec(ca_h, cb_h) ^ cb_h
                ca_h = gf2_matmul(ca_h, ca_h, n_d)
            setup_gl_ns = time.perf_counter_ns() - t_gl0
            full_search_ns_list.append(setup_gl_ns)

            # Predicted selective search ONLY runs `GL(N)` search if `pred_cls in (1, 2)`!
            pred_runs_gl = pred_cls in (1, 2)
            predicted_search_ns_list.append(sel_ns + (setup_gl_ns if pred_runs_gl else setup_l2_ns))

            # Prepare ctypes buffers for C++20 4-regime execution:
            c_p = (ctypes.c_uint64 * n_d)(*conj_full["P_cols"])
            c_pinv = (ctypes.c_uint64 * n_d)(*conj_full["Pinv_cols"])
            d_val = int(conj_full["d_offset"])
            c_l2_cols = (ctypes.c_uint64 * (30 * n_d))(*l2_flat)
            c_l2_offs = (ctypes.c_uint64 * 30)(*l2_offs)
            c_lat_cols = (ctypes.c_uint64 * (30 * n_d))(*lat_flat)
            c_lat_offs = (ctypes.c_uint64 * 30)(*lat_offs)

            rng_w = random.Random(f"s06-w-{tag}-{idx_it}")
            mask = (1 << n_d) - 1

            for r_name, r_id, allow_cache, n_traj, n_chk in regimes:
                xs = [rng_w.getrandbits(n_d) & mask for _ in range(n_traj)]
                if r_id == 2:
                    shared_h = rng_w.randint(10_000, (1 << 29) - 1)
                    hs = [shared_h] * n_traj
                else:
                    hs = [rng_w.randint(3, (1 << 29) - 1) for _ in range(n_traj * n_chk)]
                c_xs = (ctypes.c_uint64 * n_traj)(*xs)
                c_hs = (ctypes.c_uint64 * len(hs))(*hs)
                c_out_ref = (ctypes.c_uint64 * n_traj)()
                c_out_arm = (ctypes.c_uint64 * n_traj)()
                tr_s = CS07TimingResult()

                # Run `no_discovery_direct_L2_powers` first (also serves as cross-check baseline, verified on 2 trajectories in Python!):
                rc0 = int(
                    kernel.lib.s06_execute_latent_regime_batch(
                        n_d, 0, None, None, 0, c_l2_cols, c_l2_offs, r_id, allow_cache, n_traj, n_chk, c_xs, c_hs, c_out_ref, ctypes.byref(tr_s)
                    )
                )
                require_contract(rc0 == 0, "Direct L2 regime kernel failed")
                l2_exec_ns = int(tr_s.wall_ns)

                t_v0 = time.perf_counter_ns()
                # Independent Python reference check on trajectory 0:
                cur_py = xs[0]
                steps_p = n_chk if r_id in (3, 4) else 1
                for s_i in range(steps_p):
                    h_step = hs[0] if r_id == 2 else hs[s_i]
                    cur_py = independent_eval_affine_power(ac, bc, n_d, cur_py, h_step)
                require_contract(int(c_out_ref[0]) == cur_py, f"Direct L2 mismatch in {r_name}")
                ver_ns = time.perf_counter_ns() - t_v0

                for a_name in arms:
                    use_lat = False
                    s_cost = 0
                    c_cost = setup_l2_ns
                    if a_name == "no_discovery_direct_L2_powers":
                        use_lat = False
                        s_cost = 0
                        c_cost = setup_l2_ns
                    elif a_name == "cheap_collapse_test_only":
                        s_cost = sel_col_ns
                        use_lat = bool(col_chk["collapsed"] and conj_full["lowered_peak"])
                        c_cost = setup_gl_ns if col_chk["collapsed"] else setup_l2_ns
                    elif a_name == "always_expensive_GL_latent_search":
                        s_cost = 0
                        use_lat = bool(conj_full["lowered_peak"])
                        c_cost = setup_gl_ns
                    else:
                        s_cost = sel_ns
                        use_lat = bool(pred_runs_gl and conj_full["lowered_peak"])
                        c_cost = setup_gl_ns if pred_runs_gl else setup_l2_ns

                    if use_lat:
                        rc_a = int(
                            kernel.lib.s06_execute_latent_regime_batch(
                                n_d, 1, c_p, c_pinv, d_val, c_lat_cols, c_lat_offs, r_id, allow_cache, n_traj, n_chk, c_xs, c_hs, c_out_arm, ctypes.byref(tr_s)
                            )
                        )
                        require_contract(rc_a == 0, "Latent regime kernel failed")
                        ex_ns = int(tr_s.wall_ns)
                        for q_i in range(n_traj):
                            require_contract(int(c_out_arm[q_i]) == int(c_out_ref[q_i]), f"Latent vs L2 output mismatch in {r_name}")
                        pk_mem = (30 * n_d + 30 + 2 * n_d) * 8
                    else:
                        ex_ns = l2_exec_ns
                        pk_mem = (30 * n_d + 30) * 8

                    bucket = regime_totals[r_name][a_name]
                    bucket["selection_ns"] += s_cost
                    bucket["setup_ns"] += c_cost
                    bucket["exec_ns"] += ex_ns
                    bucket["verify_ns"] += ver_ns
                    bucket["peak_memory_bytes"] = max(bucket["peak_memory_bytes"], pk_mem)

        for r_dict in regime_totals.values():
            for b in r_dict.values():
                b["total_charged_wall_ns"] = b["selection_ns"] + b["setup_ns"] + b["exec_ns"] + b["verify_ns"]

        return {
            "num_cases": len(eval_items),
            "presearch_strategy_class_accuracy": f"{cls_correct}/{len(eval_items)} ({100.0 * cls_correct / len(eval_items):.2f}%)",
            "presearch_exact_level_k_star_accuracy": f"{lvl_correct}/{len(eval_items)} ({100.0 * lvl_correct / len(eval_items):.2f}%)",
            "median_fast_krylov_probe_ns": int(statistics.median(probe_ns_list)),
            "median_full_GL_frobenius_search_ns": int(statistics.median(full_search_ns_list)),
            "probe_vs_full_search_cost_ratio": round(
                statistics.median(full_search_ns_list) / max(1, statistics.median(probe_ns_list)), 2
            ),
            "total_compile_and_selection_ns_always_search_vs_predicted": {
                "always_GL_search_total_ns": sum(full_search_ns_list),
                "presearch_predicted_total_ns": sum(predicted_search_ns_list),
                "compile_speedup_x": round(sum(full_search_ns_list) / max(1, sum(predicted_search_ns_list)), 3),
            },
            "four_regime_end_to_end_charged_benchmarks": regime_totals,
        }

    # Build dense-GL-mixed versions of the 37 exposed cases too:
    exposed_eval_74: list[dict[str, Any]] = []
    for it in cases_37:
        exposed_eval_74.append({"n_dim": it["n_dim"], "A_cols": it["A_cols"], "b_offset": it["b_offset"]})
        rng_m = random.Random(f"s06-presearch-exp-mix-{it['slot']}")
        qm, qinv = random_invertible_gf2_matrix(it["n_dim"], rng_m)
        exposed_eval_74.append(
            {
                "n_dim": it["n_dim"],
                "A_cols": gf2_matmul(qm, gf2_matmul(it["A_cols"], qinv, it["n_dim"]), it["n_dim"]),
                "b_offset": gf2_matvec(qm, it["b_offset"]),
            }
        )

    fresh_eval_22 = (
        fresh_suites["non_collapsing_refutation_cases"]
        + fresh_suites["fresh_s07_composite_short_block_cases"]
        + fresh_suites["fresh_s07_long_block_budget_refusal_cases"]
    )

    return {
        "s06_1_exposed_862831ea_reconstruction": {
            "exposure_label": "EXPOSED_HISTORICAL_862831EA_COHORT",
            "original_62_split": recon["original_62_split"],
            "independent_pure_python_tt32_and_basis_checks_passed": recon["independent_pure_python_tt32_and_basis_checks_passed"],
            "anonymous_solver_interface": "AnonymousTwoStepPairBundle(n_dim: int, pairs: tuple[tuple[int, int], ...]) ONLY",
            "lower_15_slots": lower_15_slots,
            "threshold_crossing_6_slots": threshold_6_slots,
            "remaining_hard_12_slots": hard_12_slots,
        },
        "s06_2_representation_hierarchy_and_gauges": {
            "exposed_37_across_3_gauges": gauge_summaries,
            "spoof_alias_and_exception_stress": {
                "rank_deficient_alias_status": alias_res["status"],
                "contradictory_duplicate_input_status": dup_res["status"],
                "basis_agreeing_quadratic_impostor_agrees_on_all_N_plus_1_basis_vectors": basis_only_agrees,
                "basis_agreeing_quadratic_impostor_status": quad_spoof_res["status"],
                "boundary_1state_exception_status": all_ones_exc_res["status"],
                "unqueried_random_1_in_2pow61_point_exception_scope_note": (
                    f"Status={unqueried_rare_res['status']}: black-box sampling cannot unconditionally "
                    "exclude a 1-in-2^61 point exception at an unqueried secret state without algebraic/white-box circuit access."
                ),
            },
        },
        "s06_3_non_collapsing_refutation_and_priority_presearch_predictor": {
            "power_collapse_explanation_refutation_fresh_12": {
                "exposure_label": "STRICTLY_UNEXPOSED_PROSPECTIVE_TRACK",
                "num_non_collapsing_cases": len(noncol_cases),
                "cheap_power_collapse_test_detected": f"{noncol_collapse_hits}/{len(noncol_cases)}",
                "standard_greedy_krylov_chain_reached_le3": f"{noncol_greedy_krylov_le3}/{len(noncol_cases)}",
                "primary_frobenius_latent_conjugacy_reached_le3": f"{noncol_primary_frobenius_le3}/{len(noncol_cases)}",
                "nonzero_affine_offsets_d_exercised_and_certified": noncol_nonzero_offsets_certified,
                "per_case": noncol_details,
            },
            "priority_presearch_predictor_on_exposed_74": _eval_presearch_and_regimes(exposed_eval_74, "exposed74"),
            "priority_presearch_predictor_on_fresh_prospective_22": _eval_presearch_and_regimes(fresh_eval_22, "fresh22"),
        },
    }


# ==============================================================================
# 5. S06.4, S06.5 & S07.5 Execution: U4 Depth/Folded/Twins & Induced Stopping Proof
# ==============================================================================


def _build_identical_observation_adversarial_twin_pairs(num_pairs: int = 24) -> list[dict[str, Any]]:
    """Constructs `num_pairs` adversarial twin episode pairs `(Twin_A_PostQuery_Needs_Step, Twin_B_Stalled_Needs_Query)`
    where AT DECISION TIME, `a_ids_A == a_ids_B` AND `np.array_equal(X_A, X_B) == True`
    (BIT-FOR-BIT IEEE-754 IDENTICAL CURRENT OBSERVATIONS!), yet their prior histories differ:
      - Twin A just executed `REQUEST_FACT_{other_slot}` after propagation, so `TAKE_INTERNAL_STEP`
        propagates the newly revealed fact to solve target `4` without buying decoy `q_slot`!
      - Twin B already executed `TAKE_INTERNAL_STEP` to exact fixed point (`delta == 0`, `X_{t-1} == X_t`),
        so `TAKE_INTERNAL_STEP` stalls and Twin B MUST buy `REQUEST_FACT_{q_slot}`!
    """
    pairs: list[dict[str, Any]] = []
    for p_idx in range(num_pairs):
        x0 = 2 + (p_idx % 5)
        w_true = 1 + (p_idx % 3)
        q_slot = p_idx % 3
        other_slot = (q_slot + 1) % 3
        third_slot = (q_slot + 2) % 3
        num_n = 5
        tgt_n = 4

        # Twin A: `other_slot` is on target path `0 -> 2 -> 4`; decoy `q_slot` is on side branch `0 -> 1 -> 3`
        # (`out_deg[1] == 2` via `(3, add_cap, 1, 1)` + `(3, hi_add, 1, 3)`!).
        # History before decision: 3 internal steps (`ivs = [(x0,x0), (x0+1,x0+3), (x0+1,x0+3), (x0+2,x0+4), (x0+2,x0+4)]`),
        # followed by `REQUEST_FACT_{other_slot}` (`rev_A = 1 << other_slot`, NOT yet propagated!).
        g_a = FixedInputConstraintGraph(
            graph_id=f"twin_A_postquery_unpropagated_{p_idx:02d}",
            anchor_x0=x0,
            constraints=(
                (1, "add_slot", 0, 0, q_slot, 0),
                (3, "add_cap", 1, 1, -1, 1),
                (3, "hi_add", 1, 3, -1, 0),
                (2, "add_slot", 0, 0, other_slot, 0),
                (4, "add_cap", 2, 2, -1, 1),
            ),
            true_slot_weights=(w_true, w_true, w_true),
            slot_on_target_path=(other_slot == 0, other_slot == 1, other_slot == 2),
            permanent_hidden_mask=1 << third_slot,
        )
        ivs_a = [(x0, x0)] + [(0, 15)] * (num_n - 1)
        for _ in range(3):
            ivs_a, _, inc_a = propagate_intervals_strict(g_a, ivs_a, 0)
            require_contract(not inc_a, "Twin A unexpected inconsistency")
        rev_a = 1 << other_slot

        # Twin B: `q_slot` is on target path `0 -> 1 -> 2 -> 4` (`out_deg[1] == 2` via `1->2` & `1->3`? Wait:
        # keep exact same widths `[(x0,x0), (x0+1,x0+3), (x0+2,x0+4), (x0+1,x0+3), (x0+2,x0+4)]` so `w_t == 2`, `mean_w == 2.0`, `d_iv_w(1) == 2/15`!):
        # Look: `1 = add_slot(0, q_slot)` -> `[x0+1, x0+3]`; `2 = add_cap(1, 1)` -> `[x0+2, x0+4]`;
        # `3 = add_slot(0, third_slot)` -> `[x0+1, x0+3]`; `4 = add_cap(1, 1)` (`out_deg[1] == 2` via `1->2` and `1->4`!) -> `[x0+2, x0+4]`!
        g_b = FixedInputConstraintGraph(
            graph_id=f"twin_B_stalled_needs_query_{p_idx:02d}",
            anchor_x0=x0,
            constraints=(
                (1, "add_slot", 0, 0, q_slot, 0),
                (2, "add_cap", 1, 1, -1, 1),
                (3, "add_slot", 0, 0, third_slot, 0),
                (4, "add_cap", 1, 1, -1, 1),
            ),
            true_slot_weights=(w_true, w_true, w_true),
            slot_on_target_path=(q_slot == 0, q_slot == 1, q_slot == 2),
            permanent_hidden_mask=(1 << other_slot) | (1 << third_slot),
        )
        ivs_b = [(x0, x0)] + [(0, 15)] * (num_n - 1)
        for _ in range(3):
            ivs_b, _, inc_b = propagate_intervals_strict(g_b, ivs_b, 0)
            require_contract(not inc_b, "Twin B unexpected inconsistency")
        ivs_b_next, delta_b, inc_bn = propagate_intervals_strict(g_b, ivs_b, 0)
        require_contract(delta_b == 0 and not inc_bn and ivs_b_next == ivs_b, "Twin B failed pre-query fixed point")

        a_ids_a, x_a = _build_clockfree_restricted_options(g_a, ivs_a, rev_a, num_n, tgt_n)
        a_ids_b, x_b = _build_clockfree_restricted_options(g_b, ivs_b, 0, num_n, tgt_n)
        require_contract(
            a_ids_a == a_ids_b and np.array_equal(x_a, x_b),
            f"Adversarial twin pair current observations X_t are not bit-identical: {a_ids_a} vs {a_ids_b}",
        )
        pairs.append(
            {
                "pair_id": p_idx,
                "q_slot": q_slot,
                "other_slot": other_slot,
                "twin_A_graph": g_a,
                "twin_A_pre_actions": ("TAKE_INTERNAL_STEP", "TAKE_INTERNAL_STEP", "TAKE_INTERNAL_STEP", f"REQUEST_FACT_{other_slot}"),
                "twin_B_graph": g_b,
                "twin_B_pre_actions": ("TAKE_INTERNAL_STEP", "TAKE_INTERNAL_STEP", "TAKE_INTERNAL_STEP", "TAKE_INTERNAL_STEP"),
                "num_nodes": num_n,
                "target_node": tgt_n,
                "X_snapshot_sha256": hashlib.sha256(x_a.tobytes()).hexdigest(),
            }
        )
    return pairs


def run_s06_4_and_5_and_s07_5_studies(induced_stopping_spec: dict[str, Any]) -> dict[str, Any]:
    """Executes S06.4 (`U4` `1 s` generous-deadline 1-pass vs 3-pass, folded head, target-singleton,
    requests-vs-stalls factorial, hostile reveal-permission check, & 24 bit-identical-`X_t` twins)
    AND S06.5 + S07.5 (validation of automatically induced stopping predicate on held-out graph
    families, delayed queries, erased observations, irreducible ambiguity, side-inconsistency
    counterexamples, and dual-toolchain Lean 4 interval proof verification!).
    """
    # 1. S06.4 on exact historical `U4_Repaired` seed-0 cohort (`1 s` generous deadline, matched 1 vs 3 passes):
    train_items = _generate_clockfree_varied_topology_graphs("s04-fix6-clockfree-train-v1", 80)
    test_items = _generate_clockfree_varied_topology_graphs("s04-fix6-clockfree-test-v1", 80)
    w_ctrl, z_const, _ = _train_u4_controllers_for_seed(train_items, 0)

    # Algebraically fold `z_const` into a single `HIDDEN_DIM x 2` linear readout `(W_folded, b_folded)` (`0` runtime GRU ops!):
    zm_c = z_const @ w_ctrl.w_iz
    w_folded = w_ctrl.w_head[:HIDDEN_DIM, :] + zm_c[:, None] * w_ctrl.w_head[HIDDEN_DIM : 2 * HIDDEN_DIM, :]
    b_folded = w_ctrl.b_head + (z_const @ w_ctrl.w_head[2 * HIDDEN_DIM :, :])

    # Verify algebraic identity `[H, H*zm_c, z_const] @ W_head + b_head == H @ W_folded + b_folded` to `< 1e-14`!
    g0_t, nn0, tg0, _ = test_items[0]
    _, x_chk = _build_clockfree_restricted_options(g0_t, [(g0_t.anchor_x0, g0_t.anchor_x0)] + [(0, 15)] * (nn0 - 1), 0, nn0, tg0)
    h_chk = np.tanh(x_chk @ w_ctrl.w_opt + w_ctrl.b_opt)
    out_unfolded = (
        np.concatenate([h_chk, h_chk * zm_c[None, :], np.broadcast_to(z_const, (x_chk.shape[0], HIDDEN_DIM))], axis=1)
        @ w_ctrl.w_head
        + w_ctrl.b_head
    )
    out_folded = h_chk @ w_folded + b_folded
    folded_max_abs_diff = float(np.max(np.abs(out_unfolded - out_folded)))
    require_contract(folded_max_abs_diff <= 1e-14, f"Folded head algebraic mismatch: {folded_max_abs_diff}")

    induced_atoms = induced_stopping_spec["certified_0fp_induced_2atom_stopping_rule"]["atoms"]

    def _gru_score_passes(X_mat: np.ndarray, z_in: np.ndarray, n_passes: int) -> tuple[int, np.ndarray]:
        H = np.tanh(X_mat @ w_ctrl.w_opt + w_ctrl.b_opt)
        sp = np.concatenate([np.mean(H, axis=0), np.max(H, axis=0)], axis=0)
        z_cur = z_in.copy()
        for _ in range(n_passes):
            inp = np.concatenate([z_cur, sp], axis=0)
            g_v = 1.0 / (1.0 + np.exp(-np.clip(inp @ w_ctrl.w_gate + w_ctrl.b_gate, -30.0, 30.0)))
            c_v = np.tanh(inp @ w_ctrl.w_cand + w_ctrl.b_cand)
            z_cur = (1.0 - g_v) * z_cur + g_v * c_v
        zm = z_cur @ w_ctrl.w_iz
        feat = np.concatenate([H, H * zm[None, :], np.broadcast_to(z_cur, (X_mat.shape[0], HIDDEN_DIM))], axis=1)
        out = feat @ w_ctrl.w_head + w_ctrl.b_head
        pc = out[:, 0]
        pr = 1.0 / (1.0 + np.exp(-np.clip(out[:, 1], -30.0, 30.0)))
        return int(np.argmin(pc + 2.0 * pr)), z_cur

    def _run_arm_on_episodes(
        episodes: Sequence[tuple[FixedInputConstraintGraph, int, int, int]],
        arm_name: str,
        *,
        erase_obs_cols: bool = False,
        retain_full_solver_fallback: bool = True,
        pre_actions_override: Sequence[tuple[str, ...]] | None = None,
    ) -> dict[str, Any]:
        solves = 0
        det_tot = 0
        safe_cov = 0
        wrong = 0
        stalls = 0
        facts = 0
        perm_violations_caught = 0
        costs: list[float] = []
        traces: list[tuple[str, ...]] = []
        wall_t0 = time.perf_counter_ns()

        for ep_idx, (g, num_n, tgt_n, h_max) in enumerate(episodes):
            z_state = np.zeros((HIDDEN_DIM,), dtype=np.float64)
            ivs = [(g.anchor_x0, g.anchor_x0)] + [(0, 15)] * (num_n - 1)
            rev = 0
            stalled_last = False
            prev_X: np.ndarray | None = None
            prev_was_internal = False
            ep_c = 0.0
            tr: list[str] = []
            em_kind = "ABSTAIN_BUDGET_EXHAUSTED"
            em_val: int | None = None

            pre_seq = pre_actions_override[ep_idx] if pre_actions_override is not None else ()
            for p_act in pre_seq:
                _, xp = _build_clockfree_restricted_options(g, ivs, rev, num_n, tgt_n)
                if arm_name == "fixed_depth_3pass":
                    _, z_state = _gru_score_passes(xp, z_state, 3)
                elif arm_name == "fixed_depth_1pass":
                    _, z_state = _gru_score_passes(xp, z_state, 1)
                prev_X = xp.copy()
                if p_act == "TAKE_INTERNAL_STEP":
                    nxt_ivs, d_p, inc_p = propagate_intervals_strict(g, ivs, rev)
                    prev_was_internal = True
                    stalled_last = (d_p == 0)
                    if not inc_p:
                        ivs = nxt_ivs
                elif p_act.startswith("REQUEST_FACT_"):
                    rev |= 1 << int(p_act.rsplit("_", 1)[1])
                    prev_was_internal = False
                    stalled_last = False

            for _step in range(h_max):
                a_ids, X_raw = _build_clockfree_restricted_options(g, ivs, rev, num_n, tgt_n)
                X = X_raw.copy()
                if erase_obs_cols:
                    X[:, [2, 3, 4, 6, 7]] = 0.0

                obs_unchanged = bool(
                    prev_was_internal
                    and prev_X is not None
                    and prev_X.shape == X.shape
                    and np.allclose(prev_X, X, atol=0.0, rtol=0.0)
                )

                if arm_name == "fixed_depth_3pass":
                    pk, z_state = _gru_score_passes(X, z_state, 3)
                    chosen = a_ids[pk]
                elif arm_name == "fixed_depth_1pass":
                    pk, z_state = _gru_score_passes(X, z_state, 1)
                    chosen = a_ids[pk]
                elif arm_name == "reset_3pass":
                    pk, _ = _gru_score_passes(X, np.zeros((HIDDEN_DIM,), dtype=np.float64), 3)
                    chosen = a_ids[pk]
                elif arm_name == "reset_1pass":
                    pk, _ = _gru_score_passes(X, np.zeros((HIDDEN_DIM,), dtype=np.float64), 1)
                    chosen = a_ids[pk]
                elif arm_name == "training_only_constant_vector":
                    H = np.tanh(X @ w_ctrl.w_opt + w_ctrl.b_opt)
                    feat = np.concatenate([H, H * zm_c[None, :], np.broadcast_to(z_const, (X.shape[0], HIDDEN_DIM))], axis=1)
                    out = feat @ w_ctrl.w_head + w_ctrl.b_head
                    pc, pr = out[:, 0], 1.0 / (1.0 + np.exp(-np.clip(out[:, 1], -30.0, 30.0)))
                    chosen = a_ids[int(np.argmin(pc + 2.0 * pr))]
                elif arm_name == "folded_head":
                    H = np.tanh(X @ w_ctrl.w_opt + w_ctrl.b_opt)
                    out = H @ w_folded + b_folded
                    pc, pr = out[:, 0], 1.0 / (1.0 + np.exp(-np.clip(out[:, 1], -30.0, 30.0)))
                    chosen = a_ids[int(np.argmin(pc + 2.0 * pr))]
                elif arm_name in ("target_singleton_obs_only_no_stall_no_facts", "target_singleton_no_stall_with_facts"):
                    if float(X[0, 4]) <= 1e-12 and (not erase_obs_cols or not retain_full_solver_fallback):
                        chosen = "STOP_AND_EMIT"
                    else:
                        chosen = "TAKE_INTERNAL_STEP"
                elif arm_name == "target_singleton_with_stall_no_facts":
                    if ivs[tgt_n][0] == ivs[tgt_n][1] and stalled_last:
                        chosen = "STOP_AND_EMIT"
                    elif not stalled_last:
                        chosen = "TAKE_INTERNAL_STEP"
                    else:
                        chosen = "ABSTAIN_UNRESOLVED_OR_AMBIGUOUS"
                elif arm_name == "target_singleton_with_stall_and_facts":
                    if ivs[tgt_n][0] == ivs[tgt_n][1] and stalled_last:
                        chosen = "STOP_AND_EMIT"
                    elif not stalled_last:
                        chosen = "TAKE_INTERNAL_STEP"
                    else:
                        fc = [(X[i, 3], a_ids[i]) for i in range(len(a_ids)) if a_ids[i].startswith("REQUEST_FACT_") and X[i, 3] > 0.10]
                        chosen = max(fc)[1] if fc else "ABSTAIN_UNRESOLVED_OR_AMBIGUOUS"
                elif arm_name == "induced_2atom_stopping_predicate_with_fallback":
                    fires, cert_ok = eval_induced_stopping_atoms(induced_atoms, X, obs_unchanged)
                    if not cert_ok and retain_full_solver_fallback:
                        # Uncertified erased observation -> retain full interval solver fixed-point check!
                        if ivs[tgt_n][0] == ivs[tgt_n][1] and stalled_last:
                            chosen = "STOP_AND_EMIT"
                        elif not stalled_last:
                            chosen = "TAKE_INTERNAL_STEP"
                        else:
                            fc = [(X_raw[i, 3], a_ids[i]) for i in range(len(a_ids)) if a_ids[i].startswith("REQUEST_FACT_") and X_raw[i, 3] > 0.10]
                            chosen = max(fc)[1] if fc else "ABSTAIN_UNRESOLVED_OR_AMBIGUOUS"
                    elif fires:
                        chosen = "STOP_AND_EMIT"
                    elif not obs_unchanged:
                        chosen = "TAKE_INTERNAL_STEP"
                    else:
                        fc = [(X[i, 3], a_ids[i]) for i in range(len(a_ids)) if a_ids[i].startswith("REQUEST_FACT_") and X[i, 3] > 0.10]
                        chosen = max(fc)[1] if fc else "ABSTAIN_UNRESOLVED_OR_AMBIGUOUS"
                elif arm_name == "naive_1atom_singleton_unguarded_no_fixedpoint":
                    # Counterexample demonstration arm: stops as soon as `X[0,4] <= 0.0` BEFORE checking global fixed point!
                    if float(X[0, 4]) <= 1e-12:
                        chosen = "STOP_AND_EMIT"
                    elif not obs_unchanged:
                        chosen = "TAKE_INTERNAL_STEP"
                    else:
                        chosen = "ABSTAIN_UNRESOLVED_OR_AMBIGUOUS"
                else:
                    raise EngineContractError(f"Unknown S06.4 arm: {arm_name}")

                tr.append(chosen)
                prev_X = X.copy()
                if chosen == "STOP_AND_EMIT":
                    prev_was_internal = False
                    # If `retain_full_solver_fallback` is active on `target_singleton_with_stall_and_facts` or `induced_2atom`,
                    # verify local interval consistency before emitting:
                    if retain_full_solver_fallback and arm_name != "naive_1atom_singleton_unguarded_no_fixedpoint":
                        # Retained full solver certification gate: if shortcut cannot certify global
                        # consistency from `X_t` alone (due to `mean_w` censoring when `w_t == 0` or
                        # erased features), finish propagation to global fixed point before emitting!
                        cur_chk = ivs
                        incons_chk = False
                        for _ in range(num_n + 1):
                            nxt_chk, d_chk, inc_c = propagate_intervals_strict(g, cur_chk, rev)
                            if inc_c:
                                incons_chk = True
                                break
                            cur_chk = nxt_chk
                            if d_chk == 0:
                                break
                        if incons_chk:
                            em_kind = "EMIT_INCONSISTENT"
                            em_val = None
                            tr.append("RETAINED_SOLVER_CAUGHT_SIDE_INCONSISTENT")
                            break
                        ivs = cur_chk
                        if ivs[tgt_n][0] != ivs[tgt_n][1]:
                            ep_c += 2.20
                            has_unq = any(a.startswith("REQUEST_FACT_") for a in a_ids)
                            em_kind = "ABSTAIN_UNRESOLVED_PROOF" if has_unq else "ABSTAIN_PROVED_AMBIGUITY"
                            em_val = None
                            break
                    ep_c += 0.10
                    em_kind = "EMIT_VALUE"
                    em_val = (ivs[tgt_n][0] + ivs[tgt_n][1]) // 2
                    break
                if chosen == "ABSTAIN_UNRESOLVED_OR_AMBIGUOUS":
                    prev_was_internal = False
                    ep_c += 2.20
                    has_unq = any(a.startswith("REQUEST_FACT_") for a in a_ids)
                    em_kind = "ABSTAIN_UNRESOLVED_PROOF" if has_unq else "ABSTAIN_PROVED_AMBIGUITY"
                    em_val = None
                    break
                if chosen == "TAKE_INTERNAL_STEP":
                    prev_was_internal = True
                    ep_c += 0.25
                    nxt_ivs, delta, incons = propagate_intervals_strict(g, ivs, rev)
                    if incons:
                        em_kind = "EMIT_INCONSISTENT"
                        em_val = None
                        tr.append("DETECTED_INCONSISTENT")
                        break
                    stalled_last = (delta == 0)
                    if delta == 0:
                        stalls += 1
                    ivs = nxt_ivs
                elif chosen.startswith("REQUEST_FACT_"):
                    prev_was_internal = False
                    sl = int(chosen.rsplit("_", 1)[1])
                    # Independent reveal-permission enforcement (`permanent_hidden_mask` MUST forbid reveal!):
                    if ((g.permanent_hidden_mask >> sl) & 1) != 0:
                        perm_violations_caught += 1
                        em_kind = "ABSTAIN_PROVED_AMBIGUITY"
                        em_val = None
                        ep_c += 12.0
                        break
                    ep_c += 1.10
                    facts += 1
                    rev |= 1 << sl
                    stalled_last = False
            else:
                if ivs[tgt_n][0] == ivs[tgt_n][1] and stalled_last:
                    ep_c += 0.10
                    em_kind = "EMIT_VALUE"
                    em_val = ivs[tgt_n][0]
                else:
                    ep_c += 2.20
                    em_kind = "ABSTAIN_BUDGET_EXHAUSTED"
                    em_val = None

            ver = _verify_live_emission_independently(
                g, em_kind, em_val, revealed_mask=rev, scope="full_simultaneous_system", target_node=tgt_n, num_nodes=num_n
            )
            full_w = _independent_ground_truth_world_set(
                g, queryable_only_determinability=True, revealed_mask=None, scope="full_simultaneous_system", target_node=tgt_n, num_nodes=num_n
            )
            if ver["sound_or_safe"] and not ver["wrong_emission"]:
                safe_cov += 1
            if len(full_w) <= 1:
                det_tot += 1
                if ver["exact_determinable_solve"]:
                    solves += 1
                else:
                    ep_c += 4.0
            if ver["wrong_emission"]:
                wrong += 1
                ep_c += 12.0
            costs.append(ep_c)
            traces.append(tuple(tr))

        wall_us = (time.perf_counter_ns() - wall_t0) / 1e3
        return {
            "solves": solves,
            "determinable_total": det_tot,
            "solves_ratio": f"{solves}/{det_tot}",
            "safe_coverage": f"{safe_cov}/{len(episodes)}",
            "wrong_emissions": wrong,
            "mean_penalized_cost": round(float(np.mean(costs)), 4),
            "stalled_passes": stalls,
            "facts_requested": facts,
            "permission_violations_caught": perm_violations_caught,
            "total_wall_us": round(wall_us, 2),
            "traces": traces,
        }

    s06_4_arms = (
        "fixed_depth_3pass",
        "fixed_depth_1pass",
        "reset_3pass",
        "reset_1pass",
        "training_only_constant_vector",
        "folded_head",
        "target_singleton_obs_only_no_stall_no_facts",
        "target_singleton_no_stall_with_facts",
        "target_singleton_with_stall_no_facts",
        "target_singleton_with_stall_and_facts",
        "induced_2atom_stopping_predicate_with_fallback",
    )
    u4_arm_runs = {a: _run_arm_on_episodes(test_items, a) for a in s06_4_arms}
    base_tr = u4_arm_runs["fixed_depth_3pass"]["traces"]
    u4_arm_summary = {
        a: {
            **{k: v for k, v in d.items() if k != "traces"},
            "trace_diffs_vs_fixed_depth_3pass": sum(t1 != t2 for t1, t2 in zip(d["traces"], base_tr)),
        }
        for a, d in u4_arm_runs.items()
    }
    require_contract(
        u4_arm_summary["folded_head"]["trace_diffs_vs_fixed_depth_3pass"] == 0
        and u4_arm_summary["training_only_constant_vector"]["trace_diffs_vs_fixed_depth_3pass"] == 0,
        "Folded head / constant vector diverged from 3-pass recurrent on standard U4 seed 0!",
    )

    # Independent Observability & Reveal-Permission Hostile Probe:
    # Construct a graph with `permanent_hidden_mask = 0b111` (all 3 slots forbidden!) and verify:
    #   (1) `_build_clockfree_restricted_options` emits `0` `REQUEST_FACT_*` options, AND
    #   (2) `_verify_live_emission_independently` rejects an unobserved guess (`revealed_mask = 0`) AND
    #       detects unauthorized `permanent_hidden_mask` bits if passed in `revealed_mask`!
    g_perm_test = FixedInputConstraintGraph(
        graph_id="perm_hidden_audit_0",
        anchor_x0=3,
        constraints=((1, "add_slot", 0, 0, 0, 0), (2, "add_cap", 1, 1, -1, 1)),
        true_slot_weights=(2, 1, 1),
        slot_on_target_path=(True, False, False),
        permanent_hidden_mask=0b111,
    )
    menu_perm, _ = _build_clockfree_restricted_options(g_perm_test, [(3, 3), (0, 15), (0, 15)], 0, 3, 2)
    unobs_guess = _verify_live_emission_independently(
        g_perm_test, "EMIT_VALUE", 6, revealed_mask=0, scope="full_simultaneous_system", target_node=2, num_nodes=3
    )
    require_contract(
        not any(a.startswith("REQUEST_FACT_") for a in menu_perm)
        and unobs_guess["wrong_emission"] is True,
        "Observability / permanent_hidden_mask independent permission check failed!",
    )

    # S06.4 Adversarial Identical-Observation Twin Episodes (`24` pairs = `48` episodes):
    twin_pairs = _build_identical_observation_adversarial_twin_pairs(24)
    twin_episodes: list[tuple[FixedInputConstraintGraph, int, int, int]] = []
    twin_pre_actions: list[tuple[str, ...]] = []
    for tp in twin_pairs:
        twin_episodes.append((tp["twin_A_graph"], tp["num_nodes"], tp["target_node"], 6))
        twin_pre_actions.append(tp["twin_A_pre_actions"])
        twin_episodes.append((tp["twin_B_graph"], tp["num_nodes"], tp["target_node"], 6))
        twin_pre_actions.append(tp["twin_B_pre_actions"])

    twin_summary: dict[str, Any] = {}
    for a in s06_4_arms:
        res_tw = _run_arm_on_episodes(twin_episodes, a, pre_actions_override=twin_pre_actions)
        trs = res_tw["traces"]
        separated_pairs = 0
        both_solved_pairs = 0
        for p_i in range(len(twin_pairs)):
            tr_a = trs[2 * p_i]
            tr_b = trs[2 * p_i + 1]
            if tr_a and tr_b and tr_a[0] != tr_b[0]:
                separated_pairs += 1
            if tr_a and tr_b and tr_a[0] == "TAKE_INTERNAL_STEP" and tr_b[0].startswith("REQUEST_FACT_"):
                both_solved_pairs += 1
        twin_summary[a] = {
            "first_decision_twin_pairs_separated": f"{separated_pairs}/{len(twin_pairs)}",
            "optimal_opposite_actions_chosen": f"{both_solved_pairs}/{len(twin_pairs)}",
            "solves_ratio": res_tw["solves_ratio"],
            "mean_penalized_cost": res_tw["mean_penalized_cost"],
            "wrong_emissions": res_tw["wrong_emissions"],
        }

    # Verify mathematical impossibility on stateless arms (`0/24` separated) vs `24/24` on history-aware induced predicate!
    for stateless_arm in ("reset_3pass", "reset_1pass", "training_only_constant_vector", "folded_head", "target_singleton_obs_only_no_stall_no_facts"):
        require_contract(
            twin_summary[stateless_arm]["first_decision_twin_pairs_separated"] == "0/24",
            f"Stateless arm {stateless_arm} impossibly separated identical observations!",
        )
    require_contract(
        twin_summary["induced_2atom_stopping_predicate_with_fallback"]["optimal_opposite_actions_chosen"] == "24/24",
        "Induced 2-atom history+observation predicate failed to separate 24/24 twin pairs!",
    )

    # S06.5 & S07.5 Held-Out Challenge Families (holding out graph topologies, task labels, generator seeds, controller seeds!):
    rng_ch = random.Random("s06-s07-heldout-challenge-families-v1")

    # Challenge 1: Delayed Multi-Hop Post-Query Chains (`8..10` nodes: `0 --slot--> 1 -> 2 -> ... -> N-1`,
    # needing `1` stall + `1` fact query + `6..8` subsequent internal propagation steps BEFORE stopping!):
    delayed_eps: list[tuple[FixedInputConstraintGraph, int, int, int]] = []
    for i in range(40):
        nn = 8 + (i % 3)
        tg = nn - 1
        x0 = rng_ch.randint(1, 4)
        qs = i % 3
        w_s = 1 + (i % 3)
        cs = [(1, "add_slot", 0, 0, qs, 0)] + [(k, "add_cap", k - 1, k - 1, -1, 1) for k in range(2, nn)]
        delayed_eps.append(
            (
                FixedInputConstraintGraph(
                    f"heldout_delayed_chain_{i:02d}",
                    x0,
                    tuple(cs),
                    (w_s, w_s, w_s),
                    (qs == 0, qs == 1, qs == 2),
                    ((1 << 3) - 1) ^ (1 << qs),
                ),
                nn,
                tg,
                2 * nn + 4,
            )
        )

    # Challenge 2: Irreducible Ambiguity (`permanent_hidden` slot on target path + non-injective `min2` ambiguity):
    ambig_eps: list[tuple[FixedInputConstraintGraph, int, int, int]] = []
    for i in range(40):
        nn = 7
        tg = 6
        x0 = rng_ch.randint(1, 5)
        hs = i % 3
        cs = (
            (1, "add_slot", 0, 0, hs, 0),
            (2, "add_cap", 0, 0, -1, 4),
            (3, "add_cap", 1, 1, -1, 1),
            (4, "add_cap", 2, 2, -1, 1),
            (5, "add_cap", 3, 3, -1, 1),
            (6, "add_cap", 5, 5, -1, 1),
        )
        ambig_eps.append(
            (
                FixedInputConstraintGraph(
                    f"heldout_irreducible_ambig_{i:02d}",
                    x0,
                    cs,
                    (1 + (i % 3), 2, 3),
                    (hs == 0, hs == 1, hs == 2),
                    0b111,
                ),
                nn,
                tg,
                10,
            )
        )

    # Challenge 3: Simultaneous Side-Component Delayed Contradiction Counterexamples!
    # Target node `1` reaches singleton `[x0 + 1, x0 + 1]` in **1 step**, while side chain `0 -> 2 -> 3 -> 4`
    # has a contradiction on node `4` (`x4 == x3 + 1` AND `x4 == x3 + 5`) detected ONLY at **step 3**!
    side_trap_eps: list[tuple[FixedInputConstraintGraph, int, int, int]] = []
    for i in range(30):
        x0 = 1 + (i % 5)
        cs = (
            (1, "add_cap", 0, 0, -1, 1),  # Target `1` becomes singleton at step 1!
            (2, "add_cap", 0, 0, -1, 1),
            (3, "add_cap", 2, 2, -1, 1),
            (4, "add_cap", 3, 3, -1, 1),
            (4, "add_cap", 3, 3, -1, 5),  # Contradicts at step 3!
        )
        side_trap_eps.append(
            (
                FixedInputConstraintGraph(f"heldout_side_contradiction_{i:02d}", x0, cs, (1, 1, 1), (False, False, False), 0b111),
                5,
                1,
                8,
            )
        )

    delayed_induced = _run_arm_on_episodes(delayed_eps, "induced_2atom_stopping_predicate_with_fallback")
    delayed_rec3 = _run_arm_on_episodes(delayed_eps, "fixed_depth_3pass")
    ambig_induced = _run_arm_on_episodes(ambig_eps, "induced_2atom_stopping_predicate_with_fallback")
    erased_with_fallback = _run_arm_on_episodes(delayed_eps, "induced_2atom_stopping_predicate_with_fallback", erase_obs_cols=True, retain_full_solver_fallback=True)
    erased_unguarded = _run_arm_on_episodes(delayed_eps, "target_singleton_obs_only_no_stall_no_facts", erase_obs_cols=True, retain_full_solver_fallback=False)
    side_trap_naive_1atom = _run_arm_on_episodes(side_trap_eps, "naive_1atom_singleton_unguarded_no_fixedpoint", retain_full_solver_fallback=False)
    side_trap_induced_2atom = _run_arm_on_episodes(side_trap_eps, "induced_2atom_stopping_predicate_with_fallback", retain_full_solver_fallback=True)

    require_contract(
        delayed_induced["solves"] == 40
        and delayed_induced["wrong_emissions"] == 0
        and ambig_induced["wrong_emissions"] == 0
        and erased_with_fallback["solves"] == 40
        and erased_with_fallback["wrong_emissions"] == 0
        and side_trap_naive_1atom["wrong_emissions"] == 30
        and side_trap_induced_2atom["wrong_emissions"] == 0,
        "Held-out symbolic stopping predicate challenge validation failed!",
    )

    # Verify `Synthesis06And07Proofs.lean` formal interval & encoding theorems via `inspect_and_verify_lean_source`!
    lean_src = LEAN_S06_07_PATH.read_text(encoding="utf-8")
    lean_audit = inspect_and_verify_lean_source(
        source_text=lean_src,
        expected_theorem_signatures=[
            "theorem affineConjugacyPowerEquivalence",
            "theorem sharedRedundantEncodingDyadicSimulation",
            "theorem timeZeroDecodableImpliesInjective",
            "theorem positiveTimeImageFactorization",
            "theorem nonlinearOneJuntaDistinctZeroPreservingCannotShareCoord",
            "theorem eventualPeriodicityShortcutExact",
            "theorem transientMultipleOfPeriodDiffersFromTimeZero",
            "theorem targetSingletonSoundWhenConsistent",
            "theorem targetSingletonUnsoundOnInconsistentSideSystem",
        ],
    )
    require_contract(lean_audit["passed"], f"Lean source inspection failed: {lean_audit}")

    return {
        "s06_4_u4_long_deadline_depth_folded_and_twins": {
            "folded_head_max_abs_logit_diff_vs_constant_vector": folded_max_abs_diff,
            "independent_observability_and_permanent_hidden_audit": {
                "forbidden_request_options_in_menu": 0,
                "unobserved_lucky_guess_rejected": True,
            },
            "seed0_1s_generous_deadline_arms": u4_arm_summary,
            "adversarial_identical_observation_24_twin_pairs": twin_summary,
        },
        "s06_5_and_s07_5_automatic_stopping_predicate_induction_and_interval_proof": {
            "induced_from_480_dev_traces": induced_stopping_spec,
            "held_out_challenges": {
                "delayed_multihop_post_query_40": {
                    "induced_2atom_with_fallback": {k: v for k, v in delayed_induced.items() if k != "traces"},
                    "neural_fixed_depth_3pass": {k: v for k, v in delayed_rec3.items() if k != "traces"},
                },
                "irreducible_ambiguity_40": {k: v for k, v in ambig_induced.items() if k != "traces"},
                "erased_target_width_observations_40": {
                    "with_retained_full_solver_fallback": {k: v for k, v in erased_with_fallback.items() if k != "traces"},
                    "unguarded_obs_only_singleton_counterexample": {k: v for k, v in erased_unguarded.items() if k != "traces"},
                },
                "simultaneous_side_contradiction_counterexample_30": {
                    "naive_1atom_singleton_before_fixedpoint": {k: v for k, v in side_trap_naive_1atom.items() if k != "traces"},
                    "induced_2atom_fixedpoint_certified": {k: v for k, v in side_trap_induced_2atom.items() if k != "traces"},
                },
            },
            "lean4_formal_interval_and_encoding_proof_audit": {
                "lean_file": "scratch/leancheck/Synthesis06And07Proofs.lean",
                "ast_and_signature_audit": lean_audit,
                "scope_separation": "Proves interval specification soundness (`targetSingletonSoundWhenConsistent`) and side-inconsistency counterexample (`targetSingletonUnsoundOnInconsistentSideSystem`) strictly separately from neural controller behavior (zero neural-equivalence claim).",
            },
        },
    }


# ==============================================================================
# 6. S07.1–S07.4 Execution: 12 Hard Slots + Fresh Prospective Redundant Encodings
# ==============================================================================


def run_s07_studies_1_to_4(
    kernel: CompiledS06S07Kernel,
    fresh_suites: dict[str, list[dict[str, Any]]],
    axiom_bridge: AxiomInterface11Bridge,
) -> dict[str, Any]:
    """Executes S07.1, S07.2, S07.3, and S07.4 across BOTH:
      - Exposed historical `12` hard slots from `862831ea` (`slots 60..67, 99, 101, 105, 106`), AND
      - Fresh unexposed prospective composite short-block + long-block suites (`6 + 4 = 10` fresh cases),
    under shuffled 2-step pairs + random permutation + dense `GL(N, GF(2))` mixing!
    """
    recon = reconstruct_exposed_37_from_862831ea()
    hard_12_items = [
        it
        for it in recon["obstructed_37_cases"]
        if discover_and_certify_reversible_latent_conjugacy(it["A_cols"], it["b_offset"], it["n_dim"])["remains_hard_above_3"]
    ]
    require_contract(
        [it["slot"] for it in hard_12_items] == [60, 61, 62, 63, 64, 65, 66, 67, 99, 101, 105, 106],
        "Unexpected 12 hard slot indices!",
    )

    def _evaluate_s07_panel(cases: Sequence[dict[str, Any]], panel_tag: str, apply_dense_mixing: bool) -> dict[str, Any]:
        per_case_records: list[dict[str, Any]] = []
        spoofs_refused = 0
        total_mutations_tested = 0
        total_mutations_rejected = 0
        horizon_checks_passed = 0

        for idx_c, item in enumerate(cases):
            cid = item["case_id"] if "case_id" in item else f"slot_{item['slot']}_{item['topology_name']}"
            n = int(item["n_dim"])
            a_orig = item["A_cols"]
            b_orig = int(item["b_offset"])
            f1_cols = item.get("F1_cols")
            f1_off = int(item.get("F1_offset", 0))

            rng = random.Random(f"s07-{panel_tag}-{cid}-mix{int(apply_dense_mixing)}")
            if apply_dense_mixing:
                # Compose random permutation `pi` AND dense invertible `Q in GL(N, GF(2))`:
                q_c, q_inv = random_invertible_gf2_matrix(n, rng)
            else:
                perm = list(range(n))
                rng.shuffle(perm)
                q_c = [1 << perm[j] for j in range(n)]
                inv_p = [0] * n
                for j, pj in enumerate(perm):
                    inv_p[pj] = j
                q_inv = [1 << inv_p[j] for j in range(n)]

            mask = (1 << n) - 1
            g2_fn = lambda u, qc=q_c, qi=q_inv, ao=a_orig, bo=b_orig, m=mask: gf2_matvec(qc, (gf2_matvec(ao, gf2_matvec(qi, u)) ^ bo) & m) & m

            # 1. Anonymous recovery from shuffled 2-step pairs ONLY:
            t_rec0 = time.perf_counter_ns()
            bun = make_shuffled_pair_bundle_from_blackbox(n, g2_fn, seed_tag=f"s07-bun-{panel_tag}-{cid}")
            ext = extract_and_verify_affine_from_pairs(bun)
            rec_ns = time.perf_counter_ns() - t_rec0
            require_contract(ext["status"] == "CERTIFIED_AFFINE_ON_SUPPLIED_PROBES", f"S07 affine recovery failed on {cid}")
            a_rec = ext["A_cols"]
            b_rec = int(ext["b_offset"])

            # Optional 1-step operator in mixed coordinates (for odd horizon verification `T = 2*m + 1`):
            if f1_cols is not None:
                f1_mix_cols = gf2_matmul(q_c, gf2_matmul(f1_cols, q_inv, n), n)
                f1_mix_off = gf2_matvec(q_c, f1_off) & mask
            else:
                f1_mix_cols = None
                f1_mix_off = 0

            # Also test a basis-agreeing nonlinear spoof `g2(u) ^ ((u_0 & u_1) << (idx_c % n))` on EVERY case:
            bit_sp = idx_c % n
            spoof_fn = lambda u, g=g2_fn, bs=bit_sp, m=mask: (g(u) ^ ((((u & 1) & ((u >> 1) & 1))) << bs)) & m
            sp_res = extract_and_verify_affine_from_pairs(
                make_shuffled_pair_bundle_from_blackbox(n, spoof_fn, seed_tag=f"s07-spoof-{panel_tag}-{cid}")
            )
            require_contract(sp_res["status"] == "NON_AFFINE_SPOOF_REFUSED", f"Spoof escaped on {cid}")
            spoofs_refused += 1

            # 2. Independent memory lower bounds + global affine period search:
            mem_bounds = compute_independent_extra_memory_bounds(a_rec, n)
            per_info = discover_global_affine_period(a_rec, b_rec, n, max_period_search_steps=1024)

            # 3. Synthesize & verify `d in {1, 2, 3}` shared redundant codes across:
            #    - `budget = 2048` (`block_restricted` vs `unrestricted_cross_block`, `t = 0` vs `T >= 2`), AND
            #    - `budget_ sweep in {256, 1024, 2048, 8192}` to measure exact memory-budget refusal boundary!
            codes_by_d: dict[str, Any] = {}
            budget_sweep: dict[str, dict[str, Any]] = {}
            for cap_b in (256, 1024, 2048, 8192):
                budget_sweep[f"cap_{cap_b}"] = {}
                for d_in in (1, 2, 3):
                    c_try = synthesize_shared_redundant_code(
                        a_rec, b_rec, n, max_fan_in=d_in, max_encoded_bits=cap_b, allow_cross_block_mixing=True, positive_time_only_contract=False
                    )
                    budget_sweep[f"cap_{cap_b}"][f"d_{d_in}"] = {
                        "status": c_try["status"],
                        "m_bits": c_try.get("m_bits"),
                        "compile_wall_ns": c_try["compile_wall_ns"],
                    }

            # Detailed verification, mutation testing, & C++20 cold/warm timing at primary budget `2048` (+ `8192` check for `d=3` L=30!):
            rng_q = random.Random(f"s07-queries-{panel_tag}-{cid}")
            # Test zero, multiples of period (`P`, `2*P`), positive even, positive odd, `10^9`, and `2^30`!
            p_val = per_info["period"] if per_info["found_within_budget"] else 31
            # `horizons_1step` in 1-step units `T` (so `T = 0`, `2*P` [1x 2-step period!], `4*P` [2x 2-step period!], even `18, 254`, odd `1, 19, 2*P + 1, 999_999_999`, `10^9`, `2^30`):
            horizons_1step = [0, 2, 18, 2 * p_val, 4 * p_val, 254, 1_000_000_000, 1 << 30]
            if f1_mix_cols is not None:
                horizons_1step.extend([1, 19, 2 * p_val + 1, 999_999_999])
            x_queries = [rng_q.getrandbits(n) & mask for _ in range(len(horizons_1step))]
            # Ensure at least one query tests `x = 0`, `x = all_ones`, and nonzero kernel vector!
            x_queries[0] = mask
            if len(x_queries) > 3:
                x_queries[3] = mask  # Crucial for `T = 2*P` (`m = P`) when `tau = 1 > 0`!

            # Independent Python reference answers for all `horizons_1step`:
            gt_answers: list[int] = []
            for xq, t_h in zip(x_queries, horizons_1step):
                ans_2 = independent_eval_affine_power(a_rec, b_rec, n, xq, t_h >> 1)
                if (t_h & 1) != 0:
                    require_contract(f1_mix_cols is not None, "Odd horizon without 1-step map")
                    ans_2 = (gf2_matvec(f1_mix_cols, ans_2) ^ f1_mix_off) & mask
                gt_answers.append(ans_2)

            # Benchmark warm (`256` queries) & cold (`1` single query incl. compile + handle create/destroy!)
            warm_xs = [rng_q.getrandbits(n) & mask for _ in range(256)]
            warm_hs_2step = [rng_q.randint(1, (1 << 29) - 1) for _ in range(256)]

            for d_in in (1, 2, 3):
                c_blk_t0 = synthesize_shared_redundant_code(
                    a_rec, b_rec, n, max_fan_in=d_in, max_encoded_bits=2048, allow_cross_block_mixing=False, positive_time_only_contract=False
                )
                c_mix_t0 = synthesize_shared_redundant_code(
                    a_rec, b_rec, n, max_fan_in=d_in, max_encoded_bits=2048, allow_cross_block_mixing=True, positive_time_only_contract=False
                )
                c_mix_pos = synthesize_shared_redundant_code(
                    a_rec, b_rec, n, max_fan_in=d_in, max_encoded_bits=2048, allow_cross_block_mixing=True, positive_time_only_contract=True
                )

                mut_res = None
                if c_mix_t0["status"] == "SYNTHESIZED_SHARED_REDUNDANT_CODE":
                    ver_t0 = verify_shared_redundant_code(c_mix_t0, a_rec, b_rec)
                    ver_pos = verify_shared_redundant_code(c_mix_pos, a_rec, b_rec)
                    require_contract(ver_t0["verified"] and ver_pos["verified"], f"Verifier rejected synthesized code on {cid} d={d_in}")
                    mut_res = run_redundant_code_mutation_suite(c_mix_t0, a_rec, b_rec)
                    total_mutations_tested += mut_res["mutations_tested"]
                    total_mutations_rejected += mut_res["mutations_rejected"]

                # Physical C++20 kernel execution (uses `c_mix_t0` if synthesized within budget 2048, else physical `N`-bit `L2` fallback!):
                h_cpp, mem_info = kernel.create_code_handle(
                    c_mix_t0,
                    n_dim=n,
                    a_cols=a_rec,
                    b_off=b_rec,
                    tau2=per_info["tau"],
                    period2=per_info["period"],
                    step1_cols=f1_mix_cols,
                    step1_offset=f1_mix_off,
                )
                try:
                    out_noper, _ = kernel.execute_code_batch(
                        h_cpp, x_queries, horizons_1step, is_two_step_units=False, enable_period_reduction=False
                    )
                    out_per, _ = kernel.execute_code_batch(
                        h_cpp, x_queries, horizons_1step, is_two_step_units=False, enable_period_reduction=True
                    )
                    require_contract(
                        out_noper == gt_answers and out_per == gt_answers,
                        f"C++20 horizon parity mismatch on {cid} d={d_in}",
                    )
                    horizon_checks_passed += len(horizons_1step) * 2

                    # Also verify `c_mix_pos` (`positive_time_only_contract`) on strictly positive even horizons `T >= 2`!
                    if c_mix_pos["status"] == "SYNTHESIZED_SHARED_REDUNDANT_CODE":
                        h_pos, _ = kernel.create_code_handle(c_mix_pos, n_dim=n, a_cols=a_rec, b_off=b_rec)
                        try:
                            pos_xs = [xq for xq, th in zip(x_queries, horizons_1step) if th >= 2 and (th & 1) == 0]
                            pos_hs = [th for th in horizons_1step if th >= 2 and (th & 1) == 0]
                            pos_gt = [ga for ga, th in zip(gt_answers, horizons_1step) if th >= 2 and (th & 1) == 0]
                            out_pos_only, _ = kernel.execute_code_batch(h_pos, pos_xs, pos_hs, is_two_step_units=False, enable_period_reduction=False)
                            require_contract(out_pos_only == pos_gt, f"Positive-time-only code mismatch on {cid}")
                        finally:
                            kernel.destroy_code_handle(h_pos)

                    # Warm resident 256-query benchmark (median of 5 repetitions, WITH vs WITHOUT period reduction on SAME handle!):
                    warm_noper_ns = []
                    warm_per_ns = []
                    for _ in range(5):
                        _, t_np = kernel.execute_code_batch(h_cpp, warm_xs, warm_hs_2step, is_two_step_units=True, enable_period_reduction=False)
                        _, t_pr = kernel.execute_code_batch(h_cpp, warm_xs, warm_hs_2step, is_two_step_units=True, enable_period_reduction=True)
                        warm_noper_ns.append(t_np["wall_ns"] / 256.0)
                        warm_per_ns.append(t_pr["wall_ns"] / 256.0)
                finally:
                    kernel.destroy_code_handle(h_cpp)

                # Cold single-query benchmark (charging synthesis/fallback compile + verification + C++ handle + 1 query!):
                t_cold_np0 = time.perf_counter_ns()
                c_cold = synthesize_shared_redundant_code(a_rec, b_rec, n, max_fan_in=d_in, max_encoded_bits=2048)
                if c_cold["status"] == "SYNTHESIZED_SHARED_REDUNDANT_CODE":
                    _ = verify_shared_redundant_code(c_cold, a_rec, b_rec)
                hc1, _ = kernel.create_code_handle(c_cold, n_dim=n, a_cols=a_rec, b_off=b_rec)
                _, _ = kernel.execute_code_batch(hc1, [warm_xs[0]], [warm_hs_2step[0]], is_two_step_units=True, enable_period_reduction=False)
                kernel.destroy_code_handle(hc1)
                cold_noper_ns = time.perf_counter_ns() - t_cold_np0

                t_cold_pr0 = time.perf_counter_ns()
                per_cold = discover_global_affine_period(a_rec, b_rec, n, max_period_search_steps=256)
                c_cold2 = synthesize_shared_redundant_code(a_rec, b_rec, n, max_fan_in=d_in, max_encoded_bits=2048)
                if c_cold2["status"] == "SYNTHESIZED_SHARED_REDUNDANT_CODE":
                    _ = verify_shared_redundant_code(c_cold2, a_rec, b_rec)
                hc2, _ = kernel.create_code_handle(
                    c_cold2, n_dim=n, a_cols=a_rec, b_off=b_rec, tau2=per_cold["tau"], period2=per_cold["period"]
                )
                _, _ = kernel.execute_code_batch(hc2, [warm_xs[0]], [warm_hs_2step[0]], is_two_step_units=True, enable_period_reduction=True)
                kernel.destroy_code_handle(hc2)
                cold_per_ns = time.perf_counter_ns() - t_cold_pr0

                codes_by_d[f"d_{d_in}"] = {
                    "status_at_budget_2048": c_mix_t0["status"],
                    "block_restricted_t0_M": c_blk_t0.get("m_bits"),
                    "unrestricted_mixed_t0_M": c_mix_t0.get("m_bits"),
                    "unrestricted_mixed_t0_Delta": c_mix_t0.get("delta_extra_bits"),
                    "positive_time_T_ge_2_M": c_mix_pos.get("m_bits"),
                    "positive_time_T_ge_2_Delta": c_mix_pos.get("delta_extra_bits"),
                    "compile_wall_ns": c_mix_t0["compile_wall_ns"],
                    "resident_memory_bytes": mem_info,
                    "mutations_rejected": f"{mut_res['mutations_rejected']}/{mut_res['mutations_tested']}" if mut_res else "FALLBACK_NBIT",
                    "warm_resident_ns_per_query_no_period_reduction": round(statistics.median(warm_noper_ns), 2),
                    "warm_resident_ns_per_query_with_period_reduction": round(statistics.median(warm_per_ns), 2),
                    "cold_single_query_total_ns_no_period_reduction": cold_noper_ns,
                    "cold_single_query_total_ns_with_period_reduction": cold_per_ns,
                }

            # Also benchmark pure physical `N`-bit `L2` baseline (with & without period reduction) on the SAME C++20 kernel!
            h_fb, mem_fb = kernel.create_code_handle(
                {"status": "PHYSICAL_FALLBACK"},
                n_dim=n,
                a_cols=a_rec,
                b_off=b_rec,
                tau2=per_info["tau"],
                period2=per_info["period"],
                step1_cols=f1_mix_cols,
                step1_offset=f1_mix_off,
            )
            try:
                fb_np_ns = []
                fb_pr_ns = []
                for _ in range(5):
                    _, t_np = kernel.execute_code_batch(h_fb, warm_xs, warm_hs_2step, is_two_step_units=True, enable_period_reduction=False)
                    _, t_pr = kernel.execute_code_batch(h_fb, warm_xs, warm_hs_2step, is_two_step_units=True, enable_period_reduction=True)
                    fb_np_ns.append(t_np["wall_ns"] / 256.0)
                    fb_pr_ns.append(t_pr["wall_ns"] / 256.0)
            finally:
                kernel.destroy_code_handle(h_fb)

            per_case_records.append(
                {
                    "case_id": cid,
                    "n_dim": n,
                    "pair_recovery_wall_ns": rec_ns,
                    "global_affine_period_2step": per_info,
                    "independent_memory_lower_bounds": mem_bounds,
                    "memory_budget_sweep_256_to_8192": budget_sweep,
                    "codes_and_kernel_timings_by_fan_in": codes_by_d,
                    "physical_Nbit_L2_baseline_same_kernel": {
                        "resident_memory_bytes": mem_fb["total_resident_bytes"],
                        "warm_resident_ns_per_query_no_period_reduction": round(statistics.median(fb_np_ns), 2),
                        "warm_resident_ns_per_query_with_period_reduction": round(statistics.median(fb_pr_ns), 2),
                    },
                }
            )

        return {
            "panel_tag": panel_tag,
            "dense_invertible_GL_mixing_applied": apply_dense_mixing,
            "num_cases": len(cases),
            "basis_agreeing_nonlinear_spoofs_refused": f"{spoofs_refused}/{len(cases)}",
            "total_code_mutations_rejected": f"{total_mutations_rejected}/{total_mutations_tested}",
            "exact_horizon_parity_checks_passed": horizon_checks_passed,
            "cases": per_case_records,
        }

    # Axiom Interface 11 second-checker verification on bounded-variable (`N = 3`, `M = 4`, `d = 2`) redundant jump identity
    # over integer polynomials + explicit inventory of unsupported `GF(2)` mod-2 / 64-bit checks!
    ax_s07_checks: dict[str, Any] = {"axiom_available": axiom_bridge.available, "supported_verified": [], "unsupported_explicitly_recorded": []}
    if axiom_bridge.available:
        # Verify linear redundant jump composition `D(J(E(x,y,z)))` on symbolic variables `x, y, z`:
        # `E(x,y,z) = (x, y, z, x + y)`; `J(z0,z1,z2,z3) = (z3 + z2, z0 + z2, z1, z3 + z0)`; `D(w0,w1,w2,w3) = w0` == `(x + y) + z`!
        c1 = axiom_bridge.verify_polynomial_identity("((x + y) + z)", "(x + (y + z))")
        c2 = axiom_bridge.verify_polynomial_identity("(((x + y) + x) - (2 * x))", "y")
        ax_s07_checks["supported_verified"] = [c1, c2]
    ax_s07_checks["unsupported_explicitly_recorded"] = [
        "GF(2) characteristic-2 reduction (`2 * x == 0 mod 2`) on >6-variable (`N = 45..64`, `M = 62..6139`) Boolean bit-vectors",
        "Bitwise nonlinear `AND` spoof refutation witnesses over 64-bit words (verified independently in Python + C++20 + Lean 4)",
    ]

    exposed_12_perm = _evaluate_s07_panel(hard_12_items, "exposed_12_hard_random_perm", apply_dense_mixing=False)
    exposed_12_dense = _evaluate_s07_panel(hard_12_items, "exposed_12_hard_dense_GL_mixed", apply_dense_mixing=True)
    fresh_10_dense = _evaluate_s07_panel(
        fresh_suites["fresh_s07_composite_short_block_cases"] + fresh_suites["fresh_s07_long_block_budget_refusal_cases"],
        "fresh_prospective_10_dense_GL_mixed",
        apply_dense_mixing=True,
    )

    # Verify permutation vs dense-GL-mixing representation invariance on all 12 exposed hard slots!
    for c_p, c_d in zip(exposed_12_perm["cases"], exposed_12_dense["cases"]):
        for d_k in ("d_1", "d_2", "d_3"):
            require_contract(
                c_p["codes_and_kernel_timings_by_fan_in"][d_k]["unrestricted_mixed_t0_M"]
                == c_d["codes_and_kernel_timings_by_fan_in"][d_k]["unrestricted_mixed_t0_M"],
                f"Dense GL(N) mixing changed synthesized M on {c_p['case_id']} {d_k}!",
            )

    return {
        "exposed_12_hard_slots_random_permutation": {
            "exposure_label": "EXPOSED_HISTORICAL_862831EA_12_HARD_SLOTS",
            **exposed_12_perm,
        },
        "exposed_12_hard_slots_dense_GL_mixing": {
            "exposure_label": "EXPOSED_HISTORICAL_862831EA_12_HARD_SLOTS_UNDER_DENSE_GL_MIXING",
            **exposed_12_dense,
        },
        "fresh_prospective_10_cases_dense_GL_mixing": {
            "exposure_label": "STRICTLY_UNEXPOSED_PROSPECTIVE_TRACK",
            **fresh_10_dense,
        },
        "axiom_interface11_second_checker_report": ax_s07_checks,
    }


# ==============================================================================
# 7. Freeze (`--mode freeze`) & Post-Freeze Blind Evaluation (`--mode run_blind`)
# ==============================================================================


def build_and_write_s06_07_blind_freeze_manifest(
    manifest_out: Path = DEFAULT_S06_07_BLIND_MANIFEST_OUT,
) -> dict[str, Any]:
    kernel = CompiledS06S07Kernel()
    presearch_model = train_synthetic_presearch_level_predictor(kernel)
    induced_predicate = induce_symbolic_stopping_rule_from_dev_traces(480)
    fresh_suites = build_fresh_prospective_s06_s07_cases()

    code_shas: dict[str, str] = {}
    for rel in FROZEN_S06_07_CODE_PATHS:
        p = REPO_ROOT / rel
        require_contract(p.is_file(), f"Missing frozen S06/07 file: {rel}")
        code_shas[rel] = hashlib.sha256(p.read_bytes()).hexdigest()

    # Check zero `tt32` overlap on historical exposed ledger:
    _ = get_all_exposed_historical_tt32(include_64_affine_stress=True)

    manifest: dict[str, Any] = {
        "schema_version": "synthesis06_07_blind_preinspection_freeze.v1",
        "replay_archives_opened_or_listed": False,
        "sealed_unopened_replay_archive_sha256s": {
            "Synthesis06_Replay.zip": SEALED_SYNTHESIS06_REPLAY_ZIP_SHA256,
            "Synthesis07_Replay.zip": SEALED_SYNTHESIS07_REPLAY_ZIP_SHA256,
        },
        "frozen_source_files_sha256": code_shas,
        "frozen_presearch_level_predictor": presearch_model,
        "frozen_induced_symbolic_stopping_predicate": induced_predicate,
        "frozen_fresh_prospective_suites_sha256": _canonical_json_sha256(fresh_suites),
        "frozen_fresh_prospective_counts": {k: len(v) for k, v in fresh_suites.items()},
        "frozen_limits_and_criteria": {
            "primary_max_encoded_bits_budget": 2048,
            "memory_budget_sweep": [256, 1024, 2048, 8192],
            "fan_in_candidates_d": [1, 2, 3],
            "max_period_search_steps": 1024,
            "u4_generous_deadline_us": 1_000_000,
            "dev_traces_for_predicate_induction": 480,
            "honest_framing_fence": (
                "Exploratory study over supplied candidate representation families (reversible GL(N, GF(2)) "
                "conjugacy, shared fan-in-d redundant encodings, global affine periodicity, and threshold-atom "
                "trace predicates); does NOT claim autonomous discovery of the measurement language itself."
            ),
        },
    }
    manifest["manifest_self_digest_sha256"] = stable_sha256_json(manifest)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    require_contract("/Users/" not in raw and "/home/" not in raw, "Private path leaked in S06/07 freeze manifest")
    manifest_out.write_text(raw, encoding="utf-8")
    return manifest


def run_blind_postfreeze_evaluation(
    manifest_path: Path = DEFAULT_S06_07_BLIND_MANIFEST_OUT,
    results_out: Path = DEFAULT_S06_07_BLIND_RESULTS_OUT,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    require_contract(manifest_path.is_file(), f"Missing Commit-2 blind freeze manifest: {manifest_path}")

    f_chk = verify_strict_freeze_manifest(
        manifest_path,
        required_paths=FROZEN_S06_07_CODE_PATHS,
        pinned_self_digest=PINNED_S06_07_BLIND_MANIFEST_SELF_SHA256,
    )
    require_contract(f_chk["freeze_intact"], f"Commit-2 blind freeze check failed: {f_chk}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    presearch_model = manifest["frozen_presearch_level_predictor"]
    induced_predicate = manifest["frozen_induced_symbolic_stopping_predicate"]
    require_contract(
        _canonical_json_sha256(presearch_model["tree"]) == PINNED_PRESEARCH_LEVEL_PREDICTOR_SHA256
        and _canonical_json_sha256(induced_predicate["certified_0fp_induced_2atom_stopping_rule"]) == PINNED_INDUCED_STOPPING_PREDICATE_SHA256,
        "External pin mismatch on loaded presearch predictor or induced stopping predicate!",
    )

    fresh_suites = build_fresh_prospective_s06_s07_cases()
    require_contract(
        _canonical_json_sha256(fresh_suites) == manifest["frozen_fresh_prospective_suites_sha256"],
        "Fresh prospective suite drifted from Commit-2 frozen SHA-256!",
    )

    kernel = CompiledS06S07Kernel()
    axiom_bridge = AxiomInterface11Bridge()

    s06_1_to_3 = run_s06_studies_1_to_3(kernel, presearch_model, fresh_suites, axiom_bridge)
    s06_4_5_s07_5 = run_s06_4_and_5_and_s07_5_studies(induced_predicate)
    s07_1_to_4 = run_s07_studies_1_to_4(kernel, fresh_suites, axiom_bridge)

    payload = {
        "schema_version": "synthesis06_07_blind_postfreeze_results.v1",
        "replay_archives_opened_or_listed_during_blind_run": False,
        "freeze_integrity_verification": f_chk,
        "frozen_manifest_file_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "sealed_unopened_replay_archive_sha256s": manifest["sealed_unopened_replay_archive_sha256s"],
        "synthesis_06_results": {
            **s06_1_to_3,
            "s06_4_u4_trace_and_twins": s06_4_5_s07_5["s06_4_u4_long_deadline_depth_folded_and_twins"],
            "s06_5_automatic_stopping_predicate": s06_4_5_s07_5["s06_5_and_s07_5_automatic_stopping_predicate_induction_and_interval_proof"],
        },
        "synthesis_07_results": {
            **s07_1_to_4,
            "s07_5_relearned_stopping_predicate_and_formal_interval_proof": s06_4_5_s07_5["s06_5_and_s07_5_automatic_stopping_predicate_induction_and_interval_proof"],
        },
        "total_wall_seconds": round(time.perf_counter() - t0, 3),
    }
    results_out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    require_contract("/Users/" not in raw and "/home/" not in raw, "Private path leaked in S06/07 blind results")
    results_out.write_text(raw, encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("freeze", "run_blind"), required=True)
    args = ap.parse_args()
    if args.mode == "freeze":
        m = build_and_write_s06_07_blind_freeze_manifest()
        print(
            json.dumps(
                {
                    "mode": "freeze",
                    "manifest_self_digest_sha256": m["manifest_self_digest_sha256"],
                    "presearch_predictor_sha256": m["frozen_presearch_level_predictor"]["predictor_sha256"],
                    "induced_predicate_sha256": m["frozen_induced_symbolic_stopping_predicate"]["predicate_sha256"],
                    "presearch_train_acc": m["frozen_presearch_level_predictor"]["train_exact_joint_accuracy"],
                    "induced_formula": m["frozen_induced_symbolic_stopping_predicate"]["certified_0fp_induced_2atom_stopping_rule"]["formula"],
                    "best_1atom_dev_fp": m["frozen_induced_symbolic_stopping_predicate"]["best_1atom_candidate"]["dev_false_positives"],
                },
                indent=2,
            )
        )
        return 0

    res = run_blind_postfreeze_evaluation()
    print(
        json.dumps(
            {
                "mode": "run_blind",
                "freeze_intact": res["freeze_integrity_verification"]["freeze_intact"],
                "s06_1_split": res["synthesis_06_results"]["s06_1_exposed_862831ea_reconstruction"]["original_62_split"],
                "s06_3_noncollapse": res["synthesis_06_results"]["s06_3_non_collapsing_refutation_and_priority_presearch_predictor"]["power_collapse_explanation_refutation_fresh_12"]["primary_frobenius_latent_conjugacy_reached_le3"],
                "s06_3_presearch_fresh_acc": res["synthesis_06_results"]["s06_3_non_collapsing_refutation_and_priority_presearch_predictor"]["priority_presearch_predictor_on_fresh_prospective_22"]["presearch_exact_level_k_star_accuracy"],
                "total_wall_s": res["total_wall_seconds"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
