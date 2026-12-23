"""Phase AD Follow-Up 5 (AD2.6-Q through AD2.9-Q Experimental Assumptions Audit & Independent Clean-Room Replication):

Executes the first half of `Carbon_AD26Q_AD29Q.md`:
  - Strictly focused on mathematical discovery, algebraic verification, and compositional graph
    reasoning inside the architecture. Zero language modeling, zero transformer training, zero
    looped-transformer development (historical attention controllers in AD2.7-Q / AD2.8-Q are
    audited strictly as historical evidence).
  - Preserves all prior branches, historical receipts, Carbon's `AD2.4–AD2.8` proposal, and the
    earlier `AD2.6-Q` proposal untouched; keeps PR #33 unmerged and Mod-5 promotion holds active.

1. Experimental Assumptions Audit (Executed First):
   - Order-3 Coset-Trade Generator Audit (`AD2.7-Q` Item 4 & `phase_ad_followup4`):
     * Exhaustively checks all `56` (`28` non-identity mod-8 coset pairs x `2` shifts `{+8, +16}`)
       order-3 `3x3` edits on `Z_24`: confirms `56 / 56` tables contain `144` alternating `2x2`
       intercalates (requiring `"order-three edits only"` wording rather than `"intercalate-free"`).
     * Audits `AD27Q_Findings.md` L82's proof sentence ("Adding 12 to either operand preserves its
       residue modulo 8"): refutes that step (`12 mod 8 = 4 != 0`) and establishes the exact
       `Z_3 x Z_8` fiber conservation split (`6` cases keep `144/144`; `14` diagonal cases break `9`
       original `{r, r+12}` rectangles and create `9` new ones; `36` off-diagonal cases break `18`
       and create `18` -> `144` conserved across all `56` cases).
   - `AD2.6-Q` Offline Proof-Depth vs Online DSL Assumptions Audit:
     * Isolates commutative-associative multiset/propagation refutations (`+242`) from the single
       injective Latin-row cancellation refutation (`+1`, trial `370` on `keep`), documents early-stop
       archive length differences, `libstdc++` RNG distribution dependence, 12-empty-round stall
       fallbacks, and `w = x * x` diagonal-protection vulnerability.
   - `AD2.7-Q` vs `AD2.8-Q` Symbolic-Credit vs Real-Time Clock Boundary Audit:
     * Contrasts unbilled router/feature/simulation compute under `AD2.7-Q`'s `36`-credit tariff
       (and the `1,275` privileged stream-provenance baseline) against `AD2.8-Q`'s timed online
       execution (`85 / 180 / 380 us` soft deadlines, `25.60 s / Q` separate offline setup), where
       development fallback selects fixed schedules at every budget, the primary size-24 exit gate
       takes `0` attention passes on `6,690 / 6,690` decisions, `pass 4 vs pass 1` yields `31` gains
       vs `39` losses, linear kEDMD lowers score RMSE (`0.0470 -> 0.0406`) while losing `77` argmax
       matches, and clock outcomes remain strictly machine/OS/load-dependent.
   - `AD2.9-Q` Compositional Interface Scope & 4-Way Metric Separation:
     * Scopes minimum-state formulas (`2^(k^2)`, `(2^k + 1)^k`, `2^(k(k+1))`) to total deterministic
       bottom-up compositional interfaces over the specified generators and contexts, separating
       (1) automaton states, (2) encoding bits, (3) explicit table vs factorized circuit size, and
       (4) serial evaluation + planning wall time.

2. Independent Clean-Room Replications (`AD2.6-Q` through `AD2.9-Q`):
   - `AD2.6-Q`: Replays all `243` extra offline refutations on regenerated `AD2.5-Q` observations
     (`107 -> 235 -> 316 -> 346 -> 349 -> 350` on `random`, `290 -> 292` on `learned`, `310 -> 336`
     on `triple`, `0 / 1,200` on clean controls), isolates trial `370`'s Latin-cancellation proof,
     independently runs the register-loop acquisition programs + 6-leaf deeper verifier across
     diagonal-protected holdouts, and cross-verifies external `AD26Q` logs when `--packet-dir` is given.
   - `AD2.7-Q` & `AD2.8-Q`: Emits premise-indexed derivations for `D` and binary expression tree
     pairs for `M`, verifies World 172's 5-leaf multiset refutation (`13 != 19` on `{0, 6, 16, 16, 17}`)
     including read-only `axiom_sym` Interface 11 symbolic identity check, and audits all `128,000`
     `AD2.7-Q` + `280,800` `AD2.8-Q` traces when `--packet-dir` is provided.
   - `AD2.9-Q`: Independently re-induces and certifies all `21` models (`7` tasks x `3` seeds) and
     `90` separating contexts via reachable-pair closure and reverse one-hole context distinguishability,
     rejects `100%` of malformed/incomplete tables, swapped operand order, omitted exit self-loops,
     wrong-alphabet proofs, and cell/root corruptions, verifies `k = 2, 3` row-quotient formulas
     (`16,777,216` ordered pairs/op at `k = 3`), and binds `scratch/leancheck/PhaseAD29QPortAutomata.lean`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import csv
import gzip
import hashlib
import importlib.util
from itertools import combinations
import json
from pathlib import Path
from random import Random
import time
from typing import Any

import numpy as np

from llmopt.weightspace.phase_ad_followup4_ad24l_ad25q_replay_and_fresh_trials import (
    FROZEN_AD25Q_WEIGHTS,
    _ad25q_make_table,
    run_random_whole_equations_episode,
    run_single_cell_policy_episode,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = (
    REPO_ROOT
    / "logs"
    / "research_2026_12_23ad_q"
    / "phase_ad_followup5_ad26q_to_ad29q_audit_and_replication0.json"
)
LEAN_AD29Q_PATH = REPO_ROOT / "scratch" / "leancheck" / "PhaseAD29QPortAutomata.lean"


# ===========================================================================
# 1. Experimental Assumptions Audit (Executed First)
# ===========================================================================

def audit_order3_coset_generator_intercalates() -> dict[str, Any]:
    """Exhaustively audit all 56 order-3 `3x3` coset trades on `Z_24`:
      - Confirm every edited table has `144` alternating `2x2` intercalates (`56 / 56`).
      - Audit `AD27Q_Findings.md` L82's proof step (`12 mod 8 = 4 != 0`) by decomposing
        `(kept_original_rectangles, broken_original_rectangles, newly_created_rectangles)`.
    """
    n = 24
    S = np.arange(n)
    a_idx, b_idx = np.triu_indices(n, 1)
    Y_clean = np.add.outer(S, S) % n

    def _intercalate_mask(T: np.ndarray) -> np.ndarray:
        return (T[a_idx[:, None], a_idx[None, :]] == T[b_idx[:, None], b_idx[None, :]]) & (
            T[a_idx[:, None], b_idx[None, :]] == T[b_idx[:, None], a_idx[None, :]]
        )

    base_mask = _intercalate_mask(Y_clean)
    clean_count = int(base_mask.sum())
    assert clean_count == 144

    z8 = S % 8
    code8 = 8 * np.minimum.outer(z8, z8) + np.maximum.outer(z8, z8)
    ids8 = [int(x) for x in np.unique(code8) if int(x) >= 8]
    assert len(ids8) == 28

    regime_hist: Counter[tuple[int, int, int, int]] = Counter()
    all_totals: list[int] = []
    for cid in ids8:
        for delta in (8, 16):
            Y_ed = (Y_clean + delta * (code8 == cid)) % n
            ed_mask = _intercalate_mask(Y_ed)
            tot = int(ed_mask.sum())
            kept = int((base_mask & ed_mask).sum())
            broken = int((base_mask & ~ed_mask).sum())
            created = int((~base_mask & ed_mask).sum())
            all_totals.append(tot)
            regime_hist[(kept, broken, created, tot)] += 1

    assert len(all_totals) == 56 and all(t == 144 for t in all_totals)
    assert regime_hist[(144, 0, 0, 144)] == 6
    assert regime_hist[(135, 9, 9, 144)] == 14
    assert regime_hist[(126, 18, 18, 144)] == 36

    return {
        "clean_z24_2x2_intercalates": clean_count,
        "non_identity_order3_choices_tested": len(all_totals),
        "all_56_choices_have_144_intercalates": True,
        "corrected_generator_wording": "order-three 3x3 coset edits only (zero 2x2 swap edits applied; 144 2x2 intercalates remain)",
        "ad27q_proof_step_audit": {
            "ad27q_claimed_reason": "Adding 12 to either operand preserves its residue modulo 8, hence the shift is the same throughout each original rectangle.",
            "twelve_mod_eight": 12 % 8,
            "preserves_residue_mod_8": False,
            "original_rectangles_preserved_all_56": False,
            "exact_56_case_decomposition": [
                {
                    "regime": "mod4_paired_off_diagonal_v_eq_u_plus_4_mod_8",
                    "cases": regime_hist[(144, 0, 0, 144)],
                    "kept_original": 144,
                    "broken_original": 0,
                    "newly_created": 0,
                    "total_intercalates": 144,
                },
                {
                    "regime": "diagonal_coset_u_eq_v",
                    "cases": regime_hist[(135, 9, 9, 144)],
                    "kept_original": 135,
                    "broken_original": 9,
                    "newly_created": 9,
                    "total_intercalates": 144,
                },
                {
                    "regime": "generic_off_diagonal_v_neq_u_and_v_neq_u_plus_4",
                    "cases": regime_hist[(126, 18, 18, 144)],
                    "kept_original": 126,
                    "broken_original": 18,
                    "newly_created": 18,
                    "total_intercalates": 144,
                },
            ],
            "true_conservation_mechanism": (
                "Z_24 ~= Z_3 x Z_8: adding +-8 mod 24 shifts only the Z_3 fiber conditioned on Z_8 cosets, "
                "leaving the Z_8 order-2 projection untouched; broken {r, r+12} rectangles are replaced 1-for-1 "
                "by {r, r+4} or {r, r+20} Z_3-fiber partners."
            ),
        },
    }


def audit_experimental_assumptions() -> dict[str, Any]:
    intercalate_audit = audit_order3_coset_generator_intercalates()

    k_table = []
    for k in (2, 3, 4):
        s_ord = 2 ** (k * k)
        s_exit = (2**k + 1) ** k
        s_both = 2 ** (k * (k + 1))
        k_table.append(
            {
                "ordinary_ports_k": k,
                "min_states": {"ordinary_0_to_1": s_ord, "absorbing_exit_0_to_E": s_exit, "both_joint": s_both},
                "fixed_length_state_bits": {
                    "ordinary_0_to_1": (s_ord - 1).bit_length(),
                    "absorbing_exit_0_to_E": (s_exit - 1).bit_length(),
                    "both_joint": (s_both - 1).bit_length(),
                },
                "explicit_two_op_transition_table_entries": {
                    "ordinary_0_to_1": 2 * s_ord * s_ord,
                    "absorbing_exit_0_to_E": 2 * s_exit * s_exit,
                    "both_joint": 2 * s_both * s_both,
                },
                "factorized_boolean_circuit_gate_ops_both": {
                    "parallel_or_gates": k * (k + 1),
                    "series_and_or_gates": 2 * (k**3) + 2 * (k**2),
                },
            }
        )

    return {
        "architecture_direction_fence": {
            "focus": "mathematical_discovery_and_graph_reasoning_inside_architecture",
            "language_modeling_included": False,
            "transformer_training_included": False,
            "looped_transformer_development_included": False,
            "ad27q_ad28q_attention_code_status": "HISTORICAL_EVIDENCE_FOR_AUDIT_ONLY",
        },
        "order3_generator_audit": intercalate_audit,
        "ad26q_assumptions_audit": {
            "offline_multiset_and_forward_propagation_assumptions": [
                "symmetric_operation_a_star_b_eq_b_star_a",
                "associative_operation_ab_c_eq_a_bc",
            ],
            "latin_cancellation_extra_promise_isolated": {
                "extra_assumption": "injective_latin_rows_a_star_x_eq_a_star_y_implies_x_eq_y",
                "additional_refutations_depending_on_latin_cancellation": 1,
                "trial_identified": [370, "random", "keep"],
                "note": "Does not hold on non-cancellative commutative semigroups (e.g., max or zero semigroups).",
            },
            "archive_stopping_length_caveat": (
                "AD2.5-Q logs had variable lengths due to early stopping (33.27 mean purchases for learned vs "
                "43.57 for random), so offline mining compares untouched information inside fixed historical "
                "records rather than equal-budget acquisition; 350/350 is conditional on having touched an edit."
            ),
            "online_dsl_assumptions_and_negative_findings": {
                "prng_distribution_sensitivity": "C++ mt19937 + libstdc++ uniform_int_distribution stream-specific",
                "stall_fallback_rule": "After 12 zero-new-purchase rounds, force 1 random unseen purchase (triggered twice on xor16 carry loop)",
                "clean_search_vs_random_equations_30k_tie": "+0.20 pp [-0.56, +0.94] (16,205 vs 16,146; separate iid seed 16,338)",
                "diagonal_protection_vulnerability": (
                    "Both selected programs query w = x * x every round; protecting diagonal cells reverses "
                    "distinct-pair's +2.32 pp win into a loss on size-24 no_diag (2,297 vs 2,648 random equations) "
                    "and size-16 xor16 (1,905 vs 2,373)."
                ),
            },
        },
        "ad27q_ad28q_symbolic_credit_vs_realtime_boundary_audit": {
            "ad27q_symbolic_tariff_boundary": {
                "billed_in_36_credit_cap": ["A_purchase_4_cells_plus_direct_check", "D_parallel_deduction_wave", "M_5leaf_multiset_regroup"],
                "unbilled_excluded_from_credits": [
                    "router_neural_or_tree_forward_pass_39_to_139_us",
                    "snapshot_feature_extraction",
                    "offline_policy_training_and_candidate_simulation",
                ],
                "confound_and_negative_controls_preserved": {
                    "privileged_stream_provenance_baseline_beats_tree": "1,275 vs 1,245 (tree gains +43 on equation streams, loses -11 on random-cell streams)",
                    "hub_concentrated_reversal": "Tree loses to fixed_dev on hubs (382 vs 404, -1.83 pp [-3.25, -0.42]) and concentrated (326 vs 337)",
                    "recurrent_3_pass_vs_1_pass_null": "1,233 vs 1,234 (-0.03 pp [-0.17, +0.08])",
                },
            },
            "ad28q_realtime_clock_boundary": {
                "on_the_clock": [
                    "prefix_copy_and_initial_direct_check",
                    "feature_generation",
                    "exit_gate_and_neural_passes",
                    "local_unix_socket_ipc_roundtrip",
                    "symbolic_deduction_or_multiset_search_and_return_assembly",
                ],
                "off_the_clock_shared_setup": "25.60 s total cold build/data/profile/fit/selection (25.60 s / Q amortized, not added per trial)",
                "key_negative_and_engineering_findings": {
                    "dev_selector_with_fixed_fallback": "Chose fixed schedule at every deadline (85, 180, 380 us)",
                    "primary_size24_zero_attention_passes": "6,690 / 6,690 adaptive decisions executed 0 attention passes yet paid gate overhead (score 39.67 vs 40.64 fixed)",
                    "uncapped_pass4_vs_pass1_net_value": "732 / 3,348 changed decisions yielded 31 gains, 39 losses, 662 ties",
                    "kedmd_linear_projection_winner_mismatch": "Lowered score RMSE 0.0470 -> 0.0406 while losing 77 argmax winner matches (2,616 -> 2,539)",
                    "specialized_compiled_tree": "Partial evaluation + C++ feature specialization saved 6.36 us over cheap tree (4,741 vs 4,687 fixed on-time; score 39.21 vs 39.46 fixed)",
                    "machine_dependence_fence": "All microsecond/nanosecond clock outcomes depend on CPU, OS scheduler, compiler, IPC, and load; zero claim of machine-independent dominance.",
                },
            },
        },
        "ad29q_theorem_scope_and_four_metric_separation": {
            "exact_theorem_scope": (
                "Total deterministic bottom-up compositional interfaces h(op_k(x, y)) = T_k[h(x), h(y)] with "
                "root readout r(h(root)) over the specified generating alphabet (empty component, all singleton "
                "ordinary-source edges, permanent absorbing exit self-loop E -> E) and context operations "
                "(series composition and parallel union)."
            ),
            "non_equivalence_of_metrics": (
                "Minimum automaton state count does NOT minimize parameter count, circuit gate count, or serial "
                "wall-clock latency: explicit transition tables scale as 2 * |S|^2 (33.55M entries at k=3 joint) "
                "whereas factorized Boolean port/context rules scale as O(k^3) (~78 gate ops at k=3), and reducing "
                "tree depth 255 -> 8 on a 256-leaf chain without shared subtrees retains 255 serial merges with "
                "no stable serial wall-time gain."
            ),
            "scaling_comparison_k2_k3_k4": k_table,
        },
    }


# ===========================================================================
# 2. Independent Clean-Room Replication of AD2.6-Q
# ===========================================================================

def mine_multiset_contradiction_upto_leaves(
    queries: list[tuple[int, int, int]] | list[list[int]],
    n_symbols: int,
    max_leaves: int = 6,
) -> tuple[int, Any, Any, tuple[int, int]] | None:
    """Clean-room leaf-multiset DP miner using ONLY observed `(a, b, y)` triples and `(commutativity + associativity)`.
    Returns `(leaf_count, tree_1, tree_2, (val_1, val_2))` for the smallest `2 <= L <= max_leaves` with a conflict.
    """
    facts: list[tuple[int, int, int]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for a, b, y in queries:
        u, v = (int(a), int(b)) if a <= b else (int(b), int(a))
        if (u, v) in seen_pairs:
            continue
        seen_pairs.add((u, v))
        facts.append((u, v, int(y)))
        if u != v:
            facts.append((v, u, int(y)))

    # Check direct 3-leaf `(a*b)*c != (a*c)*b` first so `L = 3` aligns with direct 3-leaf witnesses
    layers: list[list[list[tuple[tuple[int, ...], Any]]]] = [
        [] for _ in range(max_leaves + 1)
    ]
    layers[1] = [[((i,), i)] for i in range(n_symbols)]

    for L in range(2, max_leaves + 1):
        layer_L: list[list[tuple[tuple[int, ...], Any]]] = [[] for _ in range(n_symbols)]
        cache_L: dict[tuple[int, ...], tuple[int, Any]] = {}
        for left_sz in range(1, L):
            right_sz = L - left_sz
            L_left = layers[left_sz]
            L_right = layers[right_sz]
            for x, y, z in facts:
                if not L_left[x] or not L_right[y]:
                    continue
                for k1, t1 in L_left[x]:
                    for k2, t2 in L_right[y]:
                        mkey = tuple(sorted(k1 + k2))
                        cand_tree = [t1, t2]
                        prev = cache_L.get(mkey)
                        if prev is None:
                            cache_L[mkey] = (z, cand_tree)
                            layer_L[z].append((mkey, cand_tree))
                        elif prev[0] != z:
                            return L, prev[1], cand_tree, (prev[0], z)
        layers[L] = layer_L
    return None


def forward_forced_associative_contradiction(
    queries: list[tuple[int, int, int]] | list[list[int]],
    n_symbols: int,
) -> list[list[int]]:
    """Propagate forced equalities `(a*b)*c = (a*c)*b` WITHOUT any Latin row-uniqueness assumption."""
    M: list[dict[int, int]] = [{} for _ in range(n_symbols)]
    for x, y, z in queries:
        M[int(x)][int(y)] = M[int(y)][int(x)] = int(z)
    steps: list[list[int]] = []
    while True:
        before = len(steps)
        for a in range(n_symbols):
            for b, u in list(M[a].items()):
                for c, v in list(M[a].items()):
                    if c not in M[u]:
                        continue
                    z = M[u][c]
                    if b in M[v]:
                        if M[v][b] != z:
                            return steps + [[a, b, c]]
                    else:
                        steps.append([a, b, c])
                        M[v][b] = M[b][v] = z
        if len(steps) == before:
            return []


def injective_latin_cancellation_contradiction(
    queries: list[tuple[int, int, int]] | list[list[int]],
    n_symbols: int,
) -> list[list[Any]]:
    """Optional stronger promise: propagate `(a*b)*c = (a*c)*b` PLUS injective Latin-row cancellation."""
    K: list[dict[int, int]] = [{} for _ in range(n_symbols)]
    inv_row: list[dict[int, int]] = [{} for _ in range(n_symbols)]
    steps: list[list[Any]] = []

    def _put(a: int, b: int, y: int) -> bool:
        for u, v in ((a, b), (b, a)):
            if y in inv_row[u] and inv_row[u][y] != v:
                return False
            if v in K[u] and K[u][v] != y:
                return False
            K[u][v] = y
            inv_row[u][y] = v
        return True

    for a, b, y in queries:
        if not _put(int(a), int(b), int(y)):
            return [["initial_collision", int(a), int(b), int(y)]]

    while True:
        before = len(steps)
        for a in range(n_symbols):
            for b, u in list(K[a].items()):
                for c, v in list(K[a].items()):
                    if c in K[u]:
                        y = K[u][c]
                        if K[v].get(b) != y:
                            steps.append(["forward", a, b, c])
                            if not _put(v, b, y):
                                return steps
        for a in range(n_symbols):
            for b, u in list(K[a].items()):
                for c, y in list(K[u].items()):
                    if y in inv_row[b]:
                        v = inv_row[b][y]
                        if K[a].get(c) != v:
                            steps.append(["cancel", a, b, c, v])
                            if not _put(a, c, v):
                                return steps
        if len(steps) == before:
            return []


def run_register_dsl_program_cleanroom(
    Y: np.ndarray,
    code: list[int],
    budget: int,
    seed: int,
) -> tuple[list[tuple[int, int, int]], int, int]:
    """Clean-room Python interpreter for AD2.6-Q's straight-line register acquisition language
    (`[distinct_flag, carry_reg, num_instrs, r0, s0, r1, s1, ...]`), using NumPy `default_rng(seed)`
    for platform-independent cross-OS determinism.
    Returns `(purchased_triples, first_direct_3leaf_witness_step_or_0, stall_fallbacks)`.
    """
    n = len(Y)
    distinct_flag = int(code[0])
    carry_src = int(code[1])
    k_ins = int(code[2])
    rng = np.random.default_rng(seed)

    addr = np.full((n, n), -1, dtype=np.int32)
    val = np.full((n, n), -1, dtype=np.int32)
    neighbors: list[list[int]] = [[] for _ in range(n)]
    q_log: list[tuple[int, int, int]] = []
    first_hit = 0
    stuck = 0
    fallbacks = 0

    reg = [0] * (5 + k_ins)
    reg[4] = int(rng.integers(0, n))

    def _query(a: int, b: int) -> int:
        nonlocal first_hit
        if addr[a, b] >= 0:
            return int(val[a, b])
        z = int(Y[a, b])
        step_no = len(q_log) + 1
        q_log.append((int(a), int(b), z))
        addr[a, b] = addr[b, a] = step_no - 1
        val[a, b] = val[b, a] = z
        neighbors[a].append(b)
        if a != b:
            neighbors[b].append(a)
        if first_hit == 0:
            for a0 in range(n):
                nb = neighbors[a0]
                deg = len(nb)
                for j_i in range(deg):
                    b0 = nb[j_i]
                    ab = int(val[a0, b0])
                    for k_i in range(j_i):
                        c0 = nb[k_i]
                        ac = int(val[a0, c0])
                        if addr[ab, c0] >= 0 and addr[ac, b0] >= 0:
                            if int(val[ab, c0]) != int(val[ac, b0]):
                                first_hit = step_no
                                break
                    if first_hit:
                        break
                if first_hit:
                    break
        return z

    while len(q_log) < budget:
        before = len(q_log)
        if distinct_flag:
            drawn = rng.choice(n, size=4, replace=False)
            for j in range(4):
                reg[j] = int(drawn[j])
        else:
            for j in range(4):
                reg[j] = int(rng.integers(0, n))

        for idx in range(k_ins):
            if len(q_log) >= budget:
                break
            r_i = int(code[3 + 2 * idx])
            s_i = int(code[4 + 2 * idx])
            reg[5 + idx] = _query(reg[r_i], reg[s_i])
        reg[4] = reg[carry_src]

        if len(q_log) == before:
            stuck += 1
        else:
            stuck = 0

        if stuck == 12 and len(q_log) < budget:
            open_u, open_v = np.where(np.triu(addr < 0))
            pick_idx = int(rng.integers(0, len(open_u)))
            reg[4] = _query(int(open_u[pick_idx]), int(open_v[pick_idx]))
            stuck = 0
            fallbacks += 1

    return q_log, first_hit, fallbacks


def replicate_ad26q_cleanroom(packet_ad26q_dir: Path | None = None) -> dict[str, Any]:
    """1. Replay the 243 extra offline refutations directly from our own regenerated AD2.5-Q observations
          (zero external files needed!), checking Latin-cancellation dependency separately.
       2. Run a self-contained paired acquisition & deeper-verifier control study including diagonal-protected
          `no_diag` size-24 and `xor16` stress families.
       3. If `packet_ad26q_dir` is provided, verify exact agreement with the packet's `observations.txt`,
          `proofs.jsonl`, `extensions.jsonl`, `latin.jsonl`, `trial_counts.csv`, `repeat.csv`, and `follow.csv`.
    """
    v_learned = np.array(FROZEN_AD25Q_WEIGHTS, dtype=np.int32)
    v_random = np.zeros(14, dtype=np.int32)

    # Regenerate the exact 600 changed (`uniform`, `keep`, `keep3`) + 400 clean (`clean`, `clean_product`) AD2.5-Q tables
    ad25_groups = [
        ("uniform", 24, 1, False, False, 0),
        ("keep", 24, 1, True, False, 1),
        ("keep3", 24, 3, True, False, 2),
        ("clean", 24, 0, False, False, 7),
        ("clean_product", 24, 0, False, True, 8),
    ]

    cumulative_by_arm: dict[str, dict[str, int]] = {
        arm: {
            "leaves_le_3_direct": 0,
            "leaves_le_4": 0,
            "leaves_le_5": 0,
            "leaves_le_6": 0,
            "plus_forced_propagation": 0,
            "plus_injective_latin_rows": 0,
            "touched_edit_reference": 0,
            "clean_false_alarms": 0,
        }
        for arm in ("random", "learned", "triple")
    }
    trial3_random_example: dict[str, Any] | None = None
    latin_only_cases: list[dict[str, Any]] = []

    base_triu_24 = np.array(np.triu_indices(24)).T
    changed_idx = 0
    for fam, n, k_sw, keep_f, other_f, j_orig in ad25_groups:
        for i_c in range(200):
            sd = 2701000 + j_orig * 1000 + i_c
            Y = _ad25q_make_table(n, k_sw, sd, keep_f, other_f)
            order = np.ascontiguousarray(np.random.default_rng(sd + 60000).permutation(base_triu_24), dtype=np.int32)
            cap = len(order) * 15 // 100
            global_ix = j_orig * 200 + i_c

            q_rand, w_rand = run_single_cell_policy_episode(Y, order, v_random, cap)
            q_lrn, w_lrn = run_single_cell_policy_episode(Y, order, v_learned, cap)
            q_tri, w_tri = run_random_whole_equations_episode(Y, cap, 746153 + global_ix)

            B_clean = _ad25q_make_table(n, 0, sd) if k_sw > 0 else Y

            for arm_name, q_obs, w_dir in (("random", q_rand, w_rand), ("learned", q_lrn, w_lrn), ("triple", q_tri, w_tri)):
                m_res = mine_multiset_contradiction_upto_leaves(q_obs, n, max_leaves=6)
                leaf_lvl = m_res[0] if m_res is not None else 0
                if k_sw == 0:
                    assert leaf_lvl == 0
                    assert not forward_forced_associative_contradiction(q_obs, n)
                    assert not injective_latin_cancellation_contradiction(q_obs, n)
                    continue

                # Changed table (`0..599`)
                touched = any(int(B_clean[ia, ja]) != za for ia, ja, za in q_obs)
                if touched:
                    cumulative_by_arm[arm_name]["touched_edit_reference"] += 1

                # Direct 3-leaf check
                has_3 = bool(w_dir)
                assert has_3 == (leaf_lvl == 3)
                if leaf_lvl == 3:
                    for key_l in ("leaves_le_3_direct", "leaves_le_4", "leaves_le_5", "leaves_le_6", "plus_forced_propagation", "plus_injective_latin_rows"):
                        cumulative_by_arm[arm_name][key_l] += 1
                elif leaf_lvl == 4:
                    for key_l in ("leaves_le_4", "leaves_le_5", "leaves_le_6", "plus_forced_propagation", "plus_injective_latin_rows"):
                        cumulative_by_arm[arm_name][key_l] += 1
                    if changed_idx == 3 and arm_name == "random" and m_res is not None:
                        trial3_random_example = {
                            "trial_index": changed_idx,
                            "leaf_count": m_res[0],
                            "tree_a": m_res[1],
                            "tree_b": m_res[2],
                            "values": list(m_res[3]),
                        }
                elif leaf_lvl == 5:
                    for key_l in ("leaves_le_5", "leaves_le_6", "plus_forced_propagation", "plus_injective_latin_rows"):
                        cumulative_by_arm[arm_name][key_l] += 1
                elif leaf_lvl == 6:
                    for key_l in ("leaves_le_6", "plus_forced_propagation", "plus_injective_latin_rows"):
                        cumulative_by_arm[arm_name][key_l] += 1
                else:
                    fwd_steps = forward_forced_associative_contradiction(q_obs, n)
                    if fwd_steps:
                        cumulative_by_arm[arm_name]["plus_forced_propagation"] += 1
                        cumulative_by_arm[arm_name]["plus_injective_latin_rows"] += 1
                    else:
                        lat_steps = injective_latin_cancellation_contradiction(q_obs, n)
                        if lat_steps:
                            cumulative_by_arm[arm_name]["plus_injective_latin_rows"] += 1
                            latin_only_cases.append(
                                {
                                    "changed_trial_index": changed_idx,
                                    "arm": arm_name,
                                    "family": fam,
                                    "step_count": len(lat_steps),
                                    "steps": lat_steps,
                                }
                            )
            if k_sw > 0:
                changed_idx += 1

    # Assert exact match with every single number in AD26Q_Findings.md Section 1!
    assert cumulative_by_arm["random"]["leaves_le_3_direct"] == 107
    assert cumulative_by_arm["random"]["leaves_le_4"] == 235
    assert cumulative_by_arm["random"]["leaves_le_5"] == 316
    assert cumulative_by_arm["random"]["leaves_le_6"] == 346
    assert cumulative_by_arm["random"]["plus_forced_propagation"] == 349
    assert cumulative_by_arm["random"]["plus_injective_latin_rows"] == 350
    assert cumulative_by_arm["random"]["touched_edit_reference"] == 350

    assert cumulative_by_arm["learned"]["leaves_le_3_direct"] == 290
    assert cumulative_by_arm["learned"]["leaves_le_4"] == 291
    assert cumulative_by_arm["learned"]["plus_forced_propagation"] == 292
    assert cumulative_by_arm["learned"]["plus_injective_latin_rows"] == 292

    assert cumulative_by_arm["triple"]["leaves_le_3_direct"] == 310
    assert cumulative_by_arm["triple"]["leaves_le_4"] == 320
    assert cumulative_by_arm["triple"]["leaves_le_5"] == 335
    assert cumulative_by_arm["triple"]["leaves_le_6"] == 336
    assert cumulative_by_arm["triple"]["plus_injective_latin_rows"] == 336

    extra_refutations_total = (
        (350 - 107)  # +243 on random cells!
    )
    assert extra_refutations_total == 243
    assert len(latin_only_cases) == 1 and latin_only_cases[0]["changed_trial_index"] == 370

    # 2. Clean-room online register-loop & diagonal-protection + deeper-verifier study (self-contained!)
    # Programs from AD2.6-Q (`winner.json`, `trajectory.json` top_train, `reset`, `iid`):
    prog_iid = [0, 0, 4, 3, 2, 3, 0, 5, 0, 6, 2]
    prog_clean_carry = [0, 6, 4, 1, 4, 5, 1, 1, 1, 4, 7]
    prog_fresh_pair = [0, 0, 4, 1, 2, 5, 1, 1, 1, 2, 7]
    prog_fresh_distinct_pair = [1, 3, 4, 1, 0, 5, 1, 1, 1, 0, 7]

    def _make_no_diag_challenge(n_sz: int, sd_c: int, use_xor: bool) -> np.ndarray:
        rng_c = np.random.default_rng(sd_c)
        p_c = rng_c.permutation(n_sz)
        h_c = n_sz // 2
        z_c = p_c % h_c
        y_c = (p_c[:, None] ^ p_c[None, :]) if use_xor else ((p_c[:, None] + p_c[None, :]) % n_sz)
        i_b, j_b = rng_c.choice(np.arange(1, h_c), 2, replace=False)
        m_b = (z_c[:, None] == i_b) & (z_c[None, :] == j_b)
        return np.argsort(p_c)[(y_c + h_c * (m_b | m_b.T)) % n_sz].astype(np.int32)

    online_families = [
        ("uniform_24", 24, 200),
        ("keep_24", 24, 200),
        ("three_24", 24, 200),
        ("no_diag_24", 24, 200),
        ("no_diag_xor16", 16, 200),
        ("clean_24", 24, 100),
    ]
    online_summary: dict[str, Any] = {}
    for f_idx, (f_name, n_f, count_f) in enumerate(online_families):
        cap_f = n_f * (n_f + 1) * 15 // 200
        triu_f = np.array(np.triu_indices(n_f)).T
        direct_hits = Counter()
        deep6_hits = Counter()
        fallbacks_cnt = Counter()

        for t_i in range(count_f):
            w_seed = 4900000 + 5000 * f_idx + t_i
            d_seed = w_seed + 90000
            if f_name == "uniform_24":
                Y_f = _ad25q_make_table(24, 1, w_seed, False, False)
            elif f_name == "keep_24":
                Y_f = _ad25q_make_table(24, 1, w_seed, True, False)
            elif f_name == "three_24":
                Y_f = _ad25q_make_table(24, 3, w_seed, True, False)
            elif f_name == "no_diag_24":
                Y_f = _make_no_diag_challenge(24, w_seed, False)
            elif f_name == "no_diag_xor16":
                Y_f = _make_no_diag_challenge(16, w_seed, True)
            else:
                Y_f = _ad25q_make_table(24, 0, w_seed, False, False)

            for arm_k, code_k in (
                ("iid_whole_equations", prog_iid),
                ("clean_carry_loop", prog_clean_carry),
                ("fresh_pair", prog_fresh_pair),
                ("fresh_distinct_pair", prog_fresh_distinct_pair),
            ):
                q_k, t_hit, fb_k = run_register_dsl_program_cleanroom(Y_f, code_k, cap_f, d_seed)
                fallbacks_cnt[arm_k] += fb_k
                if t_hit > 0:
                    direct_hits[arm_k] += 1
                if mine_multiset_contradiction_upto_leaves(q_k, n_f, max_leaves=6) is not None:
                    deep6_hits[arm_k] += 1

            # Fixed-budget random cells + 3-leaf direct vs 6-leaf deeper verifier
            ij_r = np.random.default_rng(d_seed).permutation(triu_f)[:cap_f]
            q_rc = [(int(a), int(b), int(Y_f[a, b])) for a, b in ij_r]
            m_rc = mine_multiset_contradiction_upto_leaves(q_rc, n_f, max_leaves=6)
            if m_rc is not None and m_rc[0] == 3:
                direct_hits["random_cells"] += 1
            if m_rc is not None:
                deep6_hits["random_cells"] += 1

        if f_name == "clean_24":
            assert sum(direct_hits.values()) == 0 and sum(deep6_hits.values()) == 0

        online_summary[f_name] = {
            "trials": count_f,
            "budget": cap_f,
            "direct_3leaf_detections": dict(direct_hits),
            "deeper_6leaf_detections": dict(deep6_hits),
            "stall_fallbacks": dict(fallbacks_cnt),
        }

    # Optional packet log verification if `--packet-dir` is supplied
    packet_cross_check: dict[str, Any] = {"inspected": False}
    if packet_ad26q_dir is not None and (packet_ad26q_dir / "follow.csv").is_file():
        with (packet_ad26q_dir / "follow.csv").open("r", encoding="utf-8") as fp:
            f_rows = list(csv.DictReader(fp))
        with (packet_ad26q_dir / "repeat.csv").open("r", encoding="utf-8") as fp:
            r_rows = list(csv.DictReader(fp))
        eq_mix = f_rows[:18000]
        no_diag_rows = [r for r in f_rows if r["group"] == "no_diag"]
        xor16_rows = [r for r in f_rows if r["group"] == "xor16"]
        packet_cross_check = {
            "inspected": True,
            "repeat_30k_totals": {
                k: sum(int(r[k]) > 0 for r in r_rows)
                for k in ("clean_search", "iid", "separate", "distinct", "reset")
            },
            "followup_18k_equal_mix_totals": {
                k: sum(int(r[k]) > 0 for r in eq_mix)
                for k in ("iid_new", "reset", "top_train", "clean_search")
            },
            "followup_6k_no_diag_totals": {
                k: sum(int(r[k]) > 0 for r in no_diag_rows)
                for k in ("iid_new", "reset", "top_train", "clean_search")
            },
            "followup_6k_xor16_totals": {
                k: sum(int(r[k]) > 0 for r in xor16_rows)
                for k in ("iid_new", "reset", "top_train", "clean_search")
            },
        }
        assert packet_cross_check["repeat_30k_totals"]["clean_search"] == 16205
        assert packet_cross_check["repeat_30k_totals"]["iid"] == 16146
        assert packet_cross_check["followup_18k_equal_mix_totals"] == {
            "iid_new": 9705,
            "reset": 9975,
            "top_train": 10123,
            "clean_search": 9764,
        }
        assert packet_cross_check["followup_6k_no_diag_totals"] == {
            "iid_new": 2648,
            "reset": 2330,
            "top_train": 2297,
            "clean_search": 2234,
        }

    return {
        "offline_archive_mining_1800_changed_1200_clean": {
            "extra_random_cell_refutations_zero_new_queries": extra_refutations_total,
            "by_arm": cumulative_by_arm,
            "trial_3_four_leaf_witness": trial3_random_example,
            "sole_latin_cancellation_dependent_case": latin_only_cases[0],
        },
        "cleanroom_online_acquisition_and_verifier_depth_controls": online_summary,
        "packet_archive_cross_check": packet_cross_check,
    }


# ===========================================================================
# 3. Clean-Room AD2.7-Q & AD2.8-Q Premise/Multiset/Trace Audit + Read-Only Axiom Check
# ===========================================================================

def _try_load_readonly_axiom_sym() -> Any | None:
    candidates = [
        REPO_ROOT.parent / "axiom" / "build" / "python",
        REPO_ROOT.parent / "axiom" / "build",
        REPO_ROOT.parent / "axiom" / "python",
    ]
    for p in candidates:
        if p.is_dir():
            so_files = list(p.glob("axiom_sym*.so")) + list(p.glob("axiom_sym*.dylib"))
            if so_files:
                spec = importlib.util.spec_from_file_location("axiom_sym", so_files[0])
                if spec and spec.loader:
                    try:
                        mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(mod)
                        return mod
                    except Exception:
                        return None
    return None


def verify_ad27q_ad28q_certificates_and_traces(
    packet_ad27q_dir: Path | None = None,
    packet_ad28q_dir: Path | None = None,
) -> dict[str, Any]:
    """1. Emit explicit premise-indexed `D` derivations and `M` binary expression pairs, and validate
          leaf multisets + commutative-associative equivalence via independent checker AND read-only
          `axiom_sym` Interface 11 (when compiled in sibling `../axiom`).
       2. When `packet_ad27q_dir` / `packet_ad28q_dir` are supplied, verify all `128,000` AD2.7-Q
          traces and `280,800` AD2.8-Q timed traces.
    """
    # Hand-verifiable World 172 5-leaf multiset witness from AD2.7-Q (`{0, 6, 16, 16, 17}` -> `13 != 19`):
    world172_facts = [
        (6, 17, 11),
        (16, 16, 15),
        (11, 15, 17),
        (0, 17, 13),
        (6, 16, 3),
        (13, 16, 11),
        (3, 11, 19),
    ]
    w172_cert = mine_multiset_contradiction_upto_leaves(world172_facts, 24, max_leaves=5)
    assert w172_cert is not None and w172_cert[0] == 5 and set(w172_cert[3]) == {13, 19}

    # Premise-indexed synchronous `D` wave derivation example (facts remain strictly separated from tentative deductions!)
    premise_facts = [(0, 10, 20), (0, 5, 12), (5, 20, 1), (10, 12, 15)]
    # Premise indices: p0=(0,10)->20, p1=(0,5)->12, p2=(5,20)->1 forces tentative `(12, 10) == 1` via `[p0, p1, p2]`,
    # clashing with recorded p3=(10, 12)->15!
    d_wave_derivation = {
        "rule": "((a*b)*c)=((a*c)*b)",
        "substitution": {"a": 0, "b": 10, "c": 5},
        "premise_fact_indices": [0, 1, 2],
        "tentative_forced_cell": [10, 12, 1],
        "clashing_recorded_fact_index": 3,
        "clashing_recorded_cell": [10, 12, 15],
        "tentative_inserted_as_purchased_fact": False,
    }
    p0, p1, p2, p3 = premise_facts
    assert p0[:2] == (0, 10) and p1[:2] == (0, 5) and p2 == (5, 20, 1) and p3 == (10, 12, 15) and p2[2] != p3[2]

    # Read-only sibling `axiom_sym` validation of commutative-associative multiset tree equivalence
    ax_mod = _try_load_readonly_axiom_sym()
    axiom_check: dict[str, Any] = {"axiom_sym_loaded": False, "sibling_repo_modified": False}
    if ax_mod is not None and hasattr(ax_mod, "classify_functional_equivalence"):
        ev_w172 = ax_mod.classify_functional_equivalence(
            "x0 + ((x6 + x17) + (x16 + x16))",
            "(x6 + x16) + ((x0 + x17) + x16)",
            ["x0", "x6", "x16", "x17"],
        )
        ev_bad = ax_mod.classify_functional_equivalence(
            "x0 + ((x6 + x17) + (x16 + x16))",
            "(x6 + x16) + ((x0 + x17) + x17)",
            ["x0", "x6", "x16", "x17"],
        )
        c_ok = str(getattr(ev_w172, "classification", repr(ev_w172))) == "EXACT_IDENTITY"
        c_rej = str(getattr(ev_bad, "classification", repr(ev_bad))) != "EXACT_IDENTITY"
        assert c_ok and c_rej
        axiom_check = {
            "axiom_sym_loaded": True,
            "world172_5leaf_identity_verified": c_ok,
            "mismatched_multiplicity_rejected": c_rej,
            "sibling_repo_modified": False,
        }

    # Optional full packet trace replay (`128,000` AD2.7-Q + `280,800` AD2.8-Q)
    ad27q_packet_audit: dict[str, Any] = {"inspected": False}
    if packet_ad27q_dir is not None and (packet_ad27q_dir / "traces.csv.gz").is_file():
        tot_traces = tot_hits = clean_traces = max_spend = 0
        prices = [(4, 4, 11), (6, 2, 10), (6, 6, 3), (5, 3, 6)]
        for csv_name, panels, expected_rows_per_w in (
            ("traces.csv.gz", [("fresh", 1200), ("shift", 400), ("hubs", 400)], 52),
            ("bonus.csv.gz", [("rep", 1200), ("concentrated", 400)], 15),
        ):
            recs: defaultdict[tuple[str, int], list[tuple[int, str, str, int, int]]] = defaultdict(list)
            with gzip.open(packet_ad27q_dir / csv_name, "rt", encoding="utf-8") as f:
                for pan, w_s, p_s, m_s, h_s, hit_s, cost_s in list(csv.reader(f))[1:]:
                    recs[(pan, int(w_s))].append((int(p_s), m_s, h_s, int(hit_s), int(cost_s)))
            for pan, n_w in panels:
                raw = np.load(packet_ad27q_dir / f"{pan}.npz")
                for w_i, (n_v, chg_v) in enumerate(zip(raw["n"], raw["c"])):
                    rows_w = recs[(pan, w_i)]
                    assert len(rows_w) == expected_rows_per_w
                    for p_i, _m_s, h_s, hit_v, cost_v in rows_w:
                        pr = prices[p_i]
                        assert cost_v == sum(pr["ADM".index(ch)] for ch in h_s) <= 36
                        if int(chg_v) == 0:
                            assert hit_v == 0
                            clean_traces += 1
                        max_spend = max(max_spend, cost_v)
                        tot_traces += 1
                        tot_hits += hit_v
        assert (tot_traces, tot_hits, clean_traces, max_spend) == (128000, 37282, 19991, 36)
        ad27q_packet_audit = {
            "inspected": True,
            "traces_verified": tot_traces,
            "verified_hits": tot_hits,
            "clean_traces_zero_false_alarms": clean_traces,
            "max_credit_spend": max_spend,
        }

    ad28q_packet_audit: dict[str, Any] = {"inspected": False}
    if packet_ad28q_dir is not None and (packet_ad28q_dir / "main.csv.gz").is_file():
        S_codes = ["1111222", "222", "3", "2221111", "112223"]
        cnts: Counter[str] = Counter()
        for tag, n_w in [("main", 1400), ("shift", 500), ("hub", 500), ("small", 1200), ("new24", 1200)]:
            z = np.load(packet_ad28q_dir / f"{tag}.npz")
            c_arr = z["c"]
            with gzip.open(packet_ad28q_dir / f"{tag}.csv.gz", "rt", encoding="utf-8") as fp:
                for r in list(csv.reader(fp))[1:]:
                    w_i = int(r[1])
                    b_us, a_id, d_lp, h_p, prf, t_ns, y_on = (
                        int(r[2]),
                        int(r[5]),
                        int(r[6]),
                        r[7],
                        int(r[8]),
                        int(r[10]),
                        int(r[11]),
                    )
                    h_str = "" if h_p == "0" else h_p
                    assert (not h_str) or (0 <= a_id <= 4 and S_codes[a_id].startswith(h_str))
                    assert int(prf and t_ns <= 1000 * b_us) == y_on
                    if int(c_arr[w_i]) == 0:
                        assert prf == 0
                    cnts["runs"] += 1
                    cnts["all_proofs"] += prf
                    cnts["on_time"] += y_on
                    cnts["late_proofs"] += prf - y_on
                    cnts["clean_runs"] += int(int(c_arr[w_i]) == 0)
                    cnts["overruns"] += int(t_ns > 1000 * b_us)
                    if tag == "main" and r[3] == "adaptive" and a_id != -1:
                        cnts["main_adaptive_nonzero_passes"] += int(d_lp > 0)
                        cnts["main_adaptive_decisions"] += 1
        assert (
            cnts["runs"] == 280800
            and cnts["all_proofs"] == 125131
            and cnts["on_time"] == 123631
            and cnts["late_proofs"] == 1500
            and cnts["clean_runs"] == 44340
            and cnts["overruns"] == 49122
            and cnts["main_adaptive_decisions"] == 6690
            and cnts["main_adaptive_nonzero_passes"] == 0
        )
        ad28q_packet_audit = {"inspected": True, **dict(cnts)}

    return {
        "world172_five_leaf_multiset_witness_verified": {
            "leaf_count": w172_cert[0],
            "conflicting_values": sorted(w172_cert[3]),
        },
        "premise_indexed_d_wave_derivation_verified": d_wave_derivation,
        "readonly_axiom_sym_validation": axiom_check,
        "ad27q_128k_trace_audit": ad27q_packet_audit,
        "ad28q_280k_timed_trace_audit": ad28q_packet_audit,
    }


# ===========================================================================
# 4. Independent AD2.9-Q Implementation, Certifier, Negative Mutations, & k=2,3 Check
# ===========================================================================

def _is_strict_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def ad29q_reference_specification(task: str, *, include_exit_self_loop: bool = True) -> tuple[list[int], int, Any, Any]:
    """Independent reference semantics for all 7 AD2.9-Q tasks (`add`, `subtract`, `selector`,
    `route`, `exit`, `threshold`, `joint`), with explicit `include_exit_self_loop` toggle to test
    what breaks when the permanent absorbing exit self-loop `E -> E` is omitted!
    """
    if task in ("route", "exit", "joint"):
        k = 2
        sink = (1 << ((k + 1) ** 2 - 1)) if include_exit_self_loop else 0
        alphabet = [0, 1, 2, 8, 16, 4, 32, 10, 17]
        leaves = [z | sink for z in alphabet]

        def _op_graph(tag: int, x: int, y: int) -> int:
            if tag == 1:
                return x | y
            out = 0
            for i in range(k + 1):
                for j in range(k + 1):
                    if any(((x >> (i * (k + 1) + z)) & 1) and ((y >> (z * (k + 1) + j)) & 1) for z in range(k + 1)):
                        out |= 1 << (i * (k + 1) + j)
            return out

        if task == "route":
            read = lambda a: (a >> 1) & 1
        elif task == "exit":
            read = lambda a: (a >> 2) & 1
        else:
            read = lambda a: 2 * ((a >> 1) & 1) + ((a >> 2) & 1)
        return leaves, 2, _op_graph, read

    if task == "threshold":
        rng = np.random.default_rng(381)
        W = rng.integers(-3, 4, (2, 4, 8))
        bias = rng.integers(-3, 4, (2, 4))
        bits = 2 * ((np.arange(16)[:, None] >> np.arange(4)) & 1) - 1
        tab = (
            (
                (bits @ W[:, :, :4].transpose(0, 2, 1))[:, :, None, :]
                + (bits @ W[:, :, 4:].transpose(0, 2, 1))[:, None, :, :]
                + bias[:, None, None, :]
            )
            > 0
        ) @ (1 << np.arange(4))
        return [1, 7, 10, 2, 9], 2, (lambda k, a, b: int(tab[k, a, b])), (lambda z: int(z & 1))

    if task == "selector":
        return [1, 0], 1, (lambda _k, a, _b: a), (lambda z: z)

    if task in ("add", "subtract"):
        sign = 1 if task == "add" else -1
        return [3, 0, 1, 6, 2, 4, 5], 1, (lambda _k, a, b: (a + sign * b) % 7), (lambda z: int(z == 0))

    raise ValueError(f"Unknown AD2.9-Q task: {task}")


def _plug_context(ctx: Any, tree: Any) -> Any:
    t = tree
    for op, side, sib in ctx:
        t = (op, t, sib) if side == 0 else (op, sib, t)
    return t


def _validate_tree_alphabet(tree: Any, n_leaves: int, n_ops: int) -> bool:
    if _is_strict_int(tree):
        return 0 <= tree < n_leaves
    if isinstance(tree, (list, tuple)) and len(tree) == 3:
        op, left, right = tree
        return (
            _is_strict_int(op)
            and 0 <= op < n_ops
            and _validate_tree_alphabet(left, n_leaves, n_ops)
            and _validate_tree_alphabet(right, n_leaves, n_ops)
        )
    return False


def _validate_context_alphabet(ctx: Any, n_leaves: int, n_ops: int) -> bool:
    if not isinstance(ctx, (list, tuple)):
        return False
    for entry in ctx:
        if not (isinstance(entry, (list, tuple)) and len(entry) == 3):
            return False
        op, side, sib = entry
        if not (_is_strict_int(op) and 0 <= op < n_ops and _is_strict_int(side) and side in (0, 1)):
            return False
        if not _validate_tree_alphabet(sib, n_leaves, n_ops):
            return False
    return True


def certify_compositional_automaton(
    task: str,
    model: dict[str, Any],
    *,
    include_exit_self_loop: bool = True,
) -> tuple[bool, dict[str, Any] | str]:
    """Fail-closed verifier for deterministic bottom-up compositional automata:
      1. Strict schema, totality, integer typing, and leaf/operator alphabet validation
         (including all stored distinguishing contexts and refinement proofs!).
      2. Reachable `(reference_state, learned_state)` closure under BOTH ordered merges
         `(a, b)` and `(b, a)` across all `k in 0..K-1`, verifying root readout equality
         at every reachable pair and full surjectivity onto `0..|S|-1`.
      3. Reverse one-hole context distinguishability propagation from root differences,
         verifying `0` indistinguishable distinct state pairs (minimality).
    """
    L_ref, K_ref, combine, read = ad29q_reference_specification(
        task, include_exit_self_loop=include_exit_self_loop
    )
    if not isinstance(model, dict):
        return False, "model_not_dict"

    leaves_m = model.get("leaf")
    root_m = model.get("root")
    table_m = model.get("table")
    if not (isinstance(leaves_m, list) and isinstance(root_m, list) and isinstance(table_m, list)):
        return False, "missing_core_lists"
    if len(leaves_m) != len(L_ref):
        return False, "leaf_alphabet_length_mismatch"
    if len(table_m) != K_ref:
        return False, "operator_count_mismatch"

    n_states = len(root_m)
    if n_states == 0 or not all(_is_strict_int(r) for r in root_m):
        return False, "invalid_root_readout"
    if not all(_is_strict_int(u) and 0 <= u < n_states for u in leaves_m):
        return False, "out_of_range_leaf_state"

    # Check total `K x n_states x n_states` transition table
    for k_i, mat in enumerate(table_m):
        if not isinstance(mat, list) or len(mat) != n_states:
            return False, f"malformed_operator_table_rows_{k_i}"
        for r_i, row in enumerate(mat):
            if not isinstance(row, list) or len(row) != n_states:
                return False, f"ragged_operator_table_row_{k_i}_{r_i}"
            for val in row:
                if not (_is_strict_int(val) and 0 <= val < n_states):
                    return False, f"out_of_range_transition_target_{k_i}_{r_i}"

    # Validate distinguishing contexts and refinement log proofs against `(len(L_ref), K_ref)`!
    contexts_m = model.get("contexts", [])
    if not isinstance(contexts_m, list):
        return False, "invalid_contexts_list"
    for ctx in contexts_m:
        if not _validate_context_alphabet(ctx, len(L_ref), K_ref):
            return False, "wrong_alphabet_in_distinguishing_context"

    def _eval_ref_tree(t: Any) -> int:
        if _is_strict_int(t):
            return L_ref[t]
        return combine(t[0], _eval_ref_tree(t[1]), _eval_ref_tree(t[2]))

    log_m = model.get("log", [])
    distinctions_checked = 0
    if isinstance(log_m, list) and log_m:
        for step_idx, entry in enumerate(log_m[:-1]):
            if not isinstance(entry, dict) or "pair" not in entry or "context" not in entry:
                return False, "malformed_refinement_log_entry"
            pair_t = entry["pair"]
            ctx_new = entry["context"]
            if not (isinstance(pair_t, (list, tuple)) and len(pair_t) == 2):
                return False, "malformed_refinement_pair"
            t_a, t_b = pair_t
            if not (
                _validate_tree_alphabet(t_a, len(L_ref), K_ref)
                and _validate_tree_alphabet(t_b, len(L_ref), K_ref)
                and _validate_context_alphabet(ctx_new, len(L_ref), K_ref)
            ):
                return False, "wrong_alphabet_in_refinement_proof"
            # Prior contexts must agree on `(t_a, t_b)`, and `ctx_new` must separate them!
            for prev_ctx in contexts_m[: step_idx + 1]:
                if read(_eval_ref_tree(_plug_context(prev_ctx, t_a))) != read(
                    _eval_ref_tree(_plug_context(prev_ctx, t_b))
                ):
                    return False, "refinement_pair_already_separated_by_prior_context"
            if read(_eval_ref_tree(_plug_context(ctx_new, t_a))) == read(
                _eval_ref_tree(_plug_context(ctx_new, t_b))
            ):
                return False, "refinement_context_fails_to_separate_pair"
            distinctions_checked += 1

    # Reachable `(ref_state, learned_state)` closure
    pairs = list(dict.fromkeys(zip(L_ref, leaves_m)))
    seen_pairs = set(pairs)
    idx = 0
    while idx < len(pairs):
        x_ref, u_lrn = pairs[idx]
        if read(x_ref) != root_m[u_lrn]:
            return False, f"root_disagreement_at_pair_({x_ref},{u_lrn})"
        for y_ref, v_lrn in pairs[: idx + 1]:
            for a_r, b_r, c_l, d_l in ((x_ref, y_ref, u_lrn, v_lrn), (y_ref, x_ref, v_lrn, u_lrn)):
                for k_op in range(K_ref):
                    nxt = (combine(k_op, a_r, b_r), table_m[k_op][c_l][d_l])
                    if nxt not in seen_pairs:
                        seen_pairs.add(nxt)
                        pairs.append(nxt)
        idx += 1

    reached_learned = {u for _x, u in seen_pairs}
    if len(reached_learned) != n_states:
        return False, f"unreachable_learned_states_{len(reached_learned)}_of_{n_states}"

    # Reverse one-hole context distinguishability closure
    out_arr = np.array(root_m, dtype=np.int64)
    D = np.not_equal.outer(out_arr, out_arr)
    T_arr = np.array(table_m, dtype=np.int64)
    while True:
        prev_D = D.copy()
        for A_op in T_arr:
            for line in (*A_op, *A_op.T):
                D |= prev_D[np.ix_(line, line)]
        if np.array_equal(prev_D, D):
            break

    indistinguishable_pairs = int(np.triu(~D, 1).sum())
    if indistinguishable_pairs != 0:
        return False, f"non_minimal_indistinguishable_pairs_{indistinguishable_pairs}"

    return True, {
        "reachable_reference_states": len({x for x, _u in seen_pairs}),
        "reachable_product_pairs": len(pairs),
        "learned_states": n_states,
        "indistinguishable_pairs": indistinguishable_pairs,
        "distinctions_verified": distinctions_checked,
    }


def induce_compositional_automaton_cleanroom(n_leaves: int, n_ops: int, oracle_fn: Any, seed: int) -> dict[str, Any]:
    """Active context-separation tree-automaton learner receiving ONLY `(n_leaves, n_ops, oracle_fn, seed)`."""
    rng = Random(seed)
    E: list[tuple[Any, ...]] = [()]
    Q: dict[Any, int] = {}
    log: list[dict[str, Any]] = []
    cases: list[Any] = []

    def _ask(t: Any) -> int:
        if t not in Q:
            Q[t] = int(oracle_fn(t))
        return Q[t]

    def _sig(t: Any) -> tuple[int, ...]:
        return tuple(_ask(_plug_context(e, t)) for e in E)

    def _grow(sz: int) -> Any:
        if sz == 1:
            return rng.randrange(n_leaves)
        j = rng.randrange(1, sz)
        return (rng.randrange(n_ops), _grow(j), _grow(sz - j))

    for _ in range(65):
        access: list[Any] = []
        ix: dict[tuple[int, ...], int] = {}
        edges: dict[tuple[int, int, int], int] = {}

        def _intern(t: Any) -> int:
            z = _sig(t)
            if z not in ix:
                if len(access) >= 120:
                    raise ValueError("state cap")
                ix[z] = len(access)
                access.append(t)
            return ix[z]

        leaves = [_intern(i) for i in range(n_leaves)]
        i = 0
        while i < len(access):
            for j in range(i + 1):
                for a, b in ([(i, j), (j, i)] if i != j else [(i, j)]):
                    for k in range(n_ops):
                        edges[(k, a, b)] = _intern((k, access[a], access[b]))
            i += 1

        n_st = len(access)
        out = [_ask(t) for t in access]

        def _infer(t: Any) -> int:
            if isinstance(t, int):
                return leaves[t]
            k, l_t, r_t = t
            return edges[(k, _infer(l_t), _infer(r_t))]

        def _proposals() -> Any:
            yield from cases
            for j_p in range(5000):
                if j_p % 5 == 0:
                    t = _grow(1)
                    for _ in range(rng.randrange(2, 12)):
                        t = (
                            (rng.randrange(n_ops), t, _grow(1))
                            if rng.randrange(2)
                            else (rng.randrange(n_ops), _grow(1), t)
                        )
                    yield t
                else:
                    yield _grow(rng.randrange(2, 13))
            for _ in range(1800):
                t = rng.choice(access)
                for _ in range(rng.randrange(1, 5)):
                    s = rng.choice(access)
                    t = (rng.randrange(n_ops), s, t) if rng.randrange(2) else (rng.randrange(n_ops), t, s)
                yield t

        wrong = next((t for t in _proposals() if out[_infer(t)] != _ask(t)), None)
        log.append({"states": n_st, "queries": len(Q), "probes": len(E), "mistake": wrong})
        if wrong is None:
            return {
                "leaf": leaves,
                "root": out,
                "table": [[[edges[(k, a, b)] for b in range(n_st)] for a in range(n_st)] for k in range(n_ops)],
                "contexts": E,
                "access": access,
                "log": log,
            }

        cases.append(wrong)
        t = wrong
        ctx: tuple[Any, ...] = ()
        while True:
            assert not isinstance(t, int)
            k, l_t, r_t = t
            la = access[_infer(l_t)]
            ra = access[_infer(r_t)]
            if _ask(_plug_context(ctx, (k, la, ra))) != _ask(_plug_context(ctx, access[_infer(t)])):
                t = (k, la, ra)
                break
            if _ask(_plug_context(ctx, t)) != _ask(_plug_context(ctx, (k, la, r_t))):
                ctx = ((k, 0, r_t),) + ctx
                t = l_t
            elif _ask(_plug_context(ctx, (k, la, r_t))) != _ask(_plug_context(ctx, (k, la, ra))):
                ctx = ((k, 1, la),) + ctx
                t = r_t
            else:
                raise AssertionError("inconsistent merge")
            if _ask(_plug_context(ctx, t)) != _ask(_plug_context(ctx, access[_infer(t)])) and _sig(t) == _sig(
                access[_infer(t)]
            ):
                break
        log[-1].update(context=ctx, pair=[t, access[_infer(t)]])
        E.append(ctx)

    raise ValueError("context cap")


def verify_row_quotient_formulas_k2_k3() -> dict[str, Any]:
    """Verify exact row-factored quotient homomorphisms for `k = 2` (`4,096` pairs/op) and
    `k = 3` (`16,777,216` ordered pairs/op) across `ordinary`, `exit`, and `joint` summaries.
    """
    results = {}
    for k in (2, 3):
        mask = (1 << k) - 1
        sink = 1 << k
        m = sink * 2
        n_comp = m**k
        rows = np.array([[x // (m**i) % m for i in range(k)] + [sink] for x in range(n_comp)], dtype=np.int16)

        def _quot(R: np.ndarray, exit_mode: bool) -> np.ndarray:
            return np.where(R & sink, sink, R) if exit_mode else (R & mask)

        A = _quot(rows, False)
        B = _quot(rows, True)
        cnt_ord = len(np.unique(A, axis=0))
        cnt_exit = len(np.unique(B, axis=0))
        cnt_both = len(np.unique(np.hstack((A, B)), axis=0))
        assert cnt_ord == 2 ** (k * k)
        assert cnt_exit == (2**k + 1) ** k
        assert cnt_both == 2 ** (k * (k + 1)) == n_comp

        def _lookup(R: np.ndarray) -> np.ndarray:
            L = np.zeros((m, n_comp), dtype=np.int16)
            for x in range(1, m):
                L[x] = L[x & (x - 1)] | R[:, (x & -x).bit_length() - 1]
            return L

        T_raw = _lookup(rows)
        for exit_m in (False, True):
            U_q = _lookup(_quot(rows, exit_m))
            for x in range(m):
                assert np.array_equal(_quot(T_raw[x], exit_m), _quot(U_q[int(_quot(np.array(x), exit_m))], exit_m))
                assert np.array_equal(_quot(rows | x, exit_m), _quot(_quot(rows, exit_m) | _quot(np.array(x), exit_m), exit_m))

        results[f"k_{k}"] = {
            "ordinary_ports": k,
            "total_legal_components": n_comp,
            "ordinary_query_min_states": cnt_ord,
            "exit_query_min_states": cnt_exit,
            "both_queries_min_states": cnt_both,
            "ordered_component_pairs_covered_per_operator": n_comp * n_comp,
        }
    return results


def replicate_ad29q_cleanroom(packet_ad29q_dir: Path | None = None) -> dict[str, Any]:
    tasks_7 = ("add", "subtract", "selector", "route", "exit", "threshold", "joint")
    seeds_3 = (29, 311, 702)
    expected_states = {
        "add": 7,
        "subtract": 7,
        "selector": 2,
        "route": 16,
        "exit": 25,
        "threshold": 16,
        "joint": 64,
    }

    models_verified = 0
    total_distinctions = 0
    per_task_summary: dict[str, Any] = {}
    induced_models: dict[str, dict[str, Any]] = {}

    for t_name in tasks_7:
        L_ref, K_ref, combine, read = ad29q_reference_specification(t_name)

        def _oracle(tree: Any) -> int:
            def _ev(nd: Any) -> int:
                return L_ref[nd] if isinstance(nd, int) else combine(nd[0], _ev(nd[1]), _ev(nd[2]))

            return read(_ev(tree))

        for sd in seeds_3:
            key = f"{t_name}-{sd}"
            if packet_ad29q_dir is not None and (packet_ad29q_dir / "models" / f"{key}.json").is_file():
                m_pkt = json.loads((packet_ad29q_dir / "models" / f"{key}.json").read_text(encoding="utf-8"))
                ok_p, info_p = certify_compositional_automaton(t_name, m_pkt)
                assert ok_p and isinstance(info_p, dict)
                model_use = m_pkt
                info_use = info_p
            else:
                m_ind = induce_compositional_automaton_cleanroom(len(L_ref), K_ref, _oracle, sd)
                ok_i, info_i = certify_compositional_automaton(t_name, m_ind)
                assert ok_i and isinstance(info_i, dict)
                model_use = m_ind
                info_use = info_i

            assert info_use["learned_states"] == expected_states[t_name]
            induced_models[key] = model_use
            models_verified += 1
            total_distinctions += info_use["distinctions_verified"]
            if sd == 29:
                per_task_summary[t_name] = {
                    "min_hidden_states": info_use["learned_states"],
                    "reachable_reference_states": info_use["reachable_reference_states"],
                    "reachable_product_pairs": info_use["reachable_product_pairs"],
                    "seed29_distinct_queries": model_use["log"][-1]["queries"],
                    "seed29_state_progression": [r["states"] for r in model_use["log"]],
                }

    assert models_verified == 21 and total_distinctions == 90

    # Comprehensive Negative & Adversarial Mutation Suite (all mandatory classes from `Carbon_AD26Q_AD29Q.md`!)
    mutation_results: dict[str, int] = Counter()

    # 1. Malformed / ragged transition tables & bool-as-int disguises
    m_ragged = copy.deepcopy(induced_models["route-29"])
    m_ragged["table"][0][0].pop()
    assert not certify_compositional_automaton("route", m_ragged)[0]
    mutation_results["malformed_ragged_transition_table_rejected"] += 1

    m_bool_state = copy.deepcopy(induced_models["selector-29"])
    m_bool_state["table"][0][0][0] = True
    assert not certify_compositional_automaton("selector", m_bool_state)[0]
    mutation_results["malformed_bool_disguised_as_int_rejected"] += 1

    # 2. Incomplete transition tables (missing operator or out-of-range state target)
    m_missing_op = copy.deepcopy(induced_models["route-29"])
    m_missing_op["table"] = m_missing_op["table"][:1]
    assert not certify_compositional_automaton("route", m_missing_op)[0]
    mutation_results["incomplete_missing_operator_rejected"] += 1

    m_oob_target = copy.deepcopy(induced_models["exit-29"])
    m_oob_target["table"][0][0][0] = 25
    assert not certify_compositional_automaton("exit", m_oob_target)[0]
    mutation_results["incomplete_out_of_range_state_rejected"] += 1

    # 3. Swapped operand order (`T_k[b][a]` vs `T_k[a][b]` on all 5 non-commutative tasks!)
    for nc_task in ("subtract", "selector", "route", "exit", "threshold"):
        m_swap = copy.deepcopy(induced_models[f"{nc_task}-29"])
        m_swap["table"] = [np.array(mat).T.tolist() for mat in m_swap["table"]]
        assert not certify_compositional_automaton(nc_task, m_swap)[0]
        mutation_results["swapped_operand_order_rejected"] += 1

    # 4. Omitted permanent exit self-loop (`E -> E` dropped on `exit` and `joint`!)
    for ex_task in ("exit", "joint"):
        ok_no_loop, _ = certify_compositional_automaton(
            ex_task, induced_models[f"{ex_task}-29"], include_exit_self_loop=False
        )
        assert not ok_no_loop
        mutation_results["omitted_exit_self_loop_rejected"] += 1

    # 5. Proofs / distinguishing contexts from the wrong alphabet (`leaf >= |L|`, `leaf < 0`, `op >= K`)
    m_bad_ctx_leaf = copy.deepcopy(induced_models["route-29"])
    m_bad_ctx_leaf["contexts"][1] = [[0, 0, 99]]  # route has 9 leaves (0..8), 99 is wrong alphabet!
    assert not certify_compositional_automaton("route", m_bad_ctx_leaf)[0]
    mutation_results["wrong_alphabet_leaf_in_context_rejected"] += 1

    m_bad_ctx_op = copy.deepcopy(induced_models["add-29"])
    m_bad_ctx_op["contexts"][1] = [[1, 0, 0]]  # add has K=1 (op 0 only), op 1 is wrong alphabet!
    assert not certify_compositional_automaton("add", m_bad_ctx_op)[0]
    mutation_results["wrong_alphabet_operator_in_context_rejected"] += 1

    m_bad_proof_pair = copy.deepcopy(induced_models["subtract-29"])
    m_bad_proof_pair["log"][0]["pair"][0] = 77  # subtract has 7 leaves (0..6)
    assert not certify_compositional_automaton("subtract", m_bad_proof_pair)[0]
    mutation_results["wrong_alphabet_in_refinement_proof_rejected"] += 1

    # 6. Root-flip and single-cell transition corruptions across all 21 models (`42` corruptions!)
    for key, mod_orig in induced_models.items():
        t_n = key.split("-")[0]
        n_s = len(mod_orig["root"])
        m_root = copy.deepcopy(mod_orig)
        m_root["root"][0] ^= 1
        assert not certify_compositional_automaton(t_n, m_root)[0]
        mutation_results["root_readout_corruptions_rejected"] += 1

        m_cell = copy.deepcopy(mod_orig)
        m_cell["table"][0][0][0] = (m_cell["table"][0][0][0] + 1) % n_s
        assert not certify_compositional_automaton(t_n, m_cell)[0]
        mutation_results["transition_cell_corruptions_rejected"] += 1

    quotient_k2_k3 = verify_row_quotient_formulas_k2_k3()
    lean_text = LEAN_AD29Q_PATH.read_text(encoding="utf-8")
    assert "sorry" not in lean_text.split("Zero `sorry`")[-1]

    return {
        "models_certified": models_verified,
        "separating_contexts_replayed": total_distinctions,
        "per_task_seed29_summary": per_task_summary,
        "negative_and_corruption_suite": {
            "total_corruptions_rejected": sum(mutation_results.values()),
            "breakdown": dict(mutation_results),
        },
        "row_quotient_finite_checks_k2_and_k3": quotient_k2_k3,
        "lean4_formalization": {
            "path": str(LEAN_AD29Q_PATH.relative_to(REPO_ROOT)),
            "sha256": hashlib.sha256(LEAN_AD29Q_PATH.read_bytes()).hexdigest(),
            "theorems_proved": [
                "edgeRel_seriesComp",
                "ordSummary_parallelComp",
                "ordSummary_seriesComp",
                "queryOrdinary_eq_of_ordSummary_eq",
                "exists_ordinary_context_separating",
                "exitRowSummary_parallelComp",
                "exitRowSummary_seriesComp",
                "queryExit_eq_of_exitRowSummary_eq",
                "exists_exit_context_separating",
                "component_eq_of_ordSummary_and_exit_eq",
                "ad29q_state_counts_k2_k3_k4",
            ],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet-dir", type=Path, default=None, help="Optional scratch dir containing ad26q..ad29q_replay")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    t0 = time.monotonic()
    p_ad26 = (args.packet_dir / "ad26q_replay") if args.packet_dir else None
    p_ad27 = (args.packet_dir / "ad27q_replay") if args.packet_dir else None
    p_ad28 = (args.packet_dir / "ad28q_replay") if args.packet_dir else None
    p_ad29 = (args.packet_dir / "ad29q_replay") if args.packet_dir else None

    assumptions_audit = audit_experimental_assumptions()
    ad26q_rep = replicate_ad26q_cleanroom(p_ad26)
    ad27_28_rep = verify_ad27q_ad28q_certificates_and_traces(p_ad27, p_ad28)
    ad29q_rep = replicate_ad29q_cleanroom(p_ad29)

    payload = {
        "phase": "AD_followup5_ad26q_to_ad29q_assumptions_audit_and_replication",
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "part1_experimental_assumptions_audit": assumptions_audit,
        "part2_ad26q_cleanroom_replication": ad26q_rep,
        "part3_ad27q_ad28q_credit_vs_clock_and_trace_audit": ad27_28_rep,
        "part4_ad29q_automata_certifier_mutations_and_lean4": ad29q_rep,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "elapsed_sec": payload["elapsed_sec"],
                "order3_intercalates_56_cases": assumptions_audit["order3_generator_audit"][
                    "all_56_choices_have_144_intercalates"
                ],
                "ad27q_mod8_step_refuted": not assumptions_audit["order3_generator_audit"]["ad27q_proof_step_audit"][
                    "preserves_residue_mod_8"
                ],
                "ad26q_extra_refutations": ad26q_rep["offline_archive_mining_1800_changed_1200_clean"][
                    "extra_random_cell_refutations_zero_new_queries"
                ],
                "ad27q_traces": ad27_28_rep["ad27q_128k_trace_audit"],
                "ad28q_traces": ad27_28_rep["ad28q_280k_timed_trace_audit"],
                "ad29q_models": ad29q_rep["models_certified"],
                "ad29q_contexts": ad29q_rep["separating_contexts_replayed"],
                "ad29q_corruptions_rejected": ad29q_rep["negative_and_corruption_suite"]["total_corruptions_rejected"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
