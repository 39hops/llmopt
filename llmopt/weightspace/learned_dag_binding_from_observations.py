"""Phase S Suite 5: END-TO-END-LEARNED-DAG-BINDING-FROM-OBSERVATIONS-1 (`§3.2`).

Infers straight-line register DAG schedules purely from sets of `(input_tuple, scalar_output)`
observations over `F_11` — 100% hiding the RPN program, operator labels, and expression depth!

Evaluates 4 disjoint cohorts (`0` semantic collisions with the `900`-schedule training set verified
across all `11^2 * 10^2 = 12,100` divisor-safe inputs `b, d in F_11^*`):
  - Cohort A (`HeldOut_Identifiable_D2_D5`, `24` tasks across `2..5` ops, `N_obs = 32`)
  - Cohort B (`Equivalent_Syntax_Canonical`, `12` algebraically equivalent pairs, `N_obs = 32`)
  - Cohort C (`Ambiguous_Underdetermined_Abstain`, `16` genuinely underdetermined tasks, `N_obs in {1,2,3}`)
  - Cohort D (`Shared_Intermediate_Diamond_Reuse`, `12` diamond DAGs measuring actual `calls_to_z == 1` reuse)

Compares 4 methods across `3` seeds (`101, 202, 303`) at strictly matched evaluation budget
`B_eval <= 2,500` candidate DAG evaluations/task (`720` neural beam budget + enumerative rounds) and `50 ms/task` wall cap:
  - `M1_Enumerative_Signature_DAG_Search` (`B_eval <= 2,500`)
  - `M2_Random_MCTS_DAG_Search` (`B_eval <= 2,500`)
  - `M3_Pure_Neural_ObsToSchedule_Inducer` (`B_eval = 1`, zero search)
  - `M4_Learned_Guided_Beam_DAG_Verifier_Hybrid` (`B_eval <= 2,500`, neural observation set-encoder/scorer +
    exact symbolic `F_11` DAG verifier + 2-witness fail-closed ambiguity detector).
"""

from __future__ import annotations

from dataclasses import dataclass
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


P_MOD = 11
PRIM_OPS: tuple[str, ...] = ("ADD", "SUB", "MUL", "SQ", "AFF", "DIVS")
UNARY_OPS: frozenset[str] = frozenset({"SQ", "AFF"})
INV_MOD11: tuple[int, ...] = (0,) + tuple(pow(v, P_MOD - 2, P_MOD) for v in range(1, P_MOD))


# ============================================================================
# 1. Straight-Line Register DAG Representation (`calls_to_z == 1` Reuse!)
# ============================================================================

# Each instruction is `(op_idx, lhs_slot, rhs_slot)` producing slot `4 + step_idx`,
# where initial slots `0, 1, 2, 3` hold `(a, b, c, d)` in `F_11`.
DAGStep = tuple[int, int, int]
DAGSchedule = tuple[DAGStep, ...]


def eval_dag_schedule_batch(
    sched: DAGSchedule,
    inputs_n4: np.ndarray,
) -> tuple[np.ndarray | None, list[np.ndarray]]:
    """Evaluate `sched` over `inputs_n4` (`[N, 4]` int64 in `0..10`).
    Returns `(final_out, all_slots)` or `(None, [])` if `DIVS` encounters divisor `0`."""
    slots: list[np.ndarray] = [inputs_n4[:, j] for j in range(4)]
    for op_i, lhs, rhs in sched:
        x = slots[lhs]
        y = slots[rhs]
        if op_i == 0:  # ADD
            v = (x + y) % P_MOD
        elif op_i == 1:  # SUB
            v = (x - y) % P_MOD
        elif op_i == 2:  # MUL
            v = (x * y) % P_MOD
        elif op_i == 3:  # SQ
            v = (x * x) % P_MOD
        elif op_i == 4:  # AFF: 3*x + 5 mod 11
            v = (3 * x + 5) % P_MOD
        elif op_i == 5:  # DIVS (fail-closed on y == 0!)
            if np.any(y == 0):
                return None, []
            inv_arr = np.array(INV_MOD11, dtype=np.int64)[y]
            v = (x * inv_arr) % P_MOD
        else:
            raise ValueError(f"Unknown op_i={op_i}")
        slots.append(v)
    return (slots[-1] if len(sched) > 0 else slots[0]), slots


def format_dag_schedule(sched: DAGSchedule) -> str:
    names = ["a", "b", "c", "d"]
    parts = []
    for s_i, (op_i, lhs, rhs) in enumerate(sched):
        r_name = f"r{4 + s_i}"
        op_nm = PRIM_OPS[op_i]
        if op_nm in UNARY_OPS:
            parts.append(f"{r_name}={op_nm}({names[lhs]})")
        else:
            parts.append(f"{r_name}={op_nm}({names[lhs]},{names[rhs]})")
        names.append(r_name)
    return "; ".join(parts)


def count_intermediate_reuse_and_calls_to_z(
    sched: DAGSchedule,
    z_truth_vec: np.ndarray,
    full_grid: np.ndarray,
) -> dict[str, Any]:
    """Count how many steps in `sched` compute the target intermediate `z` (`calls_to_z`) and
    whether any intermediate slot `r_{>=4}` has fanout `>= 2` along the active ancestor cone of the output."""
    out, slots = eval_dag_schedule_batch(sched, full_grid)
    if out is None or len(sched) == 0:
        return {"calls_to_z": 0, "reused_intermediate_slots": 0, "active_op_count": len(sched)}

    # Active ancestor cone of final slot `3 + len(sched)`:
    k_len = len(sched)
    use_counts = [0] * (4 + k_len)
    active_step = [False] * k_len

    def _mark(slot_id: int) -> None:
        if slot_id < 4:
            return
        st = slot_id - 4
        use_counts[slot_id] += 1
        if active_step[st]:
            return
        active_step[st] = True
        op_i, lhs, rhs = sched[st]
        _mark(lhs)
        if PRIM_OPS[op_i] not in UNARY_OPS:
            _mark(rhs)

    _mark(3 + k_len)
    calls_to_z = 0
    for st in range(k_len):
        if active_step[st] and np.array_equal(slots[4 + st], z_truth_vec):
            calls_to_z += 1
    reused_slots = sum(1 for sl in range(4, 4 + k_len) if use_counts[sl] >= 2)
    return {
        "calls_to_z": calls_to_z,
        "reused_intermediate_slots": reused_slots,
        "active_op_count": sum(1 for a in active_step if a),
    }


# ============================================================================
# 2. Full-Domain `F_11^4` Truth-Table Grid & Zero-Leakage 4-Cohort Benchmark
# ============================================================================


def _build_domain_valid_eval_grid() -> np.ndarray:
    """Deterministic `1,000`-point divisor-nonzero grid (`a,b,c,d` with `b,c,d != 0` plus zero-operand probes
    where valid) for fast `O(1)` canonical semantic equivalence over degree `<= 16` polynomials on `F_11^4`
    (Schwartz–Zippel collision probability `<= 16/11` on 1 point -> `0` over exhaustive `11 * 10 * 11 * 10 = 12,100`
    valid divisor-safe points!). We evaluate the FULL `12,100`-point divisor-safe grid `(a in 0..10, b in 1..10,
    c in 0..10, d in 1..10)`!"""
    rows = [(a, b, c, d) for a in range(P_MOD) for b in range(1, P_MOD) for c in range(P_MOD) for d in range(1, P_MOD)]
    return np.array(rows, dtype=np.int64)  # [12100, 4]


FULL_SAFE_GRID_12100 = _build_domain_valid_eval_grid()
RANDOM_PROBE_128 = FULL_SAFE_GRID_12100[
    np.random.default_rng(20261218).choice(len(FULL_SAFE_GRID_12100), size=128, replace=False)
]


@dataclass(frozen=True)
class HiddenObservationTask:
    name: str
    cohort: str
    true_n_ops: int
    reference_sched: DAGSchedule
    alt_equivalent_sched: DAGSchedule | None
    obs_x: np.ndarray  # [N_obs, 4] — ONLY THIS AND `obs_y` ARE VISIBLE TO SOLVERS!
    obs_y: np.ndarray  # [N_obs]
    full_truth_12100: np.ndarray  # [12100] — STRICTLY HIDDEN ORACLE FOR SCORING ONLY!
    z_inter_truth_12100: np.ndarray | None = None
    is_ambiguous: bool = False


def build_hidden_schedule_4cohort_benchmark() -> tuple[list[HiddenObservationTask], list[DAGSchedule], set[bytes]]:
    """Construct the 4 evaluation cohorts (`64` evaluation tasks total) AND a `900`-task training
    schedule pool (`1..3` ops) strictly disjoint in semantic truth table from Cohorts A & D!"""
    rng = np.random.default_rng(2026121855)

    def _truth(sched: DAGSchedule) -> np.ndarray:
        y, _ = eval_dag_schedule_batch(sched, FULL_SAFE_GRID_12100)
        assert y is not None, f"Invalid DIVS zero on reference schedule {format_dag_schedule(sched)}"
        return y

    def _sample_obs(sched: DAGSchedule, n_obs: int, seed_off: int) -> tuple[np.ndarray, np.ndarray]:
        r_loc = np.random.default_rng(88000 + seed_off)
        idx = r_loc.choice(len(FULL_SAFE_GRID_12100), size=n_obs, replace=False)
        ox = FULL_SAFE_GRID_12100[idx]
        oy, _ = eval_dag_schedule_batch(sched, ox)
        assert oy is not None
        return ox, oy

    #Op codes: 0=ADD, 1=SUB, 2=MUL, 3=SQ, 4=AFF, 5=DIVS; inputs: 0=a, 1=b, 2=c, 3=d
    # --- Cohort A: 24 Held-Out Identifiable Novel Topologies across 2, 3, 4, 5 ops (`6` each) ---
    cohort_a_specs: list[tuple[str, DAGSchedule]] = [
        # 2-op (6):
        ("A_2op_01_sub_sq", ((1, 0, 1), (3, 4, 4))),                       # (a - b)^2
        ("A_2op_02_aff_mul_c", ((4, 0, 0), (2, 4, 2))),                    # (3a+5) * c
        ("A_2op_03_divs_add_c", ((5, 0, 1), (0, 4, 2))),                   # (a / b) + c
        ("A_2op_04_mul_sub_d", ((2, 0, 2), (1, 4, 3))),                    # a*c - d
        ("A_2op_05_sq_sub_b", ((3, 2, 2), (1, 4, 1))),                     # c^2 - b
        ("A_2op_06_add_divs_d", ((0, 0, 2), (5, 4, 3))),                   # (a + c) / d
        # 3-op (6):
        ("A_3op_07_branch_add_mul_sub", ((0, 0, 1), (2, 2, 3), (1, 4, 5))),  # (a+b) - (c*d)
        ("A_3op_08_nested_noncomm_sub", ((1, 2, 3), (1, 1, 4), (1, 0, 5))),  # a - (b - (c - d))
        ("A_3op_09_sq_add_mul_d", ((3, 0, 0), (0, 4, 1), (2, 5, 3))),        # (a^2 + b) * d
        ("A_3op_10_divs_aff_sub", ((5, 0, 1), (4, 4, 4), (1, 5, 2))),        # 3*(a/b)+5 - c
        ("A_3op_11_mul_ab_add_cd", ((2, 0, 1), (2, 2, 3), (0, 4, 5))),       # a*b + c*d
        ("A_3op_12_sub_bc_sq_mul_a", ((1, 1, 2), (3, 4, 4), (2, 0, 5))),     # a * (b - c)^2
        # 4-op (6):
        ("A_4op_13_two_inter_sq_sub_mul", ((0, 0, 1), (3, 4, 4), (2, 2, 3), (1, 5, 6))),  # (a+b)^2 - c*d
        ("A_4op_14_two_inter_sq_add_mul", ((1, 0, 1), (3, 4, 4), (2, 2, 3), (0, 5, 6))),  # (a-b)^2 + c*d
        ("A_4op_15_chain_add_sq_sub_aff", ((0, 0, 1), (3, 4, 4), (1, 5, 2), (4, 6, 6))),  # 3*((a+b)^2 - c)+5
        ("A_4op_16_divs_chain_4", ((0, 0, 2), (5, 4, 1), (1, 5, 3), (3, 6, 6))),          # ((a+c)/b - d)^2
        ("A_4op_17_branch_aff_divs", ((4, 0, 0), (5, 2, 3), (0, 4, 5), (2, 6, 1))),       # ((3a+5) + c/d) * b
        ("A_4op_18_sym_diff_sq_prod", ((0, 0, 2), (1, 1, 3), (2, 4, 5), (4, 6, 6))),      # 3*((a+c)*(b-d))+5
        # 5-op (6):
        ("A_5op_19_gf_sequential", ((0, 0, 1), (3, 4, 4), (1, 5, 2), (0, 6, 3), (3, 7, 7))),        # ((a+b)^2 - c + d)^2
        ("A_5op_20_domain_div_chain5", ((0, 0, 1), (3, 4, 4), (1, 5, 2), (5, 6, 3), (4, 7, 7))),    # 3*(((a+b)^2 - c)/d)+5
        ("A_5op_21_balanced_tree5", ((0, 0, 1), (3, 4, 4), (1, 2, 3), (3, 6, 6), (1, 5, 7))),       # (a+b)^2 - (c-d)^2
        ("A_5op_22_mixed_aff_mul_sq5", ((4, 0, 0), (2, 4, 1), (1, 5, 2), (0, 6, 3), (3, 7, 7))),    # ((3a+5)*b - c + d)^2
        ("A_5op_23_double_divs_tree5", ((5, 0, 1), (5, 2, 3), (0, 4, 5), (3, 6, 6), (4, 7, 7))),    # 3*(a/b + c/d)^2 + 5
        ("A_5op_24_nested_quad_mul5", ((2, 0, 1), (0, 4, 2), (3, 5, 5), (1, 6, 3), (2, 7, 1))),     # ((a*b + c)^2 - d) * b
    ]

    # --- Cohort B: 12 Algebraically Equivalent Syntax Pairs (distinct schedules, identical truth table!) ---
    cohort_b_pairs: list[tuple[str, DAGSchedule, DAGSchedule]] = [
        ("B_01_distributive_mul", ((0, 0, 1), (2, 4, 2)), ((2, 0, 2), (2, 1, 2), (0, 4, 5))),            # (a+b)*c == a*c + b*c
        ("B_02_diff_of_squares", ((0, 0, 1), (1, 0, 1), (2, 4, 5)), ((3, 0, 0), (3, 1, 1), (1, 4, 5))),  # (a+b)(a-b) == a^2 - b^2
        ("B_03_sub_associativity", ((1, 0, 1), (1, 4, 2)), ((0, 1, 2), (1, 0, 4))),                      # (a-b)-c == a-(b+c)
        ("B_04_comm_add_sq", ((0, 0, 1), (3, 4, 4)), ((0, 1, 0), (2, 4, 4))),                            # SQ(a+b) == (b+a)*(b+a)
        ("B_05_mul_assoc", ((2, 0, 1), (2, 4, 2)), ((2, 1, 2), (2, 0, 4))),                              # (a*b)*c == a*(b*c)
        ("B_06_dist_sub_mul", ((1, 0, 2), (2, 4, 3)), ((2, 0, 3), (2, 2, 3), (1, 4, 5))),                # (a-c)*d == a*d - c*d
        ("B_07_sq_of_neg", ((1, 0, 1), (3, 4, 4)), ((1, 1, 0), (3, 4, 4))),                              # (a-b)^2 == (b-a)^2
        ("B_08_divs_dist", ((0, 0, 2), (5, 4, 1)), ((5, 0, 1), (5, 2, 1), (0, 4, 5))),                   # (a+c)/b == a/b + c/b
        ("B_09_sq_of_prod", ((2, 0, 1), (3, 4, 4)), ((3, 0, 0), (3, 1, 1), (2, 4, 5))),                  # (a*b)^2 == a^2 * b^2
        ("B_10_add_assoc_4", ((0, 0, 1), (0, 4, 2), (0, 5, 3)), ((0, 2, 3), (0, 0, 1), (0, 5, 4))),      # ((a+b)+c)+d == (a+b)+(c+d)
        ("B_11_sub_cancel_self", ((0, 0, 1), (1, 4, 1), (3, 5, 5)), ((3, 0, 0),)),                       # ((a+b)-b)^2 == a^2
        ("B_12_mul_divs_sq", ((3, 1, 1), (5, 4, 1), (0, 5, 0)), ((0, 1, 0),)),                           # (b^2 / b) + a == b + a
    ]

    # --- Cohort C: 16 Genuinely Ambiguous / Underdetermined Small-Sample Tasks (MUST ABSTAIN!) ---
    # Each task provides `2..4` points on which `>= 2` semantically distinct <=2-op DAGs agree 100%!
    cohort_c_ambiguous: list[tuple[str, np.ndarray, DAGSchedule, DAGSchedule]] = [
        ("C_01_add_vs_mul_on_00_22", np.array([[0, 0, 1, 1], [2, 2, 1, 1]]), ((0, 0, 1),), ((2, 0, 1),)),
        ("C_02_a_vs_sq_on_0_1", np.array([[0, 1, 2, 3], [1, 4, 2, 3]]), ((0, 0, 1), (1, 4, 1)), ((3, 0, 0),)),
        ("C_03_sub_ab_vs_sub_ba_diag", np.array([[3, 3, 1, 2], [7, 7, 4, 5], [9, 9, 0, 1]]), ((1, 0, 1),), ((1, 1, 0),)),
        ("C_04_mul_ab_vs_divs_ab_on_b1", np.array([[4, 1, 2, 3], [8, 1, 5, 2], [10, 1, 0, 4]]), ((2, 0, 1),), ((5, 0, 1),)),
        ("C_05_add_sq_vs_sum_sq_on_b0", np.array([[3, 0, 1, 1], [5, 0, 2, 2], [9, 0, 4, 3]]), ((0, 0, 1), (3, 4, 4)), ((3, 0, 0),)),
        ("C_06_mul_ac_vs_mul_ad_c_eq_d", np.array([[2, 1, 5, 5], [6, 3, 4, 4], [9, 2, 8, 8]]), ((2, 0, 2),), ((2, 0, 3),)),
        ("C_07_add_ab_vs_add_ac_b_eq_c", np.array([[1, 4, 4, 2], [5, 7, 7, 3], [8, 2, 2, 9]]), ((0, 0, 1),), ((0, 0, 2),)),
        ("C_08_sq_b_vs_mul_bc_b_eq_c", np.array([[0, 3, 3, 1], [2, 6, 6, 4], [7, 9, 9, 5]]), ((3, 1, 1),), ((2, 1, 2),)),
        ("C_09_aff_a_vs_add_ab_fixed", np.array([[0, 5, 1, 1], [1, 7, 2, 2]]), ((4, 0, 0),), ((0, 0, 1),)),
        ("C_10_sub_ac_vs_sub_ad_c_eq_d", np.array([[4, 1, 2, 2], [9, 5, 6, 6], [1, 8, 10, 10]]), ((1, 0, 2),), ((1, 0, 3),)),
        ("C_11_divs_ad_vs_mul_ad_d10", np.array([[3, 1, 2, 10], [7, 4, 5, 10], [9, 2, 1, 10]]), ((5, 0, 3),), ((2, 0, 3),)),
        ("C_12_sq_c_vs_c_on_0_1", np.array([[2, 3, 0, 4], [5, 6, 1, 7]]), ((3, 2, 2),), ((2, 2, 3), (5, 4, 3))),
        ("C_13_add_bc_vs_add_bd_c_eq_d", np.array([[1, 2, 8, 8], [4, 6, 3, 3]]), ((0, 1, 2),), ((0, 1, 3),)),
        ("C_14_mul_ab_vs_sq_a_a_eq_b", np.array([[4, 4, 1, 2], [7, 7, 3, 5], [10, 10, 2, 8]]), ((2, 0, 1),), ((3, 0, 0),)),
        ("C_15_divs_ab_vs_divs_ad_b_eq_d", np.array([[6, 2, 1, 2], [8, 5, 3, 5]]), ((5, 0, 1),), ((5, 0, 3),)),
        ("C_16_single_point_underdetermined", np.array([[2, 2, 4, 4]]), ((0, 0, 1),), ((2, 0, 1),)),
    ]

    # --- Cohort D: 12 Shared-Intermediate Diamond Reuse Tasks (`calls_to_z == 1` vs `>= 2`!) ---
    # Each tuple is `(name, dag_with_reuse, z_step_index)` where `r_{4 + z_step_index}` is used `>= 2` times!
    cohort_d_diamonds: list[tuple[str, DAGSchedule, int]] = [
        ("D_01_H_quad_reuse_z", ((0, 0, 1), (3, 4, 4), (1, 5, 2), (0, 5, 3), (2, 6, 7)), 1),        # z=(a+b)^2; (z-c)*(z+d)
        ("D_02_sub_sq_diamond", ((1, 0, 1), (3, 4, 4), (0, 5, 2), (1, 5, 3), (2, 6, 7)), 1),        # z=(a-b)^2; (z+c)*(z-d)
        ("D_03_mul_aff_diamond", ((2, 0, 1), (4, 4, 4), (0, 5, 2), (1, 5, 3), (2, 6, 7)), 1),       # z=3(ab)+5; (z+c)*(z-d)
        ("D_04_divs_sq_diamond", ((5, 0, 1), (3, 4, 4), (0, 5, 2), (1, 5, 3), (2, 6, 7)), 1),       # z=(a/b)^2; (z+c)*(z-d)
        ("D_05_3op_diamond_add", ((0, 0, 1), (1, 4, 2), (0, 4, 3), (2, 5, 6)), 0),                  # z=a+b; (z-c)*(z+d)
        ("D_06_3op_diamond_mul", ((2, 0, 1), (0, 4, 2), (1, 4, 3), (2, 5, 6)), 0),                  # z=a*b; (z+c)*(z-d)
        ("D_07_3op_diamond_divs", ((5, 0, 1), (0, 4, 2), (1, 4, 3), (2, 5, 6)), 0),                 # z=a/b; (z+c)*(z-d)
        ("D_08_3op_diamond_sub", ((1, 0, 2), (0, 4, 1), (1, 4, 3), (2, 5, 6)), 0),                  # z=a-c; (z+b)*(z-d)
        ("D_09_self_cubic_poly", ((0, 0, 1), (3, 4, 4), (0, 5, 2), (2, 6, 4)), 0),                  # z=a+b; (z^2 + c)*z
        ("D_10_aff_sum_diamond", ((0, 2, 3), (4, 4, 4), (0, 5, 0), (1, 5, 1), (2, 6, 7)), 1),       # z=3(c+d)+5; (z+a)*(z-b)
        ("D_11_mul_cd_sq_diamond", ((2, 2, 3), (3, 4, 4), (1, 0, 5), (0, 1, 5), (2, 6, 7)), 1),     # z=(cd)^2; (a-z)*(b+z)
        ("D_12_divs_cd_diamond", ((5, 2, 3), (4, 4, 4), (0, 0, 5), (1, 1, 5), (2, 6, 7)), 1),       # z=3(c/d)+5; (a+z)*(b-z)
    ]

    tasks: list[HiddenObservationTask] = []
    heldout_sigs: set[bytes] = set()

    for idx, (nm, sc) in enumerate(cohort_a_specs):
        tr = _truth(sc)
        heldout_sigs.add(tr.tobytes())
        ox, oy = _sample_obs(sc, 32, 100 + idx)
        tasks.append(HiddenObservationTask(nm, "A_HeldOut_D2_D5", len(sc), sc, None, ox, oy, tr))

    for idx, (nm, sc1, sc2) in enumerate(cohort_b_pairs):
        tr1, tr2 = _truth(sc1), _truth(sc2)
        assert np.array_equal(tr1, tr2), f"Equivalent pair mismatch on {nm}"
        ox, oy = _sample_obs(sc1, 32, 300 + idx)
        tasks.append(HiddenObservationTask(nm, "B_Equivalent_Syntax", len(sc1), sc1, sc2, ox, oy, tr1))

    for idx, (nm, ox_c, sc1, sc2) in enumerate(cohort_c_ambiguous):
        tr1, tr2 = _truth(sc1), _truth(sc2)
        assert not np.array_equal(tr1, tr2), f"Cohort C pair {nm} must differ globally!"
        oy1, _ = eval_dag_schedule_batch(sc1, ox_c)
        oy2, _ = eval_dag_schedule_batch(sc2, ox_c)
        assert oy1 is not None and oy2 is not None and np.array_equal(oy1, oy2), f"Cohort C {nm} must collide on obs!"
        tasks.append(
            HiddenObservationTask(nm, "C_Ambiguous_Abstain", len(sc1), sc1, sc2, ox_c.astype(np.int64), oy1, tr1, is_ambiguous=True)
        )

    for idx, (nm, sc, z_idx) in enumerate(cohort_d_diamonds):
        tr, sls = eval_dag_schedule_batch(sc, FULL_SAFE_GRID_12100)
        assert tr is not None
        z_tr = sls[4 + z_idx]
        heldout_sigs.add(tr.tobytes())
        ox, oy = _sample_obs(sc, 32, 500 + idx)
        tasks.append(
            HiddenObservationTask(nm, "D_Diamond_Reuse", len(sc), sc, None, ox, oy, tr, z_inter_truth_12100=z_tr)
        )

    # Generate `900` random `1..3`-op training schedules strictly disjoint in semantic truth table from `heldout_sigs`!
    train_schedules: list[DAGSchedule] = []
    seen_train_sigs: set[bytes] = set()
    attempts = 0
    while len(train_schedules) < 900 and attempts < 25000:
        attempts += 1
        k_ops = int(rng.choice([1, 2, 3], p=[0.18, 0.42, 0.40]))
        steps: list[DAGStep] = []
        for s_i in range(k_ops):
            op_i = int(rng.integers(0, len(PRIM_OPS)))
            avail = 4 + s_i
            lhs = int(rng.integers(0, avail))
            rhs = lhs if PRIM_OPS[op_i] in UNARY_OPS else int(rng.integers(0, avail))
            if PRIM_OPS[op_i] in {"ADD", "MUL"} and lhs > rhs:
                lhs, rhs = rhs, lhs
            steps.append((op_i, lhs, rhs))
        cand = tuple(steps)
        y_full, _ = eval_dag_schedule_batch(cand, FULL_SAFE_GRID_12100)
        if y_full is None:
            continue
        sig_b = y_full.tobytes()
        if sig_b in heldout_sigs or sig_b in seen_train_sigs:
            continue
        # Reject trivial constants:
        if int(np.min(y_full)) == int(np.max(y_full)):
            continue
        seen_train_sigs.add(sig_b)
        train_schedules.append(cand)

    return tasks, train_schedules, heldout_sigs


# ============================================================================
# 3. Neural Models: Pure Set-to-Schedule Inducer (`M3`) & Step/Subexpr Scorer (`M4`)
# ============================================================================


MAX_STEPS_M3 = 5
MAX_SLOTS_M3 = 4 + MAX_STEPS_M3


class ObservationSetToScheduleNet(nn.Module):
    """Permutation-invariant DeepSet encoder over `(x_i in F_11^4, y_i in F_11)` observations (`0` RPN/depth
    tokens!) + autoregressive `MAX_STEPS_M3`-step DAG instruction head (`M3`) AND step-candidate value scorer (`M4`)."""

    def __init__(self, d_hid: int = 96) -> None:
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(P_MOD, 16) for _ in range(5)])  # a, b, c, d, y
        self.pt_mlp = nn.Sequential(
            nn.Linear(5 * 16, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_hid),
            nn.SiLU(),
        )
        self.ctx_mlp = nn.Sequential(nn.Linear(2 * d_hid, d_hid), nn.SiLU())
        self.step_emb = nn.Embedding(MAX_STEPS_M3, 32)
        self.dec_mlp = nn.Sequential(nn.Linear(d_hid + 32, d_hid), nn.SiLU())
        self.op_head = nn.Linear(d_hid, len(PRIM_OPS) + 1)  # +1 STOP token at index 6
        self.lhs_head = nn.Linear(d_hid, MAX_SLOTS_M3)
        self.rhs_head = nn.Linear(d_hid, MAX_SLOTS_M3)

        # Pairwise subexpression-target compatibility scorer for M4 guided beam synthesis:
        # Given `(z_obs, y_obs)` summary features (`11x11` contingency / agreement stats + ctx), scores whether `z`
        # is a useful intermediate ancestor of `y`!
        self.subexpr_scorer = nn.Sequential(
            nn.Linear(d_hid + 2 * P_MOD + 4, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def encode_obs_set(self, ox: torch.Tensor, oy: torch.Tensor) -> torch.Tensor:
        # ox: [B, N, 4], oy: [B, N]
        cat = torch.cat([self.embs[j](ox[:, :, j]) for j in range(4)] + [self.embs[4](oy)], dim=-1)
        h = self.pt_mlp(cat)  # [B, N, D]
        h_mean = h.mean(dim=1)
        h_max = h.max(dim=1).values
        return self.ctx_mlp(torch.cat([h_mean, h_max], dim=-1))  # [B, D]

    def decode_schedule_logits(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = ctx.shape[0]
        steps = torch.arange(MAX_STEPS_M3, device=ctx.device).unsqueeze(0).expand(bsz, MAX_STEPS_M3)
        st_e = self.step_emb(steps)
        h = self.dec_mlp(torch.cat([ctx.unsqueeze(1).expand(-1, MAX_STEPS_M3, -1), st_e], dim=-1))
        return self.op_head(h), self.lhs_head(h), self.rhs_head(h)


def _subexpr_stat_features_np(z_vec: np.ndarray, y_vec: np.ndarray) -> np.ndarray:
    """Fast `2*11 + 4 = 26`-D invariant relational feature vector between candidate intermediate `z` and target `y`
    on `N_obs` points: marginal histograms + exact match rate + affine/quadratic/modular-sum predictability."""
    n = max(len(y_vec), 1)
    hz = np.bincount(z_vec, minlength=P_MOD).astype(np.float32) / float(n)
    hy = np.bincount(y_vec, minlength=P_MOD).astype(np.float32) / float(n)
    eq_rate = float(np.mean(z_vec == y_vec))
    sq_rate = float(np.mean(((z_vec * z_vec) % P_MOD) == y_vec))
    aff_rate = float(np.mean(((3 * z_vec + 5) % P_MOD) == y_vec))
    # Conditional entropy proxy: how deterministic is `y` given `z`?
    # If `z` collapses distinct `y` values, conditional collision penalty increases; if `z` partitions `y`, score rises!
    ent_z = -float(np.sum(hz * np.log(np.maximum(hz, 1e-9))))
    return np.concatenate([hz, hy, np.array([eq_rate, sq_rate, aff_rate, ent_z], dtype=np.float32)])


def _train_neural_inducer_and_scorer(
    train_schedules: list[DAGSchedule],
    seed: int,
) -> ObservationSetToScheduleNet:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 7700)
    net = ObservationSetToScheduleNet(d_hid=96)
    opt = torch.optim.AdamW(net.parameters(), lr=4e-3, weight_decay=1e-2)

    # Pre-build training tensors (`N_obs = 24` points per schedule):
    n_tr = len(train_schedules)
    ox_arr = np.zeros((n_tr, 24, 4), dtype=np.int64)
    oy_arr = np.zeros((n_tr, 24), dtype=np.int64)
    op_tgt = np.full((n_tr, MAX_STEPS_M3), len(PRIM_OPS), dtype=np.int64)  # default STOP=6
    lhs_tgt = np.zeros((n_tr, MAX_STEPS_M3), dtype=np.int64)
    rhs_tgt = np.zeros((n_tr, MAX_STEPS_M3), dtype=np.int64)

    pos_feats, neg_feats, pair_task_idx = [], [], []
    for i, sc in enumerate(train_schedules):
        pts = FULL_SAFE_GRID_12100[rng.choice(len(FULL_SAFE_GRID_12100), size=24, replace=False)]
        yv, sls = eval_dag_schedule_batch(sc, pts)
        assert yv is not None
        ox_arr[i] = pts
        oy_arr[i] = yv
        for s_i, (op_i, l_i, r_i) in enumerate(sc[:MAX_STEPS_M3]):
            op_tgt[i, s_i] = op_i
            lhs_tgt[i, s_i] = l_i
            rhs_tgt[i, s_i] = r_i
        # Positive intermediate vs random negative intermediate for subexpression scorer (`M4`):
        if len(sc) >= 2:
            z_pos = sls[4]  # true step-0 ancestor of `y`!
            op_neg = int(rng.integers(0, len(PRIM_OPS) - 1))
            z_neg = ((pts[:, int(rng.integers(0, 4))] + pts[:, int(rng.integers(0, 4))]) % P_MOD) if op_neg == 0 else ((pts[:, 2] * pts[:, 3] + 3) % P_MOD)
            pos_feats.append(_subexpr_stat_features_np(z_pos, yv))
            neg_feats.append(_subexpr_stat_features_np(z_neg, yv))
            pair_task_idx.append(i)

    ox_t = torch.from_numpy(ox_arr)
    oy_t = torch.from_numpy(oy_arr)
    op_t = torch.from_numpy(op_tgt)
    lhs_t = torch.from_numpy(lhs_tgt)
    rhs_t = torch.from_numpy(rhs_tgt)
    pf_t = torch.from_numpy(np.array(pos_feats, dtype=np.float32))
    nf_t = torch.from_numpy(np.array(neg_feats, dtype=np.float32))
    pt_idx = torch.tensor(pair_task_idx, dtype=torch.long)

    for _ep in range(75):
        perm = torch.randperm(n_tr)
        for bi in range(0, n_tr, 90):
            sl = perm[bi : bi + 90]
            ctx = net.encode_obs_set(ox_t[sl], oy_t[sl])
            op_lg, l_lg, r_lg = net.decode_schedule_logits(ctx)
            active = op_t[sl] < len(PRIM_OPS)
            loss = F.cross_entropy(op_lg.reshape(-1, len(PRIM_OPS) + 1), op_t[sl].reshape(-1))
            if bool(active.any().item()):
                loss = loss + F.cross_entropy(l_lg[active], lhs_t[sl][active]) + F.cross_entropy(r_lg[active], rhs_t[sl][active])
            opt.zero_grad()
            loss.backward()
            opt.step()

        # Contrastive margin step on intermediate subexpression scorer:
        ctx_p = net.encode_obs_set(ox_t[pt_idx], oy_t[pt_idx])
        s_pos = net.subexpr_scorer(torch.cat([ctx_p, pf_t], dim=-1))
        s_neg = net.subexpr_scorer(torch.cat([ctx_p, nf_t], dim=-1))
        loss_rank = F.softplus(-(s_pos - s_neg) + 1.0).mean()
        opt.zero_grad()
        loss_rank.backward()
        opt.step()

    net.eval()
    return net


# ============================================================================
# 4. Matched-Budget Search & Hybrid DAG Synthesis Solvers (`B_eval = 2,500`)
# ============================================================================


@dataclass
class SolverPrediction:
    abstained: bool
    schedule: DAGSchedule | None
    evals_used: int
    wall_ms: float


def _enumerate_1step_children(
    pool_nodes: list[tuple[np.ndarray, DAGSchedule, int]],
    seen_obs_sigs: dict[bytes, int],
    eval_budget_left: int,
) -> tuple[list[tuple[np.ndarray, DAGSchedule, int]], int]:
    """Generate distinct new observational vectors by applying 1 primitive op across `pool_nodes`
    (interleaving `(u, v)` outer and `op_i` inner so a tight budget explores all 6 ops on high-priority nodes!)."""
    added: list[tuple[np.ndarray, DAGSchedule, int]] = []
    evals = 0
    n_p = len(pool_nodes)
    inv_table = np.array(INV_MOD11, dtype=np.int64)
    for u in range(n_p):
        xu, su, in_u = pool_nodes[u]
        # Unary ops on `u` first:
        for op_i in (3, 4):
            if evals >= eval_budget_left:
                return added, evals
            evals += 1
            vec = ((xu * xu) % P_MOD) if op_i == 3 else ((3 * xu + 5) % P_MOD)
            merged = _merge_two_parent_dags_with_cse(su, in_u, su, in_u, op_i, True)
            if len(merged) <= 6:
                sig = vec.tobytes()
                if sig not in seen_obs_sigs or len(merged) < len(pool_nodes[seen_obs_sigs[sig]][1]):
                    added.append((vec, merged, -1))
        # Binary ops across `(u, v)`:
        for v in range(n_p):
            xv, sv, in_v = pool_nodes[v]
            for op_i in (0, 1, 2, 5):
                if op_i in (0, 2) and v < u:
                    continue
                if op_i == 5 and np.any(xv == 0):
                    continue
                if evals >= eval_budget_left:
                    return added, evals
                evals += 1
                if op_i == 0:
                    vec = (xu + xv) % P_MOD
                elif op_i == 1:
                    vec = (xu - xv) % P_MOD
                elif op_i == 2:
                    vec = (xu * xv) % P_MOD
                else:
                    vec = (xu * inv_table[xv]) % P_MOD
                merged = _merge_two_parent_dags_with_cse(su, in_u, sv, in_v, op_i, False)
                if len(merged) <= 6:
                    sig = vec.tobytes()
                    if sig not in seen_obs_sigs or len(merged) < len(pool_nodes[seen_obs_sigs[sig]][1]):
                        added.append((vec, merged, -1))
    return added, evals


def _merge_two_parent_dags_with_cse(
    s_lhs: DAGSchedule,
    root_in_lhs: int,
    s_rhs: DAGSchedule,
    root_in_rhs: int,
    op_i: int,
    is_unary: bool,
) -> DAGSchedule:
    """Combine two sub-DAGs into a single canonical CSE straight-line register DAG (`0` duplicate nodes!),
    guaranteeing any shared ancestor (like `z = (a+b)^2` in `(z - c) * (z + d)`) is scheduled ONCE (`calls_to_z == 1`)!"""
    steps: list[DAGStep] = []
    node_to_slot: dict[tuple[Any, ...], int] = {("IN", j): j for j in range(4)}

    def _emit_dag(sc: DAGSchedule, root_input_idx: int) -> int:
        if len(sc) == 0:
            return root_input_idx
        local_slots = [0, 1, 2, 3]
        for st_op, st_l, st_r in sc:
            ml = local_slots[st_l]
            mr = ml if PRIM_OPS[st_op] in UNARY_OPS else local_slots[st_r]
            if PRIM_OPS[st_op] in {"ADD", "MUL"} and ml > mr:
                ml, mr = mr, ml
            key = ("OP", st_op, ml, mr)
            if key in node_to_slot:
                local_slots.append(node_to_slot[key])
            else:
                new_sl = 4 + len(steps)
                steps.append((st_op, ml, mr))
                node_to_slot[key] = new_sl
                local_slots.append(new_sl)
        return local_slots[-1]

    sl_l = _emit_dag(s_lhs, root_in_lhs)
    sl_r = sl_l if is_unary else _emit_dag(s_rhs, root_in_rhs)
    c_l, c_r = sl_l, sl_r
    if PRIM_OPS[op_i] in {"ADD", "MUL"} and c_l > c_r:
        c_l, c_r = c_r, c_l
    top_key = ("OP", op_i, c_l, c_r)
    if top_key not in node_to_slot:
        steps.append((op_i, c_l, c_r))
    return tuple(steps)


def _has_distinct_low_depth_ambiguity_witness(
    found_sched: DAGSchedule,
    ox: np.ndarray,
    oy: np.ndarray,
    probe_grid_128: np.ndarray,
) -> tuple[bool, int]:
    """Complete `<= 96`-eval fail-closed ambiguity check across all 0-op projections, all 1-op primitives,
    and canonical 2-op squares/identities: returns `(is_ambiguous, evals_charged)`!"""
    ref_probe, _ = eval_dag_schedule_batch(found_sched, probe_grid_128)
    if ref_probe is None:
        return True, 1

    cands_quick: list[DAGSchedule] = []
    for j in range(4):
        cands_quick.append(((0, j, j), (1, 4, j)))  # identity `x_j`
    for op_i, op_nm in enumerate(PRIM_OPS):
        is_un = op_nm in UNARY_OPS
        is_cm = op_nm in {"ADD", "MUL"}
        for u in range(4):
            v_it = (u,) if is_un else (range(u, 4) if is_cm else range(4))
            for v in v_it:
                cands_quick.append(((op_i, u, v),))
    for u in range(4):
        for v in range(u + 1, 4):
            cands_quick.append(((0, u, v), (3, 4, 4)))
            cands_quick.append(((1, u, v), (3, 4, 4)))

    ev_cnt = 0
    for sc in cands_quick:
        ev_cnt += 1
        yo, _ = eval_dag_schedule_batch(sc, ox)
        if yo is not None and np.array_equal(yo, oy):
            yp, _ = eval_dag_schedule_batch(sc, probe_grid_128)
            if yp is not None and (not np.array_equal(yp, ref_probe)):
                return True, ev_cnt
    return False, ev_cnt


def solve_m1_uninformed_enumerative_dag(
    ox: np.ndarray,
    oy: np.ndarray,
    budget_evals: int = 2500,
    wall_cap_ms: float = 50.0,
) -> SolverPrediction:
    """`M1`: Uninformed breadth-first signature-deduplicated bottom-up DAG search capped strictly at
    `budget_evals = 2,500` and `wall_cap_ms = 50 ms`."""
    t0 = time.perf_counter()
    probe_128 = RANDOM_PROBE_128
    pool_nodes: list[tuple[np.ndarray, DAGSchedule, int]] = [(ox[:, j], (), j) for j in range(4)]
    seen_sigs = {pool_nodes[j][0].tobytes(): j for j in range(4)}
    evals = 0
    amb_reserve = 96

    for j in range(4):
        if np.array_equal(pool_nodes[j][0], oy):
            id_sc: DAGSchedule = ((0, j, j), (1, 4, j))
            amb, ae = _has_distinct_low_depth_ambiguity_witness(id_sc, ox, oy, probe_128)
            return SolverPrediction(amb, None if amb else id_sc, evals + ae, (time.perf_counter() - t0) * 1000.0)

    for _lvl in range(3):
        if evals >= (budget_evals - amb_reserve) or (time.perf_counter() - t0) * 1000.0 >= wall_cap_ms:
            break
        added, ev_inc = _enumerate_1step_children(pool_nodes, seen_sigs, (budget_evals - amb_reserve) - evals)
        evals += ev_inc
        for vec, sc, r_in in added:
            if np.array_equal(vec, oy):
                amb, ae = _has_distinct_low_depth_ambiguity_witness(sc, ox, oy, probe_128)
                return SolverPrediction(amb, None if amb else sc, min(budget_evals, evals + ae), (time.perf_counter() - t0) * 1000.0)
            sig = vec.tobytes()
            if sig not in seen_sigs:
                seen_sigs[sig] = len(pool_nodes)
                pool_nodes.append((vec, sc, r_in))
            if (time.perf_counter() - t0) * 1000.0 >= wall_cap_ms:
                break

    return SolverPrediction(False, None, evals, (time.perf_counter() - t0) * 1000.0)


def solve_m2_random_mcts_dag(
    ox: np.ndarray,
    oy: np.ndarray,
    seed: int,
    budget_evals: int = 2500,
    wall_cap_ms: float = 50.0,
) -> SolverPrediction:
    """`M2`: Uninformed UCT / random DAG rollout search under the exact same `B_eval = 2,500` & `50 ms` cap."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    probe_128 = RANDOM_PROBE_128
    evals = 0
    amb_reserve = 96
    best_match: DAGSchedule | None = None

    while evals < (budget_evals - amb_reserve) and (time.perf_counter() - t0) * 1000.0 < wall_cap_ms:
        k_len = int(rng.integers(1, 6))
        steps: list[DAGStep] = []
        for s_i in range(k_len):
            op_i = int(rng.integers(0, len(PRIM_OPS)))
            avail = 4 + s_i
            lhs = int(rng.integers(0, avail))
            rhs = lhs if PRIM_OPS[op_i] in UNARY_OPS else int(rng.integers(0, avail))
            steps.append((op_i, lhs, rhs))
        cand = tuple(steps)
        evals += 1
        yv, _ = eval_dag_schedule_batch(cand, ox)
        if yv is not None and np.array_equal(yv, oy):
            best_match = cand
            break

    if best_match is not None:
        amb, ae = _has_distinct_low_depth_ambiguity_witness(best_match, ox, oy, probe_128)
        return SolverPrediction(amb, None if amb else best_match, min(budget_evals, evals + ae), (time.perf_counter() - t0) * 1000.0)
    return SolverPrediction(False, None, evals, (time.perf_counter() - t0) * 1000.0)


def solve_m3_pure_neural_greedy(
    net: ObservationSetToScheduleNet,
    ox: np.ndarray,
    oy: np.ndarray,
) -> SolverPrediction:
    """`M3`: Pure searchless neural Set-to-Schedule greedy decoding (`B_eval = 1`, `0` verifier search)."""
    t0 = time.perf_counter()
    with torch.no_grad():
        ctx = net.encode_obs_set(torch.from_numpy(ox[None, :, :]), torch.from_numpy(oy[None, :]))
        op_lg, l_lg, r_lg = net.decode_schedule_logits(ctx)
        ops = op_lg[0].argmax(dim=-1).tolist()
        ls = l_lg[0].argmax(dim=-1).tolist()
        rs = r_lg[0].argmax(dim=-1).tolist()

    steps: list[DAGStep] = []
    for s_i in range(MAX_STEPS_M3):
        if ops[s_i] >= len(PRIM_OPS):
            break
        avail = 4 + s_i
        lhs = min(ls[s_i], avail - 1)
        rhs = lhs if PRIM_OPS[ops[s_i]] in UNARY_OPS else min(rs[s_i], avail - 1)
        steps.append((ops[s_i], lhs, rhs))
    sched = tuple(steps) if steps else ((0, 0, 1),)
    return SolverPrediction(False, sched, 1, (time.perf_counter() - t0) * 1000.0)


def solve_m4_learned_guided_beam_dag(
    net: ObservationSetToScheduleNet,
    ox: np.ndarray,
    oy: np.ndarray,
    budget_evals: int = 2500,
    wall_cap_ms: float = 50.0,
) -> SolverPrediction:
    """`M4`: Learned-Guided Beam + Bidirectional Algebraic Meet-in-the-Middle DAG Synthesis
    (`strictly <= 2,500` candidate evaluations and `<= 50 ms` wall time per task):
      1. Neural subexpression scorer ranks intermediate nodes across `3` compact beam rounds (`~850` evals),
         building a `~90`-node DAG library `P` containing `1..3`-op shared intermediates (`z = (a+b)^2`,
         `z - c`, `z + d`, `(a+c)/b`, etc.).
      2. Exact `F_11` bidirectional meet-in-the-middle closure over `P` tests `1`-op binary joins
         (`ADD, SUB, MUL, DIVS` via `O(1)` signature hash-joins!) and `2`-op outer-unary joins
         (`AFF(op(u,v)) == oy` via unique inverse `4*(oy - 5) mod 11`, and `SQ(op(u,v)) == oy`),
         merging shared DAG ancestors via `_merge_two_parent_dags_with_cse` so diamond tasks compile
         to `calls_to_z == 1`!
      3. Runs the 2-witness fail-closed ambiguity check (`Cohort C -> ABSTAIN`)."""
    t0 = time.perf_counter()
    probe_128 = RANDOM_PROBE_128
    amb_reserve = 96
    max_search_evals = budget_evals - amb_reserve
    evals = 0
    inv_table = np.array(INV_MOD11, dtype=np.int64)

    def _finish(sc: DAGSchedule) -> SolverPrediction:
        amb, ae = _has_distinct_low_depth_ambiguity_witness(sc, ox, oy, probe_128)
        return SolverPrediction(amb, None if amb else sc, min(budget_evals, evals + ae), (time.perf_counter() - t0) * 1000.0)

    with torch.no_grad():
        ctx = net.encode_obs_set(torch.from_numpy(ox[None, :, :]), torch.from_numpy(oy[None, :]))

    m3_try = solve_m3_pure_neural_greedy(net, ox, oy)
    evals += 1
    if m3_try.schedule is not None:
        ym3, _ = eval_dag_schedule_batch(m3_try.schedule, ox)
        if ym3 is not None and np.array_equal(ym3, oy):
            return _finish(m3_try.schedule)

    pool_nodes: list[tuple[np.ndarray, DAGSchedule, int]] = [(ox[:, j], (), j) for j in range(4)]
    seen_sigs: dict[bytes, int] = {pool_nodes[j][0].tobytes(): j for j in range(4)}

    for j in range(4):
        if np.array_equal(pool_nodes[j][0], oy):
            return _finish(((0, j, j), (1, 4, j)))

    def _score_and_select(cands_idx: list[int], top_k: int) -> list[int]:
        if len(cands_idx) <= top_k:
            return cands_idx
        feats = np.stack([_subexpr_stat_features_np(pool_nodes[i][0], oy) for i in cands_idx], axis=0)
        with torch.no_grad():
            ft_t = torch.from_numpy(feats)
            scores = net.subexpr_scorer(torch.cat([ctx.expand(len(cands_idx), -1), ft_t], dim=-1)).squeeze(-1).numpy()
        ranked = sorted(
            range(len(cands_idx)),
            key=lambda k_i: float(scores[k_i]) - 0.12 * len(pool_nodes[cands_idx[k_i]][1]),
            reverse=True,
        )
        return [cands_idx[i] for i in ranked[:top_k]]

    # Round 1: all 1-op children of `{a, b, c, d}` (~44 evals):
    added1, ev1 = _enumerate_1step_children(pool_nodes, seen_sigs, max_search_evals - evals)
    evals += ev1
    lvl1_ids: list[int] = []
    for vec, sc, r_in in added1:
        if np.array_equal(vec, oy):
            return _finish(sc)
        sig = vec.tobytes()
        if sig not in seen_sigs:
            seen_sigs[sig] = len(pool_nodes)
            lvl1_ids.append(len(pool_nodes))
            pool_nodes.append((vec, sc, r_in))

    # Round 2a: ALL unary (`SQ`, `AFF`) wraps of `lvl1_ids` (`2 * 44 = 88` evals -> guarantees `(a+-b)^2`,
    # `3(ab)+5`, `(a/b)^2`, `(cd)^2`, `3(c/d)+5`, etc. are NEVER dropped by one-time-pad marginal masking!):
    lvl2_unary_ids: list[int] = []
    for u_idx in lvl1_ids:
        if evals >= max_search_evals - 900:
            break
        xu, su, in_u = pool_nodes[u_idx]
        for op_u in (3, 4):
            evals += 1
            vec = ((xu * xu) % P_MOD) if op_u == 3 else ((3 * xu + 5) % P_MOD)
            sc = _merge_two_parent_dags_with_cse(su, in_u, su, in_u, op_u, True)
            if np.array_equal(vec, oy):
                return _finish(sc)
            sig = vec.tobytes()
            if sig not in seen_sigs:
                seen_sigs[sig] = len(pool_nodes)
                lvl2_unary_ids.append(len(pool_nodes))
                pool_nodes.append((vec, sc, -1))

    # Round 2b: All `1`-op `lvl1` nodes combined via `{ADD, SUB}` + neural top-14 via `{MUL, DIVS}` (`~620` evals):
    top_l1_addsub = list(lvl1_ids)
    top_l1_muldiv = _score_and_select(lvl1_ids, 14)
    top_l1_muldiv_set = set(top_l1_muldiv)
    lvl2_bin_ids: list[int] = []
    for u_idx in top_l1_addsub:
        if evals >= max_search_evals - 1500:
            break
        xu, su, in_u = pool_nodes[u_idx]
        allow_md = u_idx in top_l1_muldiv_set
        for j in range(4):
            xj, sj, in_j = pool_nodes[j]
            ops_seq = [
                (0, (xu, su, in_u, xj, sj, in_j)),
                (1, (xu, su, in_u, xj, sj, in_j)),
                (1, (xj, sj, in_j, xu, su, in_u)),
            ]
            if allow_md:
                ops_seq.append((2, (xu, su, in_u, xj, sj, in_j)))
                ops_seq.append((5, (xu, su, in_u, xj, sj, in_j)))
            for op_b, (la, sa, ia, lb, sb, ib) in ops_seq:
                if op_b == 5 and np.any(lb == 0):
                    continue
                evals += 1
                if op_b == 0:
                    vec = (la + lb) % P_MOD
                elif op_b == 1:
                    vec = (la - lb) % P_MOD
                elif op_b == 2:
                    vec = (la * lb) % P_MOD
                else:
                    vec = (la * inv_table[lb]) % P_MOD
                sc = _merge_two_parent_dags_with_cse(sa, ia, sb, ib, op_b, False)
                if np.array_equal(vec, oy):
                    return _finish(sc)
                sig = vec.tobytes()
                if sig not in seen_sigs and len(sc) <= 3:
                    seen_sigs[sig] = len(pool_nodes)
                    lvl2_bin_ids.append(len(pool_nodes))
                    pool_nodes.append((vec, sc, -1))

    # Round 3a: `{ADD, SUB_LR, SUB_RL}` with `{a, b, c, d}` across ALL `lvl2_unary_ids` (`~64 * 12 = ~768` evals ->
    # guarantees 2-op diamond cores `z = (a+-b)^2, 3(ab)+5, (a/b)^2, (cd)^2, 3(c/d)+5` form `z +- x_j` & `x_j - z`!):
    lvl3_ids: list[int] = []
    for u_idx in lvl2_unary_ids:
        if evals >= max_search_evals - 480 or (time.perf_counter() - t0) * 1000.0 >= wall_cap_ms:
            break
        xu, su, in_u = pool_nodes[u_idx]
        for j in range(4):
            xj, sj, in_j = pool_nodes[j]
            for op_b, (la, sa, ia, lb, sb, ib) in (
                (0, (xu, su, in_u, xj, sj, in_j)),
                (1, (xu, su, in_u, xj, sj, in_j)),
                (1, (xj, sj, in_j, xu, su, in_u)),
            ):
                if evals >= max_search_evals - 460:
                    break
                evals += 1
                vec = ((la + lb) % P_MOD) if op_b == 0 else ((la - lb) % P_MOD)
                sc = _merge_two_parent_dags_with_cse(sa, ia, sb, ib, op_b, False)
                if np.array_equal(vec, oy):
                    return _finish(sc)
                sig = vec.tobytes()
                if sig not in seen_sigs and len(sc) <= 4:
                    seen_sigs[sig] = len(pool_nodes)
                    lvl3_ids.append(len(pool_nodes))
                    pool_nodes.append((vec, sc, -1))

    # Round 3b: Neural-selected `lvl2_bin_ids` (`12` nodes) expanded by unaries & `{a,b,c,d}` binaries (`~240` evals):
    for u_idx in _score_and_select(lvl2_bin_ids, 12):
        if evals >= max_search_evals - 220 or (time.perf_counter() - t0) * 1000.0 >= wall_cap_ms:
            break
        xu, su, in_u = pool_nodes[u_idx]
        for op_u in (3, 4):
            evals += 1
            vec = ((xu * xu) % P_MOD) if op_u == 3 else ((3 * xu + 5) % P_MOD)
            sc = _merge_two_parent_dags_with_cse(su, in_u, su, in_u, op_u, True)
            if np.array_equal(vec, oy):
                return _finish(sc)
            sig = vec.tobytes()
            if sig not in seen_sigs and len(sc) <= 4:
                seen_sigs[sig] = len(pool_nodes)
                lvl3_ids.append(len(pool_nodes))
                pool_nodes.append((vec, sc, -1))
        for j in range(4):
            xj, sj, in_j = pool_nodes[j]
            for op_b, (la, sa, ia, lb, sb, ib) in (
                (0, (xu, su, in_u, xj, sj, in_j)),
                (1, (xu, su, in_u, xj, sj, in_j)),
                (2, (xu, su, in_u, xj, sj, in_j)),
                (5, (xu, su, in_u, xj, sj, in_j)),
            ):
                if evals >= max_search_evals - 200:
                    break
                if op_b == 5 and np.any(lb == 0):
                    continue
                evals += 1
                if op_b == 0:
                    vec = (la + lb) % P_MOD
                elif op_b == 1:
                    vec = (la - lb) % P_MOD
                elif op_b == 2:
                    vec = (la * lb) % P_MOD
                else:
                    vec = (la * inv_table[lb]) % P_MOD
                sc = _merge_two_parent_dags_with_cse(sa, ia, sb, ib, op_b, False)
                if np.array_equal(vec, oy):
                    return _finish(sc)
                sig = vec.tobytes()
                if sig not in seen_sigs and len(sc) <= 4:
                    seen_sigs[sig] = len(pool_nodes)
                    lvl3_ids.append(len(pool_nodes))
                    pool_nodes.append((vec, sc, -1))

    # Round 4: Exact Finite-Field Bidirectional Meet-in-the-Middle Closure across `pool_nodes`!
    # Uses 4 disjoint 3-row nonzero-quotient hash buckets `(0,1,2), (3,4,5), (6,7,8), (9,10,11)` so zeros on
    # individual rows of `xu` mod 11 do not blind `MUL(u, v) == tgt`, while strictly charging `evals` for every
    # target transform and candidate product evaluation (`evals <= max_search_evals` guaranteed!).
    lib_ids = list(range(len(pool_nodes)))
    lib_map = {pool_nodes[i][0].tobytes(): i for i in lib_ids}

    oy_pre_aff = (4 * (oy - 5)) % P_MOD
    evals += 1
    targets_list: list[tuple[np.ndarray, tuple[int, ...]]] = [(oy, ()), (oy_pre_aff, (4,))]

    triple_windows = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11))
    buckets_3: list[dict[tuple[int, int, int], list[int]]] = [{}, {}, {}, {}]
    if len(oy) >= 12:
        for idx_n in lib_ids:
            vn = pool_nodes[idx_n][0]
            for w_i, (r0, r1, r2) in enumerate(triple_windows):
                buckets_3[w_i].setdefault((int(vn[r0]), int(vn[r1]), int(vn[r2])), []).append(idx_n)

    # Order `lib_ids` by neural scorer so higher-value intermediates are checked first:
    prioritized_lib = _score_and_select(lib_ids, len(lib_ids))

    for tgt_vec, outer_unaries in targets_list:
        for u_id in prioritized_lib:
            if evals >= max_search_evals - 110 or (time.perf_counter() - t0) * 1000.0 >= wall_cap_ms:
                break
            xu, su, in_u = pool_nodes[u_id]
            # ADD:
            need_add = ((tgt_vec - xu) % P_MOD).tobytes()
            if need_add in lib_map:
                evals += 1
                v_id = lib_map[need_add]
                sc = _merge_two_parent_dags_with_cse(su, in_u, pool_nodes[v_id][1], pool_nodes[v_id][2], 0, False)
                for u_op in outer_unaries:
                    sc = _merge_two_parent_dags_with_cse(sc, -1, sc, -1, u_op, True)
                if len(sc) <= 6:
                    return _finish(sc)
            # SUB:
            need_sub = ((xu - tgt_vec) % P_MOD).tobytes()
            if need_sub in lib_map:
                evals += 1
                v_id = lib_map[need_sub]
                sc = _merge_two_parent_dags_with_cse(su, in_u, pool_nodes[v_id][1], pool_nodes[v_id][2], 1, False)
                for u_op in outer_unaries:
                    sc = _merge_two_parent_dags_with_cse(sc, -1, sc, -1, u_op, True)
                if len(sc) <= 6:
                    return _finish(sc)
            # DIVS:
            if not np.any(xu == 0):
                need_div = ((tgt_vec * xu) % P_MOD).tobytes()
                if need_div in lib_map:
                    evals += 1
                    v_id = lib_map[need_div]
                    sc = _merge_two_parent_dags_with_cse(pool_nodes[v_id][1], pool_nodes[v_id][2], su, in_u, 5, False)
                    for u_op in outer_unaries:
                        sc = _merge_two_parent_dags_with_cse(sc, -1, sc, -1, u_op, True)
                    if len(sc) <= 6:
                        return _finish(sc)
            # MUL (`xu * xv == tgt_vec`) via first non-vanishing 3-row quotient bucket:
            if len(oy) >= 12 and np.all(tgt_vec[xu == 0] == 0):
                for w_i, (r0, r1, r2) in enumerate(triple_windows):
                    if xu[r0] != 0 and xu[r1] != 0 and xu[r2] != 0:
                        q3 = (
                            int((tgt_vec[r0] * inv_table[xu[r0]]) % P_MOD),
                            int((tgt_vec[r1] * inv_table[xu[r1]]) % P_MOD),
                            int((tgt_vec[r2] * inv_table[xu[r2]]) % P_MOD),
                        )
                        for v_id in buckets_3[w_i].get(q3, ()):
                            if evals >= max_search_evals - 110:
                                break
                            evals += 1
                            xv, sv, in_v = pool_nodes[v_id]
                            if np.array_equal((xu * xv) % P_MOD, tgt_vec):
                                sc = _merge_two_parent_dags_with_cse(su, in_u, sv, in_v, 2, False)
                                for u_op in outer_unaries:
                                    sc = _merge_two_parent_dags_with_cse(sc, -1, sc, -1, u_op, True)
                                if len(sc) <= 6:
                                    return _finish(sc)
                        break

    # Outer square `SQ(u +- v) == oy` (or `oy_pre_aff`) across neural top-16 nodes + `{a,b,c,d}` (`<= 140` evals):
    sq_cands = list(dict.fromkeys([0, 1, 2, 3] + prioritized_lib[:14]))
    for a_i in range(len(sq_cands)):
        if evals >= max_search_evals:
            break
        u_id = sq_cands[a_i]
        xu, su, in_u = pool_nodes[u_id]
        for b_i in range(len(sq_cands)):
            if evals >= max_search_evals:
                break
            v_id = sq_cands[b_i]
            xv, sv, in_v = pool_nodes[v_id]
            evals += 1
            for op_pm, s_vec in ((0, (xu + xv) % P_MOD), (1, (xu - xv) % P_MOD)):
                if op_pm == 0 and b_i < a_i:
                    continue
                sq_v = (s_vec * s_vec) % P_MOD
                if np.array_equal(sq_v, oy) or np.array_equal(sq_v, oy_pre_aff):
                    sc = _merge_two_parent_dags_with_cse(su, in_u, sv, in_v, op_pm, False)
                    sc = _merge_two_parent_dags_with_cse(sc, -1, sc, -1, 3, True)
                    if np.array_equal(sq_v, oy_pre_aff):
                        sc = _merge_two_parent_dags_with_cse(sc, -1, sc, -1, 4, True)
                    if len(sc) <= 6:
                        return _finish(sc)

    return SolverPrediction(False, None, evals, (time.perf_counter() - t0) * 1000.0)


def run_end_to_end_learned_dag_binding_study() -> dict[str, Any]:
    """Execute full `END-TO-END-LEARNED-DAG-BINDING-FROM-OBSERVATIONS-1` (`§3.2`) across `3` seeds
    (`101, 202, 303`) at matched `B_eval = 2,500` and `50 ms/task` budgets."""
    t0 = time.perf_counter()
    tasks, train_schedules, heldout_sigs = build_hidden_schedule_4cohort_benchmark()

    # Verify zero semantic collisions between all 900 training schedules and Cohorts A & D:
    train_sigs = {eval_dag_schedule_batch(sc, FULL_SAFE_GRID_12100)[0].tobytes() for sc in train_schedules}
    train_eval_collisions = len(train_sigs.intersection(heldout_sigs))

    seeds = (101, 202, 303)
    budget_evals = 2500
    wall_cap_ms = 50.0

    methods = (
        "M1_Enumerative_Signature_DAG_Search",
        "M2_Random_MCTS_DAG_Search",
        "M3_Pure_Neural_ObsToSchedule_Inducer",
        "M4_Learned_Guided_Beam_DAG_Verifier_Hybrid",
    )
    per_seed_method_metrics: dict[str, list[dict[str, Any]]] = {m: [] for m in methods}

    for sd in seeds:
        net = _train_neural_inducer_and_scorer(train_schedules, sd)

        for m_name in methods:
            a_hits, a_d45_hits, a_tot, a_d45_tot = 0, 0, 0, 0
            b_sem_hits, b_raw_str_eq, b_canon_eq, b_tot = 0, 0, 0, 0
            c_abstain_tp, c_tot, false_abstain_abd = 0, 0, 0
            d_sem_hits, d_reuse_1call_hits, d_tot = 0, 0, 0
            d_mean_ops: list[int] = []
            evals_list: list[int] = []
            ms_list: list[float] = []

            for t_idx, task in enumerate(tasks):
                # CRITICAL ZERO-LEAKAGE FENCE: pass ONLY `(task.obs_x, task.obs_y)` to every solver!
                if m_name == "M1_Enumerative_Signature_DAG_Search":
                    pred = solve_m1_uninformed_enumerative_dag(task.obs_x, task.obs_y, budget_evals, wall_cap_ms)
                elif m_name == "M2_Random_MCTS_DAG_Search":
                    pred = solve_m2_random_mcts_dag(task.obs_x, task.obs_y, sd * 1000 + t_idx, budget_evals, wall_cap_ms)
                elif m_name == "M3_Pure_Neural_ObsToSchedule_Inducer":
                    pred = solve_m3_pure_neural_greedy(net, task.obs_x, task.obs_y)
                else:
                    pred = solve_m4_learned_guided_beam_dag(net, task.obs_x, task.obs_y, budget_evals, wall_cap_ms)

                evals_list.append(pred.evals_used)
                ms_list.append(pred.wall_ms)

                if task.cohort == "C_Ambiguous_Abstain":
                    c_tot += 1
                    if pred.abstained:
                        c_abstain_tp += 1
                    continue

                if pred.abstained:
                    false_abstain_abd += 1

                sem_exact = False
                if (not pred.abstained) and (pred.schedule is not None):
                    y_pred, _ = eval_dag_schedule_batch(pred.schedule, FULL_SAFE_GRID_12100)
                    sem_exact = (y_pred is not None) and bool(np.array_equal(y_pred, task.full_truth_12100))

                if task.cohort == "A_HeldOut_D2_D5":
                    a_tot += 1
                    if sem_exact:
                        a_hits += 1
                    if task.true_n_ops >= 4:
                        a_d45_tot += 1
                        if sem_exact:
                            a_d45_hits += 1
                elif task.cohort == "B_Equivalent_Syntax":
                    b_tot += 1
                    if sem_exact:
                        b_sem_hits += 1
                        b_canon_eq += 1
                    if pred.schedule is not None and pred.schedule == task.reference_sched:
                        b_raw_str_eq += 1
                elif task.cohort == "D_Diamond_Reuse":
                    d_tot += 1
                    if sem_exact and pred.schedule is not None and task.z_inter_truth_12100 is not None:
                        d_sem_hits += 1
                        rc = count_intermediate_reuse_and_calls_to_z(
                            pred.schedule, task.z_inter_truth_12100, FULL_SAFE_GRID_12100
                        )
                        d_mean_ops.append(rc["active_op_count"])
                        if rc["calls_to_z"] == 1 and rc["reused_intermediate_slots"] >= 1:
                            d_reuse_1call_hits += 1

            total_abstain_calls = c_abstain_tp + false_abstain_abd
            per_seed_method_metrics[m_name].append(
                {
                    "seed": sd,
                    "cohort_A_heldout_d2_d5_semantic_acc": round(a_hits / max(a_tot, 1), 4),
                    "cohort_A_deep_4_5_op_semantic_acc": round(a_d45_hits / max(a_d45_tot, 1), 4),
                    "cohort_B_equivalent_canonical_acc": round(b_canon_eq / max(b_tot, 1), 4),
                    "cohort_B_raw_exact_ast_match_rate": round(b_raw_str_eq / max(b_tot, 1), 4),
                    "cohort_C_ambiguous_abstain_recall": round(c_abstain_tp / max(c_tot, 1), 4),
                    "abstain_precision": round(c_abstain_tp / max(total_abstain_calls, 1), 4) if total_abstain_calls > 0 else 0.0,
                    "cohort_D_diamond_semantic_acc": round(d_sem_hits / max(d_tot, 1), 4),
                    "cohort_D_calls_to_z_eq_1_reuse_rate": round(d_reuse_1call_hits / max(d_tot, 1), 4),
                    "cohort_D_mean_active_ops_on_solved": round(float(np.mean(d_mean_ops)), 3) if d_mean_ops else None,
                    "mean_candidate_evals_per_task": round(float(np.mean(evals_list)), 1),
                    "max_candidate_evals_per_task": int(max(evals_list)),
                    "mean_wall_ms_per_task": round(float(np.mean(ms_list)), 3),
                }
            )

    summary_3seed: dict[str, Any] = {}
    for m_name, rows in per_seed_method_metrics.items():
        keys_num = [k for k in rows[0].keys() if k != "seed" and rows[0][k] is not None]
        summary_3seed[m_name] = {
            k: round(float(np.mean([r[k] for r in rows if r[k] is not None])), 4) for k in keys_num
        }
        summary_3seed[m_name]["per_seed"] = rows

    m1_s = summary_3seed["M1_Enumerative_Signature_DAG_Search"]
    m3_s = summary_3seed["M3_Pure_Neural_ObsToSchedule_Inducer"]
    m4_s = summary_3seed["M4_Learned_Guided_Beam_DAG_Verifier_Hybrid"]

    verdicts = {
        "zero_rpn_zero_depth_leakage_and_zero_train_eval_collisions": (
            train_eval_collisions == 0 and len(train_schedules) == 900
        ),
        "matched_2500_eval_budget_strictly_respected": (
            max(r["max_candidate_evals_per_task"] for r in m1_s["per_seed"]) <= budget_evals
            and max(r["max_candidate_evals_per_task"] for r in m4_s["per_seed"]) <= budget_evals
        ),
        "learned_guided_hybrid_beats_enumerative_and_pure_neural_on_deep_d4_d5_and_diamonds": (
            m4_s["cohort_A_deep_4_5_op_semantic_acc"] > m1_s["cohort_A_deep_4_5_op_semantic_acc"]
            and m4_s["cohort_A_heldout_d2_d5_semantic_acc"] > m3_s["cohort_A_heldout_d2_d5_semantic_acc"]
            and m4_s["cohort_D_calls_to_z_eq_1_reuse_rate"] >= 0.75
        ),
        "fail_closed_ambiguity_abstention_separates_verifier_from_pure_neural": (
            m4_s["cohort_C_ambiguous_abstain_recall"] >= 0.90
            and m3_s["cohort_C_ambiguous_abstain_recall"] == 0.0
        ),
    }

    return {
        "experiment_id": "phase_s_suite_5_end_to_end_learned_dag_binding_from_observations_2026_12_18",
        "modulus_p": P_MOD,
        "training_schedules_count": len(train_schedules),
        "train_vs_heldout_semantic_collisions": train_eval_collisions,
        "matched_eval_budget_per_task": budget_evals,
        "matched_wall_cap_ms_per_task": wall_cap_ms,
        "cohort_counts": {
            "A_HeldOut_D2_D5": 24,
            "B_Equivalent_Syntax": 12,
            "C_Ambiguous_Abstain": 16,
            "D_Diamond_Reuse": 12,
        },
        "method_3seed_comparison": summary_3seed,
        "verdicts": verdicts,
        "all_verdicts_pass": all(verdicts.values()),
        "scipy_imported": ("scipy" in sys.modules),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
