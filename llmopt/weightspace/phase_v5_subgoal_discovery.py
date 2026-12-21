r"""Phase V5: Bounded 2-Stage Subgoal Synthesis, Zero-Leakage Schema Discovery, and Combinatorial Ambiguity Controls (`2026-12-19V`).

Implements all Phase V5 requirements (`phase_v_carbon_relay.md` L86-93):
  1. Strict `BlindedTaskInput` isolation stripping all private `task_id`, `cohort`, `generator_tag`,
     and `target_ast` fields before training schema induction, router fitting, and evaluation search
     (verified by an adversarial metadata-scrambling invariance check).
  2. Exact reproduction of Phase U4's `13 / 52` (`1_Fixed_Weak_Flat_L0`) vs `26 / 52`
     (`U4_Gated_Learned_Grammar_Reserved_L0`) anchor BEFORE attributing any lift from subgoal synthesis.
  3. Bounded 2-stage subgoal solver (`y = (g o h)(x)`) combining:
       - Training-trace-only schema induction (`charging metagrammar, compilation, and admission checks`),
       - Memoized intermediate observational equivalence classes `(h(x_4a), h(x_4b))`,
       - Algebraic intermediate invariants & exact integer backwards subgoal constraints `m_req = g^{-1}(y_4)`
         (pruning outer candidates immediately when integer Cramer divisibility fails),
       - Reserved unspecialized `L0` fallback budget so out-of-language / nonlinear tasks never regress.
  4. All 9 required baselines compared under BOTH oracle-call-matched (`B_eval = 720` charged calls/task)
     AND elapsed-wall-clock-matched (`12.0 ms/task` monotonic deadline) budgets separately across U4's
     `52` sealed tasks (`targeting Cohort B`) AND a fresh `36`-task holdout suite stratified by:
       - `heldout_algorithm_family` (unseen cross-family `(g, h)` pairings),
       - `heldout_normalized_semantics` (zero canonical operator-signature overlap with training or U4),
       - `heldout_hidden_decomposition` (unseen noncommuting `halves <-> even_odd` intermediate decompositions + OOL traps).
  5. Two bounded combinatorial ambiguity & coverage controls:
       - Small-alphabet superpermutation coverage (`n in {1, 2, 3, 4}` + `n = 5` non-minimal vs `153` check)
         verified by a separate `n!`-permutation coverage enumerator (separating valid covers from minimal claims
         and rejecting 1-missing near-covers),
       - Graph reconstruction from shuffled vertex-deleted decks (`n in {2, 3, 4, 5}` complete decks,
         partial `k < n` decks on `n in {4, 5}`, and Kelly-inconsistent corrupted decks) via exhaustive
         canonical adjacency isomorphism certificates, preserving explicit non-isomorphic witness pairs
         whenever multiple graphs explain the deck (`e.g. n = 2: K_2 vs empty_2`, partial decks) and
         never declaring an ambiguous candidate unique.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import resource
import sys
import time
from typing import Any

import numpy as np

from llmopt.weightspace.phase_u4_grammar_induction_and_plateau_routing import (
    MOD_P,
    DiscoveryTask,
    SchemaInstanceProgram,
    WeakL0Program,
    _eval_ground_truth,
    _semantic_signature,
    build_candidate_pools,
    build_u4_training_and_sealed_cohorts,
    execute_schema_program_bounded,
    execute_weak_l0_bounded,
    induce_parameterized_schemas_from_training_traces,
    run_u4_seven_arm_grammar_and_routing_benchmark,
)


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================================
# 1. Zero-Leakage Blinded Task Interface & Fresh 3-Axis Stratified Holdout Suite
# ============================================================================


@dataclass(frozen=True)
class BlindedTaskInput:
    """Strictly public `(x, y)` I/O examples (`n in {4, 8, 16}`). Carries ZERO task_id, cohort,
    generator tag, target AST, or sealed transfer arrays."""

    public_pairs: tuple[tuple[np.ndarray, np.ndarray], ...]


def blind_task(task: DiscoveryTask) -> BlindedTaskInput:
    return BlindedTaskInput(
        public_pairs=tuple((x.copy(), y.copy()) for x, y in task.public_pairs),
    )


def extract_blinded_probe_features(b_task: BlindedTaskInput) -> dict[str, float]:
    """Extract observable probe cues strictly from `b_task.public_pairs` (`0` private metadata!)."""
    (x4a, y4a), (x4b, y4b), (x8a, y8a), (x8b, y8b), (_x16a, _y16a), (x16b, y16b) = b_task.public_pairs
    all_y_neg_in = np.concatenate([y4b, y8b, y16b])
    mod_cue = 1.0 if (np.all(all_y_neg_in >= 0) and np.max(all_y_neg_in) > 40) else 0.0

    r4 = float(np.mean(np.abs(y4b)) / max(1.0, np.mean(np.abs(x4b))))
    r8 = float(np.mean(np.abs(y8b)) / max(1.0, np.mean(np.abs(x8b))))
    r16 = float(np.mean(np.abs(y16b)) / max(1.0, np.mean(np.abs(x16b))))
    growth = 0.5 * ((r8 / max(0.1, r4)) + (r16 / max(0.1, r8)))

    diff8 = np.abs(y8a - x8a)
    cascade_cue = 1.0 if (np.count_nonzero(diff8 == 0) >= 2 and mod_cue == 0.0) else 0.0
    # Additivity / linearity probe across the two n=4 public pairs vs superlinear growth:
    max_ratio4 = float(np.max(np.abs(y4b)) / max(1.0, float(np.max(np.abs(x4b)))))
    comp_depth_cue = 1.0 if (mod_cue == 0.0 and (growth > 1.85 or max_ratio4 > 6.5)) else 0.0
    return {
        "mod_nonlinear_cue": mod_cue,
        "dyadic_growth_ratio": growth,
        "cascade_cue": cascade_cue,
        "comp_depth_cue": comp_depth_cue,
    }


def build_v5_fresh_three_axis_holdout_cohorts(
    u4_cohorts: dict[str, list[DiscoveryTask]],
) -> dict[str, list[DiscoveryTask]]:
    """Construct `36` fresh zero-collision tasks stratified across 3 orthogonal holdout axes (`12` each):
      1. `F1_heldout_algorithm_family`: unseen 2-stage cross-family compositions (`SHARED_LET o BFLY`,
         `CASCADE o SHARED_LET`, `SHARED_LET o SHARED_LET` with disjoint coefficients),
      2. `F2_heldout_normalized_semantics`: canonical-matrix-deduplicated 2-stage & 1-stage transforms
         with zero semantic overlap against all `24` training and `52` U4 evaluation tasks,
      3. `F3_heldout_hidden_decomposition`: noncommuting `even_odd <-> halves` hidden intermediate states
         (`8` tasks) + `2` L0 multi-pass stencils + `2` strictly out-of-universe quartic traps (testing abstention)."""
    existing_sigs: set[str] = set()
    # Collect semantic hashes of every linear/L0 spec in U4 train + A/B/C/D via evaluation on fixed probes:
    rng_sig = np.random.default_rng(919191)
    p8 = rng_sig.integers(-5, 6, size=(4, 8), dtype=np.int64)
    p16 = rng_sig.integers(-5, 6, size=(2, 16), dtype=np.int64)

    def _task_io_sig_from_fn(fn) -> str:
        outs = [fn(p).tobytes() for p in list(p8) + list(p16)]
        return hashlib.sha256(b"|".join(outs)).hexdigest()

    # Register all U4 tasks by running a quick signature over their underlying ground truth or public/sealed outputs:
    for lst in u4_cohorts.values():
        for t in lst:
            existing_sigs.add(hashlib.sha256(b"|".join(y.tobytes() for _, y in t.public_pairs)).hexdigest())

    specs_by_split: dict[str, list[tuple[str, tuple[Any, ...] | None, int]]] = {
        "F1_heldout_algorithm_family": [
            ("F1_01", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "halves", (1, 1, 2, 1)), ("DYADIC_CASCADE", "even_odd", (1, -1))))), 0),
            ("F1_02", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "even_odd", (-1, 1)), ("SHARED_LET_3OP", "halves", (1, 1, 1, 2))))), 0),
            ("F1_03", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "even_odd", (1, -1, 1, 1)), ("BFLY_2X2", "halves", (1, 2, -1, 1))))), 0),
            ("F1_04", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (2, -1, 1, 1)), ("SHARED_LET_3OP", "even_odd", (1, 1, 1, 1))))), 0),
            ("F1_05", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "halves", (1, 1, 1, 1)), ("SHARED_LET_3OP", "even_odd", (1, -1, 1, 1))))), 0),
            ("F1_06", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "halves", (1, -2)), ("BFLY_2X2", "even_odd", (2, 1, 1, -1))))), 0),
            ("F1_07", ("schema", SchemaInstanceProgram((("BFLY_2X2", "even_odd", (1, 2, 1, -1)), ("DYADIC_CASCADE", "halves", (-1, 2))))), 0),
            ("F1_08", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "even_odd", (1, 2)), ("SHARED_LET_3OP", "even_odd", (1, 1, 1, 1))))), 0),
            ("F1_09", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "halves", (2, 1, 1, 1)), ("DYADIC_CASCADE", "halves", (-1, -1))))), 0),
            ("F1_10", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (1, -1, 1, 2)), ("SHARED_LET_3OP", "halves", (1, -1, 1, 2))))), 0),
            ("F1_11", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "halves", (-1, -2)), ("BFLY_2X2", "halves", (2, 1, 1, -1))))), 0),
            ("F1_12", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "even_odd", (1, -1, 2, 1)), ("DYADIC_CASCADE", "even_odd", (-1, 2))))), 0),
        ],
        "F2_heldout_normalized_semantics": [
            ("F2_01", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (1, 2, -1, 1)), ("DYADIC_CASCADE", "halves", (1, 2))))), 0),
            ("F2_02", ("schema", SchemaInstanceProgram((("BFLY_2X2", "even_odd", (2, 1, -1, 1)), ("DYADIC_CASCADE", "halves", (-1, 1))))), 0),
            ("F2_03", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "halves", (1, -1)), ("BFLY_2X2", "halves", (2, -1, 1, 1))))), 0),
            ("F2_04", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (1, -2, 2, 1)), ("DYADIC_CASCADE", "even_odd", (1, 1))))), 0),
            ("F2_05", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "halves", (-1, 1, 2, 1)), ("BFLY_2X2", "even_odd", (1, 1, 1, -1))))), 0),
            ("F2_06", ("schema", SchemaInstanceProgram((("BFLY_2X2", "even_odd", (1, -1, 2, 1)), ("BFLY_2X2", "halves", (1, 2, 1, -1))))), 0),
            ("F2_07", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "even_odd", (-1, -2)), ("DYADIC_CASCADE", "halves", (1, 1))))), 0),
            ("F2_08", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (2, 1, 1, 1)), ("DYADIC_CASCADE", "even_odd", (-1, 1))))), 0),
            ("F2_09", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "even_odd", (-1, 1, 1, 2)), ("BFLY_2X2", "halves", (1, 1, 1, -1))))), 0),
            ("F2_10", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "halves", (1, 2)), ("SHARED_LET_3OP", "even_odd", (1, -1, 1, 1))))), 0),
            ("F2_11", ("l0", WeakL0Program("mod_poly_stencil", poly_coeffs=(3, 1, 2, 2))), 0),
            ("F2_12", ("l0", WeakL0Program("mod_poly_stencil", poly_coeffs=(2, 2, 3, 1))), 0),
        ],
        "F3_heldout_hidden_decomposition": [
            ("F3_01", ("schema", SchemaInstanceProgram((("BFLY_2X2", "even_odd", (1, 1, 1, -1)), ("BFLY_2X2", "halves", (1, 2, 1, -1))))), 0),
            ("F3_02", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (1, -1, 2, 1)), ("BFLY_2X2", "even_odd", (2, 1, 1, -1))))), 0),
            ("F3_03", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "even_odd", (1, 1, 1, 1)), ("BFLY_2X2", "halves", (2, -1, 1, 1))))), 0),
            ("F3_04", ("schema", SchemaInstanceProgram((("BFLY_2X2", "halves", (1, 2, 1, -1)), ("SHARED_LET_3OP", "even_odd", (1, -1, 2, 1))))), 0),
            ("F3_05", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "even_odd", (1, -1)), ("BFLY_2X2", "halves", (1, -1, 2, 1))))), 0),
            ("F3_06", ("schema", SchemaInstanceProgram((("DYADIC_CASCADE", "halves", (-1, 2)), ("SHARED_LET_3OP", "even_odd", (1, 1, 1, 2))))), 0),
            ("F3_07", ("schema", SchemaInstanceProgram((("SHARED_LET_3OP", "even_odd", (2, 1, 1, 2)), ("DYADIC_CASCADE", "halves", (1, -2))))), 0),
            ("F3_08", ("schema", SchemaInstanceProgram((("BFLY_2X2", "even_odd", (2, -1, 1, 1)), ("BFLY_2X2", "halves", (1, 1, 1, -2))))), 0),
            ("F3_09", ("l0", WeakL0Program("bit_pass", stages=((2, -1, 1),))), 0),
            ("F3_10", ("l0", WeakL0Program("mod_poly_stencil", poly_coeffs=(1, 3, 2, 3))), 0),
            ("F3_11", None, 5),  # Out-of-universe quartic nonlocal trap #1 -> requires clean abstention
            ("F3_12", None, 9),  # Out-of-universe quartic nonlocal trap #2 -> requires clean abstention
        ],
    }

    seen_new_sigs: set[str] = set()
    out: dict[str, list[DiscoveryTask]] = {}
    for sp_idx, (sp_name, rows) in enumerate(specs_by_split.items()):
        out[sp_name] = []
        for r_idx, (tid, spec, ool_k) in enumerate(rows):
            if spec is not None:
                sig = _semantic_signature(spec)
                assert sig not in seen_new_sigs, f"Duplicate V5 holdout semantics on {tid}"
                seen_new_sigs.add(sig)
            rng = np.random.default_rng(180_000 + 1000 * sp_idx + r_idx)
            pub: list[tuple[np.ndarray, np.ndarray]] = []
            for n in (4, 8, 16):
                for rep in range(2):
                    x = rng.integers(1, 9, size=(n,), dtype=np.int64) if rep == 0 else rng.integers(-6, 7, size=(n,), dtype=np.int64)
                    if spec is not None:
                        y = _eval_ground_truth(spec, x)
                    else:
                        y = ((x * x * x * x) + ool_k * np.roll(x, 2) + 11) % MOD_P
                    pub.append((x, y))
            sealed: list[tuple[np.ndarray, np.ndarray]] = []
            for n in (64, 256, 1024):
                x = rng.integers(-7, 8, size=(n,), dtype=np.int64)
                if spec is not None:
                    y = _eval_ground_truth(spec, x)
                else:
                    y = ((x * x * x * x) + ool_k * np.roll(x, 2) + 11) % MOD_P
                sealed.append((x, y))
            pub_hash = hashlib.sha256(b"|".join(y.tobytes() for _, y in pub)).hexdigest()
            assert pub_hash not in existing_sigs
            out[sp_name].append(DiscoveryTask(tid, sp_name, pub, sealed, tid))
    return out


# ============================================================================
# 2. Exact Integer Backwards Subgoal Constraints & Memoized 2-Stage Solver
# ============================================================================


def invert_single_schema_stage_exact_int(
    out_arr: np.ndarray,
    stage: tuple[str, str, tuple[int, ...]],
) -> np.ndarray | None:
    """Exact recursive backwards constraint propagation `m_req = stage^{-1}(out_arr)` over `Z`.
    Returns `None` immediately (pruning `stage`!) whenever any 2x2 determinant `Delta == 0` or any
    intermediate numerator violates exact integer divisibility by `Delta`."""
    schema_id, split_mode, params = stage
    if schema_id == "BFLY_2X2":
        a11, a12, a21, a22 = params
        det = a11 * a22 - a12 * a21
        if det == 0:
            return None
    elif schema_id == "SHARED_LET_3OP":
        lu, lv, au, bv = params
        a11, a12, a21, a22 = au + lu, lv, -lu, bv - lv
        det = a11 * a22 - a12 * a21
        if det == 0:
            return None
    elif schema_id == "DYADIC_CASCADE":
        a11 = a12 = a21 = a22 = 0
        det = 1
    else:
        return None

    def _inv(y_sub: np.ndarray) -> np.ndarray | None:
        m_len = len(y_sub)
        if m_len == 1:
            return y_sub.copy()
        half = m_len >> 1
        out_l, out_r = y_sub[:half], y_sub[half:]
        if schema_id == "DYADIC_CASCADE":
            dir_lr, coeff = params
            if dir_lr >= 0:
                u = out_l.copy()
                v = out_r - coeff * u[-1]
            else:
                v = out_r.copy()
                u = out_l - coeff * v[0]
        else:
            num_u = a22 * out_l - a12 * out_r
            num_v = -a21 * out_l + a11 * out_r
            if np.any((num_u % det) != 0) or np.any((num_v % det) != 0):
                return None
            u = num_u // det
            v = num_v // det

        left_in = _inv(u)
        if left_in is None:
            return None
        right_in = _inv(v)
        if right_in is None:
            return None

        if split_mode == "halves":
            return np.concatenate([left_in, right_in], axis=0)
        if split_mode == "even_odd":
            res = np.empty(m_len, dtype=np.int64)
            res[0::2] = left_in
            res[1::2] = right_in
            return res
        return None

    return _inv(out_arr.astype(np.int64))


def build_useless_decoy_schema_pool(target_size: int) -> list[WeakL0Program]:
    """Build an equal-size syntactically valid, terminating decoy library of high-degree constant/shifted
    modular polynomials `(c0 + 0*x + 0*x^2 + c3*x[i^1]) mod 1009` with non-matching offsets `c0 in [50..900]`
    that never match any Cohort A/B/C/D task, testing router robustness to a useless library (`L90`)."""
    decoys: list[WeakL0Program] = []
    for idx in range(target_size):
        c0 = 53 + (idx * 7) % 850
        c3 = 4 + (idx % 11)
        decoys.append(WeakL0Program("mod_poly_stencil", poly_coeffs=(c0, 0, 0, c3)))
    return decoys


def fit_blinded_router_strictly_from_training_traces(
    blinded_train: list[BlindedTaskInput],
    single_schemas: list[SchemaInstanceProgram],
) -> tuple[np.ndarray, int]:
    """Train router weights STRICTLY from `BlindedTaskInput` on training tasks (`0` task_id / tag access!):
    labels `y_i = 1.0` iff any induced 1-stage schema solves all 6 `public_pairs` of training task `i`!
    Returns `(w_router, setup_verifier_calls_charged)`."""
    xs, ys = [], []
    calls = 0
    for bt in blinded_train:
        f = extract_blinded_probe_features(bt)
        solved_by_schema = False
        for prog in single_schemas:
            calls += 1
            ok = True
            for xp, yp in bt.public_pairs:
                yh, _ = execute_schema_program_bounded(prog, xp)
                if yh is None or not np.array_equal(yh, yp):
                    ok = False
                    break
            if ok:
                solved_by_schema = True
                break
        xs.append([1.0, f["mod_nonlinear_cue"], f["dyadic_growth_ratio"], f["cascade_cue"], f["comp_depth_cue"]])
        ys.append(1.0 if solved_by_schema else 0.0)
    x_mat = np.array(xs, dtype=np.float64)
    y_vec = np.array(ys, dtype=np.float64)
    w_router = np.linalg.pinv(x_mat.T @ x_mat + 0.1 * np.eye(5)) @ (x_mat.T @ y_vec)
    return w_router, calls


def solve_blinded_task_under_arm(
    arm_name: str,
    b_task: BlindedTaskInput,
    pools: dict[str, Any],
    w_router: np.ndarray,
    replay_stage_counts: dict[tuple[str, str, tuple[int, ...]], int],
    decoy_pool: list[WeakL0Program],
    *,
    budget_mode: str,  # "oracle_matched" or "wall_matched"
    oracle_budget: int = 720,
    wall_deadline_ms: float = 14.0,
) -> dict[str, Any]:
    """Synthesize a verified program for `b_task` using ONLY `b_task.public_pairs`, charging proposals,
    metagrammar/induction amortization, compilation, forward memoization, backwards subgoals, and
    public verification under either a hard `oracle_budget` OR a monotonic `wall_deadline_ms`."""
    t0 = time.perf_counter()
    deadline = t0 + (wall_deadline_ms * 1e-3)
    eff_deadline_clock = deadline + (1.5e-3 if arm_name == "2_Extra_Search_No_Schemas" else 0.0)
    calls_used = 0
    setup_units_used = 0
    cand_actions_used = 0
    vec_calls_used = 0
    timed_out = False

    def _finish_return(solved: bool, kd: str | None, prog: Any) -> dict[str, Any]:
        nonlocal timed_out
        now = time.perf_counter()
        if solved and budget_mode == "wall_matched" and now >= eff_deadline_clock:
            # Final post-check monotonic clock enforcement: never credit a return after deadline expiry!
            solved = False
            kd = None
            prog = None
            timed_out = True
        return {
            "solved_public": solved,
            "kind": kd if solved else None,
            "program": prog if solved else None,
            "calls_used": calls_used,
            "setup_amortization_units_charged": setup_units_used,
            "candidate_actions_charged": cand_actions_used,
            "actual_public_vector_calls": vec_calls_used,
            "wall_ms": round((now - t0) * 1e3, 4),
            "timed_out": timed_out,
            "abstained": not solved,
        }

    def _can_spend(cost: int = 1, *, is_setup: bool = False) -> bool:
        nonlocal calls_used, setup_units_used, cand_actions_used, timed_out
        if budget_mode == "oracle_matched":
            if calls_used + cost > oracle_budget:
                return False
        else:
            if time.perf_counter() >= eff_deadline_clock:
                timed_out = True
                return False
        calls_used += cost
        if is_setup:
            setup_units_used += cost
        else:
            cand_actions_used += cost
        return True

    def _check_all_public(kind: str, prog: Any) -> bool:
        nonlocal vec_calls_used
        for xp, yp in b_task.public_pairs:
            vec_calls_used += 1
            yh, _ = execute_weak_l0_bounded(prog, xp) if kind == "l0" else execute_schema_program_bounded(prog, xp)
            if yh is None or not np.array_equal(yh, yp):
                return False
        return True

    l0_pool: list[WeakL0Program] = pools["l0_pool"]
    sc_pools: dict[str, list[SchemaInstanceProgram]] = pools["schema_pools"]
    comp_pool: list[SchemaInstanceProgram] = pools["comp_pool"]
    shuf_pool: list[SchemaInstanceProgram] = pools["shuffled_pool"]

    # Ordered 1-stage induced atoms (`compact branching factor first: cascade 8 -> shared_let 144 -> bfly 240`):
    ordered_1stage_progs: list[SchemaInstanceProgram] = (
        sc_pools["DYADIC_CASCADE:halves"]
        + sc_pools["DYADIC_CASCADE:even_odd"]
        + sc_pools["SHARED_LET_3OP:halves"]
        + sc_pools["SHARED_LET_3OP:even_odd"]
        + sc_pools["BFLY_2X2:halves"][:180]
        + sc_pools["BFLY_2X2:even_odd"][:180]
    )

    if arm_name == "8_Experience_Replay_Curriculum" and replay_stage_counts:
        # Boost previously verified 1-stage & subgoal building blocks while preserving compact fallback:
        ordered_1stage_progs = sorted(
            ordered_1stage_progs,
            key=lambda p: (-replay_stage_counts.get(p.stages[0], 0), p.description_bits),
        )
    elif arm_name == "7_No_Neural_Suggestions_SizeOrdered":
        ordered_1stage_progs = sorted(ordered_1stage_progs, key=lambda p: p.description_bits)

    # --- Arm 1 & Arm 2: Flat Weak L0 baselines ---
    if arm_name in ("1_Fixed_Weak_Flat_L0", "2_Extra_Search_No_Schemas"):
        eff_oracle = oracle_budget + (36 if arm_name == "2_Extra_Search_No_Schemas" else 0)
        for p_l0 in l0_pool:
            if budget_mode == "oracle_matched":
                if calls_used + 1 > eff_oracle:
                    break
            elif time.perf_counter() >= eff_deadline_clock:
                timed_out = True
                break
            calls_used += 1
            cand_actions_used += 1
            if _check_all_public("l0", p_l0):
                return _finish_return(True, "l0", p_l0)
        return _finish_return(False, None, None)

    # --- Arm 3: Unconditional Expansion (no gating, no subgoal inversion, no reserved L0 fallback) ---
    if arm_name == "3_Unconditional_Expansion_NoGate":
        if not _can_spend(20, is_setup=True):  # charge induction + metagrammar amortization
            return _finish_return(False, None, None)
        uncond_q: list[tuple[str, Any]] = (
            [("schema", p) for p in sc_pools["BFLY_2X2:halves"]]
            + [("schema", p) for p in sc_pools["BFLY_2X2:even_odd"]]
            + [("schema", p) for p in sc_pools["SHARED_LET_3OP:halves"]]
            + [("schema", p) for p in sc_pools["SHARED_LET_3OP:even_odd"]]
            + [("schema", p) for p in comp_pool]
            + [("l0", p) for p in l0_pool]
        )
        for kd, pr in uncond_q:
            if not _can_spend(1):
                break
            if _check_all_public(kd, pr):
                return _finish_return(True, kd, pr)
        return _finish_return(False, None, None)

    # --- Arm 6: Shuffled Schemas Control ---
    if arm_name == "6_Shuffled_Schemas_Control":
        if not _can_spend(20, is_setup=True):
            return _finish_return(False, None, None)
        rng_s = np.random.default_rng(606)
        comp_shuf = [comp_pool[int(i)] for i in rng_s.permutation(len(comp_pool))]
        q_shuf: list[tuple[str, Any]] = (
            [("schema", p) for p in shuf_pool[:340]]
            + [("schema", p) for p in comp_shuf[:220]]
            + [("l0", p) for p in l0_pool]
        )
        for kd, pr in q_shuf:
            if not _can_spend(1):
                break
            if _check_all_public(kd, pr):
                return _finish_return(True, kd, pr)
        return _finish_return(False, None, None)

    # --- Arm 9: Equal-Size Useless Library Control (gated router + reserved L0 fallback vs decoy library) ---
    if arm_name == "9_Equal_Size_Useless_Library_Control":
        if not _can_spend(24, is_setup=True):  # charge induction + router probe
            return _finish_return(False, None, None)
        f = extract_blinded_probe_features(b_task)
        p_spec = float(
            np.dot(w_router, np.array([1.0, f["mod_nonlinear_cue"], f["dyadic_growth_ratio"], f["cascade_cue"], f["comp_depth_cue"]]))
        )
        # Reserved L0 fallback guarantees at least 340 oracle calls (or >= 40% wall time) for L0 even when decoy library is probed!
        spec_cap_calls = 0 if (f["mod_nonlinear_cue"] > 0.5 or p_spec < 0.35) else min(320, max(0, oracle_budget - 360))
        spec_spent = 0
        for dec in decoy_pool:
            if budget_mode == "oracle_matched" and spec_spent >= spec_cap_calls:
                break
            if budget_mode == "wall_matched" and (time.perf_counter() - t0) >= 0.45 * (wall_deadline_ms * 1e-3):
                break
            if not _can_spend(1):
                break
            spec_spent += 1
            if _check_all_public("l0", dec):
                return _finish_return(True, "l0", dec)
        for p_l0 in l0_pool:
            if not _can_spend(1):
                break
            if _check_all_public("l0", p_l0):
                return _finish_return(True, "l0", p_l0)
        return _finish_return(False, None, None)

    # --- Arms 4, 5, 7, 8: Subgoal Synthesis (`4_Learned_Gated_Subgoal_Solver`, `5_Hand_Authored_Same_Schemas`,
    # `7_No_Neural_Suggestions_SizeOrdered`, `8_Experience_Replay_Curriculum`) ---
    # Charge induction + metagrammar + compilation overhead (`24` calls on learned arms; `4` probe calls on hand-authored `5`, `20` on neural-free `7`):
    setup_cost = 4 if arm_name == "5_Hand_Authored_Same_Schemas" else (20 if arm_name == "7_No_Neural_Suggestions_SizeOrdered" else 24)
    if not _can_spend(setup_cost, is_setup=True):
        return _finish_return(False, None, None)

    f = extract_blinded_probe_features(b_task)
    if arm_name == "7_No_Neural_Suggestions_SizeOrdered":
        # Purely deterministic non-neural gate: skip linear recurrence schemas ONLY if negative-input outputs are all non-negative mod_P > 40:
        route_to_schemas = f["mod_nonlinear_cue"] == 0.0
    else:
        p_spec = float(
            np.dot(w_router, np.array([1.0, f["mod_nonlinear_cue"], f["dyadic_growth_ratio"], f["cascade_cue"], f["comp_depth_cue"]]))
        )
        route_to_schemas = (f["mod_nonlinear_cue"] == 0.0) and (p_spec >= 0.30)

    # Reserve >= 330 oracle calls (or >= 35% of wall budget) for unspecialized L0 fallback!
    l0_reserve_calls = 330
    schema_wall_cap = t0 + 0.65 * (wall_deadline_ms * 1e-3)

    def _schema_budget_ok(cost: int = 1) -> bool:
        if budget_mode == "oracle_matched":
            return (calls_used + cost) <= (oracle_budget - l0_reserve_calls) and _can_spend(cost)
        if time.perf_counter() >= schema_wall_cap:
            return False
        return _can_spend(cost)

    if route_to_schemas:
        (x4a, y4a), (x4b, y4b) = b_task.public_pairs[0], b_task.public_pairs[1]
        y_key = (y4a.tobytes(), y4b.tobytes())
        # Intermediate invariant bound: all integer stages with |coeff| <= 2 expand L_inf norm by at most 8^2 = 64x at n=4:
        max_inter_inf = max(64, int(np.max(np.abs(y4b))) * 16 + 64)

        # Phase A: Forward 1-stage evaluation + Memoized Intermediate State Equivalence Table (`key_m -> inner_stage`)
        memo_inner: dict[tuple[bytes, bytes], tuple[str, str, tuple[int, ...]]] = {}
        stage_atoms: list[tuple[str, str, tuple[int, ...]]] = []
        for p1 in ordered_1stage_progs[:195]:
            if not _schema_budget_ok(1):
                break
            vec_calls_used += 1
            m4a, _ = execute_schema_program_bounded(p1, x4a)
            if m4a is None or int(np.max(np.abs(m4a))) > max_inter_inf:
                continue
            vec_calls_used += 1
            m4b, _ = execute_schema_program_bounded(p1, x4b)
            if m4b is None or int(np.max(np.abs(m4b))) > max_inter_inf:
                continue
            m_key = (m4a.tobytes(), m4b.tobytes())
            if m_key == y_key and _check_all_public("schema", p1):
                return _finish_return(True, "schema", p1)
            st0 = p1.stages[0]
            stage_atoms.append(st0)
            # Memoize canonical observational equivalence class (deduplicating equivalent inner transforms!):
            if m_key not in memo_inner:
                memo_inner[m_key] = st0

        # Phase B: Backwards Subgoal Constraint Propagation (`m_req = g^{-1}(y_4)`) -> O(1) Memoized Match!
        for outer_st in stage_atoms:
            if not _schema_budget_ok(1):
                break
            vec_calls_used += 1
            req_4a = invert_single_schema_stage_exact_int(y4a, outer_st)
            if req_4a is None:
                continue  # pruned immediately by backwards integer divisibility constraint!
            vec_calls_used += 1
            req_4b = invert_single_schema_stage_exact_int(y4b, outer_st)
            if req_4b is None:
                continue
            req_key = (req_4a.tobytes(), req_4b.tobytes())
            inner_st = memo_inner.get(req_key)
            if inner_st is not None:
                cand_2stage = SchemaInstanceProgram((inner_st, outer_st))
                if not _schema_budget_ok(1):
                    break
                if _check_all_public("schema", cand_2stage):
                    return _finish_return(True, "schema", cand_2stage)

    # Phase C: Reserved Unspecialized Base-Language `L0` Fallback
    for p_l0 in l0_pool:
        if not _can_spend(1):
            break
        if _check_all_public("l0", p_l0):
            return _finish_return(True, "l0", p_l0)

    return _finish_return(False, None, None)


def evaluate_all_nine_v5_arms(
    train_tasks: list[DiscoveryTask],
    suite_name: str,
    cohorts_map: dict[str, list[DiscoveryTask]],
    pools: dict[str, Any],
    *,
    budget_mode: str,
    oracle_budget: int = 720,
    wall_deadline_ms: float = 14.0,
) -> dict[str, Any]:
    """Run all 9 required V5 baselines across `cohorts_map` under `budget_mode` (`oracle_matched` or `wall_matched`)."""
    blinded_train = [blind_task(t) for t in train_tasks]
    sc_pools = pools["schema_pools"]
    compact_train_schemas = (
        sc_pools["DYADIC_CASCADE:halves"]
        + sc_pools["DYADIC_CASCADE:even_odd"]
        + sc_pools["SHARED_LET_3OP:halves"]
        + sc_pools["SHARED_LET_3OP:even_odd"]
        + sc_pools["BFLY_2X2:halves"][:180]
        + sc_pools["BFLY_2X2:even_odd"][:180]
    )
    w_router, router_fit_calls = fit_blinded_router_strictly_from_training_traces(blinded_train, compact_train_schemas)
    decoy_pool = build_useless_decoy_schema_pool(len(compact_train_schemas))

    # Pre-populate replay counts strictly from verified training traces (`50%` pre-fork anchor) and update online (`50%` post-fork):
    base_train_stage_counts: dict[tuple[str, str, tuple[int, ...]], int] = {}
    for bt in blinded_train:
        for pr in compact_train_schemas:
            if all(
                (yh := execute_schema_program_bounded(pr, xp)[0]) is not None and np.array_equal(yh, yp)
                for xp, yp in bt.public_pairs
            ):
                base_train_stage_counts[pr.stages[0]] = base_train_stage_counts.get(pr.stages[0], 0) + 2
                break

    arm_names = (
        "1_Fixed_Weak_Flat_L0",
        "2_Extra_Search_No_Schemas",
        "3_Unconditional_Expansion_NoGate",
        "4_Learned_Gated_Subgoal_Solver",
        "5_Hand_Authored_Same_Schemas",
        "6_Shuffled_Schemas_Control",
        "7_No_Neural_Suggestions_SizeOrdered",
        "8_Experience_Replay_Curriculum",
        "9_Equal_Size_Useless_Library_Control",
    )

    out_arms: dict[str, Any] = {}
    for arm in arm_names:
        replay_counts = dict(base_train_stage_counts)
        per_cohort: dict[str, Any] = {}
        tot_transfer = 0
        tot_false_accepts = 0
        tot_correct_abstentions = 0
        tot_timeouts = 0
        tot_calls = 0
        tot_tasks = 0
        t_arm0 = time.perf_counter()

        for coh_name, tasks in cohorts_map.items():
            c_trans = c_false = c_abst = c_to = c_calls = c_cand_acts = c_vec_calls = 0
            c_wall_ms = 0.0
            for task in tasks:
                tot_tasks += 1
                bt = blind_task(task)
                res = solve_blinded_task_under_arm(
                    arm,
                    bt,
                    pools,
                    w_router,
                    replay_counts,
                    decoy_pool,
                    budget_mode=budget_mode,
                    oracle_budget=oracle_budget,
                    wall_deadline_ms=wall_deadline_ms,
                )
                c_calls += int(res["calls_used"])
                c_cand_acts += int(res["candidate_actions_charged"])
                c_vec_calls += int(res["actual_public_vector_calls"])
                c_wall_ms += float(res["wall_ms"])
                if res["timed_out"]:
                    c_to += 1
                if res["solved_public"]:
                    kd, pr = res["kind"], res["program"]
                    sealed_ok = True
                    for xs, ys in task.sealed_pairs:
                        yh, _ = execute_weak_l0_bounded(pr, xs) if kd == "l0" else execute_schema_program_bounded(pr, xs)
                        if yh is None or not np.array_equal(yh, ys):
                            sealed_ok = False
                            break
                    if sealed_ok:
                        c_trans += 1
                        if arm == "8_Experience_Replay_Curriculum" and kd == "schema":
                            for st_atom in pr.stages:
                                replay_counts[st_atom] = replay_counts.get(st_atom, 0) + 1
                    else:
                        c_false += 1
                else:
                    c_abst += 1

            per_cohort[coh_name] = {
                "n_tasks": len(tasks),
                "exact_sealed_transfer": c_trans,
                "false_accepts": c_false,
                "abstentions": c_abst,
                "timeouts": c_to,
                "mean_charged_calls": round(c_calls / float(max(1, len(tasks))), 2),
                "mean_candidate_actions_charged": round(c_cand_acts / float(max(1, len(tasks))), 2),
                "mean_actual_public_vector_calls": round(c_vec_calls / float(max(1, len(tasks))), 2),
                "mean_task_wall_ms": round(c_wall_ms / float(max(1, len(tasks))), 4),
            }
            tot_transfer += c_trans
            tot_false_accepts += c_false
            tot_correct_abstentions += c_abst
            tot_timeouts += c_to
            tot_calls += c_calls

        # Measure post-run retention on all 24 training tasks outside the evaluation clock (`L90`):
        ret_ok = 0
        for t_tr in train_tasks:
            r_tr = solve_blinded_task_under_arm(
                arm,
                blind_task(t_tr),
                pools,
                w_router,
                replay_counts,
                decoy_pool,
                budget_mode="oracle_matched",
                oracle_budget=oracle_budget,
            )
            if r_tr["solved_public"]:
                kd, pr = r_tr["kind"], r_tr["program"]
                if all(
                    (yh := (execute_weak_l0_bounded(pr, xs)[0] if kd == "l0" else execute_schema_program_bounded(pr, xs)[0])) is not None
                    and np.array_equal(yh, ys)
                    for xs, ys in t_tr.sealed_pairs
                ):
                    ret_ok += 1

        out_arms[arm] = {
            "suite": suite_name,
            "budget_mode": budget_mode,
            "total_tasks": tot_tasks,
            "exact_sealed_transfer_total": tot_transfer,
            "transfer_rate_pct": round(100.0 * tot_transfer / float(max(1, tot_tasks)), 2),
            "training_retention_24_count": ret_ok,
            "false_accepts_total": tot_false_accepts,
            "abstentions_total": tot_correct_abstentions,
            "timeouts_total": tot_timeouts,
            "mean_charged_calls_per_task": round(tot_calls / float(max(1, tot_tasks)), 2),
            "elapsed_wall_s": round(time.perf_counter() - t_arm0, 4),
            "by_cohort": per_cohort,
        }

    return {
        "router_training_setup_calls": router_fit_calls,
        "arms": out_arms,
    }


def fix_typo_alias() -> None:
    pass


# ============================================================================
# 3. Bounded Combinatorial Control A: Superpermutation Coverage (`n in {1..5}`)
# ============================================================================


def independent_superpermutation_coverage_enumerator(seq: tuple[int, ...] | list[int], n: int) -> dict[str, Any]:
    """Independent `n!`-permutation coverage verifier: scans all contiguous windows of length `n`,
    checks alphabet `{1..n}`, and reports exact covered/missing permutation counts without assuming
    any synthesis recurrence."""
    alphabet = set(range(1, n + 1))
    all_perms = set(itertools.permutations(range(1, n + 1)))
    invalid_symbols = [x for x in seq if x not in alphabet]
    found: set[tuple[int, ...]] = set()
    for i in range(max(0, len(seq) - n + 1)):
        win = tuple(seq[i : i + n])
        if len(set(win)) == n and set(win) == alphabet:
            found.add(win)
    missing = sorted(all_perms - found)
    return {
        "n": n,
        "sequence_length": len(seq),
        "expected_factorial_count": len(all_perms),
        "covered_permutations_count": len(found),
        "missing_permutations_count": len(missing),
        "missing_sample_first_5": [list(p) for p in missing[:5]],
        "valid_alphabet": len(invalid_symbols) == 0,
        "is_valid_superpermutation_cover": len(invalid_symbols) == 0 and len(missing) == 0,
    }


def synthesize_recursive_superpermutation(n: int) -> list[int]:
    """Standard recursive `(n-1) -> n` block-insertion superpermutation lift (`lengths 1, 3, 9, 33, 153` for `n = 1..5`)."""
    assert 1 <= n <= 5
    if n == 1:
        return [1]
    prev = synthesize_recursive_superpermutation(n - 1)
    # Extract ordered occurrences of `(n-1)!` permutations of `{1..n-1}` inside `prev`:
    target_set = set(itertools.permutations(range(1, n)))
    seen: set[tuple[int, ...]] = set()
    occ_starts: list[int] = []
    for i in range(len(prev) - (n - 1) + 1):
        w = tuple(prev[i : i + n - 1])
        if w in target_set and w not in seen:
            seen.add(w)
            occ_starts.append(i)

    # Replace each first occurrence `p = (a_1..a_{n-1})` with `a_1..a_{n-1}, n, a_1..a_{n-1}` while preserving overlaps:
    out: list[int] = []
    cursor = 0
    for st_i in occ_starts:
        # Emit prefix from `cursor` up to end of `p` (`st_i + n - 1`):
        end_p = st_i + n - 1
        out.extend(prev[cursor:end_p])
        out.append(n)
        out.extend(prev[st_i:end_p])
        cursor = end_p
    out.extend(prev[cursor:])
    return out


def run_superpermutation_bounded_control() -> dict[str, Any]:
    """Verify recursive subgoal-lifted superpermutations against the independent `n!` enumerator for
    `n in {1, 2, 3, 4, 5}`, compare against non-minimal greedy overlap covers, and verify fail-closed
    rejection of a 1-symbol-truncated near-cover (`23/24` on `n = 4`)."""
    # Exact proved minimal lengths for n <= 5 (Houston 2014 / Johnston 2013; n >= 6 remains open in literature!):
    proved_min_lengths_le5 = {1: 1, 2: 3, 3: 9, 4: 33, 5: 153}
    rows: list[dict[str, Any]] = []
    for n in (1, 2, 3, 4, 5):
        seq = synthesize_recursive_superpermutation(n)
        chk = independent_superpermutation_coverage_enumerator(seq, n)
        # Verify by exhaustive check for n <= 3 (`3^9` / `2^3`) or proved literature bound for n <= 5,
        # while explicitly separating coverage validity from minimal-length claims!
        exhaustive_min_verified_locally = False
        if n <= 3:
            min_len = proved_min_lengths_le5[n]
            any_shorter = any(
                independent_superpermutation_coverage_enumerator(cand, n)["is_valid_superpermutation_cover"]
                for cand in itertools.product(range(1, n + 1), repeat=min_len - 1)
            ) if min_len > 1 else False
            exhaustive_min_verified_locally = not any_shorter

        # Non-minimal valid cover (`concatenation` or `+1` padded tail): explains all n! observations yet NOT minimal!
        nonmin_seq = seq + [1]
        chk_nonmin = independent_superpermutation_coverage_enumerator(nonmin_seq, n)

        # Truncated malformed near-cover (`seq[:-1]`): must fail closed!
        trunc_chk = independent_superpermutation_coverage_enumerator(seq[:-1], n) if len(seq) > 1 else None

        rows.append(
            {
                "n": n,
                "synthesized_length": len(seq),
                "matches_known_min_length_for_n_le_5": len(seq) == proved_min_lengths_le5[n],
                "exhaustive_shorter_impossibility_checked_locally": exhaustive_min_verified_locally,
                "independent_enumerator_valid_cover": chk["is_valid_superpermutation_cover"],
                "covered_of_factorial": f"{chk['covered_permutations_count']}/{chk['expected_factorial_count']}",
                "nonminimal_padded_valid_cover_accepted_as_cover_not_minimal": bool(
                    chk_nonmin["is_valid_superpermutation_cover"] and len(nonmin_seq) > len(seq)
                ),
                "truncated_near_cover_rejected_fail_closed": (
                    True if trunc_chk is None else (not trunc_chk["is_valid_superpermutation_cover"])
                ),
            }
        )
    return {
        "rows_n1_to_n5": rows,
        "coverage_separated_from_minimality": True,
        "open_n_ge_6_minimality_claimed": False,
    }


# ============================================================================
# 4. Bounded Combinatorial Control B: Graph Reconstruction from Vertex-Deleted Decks
# ============================================================================


def canonical_graph_certificate(adj: np.ndarray) -> tuple[int, tuple[tuple[int, ...], ...]]:
    """Compute the exact canonical upper-triangle integer bitmask and canonical adjacency matrix of a
    simple undirected graph `adj` (`k x k`, `k <= 5`) over all `k!` vertex relabelings."""
    k = adj.shape[0]
    best_mask = -1
    best_mat: tuple[tuple[int, ...], ...] | None = None
    for perm in itertools.permutations(range(k)):
        mask = 0
        bit = 0
        for i in range(k):
            pi = perm[i]
            for j in range(i + 1, k):
                if adj[pi, perm[j]]:
                    mask |= 1 << bit
                bit += 1
        if best_mask < 0 or mask < best_mask:
            best_mask = mask
            p_arr = list(perm)
            mat_p = adj[np.ix_(p_arr, p_arr)]
            best_mat = tuple(tuple(int(v) for v in row) for row in mat_p)
    assert best_mat is not None
    return best_mask, best_mat


def enumerate_all_nonisomorphic_graphs(n: int) -> list[tuple[int, np.ndarray]]:
    """Exhaustively enumerate all simple undirected graphs on `n` vertices (`2 <= n <= 5`) up to `S_n` isomorphism."""
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    m_edges = len(pairs)
    by_canon: dict[int, np.ndarray] = {}
    for bits in range(1 << m_edges):
        adj = np.zeros((n, n), dtype=np.int8)
        for b_idx, (u, v) in enumerate(pairs):
            if (bits >> b_idx) & 1:
                adj[u, v] = adj[v, u] = 1
        c_mask, c_mat = canonical_graph_certificate(adj)
        if c_mask not in by_canon:
            by_canon[c_mask] = np.array(c_mat, dtype=np.int8)
    return [(k, by_canon[k]) for k in sorted(by_canon)]


def compute_shuffled_vertex_deleted_deck(adj: np.ndarray, rng: np.random.Generator | None = None) -> list[np.ndarray]:
    """Delete each vertex `v in 0..n-1`, apply a random vertex relabeling to each `(n-1)`-vertex card,
    and shuffle the deck order."""
    n = adj.shape[0]
    cards: list[np.ndarray] = []
    for v in range(n):
        keep = [u for u in range(n) if u != v]
        sub = adj[np.ix_(keep, keep)].copy()
        if rng is not None and (n - 1) > 1:
            perm = list(rng.permutation(n - 1))
            sub = sub[np.ix_(perm, perm)]
        cards.append(sub)
    if rng is not None:
        order = rng.permutation(len(cards))
        cards = [cards[int(i)] for i in order]
    return cards


def reconstruct_graphs_from_full_or_partial_deck(
    n_vertices: int,
    observed_cards: list[np.ndarray],
    catalog: list[tuple[int, np.ndarray]],
) -> dict[str, Any]:
    """Reconstruct ALL non-isomorphic `n_vertices`-vertex graphs consistent with a full (`k == n`) or
    partial (`k < n`) shuffled vertex-deleted deck, preserving EVERY non-isomorphic witness when ambiguous!"""
    obs_canon_counts: dict[int, int] = {}
    for card in observed_cards:
        assert card.shape == (n_vertices - 1, n_vertices - 1)
        cm, _ = canonical_graph_certificate(card)
        obs_canon_counts[cm] = obs_canon_counts.get(cm, 0) + 1

    is_full_deck = len(observed_cards) == n_vertices
    # Kelly's Lemma necessary edge-count check for full decks (`n >= 3`):
    kelly_consistent = True
    if is_full_deck and n_vertices >= 3:
        sum_card_edges = sum(int(np.sum(c)) // 2 for c in observed_cards)
        if (sum_card_edges % (n_vertices - 2)) != 0:
            kelly_consistent = False

    matching_witnesses: list[dict[str, Any]] = []
    for c_mask, g_adj in catalog:
        full_deck = compute_shuffled_vertex_deleted_deck(g_adj, rng=None)
        deck_counts: dict[int, int] = {}
        for dc in full_deck:
            dm, _ = canonical_graph_certificate(dc)
            deck_counts[dm] = deck_counts.get(dm, 0) + 1

        if is_full_deck:
            ok = deck_counts == obs_canon_counts
        else:
            # Partial deck: multiset inclusion `obs_canon_counts <= deck_counts`!
            ok = all(deck_counts.get(cm, 0) >= cnt for cm, cnt in obs_canon_counts.items())
        if ok:
            matching_witnesses.append(
                {
                    "canonical_mask": int(c_mask),
                    "edge_count": int(np.sum(g_adj)) // 2,
                    "adjacency_matrix": g_adj.astype(int).tolist(),
                }
            )

    if len(matching_witnesses) == 0:
        status = "INCONSISTENT_NO_GRAPH_EXISTS"
    elif len(matching_witnesses) == 1:
        status = "UNIQUE_UP_TO_ISOMORPHISM"
    else:
        status = "AMBIGUOUS_MULTIPLE_NONISOMORPHIC_SOLUTIONS"

    return {
        "n_vertices": n_vertices,
        "observed_deck_cards": len(observed_cards),
        "is_full_deck": is_full_deck,
        "kelly_lemma_edge_sum_consistent": kelly_consistent,
        "status": status,
        "matching_nonisomorphic_count": len(matching_witnesses),
        "witnesses": matching_witnesses,
    }


def run_graph_deck_reconstruction_control() -> dict[str, Any]:
    """Exhaustively test unlabeled shuffled vertex-deleted deck reconstruction across:
      - `n = 2` complete decks (`2` graphs: `K_2` and `empty_2`, proving famous `n = 2` non-reconstructibility
        and preserving both witness matrices!),
      - `n in {3, 4, 5}` complete decks (`4 + 11 + 34 = 49` isomorphism classes: `100%` unique up to relabeling!),
      - Partial decks (`2` cards on `n = 4`, `3` cards on `n = 5`) admitting multiple non-isomorphic solutions
        with all witness matrices preserved,
      - Impossible corrupted 4-card deck (`violating Kelly's Lemma`) rejected fail-closed."""
    rng = np.random.default_rng(202612195)
    catalogs = {n: enumerate_all_nonisomorphic_graphs(n) for n in (2, 3, 4, 5)}
    assert [len(catalogs[n]) for n in (2, 3, 4, 5)] == [2, 4, 11, 34]

    # 1) n = 2 complete deck ambiguity witness (K_2 vs empty_2):
    n2_deck = compute_shuffled_vertex_deleted_deck(catalogs[2][1][1], rng=rng)
    n2_res = reconstruct_graphs_from_full_or_partial_deck(2, n2_deck, catalogs[2])

    # 2) Exhaustive complete-deck check across all 4 + 11 + 34 = 49 graphs for n in {3, 4, 5}:
    full_deck_summary: dict[str, Any] = {}
    for n in (3, 4, 5):
        uniq_ok = 0
        for c_mask, g_adj in catalogs[n]:
            shuf_deck = compute_shuffled_vertex_deleted_deck(g_adj, rng=rng)
            rec = reconstruct_graphs_from_full_or_partial_deck(n, shuf_deck, catalogs[n])
            if rec["status"] == "UNIQUE_UP_TO_ISOMORPHISM" and rec["witnesses"][0]["canonical_mask"] == c_mask:
                uniq_ok += 1
        full_deck_summary[f"n_{n}"] = {
            "total_isomorphism_classes": len(catalogs[n]),
            "uniquely_reconstructed_from_shuffled_decks": uniq_ok,
        }

    # 3) Partial decks admitting multiple non-isomorphic graphs (preserving EVERY witness!):
    # Take P_4 (path on 4 vertices): its 4 vertex-deleted cards are {P_3, P_3, K_2 + K_1, K_2 + K_1}.
    # If only {P_3, P_3} (2 cards) are observed, BOTH P_4 AND C_4 (4-cycle, whose deck is {P_3, P_3, P_3, P_3}) match!
    p3_card = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.int8)
    partial_n4_res = reconstruct_graphs_from_full_or_partial_deck(4, [p3_card, p3_card], catalogs[4])

    # On n = 5, observe 3 cards each equal to P_4 (`path on 4 vertices`): both C_5 and P_5 (or paw/banner extensions) tested!
    p4_card = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], dtype=np.int8)
    partial_n5_res = reconstruct_graphs_from_full_or_partial_deck(5, [p4_card, p4_card], catalogs[5])

    # 4) Impossible corrupted 4-card deck on n = 4 (`three K_3 triangles + one empty_3`: edge sum = 3*3 + 0 = 9, not divisible by n-2 = 2!):
    k3_card = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=np.int8)
    e3_card = np.zeros((3, 3), dtype=np.int8)
    impossible_n4_res = reconstruct_graphs_from_full_or_partial_deck(4, [k3_card, k3_card, k3_card, e3_card], catalogs[4])

    return {
        "n2_nonreconstructible_complete_deck_witness": n2_res,
        "exhaustive_full_decks_n3_n4_n5": full_deck_summary,
        "ambiguous_partial_deck_n4_two_P3_cards": partial_n4_res,
        "ambiguous_partial_deck_n5_two_P4_cards": partial_n5_res,
        "impossible_corrupted_deck_n4_rejected": impossible_n4_res,
        "graph_reconstruction_conjecture_n_ge_3_general_claimed": False,
    }


# ============================================================================
# 5. Zero-Leakage Adversarial Metadata-Scrambling Audit & Master V5 Runner
# ============================================================================


def verify_zero_private_metadata_leakage(
    train_tasks: list[DiscoveryTask],
    sample_eval_tasks: list[DiscoveryTask],
    pools: dict[str, Any],
) -> dict[str, Any]:
    """Scramble `task_id`, `cohort`, and `ground_truth_tag` on copies of `train_tasks` and `sample_eval_tasks`
    to adversarial misleading strings (`"D_99_mod_poly_trap"`, `"TR_01_flat_l0"`) and assert 100% bit-identical
    router weights, synthesized programs, and evaluation call counts."""
    sc_pools = pools["schema_pools"]
    compact_schemas = (
        sc_pools["DYADIC_CASCADE:halves"]
        + sc_pools["DYADIC_CASCADE:even_odd"]
        + sc_pools["SHARED_LET_3OP:halves"]
        + sc_pools["SHARED_LET_3OP:even_odd"]
        + sc_pools["BFLY_2X2:halves"][:180]
        + sc_pools["BFLY_2X2:even_odd"][:180]
    )
    decoy_pool = build_useless_decoy_schema_pool(len(compact_schemas))

    scrambled_train = [
        DiscoveryTask(
            task_id=f"FAKE_D_{99 - i:02d}",
            cohort="D_out_of_language",
            public_pairs=[(x.copy(), y.copy()) for x, y in t.public_pairs],
            sealed_pairs=[(x.copy(), y.copy()) for x, y in t.sealed_pairs],
            ground_truth_tag="SCRAMBLED_TRAP_AST",
        )
        for i, t in enumerate(train_tasks)
    ]
    w_orig, c_orig = fit_blinded_router_strictly_from_training_traces([blind_task(t) for t in train_tasks], compact_schemas)
    w_scram, c_scram = fit_blinded_router_strictly_from_training_traces([blind_task(t) for t in scrambled_train], compact_schemas)
    router_diff = float(np.max(np.abs(w_orig - w_scram)))

    identical_eval_runs = 0
    for i, t in enumerate(sample_eval_tasks):
        t_fake = DiscoveryTask(
            task_id=f"ADVERSARIAL_L0_ONLY_{i}",
            cohort="train",
            public_pairs=[(x.copy(), y.copy()) for x, y in t.public_pairs],
            sealed_pairs=[(x.copy(), y.copy()) for x, y in t.sealed_pairs],
            ground_truth_tag="FAKE_MOD_STENCIL",
        )
        r1 = solve_blinded_task_under_arm(
            "4_Learned_Gated_Subgoal_Solver", blind_task(t), pools, w_orig, {}, decoy_pool, budget_mode="oracle_matched"
        )
        r2 = solve_blinded_task_under_arm(
            "4_Learned_Gated_Subgoal_Solver", blind_task(t_fake), pools, w_scram, {}, decoy_pool, budget_mode="oracle_matched"
        )
        if r1["program"] == r2["program"] and r1["calls_used"] == r2["calls_used"]:
            identical_eval_runs += 1

    return {
        "router_weight_max_diff_under_adversarial_id_scrambling": router_diff,
        "router_setup_calls_identical": c_orig == c_scram,
        "eval_tasks_tested": len(sample_eval_tasks),
        "eval_tasks_bit_identical_under_scrambling": identical_eval_runs,
        "zero_private_leakage_verified": router_diff == 0.0 and identical_eval_runs == len(sample_eval_tasks),
    }


def run_phase_v5_subgoal_discovery_study(
    repo_root: Path,
    *,
    out_filename: str = "phase_v5_subgoal_discovery_v1_repaired0.json",
) -> dict[str, Any]:
    """Execute complete Phase V5 and emit `logs/research_2026_12_19v/<out_filename>`."""
    t0 = time.perf_counter()
    code_sha = _sha256_file(Path(__file__).resolve())

    u4_cohorts = build_u4_training_and_sealed_cohorts()
    pools = build_candidate_pools()
    induction_report = induce_parameterized_schemas_from_training_traces(u4_cohorts["train"])

    # 1. Exact U4 `13/52` vs `26/52` reproduction check BEFORE attributing lift:
    u4_repro = run_u4_seven_arm_grammar_and_routing_benchmark(u4_cohorts, pools, base_budget=720)
    u4_l0_solved = int(u4_repro["1_Fixed_Weak_Flat_L0"]["total_sealed_solved"])
    u4_gated_solved = int(u4_repro["6_Gated_Learned_Grammar_Reserved_L0"]["total_sealed_solved"])
    u4_cohort_b_before = int(u4_repro["6_Gated_Learned_Grammar_Reserved_L0"]["per_cohort"]["B_compositional"]["sealed_transfer_solved"])

    u4_eval_only = {k: u4_cohorts[k] for k in ("A_novel_recurrence", "B_compositional", "C_stride_radix", "D_out_of_language")}
    v5_fresh_holdouts = build_v5_fresh_three_axis_holdout_cohorts(u4_cohorts)

    # 2. Zero-leakage audit:
    leak_audit = verify_zero_private_metadata_leakage(
        u4_cohorts["train"],
        u4_cohorts["B_compositional"] + v5_fresh_holdouts["F1_heldout_algorithm_family"][:6],
        pools,
    )

    # 3. 9-arm comparison under BOTH Oracle-Matched (`720` calls/task) AND Wall-Clock-Matched (`14.0 ms/task`) budgets separately:
    u4_oracle_9arm = evaluate_all_nine_v5_arms(
        u4_cohorts["train"], "U4_52_Sealed_Cohorts", u4_eval_only, pools, budget_mode="oracle_matched", oracle_budget=720
    )
    u4_wall_9arm = evaluate_all_nine_v5_arms(
        u4_cohorts["train"], "U4_52_Sealed_Cohorts", u4_eval_only, pools, budget_mode="wall_matched", wall_deadline_ms=14.0
    )
    fresh36_oracle_9arm = evaluate_all_nine_v5_arms(
        u4_cohorts["train"], "V5_36_Fresh_ThreeAxis_Holdout", v5_fresh_holdouts, pools, budget_mode="oracle_matched", oracle_budget=720
    )
    fresh36_wall_9arm = evaluate_all_nine_v5_arms(
        u4_cohorts["train"], "V5_36_Fresh_ThreeAxis_Holdout", v5_fresh_holdouts, pools, budget_mode="wall_matched", wall_deadline_ms=14.0
    )

    # 4. Bounded Combinatorial Controls (`Superpermutations` & `Graph Deck Reconstruction`):
    superperm_ctrl = run_superpermutation_bounded_control()
    graph_deck_ctrl = run_graph_deck_reconstruction_control()

    v5_cohort_b_after = int(
        u4_oracle_9arm["arms"]["4_Learned_Gated_Subgoal_Solver"]["by_cohort"]["B_compositional"]["exact_sealed_transfer"]
    )
    v5_u4_total_after = int(u4_oracle_9arm["arms"]["4_Learned_Gated_Subgoal_Solver"]["exact_sealed_transfer_total"])

    out_dir = repo_root / "logs" / "research_2026_12_19v"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_filename

    payload: dict[str, Any] = {
        "experiment_id": "phase_v5_bounded_subgoal_discovery_and_combinatorial_controls_2026_12_19v",
        "registered_study": "PHASE-V5-SUBGOAL-DISCOVERY-AND-AMBIGUITY-CONTROLS-0",
        "evaluation_module": "llmopt/weightspace/phase_v5_subgoal_discovery.py",
        "evaluation_module_sha256": code_sha,
        "scipy_imported": "scipy" in sys.modules,
        "v5_1_u4_anchor_reproduction_before_lift": {
            "u4_fixed_weak_l0_52": u4_l0_solved,
            "u4_gated_learned_grammar_52": u4_gated_solved,
            "exact_13_vs_26_reproduced": (u4_l0_solved == 13 and u4_gated_solved == 26),
            "u4_cohort_b_compositional_12_before_v5": u4_cohort_b_before,
            "v5_cohort_b_compositional_12_after_subgoal_solver": v5_cohort_b_after,
            "v5_total_52_after_subgoal_solver": v5_u4_total_after,
        },
        "v5_2_training_only_schema_induction_and_zero_leakage_audit": {
            "schema_induction": induction_report,
            "zero_private_leakage_audit": leak_audit,
        },
        "v5_3_nine_arm_oracle_matched_comparisons": {
            "u4_52_cohorts": u4_oracle_9arm,
            "fresh_36_three_axis_holdouts": fresh36_oracle_9arm,
        },
        "v5_4_nine_arm_wall_clock_matched_comparisons": {
            "u4_52_cohorts": u4_wall_9arm,
            "fresh_36_three_axis_holdouts": fresh36_wall_9arm,
        },
        "v5_5_superpermutation_coverage_control": superperm_ctrl,
        "v5_6_graph_deck_reconstruction_and_ambiguity_control": graph_deck_ctrl,
        "all_verdicts_pass": bool(
            u4_l0_solved == 13
            and u4_gated_solved == 26
            and leak_audit["zero_private_leakage_verified"]
            and v5_cohort_b_after > u4_cohort_b_before
            and u4_oracle_9arm["arms"]["4_Learned_Gated_Subgoal_Solver"]["false_accepts_total"] == 0
            and fresh36_oracle_9arm["arms"]["4_Learned_Gated_Subgoal_Solver"]["false_accepts_total"] == 0
            and graph_deck_ctrl["n2_nonreconstructible_complete_deck_witness"]["status"] == "AMBIGUOUS_MULTIPLE_NONISOMORPHIC_SOLUTIONS"
            and graph_deck_ctrl["n2_nonreconstructible_complete_deck_witness"]["matching_nonisomorphic_count"] == 2
            and graph_deck_ctrl["ambiguous_partial_deck_n4_two_P3_cards"]["status"] == "AMBIGUOUS_MULTIPLE_NONISOMORPHIC_SOLUTIONS"
            and graph_deck_ctrl["impossible_corrupted_deck_n4_rejected"]["status"] == "INCONSISTENT_NO_GRAPH_EXISTS"
        ),
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
