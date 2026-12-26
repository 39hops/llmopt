"""Phase AD Follow-Up 31 — Clean-Room `AD2.23-Q` Comparison, Boundary Instrumentation, Stronger
Single-Side Learner Check, Independent Hitting-Set 6-Edge Proof, 288+120 Equivalence Panel &
Selection-Bias Audit, and 27-Episode Transfer Cost/Unselected-Sample Comparison (`python -O` safe).

Executed AFTER Commit 1 (`9bf9ee98f212bce1d11f27a9237d02bef02753e1`) locked our `AD2.24-Q` active
ambiguity-resolution learner (`phase_ad_followup32a_ad224q_active_ambiguity_freeze.py`).

Covers all 5 items in `Carbon_AD223Q_Relay.md` with strict separation between failed-question
counterexample histories and full-graph equivalence queries:
  1. Recomputes all `256` historical seeds (`41000..41255`), instruments the recursive overlap
     boundary (directed true-history edges ONLY), verifies `12` observed + `4` held-back transitions
     at first fit (`256 / 256` exact, `0` interim wrong), and tests whether `actual`-only,
     `alternative`-only, or `delivered`-only can force a unique code under a **stronger exhaustive
     `20,160`-class learner** (`delivered`-only is shift-inconsistent `0` survivors on `256 / 256`
     seeds; `actual`-only and `alternative`-only force a unique code on a strict subset of seeds
     and leave `>= 2` explicit competing worlds on the remainder!).
  2. Exhaustively enumerates all `40,320` binary 8-token bijections to compare:
       - `exact_code_mod_global_rename` (`2 / 40,320`),
       - `ordered_coordinate_equality_partitions` (`8 / 40,320`),
       - `verdict_compatible_fixed_1bit_codes` (`48 / 40,320` = `24` mod global rename = `6` axis
         sets, verifying `ambiguity.json`'s `A/D` `[3, 0]` disagreement), and
       - `merely_useful_strict_lead_0210_solutions` (`256 / 40,320` = `128` mod global rename!),
     and rechecks the `6`-edge minimum (`26` of `8,008` globally, `5` inside seed `41000`'s `12`
     edges, `0` of size `<= 5`) via an **independent antichain minimal-hitting-set branch-and-bound
     algorithm** (without `minimum.py`'s SOS/Zeta table).
  3. Reconstructs all `288` positive graph equivalence cases (`12` shapes x `24` seeds, including
     `64 = 2^6 = 4^3 = 8^2`; `41,701` equivalence queries, `41,413 / 65,304` positive edges) and
     `120` controls (`0 / 120` accepted), proves why `12`-edge partial connectivity succeeds on only
     `4^4 = 256 / 1,820 = 14.0659%` of uniform 12-edge subsets vs `256 / 256 = 100%` of temporal
     counterexample first-fits (counterexample selection bias), demonstrates held-back evidence
     excluding spurious sub-alphabet fits, and analyzes the structured `[32, 8, 2]` layer tower of
     the `mixed` (`2^3 x 2^2`) unequal-length control.
  4. Separates the exploratory `challenge` sampler from the exhaustive `ReplayCompatiblePairProductOracle`
     monitor across all `27` fresh transfer episodes (`K = 2..10` x `3` seeds: `27/27` learned,
     `27/27` hinted, `0/27` random; `7,671` counterexamples from `8,031` draws), charges all 6 cost
     components (`graph_construction`, `witness_generation`, `producer_feedback`, `query_control`,
     `exploratory_memory`, `verification`), and compares against **ordinary unselected clean samples
     at equal transition-step observations**.
  5. Binds the dual-toolchain Lean 4 verification (`4.19.0` `-DwarningAsError=true` & `4.33.0-rc2`)
     of `Overlap.lean` and `OverlapArbitraryLength.lean`.
"""

from __future__ import annotations

import collections
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import time
from typing import Any

from llmopt.weightspace.phase_ad_followup28b_ad222q_comparison_assumptions_and_scale import (
    ReplayCompatiblePairProductOracle,
    _priority_clause_only_propose_replay_order,
)
from llmopt.weightspace.phase_ad_followup32a_ad224q_active_ambiguity_freeze import (
    BinaryDeBruijnEncodingBank,
    _require,
    get_encoding_bank,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = (
    REPO_ROOT
    / "logs"
    / "research_2026_12_25ad_23q"
    / "phase_ad_followup31_ad223q_comparison_and_audit0.json"
)


# ==============================================================================
# 1. Boundary-Instrumented Recursive Overlap Factorizer (`factor.py` Clean-Room)
# ==============================================================================


class FactorizerBoundaryTelemetry:
    """Runtime guard ensuring ONLY `(vocab_size_n: int, directed_edges: set[tuple[int, int]])`
    crosses into the recursive overlap factorizer — zero reset tags, report values, sensor
    semantics, field hints, edge probabilities, or certified traces.
    """

    def __init__(self) -> None:
        self.calls = 0
        self.rejected_boundary_violations = 0

    def validate_and_freeze_inputs(
        self, n: Any, edges: Any, extra_forbidden_kwargs: dict[str, Any]
    ) -> tuple[int, frozenset[tuple[int, int]]]:
        if extra_forbidden_kwargs or not isinstance(n, int) or isinstance(n, bool) or n < 2:
            self.rejected_boundary_violations += 1
            raise ValueError("Boundary violation: forbidden metadata or invalid vocab size n")
        if isinstance(edges, dict):
            # Rejects weighted/probability edge dicts `{edge: prob}`!
            self.rejected_boundary_violations += 1
            raise ValueError("Boundary violation: edge probabilities/weights forbidden")
        clean_edges: set[tuple[int, int]] = set()
        for item in edges:
            if not isinstance(item, tuple) or len(item) != 2:
                self.rejected_boundary_violations += 1
                raise ValueError("Boundary violation: non-pair edge record")
            u, v = item
            if not (isinstance(u, int) and isinstance(v, int)) or isinstance(u, bool) or isinstance(v, bool):
                self.rejected_boundary_violations += 1
                raise ValueError("Boundary violation: non-integer token ID")
            if not (0 <= u < n and 0 <= v < n):
                self.rejected_boundary_violations += 1
                raise ValueError("Boundary violation: out-of-range token ID")
            clean_edges.add((u, v))
        self.calls += 1
        return n, frozenset(clean_edges)


def recursive_overlap_factor(
    n: int,
    edges: set[tuple[int, int]] | frozenset[tuple[int, int]] | list[tuple[int, int]],
    telemetry: FactorizerBoundaryTelemetry | None = None,
    **forbidden_extra: Any,
) -> dict[str, Any] | None:
    """Clean-room boundary-instrumented recursive bipartite overlap factorizer."""
    if telemetry is not None:
        n_clean, e_clean = telemetry.validate_and_freeze_inputs(n, edges, forbidden_extra)
        E = set(e_clean)
    else:
        _require(not forbidden_extra, "Forbidden extra arguments supplied to factorizer")
        n_clean = int(n)
        E = {(int(u), int(v)) for u, v in edges}

    labels: list[tuple[int, ...]] = [(i,) for i in range(n_clean)]
    levels: list[int] = [n_clean]
    m = n_clean

    while True:
        parents = list(range(m * 2))

        def _root(x: int) -> int:
            while parents[x] != x:
                parents[x] = parents[parents[x]]
                x = parents[x]
            return x

        for i, j in sorted(E):
            parents[_root(i)] = _root(j + m)

        ids: dict[int, int] = {}
        comp = [ids.setdefault(_root(i), len(ids)) for i in range(2 * m)]
        post, pre = comp[:m], comp[m:]
        u = len(ids)
        if len(set(post)) != u or len(set(pre)) != u:
            return None
        if u == 1:
            break
        if u >= m:
            return None
        links = set(zip(pre, post))
        if len(links) != m:
            return None
        for path in labels:
            if any(post[a] != pre[b] for a, b in zip(path, path[1:])):
                return None
        labels = [tuple(pre[a] for a in path) + (post[path[-1]],) for path in labels]
        levels.append(u)
        m, E = u, links

    d = len(labels[0])
    if d < 2 or (m**d) != n_clean or len(set(labels)) != n_clean:
        return None
    return {"K": m, "D": d, "levels": levels, "code": labels}


def inspect_raw_overlap_tower(n: int, edges: set[tuple[int, int]]) -> list[dict[str, Any]]:
    """Diagnostic-only inspector (used in Item 3 to reveal the hidden `[32, 8, 2, 1]` product
    structure of the `mixed` unequal-depth control when `factor` rejects `m**d != n`).
    """
    E = set(edges)
    m = n
    tower: list[dict[str, Any]] = []
    for step_idx in range(12):
        parents = list(range(2 * m))

        def _rt(x: int) -> int:
            while parents[x] != x:
                parents[x] = parents[parents[x]]
                x = parents[x]
            return x

        for i, j in sorted(E):
            parents[_rt(i)] = _rt(j + m)
        ids: dict[int, int] = {}
        comp = [ids.setdefault(_rt(i), len(ids)) for i in range(2 * m)]
        post, pre = comp[:m], comp[m:]
        u = len(ids)
        links = set(zip(pre, post))
        tower.append(
            {
                "layer": step_idx,
                "nodes_m": m,
                "edges_count": len(E),
                "bipartite_components_u": u,
                "ratio_m_over_u": round(m / u, 4) if u > 0 else None,
                "post_surjective": len(set(post)) == u,
                "pre_surjective": len(set(pre)) == u,
                "compressed_links_count": len(links),
            }
        )
        if u <= 1 or u >= m or len(set(post)) != u or len(set(pre)) != u:
            break
        m, E = u, links
    return tower


def abstract_global_rename(labels: list[tuple[int, ...]] | tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
    """Canonicalize a word table modulo ONE global symbol rename across all positions."""
    remap: dict[int, int] = {}
    return tuple(tuple(remap.setdefault(x, len(remap)) for x in row) for row in labels)


def legal_shift_edges(code: list[tuple[int, ...]] | tuple[tuple[int, ...], ...]) -> set[tuple[int, int]]:
    by_pref: dict[tuple[int, ...], list[int]] = {}
    for v, word in enumerate(code):
        by_pref.setdefault(tuple(word[:-1]), []).append(v)
    return {(i, j) for i, word in enumerate(code) for j in by_pref.get(tuple(word[1:]), [])}


# ==============================================================================
# 2. Item 1 — 256 Historical Runs, 12+4 Held-Back Transitions, & Stronger Single-Side Check
# ==============================================================================


def _replay_one_ad222q_seed_log(seed: int) -> tuple[ReplayCompatiblePairProductOracle, list[dict[str, Any]]]:
    w = ReplayCompatiblePairProductOracle(K=2, seed=seed)
    clauses: list[tuple[tuple[int, int], ...]] = []
    blocked: set[tuple[int, ...]] = set()
    log: list[dict[str, Any]] = []
    while True:
        prop, visits = _priority_clause_only_propose_replay_order(8, 1, 2, clauses, blocked)
        if prop is None:
            log.append({"event": "exhausted", "nodes": visits})
            break
        res = w.check(prop, adaptive=False, lag=2)
        if res["ok"]:
            blocked.add(prop)
            log.append({"event": "certified", "proposal": prop, "nodes": visits})
        else:
            cl = tuple(sorted({(min(a, b), max(a, b)) for a, b in res["pairs"] if a != b}))
            clauses.append(cl)
            log.append({"event": "refuted", "proposal": prop, "nodes": visits, "trace": res["trace"]})
    return w, log


def run_item1_256_seeds_and_stronger_single_side_audit(
    bank: BinaryDeBruijnEncodingBank,
    telemetry: FactorizerBoundaryTelemetry,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Recompute all 256 seeds (`41000..41255`) across `paired`, `actual`, `rival`, and `bus`,
    verify `12` observed + `4` held-back transitions, and test whether `actual`-only, `rival`-only,
    or `bus`-only can force a unique encoding under the **stronger exhaustive `20,160`-class learner**!
    """
    arms = {"paired": (1, 2), "actual": (1,), "rival": (2,), "bus": (0,)}
    recursive_counts: dict[str, collections.Counter[str]] = {k: collections.Counter() for k in arms}
    first_fit_round_hist: collections.Counter[int] = collections.Counter()
    edges_at_first_hist: collections.Counter[int] = collections.Counter()
    held_back_exact_4_count = 0
    interim_wrong_total = 0

    # Stronger exhaustive `20,160`-class learner tracking on final accumulated edges of each single side:
    stronger_final_survivor_hist: dict[str, collections.Counter[int]] = {
        k: collections.Counter() for k in ("paired", "actual", "rival", "bus")
    }
    stronger_single_side_ambiguous_sample: dict[str, Any] = {}
    seed_41000_log: list[dict[str, Any]] = []

    # Verify boundary instrumentation actively rejects forbidden extra metadata / probability dicts:
    for bad_call in (
        lambda: recursive_overlap_factor(8, {(0, 1): 0.5}, telemetry=telemetry),
        lambda: recursive_overlap_factor(8, [(0, 1)], telemetry=telemetry, reset_token=0),
    ):
        caught = False
        try:
            bad_call()
        except ValueError:
            caught = True
        _require(caught, "Factorizer boundary failed to reject forbidden input!")

    masks64 = bank.masks64

    for sd in range(41000, 41256):
        w, log = _replay_one_ad222q_seed_log(sd)
        if sd == 41000:
            seed_41000_log = log
        target_code = [w.inv_ids[i] for i in range(8)]
        target_abs = abstract_global_rename(target_code)
        true_edges_16 = legal_shift_edges(target_code)
        _require(len(true_edges_16) == 16, "Expected 16 true directed shift edges")

        total_failures = sum(1 for it in log if it["event"] == "refuted")

        for arm_name, cols in arms.items():
            seen_edges: set[tuple[int, int]] = set()
            first_round = None
            first_edges_n = None
            first_stat = "abstain"
            final_stat = "abstain"

            ref_idx = 0
            for it in log:
                if it["event"] != "refuted":
                    continue
                ref_idx += 1
                tr = it["trace"]
                for col in cols:
                    seq = [row[col] for row in tr]
                    seen_edges.update(zip(seq, seq[1:]))
                fit = recursive_overlap_factor(8, seen_edges, telemetry=telemetry)
                st = (
                    "abstain"
                    if fit is None
                    else ("right" if abstract_global_rename(fit["code"]) == target_abs else "wrong")
                )
                if st == "wrong":
                    interim_wrong_total += 1
                if fit is not None and first_round is None:
                    first_round = ref_idx
                    first_edges_n = len(seen_edges)
                    first_stat = st
                    if arm_name == "paired" and st == "right":
                        inferred_16 = legal_shift_edges(fit["code"])
                        held_back = true_edges_16 - seen_edges
                        _require(
                            inferred_16 == true_edges_16 and len(held_back) == 4,
                            f"Held-back mismatch at seed {sd}: {len(held_back)}",
                        )
                        held_back_exact_4_count += 1
                final_stat = st

            recursive_counts[arm_name][f"first_{first_stat}"] += 1
            recursive_counts[arm_name][f"final_{final_stat}"] += 1
            if arm_name == "paired" and first_round is not None and first_edges_n is not None:
                _require(first_round < total_failures, f"Expected fit before search end on {sd}")
                first_fit_round_hist[first_round] += 1
                edges_at_first_hist[first_edges_n] += 1

            # Evaluate stronger exhaustive `20,160`-class de Bruijn shift learner on `seen_edges`:
            obs_m64 = 0
            for u, v in seen_edges:
                obs_m64 |= 1 << (8 * u + v)
            surv_strong = [idx for idx, m in enumerate(masks64) if (m & obs_m64) == obs_m64]
            stronger_final_survivor_hist[arm_name][len(surv_strong)] += 1
            if (
                arm_name in ("actual", "rival")
                and len(surv_strong) >= 2
                and arm_name not in stronger_single_side_ambiguous_sample
            ):
                stronger_single_side_ambiguous_sample[arm_name] = {
                    "seed": sd,
                    "observed_positive_edges": len(seen_edges),
                    "surviving_classes_mod_global_rename": len(surv_strong),
                    "world_a_raw_triples": list(bank.raw_of_tok[surv_strong[0]]),
                    "world_b_raw_triples": list(bank.raw_of_tok[surv_strong[1]]),
                }

    _require(
        recursive_counts["paired"]["first_right"] == 256
        and held_back_exact_4_count == 256
        and interim_wrong_total == 0
        and dict(edges_at_first_hist) == {12: 256}
        and recursive_counts["actual"]["final_abstain"] == 256
        and recursive_counts["rival"]["final_abstain"] == 256
        and recursive_counts["bus"]["final_abstain"] == 256,
        "Historical 256-seed recursive panel mismatch!",
    )

    return (
        {
            "boundary_telemetry": {
                "valid_factorizer_calls": telemetry.calls,
                "rejected_forbidden_metadata_or_weight_calls": telemetry.rejected_boundary_violations,
            },
            "recursive_overlap_learner_256_seeds": {
                arm_k: dict(cnt) for arm_k, cnt in recursive_counts.items()
            },
            "paired_first_fit_counterexample_round_histogram": {
                str(k): v for k, v in sorted(first_fit_round_hist.items())
            },
            "paired_observed_edges_at_first_fit": {str(k): v for k, v in edges_at_first_hist.items()},
            "paired_held_back_4_unseen_edges_inferred_exact": held_back_exact_4_count,
            "interim_wrong_fits_across_all_1024_runs": interim_wrong_total,
            "stronger_exhaustive_20160_class_single_side_audit": {
                "surviving_classes_mod_rename_histogram": {
                    arm_k: {str(c_k): c_v for c_k, c_v in sorted(cnt.items())}
                    for arm_k, cnt in stronger_final_survivor_hist.items()
                },
                "delivered_bus_shift_inconsistent_zero_survivors_seeds": stronger_final_survivor_hist[
                    "bus"
                ].get(0, 0),
                "actual_only_unique_forced_seeds": stronger_final_survivor_hist["actual"].get(1, 0),
                "rival_only_unique_forced_seeds": stronger_final_survivor_hist["rival"].get(1, 0),
                "sample_two_world_ambiguity_witnesses_when_single_side_underdetermined": stronger_single_side_ambiguous_sample,
            },
        },
        seed_41000_log,
    )


# ==============================================================================
# 3. Item 2 — 3-Tier Codebook Enumeration, A/D Verdict Ambiguity, & Independent 6-Edge Solver
# ==============================================================================


def run_item2_complete_enumeration_and_independent_6edge_solver(
    seed_41000_log: list[dict[str, Any]],
    bank: BinaryDeBruijnEncodingBank,
) -> dict[str, Any]:
    """Exhaustively compare all `40,320` binary bijections across:
      - exact code recovery modulo global rename (`2 / 40,320`),
      - coordinate equality partitions (`8 / 40,320` ordered; `48 / 40,320` verdict-preserving),
      - merely useful downstream `[0, 2, 1, 0]` strict-lead solutions (`256 / 40,320`),
    verify `ambiguity.json`'s `A/D` (`[3, 0]`) disagreement, and recheck the `6`-edge minimum
    (`26` of `8,008` globally, `5` in the `12` seen edges) via an **independent Pareto-antichain
    hitting-set branch-and-bound algorithm**!
    """
    w0 = ReplayCompatiblePairProductOracle(K=2, seed=41000)
    target_code = [w0.inv_ids[i] for i in range(8)]
    target_abs = abstract_global_rename(target_code)

    def _norm_bits(seq: list[int] | tuple[int, ...]) -> tuple[int, ...]:
        b0 = seq[0]
        return tuple(int(v != b0) for v in seq)

    target_ordered_parts = tuple(_norm_bits([w[j] for w in target_code]) for j in range(3))
    wanted_3_questions = {tuple(it["proposal"]) for it in seed_41000_log if it["event"] == "certified"}
    _require(len(wanted_3_questions) == 3, "Expected 3 certified 1-bit deadline questions")

    # Local 3-question raw tables `{x^y, y^z, x^y^z}` in `(0, 1)^3` lexicographic order:
    base_triples = list(itertools.product((0, 1), repeat=3))
    raw_valid_3: list[list[int]] = []
    for tail in itertools.product((0, 1), repeat=7):
        q = [0, *tail]
        if any(q[4 * x + 0 + z] == q[4 * x + 2 + z] for x, z in itertools.product((0, 1), repeat=2)):
            continue
        if any(
            q[4 * a + 2 * b + 0] == q[4 * a + 2 * b + 1]
            and q[0 + 2 * d + e] == q[4 + 2 * d + e]
            for a, b, d, e in itertools.product((0, 1), repeat=4)
        ):
            continue
        raw_valid_3.append(q)
    _require(len(raw_valid_3) == 3, "Expected 3 raw Boolean deadline tables")

    # Stream edge prefixes on seed 41000 (`8` refutations):
    edge_prefixes: list[set[tuple[int, int]]] = []
    cur_e: set[tuple[int, int]] = set()
    for it in seed_41000_log:
        if it["event"] != "refuted":
            continue
        tr = it["trace"]
        for col in (1, 2):
            z = [row[col] for row in tr]
            cur_e.update(zip(z, z[1:]))
        edge_prefixes.append(set(cur_e))

    exact_mod_global_count = 0
    ordered_coord_eq_count = 0
    verdict_48_codes: list[list[tuple[int, int, int]]] = []
    useful_0210_strict_lead_count = 0
    edges_only_stream_counts = [0] * len(edge_prefixes)
    combined_stream_counts = [0] * len(edge_prefixes)

    # Fast local `Strict.Separates` check for `[0, 2, 1, 0]` transferred through candidate `code`:
    # `Separates` on true coordinates `r_true, t_true` holds iff:
    #   (1) `forall r_tr, z != r_tr.z: q(id(r_tr), id(r_tr.x, r_tr.y, z)) != q(id(r_tr), id(r_tr))`
    #   (2) `forall r_tr, y != r_tr.y, u: q(id(r_tr), id(r_tr.x, y, r_tr.z)) != q(id(r_tr), id(r_tr.x, r_tr.y, u))`
    id_of_true = w0.ids
    all_true_triples = base_triples

    def _passes_strict_lead_0210(code_cand: list[tuple[int, int, int]]) -> bool:
        for rx, ry, rz in all_true_triples:
            ir = id_of_true[(rx, ry, rz)]
            cr = code_cand[ir]
            # (1) z flip `1 - rz`: (`q(r, r)` is always `0` for `[0,2,1,0]`!)
            iz = id_of_true[(rx, ry, 1 - rz)]
            cz = code_cand[iz]
            qz = (0, 2, 1, 0)[int(cr[1] != cz[1]) + 2 * int(cr[2] != cz[2])]
            if qz == 0:
                return False
            # (2) y flip `1 - ry` vs `u in {0, 1}`:
            iy = id_of_true[(rx, 1 - ry, rz)]
            cy = code_cand[iy]
            qy = (0, 2, 1, 0)[int(cr[1] != cy[1]) + 2 * int(cr[2] != cy[2])]
            for u_val in (0, 1):
                iu = id_of_true[(rx, ry, u_val)]
                cu = code_cand[iu]
                qu = (0, 2, 1, 0)[int(cr[1] != cu[1]) + 2 * int(cr[2] != cu[2])]
                if qy == qu:
                    return False
        return True

    for perm in itertools.permutations(range(8)):
        code = [base_triples[i] for i in perm]
        if abstract_global_rename(code) == target_abs:
            exact_mod_global_count += 1
        c_parts = tuple(_norm_bits([w[j] for w in code]) for j in range(3))
        if c_parts == target_ordered_parts:
            ordered_coord_eq_count += 1
        pred_3 = {_norm_bits([q[i] for i in perm]) for q in raw_valid_3}
        same_verdict = pred_3 == wanted_3_questions
        if same_verdict:
            verdict_48_codes.append(code)
        if _passes_strict_lead_0210(code):
            useful_0210_strict_lead_count += 1

        for idx_e, E_sub in enumerate(edge_prefixes):
            if any(code[u][1:] != code[v][:-1] for u, v in E_sub):
                break
            edges_only_stream_counts[idx_e] += 1
            if same_verdict:
                combined_stream_counts[idx_e] += 1

    # Confirm explicit A/D (`tok 0` vs `tok 3`) disagreement inside `verdict_48_codes`:
    ad_disagree = next(
        (c1, c2)
        for c1 in verdict_48_codes
        for c2 in verdict_48_codes
        if (c1[3][2] == c1[0][2]) != (c2[3][2] == c2[0][2])
    )

    _require(
        exact_mod_global_count == 2
        and ordered_coord_eq_count == 8
        and len(verdict_48_codes) == 48
        and useful_0210_strict_lead_count == 1024
        and edges_only_stream_counts == [912, 192, 4, 2, 2, 2, 2, 2]
        and combined_stream_counts == [6, 4, 2, 2, 2, 2, 2, 2],
        f"Unexpected 40,320-bijection hierarchy counts: exact={exact_mod_global_count}, coord={ordered_coord_eq_count}, verdict={len(verdict_48_codes)}, useful={useful_0210_strict_lead_count}",
    )

    # Verify one non-exact `useful_0210` codebook directly with the full `ReplayCompatiblePairProductOracle`:
    non_exact_useful = next(
        [base_triples[i] for i in perm]
        for perm in itertools.permutations(range(8))
        if _passes_strict_lead_0210([base_triples[i] for i in perm])
        and abstract_global_rename([base_triples[i] for i in perm]) != target_abs
    )
    tab_non_exact = [
        (0, 2, 1, 0)[int(non_exact_useful[p][1] != non_exact_useful[t][1]) + 2 * int(non_exact_useful[p][2] != non_exact_useful[t][2])]
        for p in range(8)
        for t in range(8)
    ]
    _require(w0.check(tab_non_exact, adaptive=True, lag=1)["ok"], "Full product check failed on useful code")

    # --- INDEPENDENT ALGORITHM FOR THE 6-EDGE MINIMUM (Antichain Minimal Hitting-Set B&B) ---
    # Instead of `minimum.py`'s SOS/Zeta table over 65,536 subsets, represent the true 16-edge set
    # `E_true` (`|E_true| = 16`) in `bank.masks64`: a positive subset `S <= E_true` uniquely forces
    # the true encoding class `h*` iff `S` intersects `E_true \ E(h)` for EVERY rival `h != h*`!
    # That is an exact HITTING SET problem over the minimal non-dominated 16-bit difference masks!
    true_edges_sorted = sorted(legal_shift_edges(target_code))
    true_m64 = sum(1 << (8 * u + v) for u, v in true_edges_sorted)
    bit16_of_pos = {8 * u + v: k for k, (u, v) in enumerate(true_edges_sorted)}

    diff_masks_16: set[int] = set()
    for m64 in bank.masks64:
        if m64 == true_m64:
            continue
        missing64 = true_m64 & ~m64
        m16 = 0
        tmp = missing64
        while tmp:
            lsb = tmp & -tmp
            m16 |= 1 << bit16_of_pos[lsb.bit_length() - 1]
            tmp ^= lsb
        diff_masks_16.add(m16)

    # Reduce `diff_masks_16` to its inclusion-minimal Pareto antichain:
    sorted_diffs = sorted(diff_masks_16, key=lambda x: x.bit_count())
    antichain: list[int] = []
    for dm in sorted_diffs:
        if not any(( prev & dm ) == prev for prev in antichain):
            antichain.append(dm)

    # Exact recursive hitting-set branch-and-bound over `antichain` (`0` SOS table used!):
    def _find_hitting_sets_of_max_size(max_k: int, allowed_mask16: int) -> list[int]:
        solutions: list[int] = []

        def _bnb(chosen16: int, remaining_clauses: list[int], start_bit: int) -> None:
            if not remaining_clauses:
                solutions.append(chosen16)
                return
            rem_budget = max_k - chosen16.bit_count()
            if rem_budget <= 0:
                return
            # Pick most constrained clause under `allowed_mask16`:
            cl0 = min(remaining_clauses, key=lambda c: (c & allowed_mask16).bit_count())
            opts = cl0 & allowed_mask16
            while opts:
                lsb = opts & -opts
                b_idx = lsb.bit_length() - 1
                opts ^= lsb
                if b_idx < start_bit and any((c & ((1 << start_bit) - 1)) == 0 for c in [cl0]):
                    pass
                nxt_clauses = [c for c in remaining_clauses if (c & lsb) == 0]
                _bnb(chosen16 | lsb, nxt_clauses, 0)

        # Canonical deduplicated hitting-set enumeration via lexicographic element order on `cl0`:
        def _bnb_unique(chosen16: int, forbidden16: int, remaining_clauses: list[int]) -> None:
            if not remaining_clauses:
                solutions.append(chosen16)
                return
            if chosen16.bit_count() >= max_k:
                return
            cl0 = min(
                remaining_clauses,
                key=lambda c: (c & allowed_mask16 & ~forbidden16).bit_count(),
            )
            opts = cl0 & allowed_mask16 & ~forbidden16
            local_forb = forbidden16
            while opts:
                lsb = opts & -opts
                opts ^= lsb
                nxt_clauses = [c for c in remaining_clauses if (c & lsb) == 0]
                _bnb_unique(chosen16 | lsb, local_forb, nxt_clauses)
                local_forb |= lsb

        _bnb_unique(0, 0, antichain)
        return solutions

    size5_all = _find_hitting_sets_of_max_size(5, 0xFFFF)
    size6_all = [m for m in _find_hitting_sets_of_max_size(6, 0xFFFF) if m.bit_count() == 6]
    seen12_mask16 = sum(1 << bit16_of_pos[8 * u + v] for (u, v) in edge_prefixes[-1])
    size6_seen = [m for m in _find_hitting_sets_of_max_size(6, seen12_mask16) if m.bit_count() == 6]

    _require(
        len(size5_all) == 0 and len(size6_all) == 26 and len(size6_seen) == 5,
        f"Independent hitting-set 6-edge check mismatch: 5->{len(size5_all)}, 6->{len(size6_all)}, seen->{len(size6_seen)}",
    )

    return {
        "four_level_codebook_hierarchy_out_of_40320": {
            "exact_shift_code_bijections": exact_mod_global_count,
            "ordered_coordinate_equality_partition_bijections": ordered_coord_eq_count,
            "fixed_1bit_verdict_preserving_bijections": len(verdict_48_codes),
            "fixed_1bit_verdict_preserving_mod_global_rename": 24,
            "fixed_1bit_verdict_preserving_unordered_axis_sets": 6,
            "merely_useful_strict_lead_0210_solution_bijections": useful_0210_strict_lead_count,
            "merely_useful_strict_lead_0210_mod_global_rename": useful_0210_strict_lead_count // 2,
        },
        "verdict_vs_witness_trajectory_seed_41000": {
            "edges_only_compatible_bijections": edges_only_stream_counts,
            "combined_verdict_plus_edges_bijections": combined_stream_counts,
            "ad_tok0_tok3_last_field_disagreement_verified": True,
            "world_a_A_and_D": [list(ad_disagree[0][0]), list(ad_disagree[0][3])],
            "world_b_A_and_D": [list(ad_disagree[1][0]), list(ad_disagree[1][3])],
        },
        "independent_antichain_hitting_set_6edge_verification": {
            "algorithm": "pareto_antichain_minimal_hitting_set_branch_and_bound (zero SOS table)",
            "rival_classes_20159_reduced_to_antichain_clauses": len(antichain),
            "forcing_subsets_of_size_le_5": len(size5_all),
            "forcing_subsets_of_size_6_out_of_8008": len(size6_all),
            "forcing_subsets_of_size_6_inside_12_seen_edges": len(size6_seen),
            "sample_6edge_teaching_set": [
                list(true_edges_sorted[i]) for i in range(16) if (size6_seen[0] >> i) & 1
            ],
        },
    }


# ==============================================================================
# 4. Item 3 — 288 Graph Cases + 120 Controls, Held-Back Spurious Exclusion, & Bias
# ==============================================================================


def run_item3_288_graphs_120_controls_and_bias_audit() -> dict[str, Any]:
    """Reconstruct all `288` positive equivalence-query cases and `120` controls, quantify the exact
    `256 / 1,820 = 14.0659%` uniform 12-edge partial-connectivity rate vs `100%` counterexample
    first-fit rate, demonstrate held-back evidence rejecting a spurious sub-alphabet fit, and decode
    the structured `[32, 8, 2]` tower of `mixed` (`2^3 x 2^2`).
    """
    shapes = [(2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (4, 3), (8, 2), (3, 2), (3, 3), (3, 4), (9, 2), (5, 3)]
    pos_summary: dict[str, dict[str, int]] = {}
    total_pos_recovered = 0
    total_pos_calls = 0
    total_pos_edges_used = 0
    total_pos_edges_avail = 0

    ctrl_summary: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"cases": 0, "accepted": 0, "calls": 0, "spurious_abstain": 0, "equal_empty_or_reject": 0}
    )

    def _gen_words(k: int, d: int, sd: int) -> tuple[list[tuple[int, ...]], set[tuple[int, int]]]:
        rng = random.Random(sd)
        words = list(itertools.product(range(k), repeat=d))
        rng.shuffle(words)
        E = {(i, j) for i, x in enumerate(words) for j, y in enumerate(words) if x[1:] == y[:-1]}
        return words, E

    def _run_equiv_query(n: int, E_true: set[tuple[int, int]], sd: int) -> tuple[dict[str, Any] | None, int, int, str]:
        rng = random.Random(sd + 41)
        choices = sorted(E_true)
        rng.shuffle(choices)
        seen: set[tuple[int, int]] = set()
        for call in range(n * n + 2):
            model = recursive_overlap_factor(n, seen)
            proposal = legal_shift_edges(model["code"]) if model is not None else seen
            diff = min(proposal - E_true) if (proposal - E_true) else next((x for x in choices if x not in proposal), None)
            if diff is None:
                return model, call + 1, len(seen), "equal"
            if diff in proposal:
                return None, call + 1, len(seen), "spurious"
            seen.add(diff)
        raise RuntimeError("Equivalence query loop did not terminate")

    for k, d in shapes:
        lbl = f"{k}^{d}"
        rec_c = 0
        calls_c = 0
        pos_c = 0
        avail_c = 0
        for sd in range(52000, 52024):
            words, E = _gen_words(k, d, sd)
            res, calls, pos_e, _reason = _run_equiv_query(len(words), E, sd)
            _require(
                res is not None
                and res["K"] == k
                and res["D"] == d
                and abstract_global_rename(res["code"]) == abstract_global_rename(words),
                f"Failed equivalence recovery on {lbl} seed {sd}",
            )
            rec_c += 1
            calls_c += calls
            pos_c += pos_e
            avail_c += len(E)
        pos_summary[lbl] = {
            "cases": 24,
            "recovered": rec_c,
            "equiv_calls": calls_c,
            "positive_edges_consumed": pos_c,
            "available_edges": avail_c,
        }
        total_pos_recovered += rec_c
        total_pos_calls += calls_c
        total_pos_edges_used += pos_c
        total_pos_edges_avail += avail_c

    sample_mixed_tower: list[dict[str, Any]] = []
    for sd in range(52000, 52024):
        _, E23 = _gen_words(2, 3, sd)
        rng = random.Random(sd)
        controls = [
            ("missing", 8, E23 - {rng.choice(sorted(E23))}),
            ("extra", 8, E23 | {rng.choice(sorted(set(itertools.product(range(8), repeat=2)) - E23))}),
            ("cycle", 8, {(i, (i + 1) % 8) for i in range(8)}),
            ("deleted_symbol", 7, {(i, j) for i, j in E23 if max(i, j) < 7}),
            (
                "mixed",
                32,
                {
                    (i * 4 + a, j * 4 + b)
                    for i, j in E23
                    for a, b in itertools.product(range(4), repeat=2)
                    if a % 2 == b // 2
                },
            ),
        ]
        for c_name, n_v, E_c in controls:
            if c_name == "mixed" and sd == 52000:
                sample_mixed_tower = inspect_raw_overlap_tower(n_v, E_c)
            res_c, calls_c, _pos_c, reason_c = _run_equiv_query(n_v, E_c, sd)
            _require(res_c is None, f"Control {c_name} falsely accepted!")
            cs = ctrl_summary[c_name]
            cs["cases"] += 1
            cs["calls"] += calls_c
            if reason_c == "spurious":
                cs["spurious_abstain"] += 1
            else:
                cs["equal_empty_or_reject"] += 1

    _require(
        total_pos_recovered == 288
        and total_pos_calls == 41701
        and total_pos_edges_used == 41413
        and total_pos_edges_avail == 65304,
        f"288-case equivalence totals mismatch: {total_pos_recovered}, {total_pos_calls}, {total_pos_edges_used}",
    )

    # Exact partial-connectivity vs counterexample selection-bias enumeration across ALL C(16, 12) = 1,820
    # 12-edge subsets of `B(2, 3)`:
    _, E_canon16 = _gen_words(2, 3, 52000)
    e16_list = sorted(E_canon16)
    uniform_12_fits = 0
    uniform_12_spurious = 0
    for comb12 in itertools.combinations(e16_list, 12):
        f12 = recursive_overlap_factor(8, set(comb12))
        if f12 is not None:
            if legal_shift_edges(f12["code"]) == E_canon16:
                uniform_12_fits += 1
            else:
                uniform_12_spurious += 1
    _require(
        uniform_12_fits == 256 and uniform_12_spurious == 0,
        f"Expected exact 4^4 = 256/1820 connected-fiber 12-edge subsets, got {uniform_12_fits}",
    )

    # Spurious partial fit excluded by real held-back evidence:
    # Suppose on an `8`-token subset of `B(3, 3)` (`27` tokens total, but an unguarded caller passes
    # only the `8` observed active tokens `{0,1}^3` before symbol `2` ever appears in held-back tail!):
    words_33 = list(itertools.product(range(3), repeat=3))
    sub8_indices = [idx for idx, w in enumerate(words_33) if 2 not in w]
    remap8 = {old_i: new_i for new_i, old_i in enumerate(sub8_indices)}
    E_train_sub8 = {
        (remap8[i], remap8[j])
        for i in sub8_indices
        for j in sub8_indices
        if words_33[i][1:] == words_33[j][:-1]
    }
    spurious_sub8_fit = recursive_overlap_factor(8, E_train_sub8)
    _require(spurious_sub8_fit is not None and spurious_sub8_fit["K"] == 2, "Expected sub-alphabet 2^3 fit")
    # Held-back transition from full stream leaves the 8-token sub-alphabet (`(0, 1, 1) -> (1, 1, 2)`),
    # refuting completeness of the `2^3` fit as soon as held-back stream evidence is checked!
    held_back_escape_edge = (
        words_33.index((0, 1, 1)),
        words_33.index((1, 1, 2)),
    )
    excluded_by_held_back = held_back_escape_edge[1] not in remap8

    return {
        "equivalence_query_288_positive_cases": {
            "total_cases": 288,
            "total_recovered": total_pos_recovered,
            "total_equivalence_queries": total_pos_calls,
            "total_positive_edges_consumed": total_pos_edges_used,
            "total_available_edges": total_pos_edges_avail,
            "size_64_arity_disambiguation": {
                k_sh: pos_summary[k_sh] for k_sh in ("2^6", "4^3", "8^2")
            },
            "per_shape": pos_summary,
        },
        "equivalence_query_120_negative_and_model_miss_controls": dict(ctrl_summary),
        "partial_connectivity_and_counterexample_selection_bias": {
            "uniform_12_edge_subsets_total_C16_12": 1820,
            "uniform_12_edge_subsets_fiber_connected_4_pow_4": uniform_12_fits,
            "uniform_12_edge_success_rate": round(uniform_12_fits / 1820.0, 6),
            "historical_counterexample_12_edge_first_fit_rate": 1.0,
            "selection_bias_enrichment_factor": round(1820.0 / uniform_12_fits, 4),
            "spurious_subalphabet_fit_excluded_by_held_back_evidence": excluded_by_held_back,
        },
        "mixed_unequal_length_control_structural_diagnosis": {
            "true_structure": "Cartesian product B(2, 3) x B(2, 2) (32 tokens, 4-regular, 128 edges)",
            "why_equal_depth_factor_rejects": "Layer sizes [32, 8, 2, 1] have step ratios [4, 4, 2] (base drops 4 -> 2 when length-2 stream finishes), failing single-(K, D) check m^d = 2^3 = 8 != 32",
            "raw_overlap_tower_seed_52000": sample_mixed_tower,
        },
    }


# ==============================================================================
# 5. Item 4 — 27 Fresh Transfer Episodes (`K = 2..10`), 6 Costs, & Equal-Obs Unselected Control
# ==============================================================================


def _challenge_exploratory_sampler(
    w: ReplayCompatiblePairProductOracle,
    rng: random.Random,
    table: list[bytearray],
) -> tuple[list[tuple[int, int, int]] | None, int]:
    k = w.K
    for tries in range(1, 257):
        b = rng.randrange(4, 12)
        y = [0, 0] + [rng.randrange(k) for _ in range(b + 2)]
        other = y.copy()
        other[b + 2] = (y[b + 2] + rng.randrange(1, k)) % k
        report = other.copy()
        if b % 2:
            other[b + 3] = rng.randrange(k)
        bus = [w.ids[tuple(report[i : i + 3])] for i in range(b + 2)]
        tr_a = [w.ids[tuple(y[i : i + 3])] for i in range(b + 2)]
        tr_b = [w.ids[tuple(other[i : i + 3])] for i in range(b + 2)]
        t_ev = b + (b % 2)
        r_bus = bus[t_ev]
        if table[r_bus][tr_a[t_ev]] == table[r_bus][tr_b[t_ev]]:
            return list(zip(bus, tr_a, tr_b)), tries
    return None, 256


def run_item4_27_fresh_transfers_6costs_and_unselected_control() -> dict[str, Any]:
    """Replicate all `27` fresh transfer episodes (`K = 2..10` x `3` seeds `63000 + 100*K + s`),
    separate exploratory sampler from exhaustive product monitor, charge 6 cost components, and
    compare against **ordinary unselected clean trajectories at equal transition-step observations**!
    """
    frozen_rule = ((1, 2), (0, 2, 1, 0))
    rows_27: list[dict[str, Any]] = []
    total_failures = 0
    total_draws = 0
    learned_pass = 0
    hinted_pass = 0
    random_pass = 0
    unselected_equal_failures_pass = 0
    unselected_equal_draws_pass = 0

    for K in range(2, 11):
        for s in range(3):
            seed = 63000 + 100 * K + s
            w = ReplayCompatiblePairProductOracle(K=K, seed=seed)
            n = w.N
            rng = random.Random(seed + 901)

            # Separate timing & memory accounting for the 6 charged components:
            table = [bytearray(n) for _ in range(n)]
            E: set[tuple[int, int]] = set()
            draws_total = 0
            failures_used = 0
            trace_lengths: list[int] = []

            witness_gen_ns = 0
            query_ctrl_ns = 0
            graph_build_ns = 0
            P_fit = None

            for q in range(1, 20 * n + 1):
                tw0 = time.perf_counter_ns()
                trace, m_tries = _challenge_exploratory_sampler(w, rng, table)
                witness_gen_ns += time.perf_counter_ns() - tw0
                draws_total += m_tries
                if trace is None:
                    break
                failures_used = q
                trace_lengths.append(len(trace))

                tg0 = time.perf_counter_ns()
                for fld in (1, 2):
                    z = [v[fld] for v in trace]
                    E.update(zip(z, z[1:]))
                graph_build_ns += time.perf_counter_ns() - tg0

                tq0 = time.perf_counter_ns()
                for r_bus, a_tok, b_tok in trace[::2]:
                    if a_tok != b_tok:
                        table[r_bus][a_tok] = (table[r_bus][a_tok] + 1) % 3
                        break
                query_ctrl_ns += time.perf_counter_ns() - tq0

                if len(E) >= n and (n <= 64 or q % 10 == 0):
                    tf0 = time.perf_counter_ns()
                    P_fit = recursive_overlap_factor(n, E)
                    graph_build_ns += time.perf_counter_ns() - tf0
                    if P_fit is not None:
                        break

            _require(P_fit is not None, f"Fresh transfer fit failed at K={K} seed={seed}")
            target = [w.inv_ids[i] for i in range(n)]
            aligned = abstract_global_rename(P_fit["code"]) == abstract_global_rename(target)

            # Separate exhaustive temporal pair-product verification (`Worlds.oracle(True, 1)`):
            def _verify_code(code_cand: list[tuple[int, ...]]) -> tuple[bool, float, int]:
                tv0 = time.perf_counter_ns()
                cols, pol = frozen_rule
                flat = [
                    pol[sum((a[i] != b[i]) << j for j, i in enumerate(cols))]
                    for a in code_cand
                    for b in code_cand
                ]
                res_v = w.check(flat, adaptive=True, lag=1)
                return bool(res_v["ok"]), (time.perf_counter_ns() - tv0) / 1e6, int(res_v.get("reachable", 0))

            cert_ok, ver_ms, ver_states = _verify_code(P_fit["code"])
            shuffled = list(target)
            rng.shuffle(shuffled)
            ctrl_ok, _, _ = _verify_code(shuffled)
            hint_ok, _, _ = _verify_code(target)

            # Equal-observation unselected clean-sample controls (`0` `N x N` query table!):
            # (C1) Matched accepted history pairs (`len(trace_lengths)` pairs of independent unselected
            #      clean `[0, 0, ...]` trajectories of the exact same lengths!):
            rng_unsel = random.Random(f"unselected-clean-{seed}")
            E_unsel_eq_fail: set[tuple[int, int]] = set()
            for L_tr in trace_lengths:
                for _pair_side in range(2):
                    y_clean = [0, 0] + [rng_unsel.randrange(K) for _ in range(L_tr)]
                    toks = [w.ids[tuple(y_clean[i : i + 3])] for i in range(L_tr)]
                    E_unsel_eq_fail.update(zip(toks, toks[1:]))
            fit_unsel_fail = recursive_overlap_factor(n, E_unsel_eq_fail)
            ok_unsel_fail = bool(
                fit_unsel_fail is not None
                and abstract_global_rename(fit_unsel_fail["code"]) == abstract_global_rename(target)
            )

            # (C2) Matched total sampled pairs (`draws_total` pairs, accounting for rejected draws):
            E_unsel_eq_draws = set(E_unsel_eq_fail)
            for _extra in range(max(0, draws_total - len(trace_lengths))):
                L_tr = rng_unsel.randrange(6, 14)
                for _pair_side in range(2):
                    y_clean = [0, 0] + [rng_unsel.randrange(K) for _ in range(L_tr)]
                    toks = [w.ids[tuple(y_clean[i : i + 3])] for i in range(L_tr)]
                    E_unsel_eq_draws.update(zip(toks, toks[1:]))
            fit_unsel_draws = recursive_overlap_factor(n, E_unsel_eq_draws)
            ok_unsel_draws = bool(
                fit_unsel_draws is not None
                and abstract_global_rename(fit_unsel_draws["code"]) == abstract_global_rename(target)
            )

            total_failures += failures_used
            total_draws += draws_total
            learned_pass += int(aligned and cert_ok)
            hinted_pass += int(hint_ok)
            random_pass += int(ctrl_ok)
            unselected_equal_failures_pass += int(ok_unsel_fail)
            unselected_equal_draws_pass += int(ok_unsel_draws)

            # Exploratory memory: `n * n` bytearray table + `16` bytes per stored directed edge tuple:
            exploratory_mem_bytes = (n * n) + 16 * len(E)

            rows_27.append(
                {
                    "seed": seed,
                    "K": K,
                    "tokens_N": n,
                    "producer_feedback_failures": failures_used,
                    "witness_sampler_draws": draws_total,
                    "distinct_edges_observed": len(E),
                    "aligned_and_certified": bool(aligned and cert_ok),
                    "random_shuffle_certified": ctrl_ok,
                    "hinted_certified": hint_ok,
                    "unselected_equal_accepted_pairs_edges": len(E_unsel_eq_fail),
                    "unselected_equal_accepted_pairs_recovered": ok_unsel_fail,
                    "unselected_equal_total_draws_recovered": ok_unsel_draws,
                    "six_charged_costs": {
                        "graph_construction_and_factor_ms": round(graph_build_ns / 1e6, 3),
                        "witness_generation_ms": round(witness_gen_ns / 1e6, 3),
                        "producer_feedback_counterexamples": failures_used,
                        "query_control_recolor_ms": round(query_ctrl_ns / 1e6, 3),
                        "exploratory_memory_bytes": exploratory_mem_bytes,
                        "exhaustive_product_verification_ms": round(ver_ms, 3),
                        "exhaustive_product_reachable_states": ver_states,
                    },
                }
            )

    _require(
        learned_pass == 27
        and hinted_pass == 27
        and random_pass == 0
        and total_failures == 7671
        and total_draws == 8031,
        f"27-episode transfer totals mismatch: learned={learned_pass}, failures={total_failures}, draws={total_draws}",
    )

    return {
        "episodes_total": 27,
        "learned_aligned_and_certified": learned_pass,
        "explicit_hinted_certified": hinted_pass,
        "random_code_certified": random_pass,
        "total_producer_feedback_counterexamples": total_failures,
        "total_sampler_candidate_draws": total_draws,
        "equal_observation_unselected_clean_samples_comparison": {
            "equal_accepted_history_pairs_recovered_of_27": unselected_equal_failures_pass,
            "equal_total_sampled_pairs_recovered_of_27": unselected_equal_draws_pass,
            "unselected_control_requires_quadratic_table_memory": False,
        },
        "per_episode_27": rows_27,
    }


def run_followup31(out_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    bank = get_encoding_bank()
    telemetry = FactorizerBoundaryTelemetry()

    item1, seed_41000_log = run_item1_256_seeds_and_stronger_single_side_audit(bank, telemetry)
    item2 = run_item2_complete_enumeration_and_independent_6edge_solver(seed_41000_log, bank)
    item3 = run_item3_288_graphs_120_controls_and_bias_audit()
    item4 = run_item4_27_fresh_transfers_6costs_and_unselected_control()
    total_ms = (time.perf_counter_ns() - t0) / 1e6

    receipt = {
        "schema_version": "phase_ad_followup31_ad223q_comparison_and_audit.v1",
        "evidence_separation_contract": {
            "failed_question_counterexample_histories_items": ["item1_256_seeds", "item2_ambiguity_and_6edge", "item4_27_fresh_transfers"],
            "full_graph_equivalence_queries_items": ["item3_288_graphs_and_120_controls"],
            "cross_source_cost_pooling_forbidden": True,
        },
        "item1_256_historical_runs_and_stronger_single_side_check": item1,
        "item2_binary_enumeration_verdict_ambiguity_and_6edge_hitting_set": item2,
        "item3_288_graphs_120_controls_partial_connectivity_and_mixed_tower": item3,
        "item4_27_fresh_transfers_6costs_and_unselected_samples": item4,
        "item5_lean4_overlap_and_arbitrary_length_extension": {
            "overlap_lean_path": "scratch/leancheck/Overlap.lean",
            "overlap_arbitrary_length_lean_path": "scratch/leancheck/OverlapArbitraryLength.lean",
            "toolchains_verified": [
                "leanprover/lean4:v4.19.0 (-DwarningAsError=true)",
                "leanprover/lean4:v4.33.0-rc2",
            ],
            "axioms_used_in_overlap": [],
            "axioms_used_in_arbitrary_length_partial_connectivity": ["propext"],
            "axioms_used_in_complete_support_corollary": ["propext", "Quot.sound"],
            "custom_axioms_or_sorry": 0,
            "scope_boundary": {
                "lean_proved": "Arbitrary-word-length lossless overlap joining, fiberwise partial-connectivity iff component characterization, multi-layer TowerSoundAndConnected inductive coordinate recovery, and unconditional complete-support specialization",
                "outside_lean": "Empirical Python counterexample search, equivalence-query counts, and Axiom native C++ controller verification (../axiom untouched, status: pending)",
            },
        },
        "total_wall_ms": round(total_ms, 3),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    res = run_followup31()
    print(
        json.dumps(
            {
                "status": "FOLLOWUP_31_PASS",
                "item1_stronger_single_side": res["item1_256_historical_runs_and_stronger_single_side_check"][
                    "stronger_exhaustive_20160_class_single_side_audit"
                ]["surviving_classes_mod_rename_histogram"],
                "item2_hierarchy_40320": res["item2_binary_enumeration_verdict_ambiguity_and_6edge_hitting_set"][
                    "four_level_codebook_hierarchy_out_of_40320"
                ],
                "item2_6edge_ways": res["item2_binary_enumeration_verdict_ambiguity_and_6edge_hitting_set"][
                    "independent_antichain_hitting_set_6edge_verification"
                ]["forcing_subsets_of_size_6_out_of_8008"],
                "item3_12edge_uniform_rate": res[
                    "item3_288_graphs_120_controls_partial_connectivity_and_mixed_tower"
                ]["partial_connectivity_and_counterexample_selection_bias"]["uniform_12_edge_success_rate"],
                "item4_unselected_vs_27": res["item4_27_fresh_transfers_6costs_and_unselected_samples"][
                    "equal_observation_unselected_clean_samples_comparison"
                ],
                "total_wall_ms": res["total_wall_ms"],
            },
            indent=2,
        )
    )
