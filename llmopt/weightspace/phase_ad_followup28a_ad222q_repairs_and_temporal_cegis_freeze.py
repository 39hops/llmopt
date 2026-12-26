"""Phase AD Follow-Up 28a — `718c1057` Source-Review Repairs & Pre-Comparison Independent
Temporal `AD2.22-Q` CEGIS Replication Freeze (Committed BEFORE Opening `AD222Q_Replay.zip`
Results, Scripts, or `Strict.lean`).

Pre-Comparison Provenance:
  - Only `protocol.md` from `AD222Q_Replay.zip` (`SHA-256 = 16492ac4...`) was read before freezing
    this module and its Commit-1 JSON receipt.
  - Preserves historical `26a` (`d2bd391d...`) and `26b` (`610b4027...`) receipts untouched.

Four Audit Repairs (`Corrections first` on `718c1057e9e671d3cc49968cc29351be1c4c29b3`):
  1. Explicitly separates `F1_StaticCube3_SingleBitFlipConflict` (3D hypercube conflict graph with
     unique bipartition `{0x69, 0x96}`) from `TemporalTwoPacketPulse_EvenTickProbe` (where `3`
     distinct 1-bit partitions `{x^y, y^z, x^y^z}` succeed modulo response renaming).
  2. Replaces `_cegis_learn_unnamed_static_question`'s leaked `(f_wp, cex_unres, m)` full-world
     sort with an isolated `propose_from_clauses_only(domain_size, num_contexts, budget_r, clauses,
     excluded_rgs)` function that receives ONLY accumulated counterexample clauses and exclusions
     of already-certified canonical partitions (zero access to `worlds`, `y_next`, or evaluator).
  3. Reconciles `F1` round counts directly from `610b4027...`: historical JSON had `cegis_rounds = 1`
     (`mask_trajectory = [0, 105]`, correcting the erroneous `"4 counterexample rounds"` chat text),
     whereas genuine counterexample-only ranking produces `[0, 1, 2, 6, 9, 22, 41, 105]` in `7`
     rounds (`0` unresolved pairs); also replaces repeated-witness early exit on infeasible tasks
     with exact accumulated-clause UNSAT / exhaustive bound verification.
  4. Executes independent pre-comparison temporal replication from `protocol.md` alone:
     - Exact nominal product-closure verifier over arbitrary clean prefixes, reset `(0, 0)`, both
       onset parities, all bad-packet pulse values, and all legal nominal histories (`>= 2` clean
       packets between faults), returning complete `(pulse_trace, nominal_trace)` pairs from `t = 0`.
     - Exhaustive binary 1-bit static discovery across all `256` deterministic codebook shuffles
       `41000..41255` (normalized at symbol `0`), charging scored hypotheses and verifier calls
       separately.
     - Minimum response-alphabet discovery (`r = 1, 2, ...`) for `static` vs `public_report_conditioned`
       queries at both `deadline (b + 2)` and `strict_lead (b + 1)` across `K = 2` (`2 / 2` and
       `4 / 3`) and `K = 3` (`3 / 2` and `9 / 3`).
"""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
PATH_26A = (
    REPO_ROOT
    / "logs"
    / "research_2026_12_24ad_21q"
    / "phase_ad_followup26a_ad221q_and_ad222q_blind_freeze0.json"
)
PATH_26B = (
    REPO_ROOT
    / "logs"
    / "research_2026_12_24ad_21q"
    / "phase_ad_followup26b_ad221q_pair_verifier_and_ad222q_study0.json"
)
EXPECTED_26A_SHA256 = "d2bd391d32460ffe6cb54504b7dde5603d2cea42dd68582bc5cebc3bd1f2f521"
EXPECTED_26B_SHA256 = "610b4027dee513792fb59f2e47a64b48375089d08dc40ada101c006c2f3468b0"

DEFAULT_OUT = (
    REPO_ROOT
    / "logs"
    / "research_2026_12_25ad_22q"
    / "phase_ad_followup28a_ad222q_repairs_and_temporal_cegis_freeze0.json"
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


# ==============================================================================
# 1. Zero-Leakage Clause-Only Proposer & RGS Canonicalization Modulo Renaming
# ==============================================================================


def canonicalize_partition_rgs(table: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
    """Normalize a response table `table[ctx][sym] in 0..r-1` modulo global response renaming via
    Restricted Growth String (RGS) order. In particular, `canon[0][0] == 0` always (binary names
    normalized at symbol zero!).
    """
    remap: dict[int, int] = {}
    out: list[tuple[int, ...]] = []
    for row in table:
        c_row: list[int] = []
        for val in row:
            if val not in remap:
                remap[val] = len(remap)
            c_row.append(remap[val])
        out.append(tuple(c_row))
    return tuple(out)


def propose_from_clauses_only(
    domain_size: int,
    num_contexts: int,
    response_budget_r: int,
    disjunctive_clauses: list[tuple[tuple[int, int, int], ...]],
    excluded_canonical_tables: set[tuple[tuple[int, ...], ...]],
) -> dict[str, Any]:
    """STRICTLY ISOLATED PROPOSAL GENERATOR:
    Receives ONLY `(domain_size, num_contexts, response_budget_r, disjunctive_clauses,
    excluded_canonical_tables)`. Has ZERO access to codebook, bit positions, desired count, target
    expressions, world priors, unreported worlds, or `y_next`.

    Each clause in `disjunctive_clauses` is a tuple of `(ctx, tok_a, tok_b)` triples (`tok_a != tok_b`),
    requiring `AT LEAST ONE` triple in the clause to satisfy `table[ctx][tok_a] != table[ctx][tok_b]`.

    For `num_contexts == 1, response_budget_r == 2, domain_size <= 10`: uses exact canonical bitmask
    search (`bit 0` normalized to `0`, scoring hypotheses in deterministic mask order).
    For general `(num_contexts, domain_size, response_budget_r)`: uses exact backtracking constraint
    satisfaction (DPLL / forward-checking over RGS-normalized assignments) with explicit hypothesis
    evaluation count!
    """
    if response_budget_r <= 1:
        # With r=1, `table[c][x] == 0` everywhere; fails immediately if any non-empty clause exists
        # or if the constant table is already excluded:
        const_tbl = tuple(tuple(0 for _ in range(domain_size)) for _ in range(num_contexts))
        if disjunctive_clauses or const_tbl in excluded_canonical_tables:
            return {"status": "UNSAT", "proposal": None, "hypotheses_scored": 1}
        return {"status": "SAT", "proposal": const_tbl, "hypotheses_scored": 1}

    # Fast exact canonical bitmask scan for binary 1-bit static tasks (`C = 1, r = 2`):
    if num_contexts == 1 and response_budget_r == 2 and domain_size <= 12:
        hypotheses_scored = 0
        # Normalized at symbol 0 (`bit 0 == 0` -> masks `0, 2, 4, ..., 2^D - 2`, or shift `m << 1`):
        limit = 1 << (domain_size - 1)
        for half_m in range(limit):
            mask = half_m << 1  # bit 0 is always 0!
            hypotheses_scored += 1
            tbl = (tuple((mask >> i) & 1 for i in range(domain_size)),)
            if tbl in excluded_canonical_tables:
                continue
            ok = True
            for cl in disjunctive_clauses:
                if not any(((mask >> a) & 1) != ((mask >> b) & 1) for (_c, a, b) in cl):
                    ok = False
                    break
            if ok:
                return {"status": "SAT", "proposal": tbl, "hypotheses_scored": hypotheses_scored}
        return {"status": "UNSAT", "proposal": None, "hypotheses_scored": hypotheses_scored}

    # General exact RGS + Clique-Seeded DSATUR / Unit-Propagation CSP solver for arbitrary
    # `(num_contexts, domain_size, r)` — uses ONLY `disjunctive_clauses` and `excluded_canonical_tables`:
    total_vars = num_contexts * domain_size
    for cl in disjunctive_clauses:
        if not cl:
            return {"status": "UNSAT", "proposal": None, "hypotheses_scored": 1}

    active_vars_set: set[int] = {0}
    for cl in disjunctive_clauses:
        for c, a, b in cl:
            active_vars_set.add(c * domain_size + a)
            active_vars_set.add(c * domain_size + b)
    if excluded_canonical_tables:
        active_vars_set = set(range(total_vars))

    ordered_vars = sorted(active_vars_set)
    pos_of_var = {v: idx for idx, v in enumerate(ordered_vars)}
    n_ord = len(ordered_vars)

    adj_mask = [0] * n_ord
    multi_clauses: list[tuple[tuple[int, int], ...]] = []
    clauses_touching_pos: list[list[int]] = [[] for _ in range(n_ord)]

    for cl in disjunctive_clauses:
        pairs_pos = tuple(
            (pos_of_var[c * domain_size + a], pos_of_var[c * domain_size + b])
            for (c, a, b) in cl
        )
        if len(pairs_pos) == 1:
            u_p, v_p = pairs_pos[0]
            if u_p == v_p:
                return {"status": "UNSAT", "proposal": None, "hypotheses_scored": 1}
            adj_mask[u_p] |= 1 << v_p
            adj_mask[v_p] |= 1 << u_p
        else:
            mc_idx = len(multi_clauses)
            multi_clauses.append(pairs_pos)
            touched: set[int] = set()
            for u_p, v_p in pairs_pos:
                touched.add(u_p)
                touched.add(v_p)
            for t_p in touched:
                clauses_touching_pos[t_p].append(mc_idx)

    deg_bin = [m.bit_count() for m in adj_mask]

    # Fast exact/greedy clique lower bound & symmetry-breaking seed in binary conflict graph `G_!=`:
    best_clique: list[int] = [0]
    order_by_deg = sorted(range(n_ord), key=lambda u: -deg_bin[u])
    for start_u in order_by_deg:
        if deg_bin[start_u] + 1 <= len(best_clique):
            break
        clique = [start_u]
        cand = adj_mask[start_u]
        while cand:
            if len(clique) + cand.bit_count() <= len(best_clique):
                break
            # Pick vertex in `cand` with maximum intersection with `cand`:
            best_v = -1
            best_inter = -1
            tmp = cand
            while tmp:
                lsb = tmp & -tmp
                v_cand = lsb.bit_length() - 1
                inter = (adj_mask[v_cand] & cand).bit_count()
                if inter > best_inter:
                    best_inter = inter
                    best_v = v_cand
                tmp ^= lsb
            clique.append(best_v)
            cand &= adj_mask[best_v]
        if len(clique) > len(best_clique):
            best_clique = clique
            if len(best_clique) > response_budget_r:
                return {"status": "UNSAT", "proposal": None, "hypotheses_scored": len(best_clique)}

    assign = [-1] * n_ord
    hypotheses_scored = 0

    # Pre-assign `best_clique` to colors `0 .. len(best_clique) - 1` (valid up to S_r response renaming!):
    for col_idx, u_clq in enumerate(best_clique):
        assign[u_clq] = col_idx

    # Verify multi-clauses on pre-assigned clique vertices:
    for mc in multi_clauses:
        if all(assign[p1] != -1 and assign[p2] != -1 and assign[p1] == assign[p2] for p1, p2 in mc):
            return {"status": "UNSAT", "proposal": None, "hypotheses_scored": len(best_clique) + 1}

    all_colors_mask = (1 << response_budget_r) - 1

    def _allowed_mask_for(u: int, max_used_color: int) -> int:
        cap_mask = ((1 << min(response_budget_r, max_used_color + 2)) - 1) & all_colors_mask
        # Forbid colors used by assigned binary-conflict neighbors:
        forb = 0
        nb = adj_mask[u]
        while nb:
            lsb = nb & -nb
            v_nb = lsb.bit_length() - 1
            c_nb = assign[v_nb]
            if c_nb >= 0:
                forb |= 1 << c_nb
            nb ^= lsb
        avail = cap_mask & ~forb
        if avail == 0:
            return 0
        # Unit-clause forward check on multi-literal clauses touching `u`:
        for mc_i in clauses_touching_pos[u]:
            mc = multi_clauses[mc_i]
            sat = False
            unassigned_involving_u: list[int] = []
            other_unassigned = False
            for p1, p2 in mc:
                c1, c2 = assign[p1], assign[p2]
                if c1 >= 0 and c2 >= 0:
                    if c1 != c2:
                        sat = True
                        break
                elif p1 == u and c2 >= 0:
                    unassigned_involving_u.append(c2)
                elif p2 == u and c1 >= 0:
                    unassigned_involving_u.append(c1)
                else:
                    other_unassigned = True
                    break
            if not sat and not other_unassigned and len(unassigned_involving_u) == 1:
                avail &= ~(1 << unassigned_involving_u[0])
                if avail == 0:
                    return 0
        return avail

    def _dfs_dsatur(assigned_count: int, max_used_color: int) -> bool:
        nonlocal hypotheses_scored
        if assigned_count == n_ord:
            hypotheses_scored += 1
            if not excluded_canonical_tables:
                return True
            full = [0] * total_vars
            for idx_p, v_id in enumerate(ordered_vars):
                full[v_id] = assign[idx_p]
            tbl = canonicalize_partition_rgs(
                tuple(
                    tuple(full[c * domain_size + s] for s in range(domain_size))
                    for c in range(num_contexts)
                )
            )
            return tbl not in excluded_canonical_tables

        # Pick unassigned variable with minimum remaining allowed colors (MRV / DSATUR):
        best_u = -1
        best_avail = 0
        best_cnt = response_budget_r + 1
        best_deg = -1
        for u in range(n_ord):
            if assign[u] >= 0:
                continue
            av = _allowed_mask_for(u, max_used_color)
            if av == 0:
                return False
            cnt = av.bit_count()
            if cnt < best_cnt or (cnt == best_cnt and deg_bin[u] > best_deg):
                best_cnt = cnt
                best_avail = av
                best_u = u
                best_deg = deg_bin[u]
                if cnt == 1 and deg_bin[u] >= response_budget_r:
                    break

        tmp_av = best_avail
        while tmp_av:
            lsb = tmp_av & -tmp_av
            col = lsb.bit_length() - 1
            tmp_av ^= lsb
            assign[best_u] = col
            hypotheses_scored += 1
            # Check any multi-clause that just became fully assigned:
            ok_mc = True
            for mc_i in clauses_touching_pos[best_u]:
                mc = multi_clauses[mc_i]
                if all(assign[p1] >= 0 and assign[p2] >= 0 for p1, p2 in mc):
                    if not any(assign[p1] != assign[p2] for p1, p2 in mc):
                        ok_mc = False
                        break
            if ok_mc and _dfs_dsatur(assigned_count + 1, max(max_used_color, col)):
                return True
            assign[best_u] = -1
        return False

    found = _dfs_dsatur(len(best_clique), len(best_clique) - 1)
    if not found:
        return {"status": "UNSAT", "proposal": None, "hypotheses_scored": hypotheses_scored}

    full_out = [0] * total_vars
    for idx_p, v_id in enumerate(ordered_vars):
        full_out[v_id] = assign[idx_p]
    tbl_out = canonicalize_partition_rgs(
        tuple(
            tuple(full_out[c * domain_size + s] for s in range(domain_size))
            for c in range(num_contexts)
        )
    )
    return {"status": "SAT", "proposal": tbl_out, "hypotheses_scored": hypotheses_scored}


# ==============================================================================
# 2. Audit Reconciliation of `26a`/`26b` Static Cube vs Counterexample-Only Path
# ==============================================================================


def reconcile_26a_26b_static_cube_and_proposer_leak() -> dict[str, Any]:
    """Verify `26a`/`26b` historical receipts are untouched, reproduce the reviewer's exact
    `[0, 105]` (1-round full-score leak) vs `[0, 1, 2, 6, 9, 22, 41, 105]` (7-round pure
    counterexample-only ranking) audit on `F1_StaticCube3_SingleBitFlipConflict`, and prove exact
    infeasible-bound optimality without repeated-witness early exit.
    """
    _require(PATH_26A.is_file() and PATH_26B.is_file(), "Missing historical 26a/26b receipts")
    sha26a = hashlib.sha256(PATH_26A.read_bytes()).hexdigest()
    sha26b = hashlib.sha256(PATH_26B.read_bytes()).hexdigest()
    _require(sha26a == EXPECTED_26A_SHA256, f"26a receipt mutated: {sha26a}")
    _require(sha26b == EXPECTED_26B_SHA256, f"26b receipt mutated: {sha26b}")

    r26b = json.loads(PATH_26B.read_text(encoding="utf-8"))
    hist_f1_rounds = int(
        r26b["ad222q_anonymous_counterexample_question_discovery"]["families_evaluation"][
            "F1_AnonymousIsolatedPulse_StaticParityEmergence"
        ]["policies"]["static_minimax_1bit"]["cegis_rounds"]
    )
    _require(hist_f1_rounds == 1, f"Expected historical F1 JSON cegis_rounds == 1, got {hist_f1_rounds}")

    from llmopt.weightspace.phase_ad_followup26a_ad221q_and_ad222q_blind_freeze import (
        build_frozen_ad222q_anonymous_world_families,
    )

    fams = {f["family_id"]: f for f in build_frozen_ad222q_anonymous_world_families()}
    f1_worlds = fams["F1_AnonymousIsolatedPulse_StaticParityEmergence"]["worlds"]

    # Build evaluator-only oracle for F1 (`worlds` NEVER passed into `propose_f1_pure_cex`!):
    by_pub: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for w in f1_worlds:
        by_pub[int(w["public_obs"])].append(w)

    def _oracle_first_conflict(mask: int) -> tuple[int, int] | None:
        for _pub, fib in sorted(by_pub.items()):
            for b in (0, 1):
                bkt = [w for w in fib if ((mask >> int(w["latent_reg"])) & 1) == b]
                for i in range(len(bkt)):
                    for j in range(i + 1, len(bkt)):
                        if bkt[i]["y_next"] != bkt[j]["y_next"]:
                            return (int(bkt[i]["latent_reg"]), int(bkt[j]["latent_reg"]))
        return None

    # Pure counterexample-only ranking `(cex_unres, m)` over `0..255` (normalized `bit 0 == 0` -> `m` even?
    # Note: in `26b`, `range(256)` had bit 0 free so `1` has bit 0 == 1, giving `[0, 1, 2, 6, 9, 22, 41, 105]`!):
    cex_reg_pairs: list[tuple[int, int]] = []
    cur_m = 0
    pure_path = [0]
    while len(pure_path) < 64:
        wit_regs = _oracle_first_conflict(cur_m)
        if wit_regs is None:
            break
        cex_reg_pairs.append(wit_regs)
        cur_m = min(
            range(256),
            key=lambda m: (
                sum(1 for ra, rb in cex_reg_pairs if ((m >> ra) & 1) == ((m >> rb) & 1)),
                m,
            ),
        )
        pure_path.append(cur_m)

    _require(
        pure_path == [0, 1, 2, 6, 9, 22, 41, 105] and len(cex_reg_pairs) == 7,
        f"Expected pure counterexample path [0, 1, 2, 6, 9, 22, 41, 105] (7 rounds), got {pure_path}",
    )

    # Also run `propose_from_clauses_only` (`bit 0 == 0` normalized, `128` canonical hypotheses) to exhaustion
    # on `F1_StaticCube3` to confirm `Q_3` has a UNIQUE canonical 1-bit bipartition (`0x96` with `bit 0 == 0`,
    # complement of `0x69`!):
    clauses_f1: list[tuple[tuple[int, int, int], ...]] = []
    excluded_f1: set[tuple[tuple[int, ...], ...]] = set()
    certified_f1: list[str] = []
    while True:
        pr = propose_from_clauses_only(8, 1, 2, clauses_f1, excluded_f1)
        if pr["status"] == "UNSAT":
            break
        tbl = pr["proposal"]
        mask_val = sum(tbl[0][i] << i for i in range(8))
        wit_r = _oracle_first_conflict(mask_val)
        if wit_r is None:
            excluded_f1.add(tbl)
            certified_f1.append(hex(mask_val))
        else:
            clauses_f1.append(((0, wit_r[0], wit_r[1]),))
    _require(
        certified_f1 == ["0x96"],
        f"Expected unique normalized Q_3 cube bipartition ['0x96'] (complement 0x69), got {certified_f1}",
    )

    return {
        "historical_26a_sha256": sha26a,
        "historical_26b_sha256": sha26b,
        "task_relabeling": {
            "historical_name": "F1_AnonymousIsolatedPulse_StaticParityEmergence",
            "accurate_structural_label": "F1_StaticCube3_SingleBitFlipConflict (hypercube Q_3 conflict graph, 1 unique bipartition modulo complement)",
            "temporal_pulse_label": "TemporalTwoPacketPulse_EvenTickProbe (3 distinct 1-bit deadline partitions modulo complement: {x^y, y^z, x^y^z})",
        },
        "cegis_audit_correction": {
            "erroneous_2026_12_24_chat_claim_rounds": 4,
            "actual_26b_json_receipt_rounds": hist_f1_rounds,
            "actual_26b_mask_trajectory_with_full_score_first": [0, 105],
            "repaired_pure_counterexample_only_rounds": len(cex_reg_pairs),
            "repaired_pure_counterexample_only_mask_trajectory": pure_path,
            "exhaustive_normalized_cube3_partitions": certified_f1,
        },
    }


# ==============================================================================
# 3. Exact Product-Closure Temporal Two-Packet Pulse Verifier (Arbitrary `K >= 2`)
# ==============================================================================


class TemporalTwoPacketPulseVerifier:
    """Exact product-closure temporal verifier for the `K`-symbol-per-field two-packet pulse:
      - Field alphabet `Sigma = {0 .. K-1}`, domain of triples `D = K^3` (`idx = x + K*y + K^2*z`).
      - Hidden codebook permutation `code[raw_triple] -> anon_tok in {0 .. K^3-1}`.
      - Reset: initial two true answers `(y_0, y_1) = (0, 0)`.
      - Arbitrary clean prefix of any length `b >= 0` (covering both `b % 2 == 0` and `b % 2 == 1`).
      - Nominal legal worlds: `(Y_0, Y_1) = (0, 0)`, at least 2 clean packets between nominal faults
        (`cooldown in {0, 1, 2}`).
      - Two-packet pulse at onset `b`: true answer at `b + 2` is `c in Sigma`, misreported as the
        SAME false value `c_bad != c` in BOTH packet `b` (`<y_b, y_{b+1}, c_bad>`) and packet `b + 1`
        (`<y_{b+1}, c_bad, y_{b+3}>`), then clean `<c, y_{b+3}, y_{b+4}>` at `b + 2`.
      - Paid trusted probe queried ONLY on **even ticks** (`t % 2 == 0`):
          * `num_contexts == 1`: static query `table[0][anon_true_tok]`,
          * `num_contexts == K^3`: public-report-conditioned query `table[anon_wire_tok][anon_true_tok]`.
      - Checks BOTH `strict_lead` (`t = b + 1`, previous tick before first error!) and `deadline`
        (`t = b + 2`, first error tick!).
      - When a surviving nominal state exists at the target tick, reconstructs a **complete concrete
        pulse-vs-nominal trace pair from `t = 0`** with identical public reports and identical even-tick
        probe replies, returning its disjunctive paid-tick OR clause!
    """

    def __init__(self, K: int, code_raw_to_anon: tuple[int, ...]) -> None:
        _require(K >= 2 and len(code_raw_to_anon) == K**3, "Invalid K or codebook length")
        self.K = K
        self.D = K**3
        self.code = code_raw_to_anon
        inv = [0] * self.D
        for raw_i, an_i in enumerate(code_raw_to_anon):
            inv[an_i] = raw_i
        self.inv_code = tuple(inv)
        self.verifier_calls = 0
        self.product_states_visited = 0

    def _pack(self, x: int, y: int, z: int) -> int:
        K = self.K
        return x + K * y + (K * K) * z

    def _unpack(self, raw: int) -> tuple[int, int, int]:
        K = self.K
        return (raw % K, (raw // K) % K, raw // (K * K))

    def _filter_belief(
        self,
        belief: frozenset[tuple[int, int]],
        raw_wire_pkt: int,
        even_phase: bool,
        table: tuple[tuple[int, ...], ...],
        expected_reply: int,
        num_contexts: int,
    ) -> frozenset[tuple[int, int]]:
        K = self.K
        K2 = K * K
        ctx = 0 if num_contexts == 1 else self.code[raw_wire_pkt]
        row = table[ctx]
        nxt: set[tuple[int, int]] = set()
        for pair_xy, cd in belief:
            # pair_xy = Y_t + K * Y_{t+1}
            for y2 in range(K):
                cand_raw = pair_xy + K2 * y2
                if cand_raw != raw_wire_pkt and cd > 0:
                    continue
                if even_phase and row[self.code[cand_raw]] != expected_reply:
                    continue
                cd_nxt = 2 if cand_raw != raw_wire_pkt else (cd - 1 if cd > 0 else 0)
                nxt.add((cand_raw // K, cd_nxt))
        return frozenset(nxt)

    def _reconstruct_nominal_history(
        self,
        wire_raw_seq: list[int],
        true_raw_seq: list[int],
        table: tuple[tuple[int, ...], ...],
        num_contexts: int,
    ) -> list[int]:
        """Find an explicit nominal triple trace `nom_raw_seq[0..T]` starting from `(Y_0, Y_1) = (0, 0)`
        with `>= 2` clean ticks between faults (`wire_raw_seq[t] != nom_raw_seq[t]`) and matching
        `table` replies at all even ticks `t <= T`.
        """
        K = self.K
        K2 = K * K
        T_len = len(wire_raw_seq)
        # Forward DP keeping parent pointers over `(t, pair_xy, cd)`:
        layers: list[dict[tuple[int, int], tuple[tuple[int, int] | None, int]]] = [
            {(0, 0): (None, -1)}
        ]
        for t in range(T_len):
            w_pkt = wire_raw_seq[t]
            tr_pkt = true_raw_seq[t]
            even_ph = (t % 2) == 0
            ctx = 0 if num_contexts == 1 else self.code[w_pkt]
            exp_rep = table[ctx][self.code[tr_pkt]] if even_ph else -1
            cur_map = layers[-1]
            nxt_map: dict[tuple[int, int], tuple[tuple[int, int] | None, int]] = {}
            for (pair_xy, cd), _par in sorted(cur_map.items()):
                for y2 in range(K):
                    cand_raw = pair_xy + K2 * y2
                    if cand_raw != w_pkt and cd > 0:
                        continue
                    if even_ph and table[ctx][self.code[cand_raw]] != exp_rep:
                        continue
                    cd_nxt = 2 if cand_raw != w_pkt else (cd - 1 if cd > 0 else 0)
                    st_nxt = (cand_raw // K, cd_nxt)
                    if st_nxt not in nxt_map:
                        nxt_map[st_nxt] = ((pair_xy, cd), cand_raw)
            _require(len(nxt_map) > 0, "Expected non-empty nominal survival in trace reconstruction")
            layers.append(nxt_map)

        # Backtrack lexicographically first surviving final state:
        cur_st = sorted(layers[-1].keys())[0]
        nom_seq: list[int] = []
        for t in range(T_len, 0, -1):
            prev_st, cand_raw = layers[t][cur_st]
            nom_seq.append(cand_raw)
            if prev_st is not None:
                cur_st = prev_st
        nom_seq.reverse()
        return nom_seq

    def verify(
        self,
        table: tuple[tuple[int, ...], ...],
        stage: str = "deadline",
    ) -> dict[str, Any]:
        """Verify `table` (`stage in {'deadline', 'strict_lead'}`) by complete reachable clean-prefix
        product BFS. Returns `{'ok': True}` on complete product closure, or `{'ok': False, ...}`
        with a complete concrete counterexample trace pair and its paid-tick OR clause!
        """
        _require(stage in ("deadline", "strict_lead"), f"Invalid stage: {stage}")
        self.verifier_calls += 1
        K = self.K
        K2 = K * K
        num_contexts = len(table)

        # BFS over all reachable clean-prefix states `(pair_xy, belief_after_prefix, next_tick_parity)`
        # keeping shortest clean prefix `true_prefix_triples` from `t = 0` (`pair_xy = (0, 0)`):
        init_belief = frozenset([(0, 0)])
        start_node = (0, init_belief, 0)  # `(y_b + K*y_{b+1} = 0, belief, b % 2 = 0)`
        queue = collections.deque([start_node])
        prefix_of: dict[tuple[int, frozenset[tuple[int, int]], int], tuple[int, ...]] = {
            start_node: ()
        }

        while queue:
            pair_xy, bel, ph = queue.popleft()
            self.product_states_visited += 1
            pref = prefix_of[(pair_xy, bel, ph)]
            for y2 in range(K):
                tr_raw = pair_xy + K2 * y2
                ctx = 0 if num_contexts == 1 else self.code[tr_raw]
                rep = table[ctx][self.code[tr_raw]] if (ph == 0) else -1
                bel_nxt = self._filter_belief(bel, tr_raw, ph == 0, table, rep, num_contexts)
                _require(len(bel_nxt) > 0, "Clean prefix falsely rejected (impossible for nominal self-inclusion)")
                nxt_node = (tr_raw // K, bel_nxt, ph ^ 1)
                if nxt_node not in prefix_of:
                    prefix_of[nxt_node] = pref + (tr_raw,)
                    queue.append(nxt_node)

        # Test all reachable clean-prefix onset states `(pair_ab, bel_b, ph_b)` against every
        # 2-packet isolated pulse `(c_true != c_bad)`:
        for (pair_ab, bel_b, ph_b), clean_pref in prefix_of.items():
            a_val = pair_ab % K
            b1_val = pair_ab // K
            for c_true in range(K):
                tr_b = self._pack(a_val, b1_val, c_true)
                for c_bad in range(K):
                    if c_bad == c_true:
                        continue
                    w_b = self._pack(a_val, b1_val, c_bad)
                    ctx_b = 0 if num_contexts == 1 else self.code[w_b]
                    rep_b = table[ctx_b][self.code[tr_b]] if (ph_b == 0) else -1
                    bel_b1 = self._filter_belief(bel_b, w_b, ph_b == 0, table, rep_b, num_contexts)

                    for d_val in range(K):
                        tr_b1 = self._pack(b1_val, c_true, d_val)
                        w_b1 = self._pack(b1_val, c_bad, d_val)
                        ctx_b1 = 0 if num_contexts == 1 else self.code[w_b1]
                        rep_b1 = table[ctx_b1][self.code[tr_b1]] if (ph_b == 1) else -1
                        bel_b2 = self._filter_belief(bel_b1, w_b1, ph_b == 1, table, rep_b1, num_contexts)

                        if stage == "strict_lead":
                            if len(bel_b2) > 0:
                                wire_seq = list(clean_pref) + [w_b, w_b1]
                                true_seq = list(clean_pref) + [tr_b, tr_b1]
                                nom_seq = self._reconstruct_nominal_history(
                                    wire_seq, true_seq, table, num_contexts
                                )
                                return self._format_counterexample(wire_seq, true_seq, nom_seq, num_contexts)
                        else:
                            if len(bel_b2) == 0:
                                continue
                            for e_val in range(K):
                                tr_b2 = self._pack(c_true, d_val, e_val)
                                w_b2 = tr_b2  # clean from b + 2 onward!
                                ctx_b2 = 0 if num_contexts == 1 else self.code[w_b2]
                                rep_b2 = table[ctx_b2][self.code[tr_b2]] if (ph_b == 0) else -1
                                bel_b3 = self._filter_belief(
                                    bel_b2, w_b2, ph_b == 0, table, rep_b2, num_contexts
                                )
                                if len(bel_b3) > 0:
                                    wire_seq = list(clean_pref) + [w_b, w_b1, w_b2]
                                    true_seq = list(clean_pref) + [tr_b, tr_b1, tr_b2]
                                    nom_seq = self._reconstruct_nominal_history(
                                        wire_seq, true_seq, table, num_contexts
                                    )
                                    return self._format_counterexample(
                                        wire_seq, true_seq, nom_seq, num_contexts
                                    )

        return {"ok": True, "reachable_clean_prefix_product_states": len(prefix_of)}

    def _format_counterexample(
        self,
        wire_raw: list[int],
        true_raw: list[int],
        nom_raw: list[int],
        num_contexts: int,
    ) -> dict[str, Any]:
        wire_anon = [self.code[w] for w in wire_raw]
        true_anon = [self.code[u] for u in true_raw]
        nom_anon = [self.code[v] for v in nom_raw]
        clause_lits: list[tuple[int, int, int]] = []
        seen_lits: set[tuple[int, int, int]] = set()
        for t in range(0, len(wire_anon), 2):
            ta, na = true_anon[t], nom_anon[t]
            if ta != na:
                ctx = 0 if num_contexts == 1 else wire_anon[t]
                lit = (ctx, min(ta, na), max(ta, na))
                if lit not in seen_lits:
                    seen_lits.add(lit)
                    clause_lits.append(lit)
        return {
            "ok": False,
            "onset_tick": len(wire_raw) - (2 if len(wire_raw) >= 2 and wire_raw[-1] != true_raw[-1] else 3),
            "wire_anon_trace": wire_anon,
            "pulse_true_anon_trace": true_anon,
            "nominal_twin_anon_trace": nom_anon,
            "paid_even_tick_or_clause": tuple(clause_lits),
        }


# ==============================================================================
# 4. Run Independent Temporal CEGIS: 256 Shuffles (`41000..41255`) + `r`-Minima
# ==============================================================================


def run_exhaustive_binary_deadline_cegis_one_shuffle(seed: int) -> dict[str, Any]:
    """Run exhaustive binary (`K = 2, r = 2, static`) CEGIS until UNSAT on deterministic shuffle `seed`."""
    rng = random.Random(seed)
    perm = list(range(8))
    rng.shuffle(perm)
    code = tuple(perm)

    verifier = TemporalTwoPacketPulseVerifier(K=2, code_raw_to_anon=code)
    clauses: list[tuple[tuple[int, int, int], ...]] = []
    excluded: set[tuple[tuple[int, ...], ...]] = set()
    certified_tables: list[tuple[int, ...]] = []
    trace_log: list[dict[str, Any]] = []
    total_hypotheses_scored = 0
    refutations = 0

    while True:
        pr = propose_from_clauses_only(8, 1, 2, clauses, excluded)
        total_hypotheses_scored += int(pr["hypotheses_scored"])
        if pr["status"] == "UNSAT":
            break
        tbl = pr["proposal"]
        vres = verifier.verify(tbl, stage="deadline")
        if vres["ok"]:
            excluded.add(tbl)
            certified_tables.append(tbl[0])
            trace_log.append(
                {
                    "event": "CERTIFIED_SUCCESS",
                    "table_row0": list(tbl[0]),
                    "product_states": vres["reachable_clean_prefix_product_states"],
                }
            )
        else:
            refutations += 1
            cl = vres["paid_even_tick_or_clause"]
            trace_log.append(
                {
                    "event": "REFUTED_COUNTEREXAMPLE",
                    "table_row0": list(tbl[0]),
                    "paid_or_clause": [list(lit) for lit in cl],
                    "wire_anon": vres["wire_anon_trace"],
                    "pulse_anon": vres["pulse_true_anon_trace"],
                    "nominal_anon": vres["nominal_twin_anon_trace"],
                }
            )
            if not cl:
                # Impossible to separate even with unlimited responses on this pair; block proposal:
                excluded.add(tbl)
            else:
                clauses.append(cl)

    # Evaluator-only post-hoc check (NEVER visible to proposer!): decode the discovered anonymous
    # partitions back to raw `(x, y, z)` coordinates and confirm they equal `{x^y, y^z, x^y^z}`!
    decoded_raw_masks: list[int] = []
    for row0 in certified_tables:
        raw_bits = [row0[code[raw_i]] for raw_i in range(8)]
        if raw_bits[0] == 1:
            raw_bits = [1 - b for b in raw_bits]
        decoded_raw_masks.append(sum(raw_bits[i] << i for i in range(8)))

    return {
        "seed": seed,
        "certified_partition_count": len(certified_tables),
        "refutations": refutations,
        "verifier_calls": verifier.verifier_calls,
        "verifier_product_states_visited": verifier.product_states_visited,
        "proposer_hypotheses_scored": total_hypotheses_scored,
        "decoded_raw_canonical_masks": sorted(decoded_raw_masks),
        "trace_log": trace_log,
    }


def find_minimum_response_alphabet_r(
    K: int,
    stage: str,
    public_conditioned: bool,
    seed: int = 41000,
    max_r: int = 12,
) -> dict[str, Any]:
    """Increase response budget `r = 1, 2, ...` from `1` until the pure counterexample-only CEGIS
    loop discovers and certifies a valid partition (`0` hints, shuffled anonymous codebook).
    """
    D = K**3
    C = D if public_conditioned else 1
    rng = random.Random(f"{seed}-K{K}-{stage}-{public_conditioned}")
    perm = list(range(D))
    rng.shuffle(perm)
    code = tuple(perm)
    verifier = TemporalTwoPacketPulseVerifier(K=K, code_raw_to_anon=code)

    per_r_history: list[dict[str, Any]] = []
    t0 = time.perf_counter_ns()
    for r in range(1, max_r + 1):
        clauses: list[tuple[tuple[int, int, int], ...]] = []
        excluded: set[tuple[tuple[int, ...], ...]] = set()
        hyps_r = 0
        refs_r = 0
        smallest_unseparable_witness = None

        while True:
            pr = propose_from_clauses_only(D, C, r, clauses, excluded)
            hyps_r += int(pr["hypotheses_scored"])
            if pr["status"] == "UNSAT":
                per_r_history.append(
                    {
                        "r": r,
                        "feasible": False,
                        "refutations": refs_r,
                        "hypotheses_scored": hyps_r,
                        "last_witness": smallest_unseparable_witness,
                    }
                )
                break
            tbl = pr["proposal"]
            vres = verifier.verify(tbl, stage=stage)
            if vres["ok"]:
                elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
                per_r_history.append(
                    {
                        "r": r,
                        "feasible": True,
                        "refutations": refs_r,
                        "hypotheses_scored": hyps_r,
                    }
                )
                return {
                    "K": K,
                    "stage": stage,
                    "query_mode": "public_report_conditioned" if public_conditioned else "fixed_static",
                    "minimum_response_alphabet_r": r,
                    "total_verifier_calls": verifier.verifier_calls,
                    "total_wall_ms": round(elapsed_ms, 3),
                    "budget_escalation_history": per_r_history,
                }
            refs_r += 1
            smallest_unseparable_witness = {
                "wire_anon": vres["wire_anon_trace"],
                "pulse_anon": vres["pulse_true_anon_trace"],
                "nominal_anon": vres["nominal_twin_anon_trace"],
            }
            cl = vres["paid_even_tick_or_clause"]
            if not cl:
                per_r_history.append(
                    {
                        "r": r,
                        "feasible": False,
                        "refutations": refs_r,
                        "hypotheses_scored": hyps_r,
                        "identical_paid_ticks_impossibility_witness": smallest_unseparable_witness,
                    }
                )
                break
            clauses.append(cl)

    raise ValueError(f"No valid response alphabet <= {max_r} found for K={K}, stage={stage}")


def freeze_followup28a(
    out_path: Path = DEFAULT_OUT,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    if checkpoint_path is None:
        checkpoint_path = out_path.parent / "phase_ad_followup28a_checkpoint.jsonl"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    cached_cases: dict[str, Any] = {}
    if checkpoint_path.is_file():
        for ln in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                cached_cases[str(obj["case_key"])] = obj["payload"]

    def _stream_case(case_key: str, payload: Any) -> None:
        with checkpoint_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"case_key": case_key, "payload": payload}) + "\n")
            fh.flush()

    if "reconcile_26a_26b" in cached_cases:
        reconciled = cached_cases["reconcile_26a_26b"]
    else:
        reconciled = reconcile_26a_26b_static_cube_and_proposer_leak()
        _stream_case("reconcile_26a_26b", reconciled)
    print("[28a] 1/3 reconcile_26a_26b complete", flush=True)

    # Run all 256 shuffles `41000..41255` on binary (`K = 2, r = 2`) static deadline discovery:
    t0_shuf = time.perf_counter_ns()
    first_trace_41000: dict[str, Any] = {}
    ref_counts: list[int] = []
    ver_counts: list[int] = []
    hyp_counts: list[int] = []
    all_found_exact_three = True

    # Expected raw masks for `{x^y (0,1,1,0,0,1,1,0 = 0x66 = 102), y^z (0,0,1,1,1,1,0,0 = 0x3c = 60),
    # x^y^z (0,1,1,0,1,0,0,1 = 0x96 = 150)}` under raw indexing `x + 2*y + 4*z` (`bit 0 == 0`):
    # Let's check raw indexing `i = x + 2*y + 4*z`:
    #   i=0(0,0,0): x^y=0, y^z=0, x^y^z=0
    #   i=1(1,0,0): x^y=1, y^z=0, x^y^z=1
    #   i=2(0,1,0): x^y=1, y^z=1, x^y^z=1
    #   i=3(1,1,0): x^y=0, y^z=1, x^y^z=0
    #   i=4(0,0,1): x^y=0, y^z=1, x^y^z=1
    #   i=5(1,0,1): x^y=1, y^z=1, x^y^z=0
    #   i=6(0,1,1): x^y=1, y^z=0, x^y^z=0
    #   i=7(1,1,1): x^y=0, y^z=0, x^y^z=1
    #   -> x^y = 2+4+16+32 = 54? Wait: 2^1 + 2^2 + 2^5 + 2^6 = 2 + 4 + 32 + 64 = 102!
    #   -> y^z = 2^2 + 2^3 + 2^4 + 2^5 = 4 + 8 + 16 + 32 = 60!
    #   -> x^y^z = 2^1 + 2^2 + 2^4 + 2^7 = 2 + 4 + 16 + 128 = 150!
    expected_raw_3 = [60, 102, 150]

    for sd in range(41000, 41256):
        run_s = run_exhaustive_binary_deadline_cegis_one_shuffle(sd)
        if sd == 41000:
            first_trace_41000 = run_s
        ref_counts.append(int(run_s["refutations"]))
        ver_counts.append(int(run_s["verifier_calls"]))
        hyp_counts.append(int(run_s["proposer_hypotheses_scored"]))
        if run_s["decoded_raw_canonical_masks"] != expected_raw_3:
            all_found_exact_three = False

    shuf_ms = (time.perf_counter_ns() - t0_shuf) / 1e6
    _require(all_found_exact_three, "Not all 256 shuffles recovered the exact 3 deadline partitions!")
    print(f"[28a] 2/3 all 256 shuffles 41000..41255 complete in {round(shuf_ms, 2)} ms", flush=True)

    # Minimum response alphabet grid across `K in {2, 3}`, `stage in {deadline, strict_lead}`,
    # `mode in {fixed_static, public_report_conditioned}` (resuming from verified checkpoint rows!):
    minima_grid: dict[str, Any] = {}
    for K_val in (2, 3):
        for stg in ("deadline", "strict_lead"):
            for pub_c in (False, True):
                key = f"K{K_val}_{stg}_{'public_conditioned' if pub_c else 'fixed_static'}"
                if key in cached_cases:
                    minima_grid[key] = cached_cases[key]
                else:
                    minima_grid[key] = find_minimum_response_alphabet_r(
                        K=K_val, stage=stg, public_conditioned=pub_c, seed=41000, max_r=10
                    )
                    _stream_case(key, minima_grid[key])
                print(
                    f"[28a] grid {key} -> min_r={minima_grid[key]['minimum_response_alphabet_r']} "
                    f"({minima_grid[key]['total_wall_ms']} ms)",
                    flush=True,
                )

    _require(
        minima_grid["K2_deadline_fixed_static"]["minimum_response_alphabet_r"] == 2
        and minima_grid["K2_deadline_public_conditioned"]["minimum_response_alphabet_r"] == 2
        and minima_grid["K2_strict_lead_fixed_static"]["minimum_response_alphabet_r"] == 4
        and minima_grid["K2_strict_lead_public_conditioned"]["minimum_response_alphabet_r"] == 3,
        f"Unexpected K=2 r-minima: {minima_grid}",
    )
    _require(
        minima_grid["K3_deadline_fixed_static"]["minimum_response_alphabet_r"] == 3
        and minima_grid["K3_deadline_public_conditioned"]["minimum_response_alphabet_r"] == 2
        and minima_grid["K3_strict_lead_fixed_static"]["minimum_response_alphabet_r"] == 9
        and minima_grid["K3_strict_lead_public_conditioned"]["minimum_response_alphabet_r"] == 3,
        f"Unexpected K=3 r-minima: {minima_grid}",
    )

    receipt = {
        "schema_version": "phase_ad_followup28a_ad222q_repairs_and_precomparison_temporal_cegis.v1",
        "pre_comparison_provenance": {
            "ad222q_replay_zip_sha256": "16492ac4116ee8133ad6070be45e1e223381d6c3b115ab85d018a135ee210aee",
            "files_read_before_commit1": ["protocol.md"],
            "replay_or_findings_or_strict_lean_opened_before_commit1": False,
        },
        "followup26_audit_repairs": reconciled,
        "temporal_pulse_256_shuffles_41000_to_41255": {
            "shuffle_count": 256,
            "shuffles_recovering_all_3_partitions": 256,
            "first_run_seed_41000": first_trace_41000,
            "refutations_min_median_max": [
                min(ref_counts),
                sorted(ref_counts)[128],
                max(ref_counts),
            ],
            "verifier_calls_min_median_max": [
                min(ver_counts),
                sorted(ver_counts)[128],
                max(ver_counts),
            ],
            "proposer_hypotheses_scored_total": sum(hyp_counts),
            "total_256_shuffles_wall_ms": round(shuf_ms, 3),
        },
        "minimum_response_alphabet_grid_K2_and_K3": {
            k: {
                "minimum_r": v["minimum_response_alphabet_r"],
                "total_verifier_calls": v["total_verifier_calls"],
                "total_wall_ms": v["total_wall_ms"],
                "escalation": v["budget_escalation_history"],
            }
            for k, v in minima_grid.items()
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    res = freeze_followup28a()
    print(
        json.dumps(
            {
                "status": "FROZEN_28A_PASS",
                "f1_pure_cex_rounds": res["followup26_audit_repairs"]["cegis_audit_correction"][
                    "repaired_pure_counterexample_only_rounds"
                ],
                "f1_pure_cex_path": res["followup26_audit_repairs"]["cegis_audit_correction"][
                    "repaired_pure_counterexample_only_mask_trajectory"
                ],
                "shuffles_256_ok": res["temporal_pulse_256_shuffles_41000_to_41255"][
                    "shuffles_recovering_all_3_partitions"
                ],
                "seed_41000_refs_and_vers": [
                    res["temporal_pulse_256_shuffles_41000_to_41255"]["first_run_seed_41000"]["refutations"],
                    res["temporal_pulse_256_shuffles_41000_to_41255"]["first_run_seed_41000"]["verifier_calls"],
                ],
                "r_minima": {
                    k: v["minimum_r"] for k, v in res["minimum_response_alphabet_grid_K2_and_K3"].items()
                },
            },
            indent=2,
        )
    )
