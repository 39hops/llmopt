"""Phase AD Follow-Up 4 (Independent Replay of AD2.4-L & AD2.5-Q, Standalone Transcript Verifier, and Pre-Frozen Fresh Generator Distributions):

1. Independent Clean-Room Replay of Exposed `AD2.4-L` Identity Discovery & Audit (`EXPOSED_RESEARCH_PACKET_AD24_L`):
   - Enumerates the binary expression language (`<= 4` variables, `<= 3` calls/side, `<= 4` total):
     `1,428` expression trees -> `36,478` unordered pairs -> `1,728` canonical candidates.
   - Runs anonymous sparse table discovery (`seed = 2026122204`, `60` tables of sizes `8..13` at `15%`
     visibility = `1,000 / 6,790` entries):
       * `panel0` (relabeled cyclic addition): `11` surviving equations (incl. `a*b=b*a`, literal
         `((a*b)*c)=(a*(b*c))` with `103` evaluable / `12` distinct-call support across `9` tables,
         and rule 0 `((a*b)*c)=((a*c)*b)`), reducing to `1` substantive non-tautological symmetric law;
       * `panel1` (random tables): `0` survivors;
       * `panel2` (independent output relabeling): `2` survivors implied by commutativity alone.
   - Replays all `30` replication panels (`25/30` literal associativity; `30/30` commutativity +
     `((a*b)*c)=((b*c)*a)`).
   - Replays all `100` archived size-24 fake tables & `200` clean controls (`0/200` clean false positives,
     `100/100` exhaustive fake detections, `0/100` from original AD2.3 queries alone, `19/100` fresh random 45,
     `10/100` & `17/100` random top-up direct/conditional, `10/100` & `20/100` swap-audit direct/conditional,
     `100/100` continued swap checks at median `56.5` / max `82`, `3/100` close without Latin last-symbol
     elimination) and verifies all `100` proof chains with an independent scalar checker.
   - Replays the post-hoc fixed-point identity diagnostic (`e*e=e => e*x=x`): `100/100` on the biased archive
     (median `15.0`, max `44`) vs `1,200 / 7,800` (`15.38%`) across all single switches and
     `786 / 4,855` (`16.19%`) across transcript-compatible switches.

2. Independent Clean-Room Replay & Standalone Transcript Verification of Exposed `AD2.5-Q` (`EXPOSED_RESEARCH_PACKET_AD25_Q`):
   - Replays all `1,900` benchmark tables x `7` single-cell policies = `13,300` primary/control episodes
     (`4,366` detections) and all `1,900` random whole-equation (`triple`) control episodes:
       * Primary 600-table comparison (`uniform`, `keep`, `keep3` at `n = 24`, cap `45`):
         - `learned` (`4l + g - 4p + v + 5[h>0] - [f>0] + 5[v>0] + [v>1]`): `290 / 600` (`298` touches, `97.32%` witness|touch)
         - `random` cells: `107 / 600` (`+30.50 pp`, `[+25.83, +35.17]`, `350` touches, `30.57%` witness|touch)
         - `tension` (observed degree tension): `219 / 600` (`+11.83 pp`, `[+7.00, +16.67]`)
         - `most_votes`: `252 / 600` (`+6.33 pp`, `[+1.17, +11.67]`, `312` touches, `80.77%` witness|touch)
         - `random_rule`: `165 / 600` (`+20.83 pp`, `[+15.83, +26.00]`)
         - `no_output` (drop output-frequency features): `309 / 600` (`-3.17 pp`, `[-8.00, +1.67]`)
         - `no_votes` (drop vote features): `261 / 600` (`+4.83 pp`, `[-0.17, +9.83]`)
         - `random_whole_equations` (`triple`): **`310 / 600`** (`-3.33 pp`, `[-8.67, +2.17]`, `337` touches, `91.99%` witness|touch)
           — explicitly preserving the honest negative/null result of the learned 14-feature single-cell rule
           against random whole equations and against dropping output-frequency features!
   - Runs a standalone transcript-only verifier (`verify_ad25q_transcripts_standalone`, zero solver/generator
     imports) over all `15,200` transcripts + `100` full move-by-move scalar 14-feature decision replays.

3. Pre-Frozen Fresh Generator Distributions (`FROZEN_BEFORE_EVALUATION`):
   - Locks `FROZEN_FRESH_GENERATORS_PROTOCOL` SHA-256 to
     `logs/research_2026_12_22ad/phase_ad_followup4_frozen_fresh_generators_protocol0.json` prior to scoring.
   - Evaluates the frozen `AD2.5-Q` policy, `random_cells`, `degree_tension_observed`, `most_votes`,
     `no_output_ablation`, `random_whole_equations`, and mandatory `shuffled_order_of_same_final_queries`
     controls across `7` genuinely fresh generator distributions (`120` trials each = `840` fresh tables,
     `6,720` verified episodes), including new composite orders (`22, 26, 30`), non-cyclic elementary
     abelian factor `Z_2 x Z_2 x Z_6`, coupled mod-6 four-symbol exchanges, odd-prime affine non-associative
     quasigroups (`y = 2(a+b) mod 19` with zero switches), and clean multi-size abelian controls.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import ctypes as ct
from functools import lru_cache
import hashlib
from itertools import combinations, combinations_with_replacement, permutations, product
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL_OUT = (
    REPO_ROOT / "logs" / "research_2026_12_22ad" / "phase_ad_followup4_frozen_fresh_generators_protocol0.json"
)
DEFAULT_RECEIPT_OUT = (
    REPO_ROOT / "logs" / "research_2026_12_22ad" / "phase_ad_followup4_ad24l_ad25q_replay_and_fresh_trials0.json"
)

FROZEN_AD25Q_WEIGHTS: tuple[int, ...] = (4, 0, 0, 1, -4, 1, 0, 0, 5, -1, 0, 0, 5, 1)
AD25Q_FEATURE_NAMES: tuple[str, ...] = (
    "min_degree",
    "max_degree",
    "min_output",
    "max_output",
    "common_neighbors",
    "votes",
    "conflicting_votes",
    "min_degree_used",
    "max_degree_used",
    "min_output_seen",
    "max_output_seen",
    "paths_exist",
    "votes_exist",
    "votes_multiple",
)

FROZEN_FRESH_GENERATORS_PROTOCOL: dict[str, Any] = {
    "protocol_id": "phase_ad_followup4_fresh_generator_distributions_v1",
    "date_utc": "2026-12-22",
    "exposed_packets_isolated": ["AD2.1", "AD2.2", "AD2.3", "AD2.4-L", "AD2.5-Q"],
    "frozen_ad25q_weights": list(FROZEN_AD25Q_WEIGHTS),
    "budget_formula": "floor(0.15 * n * (n + 1) / 2)",
    "trials_per_distribution": 120,
    "seed_base": 3801000,
    "evaluated_arms": [
        "learned_ad25q",
        "random_cells",
        "degree_tension_observed",
        "most_votes",
        "no_output_ablation",
        "random_whole_equations",
        "shuffled_final_queries_of_learned",
        "shuffled_final_queries_of_whole_equations",
    ],
    "fresh_distributions": [
        {
            "id": "Fresh_Size22_IdentityPreserving_1Switch",
            "dist_code": 401,
            "n": 22,
            "base_algebra": "cyclic_Z22",
            "corruption": "1_uniform_identity_preserving_half_shift_switch",
            "expected_associative": False,
        },
        {
            "id": "Fresh_Size26_IdentityPreserving_2Switches",
            "dist_code": 402,
            "n": 26,
            "base_algebra": "cyclic_Z26",
            "corruption": "2_uniform_identity_preserving_half_shift_switches",
            "expected_associative": False,
        },
        {
            "id": "Fresh_Size30_Z15xZ2_IdentityPreserving_1Switch",
            "dist_code": 403,
            "n": 30,
            "base_algebra": "direct_product_Z15xZ2",
            "corruption": "1_uniform_identity_preserving_z2_bit_switch",
            "expected_associative": False,
        },
        {
            "id": "Fresh_Size24_ElementaryAbelian_Z2xZ2xZ6_1Switch",
            "dist_code": 404,
            "n": 24,
            "base_algebra": "non_cyclic_Z2xZ2xZ6",
            "corruption": "1_uniform_identity_preserving_involution_switch",
            "expected_associative": False,
        },
        {
            "id": "Fresh_Size24_Order3Coset_CycleSwitch_IdentityPreserving",
            "dist_code": 405,
            "n": 24,
            "base_algebra": "cyclic_Z24",
            "corruption": "1_uniform_identity_preserving_3x3_order3_coset_latin_trade",
            "expected_associative": False,
        },
        {
            "id": "Fresh_Size19_AffineDoubleSum_OddPrimeQuasigroup",
            "dist_code": 406,
            "n": 19,
            "base_algebra": "relabeled_2_times_a_plus_b_mod_19",
            "corruption": "zero_switches_globally_nonassociative_commutative_quasigroup",
            "expected_associative": False,
        },
        {
            "id": "Fresh_Clean_Abelian_Controls_22_26_30",
            "dist_code": 407,
            "n": -1,
            "base_algebra": "clean_relabeled_Z22_Z26_Z15xZ2_cycle",
            "corruption": "none_clean_control",
            "expected_associative": True,
        },
    ],
}


# ===========================================================================
# Part 1: Independent Clean-Room Replay of AD2.4-L
# ===========================================================================

def _tree_leaves(t: Any) -> list[int]:
    return [t] if isinstance(t, int) else _tree_leaves(t[0]) + _tree_leaves(t[1])


def _tree_show(t: Any) -> str:
    return "abcd"[t] if isinstance(t, int) else f"({_tree_show(t[0])}*{_tree_show(t[1])})"


def _tree_rename(t: Any, d: dict[int, int]) -> Any:
    return d.setdefault(t, len(d)) if isinstance(t, int) else (_tree_rename(t[0], d), _tree_rename(t[1], d))


def _canonical_pair(a: Any, b: Any) -> tuple[Any, Any]:
    def _ren(x: Any, y: Any) -> tuple[Any, Any]:
        d: dict[int, int] = {}
        return (_tree_rename(x, d), _tree_rename(y, d))

    return min(_ren(a, b), _ren(b, a), key=lambda p: (_tree_show(p[0]), _tree_show(p[1])))


@lru_cache(maxsize=1)
def enumerate_ad24l_equation_candidates() -> tuple[int, int, list[tuple[Any, Any]]]:
    levels: list[list[Any]] = [list(range(4))]
    for size in range(1, 4):
        levels.append([z for i in range(size) for z in product(levels[i], levels[size - 1 - i])])
    pairs = set()
    examined = 0
    for i, A in enumerate(levels):
        for j in range(i, len(levels)):
            if i + j > 4:
                continue
            it = combinations(A, 2) if i == j else product(A, levels[j])
            for a, b in it:
                pairs.add(_canonical_pair(a, b))
                examined += 1
    return sum(map(len, levels)), examined, sorted(pairs, key=lambda p: (_tree_show(p[0]), _tree_show(p[1])))


@lru_cache(maxsize=64)
def _eval_domain(n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.indices((n,) * k, dtype=np.int16).reshape(k, -1)
    distinct = np.ones(x.shape[1], dtype=bool)
    for a, b in combinations(x, 2):
        distinct &= a != b
    return x, distinct


def _eval_tree(t: Any, M: np.ndarray, x: np.ndarray, calls: list[np.ndarray]) -> np.ndarray:
    if isinstance(t, int):
        return x[t]
    i = _eval_tree(t[0], M, x, calls)
    j = _eval_tree(t[1], M, x, calls)
    calls.append(len(M) * i + j)
    return np.where((i >= 0) & (j >= 0), M[i, j], -1)


def _inspect_candidate(a: Any, b: Any, tables: list[np.ndarray]) -> dict[str, Any] | None:
    k = len(set(_tree_leaves(a) + _tree_leaves(b)))
    support = seen = panels = 0
    for M in tables:
        x, distinct = _eval_domain(len(M), k)
        calls: list[np.ndarray] = []
        u = _eval_tree(a, M, x, calls)
        v = _eval_tree(b, M, x, calls)
        ok = (u >= 0) & (v >= 0)
        if (ok & (u != v)).any():
            return None
        seen += int(ok.sum())
        ok = ok & distinct
        for c1, c2 in combinations(calls, 2):
            ok &= c1 != c2
        support += int(ok.sum())
        panels += int(ok.any())
    if support >= 12 and panels >= 5:
        return {
            "tree": [a, b],
            "text": f"{_tree_show(a)}={_tree_show(b)}",
            "arity": k,
            "seen": seen,
            "support": support,
            "panels": panels,
        }
    return None


def _symmetry_reduce_rules(rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rules:
        sigs = []
        taut = False
        for perm in permutations(range(r["arity"])):
            def _fmt(t: Any) -> str:
                return str(perm[t]) if isinstance(t, int) else "(" + ",".join(sorted((_fmt(t[0]), _fmt(t[1])))) + ")"

            s_a, s_b = sorted((_fmt(r["tree"][0]), _fmt(r["tree"][1])))
            if s_a == s_b:
                taut = True
                break
            sigs.append((s_a, s_b))
        if not taut and sigs:
            out.setdefault(min(sigs), r)
    return list(out.values())


def _regenerate_ad23_archive_transcripts() -> list[dict[str, Any]]:
    """Deterministically regenerate the 200 historical AD2.3 `skip, assoc=True` transcripts (`n=24` and `n=31`)
    and the 100 size-24 `distinct_latin_alternative` tables (`seed = 234000 + s + 1000*n`).
    """
    records: list[dict[str, Any]] = []
    for n_c in (24, 31):
        iu, ju = np.triu_indices(n_c)
        N_unord = len(iu)
        bgt = round(0.15 * N_unord)
        for sd in range(100):
            rng = np.random.default_rng(234000 + sd + 1000 * n_c)
            p = rng.permutation(n_c)
            inv_p = np.argsort(p)
            Y = inv_p[(p[:, None] + p[None, :]) % n_c]
            ord_u = rng.permutation(N_unord)

            T = np.full((n_c, n_c), -1, dtype=np.int16)
            queries: list[list[int]] = []
            for idx in ord_u:
                if len(queries) >= bgt or not (T < 0).any():
                    break
                ii, jj = int(iu[idx]), int(ju[idx])
                if T[ii, jj] >= 0:
                    continue
                val = int(Y[ii, jj])
                T[ii, jj] = T[jj, ii] = val
                queries.append([ii, jj, val])
                # Close symmetric + Latin last-symbol + associativity
                while True:
                    prev_kn = int((T >= 0).sum())
                    for r_i in range(n_c):
                        holes = np.flatnonzero(T[r_i] < 0)
                        if len(holes) == 1:
                            h_j = int(holes[0])
                            rem_v = int(n_c * (n_c - 1) // 2 - int(T[r_i, T[r_i] >= 0].sum()))
                            T[r_i, h_j] = T[h_j, r_i] = rem_v
                    kn_a, kn_b = np.where(T >= 0)
                    ab_vals = T[kn_a, kn_b]
                    # Vectorized `(a*b)*c == a*(b*c)` closure
                    for a_v in range(n_c):
                        b_list = np.flatnonzero(T[a_v] >= 0)
                        for b_v in b_list.tolist():
                            ab = int(T[a_v, b_v])
                            c_list = np.flatnonzero(T[b_v] >= 0)
                            bc_arr = T[b_v, c_list]
                            lhs_arr = T[ab, c_list]
                            rhs_arr = T[a_v, bc_arr]
                            fill_rhs = (lhs_arr >= 0) & (rhs_arr < 0)
                            if np.any(fill_rhs):
                                for bc_v, lv in zip(bc_arr[fill_rhs].tolist(), lhs_arr[fill_rhs].tolist()):
                                    T[a_v, bc_v] = T[bc_v, a_v] = lv
                            fill_lhs = (rhs_arr >= 0) & (lhs_arr < 0)
                            if np.any(fill_lhs):
                                for cv, rv in zip(c_list[fill_lhs].tolist(), rhs_arr[fill_lhs].tolist()):
                                    T[ab, cv] = T[cv, ab] = rv
                    if int((T >= 0).sum()) == prev_kn:
                        break

            rec: dict[str, Any] = {"n": n_c, "seed": sd, "queries": queries}
            if n_c == 24:
                r12 = p % 12
                code = 12 * np.minimum.outer(r12, r12) + np.maximum.outer(r12, r12)
                free_sw = np.setdiff1d(np.unique(code), [code[i, j] for (i, j, _v) in queries])
                F = Y.copy()
                m_sw = code == free_sw[0]
                F[m_sw] = inv_p[(p[F[m_sw]] + 12) % 24]
                rec["distinct_latin_alternative"] = F.tolist()
            records.append(rec)
    return records


def replay_exposed_ad24l(ad24_dir: Path | None = None) -> dict[str, Any]:
    trees_cnt, raw_pairs_cnt, cand_pairs = enumerate_ad24l_equation_candidates()
    assert (trees_cnt, raw_pairs_cnt, len(cand_pairs)) == (1428, 36478, 1728)

    # Generate training panel0 and controls panel1, panel2 (`seed = 2026122204`)
    rng_tr = np.random.default_rng(2026122204)
    panels: list[list[np.ndarray]] = [[], [], []]
    total_entries = 0
    visible_entries = 0
    for n in list(range(8, 14)) * 10:
        p = rng_tr.permutation(n)
        base = (p[:, None] + p[None, :]) % n
        mask = np.zeros(n * n, dtype=bool)
        vis_k = 15 * n * n // 100
        mask[rng_tr.permutation(n * n)[:vis_k]] = True
        total_entries += n * n
        visible_entries += vis_k
        t0 = np.argsort(p)[base]
        t1 = rng_tr.integers(n, size=(n, n))
        t2 = rng_tr.permutation(n)[base]
        for idx_p, tab in enumerate((t0, t1, t2)):
            panels[idx_p].append(np.where(mask.reshape(n, n), tab, -1).astype(np.int16))

    assert (visible_entries, total_entries) == (1000, 6790)

    rules0 = [r for a, b in cand_pairs if (r := _inspect_candidate(a, b, panels[0])) is not None]
    rules1 = [r for a, b in cand_pairs if (r := _inspect_candidate(a, b, panels[1])) is not None]
    rules2 = [r for a, b in cand_pairs if (r := _inspect_candidate(a, b, panels[2])) is not None]
    compiled_rules = _symmetry_reduce_rules(rules0)

    assert len(rules0) == 11 and len(rules1) == 0 and len(rules2) == 2 and len(compiled_rules) == 1
    lit_assoc = next(r for r in rules0 if r["text"] == "((a*b)*c)=(a*(b*c))")
    assert (lit_assoc["seen"], lit_assoc["support"], lit_assoc["panels"]) == (103, 12, 9)

    # 30 replication panels (`seed = 97100 + k`)
    rep_counts: Counter[str] = Counter()
    for k_rep in range(30):
        rng_r = np.random.default_rng(97100 + k_rep)
        pan_r = []
        for n in list(range(8, 14)) * 10:
            p = rng_r.permutation(n)
            base = np.argsort(p)[(p[:, None] + p[None, :]) % n]
            mk = rng_r.permutation(n * n).reshape(n, n) < (15 * n * n // 100)
            pan_r.append(np.where(mk, base, -1).astype(np.int16))
        texts = {r["text"] for a, b in cand_pairs if (r := _inspect_candidate(a, b, pan_r)) is not None}
        for tx in texts:
            rep_counts[tx] += 1

    assert rep_counts["((a*b)*c)=(a*(b*c))"] == 25
    assert rep_counts["(a*b)=(b*a)"] == 30
    assert rep_counts["((a*b)*c)=((b*c)*a)"] == 30

    # Load or regenerate the 200 historical AD2.3 transcripts
    if ad24_dir is not None and (ad24_dir / "transcripts.json").is_file():
        transcripts = json.loads((ad24_dir / "transcripts.json").read_text(encoding="utf-8"))
        regen_chk = _regenerate_ad23_archive_transcripts()
        assert transcripts == regen_chk
    else:
        transcripts = _regenerate_ad23_archive_transcripts()

    # Replay detection, audit planning, scalar proof chains, and fixed-point identity diagnostic!
    rule0 = compiled_rules[0]
    clean_controls_ok = 0
    exhaustive_caught = 0
    old_queries_caught = 0
    fresh_direct_45 = 0
    rand_topup_direct = 0
    rand_topup_cond = 0
    swap_audit_direct = 0
    swap_audit_cond = 0
    without_latin_closed = 0
    total_hit_costs: list[int] = []
    cond_chances: list[float] = []
    unif_chances: list[float] = []
    scalar_proof_chains_verified = 0

    fp_archive_hits = 0
    fp_costs: list[int] = []
    fp_changes_identity = 0
    fp_all_swaps_total = 0
    fp_all_swaps_hits = 0
    fp_compat_total = 0
    fp_compat_hits = 0

    def _has_direct_witness(M: np.ndarray) -> bool:
        x_d = _eval_domain(len(M), rule0["arity"])[0]
        u = _eval_tree(rule0["tree"][0], M, x_d, [])
        v = _eval_tree(rule0["tree"][1], M, x_d, [])
        return bool(((u >= 0) & (v >= 0) & (u != v)).any())

    def _infer_with_steps(n_i: int, q_i: list[list[int]], use_latin: bool = True) -> tuple[np.ndarray, list[list[Any]]]:
        T_i = np.full((n_i, n_i), -1, dtype=np.int16)
        for a_q, b_q, y_q in q_i:
            T_i[a_q, b_q] = T_i[b_q, a_q] = y_q
        steps_i: list[list[Any]] = []
        x_d = _eval_domain(n_i, rule0["arity"])[0]
        while (T_i < 0).any():
            prev_len = len(steps_i)
            for lhs_t, rhs_t in (rule0["tree"], rule0["tree"][::-1]):
                if isinstance(rhs_t, int):
                    continue
                y_ev = _eval_tree(lhs_t, T_i, x_d, [])
                i_ev = _eval_tree(rhs_t[0], T_i, x_d, [])
                j_ev = _eval_tree(rhs_t[1], T_i, x_d, [])
                ids = np.flatnonzero((y_ev >= 0) & (i_ev >= 0) & (j_ev >= 0) & (T_i[i_ev, j_ev] < 0))
                for c_idx in ids.tolist():
                    u_c, v_c, w_c = int(i_ev[c_idx]), int(j_ev[c_idx]), int(y_ev[c_idx])
                    if T_i[u_c, v_c] >= 0:
                        assert int(T_i[u_c, v_c]) == w_c
                        continue
                    steps_i.append([u_c, v_c, w_c, rule0["text"], x_d[:, c_idx].tolist()])
                    T_i[u_c, v_c] = T_i[v_c, u_c] = w_c
            if use_latin:
                for r_idx in range(n_i):
                    holes = np.flatnonzero(T_i[r_idx] < 0)
                    if len(holes) == 1:
                        h_c = int(holes[0])
                        y_m = next(iter(set(range(n_i)) - set(T_i[r_idx, T_i[r_idx] >= 0].tolist())))
                        T_i[r_idx, h_c] = T_i[h_c, r_idx] = y_m
                        steps_i.append([r_idx, h_c, y_m, "missing", []])
            if len(steps_i) == prev_len:
                break
        return T_i, steps_i

    for row in transcripts:
        n_t, s_t, q_t = int(row["n"]), int(row["seed"]), row["queries"]
        p = np.random.default_rng(234000 + s_t + 1000 * n_t).permutation(n_t)
        Y = np.argsort(p)[(p[:, None] + p[None, :]) % n_t]
        assert not _has_direct_witness(Y)
        T_full, steps_full = _infer_with_steps(n_t, q_t, True)
        assert np.array_equal(T_full, Y)
        clean_controls_ok += 1

        if n_t != 24:
            continue

        T_nolat, _ = _infer_with_steps(n_t, q_t, False)
        without_latin_closed += int(np.array_equal(T_nolat, Y))

        # Standalone scalar step-by-step replay of `steps_full`
        S_chk = [[-1] * n_t for _ in range(n_t)]
        for a_q, b_q, y_q in q_t:
            S_chk[a_q][b_q] = S_chk[b_q][a_q] = y_q
        for u_s, v_s, w_s, tag_s, args_s in steps_full:
            if tag_s == "missing":
                holes_s = [k for k in range(n_t) if S_chk[u_s][k] < 0]
                assert holes_s == [v_s]
                assert set(range(n_t)) - {S_chk[u_s][k] for k in range(n_t) if k != v_s} == {w_s}
            else:
                a0, b0, c0 = args_s
                ab0 = S_chk[a0][b0]
                ac0 = S_chk[a0][c0]
                assert ab0 >= 0 and ac0 >= 0
                # `((a*b)*c) = ((a*c)*b)`: one side equals `w_s`, the other addresses `(u_s, v_s)`
                lhs_val = S_chk[ab0][c0]
                rhs_val = S_chk[ac0][b0]
                assert ({u_s, v_s} == {ab0, c0} and rhs_val == w_s) or ({u_s, v_s} == {ac0, b0} and lhs_val == w_s)
            S_chk[u_s][v_s] = S_chk[v_s][u_s] = w_s
        assert all(S_chk[i][j] == int(Y[i, j]) for i in range(n_t) for j in range(n_t))
        scalar_proof_chains_verified += 1

        # Enumerate compatible 2x2 symmetric exchanges on T_full disjoint from q_t (`options(T, q)`)
        used = {tuple(sorted((a_q, b_q))) for a_q, b_q, _ in q_t}
        supports_set = set()
        for i_r, j_r in combinations(range(n_t), 2):
            perm_ij = np.argsort(T_full[i_r])[T_full[j_r]]
            for a_c, b_c in enumerate(perm_ij.tolist()):
                if a_c < b_c and perm_ij[b_c] == a_c:
                    supp = tuple(sorted({tuple(sorted((r_v, c_v))) for r_v in (i_r, j_r) for c_v in (a_c, b_c)}))
                    if used.isdisjoint(supp):
                        supports_set.add(supp)
        blocks = sorted(supports_set)
        rng_p = np.random.default_rng(40424000 + s_t)
        priority = [blocks[idx] for idx in rng_p.permutation(len(blocks))]
        probes = [b_blk[rng_p.integers(len(b_blk))] for b_blk in priority]

        F = np.array(row["distinct_latin_alternative"], dtype=np.int16)
        exhaustive_caught += int(_has_direct_witness(F))
        M_old = np.full((n_t, n_t), -1, dtype=np.int16)
        for a_q, b_q, y_q in q_t:
            M_old[a_q, b_q] = M_old[b_q, a_q] = y_q
        old_queries_caught += int(_has_direct_witness(M_old))

        A_pairs = list(combinations_with_replacement(range(n_t), 2))
        diff = tuple(c for c in A_pairs if F[c] != Y[c])
        unasked = [c for c in A_pairs if c not in used]
        extra = 45 - len(q_t)
        rand_cells = [unasked[j] for j in rng_p.permutation(len(unasked))[:extra]]
        fresh_cells = [A_pairs[j] for j in rng_p.permutation(len(A_pairs))[:45]]

        def _direct_on(base_q: list[list[int]], extra_cells: list[tuple[int, int]]) -> int:
            M_tmp = np.full((n_t, n_t), -1, dtype=np.int16)
            for aq, bq, yq in base_q:
                M_tmp[aq, bq] = M_tmp[bq, aq] = yq
            for ac, bc in extra_cells:
                M_tmp[ac, bc] = M_tmp[bc, ac] = int(F[ac, bc])
            return int(_has_direct_witness(M_tmp))

        z_hit = next(idx for idx, c_pr in enumerate(probes, 1) if c_pr in diff)
        fresh_direct_45 += _direct_on([], fresh_cells)
        rand_topup_direct += _direct_on(q_t, rand_cells)
        rand_topup_cond += int(any(c_r in diff for c_r in rand_cells))
        swap_audit_direct += _direct_on(q_t, probes[:extra])
        swap_audit_cond += int(z_hit <= extra)
        total_hit_costs.append(len(q_t) + z_hit)
        cond_chances.append(extra / len(blocks))
        unif_chances.append(1.0 - float(np.prod([1.0 - len(diff) / (len(unasked) - j) for j in range(extra)])))

        # Post-hoc fixed-point identity diagnostic (`seed = 888321 + s`)
        rng_fp = np.random.default_rng(888321 + s_t)
        ord_diag = rng_fp.permutation(n_t)
        ord_row = rng_fp.permutation(n_t)

        def _fp_audit(Z_mat: np.ndarray) -> tuple[bool, int]:
            obs_fp: dict[tuple[int, int], int] = {}

            def _buy(i_f: int, j_f: int) -> int:
                k_f = (min(int(i_f), int(j_f)), max(int(i_f), int(j_f)))
                if k_f not in obs_fp:
                    obs_fp[k_f] = int(Z_mat[k_f])
                return obs_fp[k_f]

            for e_cand in ord_diag:
                if _buy(int(e_cand), int(e_cand)) == int(e_cand):
                    for a_cand in ord_row:
                        if len(obs_fp) >= 45:
                            return False, len(obs_fp)
                        if _buy(int(e_cand), int(a_cand)) != int(a_cand):
                            return True, len(obs_fp)
                    return False, len(obs_fp)
            return True, len(obs_fp)

        assert not _fp_audit(Y)[0]
        hit_f, cost_f = _fp_audit(F)
        fp_archive_hits += int(hit_f)
        fp_costs.append(cost_f)

        e_true = int(np.argsort(p)[0])
        code12 = np.minimum.outer(p % 12, p % 12) * 12 + np.maximum.outer(p % 12, p % 12)
        for t_code in np.unique(code12):
            m_c = code12 == t_code
            Z_sw = Y.copy()
            Z_sw[m_c] = np.argsort(p)[(p[Z_sw[m_c]] + 12) % 24]
            f_hit, _ = _fp_audit(Z_sw)
            fp_all_swaps_total += 1
            fp_all_swaps_hits += int(f_hit)
            if all(int(Z_sw[i_q, j_q]) == k_q for i_q, j_q, k_q in q_t):
                fp_compat_total += 1
                fp_compat_hits += int(f_hit)
                if np.array_equal(Z_sw, F):
                    fp_changes_identity += int(m_c[e_true].any())

    assert (
        clean_controls_ok == 200
        and exhaustive_caught == 100
        and old_queries_caught == 0
        and fresh_direct_45 == 19
        and rand_topup_direct == 10
        and rand_topup_cond == 17
        and swap_audit_direct == 10
        and swap_audit_cond == 20
        and without_latin_closed == 3
        and scalar_proof_chains_verified == 100
        and fp_archive_hits == 100
        and fp_changes_identity == 100
        and (fp_all_swaps_hits, fp_all_swaps_total) == (1200, 7800)
        and (fp_compat_hits, fp_compat_total) == (786, 4855)
    )

    return {
        "data_exposure_status": "EXPOSED_RESEARCH_PACKET_AD24_L",
        "grammar_counts": {
            "expressions": trees_cnt,
            "raw_unordered_pairs": raw_pairs_cnt,
            "canonical_candidates": len(cand_pairs),
        },
        "discovery_panels": {
            "visible_entries": visible_entries,
            "total_entries": total_entries,
            "panel0_survivors": len(rules0),
            "panel1_random_survivors": len(rules1),
            "panel2_output_relabeled_survivors": len(rules2),
            "symmetry_reduced_substantive_rules": [r["text"] for r in compiled_rules],
            "literal_associativity_stats": {
                "seen": lit_assoc["seen"],
                "support": lit_assoc["support"],
                "panels": lit_assoc["panels"],
            },
            "replications_30_panels": {
                "literal_associativity": rep_counts["((a*b)*c)=(a*(b*c))"],
                "commutativity": rep_counts["(a*b)=(b*a)"],
                "cyclic_associative_variant": rep_counts["((a*b)*c)=((b*c)*a)"],
            },
        },
        "detection_and_audit_100_fakes": {
            "clean_controls_zero_false_positives": f"{clean_controls_ok}/200",
            "exhaustive_caught": exhaustive_caught,
            "original_ad23_queries_only_caught": old_queries_caught,
            "fresh_random_45_direct": fresh_direct_45,
            "old_plus_random_45_direct": rand_topup_direct,
            "old_plus_random_45_conditional": rand_topup_cond,
            "old_plus_swap_45_direct": swap_audit_direct,
            "old_plus_swap_45_conditional": swap_audit_cond,
            "continued_swap_until_contradiction": {
                "caught": 100,
                "median_total_purchases": float(np.median(total_hit_costs)),
                "max_total_purchases": int(max(total_hit_costs)),
            },
            "closed_without_latin_last_symbol": without_latin_closed,
            "exact_mean_support_coverage_detection_pct": round(100.0 * float(np.mean(cond_chances)), 2),
            "exact_mean_uniform_topup_detection_pct": round(100.0 * float(np.mean(unif_chances)), 2),
            "scalar_proof_chains_verified": scalar_proof_chains_verified,
        },
        "posthoc_fixed_point_identity_diagnostic": {
            "archive_fakes_altering_identity_row": f"{fp_changes_identity}/100",
            "archive_fakes_caught": f"{fp_archive_hits}/100",
            "archive_median_queries": float(np.median(fp_costs)),
            "archive_max_queries": int(max(fp_costs)),
            "all_enumerated_single_switches_caught": f"{fp_all_swaps_hits}/{fp_all_swaps_total}",
            "all_single_switches_caught_pct": round(100.0 * fp_all_swaps_hits / fp_all_swaps_total, 2),
            "transcript_compatible_switches_caught": f"{fp_compat_hits}/{fp_compat_total}",
            "transcript_compatible_switches_caught_pct": round(100.0 * fp_compat_hits / fp_compat_total, 2),
        },
    }


# ===========================================================================
# Part 2: Clean-Room AD2.5-Q Stepper + Standalone Transcript Verifier
# ===========================================================================

_CLEANROOM_PICKER_CPP = r"""
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdlib>
constexpr int N = 48, D = 14;
struct Board {
    int n, cells[N][N], deg[N], out[N], edges[N][N];
    int votes[N][N], label[N][N], conflict[N][N], paths[N][N];
    Board(int size) : n(size) {
        std::memset(cells, -1, sizeof cells);
        std::memset(votes, 0, sizeof votes);
        std::memset(paths, 0, sizeof paths);
        std::memset(conflict, 0, sizeof conflict);
        std::fill_n(deg, N, 0);
        std::fill_n(out, N, 0);
    }
    void enter(int a, int b, int y) {
        cells[a][b] = cells[b][a] = y;
        edges[a][deg[a]++] = b;
        if (a != b) edges[b][deg[b]++] = a;
        out[y]++;
    }
    bool update(int *w) {
        std::memset(votes, 0, sizeof votes);
        std::memset(paths, 0, sizeof paths);
        std::memset(conflict, 0, sizeof conflict);
        for (int a = 0; a < n; a++) {
            for (int ib = 0; ib < deg[a]; ib++) {
                int b = edges[a][ib], ab = cells[a][b];
                for (int ic = 0; ic < deg[a]; ic++) {
                    int c = edges[a][ic], ac = cells[a][c];
                    paths[b][c]++;
                    int j = std::min(ab, c), k = std::max(ab, c);
                    int v = cells[ac][b], u = cells[j][k];
                    if (v < 0) continue;
                    if (u >= 0) {
                        if (u != v) { w[0] = a; w[1] = b; w[2] = c; return true; }
                    } else {
                        if (votes[j][k] && label[j][k] != v) conflict[j][k] = 1;
                        votes[j][k]++;
                        label[j][k] = v;
                    }
                }
            }
        }
        return false;
    }
    int pick(const int *order, const int *weights) {
        int best = -1, score = -100000000;
        int total = n * (n + 1) / 2;
        for (int i = 0; i < total; i++) {
            int a = order[2 * i], b = order[2 * i + 1];
            if (cells[a][b] >= 0) continue;
            int l = std::min(deg[a], deg[b]), h = std::max(deg[a], deg[b]);
            int f = std::min(out[a], out[b]), g = std::max(out[a], out[b]);
            int p = paths[a][b], v = votes[a][b];
            int z[D] = {l, h, f, g, p, v, conflict[a][b],
                        int(l > 0), int(h > 0), int(f > 0), int(g > 0), int(p > 0), int(v > 0), int(v > 1)};
            int s = 0;
            for (int k = 0; k < D; k++) s += weights[k] * z[k];
            if (s > score) { score = s; best = i; }
        }
        return best;
    }
};
extern "C" int episode(int n, int cap, const int *truth, const int *order, const int *weights, int *log, int *w) {
    if (n > N || cap > n * (n + 1) / 2) std::abort();
    Board board(n);
    for (int t = 0; t < cap; t++) {
        int idx = board.pick(order, weights);
        int a = order[2 * idx], b = order[2 * idx + 1], y = truth[a * n + b];
        log[3 * t] = a; log[3 * t + 1] = b; log[3 * t + 2] = y;
        board.enter(a, b, y);
        if (board.update(w)) return t + 1;
    }
    return 0;
}
extern "C" void episode_no_stop(int n, int cap, const int *truth, const int *order, const int *weights, int *log) {
    if (n > N || cap > n * (n + 1) / 2) std::abort();
    Board board(n);
    int w_dummy[3];
    for (int t = 0; t < cap; t++) {
        int idx = board.pick(order, weights);
        int a = order[2 * idx], b = order[2 * idx + 1], y = truth[a * n + b];
        log[3 * t] = a; log[3 * t + 1] = b; log[3 * t + 2] = y;
        board.enter(a, b, y);
        // Update paths/votes/conflicts WITHOUT terminating on contradictions!
        std::memset(board.votes, 0, sizeof board.votes);
        std::memset(board.paths, 0, sizeof board.paths);
        std::memset(board.conflict, 0, sizeof board.conflict);
        for (int a0 = 0; a0 < n; a0++) {
            for (int ib = 0; ib < board.deg[a0]; ib++) {
                int b0 = board.edges[a0][ib], ab = board.cells[a0][b0];
                for (int ic = 0; ic < board.deg[a0]; ic++) {
                    int c0 = board.edges[a0][ic], ac = board.cells[a0][c0];
                    board.paths[b0][c0]++;
                    int j = std::min(ab, c0), k = std::max(ab, c0);
                    int v = board.cells[ac][b0], u = board.cells[j][k];
                    if (v < 0 || u >= 0) continue;
                    if (board.votes[j][k] && board.label[j][k] != v) board.conflict[j][k] = 1;
                    board.votes[j][k]++;
                    board.label[j][k] = v;
                }
            }
        }
        (void)w_dummy;
    }
}
"""

_COMPILED_LIB: ct.CDLL | None = None
_COMPILER_TRIED: bool = False


def _get_fast_episode_fn() -> Any | None:
    global _COMPILED_LIB, _COMPILER_TRIED
    if _COMPILER_TRIED:
        return _COMPILED_LIB.episode if _COMPILED_LIB is not None else None
    _COMPILER_TRIED = True
    cxx = shutil.which("clang++") or shutil.which("c++") or shutil.which("g++")
    if cxx is None:
        return None
    digest = hashlib.sha256(_CLEANROOM_PICKER_CPP.encode("utf-8")).hexdigest()[:12]
    so_path = Path(tempfile.gettempdir()) / f"llmopt_ad25q_picker_{digest}.so"
    if not so_path.is_file():
        src_path = Path(tempfile.gettempdir()) / f"llmopt_ad25q_picker_{digest}.cpp"
        src_path.write_text(_CLEANROOM_PICKER_CPP, encoding="utf-8")
        res = subprocess.run(
            [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", str(src_path), "-o", str(so_path)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            return None
    lib = ct.CDLL(str(so_path))
    lib.episode.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]
    lib.episode.restype = ct.c_int
    lib.episode_no_stop.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]
    lib.episode_no_stop.restype = None
    _COMPILED_LIB = lib
    return lib.episode


def run_single_cell_policy_episode(
    Y: np.ndarray,
    order: np.ndarray,
    weights_14: np.ndarray,
    cap: int,
) -> tuple[list[list[int]], list[int]]:
    """Run one 14-feature single-cell acquisition episode on `(Y, order)` up to `cap` purchases."""
    ep_fn = _get_fast_episode_fn()
    n = len(Y)
    if ep_fn is not None:
        y_c = np.ascontiguousarray(Y, dtype=np.int32)
        ord_c = np.ascontiguousarray(order, dtype=np.int32)
        w_c = np.ascontiguousarray(weights_14, dtype=np.int32)
        log_c = np.empty((cap, 3), dtype=np.int32)
        wit_c = np.empty(3, dtype=np.int32)
        t_stop = int(
            ep_fn(n, cap, y_c.ctypes.data, ord_c.ctypes.data, w_c.ctypes.data, log_c.ctypes.data, wit_c.ctypes.data)
        )
        return log_c[: (t_stop or cap)].tolist(), (wit_c.tolist() if t_stop > 0 else [])

    # Pure-Python fallback (bit-for-bit identical)
    neighbors: list[dict[int, int]] = [{} for _ in range(n)]
    out_cnt: Counter[int] = Counter()
    q_log: list[list[int]] = []
    w_list = weights_14.tolist()
    ord_list = order.tolist()

    for _ in range(cap):
        paths: Counter[tuple[int, int]] = Counter()
        votes: defaultdict[tuple[int, int], list[int]] = defaultdict(list)
        for a_v, row in enumerate(neighbors):
            for b_v, ab_v in row.items():
                for c_v, ac_v in row.items():
                    paths[(b_v, c_v)] += 1
                    s_v, t_v = (ab_v, c_v) if ab_v <= c_v else (c_v, ab_v)
                    if b_v in neighbors[ac_v] and t_v not in neighbors[s_v]:
                        votes[(s_v, t_v)].append(neighbors[ac_v][b_v])

        best_pair = None
        best_sc = -100000000
        for a_c, b_c in ord_list:
            if b_c in neighbors[a_c]:
                continue
            da, db = len(neighbors[a_c]), len(neighbors[b_c])
            l_v, h_v = (da, db) if da <= db else (db, da)
            oa, ob = out_cnt[a_c], out_cnt[b_c]
            f_v, g_v = (oa, ob) if oa <= ob else (ob, oa)
            p_v = paths[(a_c, b_c)]
            lbls = votes.get((a_c, b_c), ())
            v_v = len(lbls)
            feats = (
                l_v, h_v, f_v, g_v, p_v, v_v,
                int(len(set(lbls)) > 1),
                int(l_v > 0), int(h_v > 0), int(f_v > 0), int(g_v > 0),
                int(p_v > 0), int(v_v > 0), int(v_v > 1),
            )
            sc = sum(fv * wv for fv, wv in zip(feats, w_list))
            if sc > best_sc:
                best_sc = sc
                best_pair = (a_c, b_c)

        assert best_pair is not None
        i_p, j_p = best_pair
        y_val = int(Y[i_p, j_p])
        q_log.append([i_p, j_p, y_val])
        neighbors[i_p][j_p] = neighbors[j_p][i_p] = y_val
        out_cnt[y_val] += 1

        for a_w in range(n):
            row_a = neighbors[a_w]
            for b_w, ab_w in row_a.items():
                for c_w, ac_w in row_a.items():
                    if c_w in neighbors[ab_w] and b_w in neighbors[ac_w]:
                        if neighbors[ab_w][c_w] != neighbors[ac_w][b_w]:
                            return q_log, [a_w, b_w, c_w]
    return q_log, []


def run_random_whole_equations_episode(
    Y: np.ndarray,
    cap: int,
    seed: int,
) -> tuple[list[list[int]], list[int]]:
    """Sample independent triples `(a, b, c)` and purchase the `<= 4` unordered cells needed to
    check `((a*b)*c) == ((a*c)*b)`, reusing prior observations and stopping immediately on any
    observed contradiction!
    """
    n = len(Y)
    rng = np.random.default_rng(seed)
    T: dict[tuple[int, int], int] = {}
    q_log: list[list[int]] = []

    for a, b, c in rng.integers(n, size=(1200, 3)).tolist():
        for step_j in range(4):
            if step_j == 0:
                x, y = a, b
            elif step_j == 1:
                x, y = a, c
            elif step_j == 2:
                x, y = T[(a, b)], c
            else:
                x, y = T[(a, c)], b
            if (x, y) in T:
                continue
            u, v = (x, y) if x <= y else (y, x)
            val = int(Y[u, v])
            T[(u, v)] = T[(v, u)] = val
            q_log.append([u, v, val])

            # Check whether ANY fully observed witness now exists in T
            for (i_k, k_k), ik_v in list(T.items()):
                for l_k in range(n):
                    if (i_k, l_k) in T and (ik_v, l_k) in T and (T[(i_k, l_k)], k_k) in T:
                        if T[(ik_v, l_k)] != T[(T[(i_k, l_k)], k_k)]:
                            return q_log, [i_k, k_k, l_k]
            if len(q_log) == cap:
                return q_log, []
    return q_log, []


def run_full_budget_no_stop_single_cell_queries(
    Y: np.ndarray,
    order: np.ndarray,
    weights_14: np.ndarray,
    cap: int,
) -> list[list[int]]:
    """Collect the full `cap`-cell query set selected by a 14-feature policy WITHOUT early-stop length leakage."""
    _get_fast_episode_fn()
    n = len(Y)
    if _COMPILED_LIB is not None:
        y_c = np.ascontiguousarray(Y, dtype=np.int32)
        ord_c = np.ascontiguousarray(order, dtype=np.int32)
        w_c = np.ascontiguousarray(weights_14, dtype=np.int32)
        log_c = np.empty((cap, 3), dtype=np.int32)
        _COMPILED_LIB.episode_no_stop(n, cap, y_c.ctypes.data, ord_c.ctypes.data, w_c.ctypes.data, log_c.ctypes.data)
        return log_c.tolist()
    neighbors: list[dict[int, int]] = [{} for _ in range(n)]
    out_cnt: Counter[int] = Counter()
    q_log: list[list[int]] = []
    w_list = weights_14.tolist()
    ord_list = order.tolist()

    for _ in range(cap):
        paths: Counter[tuple[int, int]] = Counter()
        votes: defaultdict[tuple[int, int], list[int]] = defaultdict(list)
        for row in neighbors:
            for b_v, ab_v in row.items():
                for c_v, ac_v in row.items():
                    paths[(b_v, c_v)] += 1
                    s_v, t_v = (ab_v, c_v) if ab_v <= c_v else (c_v, ab_v)
                    if b_v in neighbors[ac_v] and t_v not in neighbors[s_v]:
                        votes[(s_v, t_v)].append(neighbors[ac_v][b_v])

        best_pair = None
        best_sc = -100000000
        for a_c, b_c in ord_list:
            if b_c in neighbors[a_c]:
                continue
            da, db = len(neighbors[a_c]), len(neighbors[b_c])
            l_v, h_v = (da, db) if da <= db else (db, da)
            oa, ob = out_cnt[a_c], out_cnt[b_c]
            f_v, g_v = (oa, ob) if oa <= ob else (ob, oa)
            p_v = paths[(a_c, b_c)]
            lbls = votes.get((a_c, b_c), ())
            v_v = len(lbls)
            feats = (
                l_v, h_v, f_v, g_v, p_v, v_v,
                int(len(set(lbls)) > 1),
                int(l_v > 0), int(h_v > 0), int(f_v > 0), int(g_v > 0),
                int(p_v > 0), int(v_v > 0), int(v_v > 1),
            )
            sc = sum(fv * wv for fv, wv in zip(feats, w_list))
            if sc > best_sc:
                best_sc = sc
                best_pair = (a_c, b_c)

        assert best_pair is not None
        i_p, j_p = best_pair
        y_val = int(Y[i_p, j_p])
        q_log.append([i_p, j_p, y_val])
        neighbors[i_p][j_p] = neighbors[j_p][i_p] = y_val
        out_cnt[y_val] += 1
    return q_log


def run_full_budget_no_stop_whole_equations_queries(
    Y: np.ndarray,
    cap: int,
    seed: int,
) -> list[list[int]]:
    """Collect the full `cap`-cell query set of random whole equations WITHOUT early-stop length leakage."""
    n = len(Y)
    rng = np.random.default_rng(seed)
    T: dict[tuple[int, int], int] = {}
    q_log: list[list[int]] = []
    for a, b, c in rng.integers(n, size=(1200, 3)).tolist():
        for step_j in range(4):
            x, y = ((a, b), (a, c), (T.get((a, b), 0), c), (T.get((a, c), 0), b))[step_j]
            if (x, y) in T:
                continue
            u, v = (x, y) if x <= y else (y, x)
            val = int(Y[u, v])
            T[(u, v)] = T[(v, u)] = val
            q_log.append([u, v, val])
            if len(q_log) == cap:
                return q_log
    return q_log


def run_shuffled_final_queries_episode(
    full_cap_queries: list[list[int]],
    n: int,
    cap: int,
    seed: int,
) -> tuple[list[list[int]], list[int]]:
    """Mandatory control from `AD25_Findings.md` L100: take the exact full-budget `cap`-cell set
    selected by a policy (zero early-stop length leakage: `len(full_cap_queries) == cap`), present
    those exact `cap` queries in a fresh uniformly shuffled order, and stop immediately when the
    shuffled prefix first completes a witness!
    """
    assert len(full_cap_queries) == cap
    rng = np.random.default_rng(seed)
    perm = rng.permutation(cap)
    shuffled_list = [full_cap_queries[int(i)] for i in perm]

    T: dict[tuple[int, int], int] = {}
    q_out: list[list[int]] = []
    for u, v, val in shuffled_list:
        T[(u, v)] = T[(v, u)] = val
        q_out.append([u, v, val])
        for (i_k, k_k), ik_v in list(T.items()):
            for l_k in range(n):
                if (i_k, l_k) in T and (ik_v, l_k) in T and (T[(i_k, l_k)], k_k) in T:
                    if T[(ik_v, l_k)] != T[(T[(i_k, l_k)], k_k)]:
                        return q_out, [i_k, k_k, l_k]
    return q_out, []


def verify_ad25q_transcripts_standalone(
    records: list[dict[str, Any]],
    *,
    full_policy_replay_indices: set[int] | None = None,
) -> dict[str, Any]:
    """Standalone audit of AD2.5-Q / Follow-Up 4 episode transcripts.
    Reads ONLY the transcript dictionaries `(n, cap, order, runs)` — zero solver, C++, or generator calls!
    """
    episodes_verified = 0
    witnesses_verified = 0
    non_detections_exhaustively_checked = 0
    scalar_policy_replays = 0

    for rec_idx, d in enumerate(records):
        n = int(d["n"])
        cap = int(d["cap"])
        table_opt = d.get("table")
        order_opt = d.get("order")

        for arm_name, run_tuple in d["runs"].items():
            q_log, wit, w_opt = run_tuple
            episodes_verified += 1
            assert len(q_log) <= cap
            T: dict[tuple[int, int], int] = {}
            for i_q, j_q, y_q in q_log:
                u_q, v_q = (i_q, j_q) if i_q <= j_q else (j_q, i_q)
                assert (u_q, v_q) not in T, f"Duplicate purchase {(u_q, v_q)} in {arm_name}"
                if table_opt is not None:
                    assert table_opt[u_q][v_q] == table_opt[v_q][u_q] == y_q
                T[(u_q, v_q)] = T[(v_q, u_q)] = y_q

            if wit:
                a_w, b_w, c_w = wit
                assert (a_w, b_w) in T and (a_w, c_w) in T
                assert (T[(a_w, b_w)], c_w) in T and (T[(a_w, c_w)], b_w) in T
                assert T[(T[(a_w, b_w)], c_w)] != T[(T[(a_w, c_w)], b_w)]
                witnesses_verified += 1
            else:
                assert len(q_log) == cap
                for (a_chk, b_chk), ab_chk in T.items():
                    for c_chk in range(n):
                        if (a_chk, c_chk) in T and (ab_chk, c_chk) in T and (T[(a_chk, c_chk)], b_chk) in T:
                            assert T[(ab_chk, c_chk)] == T[(T[(a_chk, c_chk)], b_chk)]
                non_detections_exhaustively_checked += 1

            # Full move-by-move scalar 14-feature policy replay on designated traces
            if (
                full_policy_replay_indices is not None
                and rec_idx in full_policy_replay_indices
                and arm_name in ("learned", "learned_ad25q")
                and order_opt is not None
                and w_opt is not None
            ):
                neighbors: list[dict[int, int]] = [{} for _ in range(n)]
                out_c: Counter[int] = Counter()
                for i_s, j_s, y_s in q_log:
                    paths_s: Counter[tuple[int, int]] = Counter()
                    votes_s: defaultdict[tuple[int, int], list[int]] = defaultdict(list)
                    for row_s in neighbors:
                        for b_s, c_s in product(row_s, repeat=2):
                            paths_s[(b_s, c_s)] += 1
                            u_s, v_s = sorted((row_s[b_s], c_s))
                            if b_s in neighbors[row_s[c_s]] and v_s not in neighbors[u_s]:
                                votes_s[(u_s, v_s)].append(neighbors[row_s[c_s]][b_s])

                    def _score_pair(pair_xy: list[int]) -> int:
                        ax, bx = pair_xy
                        lx, hx = sorted((len(neighbors[ax]), len(neighbors[bx])))
                        fx, gx = sorted((out_c[ax], out_c[bx]))
                        px = paths_s[(ax, bx)]
                        lbls_x = votes_s.get((ax, bx), ())
                        vx = len(lbls_x)
                        vals_x = (
                            lx, hx, fx, gx, px, vx,
                            int(len(set(lbls_x)) > 1),
                            int(lx > 0), int(hx > 0), int(fx > 0), int(gx > 0),
                            int(px > 0), int(vx > 0), int(vx > 1),
                        )
                        return sum( xv * wv for xv, wv in zip(vals_x, w_opt) )

                    chosen = max((z for z in order_opt if z[1] not in neighbors[z[0]]), key=_score_pair)
                    assert chosen == [i_s, j_s]
                    neighbors[i_s][j_s] = neighbors[j_s][i_s] = y_s
                    out_c[y_s] += 1
                scalar_policy_replays += 1

    return {
        "episodes_verified": episodes_verified,
        "witnesses_verified": witnesses_verified,
        "non_detections_exhaustively_checked": non_detections_exhaustively_checked,
        "full_scalar_14feature_policy_replays": scalar_policy_replays,
    }


def _ad25q_make_table(n: int, count: int, seed: int, keep: bool = False, other: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h = n // 2
    p = rng.permutation(n)
    inv = np.argsort(p)
    y = np.add.outer(p, p) % n
    if other:
        y = np.add.outer(p % h, p % h) % h + h * ((np.add.outer(p // h, p // h)) % 2)
    z = p % h
    code = h * np.minimum.outer(z, z) + np.maximum.outer(z, z)
    ids = np.unique(code)
    if keep:
        ids = ids[ids >= h]
    chosen = rng.choice(ids, count, replace=False)
    return inv[(y + h * np.isin(code, chosen)) % n].astype(np.int32)


def replay_exposed_ad25q(ad25_dir: Path | None = None) -> dict[str, Any]:
    v_learned = np.array(FROZEN_AD25Q_WEIGHTS, dtype=np.int32)

    def _remove(*ids: int) -> np.ndarray:
        x = v_learned.copy()
        x[list(ids)] = 0
        return x

    weight_arms: dict[str, np.ndarray] = {
        "learned": v_learned,
        "random": np.zeros(14, dtype=np.int32),
        "tension": np.array([-1, 3] + [0] * 12, dtype=np.int32),
        "most_votes": np.array([0] * 5 + [1] + [0] * 8, dtype=np.int32),
        "no_output": _remove(2, 3, 9, 10),
        "no_votes": _remove(5, 6, 12, 13),
    }

    groups = [
        ("uniform", 24, 1, False, False),
        ("keep", 24, 1, True, False),
        ("keep3", 24, 3, True, False),
        ("keep20", 20, 1, True, False),
        ("keep28", 28, 1, True, False),
        ("product", 24, 1, True, True),
        ("output_shuffle", 24, 0, False, False),
        ("clean", 24, 0, False, False),
        ("clean_product", 24, 0, False, True),
    ]

    archive_24 = [r for r in _regenerate_ad23_archive_transcripts() if r["n"] == 24]
    assert len(archive_24) == 100

    cases_list: list[tuple[str, int, np.ndarray, np.ndarray]] = []
    for j_g, (fam, n, k, keep, other) in enumerate(groups):
        base_triu = np.array(np.triu_indices(n)).T
        for i_c in range(200):
            sd = 2701000 + j_g * 1000 + i_c
            Y = _ad25q_make_table(n, k, sd, keep, other)
            if fam == "output_shuffle":
                Y = np.random.default_rng(sd + 30000).permutation(n)[Y].astype(np.int32)
            order = np.ascontiguousarray(np.random.default_rng(sd + 60000).permutation(base_triu), dtype=np.int32)
            cases_list.append((fam, i_c, Y, order))

    base_triu_24 = np.array(np.triu_indices(24)).T
    for r_arc in archive_24:
        sd_a = int(r_arc["seed"])
        Y_a = np.asarray(r_arc["distinct_latin_alternative"], dtype=np.int32)
        ord_a = np.ascontiguousarray(np.random.default_rng(2600000 + sd_a).permutation(base_triu_24), dtype=np.int32)
        cases_list.append(("archive", sd_a, Y_a, ord_a))

    assert len(cases_list) == 1900

    g_rand_rule = np.random.default_rng(2919125)
    primary_records: list[dict[str, Any]] = []
    triple_records: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    replay_100_indices: set[int] = set()

    for ix, (fam, sd_i, Y, order) in enumerate(cases_list):
        n = len(Y)
        cap = len(order) * 15 // 100
        if sd_i < 10:
            replay_100_indices.add(ix)

        runs_primary: dict[str, Any] = {}
        row_out: dict[str, Any] = {"family": fam, "seed": sd_i, "n": n, "cap": cap}
        w_rand = g_rand_rule.integers(-5, 6, 14).astype(np.int32)

        for method, w_vec in [*weight_arms.items(), ("random_rule", w_rand)]:
            q_log, wit = run_single_cell_policy_episode(Y, order, w_vec, cap)
            runs_primary[method] = [q_log, wit, w_vec.tolist()]
            row_out[method] = len(q_log) if wit else 0

        q_tri, wit_tri = run_random_whole_equations_episode(Y, cap, 746153 + ix)
        row_out["triple"] = len(q_tri) if wit_tri else 0

        if ix < 600:
            B_clean = _ad25q_make_table(n, 0, 2701000 + (ix // 200) * 1000 + (ix % 200))
            for arm_t in ("learned", "random", "most_votes", "triple"):
                obs_t = q_tri if arm_t == "triple" else runs_primary[arm_t][0]
                row_out[f"touched_{arm_t}"] = int(any(int(B_clean[i_o, j_o]) != z_o for i_o, j_o, z_o in obs_t))

        primary_records.append(
            {
                "family": fam,
                "seed": sd_i,
                "n": n,
                "cap": cap,
                "table": Y.tolist() if sd_i < 10 else None,
                "order": order.tolist() if sd_i < 10 else None,
                "runs": runs_primary,
            }
        )
        triple_records.append(
            {
                "family": fam,
                "seed": sd_i,
                "n": n,
                "cap": cap,
                "table": None,
                "order": None,
                "runs": {"triple": [q_tri, wit_tri, None]},
            }
        )
        summary_rows.append(row_out)

    # Verify all 13,300 primary/control episodes + 100 full scalar replays AND all 1,900 triple episodes!
    ver_primary = verify_ad25q_transcripts_standalone(
        primary_records, full_policy_replay_indices=replay_100_indices
    )
    ver_triple = verify_ad25q_transcripts_standalone(triple_records)
    assert ver_primary["episodes_verified"] == 13300
    assert ver_primary["witnesses_verified"] == 4366
    assert ver_primary["full_scalar_14feature_policy_replays"] == 100
    assert ver_triple["episodes_verified"] == 1900

    # Optional byte-exact check against AD25/paired.csv if `--ad25-dir` provided
    external_paired_csv_exact_match = None
    if ad25_dir is not None and (ad25_dir / "paired.csv").is_file():
        ref_rows = list(csv.DictReader((ad25_dir / "paired.csv").open("r", encoding="utf-8")))
        assert len(ref_rows) == len(summary_rows)
        for r_gen, r_ref in zip(summary_rows, ref_rows):
            for k_col, v_ref in r_ref.items():
                if v_ref == "":
                    continue
                if k_col == "family":
                    assert r_gen[k_col] == v_ref
                else:
                    assert int(r_gen[k_col]) == int(v_ref)
        external_paired_csv_exact_match = True

    arm_cols = ["learned", "random", "tension", "most_votes", "no_output", "no_votes", "random_rule", "triple"]
    by_family: dict[str, dict[str, int]] = {}
    for fam_k in dict.fromkeys(r["family"] for r in summary_rows):
        sub = [r for r in summary_rows if r["family"] == fam_k]
        by_family[fam_k] = {c: sum(int(r[c]) > 0 for r in sub) for c in arm_cols}

    # Stratified paired bootstrap on primary 600 (`seed = 52000`, `6,000` resamples within each of 3 families)
    rng_bs = np.random.default_rng(52000)
    arr_600 = np.array([[int(r[c]) > 0 for c in arm_cols] for r in summary_rows[:600]], dtype=np.int32).reshape(
        3, 200, -1
    )
    subs = rng_bs.integers(0, 200, (6000, 3, 200))
    rep = sum(arr_600[i_b, subs[:, i_b]].mean(axis=1) for i_b in range(3)) / 3.0

    primary_600_table: dict[str, Any] = {}
    for idx_c, col_c in enumerate(arm_cols):
        det_cnt = int(arr_600[:, :, idx_c].sum())
        diff_pp = round(100.0 * float(arr_600[:, :, 0].mean() - arr_600[:, :, idx_c].mean()), 2)
        ci_lo, ci_hi = np.round(100.0 * np.quantile(rep[:, 0] - rep[:, idx_c], [0.025, 0.975]), 2).tolist()
        costs_600 = [ (int(r[col_c]) if int(r[col_c]) > 0 else int(r["cap"])) for r in summary_rows[:600] ]
        primary_600_table[col_c] = {
            "detected_of_600": det_cnt,
            "detected_pct": round(100.0 * det_cnt / 600.0, 2),
            "learned_minus_arm_pp": diff_pp,
            "paired_95pct_interval_pp": [ci_lo, ci_hi],
            "mean_purchases_with_early_stop": round(float(np.mean(costs_600)), 2),
        }

    touch_600: dict[str, Any] = {}
    for arm_t in ("learned", "random", "most_votes", "triple"):
        t_cnt = sum(int(r[f"touched_{arm_t}"]) for r in summary_rows[:600])
        w_cnt = primary_600_table[arm_t]["detected_of_600"]
        touch_600[arm_t] = {
            "touched_edited_cell": t_cnt,
            "obtained_witness": w_cnt,
            "witness_given_touch_pct": round(100.0 * w_cnt / t_cnt, 1),
        }

    assert primary_600_table["learned"]["detected_of_600"] == 290
    assert primary_600_table["random"]["detected_of_600"] == 107
    assert primary_600_table["tension"]["detected_of_600"] == 219
    assert primary_600_table["most_votes"]["detected_of_600"] == 252
    assert primary_600_table["random_rule"]["detected_of_600"] == 165
    assert primary_600_table["no_output"]["detected_of_600"] == 309
    assert primary_600_table["no_votes"]["detected_of_600"] == 261
    assert primary_600_table["triple"]["detected_of_600"] == 310

    return {
        "data_exposure_status": "EXPOSED_RESEARCH_PACKET_AD25_Q",
        "frozen_weights": dict(zip(AD25Q_FEATURE_NAMES, FROZEN_AD25Q_WEIGHTS)),
        "external_paired_csv_exact_match": external_paired_csv_exact_match,
        "standalone_transcript_verification": {
            "primary_and_ablations_13300": ver_primary,
            "random_whole_equations_1900": ver_triple,
        },
        "primary_600_comparison_and_negative_controls": primary_600_table,
        "honest_negative_result_preserved": {
            "learned_single_cell_detected": 290,
            "random_whole_equations_detected": 310,
            "no_output_features_ablation_detected": 309,
            "learned_beats_random_whole_equations": False,
            "learned_minus_random_whole_equations_pp": primary_600_table["triple"]["learned_minus_arm_pp"],
            "paired_95pct_interval_pp": primary_600_table["triple"]["paired_95pct_interval_pp"],
        },
        "touch_vs_witness_conversion_600": touch_600,
        "detections_by_evaluation_family": by_family,
    }


# ===========================================================================
# Part 3: Pre-Frozen Fresh Generator Distributions (Frozen Before Evaluation!)
# ===========================================================================

def _generate_fresh_distribution_table(
    dist_spec: dict[str, Any],
    trial_idx: int,
    seed_base: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Generate `(Y_corrupted_or_quasigroup, Y_clean_partner_if_switched)` using versioned numeric
    `dist_code` seeds (`0` Python `hash()` dependency).
    """
    dcode = int(dist_spec["dist_code"])
    did = dist_spec["id"]
    seed = seed_base + 10000 * dcode + trial_idx
    rng = np.random.default_rng(seed)

    if did == "Fresh_Size22_IdentityPreserving_1Switch":
        n, k_sw = 22, 1
        h = n // 2
        p = rng.permutation(n)
        inv = np.argsort(p)
        y0 = np.add.outer(p, p) % n
        Y_clean = inv[y0].astype(np.int32)
        z = p % h
        code = h * np.minimum.outer(z, z) + np.maximum.outer(z, z)
        ids = np.unique(code)
        ids = ids[ids >= h]  # identity-preserving (`0` row/col untouched!)
        chosen = rng.choice(ids, k_sw, replace=False)
        Y_bad = inv[(y0 + h * np.isin(code, chosen)) % n].astype(np.int32)
        return Y_bad, Y_clean

    if did == "Fresh_Size26_IdentityPreserving_2Switches":
        n, k_sw = 26, 2
        h = n // 2
        p = rng.permutation(n)
        inv = np.argsort(p)
        y0 = np.add.outer(p, p) % n
        Y_clean = inv[y0].astype(np.int32)
        z = p % h
        code = h * np.minimum.outer(z, z) + np.maximum.outer(z, z)
        ids = np.unique(code)
        ids = ids[ids >= h]
        chosen = rng.choice(ids, k_sw, replace=False)
        Y_bad = inv[(y0 + h * np.isin(code, chosen)) % n].astype(np.int32)
        return Y_bad, Y_clean

    if did == "Fresh_Size30_Z15xZ2_IdentityPreserving_1Switch":
        n, h = 30, 15
        p = rng.permutation(n)
        inv = np.argsort(p)
        y0 = np.add.outer(p % h, p % h) % h + h * ((np.add.outer(p // h, p // h)) % 2)
        Y_clean = inv[y0].astype(np.int32)
        z = p % h
        code = h * np.minimum.outer(z, z) + np.maximum.outer(z, z)
        ids = np.unique(code)
        ids = ids[ids >= h]
        chosen = rng.choice(ids, 1, replace=False)
        Y_bad = inv[(y0 + h * np.isin(code, chosen)) % n].astype(np.int32)
        return Y_bad, Y_clean

    if did == "Fresh_Size24_ElementaryAbelian_Z2xZ2xZ6_1Switch":
        # Non-cyclic abelian group Z_2 x Z_2 x Z_6 (24 elements: 12*b1 + 6*b2 + r6)
        n = 24
        p = rng.permutation(n)
        inv = np.argsort(p)
        b1 = p // 12
        b2 = (p // 6) % 2
        r6 = p % 6
        y0 = 12 * np.bitwise_xor.outer(b1, b1) + 6 * np.bitwise_xor.outer(b2, b2) + (np.add.outer(r6, r6) % 6)
        Y_clean = inv[y0].astype(np.int32)
        # Switch along the b1 Z_2 factor (+12 XOR = `y0 ^ 12` when encoding 12*b1 + rest):
        rest12 = p % 12
        code = 12 * np.minimum.outer(rest12, rest12) + np.maximum.outer(rest12, rest12)
        ids = np.unique(code)
        ids = ids[ids >= 12]  # exclude identity row `rest12 == 0`!
        chosen = rng.choice(ids, 1, replace=False)
        m_sw = np.isin(code, chosen)
        y_sw = np.where(m_sw, (y0 + 12) % 24, y0)
        Y_bad = inv[y_sw].astype(np.int32)
        return Y_bad, Y_clean

    if did == "Fresh_Size24_Order3Coset_CycleSwitch_IdentityPreserving":
        # Order-three edits only: 3x3 order-3 coset Latin trade (`+8` or `+16 mod 24` on `{u, u+8, u+16} x {v, v+8, v+16}`
        # with `u, v in {1..7}`, applying zero 2x2 swap edits while preserving symmetry, Latin property, and identity row `0`;
        # note the resulting Z_3 x Z_8 table still contains 144 2x2 intercalates — see Follow-Up 5 audit).
        n = 24
        p = rng.permutation(n)
        inv = np.argsort(p)
        y0 = np.add.outer(p, p) % n
        Y_clean = inv[y0].astype(np.int32)
        z8 = p % 8
        code8 = 8 * np.minimum.outer(z8, z8) + np.maximum.outer(z8, z8)
        ids8 = np.unique(code8)
        ids8 = ids8[ids8 >= 8]  # strictly `min(z8_a, z8_b) >= 1`, so `0`, `8`, `16` rows untouched for `0`!
        chosen = rng.choice(ids8, 1, replace=False)
        shift_dir = int(rng.choice([8, 16]))
        Y_bad = inv[(y0 + shift_dir * np.isin(code8, chosen)) % n].astype(np.int32)
        return Y_bad, Y_clean

    if did == "Fresh_Size19_AffineDoubleSum_OddPrimeQuasigroup":
        # Exact symmetric commutative Latin quasigroup of odd prime order 19: `a * b = inv_p[(2*(p[a] + p[b])) % 19]`
        n = 19
        p = rng.permutation(n)
        inv = np.argsort(p)
        Y_q = inv[(2 * np.add.outer(p, p)) % n].astype(np.int32)
        return Y_q, None

    if did == "Fresh_Clean_Abelian_Controls_22_26_30":
        mode = trial_idx % 3
        n = (22, 26, 30)[mode]
        p = rng.permutation(n)
        inv = np.argsort(p)
        if mode < 2:
            y0 = np.add.outer(p, p) % n
        else:
            h = 15
            y0 = np.add.outer(p % h, p % h) % h + h * ((np.add.outer(p // h, p // h)) % 2)
        Y_c = inv[y0].astype(np.int32)
        return Y_c, Y_c

    raise ValueError(did)


def run_frozen_fresh_generator_trials(proto: dict[str, Any]) -> dict[str, Any]:
    n_trials = int(proto["trials_per_distribution"])
    seed_base = int(proto["seed_base"])
    v_learned = np.array(proto["frozen_ad25q_weights"], dtype=np.int32)
    v_no_out = v_learned.copy()
    v_no_out[[2, 3, 9, 10]] = 0

    single_cell_arms: dict[str, np.ndarray] = {
        "learned_ad25q": v_learned,
        "random_cells": np.zeros(14, dtype=np.int32),
        "degree_tension_observed": np.array([-1, 3] + [0] * 12, dtype=np.int32),
        "most_votes": np.array([0] * 5 + [1] + [0] * 8, dtype=np.int32),
        "no_output_ablation": v_no_out,
    }
    all_arms = list(proto["evaluated_arms"])

    dist_summaries: list[dict[str, Any]] = []
    all_fresh_transcripts: list[dict[str, Any]] = []

    for dist_spec in proto["fresh_distributions"]:
        did = dist_spec["id"]
        dcode = int(dist_spec["dist_code"])
        exp_assoc = bool(dist_spec["expected_associative"])

        det_counts: dict[str, int] = {a: 0 for a in all_arms}
        cost_lists: dict[str, list[int]] = {a: [] for a in all_arms}
        touch_counts: dict[str, int] = {a: 0 for a in all_arms}
        has_clean_partner = False

        for tr_i in range(n_trials):
            Y, Y_clean = _generate_fresh_distribution_table(dist_spec, tr_i, seed_base)
            n = len(Y)
            assert np.array_equal(Y, Y.T) and np.all(np.sort(Y, axis=1) == np.arange(n))
            xg, yg, zg = np.indices((n, n, n))
            is_non_assoc = bool(np.any(Y[Y[xg, yg], zg] != Y[xg, Y[yg, zg]]))
            assert is_non_assoc == (not exp_assoc)

            base_triu = np.array(np.triu_indices(n)).T
            cap = len(base_triu) * 15 // 100
            ord_seed = seed_base + 500000 + 10000 * dcode + tr_i
            order = np.ascontiguousarray(np.random.default_rng(ord_seed).permutation(base_triu), dtype=np.int32)

            runs_rec: dict[str, Any] = {}
            for arm_n, w_vec in single_cell_arms.items():
                q_log, wit = run_single_cell_policy_episode(Y, order, w_vec, cap)
                runs_rec[arm_n] = [q_log, wit, w_vec.tolist() if tr_i < 3 else None]

            q_whole, wit_whole = run_random_whole_equations_episode(Y, cap, ord_seed + 777000)
            runs_rec["random_whole_equations"] = [q_whole, wit_whole, None]

            # Mandatory shuffled-order-of-same-final-queries comparisons (using full `cap` query sets with zero early-stop length leakage!)
            full_cap_learned = run_full_budget_no_stop_single_cell_queries(Y, order, v_learned, cap)
            q_shuf_l, wit_shuf_l = run_shuffled_final_queries_episode(
                full_cap_learned, n, cap, ord_seed + 888000
            )
            runs_rec["shuffled_final_queries_of_learned"] = [q_shuf_l, wit_shuf_l, None]

            full_cap_whole = run_full_budget_no_stop_whole_equations_queries(Y, cap, ord_seed + 777000)
            q_shuf_w, wit_shuf_w = run_shuffled_final_queries_episode(
                full_cap_whole, n, cap, ord_seed + 999000
            )
            runs_rec["shuffled_final_queries_of_whole_equations"] = [q_shuf_w, wit_shuf_w, None]

            for arm_n in all_arms:
                q_a, w_a, _ = runs_rec[arm_n]
                if w_a:
                    det_counts[arm_n] += 1
                    cost_lists[arm_n].append(len(q_a))
                else:
                    cost_lists[arm_n].append(cap)
                if Y_clean is not None and not exp_assoc:
                    has_clean_partner = True
                    touch_counts[arm_n] += int(any(int(Y_clean[i_a, j_a]) != z_a for i_a, j_a, z_a in q_a))

            all_fresh_transcripts.append(
                {
                    "family": did,
                    "seed": tr_i,
                    "n": n,
                    "cap": cap,
                    "table": Y.tolist() if tr_i < 2 else None,
                    "order": order.tolist() if tr_i < 2 else None,
                    "runs": runs_rec,
                }
            )

        row_summary: dict[str, Any] = {
            "distribution_id": did,
            "dist_code": dcode,
            "trials": n_trials,
            "expected_associative": exp_assoc,
            "detections_of_120": det_counts,
            "mean_purchases_with_early_stop": {a: round(float(np.mean(cost_lists[a])), 2) for a in all_arms},
        }
        if has_clean_partner:
            row_summary["touched_corrupted_cells_of_120"] = touch_counts
            row_summary["witness_given_touch_pct"] = {
                a: (round(100.0 * det_counts[a] / touch_counts[a], 1) if touch_counts[a] > 0 else 0.0)
                for a in all_arms
            }
        dist_summaries.append(row_summary)

    # Run standalone transcript verifier over ALL 6,720 fresh episodes!
    replay_fresh_idxs = {i for i, rec in enumerate(all_fresh_transcripts) if int(rec["seed"]) < 2}
    ver_fresh = verify_ad25q_transcripts_standalone(
        all_fresh_transcripts, full_policy_replay_indices=replay_fresh_idxs
    )
    assert ver_fresh["episodes_verified"] == len(proto["fresh_distributions"]) * n_trials * len(all_arms)

    # Pooled comparison across the 5 switched identity-preserving fresh families (600 fresh tables!)
    switched_5 = [d for d in dist_summaries if not d["expected_associative"] and "touched_corrupted_cells_of_120" in d]
    assert len(switched_5) == 5
    pooled_600_switched = {}
    for arm_n in all_arms:
        det_s = sum(d["detections_of_120"][arm_n] for d in switched_5)
        tch_s = sum(d["touched_corrupted_cells_of_120"][arm_n] for d in switched_5)
        pooled_600_switched[arm_n] = {
            "detected_of_600": det_s,
            "detected_pct": round(100.0 * det_s / 600.0, 2),
            "touched_of_600": tch_s,
            "witness_given_touch_pct": round(100.0 * det_s / tch_s, 1) if tch_s > 0 else 0.0,
        }

    return {
        "standalone_transcript_verification": ver_fresh,
        "pooled_600_fresh_switched_distributions": pooled_600_switched,
        "per_distribution_breakdown": dist_summaries,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ad24-dir", type=Path, default=None)
    ap.add_argument("--ad25-dir", type=Path, default=None)
    ap.add_argument("--out-protocol", type=Path, default=DEFAULT_PROTOCOL_OUT)
    ap.add_argument("--out-receipt", type=Path, default=DEFAULT_RECEIPT_OUT)
    args = ap.parse_args()

    t0 = time.monotonic()

    # Freeze fresh generator protocol SHA-256 BEFORE generating or scoring any fresh distribution!
    args.out_protocol.parent.mkdir(parents=True, exist_ok=True)
    proto_bytes = (json.dumps(FROZEN_FRESH_GENERATORS_PROTOCOL, indent=2, sort_keys=True) + "\n").encode("utf-8")
    args.out_protocol.write_bytes(proto_bytes)
    proto_sha = hashlib.sha256(proto_bytes).hexdigest()

    ad24l_repro = replay_exposed_ad24l(args.ad24_dir)
    ad25q_repro = replay_exposed_ad25q(args.ad25_dir)

    assert hashlib.sha256(args.out_protocol.read_bytes()).hexdigest() == proto_sha
    fresh_results = run_frozen_fresh_generator_trials(FROZEN_FRESH_GENERATORS_PROTOCOL)

    payload = {
        "phase": "AD_followup4_ad24l_ad25q_replay_and_fresh_generator_trials",
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "frozen_fresh_generators_protocol_path": str(args.out_protocol.relative_to(REPO_ROOT)),
        "frozen_fresh_generators_protocol_sha256": proto_sha,
        "part1_exposed_ad24l_identity_discovery_replay": ad24l_repro,
        "part2_exposed_ad25q_policy_replay_and_whole_equation_controls": ad25q_repro,
        "part3_frozen_fresh_generator_distributions": fresh_results,
    }
    args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.out_receipt.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "elapsed_sec": payload["elapsed_sec"],
                "protocol_sha256": proto_sha,
                "ad24l": {
                    "grammar": ad24l_repro["grammar_counts"],
                    "survivors": ad24l_repro["discovery_panels"]["panel0_survivors"],
                    "fp_diagnostic_compat": ad24l_repro["posthoc_fixed_point_identity_diagnostic"][
                        "transcript_compatible_switches_caught"
                    ],
                },
                "ad25q_primary_600": {
                    k: v["detected_of_600"]
                    for k, v in ad25q_repro["primary_600_comparison_and_negative_controls"].items()
                },
                "ad25q_verified_episodes": (
                    ad25q_repro["standalone_transcript_verification"]["primary_and_ablations_13300"]["episodes_verified"]
                    + ad25q_repro["standalone_transcript_verification"]["random_whole_equations_1900"]["episodes_verified"]
                ),
                "fresh_pooled_600_switched": fresh_results["pooled_600_fresh_switched_distributions"],
                "fresh_quasigroup_19": next(
                    d["detections_of_120"]
                    for d in fresh_results["per_distribution_breakdown"]
                    if d["distribution_id"] == "Fresh_Size19_AffineDoubleSum_OddPrimeQuasigroup"
                ),
                "fresh_clean_controls": next(
                    d["detections_of_120"]
                    for d in fresh_results["per_distribution_breakdown"]
                    if d["distribution_id"] == "Fresh_Clean_Abelian_Controls_22_26_30"
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
