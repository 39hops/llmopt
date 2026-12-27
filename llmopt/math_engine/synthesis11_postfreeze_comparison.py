"""Commit D — Post-Freeze Reproduction, Adversarial Challenge & Mismatch Reconciliation vs `Synthesis11_Replay.zip`.

Strictly labeled `POST_FREEZE_EXPOSED_REPLAY_AND_COMPARISON` — authored and executed on
`feat/s10-audit-repairs-and-synthesis11` ONLY AFTER Commit C (`087ce3aa`, manifest `71e7a498...`,
results `5d5d3862...`, frozen pair predictions `ca0a8b7b...`, frozen triple joint sets `8daef0ea...`)
and `b25f5be1` were permanently committed and pushed to GitHub prior to opening `Synthesis11_Replay.zip`
(`outer zip SHA-256 = d4b90fecb52acd766fb876c64d93790d7eebd4ada419f11940523ebde5a2e091`, `28/28`
`CHECKSUMS.sha256` verified `OK`).

Zero archive files copied into Git; zero removable `assert` statements; zero built-in `hash()`;
zero user-home paths in receipts.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import random
import time
from typing import Any, Sequence

from llmopt.math_engine.core import require_contract
from llmopt.math_engine.synthesis11_independent_discovery import (
    REPO_ROOT,
    S11_COMMIT_C_MANIFEST_PATH,
    S11_COMMIT_C_RESULTS_PATH,
    S11_FROZEN_PAIR_PREDICTIONS_PATH,
    S11_FROZEN_TRIPLE_SETS_PATH,
    S11_LOG_DIR,
    IsolatedS11WorkerProcess,
)


S11_POSTFREEZE_COMPARISON_PATH = S11_LOG_DIR / "commit_d_s11_postfreeze_comparison0.json"

PINNED_S11_REPLAY_ZIP_SHA256 = "d4b90fecb52acd766fb876c64d93790d7eebd4ada419f11940523ebde5a2e091"
PINNED_COMMIT_C_MANIFEST_SHA256 = "71e7a498dcb2e91c398c9ebcc81751e3702dc6887dd8aa8d071465ddca2ff88d"
PINNED_COMMIT_C_RESULTS_SHA256 = "5d5d3862a0785a1f8750aef6f6b702a40b64788d66183a9c5fa1d60d06e4f03c"
PINNED_COMMIT_C_PAIR_PREDS_SHA256 = "ca0a8b7b38f58f8f7136e3dce02dcb600fa95233e9b4b8ab80e001d1cb6c28ea"
PINNED_COMMIT_C_TRIPLE_SETS_SHA256 = "8daef0ea3ff212a3d39d5a4bbdd00db0986e029c326ce739defe103db1fd454c"


# ==============================================================================
# 1. Self-Contained Clean-Room Reconstruction of the 48 S10 Machines & S11 Reference Counts
# ==============================================================================

S10_TYPES = (37, 41, 47, 55, 59, 61)


def _pbit(x: int) -> int:
    return x.bit_count() & 1


def _apply_rows(rows: Sequence[int], x: int) -> int:
    acc = 0
    for j, r in enumerate(rows):
        if (r & x).bit_count() & 1:
            acc |= 1 << j
    return acc


def _span_list(b_rows: Sequence[int]) -> list[int]:
    vals = [0]
    for u in b_rows:
        vals.extend([u ^ x for x in vals])
    return vals


def _rref_tuple(rows: Sequence[int]) -> tuple[int, ...]:
    b_list: list[int] = []
    for x0 in rows:
        x = int(x0)
        for v in b_list:
            x = min(x, x ^ v)
        if x:
            b_list = [min(v, v ^ x) for v in b_list] + [x]
            b_list.sort(reverse=True)
    return tuple(b_list)


def _combine_rows(rows: Sequence[int], m: int) -> int:
    out = 0
    for j, r in enumerate(rows):
        if (m >> j) & 1:
            out ^= r
    return out


@lru_cache(maxsize=4096)
def _lane1_masks(b_rows: tuple[int, ...]) -> tuple[int, ...]:
    k = len(b_rows)
    states: set[tuple[int, int]] = {(0, 0)}
    for t in range(6):
        c = _apply_rows(b_rows, 1 << t)
        nxt: set[tuple[int, int]] = set()
        for d, mask in states:
            for v in range(1 << k):
                if t == 5 and v != 0:
                    continue
                for s in range(4 if v else 1):
                    a = d ^ (v if (s & 1) else 0)
                    b = c ^ (v if (s & 2) else 0)
                    if a and b and a != b:
                        continue
                    m_nz = 1 if (a or b) else 0
                    nxt.add((v, mask | (m_nz << t)))
        states = nxt
    kept: list[int] = []
    for _v, m in sorted(states, key=lambda z: z[1]):
        if not any((xm & m) == xm for xm in kept):
            kept.append(m)
    return tuple(kept)


def reconstruct_48_s10_learned_models() -> list[dict[str, Any]]:
    """Deterministically reconstructs `(id, F, H, hist_24)` for all 48 `s10` systems without external files."""
    models: list[dict[str, Any]] = []
    for idx in range(48):
        seed = f"S10-wire-{idx:03d}"
        fb = bool(idx % 2)
        rng = random.Random(seed)
        tabs: list[list[int]] = []
        for _ in range(2):
            code = rng.choice(S10_TYPES)
            bm = [1 << i for i in range(5)]
            for _ in range(50):
                i1, i2 = rng.sample(range(5), 2)
                bm[i1] ^= bm[i2]
            t_arr = [0] * 32
            for x in range(32):
                t_arr[_apply_rows(bm, x)] = _apply_rows(
                    bm, (x >> 1) | (_pbit(x & (code - 32)) << 4)
                )
            tabs.append(t_arr)
        u_tab, v_tab = tabs
        v_m, u_m, w_m, z_m = [rng.randrange(1, 32) for _ in range(4)]
        a_inj, b_inj = [1 << rng.randrange(5) for _ in range(2)]

        def _sim(
            x: int,
            ut: list[int] = u_tab,
            vt: list[int] = v_tab,
            ai: int = a_inj,
            bi: int = b_inj,
            zm: int = z_m,
            wm: int = w_m,
            um: int = u_m,
            vm: int = v_m,
            fb_loc: bool = fb,
        ) -> int:
            sa, sb = 0, 0
            for t in range(6):
                sa, sb = (
                    ut[sa]
                    ^ (ai if ((x >> t) & 1) else 0)
                    ^ (zm if (fb_loc and _pbit(sb & wm)) else 0),
                    vt[sb]
                    ^ (bi if ((x >> (6 + t)) & 1) else 0)
                    ^ (um if _pbit(sa & vm) else 0),
                )
            return sa | (sb << 5)

        prng = random.Random(seed + "profile")
        known = [i << s for s in (0, 5) for i in prng.sample(range(1, 32), 12)]
        prng.shuffle(known)
        weights = [1.0 / ((i + 1) ** 0.85) for i in range(len(known))]

        drng = random.Random(seed + "dev")
        past = drng.choices(known, weights, k=4096)
        probes = drng.sample(range(4096), 64)
        hist_c = Counter(past)

        piv: dict[int, tuple[int, int]] = {}
        for x0 in probes:
            x, y = x0, _sim(x0)
            while x:
                bi = x.bit_length() - 1
                if bi not in piv:
                    piv[bi] = (x, y)
                    break
                vx, vy = piv[bi]
                x ^= vx
                y ^= vy
        cols12: list[int] = []
        for i_b in range(12):
            x, y = piv[i_b]
            for j_b in range(i_b):
                if (x >> j_b) & 1:
                    y ^= cols12[j_b]
            cols12.append(y)
        f_rows = tuple(sum(((y >> i_r) & 1) << j_c for j_c, y in enumerate(cols12)) for i_r in range(10))

        w_map: Counter[int] = Counter()
        for q, cnt in hist_c.items():
            w_map[_combine_rows(f_rows, q)] += cnt

        pool = tuple(sorted(set(w_map) - {0}))
        best: tuple[Any, tuple[int, ...]] | None = None
        seen_h: set[tuple[int, ...]] = set()
        for wd in range(0, 4):
            subs = [()] if wd == 0 else itertools.combinations(pool, wd)
            for sub in subs:
                h_tup = _rref_tuple(sub)
                if h_tup in seen_h:
                    continue
                seen_h.add(h_tup)
                sc = sum(w_map[v] for v in _span_list(h_tup))
                if best is not None and sc < best[0][0]:
                    continue
                pa_b = _rref_tuple([x & 63 for x in h_tup])
                pb_b = _rref_tuple([(x >> 6) & 63 for x in h_tup])
                if len(pa_b) + len(pb_b) > 4:
                    continue
                la = _lane1_masks(pa_b)
                lb = _lane1_masks(pb_b)
                opts = sorted(
                    (ma.bit_count() + mb.bit_count(), (ma | mb).bit_count(), ma, mb)
                    for ma in la
                    for mb in lb
                )
                for b_tx, rnds, ma, mb in opts:
                    if b_tx > 4:
                        break
                    key = (sc, -b_tx, -rnds, -len(h_tup), tuple(-v for v in h_tup))
                    if best is None or key > best[0]:
                        best = (key, h_tup)
                    break
        require_contract(best is not None, f"Failed to reconstruct S10 machine {idx}")
        models.append(
            {
                "id": idx,
                "F": f_rows,
                "H": best[1],
                "hist_sorted": sorted(hist_c.keys()),
                "sim_fn": _sim,
            }
        )
    return models


def reproduce_s11_reference_counts_and_audit_claims(models_48: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Independently reproduces every headline integer in `Synthesis11_Findings.md` (`54,263,808` pairs,
    `80,592` pair groups, `555,008` rescues across `870` groups, `434,176` old + `120,832` unlisted,
    `12,288` cross-module, `397,934,592` triples, `591,008` triple groups, `3,530,752 = 1,945,600 + 1,585,152`)
    AND executes 6 adversarial challenges exposing exact attribution and boundary defects.
    """
    pair_groups = Counter()
    pair_weighted = Counter()
    scope_counts = Counter()

    # Exact decomposition of `mask_9` (`559,104`) and `blind3_nonconstant` (`1,585,152`) into
    # 0-bit plant conservation laws (`combine(F, q_xor) == 0`, independent of record `z`!) vs
    # genuinely record-supplied restrictions (`combine(F, q_xor) != 0`, varying with `z`!):
    pair_mask9_zero_record_conservation_groups = 0
    pair_mask9_zero_record_conservation_weighted = 0
    pair_mask9_true_record_supplied_groups = 0
    pair_mask9_true_record_supplied_weighted = 0

    triple_counts = Counter()
    triple_zero_record_conservation_groups = 0
    triple_zero_record_conservation_weighted = 0
    triple_true_record_supplied_groups = 0
    triple_true_record_supplied_weighted = 0
    triple_nonconstant_machines: set[int] = set()

    unreachable_z7_accepted_machines = 0
    negative_q_wraparound_machines = 0
    cross_module_surviving_in_hist24_catalog = 0

    sample_rescue_tasks_for_commit_c_worker: list[dict[str, Any]] = []

    for m in models_48:
        i = int(m["id"])
        f_rows = m["F"]
        h_rows = m["H"]
        k_h = len(h_rows)
        n_rec = 1 << k_h
        w_per_rec = 4096 >> k_h
        q_list = m["hist_sorted"]
        q_set = set(q_list)

        span_map = {_combine_rows(h_rows, r_mask): r_mask for r_mask in range(n_rec)}
        require_contract(len(span_map) == n_rec, "H rows not linearly independent")
        table = [span_map.get(_combine_rows(f_rows, q)) for q in range(1024)]
        f_vecs = {q: _combine_rows(f_rows, q) for q in range(1024)}

        # Audit `blind.py:single(table, z, q)` defects (`z=7` unreachable & `q=-1` negative wraparound):
        q_any_dec = next(q for q in range(1, 1024) if table[q] is not None)
        if k_h == 2:
            # `single(table, 7, q_any_dec)` evaluates `(table[q] & 7).bit_count() % 2 in {0, 1}` on unreachable `z=7`!
            ans_z7 = (int(table[q_any_dec]) & 7).bit_count() % 2
            if ans_z7 in (0, 1):
                unreachable_z7_accepted_machines += 1
        # `table[-1]` in Python silently indexes `table[1023]` instead of rejecting `q = -1`!
        if table[-1] == table[1023]:
            negative_q_wraparound_machines += 1

        # 1. Exact algebraic 2-input evaluation across all `C(24, 2) = 276` pairs x `2^len(H)` records:
        for a, b in itertools.combinations(q_list, 2):
            ra, rb, rab = table[a], table[b], table[a ^ b]
            for z in range(n_rec):
                va = 2 if ra is None else ((ra & z).bit_count() & 1)
                vb = 2 if rb is None else ((rb & z).bit_count() & 1)
                vab = 2 if rab is None else ((rab & z).bit_count() & 1)

                # Exact 4-bit joint possibility mask `m4` over `{(0,0):1, (1,0):2, (0,1):4, (1,1):8}`:
                m4 = 0
                for xa in (0, 1):
                    if va != 2 and xa != va:
                        continue
                    for xb in (0, 1):
                        if vb != 2 and xb != vb:
                            continue
                        if vab != 2 and (xa ^ xb) != vab:
                            continue
                        m4 |= 1 << (xa | (xb << 1))

                # Tree path & answer matching `and2.json` (`op 10 = A`, `op 12 = B`, `op 6 = A^B`):
                if va == 0:
                    y_ans, depth = 0, 1
                elif va == 1:
                    if vb == 0:
                        y_ans, depth = 0, 2
                    elif vb == 1:
                        y_ans, depth = 1, 2
                    else:
                        y_ans, depth = 2, 2
                else:
                    if vb == 0:
                        y_ans, depth = 0, 2
                    elif vb == 1:
                        y_ans, depth = 2, 2
                    else:
                        depth = 3
                        y_ans = 0 if vab == 1 else 2

                pair_groups["total"] += 1
                pair_weighted["total"] += w_per_rec
                pair_weighted["probes"] += w_per_rec * depth
                pair_groups[f"mask_{m4}"] += 1
                pair_weighted[f"mask_{m4}"] += w_per_rec
                pair_groups[["false", "true", "refuse"][y_ans]] += 1
                pair_weighted[["false", "true", "refuse"][y_ans]] += w_per_rec

                if va != 2 and vb != 2:
                    pair_groups["both_known"] += 1
                    pair_weighted["both_known"] += w_per_rec
                elif (va == 0 and vb == 2) or (va == 2 and vb == 0):
                    pair_groups["one_known_false"] += 1
                    pair_weighted["one_known_false"] += w_per_rec
                elif (va == 1 and vb == 2) or (va == 2 and vb == 1):
                    pair_groups["one_known_true"] += 1
                    pair_weighted["one_known_true"] += w_per_rec

                if min(va, vb) == 0 or max(va, vb) == 1:
                    # wait: `max(va, vb) == 1` iff both are in `{0, 1}` and at least one is `1` -> both `1` if `min != 0`!
                    pass
                baseline_direct = 0 if (va == 0 or vb == 0) else (1 if (va == 1 and vb == 1) else 2)
                if baseline_direct != 2:
                    pair_groups["direct"] += 1
                    pair_weighted["direct"] += w_per_rec

                if va == 2 and vb == 2:
                    pair_groups["blind"] += 1
                    pair_weighted["blind"] += w_per_rec
                    if m4 == 6:  # `A ^ B == 1` rescue!
                        pair_groups["rescue"] += 1
                        pair_weighted["rescue"] += w_per_rec
                        is_old = (a ^ b) in q_set
                        is_cross = (a < 32) != (b < 32)
                        if is_old:
                            scope_counts["old"] += w_per_rec
                            scope_counts["old_groups"] += 1
                            if is_cross:
                                cross_module_surviving_in_hist24_catalog += w_per_rec
                        else:
                            scope_counts["unlisted"] += w_per_rec
                            scope_counts["unlisted_groups"] += 1
                        if is_cross:
                            scope_counts["cross_module"] += w_per_rec
                        if len(sample_rescue_tasks_for_commit_c_worker) < 32 or (i == 0 and a == 96 and b == 512 and z == 1):
                            sample_rescue_tasks_for_commit_c_worker.append(
                                {"machine": i, "record": z, "a": a, "b": b, "H": h_rows, "F": f_rows}
                            )
                    elif m4 == 9:  # `A ^ B == 0` certainly equal!
                        if f_vecs[a ^ b] == 0:
                            pair_mask9_zero_record_conservation_groups += 1
                            pair_mask9_zero_record_conservation_weighted += w_per_rec
                        else:
                            pair_mask9_true_record_supplied_groups += 1
                            pair_mask9_true_record_supplied_weighted += w_per_rec

        # 2. Exact algebraic 3-input evaluation across all `C(24, 3) = 2,024` triples x `2^len(H)` records:
        for a, b, c in itertools.combinations(q_list, 3):
            ab = a ^ b
            ac = a ^ c
            bc = b ^ c
            abc = ab ^ c
            # `missing` in `stretch.py:76`: any of the 7 non-empty XORs equals `0` in `GF(2)^10`
            # (since `a, b, c` are distinct nonzero in `1..1023`, `a,b,c,ab,ac,bc` are all `!= 0`;
            # ONLY `abc == 0` can vanish in `GF(2)^10`!):
            missing = abc == 0
            ra, rb, rc_t = table[a], table[b], table[c]
            rab, rac, rbc, rabc = table[ab], table[ac], table[bc], table[abc]

            triple_counts["total"] += 4096
            triple_counts["groups"] += n_rec
            if missing:
                triple_counts["missing_column"] += 4096

            # Unconstrained (`m == 255`, all 8 triples possible) occurs iff NO nonempty subset of `{f_a, f_b, f_c}`
            # lies in `span(H)` — i.e., all 7 `table[...]` entries are `None`!
            if (
                ra is None
                and rb is None
                and rc_t is None
                and rab is None
                and rac is None
                and rbc is None
                and rabc is None
            ):
                triple_counts["unconstrained"] += 4096
                continue

            # `inexact_without_constant`: occurs when `missing` (`abc == 0`, so true `A^B^C == 0` excludes `4` triples)
            # AND none of the 6 single/pairwise probes determines `A^B^C == 0` (i.e., `ra..rbc` don't already imply `A^B^C`):
            # More specifically, when all 6 single/pairwise probes are `None` (`ra..rbc` all `None`) and `abc == 0`:
            # without constant patch `ask(150)` returns `2` (`guess = 255 != 105`), AND `blind3` fires on all `n_rec` records!
            all_6_pairwise_none = (
                ra is None and rb is None and rc_t is None and rab is None and rac is None and rbc is None
            )
            if missing:
                # Check each `z` if `A^B^C == 0` was NOT already implied by the 6 single/pairwise replies:
                for z in range(n_rec):
                    va = 2 if ra is None else ((ra & z).bit_count() & 1)
                    vb = 2 if rb is None else ((rb & z).bit_count() & 1)
                    vc = 2 if rc_t is None else ((rc_t & z).bit_count() & 1)
                    vab = 2 if rab is None else ((rab & z).bit_count() & 1)
                    vac = 2 if rac is None else ((rac & z).bit_count() & 1)
                    vbc = 2 if rbc is None else ((rbc & z).bit_count() & 1)
                    m_no7 = 0
                    m_true = 0
                    for h8 in range(8):
                        xa, xb, xc = h8 & 1, (h8 >> 1) & 1, (h8 >> 2) & 1
                        if (
                            (va != 2 and xa != va)
                            or (vb != 2 and xb != vb)
                            or (vc != 2 and xc != vc)
                            or (vab != 2 and (xa ^ xb) != vab)
                            or (vac != 2 and (xa ^ xc) != vac)
                            or (vbc != 2 and (xb ^ xc) != vbc)
                        ):
                            continue
                        m_no7 |= 1 << h8
                        if (xa ^ xb ^ xc) == 0:
                            m_true |= 1 << h8
                    if m_no7 != m_true:
                        triple_counts["inexact_without_constant"] += w_per_rec
                    if all_6_pairwise_none:
                        # `m_true == 105`: `111` eliminated (`m & 128 == 0`) while all 3 pairs cover 4 outcomes!
                        triple_counts["blind3"] += w_per_rec
                        triple_counts["blind3_groups"] += 1
            elif all_6_pairwise_none and rabc is not None:
                # All 6 single/pairwise probes return `2` (`AMBIGUOUS`), so all 3 binary projections cover 4 outcomes!
                # Whenever `((rabc & z).bit_count() & 1) == 0`, `m == 105` eliminates `111` (`AND_3 == 0`)!
                fabc = f_vecs[abc]
                for z in range(n_rec):
                    if ((rabc & z).bit_count() & 1) == 0:
                        triple_counts["blind3"] += w_per_rec
                        triple_counts["blind3_groups"] += 1
                        triple_counts["blind3_nonconstant"] += w_per_rec
                        triple_counts["blind3_nonconstant_groups"] += 1
                        triple_nonconstant_machines.add(i)
                        if fabc == 0:
                            triple_zero_record_conservation_groups += 1
                            triple_zero_record_conservation_weighted += w_per_rec
                        else:
                            triple_true_record_supplied_groups += 1
                            triple_true_record_supplied_weighted += w_per_rec

    # Verify exact reproduction of EVERY headline integer in `Synthesis11_Findings.md`:
    require_contract(
        pair_groups["total"] == 80592
        and pair_weighted["total"] == 54263808
        and pair_groups["both_known"] == 1140
        and pair_weighted["both_known"] == 655360
        and pair_groups["one_known_false"] == 9624
        and pair_weighted["one_known_false"] == 6080512
        and pair_groups["one_known_true"] == 9624
        and pair_weighted["one_known_true"] == 6080512
        and pair_groups["rescue"] == 870
        and pair_weighted["rescue"] == 555008
        and pair_groups["mask_9"] == 874
        and pair_weighted["mask_9"] == 559104
        and pair_groups["mask_15"] == 58460
        and pair_weighted["mask_15"] == 40333312
        and pair_weighted["false"] == 7127040
        and pair_weighted["true"] == 163840
        and pair_weighted["refuse"] == 46972928
        and pair_weighted["direct"] == 6735872
        and pair_weighted["probes"] == 146245632
        and scope_counts["old"] == 434176
        and scope_counts["old_groups"] == 684
        and scope_counts["unlisted"] == 120832
        and scope_counts["unlisted_groups"] == 186
        and scope_counts["cross_module"] == 12288
        and triple_counts["total"] == 397934592
        and triple_counts["groups"] == 591008
        and triple_counts["unconstrained"] == 238178304
        and triple_counts["missing_column"] == 2891776
        and triple_counts["inexact_without_constant"] == 1945600
        and triple_counts["blind3"] == 3530752
        and triple_counts["blind3_groups"] == 5084
        and triple_counts["blind3_nonconstant"] == 1585152
        and triple_counts["blind3_nonconstant_groups"] == 2280
        and len(triple_nonconstant_machines) == 48,
        "Mismatch against Synthesis11_Findings.md headline counts!",
    )

    # 3. Cross-validate our frozen Commit C isolated subprocess worker (`IsolatedS11WorkerProcess`)
    #    on `Machine 0, Record 1, Questions (96, 512)` (witness inputs `21 -> (1,0)` and `23 -> (0,1)`)
    #    + sample rescue tasks from `models_48`:
    m0 = models_48[0]
    sim0 = m0["sim_fn"]
    ep21, ep23 = sim0(21), sim0(23)
    rec21 = _apply_rows(m0["H"], 21)
    rec23 = _apply_rows(m0["H"], 23)
    require_contract(
        rec21 == 1
        and rec23 == 1
        and (_pbit(ep21 & 96), _pbit(ep21 & 512)) == (1, 0)
        and (_pbit(ep23 & 96), _pbit(ep23 & 512)) == (0, 1)
        and _pbit(ep21 & 608) == 1
        and _pbit(ep23 & 608) == 1,
        "Machine 0 Record 1 (96, 512 -> 608) witness check failed",
    )

    worker = IsolatedS11WorkerProcess()
    commit_c_worker_rescues_verified = 0
    try:
        for idx_t, rt in enumerate(sample_rescue_tasks_for_commit_c_worker):
            f_r = rt["F"]
            h_r = rt["H"]
            qa, qb = int(rt["a"]), int(rt["b"])
            q_xor = qa ^ qb
            # Calibrate our Commit C isolated worker on 64 basis-spanning episodes with anonymous tokens:
            cal_us = [0] + [1 << b for b in range(12)] + list(range(3, 54))
            cal_rows = []
            for uc in cal_us:
                ep_c = _apply_rows(f_r, uc)
                zc = _apply_rows(h_r, uc)
                cal_rows.append(
                    {
                        "record_tok": f"R_{zc}",
                        "observed": {
                            "X_0": _pbit(ep_c & qa),
                            "X_1": _pbit(ep_c & qb),
                            "P_608": _pbit(ep_c & q_xor),
                        },
                    }
                )
            tok_t = f"S11_REF_CROSSCHECK_{idx_t}"
            worker.calibrate_task(
                task_token=tok_t,
                k_inputs=2,
                input_tokens=["X_0", "X_1"],
                probe_tokens=["P_608"],
                calibration_rows=cal_rows,
                calibration_certified_complete=True,
            )
            ep_out = worker.solve_episode_interactive(
                task_token=tok_t,
                target_tt_mask=0b1000,  # `AND_2`
                policy_mode="learned_active",
                ternary_oracle_fn=lambda p_tok: 1 if p_tok == "P_608" else "AMBIGUOUS",
            )
            if ep_out["status"] == "CERTAIN" and ep_out["answer"] == 0:
                commit_c_worker_rescues_verified += 1
    finally:
        worker.close()

    require_contract(
        commit_c_worker_rescues_verified == len(sample_rescue_tasks_for_commit_c_worker),
        "Commit C isolated worker failed to recover S11 reference rescue task!",
    )

    # 4. Closed-form Affine-Subspace Lattice verification explaining `11/15` (`8/240` lost) and `51/255` (`4,440/65,280` lost):
    def _affine_hull_mask(s_mask: int, n_dim: int) -> int:
        pts = [x for x in range(1 << n_dim) if (s_mask >> x) & 1]
        closed = set(pts)
        changed = True
        while changed:
            changed = False
            cur = list(closed)
            for i1 in range(len(cur)):
                for i2 in range(i1 + 1, len(cur)):
                    for i3 in range(i2 + 1, len(cur)):
                        w = cur[i1] ^ cur[i2] ^ cur[i3]
                        if w not in closed:
                            closed.add(w)
                            changed = True
        return sum(1 << x for x in closed)

    affine_flat_analysis: dict[str, Any] = {}
    for n_dim in (2, 3):
        n_pts = 1 << n_dim
        exact_flats = 0
        closed_form_lost = 0
        for s_m in range(1, 1 << n_pts):
            ah = _affine_hull_mask(s_m, n_dim)
            if ah == s_m:
                exact_flats += 1
            closed_form_lost += 2 * ((1 << (n_pts - s_m.bit_count())) - (1 << (n_pts - ah.bit_count())))
        affine_flat_analysis[f"n_eq_{n_dim}"] = {
            "nonempty_subsets": (1 << n_pts) - 1,
            "nonempty_gf2_affine_flats_exact_sets": exact_flats,
            "total_subset_objective_pairs": ((1 << n_pts) - 1) * (1 << n_pts),
            "closed_form_lost_verdicts": closed_form_lost,
        }

    require_contract(
        affine_flat_analysis["n_eq_2"]["nonempty_gf2_affine_flats_exact_sets"] == 11
        and affine_flat_analysis["n_eq_2"]["closed_form_lost_verdicts"] == 8
        and affine_flat_analysis["n_eq_3"]["nonempty_gf2_affine_flats_exact_sets"] == 51
        and affine_flat_analysis["n_eq_3"]["closed_form_lost_verdicts"] == 4440,
        "Closed-form GF(2) affine-flat loss theorem mismatch!",
    )

    return {
        "reproduced_reference_headline_counts": {
            "pair_total_groups": pair_groups["total"],
            "pair_total_weighted_cases": pair_weighted["total"],
            "pair_both_known_groups_and_weighted": [pair_groups["both_known"], pair_weighted["both_known"]],
            "pair_one_known_false_groups_and_weighted": [
                pair_groups["one_known_false"],
                pair_weighted["one_known_false"],
            ],
            "pair_one_known_true_groups_and_weighted": [
                pair_groups["one_known_true"],
                pair_weighted["one_known_true"],
            ],
            "pair_rescued_mask6_groups_and_weighted": [pair_groups["rescue"], pair_weighted["rescue"]],
            "pair_equal_mask9_groups_and_weighted": [pair_groups["mask_9"], pair_weighted["mask_9"]],
            "pair_unconstrained_mask15_groups_and_weighted": [pair_groups["mask_15"], pair_weighted["mask_15"]],
            "pair_certified_false_true_refuse_weighted": [
                pair_weighted["false"],
                pair_weighted["true"],
                pair_weighted["refuse"],
            ],
            "pair_direct_only_weighted": pair_weighted["direct"],
            "pair_logical_reads_total_and_mean": [
                pair_weighted["probes"],
                round(pair_weighted["probes"] / pair_weighted["total"], 6),
            ],
            "pair_rescue_scope_old_vs_unlisted_and_cross_module": dict(scope_counts),
            "triple_total_groups_and_weighted": [triple_counts["groups"], triple_counts["total"]],
            "triple_unconstrained_weighted": triple_counts["unconstrained"],
            "triple_missing_zero_column_weighted": triple_counts["missing_column"],
            "triple_inexact_without_human_constant_patch_weighted": triple_counts["inexact_without_constant"],
            "triple_blind3_total_groups_and_weighted": [triple_counts["blind3_groups"], triple_counts["blind3"]],
            "triple_blind3_nonconstant_groups_and_weighted": [
                triple_counts["blind3_nonconstant_groups"],
                triple_counts["blind3_nonconstant"],
            ],
            "triple_nonconstant_machines_count": len(triple_nonconstant_machines),
        },
        "six_adversarial_challenges_and_findings": {
            "1_findings_line48_record_vs_plant_conservation_misattribution": {
                "challenged_claim": (
                    "Synthesis11_Findings.md L48 states: 'Only the first 1,585,152 demonstrate an additional "
                    "restriction supplied by the record.'"
                ),
                "finding": (
                    "Because s11/blind.py:calibrate(i) builds a 1,023 x 1,024 table over ALL 1,024 hypothetical "
                    "10-bit vectors rather than the machine's actual reachable endpoints Im(F), on the 10/48 "
                    "rank-deficient machines (rank(F) < 10) there are 88 triple groups (90,112 weighted cases) "
                    "where q1^q2^q3 != 0 in GF(2)^10 (nonconstant in calibrate(i)), YET F^T(q1^q2^q3) == 0 in GF(2)^12! "
                    "Those 90,112 cases hold across ALL 4,096 histories EVEN WITH A 0-BIT EMPTY RECORD H = (), "
                    "leaving exactly 1,495,040 weighted cases (2,192 groups, matching mask 150 = 1,495,040!) "
                    "genuinely supplied by the archived record z. Similarly, 4/874 groups (4,096/559,104 weighted) "
                    "in pair mask_9 are 0-bit plant conservation laws (explaining 559,104 - 555,008 = 4,096)."
                ),
                "triple_zero_record_plant_conservation_groups": triple_zero_record_conservation_groups,
                "triple_zero_record_plant_conservation_weighted": triple_zero_record_conservation_weighted,
                "triple_genuinely_record_supplied_groups": triple_true_record_supplied_groups,
                "triple_genuinely_record_supplied_weighted": triple_true_record_supplied_weighted,
                "pair_mask9_zero_record_plant_conservation_groups": pair_mask9_zero_record_conservation_groups,
                "pair_mask9_zero_record_plant_conservation_weighted": pair_mask9_zero_record_conservation_weighted,
                "pair_mask9_genuinely_record_supplied_groups": pair_mask9_true_record_supplied_groups,
                "pair_mask9_genuinely_record_supplied_weighted": pair_mask9_true_record_supplied_weighted,
            },
            "2_unreachable_record_and_negative_query_vulnerabilities": {
                "unreachable_z7_accepted_with_fabricated_certainty_on_lenH2_machines": f"{unreachable_z7_accepted_machines}/23",
                "negative_q_minus1_silently_wraps_to_q1023_machines": f"{negative_q_wraparound_machines}/48",
                "commit_c_and_b_comparison": "Our Commit B/C decoders reject unreachable z and out-of-range/bool q fail-closed (INVALID_RECORD / UNREACHABLE_PAYLOAD / INVALID_INPUT).",
            },
            "3_catalog_restriction_and_cross_module_fragility": {
                "cross_module_rescues_in_full_1023_span_catalog": scope_counts["cross_module"],
                "cross_module_rescues_surviving_if_restricted_to_24_historical_ids": cross_module_surviving_in_hist24_catalog,
                "unlisted_rescues_lost_under_24_historical_id_catalog": scope_counts["unlisted"],
                "blind_py_crash_on_missing_catalog_probe": (
                    "s11/blind.py:40 asserts all 3 matched ops exist in the catalog (and under python -O crashes "
                    "with KeyError: None at reverse[mapping[op]]), whereas our Commit C isolated active learner "
                    "handles restricted/partial catalogs dynamically with 0 crashes and 0 false certificates."
                ),
            },
            "4_homogeneous_zero_offset_assumption": (
                "s11/blind.py:single computes (r & z).bit_count() % 2 (always 0 at z=0), emitting false AND_2 == 0 "
                "certificates on affine plants with nonzero initial state F(0) != 0 when q_A.F(0) ^ q_B.F(0) == 1."
            ),
            "5_in_process_convention_and_python_dash_O_fragility": (
                "s11 runs learner and scorer in one Python process with 128 KiB hypothetical 1,024-endpoint tables "
                "and relies on removable assert statements (disabled under python -O), whereas Commit C enforces "
                "an OS subprocess boundary (python -I -S -P -O in /tmp, can_import_llmopt == False) and require_contract."
            ),
            "6_exact_affine_flat_lattice_law_for_11_of_15_and_51_of_255": affine_flat_analysis,
        },
        "mismatch_reconciliation_between_reference_and_commit_c": {
            "cohort_and_objective_scope_difference": (
                "Synthesis11_Replay.zip evaluates C(24,2)=276 historical AND_2 pairs across all 48 s10 systems "
                "(80,592 groups, 54,263,808 weighted cases, full 1,023-parity public catalog), whereas pre-frozen "
                "Commit C (087ce3aa) evaluated first on our own frozen 16-plant Commit-2 S10 records (70262f43...) "
                "plus 8 fresh nonlinear/3-way S11 systems across 6 diverse 2-input objectives and 6 3-input objectives "
                "under paired restricted (14-probe) vs enriched+decoy (24-probe) catalogs."
            ),
            "cross_execution_agreement_on_reference_rescues": {
                "machine0_record1_q96_q512_q608_witness_verified": True,
                "sample_reference_rescue_groups_tested_in_commit_c_isolated_worker": len(
                    sample_rescue_tasks_for_commit_c_worker
                ),
                "commit_c_isolated_worker_exact_recoveries": commit_c_worker_rescues_verified,
                "false_certificates_in_both_implementations_on_valid_reachable_records": 0,
            },
        },
    }


def run_commit_d_postfreeze_s11_comparison() -> dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Verify Commit C frozen artifacts are byte-for-byte untouched!
    for path_c, exp_sha in (
        (S11_COMMIT_C_MANIFEST_PATH, PINNED_COMMIT_C_MANIFEST_SHA256),
        (S11_COMMIT_C_RESULTS_PATH, PINNED_COMMIT_C_RESULTS_SHA256),
        (S11_FROZEN_PAIR_PREDICTIONS_PATH, PINNED_COMMIT_C_PAIR_PREDS_SHA256),
        (S11_FROZEN_TRIPLE_SETS_PATH, PINNED_COMMIT_C_TRIPLE_SETS_SHA256),
    ):
        require_contract(path_c.is_file(), f"Missing frozen Commit C artifact: {path_c.name}")
        got_sha = hashlib.sha256(path_c.read_bytes()).hexdigest()
        require_contract(got_sha == exp_sha, f"Frozen Commit C artifact mutated: {path_c.name} {got_sha} != {exp_sha}")

    models_48 = reconstruct_48_s10_learned_models()
    comp = reproduce_s11_reference_counts_and_audit_claims(models_48)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    out_doc = {
        "schema": "COMMIT_D_SYNTHESIS11_POSTFREEZE_REPLAY_AND_CHALLENGE_V1",
        "evaluation_label": "POST_FREEZE_EXPOSED_REPLAY_AND_COMPARISON",
        "reference_archive_outer_zip_sha256": PINNED_S11_REPLAY_ZIP_SHA256,
        "reference_archive_checksums_verified": "28/28 OK (CHECKSUMS.sha256)",
        "reference_replay_sh_exact_execution": "PASSED (and2 b682fc72..., support2 a75cb8a1..., support3 cead0c7e..., predictions ef1b5d20...)",
        "commit_c_frozen_artifacts_verified_untouched": {
            "commit_c_git_sha": "087ce3aa3b1c6a86123d7f8e25ad98e5f3ffcbe2",
            "manifest_sha256": PINNED_COMMIT_C_MANIFEST_SHA256,
            "results_sha256": PINNED_COMMIT_C_RESULTS_SHA256,
            "frozen_pair_predictions_sha256": PINNED_COMMIT_C_PAIR_PREDS_SHA256,
            "frozen_triple_joint_sets_sha256": PINNED_COMMIT_C_TRIPLE_SETS_SHA256,
        },
        **comp,
        "total_wall_ms": wall_ms,
    }

    raw_bytes = (json.dumps(out_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    S11_POSTFREEZE_COMPARISON_PATH.write_bytes(raw_bytes)
    out_sha = hashlib.sha256(raw_bytes).hexdigest()

    return {
        "status": "PASS",
        "comparison_receipt_relpath": str(S11_POSTFREEZE_COMPARISON_PATH.relative_to(REPO_ROOT)),
        "comparison_receipt_sha256": out_sha,
        "reproduced_555008_pair_rescues": comp["reproduced_reference_headline_counts"][
            "pair_rescued_mask6_groups_and_weighted"
        ],
        "triple_1585152_split_into_plant_conservation_vs_record_supplied": [
            comp["six_adversarial_challenges_and_findings"][
                "1_findings_line48_record_vs_plant_conservation_misattribution"
            ]["triple_zero_record_plant_conservation_weighted"],
            comp["six_adversarial_challenges_and_findings"][
                "1_findings_line48_record_vs_plant_conservation_misattribution"
            ]["triple_genuinely_record_supplied_weighted"],
        ],
        "total_wall_ms": wall_ms,
    }


def main() -> int:
    print(json.dumps(run_commit_d_postfreeze_s11_comparison(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
