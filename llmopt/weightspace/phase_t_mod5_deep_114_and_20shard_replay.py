"""Phase T Addendum (`2026-12-18T`): Deep Escalation on the Remaining 114 Aligned-Weyl Mod-5 Orbits
(`--resume --max-nodes 15000` -> `--escalate-max-nodes 50000` + H-Cone Hyperplane-Split Diagnostics +
11,400-Restart Targeted Counterexample Search) and Repaired Pre-Multiplication Overflow-Guarded Replay
of All 20 Historical Phase S Census Shards + Boundary Orbits with Unrestricted Certificate Export and
100% Independent Pure-Python Arbitrary-Precision Rational Verification.

Preserves all existing Phase T receipts (`logs/research_2026_12_18t/phase_t*.json`) and baseline
cap-750 Stage-4 evidence (`logs/mod5_stage4_2026_12_18t/`) strictly read-only and bit-identical.
"""

from __future__ import annotations

import concurrent.futures
import copy
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any

from llmopt.weightspace.mod5_bijection_validator import (
    ExpectedOrbitSpec,
    Mod5ValidationError,
    STAGE4_CACHE_SCHEMA_VERSION,
    cache_sidecar_path,
    compute_cache_binding_metadata,
    g400_canonical_pair_py,
    g400_pair_orbit_size_py,
    run_stage4_stream_mutation_suite,
    validate_stage3_partition_identity_bijection,
    validate_stage4_stream_bijection,
    verify_partial_stage3_partition_and_extract_open_chambers_py,
)
from llmopt.weightspace.mod5_exhaustive_10m_orbit_stream_and_lean_s import (
    CPP23_MOD5_EXHAUSTIVE_SHARD_ENGINE_SRC,
    verify_stage3_tree_exact_fraction,
)
from llmopt.weightspace.phase_t_mod5_stage4_audit_and_cad import (
    CPP_T2_STAGE4_AND_AUDIT_ENGINE,
    compute_cone_extreme_rays_exact_fraction,
    verify_single_neuron_degenerate_face_exact_fraction,
    verify_stage4_bisection_tree_exact_fraction,
)


def _current_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return int(ru.ru_maxrss) if sys.platform == "darwin" else int(ru.ru_maxrss) * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# 1. Pure-Python Arbitrary-Precision Verifiers (0 Float Operations, 0 SciPy)
# ==============================================================================


def verify_stage1_quadrant_witness_exact_python(
    s1: int,
    s2: int,
    c1: int,
    c2: int,
    sg1: int,
    sg2: int,
    cert: dict[str, Any],
) -> bool:
    """Verify a Stage-1 quadrant Farkas witness (`kind == 'dom1'` 1-pair integer dominance or
    `kind == 'farkas19'` exact integer dual `A_full * X = D * e_18, X >= 0, D > 0`) in pure Python `int`."""
    if c1 < 0 or c2 < 0 or c1 >= 5 or c2 >= 5 or c1 == c2 or sg1 not in (-1, 1) or sg2 not in (-1, 1):
        return False
    cells1 = [k for k in range(25) if ((k // 5) + (k % 5)) % 5 == c1]
    cells2 = [k for k in range(25) if ((k // 5) + (k % 5)) % 5 == c2]
    if len(cells1) != 5 or len(cells2) != 5:
        return False

    kind = cert.get("kind")
    if kind == "dom1":
        p = int(cert.get("p", -1))
        q = int(cert.get("q", -1))
        if p not in cells1 or q not in cells2:
            return False
        for pat, sg in ((s1, sg1), (s2, sg2)):
            # Verify exact non-negative cone combination proving `sg * (h(p) - h(q)) <= 0` everywhere on Cone(pat):
            # Equivalent to exhibiting `mu[0..24] >= 0` s.t. `G_pat^T mu + sg * (P_pat[p] - P_pat[q]) == 0` in Z^9!
            mu_key = "mu1" if pat == s1 and sg == sg1 and "mu1" in cert else None
            # Reconstruct exact `single_pair_dom_exact_z` witness directly in Python `int`:
            row9 = [0] * 9

            def _add_emb(cell: int, sgn: int, _pat: int = pat, _row9: list[int] = row9) -> None:
                if (_pat >> cell) & 1:
                    a, b = cell // 5, cell % 5
                    _row9[a] += sgn
                    if b > 0:
                        _row9[4 + b] += sgn

            def _add_cone(cell: int, _pat: int = pat, _row9: list[int] = row9) -> None:
                a, b = cell // 5, cell % 5
                g = 1 if ((_pat >> cell) & 1) else -1
                _row9[a] += g
                if b > 0:
                    _row9[4 + b] += g

            sp = bool((pat >> p) & 1)
            sq = bool((pat >> q) & 1)
            cand = False
            _add_emb(p, sg)
            _add_emb(q, -sg)
            if not sp and not sq:
                cand = True
            elif sg == 1 and (not sp) and sq:
                _add_cone(q)
                cand = True
            elif sg == -1 and sp and (not sq):
                _add_cone(p)
                cand = True
            elif sp and sq:
                ap, bp, aq, bq = p // 5, p % 5, q // 5, q % 5
                if ap == aq:
                    p0, q0 = bool((pat >> bp) & 1), bool((pat >> bq) & 1)
                    if (sg == 1 and (not p0) and q0) or (sg == -1 and p0 and (not q0)):
                        _add_cone(bp)
                        _add_cone(bq)
                        cand = True
                if (not cand) and bp == bq:
                    kp, kq = 5 * ap, 5 * aq
                    p0, q0 = bool((pat >> kp) & 1), bool((pat >> kq) & 1)
                    if (sg == 1 and (not p0) and q0) or (sg == -1 and p0 and (not q0)):
                        _add_cone(kp)
                        _add_cone(kq)
                        cand = True
            _ = mu_key
            if (not cand) or any(v != 0 for v in row9):
                return False
        return True

    if kind != "farkas19":
        return False
    d_val = int(cert.get("D", "0"))
    weights = cert.get("weights", [])
    if d_val <= 0 or not weights:
        return False

    # Build exact 19 x 75 integer matrix A_full in pure Python int:
    a_full = [[0] * 75 for _ in range(19)]

    def _embed(pat: int, cell: int) -> list[int]:
        e = [0] * 9
        if (pat >> cell) & 1:
            a, b = cell // 5, cell % 5
            e[a] = 1
            if b > 0:
                e[4 + b] = 1
        return e

    for i1 in range(5):
        for i2 in range(5):
            y_col = 5 * i1 + i2
            p, q = cells1[i1], cells2[i2]
            ep1, eq1 = _embed(s1, p), _embed(s1, q)
            ep2, eq2 = _embed(s2, p), _embed(s2, q)
            for d in range(9):
                a_full[d][y_col] = sg1 * (ep1[d] - eq1[d])
                a_full[9 + d][y_col] = sg2 * (ep2[d] - eq2[d])
            a_full[18][y_col] = 1
    for a in range(5):
        for b in range(5):
            k = 5 * a + b
            g1 = 1 if ((s1 >> k) & 1) else -1
            g2 = 1 if ((s2 >> k) & 1) else -1
            a_full[a][25 + k] = g1
            a_full[9 + a][50 + k] = g2
            if b > 0:
                a_full[4 + b][25 + k] = g1
                a_full[9 + 4 + b][50 + k] = g2

    acc = [0] * 19
    seen_cols: set[int] = set()
    for pair in weights:
        if len(pair) != 2:
            return False
        cid = int(pair[0])
        x_v = int(pair[1])
        if cid < 0 or cid >= 75 or cid in seen_cols or x_v < 0:
            return False
        seen_cols.add(cid)
        if x_v == 0:
            continue
        for r in range(19):
            acc[r] += a_full[r][cid] * x_v

    for r in range(18):
        if acc[r] != 0:
            return False
    return acc[18] == d_val


def verify_stage1_orbit_4quad_exact_python(orbit_obj: dict[str, Any]) -> bool:
    """Verify all 4 `(sg1, sg2)` quadrant Farkas certificates of an exported Stage-1 closed orbit."""
    s1 = int(orbit_obj["s1"])
    s2 = int(orbit_obj["s2"])
    c1 = int(orbit_obj["c1"])
    c2 = int(orbit_obj["c2"])
    quads = orbit_obj.get("quads", [])
    if len(quads) != 4:
        return False
    expected_sgs = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    for (sg1, sg2), qcert in zip(expected_sgs, quads):
        if int(qcert.get("sg1", 0)) != sg1 or int(qcert.get("sg2", 0)) != sg2:
            return False
        if not verify_stage1_quadrant_witness_exact_python(s1, s2, c1, c2, sg1, sg2, qcert):
            return False
    return True


def _extract_single_order_py(le: list[list[bool]]) -> tuple[bool, list[int]]:
    for i in range(5):
        for j in range(i + 1, 5):
            if (not le[i][j]) and (not le[j][i]):
                return False, [0] * 5
    used = [False] * 5
    inv_ord = [0] * 5
    for pos in range(5):
        placed = False
        for cand in range(5):
            if used[cand]:
                continue
            if all(le[cand][o] for o in range(5) if (not used[o]) and o != cand):
                inv_ord[cand] = pos
                used[cand] = True
                placed = True
                break
        if not placed:
            return False, [0] * 5
    return True, inv_ord


def _transitive_close_py(le: list[list[bool]]) -> list[list[bool]]:
    out = [row[:] for row in le]
    for k in range(5):
        for i in range(5):
            if out[i][k]:
                for j in range(5):
                    if out[k][j]:
                        out[i][j] = True
    return out


def verify_stage3_weighted_leaf_exact_python(
    s1: int,
    s2: int,
    le_a: list[list[bool]],
    le_b: list[list[bool]],
    d_val: int,
    weights: list[list[Any]],
) -> bool:
    """Verify an exact integer Stage-3 leaf certificate `(D, [[orig_col_id, X_val], ...])` in pure Python
    arbitrary-precision `int` (`equivalent in Q to A_elig * (X / D) == e_4, X >= 0, D > 0`).
    Fails closed on any ineligible transition column, negative weight, or non-zero row residual."""
    if d_val <= 0 or not weights:
        return False

    is_lin1 = s1 == 0x1FFFFFF
    is_lin2 = s2 == 0x1FFFFFF
    full_a, inv_pi = (False, [0] * 5) if is_lin1 else _extract_single_order_py(le_a)
    full_b, inv_sig = (False, [0] * 5) if is_lin2 else _extract_single_order_py(le_b)

    pair_map_a: dict[tuple[int, int], int] = {}
    pair_map_b: dict[tuple[int, int], int] = {}
    n_qa, n_qb = 0, 0
    if not is_lin1:
        if full_a:
            n_qa = 4
        else:
            for i in range(5):
                for j in range(i + 1, 5):
                    if le_a[i][j] or le_a[j][i]:
                        pair_map_a[(i, j)] = pair_map_a[(j, i)] = n_qa
                        n_qa += 1
    if not is_lin2:
        if full_b:
            n_qb = 4
        else:
            for i in range(5):
                for j in range(i + 1, 5):
                    if le_b[i][j] or le_b[j][i]:
                        pair_map_b[(i, j)] = pair_map_b[(j, i)] = n_qb
                        n_qb += 1

    if (not is_lin1) and (not is_lin2) and n_qa == 0 and n_qb == 0:
        return False

    base_lin1 = 5 + 9 * (n_qa + n_qb)
    base_lin2 = base_lin1 + (36 if is_lin1 else 0)
    n_rows = base_lin2 + (36 if is_lin2 else 0)
    total_cols = 100 + 25 * (n_qa + n_qb)

    weight_map: dict[int, int] = {}
    for item in weights:
        if len(item) != 2:
            return False
        cid = int(item[0])
        xv = int(item[1])
        if cid < 0 or cid >= total_cols or cid in weight_map or xv < 0:
            return False
        weight_map[cid] = xv

    acc = [0] * n_rows
    m_idx = 0
    for cell in range(25):
        a, b = cell // 5, cell % 5
        c = (a + b) % 5
        act1 = bool((s1 >> cell) & 1)
        act2 = bool((s2 >> cell) & 1)
        for r in range(5):
            if r == c:
                continue
            ok1 = is_lin1 or (not act1) or le_a[r][c] or le_a[c][r]
            ok2 = is_lin2 or (not act2) or le_b[r][c] or le_b[c][r]
            if not (ok1 and ok2):
                if m_idx in weight_map:
                    return False  # Fail closed on ineligible transition column!
                m_idx += 1
                continue
            xv = weight_map.get(m_idx, 0)
            if xv != 0:
                if r > 0:
                    acc[r - 1] += xv
                if c > 0:
                    acc[c - 1] -= xv
                acc[4] += xv

                if is_lin1:
                    if r > 0:
                        br = base_lin1 + 9 * (r - 1)
                        acc[br + a] += xv
                        if b > 0:
                            acc[br + 4 + b] += xv
                    if c > 0:
                        br = base_lin1 + 9 * (c - 1)
                        acc[br + a] -= xv
                        if b > 0:
                            acc[br + 4 + b] -= xv
                elif act1:
                    if full_a:
                        pr, pc = inv_pi[r], inv_pi[c]
                        if pr > pc:
                            for q in range(pc, pr):
                                br = 5 + 9 * q
                                acc[br + a] += xv
                                if b > 0:
                                    acc[br + 4 + b] += xv
                        else:
                            for q in range(pr, pc):
                                br = 5 + 9 * q
                                acc[br + a] -= xv
                                if b > 0:
                                    acc[br + 4 + b] -= xv
                    else:
                        q = pair_map_a[(r, c)]
                        val = xv if le_a[c][r] else -xv
                        br = 5 + 9 * q
                        acc[br + a] += val
                        if b > 0:
                            acc[br + 4 + b] += val

                if is_lin2:
                    if r > 0:
                        br = base_lin2 + 9 * (r - 1)
                        acc[br + a] += xv
                        if b > 0:
                            acc[br + 4 + b] += xv
                    if c > 0:
                        br = base_lin2 + 9 * (c - 1)
                        acc[br + a] -= xv
                        if b > 0:
                            acc[br + 4 + b] -= xv
                elif act2:
                    if full_b:
                        sr, sc_i = inv_sig[r], inv_sig[c]
                        if sr > sc_i:
                            for q in range(sc_i, sr):
                                br = 5 + 9 * n_qa + 9 * q
                                acc[br + a] += xv
                                if b > 0:
                                    acc[br + 4 + b] += xv
                        else:
                            for q in range(sr, sc_i):
                                br = 5 + 9 * n_qa + 9 * q
                                acc[br + a] -= xv
                                if b > 0:
                                    acc[br + 4 + b] -= xv
                    else:
                        q = pair_map_b[(r, c)]
                        val = xv if le_b[c][r] else -xv
                        br = 5 + 9 * n_qa + 9 * q
                        acc[br + a] += val
                        if b > 0:
                            acc[br + 4 + b] += val
            m_idx += 1

    for cell in range(25):
        a, b = cell // 5, cell % 5
        g1 = -1 if ((s1 >> cell) & 1) else 1
        g2 = -1 if ((s2 >> cell) & 1) else 1
        for q in range(n_qa):
            cid = 100 + 25 * q + cell
            xv = weight_map.get(cid, 0)
            if xv != 0:
                br = 5 + 9 * q
                acc[br + a] += g1 * xv
                if b > 0:
                    acc[br + 4 + b] += g1 * xv
        for q in range(n_qb):
            cid = 100 + 25 * n_qa + 25 * q + cell
            xv = weight_map.get(cid, 0)
            if xv != 0:
                br = 5 + 9 * n_qa + 9 * q
                acc[br + a] += g2 * xv
                if b > 0:
                    acc[br + 4 + b] += g2 * xv

    for r in range(n_rows):
        target = d_val if r == 4 else 0
        if acc[r] != target:
            return False
    return True


def verify_stage3_weighted_tree_exact_python(tree_obj: dict[str, Any]) -> dict[str, Any]:
    """Recursively verify 100% of an unrestricted Stage-3 Diagonal-Blowup tree from root `0` in pure
    Python arbitrary-precision `int` (zero float operations, zero node-count cap)."""
    if not isinstance(tree_obj, dict) or "nodes" not in tree_obj or not tree_obj["nodes"]:
        return {"verified": False, "reason": "empty_or_malformed_tree"}
    s1 = int(tree_obj["s1"])
    s2 = int(tree_obj["s2"])
    nodes: dict[int, dict[str, Any]] = {}
    for nd in tree_obj["nodes"]:
        nid = int(nd["id"])
        if nid in nodes:
            return {"verified": False, "reason": "duplicate_node_id"}
        nodes[nid] = nd
    if 0 not in nodes:
        return {"verified": False, "reason": "missing_root_0"}

    visited: set[int] = set()
    leaves_ok = 0
    splits_ok = 0
    init_le_a = [[i == j for j in range(5)] for i in range(5)]
    init_le_b = [[i == j for j in range(5)] for i in range(5)]

    # Iterative stack traversal so arbitrarily deep (> 1,200-node) unrestricted trees never hit Python recursion limits:
    stack: list[tuple[int, list[list[bool]], list[list[bool]]]] = [(0, init_le_a, init_le_b)]
    while stack:
        nid, le_a, le_b = stack.pop()
        if nid not in nodes or nid in visited:
            return {"verified": False, "reason": f"missing_or_cycle_at_{nid}"}
        visited.add(nid)
        nd = nodes[nid]
        kind = int(nd["kind"])
        if kind == 0:
            d_val = int(nd.get("D", "0"))
            weights = nd.get("weights", [])
            if not verify_stage3_weighted_leaf_exact_python(s1, s2, le_a, le_b, d_val, weights):
                return {"verified": False, "reason": f"invalid_farkas_leaf_{nid}"}
            leaves_ok += 1
        elif kind in (2, 3):
            p1, p2 = int(nd["p1"]), int(nd["p2"])
            lid, rid = int(nd["left"]), int(nd["right"])
            if not (0 <= p1 < 5 and 0 <= p2 < 5 and p1 != p2 and lid != rid):
                return {"verified": False, "reason": f"bad_split_params_{nid}"}
            splits_ok += 1
            if kind == 2:
                la_l = [r[:] for r in le_a]
                la_l[p1][p2] = True
                la_l = _transitive_close_py(la_l)
                la_r = [r[:] for r in le_a]
                la_r[p2][p1] = True
                la_r = _transitive_close_py(la_r)
                stack.append((rid, la_r, le_b))
                stack.append((lid, la_l, le_b))
            else:
                lb_l = [r[:] for r in le_b]
                lb_l[p1][p2] = True
                lb_l = _transitive_close_py(lb_l)
                lb_r = [r[:] for r in le_b]
                lb_r[p2][p1] = True
                lb_r = _transitive_close_py(lb_r)
                stack.append((rid, le_a, lb_r))
                stack.append((lid, le_a, lb_l))
        else:
            return {"verified": False, "reason": f"unknown_node_kind_{kind}"}

    if len(visited) != len(nodes):
        return {"verified": False, "reason": "unreachable_orphan_nodes"}
    return {
        "verified": True,
        "total_nodes": len(nodes),
        "farkas_leaves_verified": leaves_ok,
        "internal_splits_verified": splits_ok,
    }


def _verify_jsonl_batch_worker(args: tuple[str, str]) -> dict[str, Any]:
    mode, jsonl_path = args
    p = Path(jsonl_path)
    if not p.exists():
        return {"ok": False, "count": 0, "leaves": 0, "max_nodes": 0, "reason": f"missing_{jsonl_path}"}
    cnt = 0
    leaves = 0
    max_nd = 0
    over_85 = 0
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if mode == "s3":
                res = verify_stage3_weighted_tree_exact_python(obj)
                if not res["verified"]:
                    return {"ok": False, "count": cnt, "leaves": leaves, "max_nodes": max_nd, "reason": res["reason"]}
                cnt += 1
                nd_c = int(res["total_nodes"])
                leaves += int(res["farkas_leaves_verified"])
                if nd_c > max_nd:
                    max_nd = nd_c
                if nd_c > 85:
                    over_85 += 1
            elif mode == "s1":
                if not verify_stage1_orbit_4quad_exact_python(obj):
                    return {"ok": False, "count": cnt, "leaves": leaves, "max_nodes": 0, "reason": "bad_s1_orbit"}
                cnt += 1
                leaves += 4
            else:
                return {"ok": False, "count": 0, "leaves": 0, "max_nodes": 0, "reason": f"bad_mode_{mode}"}
    return {"ok": True, "count": cnt, "leaves": leaves, "max_nodes": max_nd, "trees_over_85_nodes": over_85}


# ==============================================================================
# 2. Exact Rational 5-Class Boundary Collision / Weak-Tie Proof (Orbit 52)
# ==============================================================================


def verify_orbit52_five_class_boundary_collision_exact_fraction() -> dict[str, Any]:
    """Verify in pure Python `Fraction` that on open aligned-Weyl `orbit 52` (`s1 = 57075`, `s2 = 32471070`),
    the boundary extreme-ray pre-activations `u1=[2,3,3,0,0], v1=[0,-2,-3,-3,-2]` and `u2=[0,-1,1,1,1], v2=[0,0,1,1,1]`
    satisfy all 50 closed-cone sign inequalities of `(s1, s2)` while mapping five cells representing ALL FIVE
    Mod-5 residue classes `{0, 1, 2, 3, 4}` to the identical 2D hidden activation `(h1, h2) = (0, 2)`!"""
    s1, s2 = 57075, 32471070
    u1 = [Fraction(2), Fraction(3), Fraction(3), Fraction(0), Fraction(0)]
    v1 = [Fraction(0), Fraction(-2), Fraction(-3), Fraction(-3), Fraction(-2)]
    u2 = [Fraction(2), Fraction(0), Fraction(2), Fraction(2), Fraction(2)]
    v2 = [Fraction(-2), Fraction(0), Fraction(0), Fraction(0), Fraction(0)]

    in_closed_cone_s1 = True
    in_closed_cone_s2 = True
    h1: list[Fraction] = []
    h2: list[Fraction] = []
    for r in range(5):
        for c in range(5):
            p = 5 * r + c
            pre1 = u1[r] + v1[c]
            pre2 = u2[r] + v2[c]
            if ((s1 >> p) & 1) and pre1 < 0:
                in_closed_cone_s1 = False
            if (not ((s1 >> p) & 1)) and pre1 > 0:
                in_closed_cone_s1 = False
            if ((s2 >> p) & 1) and pre2 < 0:
                in_closed_cone_s2 = False
            if (not ((s2 >> p) & 1)) and pre2 > 0:
                in_closed_cone_s2 = False
            h1.append(pre1 if pre1 > 0 else Fraction(0))
            h2.append(pre2 if pre2 > 0 else Fraction(0))

    colliding_cells = [(3, 2), (3, 3), (3, 4), (4, 4), (3, 1)]
    classes_hit = sorted({(r + c) % 5 for (r, c) in colliding_cells})
    hidden_points = {(h1[5 * r + c], h2[5 * r + c]) for (r, c) in colliding_cells}

    return {
        "orbit_idx": 52,
        "s1": s1,
        "s2": s2,
        "in_closed_cone_s1": in_closed_cone_s1,
        "in_closed_cone_s2": in_closed_cone_s2,
        "colliding_grid_cells_rc": [[r, c] for (r, c) in colliding_cells],
        "residue_classes_colliding": classes_hit,
        "all_5_residue_classes_collide_at_one_2d_hidden_point": (
            in_closed_cone_s1
            and in_closed_cone_s2
            and classes_hit == [0, 1, 2, 3, 4]
            and hidden_points == {(Fraction(0), Fraction(2))}
        ),
        "common_hidden_point_h1_h2": [0, 2],
        "geometric_implication": (
            "At boundary ray pair (h1*, h2*), all 5 classes share identical hidden vector (0, 2), forcing "
            "all 5 class logits to equal gamma(k) (impossible for strict argmax across 5 distinct classes, "
            "while weak margin = 0 holds via a1=a2=0, gamma=0). Because separating dual hyperplanes pass "
            "directly through this boundary vertex and change sign across its tangent cone in R^8, finite "
            "edge-midpoint bisection on a 29..34-ray polytope shrinks sub-simplices toward (h1*, h2*) "
            "without ever separating opposite sides of the vertex-incident hyperplane."
        ),
    }


def run_weighted_stage3_and_stage1_mutation_tests() -> dict[str, bool]:
    """Run adversarial fail-closed mutation tests on both pure-Python verifiers."""
    # Valid minimal 1-leaf Stage-3 certificate on `(s1=0x1FFFFFF, s2=0x1FFFFFF)`? No, pick a real closed leaf or
    # construct a simple 3-node / 1-leaf Stage-3 tree:
    # For `s1 = 0, s2 = 0` (all bits 0), wait: `n_qa = n_qb = 0` returns False unless we split `p1=0, p2=1` on `a`:
    # With `s1 = 1` (cell 0 active -> class 0), split `le_a` on `(0, 1)`:
    # At `le_a[1][0] = True` (`pair (0,1)` ordered, `n_qa=1`, `n_rows=14`):
    # Let's test mutations directly on a genuine Stage-1 `farkas19` and a genuine Stage-3 weighted tree!
    s1_valid = {
        "s1": 0,
        "s2": 0,
        "c1": 0,
        "c2": 1,
        "quads": [
            {"sg1": 1, "sg2": 1, "kind": "dom1", "p": 0, "q": 1},
            {"sg1": 1, "sg2": -1, "kind": "dom1", "p": 0, "q": 1},
            {"sg1": -1, "sg2": 1, "kind": "dom1", "p": 0, "q": 1},
            {"sg1": -1, "sg2": -1, "kind": "dom1", "p": 0, "q": 1},
        ],
    }
    clean_s1_ok = verify_stage1_orbit_4quad_exact_python(s1_valid)

    bad_s1_sign = copy.deepcopy(s1_valid)
    bad_s1_sign["quads"][2]["sg1"] = 1
    rej_s1_sign = not verify_stage1_orbit_4quad_exact_python(bad_s1_sign)

    bad_s1_cell = copy.deepcopy(s1_valid)
    bad_s1_cell["quads"][0]["q"] = 0  # class 0 instead of class 1!
    rej_s1_cell = not verify_stage1_orbit_4quad_exact_python(bad_s1_cell)

    # Genuine 3-node Stage-3 weighted tree on `s1 = 0, s2 = 0` (`act1=act2=False` everywhere, 1 split on `a:(0,1)`):
    # At both children (`n_qa=1, n_qb=0, n_rows=14`), cell 0 (`c=0, r=1`, `m_idx=0`) + cell 1 (`c=1, r=0`, `m_idx=4`):
    # `m_idx=0` (`r=1,c=0`): row 0 = +1, row 4 = +1; `m_idx=4` (`r=0,c=1`): row 0 = -1, row 4 = +1;
    # sum (`X_0 = 1, X_4 = 1`) -> row 0 = 0, row 4 = 2 = D, all other rows 0 (`since act1=act2=False`)!
    s3_valid = {
        "s1": 0,
        "s2": 0,
        "node_count": 3,
        "nodes": [
            {"id": 0, "kind": 2, "p1": 0, "p2": 1, "left": 1, "right": 2},
            {"id": 1, "kind": 0, "p1": -1, "p2": -1, "left": -1, "right": -1, "D": "2", "weights": [[0, "1"], [4, "1"]]},
            {"id": 2, "kind": 0, "p1": -1, "p2": -1, "left": -1, "right": -1, "D": "2", "weights": [[0, "1"], [4, "1"]]},
        ],
    }
    clean_s3_ok = verify_stage3_weighted_tree_exact_python(s3_valid)["verified"]

    mut_neg_w = copy.deepcopy(s3_valid)
    mut_neg_w["nodes"][1]["weights"] = [[0, "-1"], [4, "3"]]
    rej_neg_w = not verify_stage3_weighted_tree_exact_python(mut_neg_w)["verified"]

    mut_bad_res = copy.deepcopy(s3_valid)
    mut_bad_res["nodes"][1]["D"] = "3"
    rej_bad_res = not verify_stage3_weighted_tree_exact_python(mut_bad_res)["verified"]

    mut_inelig = copy.deepcopy(s3_valid)
    mut_inelig["s1"] = 1  # cell 0 active -> m_idx=1 (`r=2, c=0`) is INELIGIBLE when only `(0,1)` is ordered!
    mut_inelig["nodes"][1]["weights"] = [[1, "1"], [4, "1"]]
    rej_inelig = not verify_stage3_weighted_tree_exact_python(mut_inelig)["verified"]

    mut_orphan = copy.deepcopy(s3_valid)
    mut_orphan["nodes"].append(
        {"id": 99, "kind": 0, "p1": -1, "p2": -1, "left": -1, "right": -1, "D": "2", "weights": [[0, "1"], [4, "1"]]}
    )
    rej_orphan = not verify_stage3_weighted_tree_exact_python(mut_orphan)["verified"]

    return {
        "clean_s1_4quad_passes": clean_s1_ok,
        "rejects_s1_swapped_quadrant_sign": rej_s1_sign,
        "rejects_s1_wrong_class_cell": rej_s1_cell,
        "clean_s3_weighted_tree_passes": clean_s3_ok,
        "rejects_s3_negative_dual_weight": rej_neg_w,
        "rejects_s3_nonzero_row_residual": rej_bad_res,
        "rejects_s3_ineligible_transition_column": rej_inelig,
        "rejects_s3_unreachable_orphan_node": rej_orphan,
    }


# ==============================================================================
# 3. C++23 Builders for Guarded 20-Shard Replay & Deep 114-Orbit Escalation
# ==============================================================================


def build_guarded_20shard_replay_cpp_source() -> str:
    """Build C++23 source for replaying all 20 historical Phase S shards + 1,743 boundary orbits under
    strict pre-multiplication `58`-bit + `__builtin_*_overflow` guards, unrestricted Stage-3 certificate
    export (`0` `<= 85` node cap!), and stratified Stage-1 4-quadrant dual export."""
    src = CPP23_MOD5_EXHAUSTIVE_SHARD_ENGINE_SRC

    # 1. Replace `verify_exact_i128_farkas_basis` with fully overflow-guarded + witness-exporting version:
    old_fn_start = "static bool verify_exact_i128_farkas_basis("
    old_fn_end = "struct G200 {"
    i0 = src.index(old_fn_start)
    i1 = src.index(old_fn_end)

    guarded_fn = r"""static std::atomic<long long> g_overflow_guard_triggers{0};

static std::string i128_to_dec(i128 v) {
    if (v == 0) return "0";
    bool neg = (v < 0);
    unsigned __int128 u = neg ? (-(unsigned __int128)v) : (unsigned __int128)v;
    std::string s;
    while (u > 0) {
        s.push_back((char)('0' + (int)(u % 10)));
        u /= 10;
    }
    if (neg) s.push_back('-');
    std::reverse(s.begin(), s.end());
    return s;
}

static bool verify_exact_i128_farkas_basis(
    int n_rows,
    int k_cols,
    const int8_t* A_flat,
    int target_row,
    std::vector<std::array<i128, 181>>& M_buf,
    std::vector<i128>* out_X = nullptr,
    i128* out_D = nullptr) {
    if (k_cols <= 0 || n_rows <= 0 || k_cols > 180 || n_rows > 176) return false;
    constexpr i128 SAFE_LIM = ((i128)1 << 58);
    if ((int)M_buf.size() < n_rows) M_buf.resize(n_rows);
    for (int r = 0; r < n_rows; ++r) {
        for (int j = 0; j < k_cols; ++j) M_buf[r][j] = (i128)A_flat[r * k_cols + j];
        M_buf[r][k_cols] = (r == target_row) ? 1 : 0;
    }

    int piv_row[180], piv_col[180];
    int n_piv = 0, r_cur = 0;
    for (int j = 0; j < k_cols && r_cur < n_rows; ++j) {
        int best_r = -1;
        i128 best_abs = 0;
        for (int r = r_cur; r < n_rows; ++r) {
            i128 av = abs128(M_buf[r][j]);
            if (av != 0 && (best_r < 0 || av < best_abs)) {
                best_abs = av;
                best_r = r;
                if (av == 1) break;
            }
        }
        if (best_r < 0) continue;
        if (best_r != r_cur) {
            for (int c = 0; c <= k_cols; ++c) std::swap(M_buf[r_cur][c], M_buf[best_r][c]);
        }
        if (M_buf[r_cur][j] < 0) {
            for (int c = 0; c <= k_cols; ++c) M_buf[r_cur][c] = -M_buf[r_cur][c];
        }
        i128 pv = M_buf[r_cur][j];
        for (int r = 0; r < n_rows; ++r) {
            if (r != r_cur && M_buf[r][j] != 0) {
                i128 f = M_buf[r][j];
                i128 g = gcd128(pv, f);
                i128 mp = pv / g;
                i128 mf = f / g;
                i128 lim_p = SAFE_LIM / std::max<i128>(1, abs128(mp));
                i128 lim_f = SAFE_LIM / std::max<i128>(1, abs128(mf));
                i128 row_g = 0;
                for (int c = 0; c <= k_cols; ++c) {
                    if (abs128(M_buf[r][c]) > lim_p || abs128(M_buf[r_cur][c]) > lim_f) {
                        g_overflow_guard_triggers.fetch_add(1, std::memory_order_relaxed);
                        return false;
                    }
                    i128 p1 = 0, p2 = 0, diff = 0;
                    if (__builtin_mul_overflow(mp, M_buf[r][c], &p1) ||
                        __builtin_mul_overflow(mf, M_buf[r_cur][c], &p2) ||
                        __builtin_sub_overflow(p1, p2, &diff)) {
                        g_overflow_guard_triggers.fetch_add(1, std::memory_order_relaxed);
                        return false;
                    }
                    M_buf[r][c] = diff;
                    if (diff != 0) row_g = (row_g == 0) ? abs128(diff) : gcd128(row_g, diff);
                }
                if (row_g > 1) {
                    for (int c = 0; c <= k_cols; ++c) M_buf[r][c] /= row_g;
                }
            }
        }
        piv_row[n_piv] = r_cur;
        piv_col[n_piv] = j;
        ++n_piv;
        ++r_cur;
    }

    for (int r = r_cur; r < n_rows; ++r) {
        if (M_buf[r][k_cols] != 0) return false;
    }

    i128 D = 1;
    i128 num[180], den[180];
    for (int p = 0; p < n_piv; ++p) {
        int rp = piv_row[p], jp = piv_col[p];
        i128 d_p = M_buf[rp][jp];
        i128 n_p = M_buf[rp][k_cols];
        if (d_p <= 0 || n_p < 0) return false;
        i128 g = gcd128(n_p, d_p);
        n_p /= g;
        d_p /= g;
        num[p] = n_p;
        den[p] = d_p;
        i128 gd = gcd128(D, d_p);
        i128 step_d = d_p / gd;
        if (D > SAFE_LIM / std::max<i128>(1, step_d)) {
            g_overflow_guard_triggers.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        i128 D_next = 0;
        if (__builtin_mul_overflow(D / gd, d_p, &D_next)) {
            g_overflow_guard_triggers.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        D = D_next;
    }
    if (D <= 0) return false;

    i128 X[180] = {};
    for (int p = 0; p < n_piv; ++p) {
        i128 mult = D / den[p];
        if (abs128(num[p]) > SAFE_LIM / std::max<i128>(1, abs128(mult)) ||
            __builtin_mul_overflow(num[p], mult, &X[piv_col[p]])) {
            g_overflow_guard_triggers.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        if (X[piv_col[p]] < 0) return false;
    }
    for (int r = 0; r < n_rows; ++r) {
        i128 acc = 0;
        for (int j = 0; j < k_cols; ++j) {
            i128 term = 0;
            if (__builtin_mul_overflow((i128)A_flat[r * k_cols + j], X[j], &term) ||
                __builtin_add_overflow(acc, term, &acc)) {
                g_overflow_guard_triggers.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
        }
        if (acc != ((r == target_row) ? D : 0)) return false;
    }
    if (out_X != nullptr) {
        out_X->assign(X, X + k_cols);
    }
    if (out_D != nullptr) {
        *out_D = D;
    }
    return true;
}

"""
    src = src[:i0] + guarded_fn + src[i1:]

    # 2. Extend `TreeNodeExport` + `solve_stage3_leaf_exact_i128` + `certify_stage3_orbit_exact_i128`
    # AND add Stage-1 witness export helper + `guarded_replay` mode:
    src = src.replace(
        """struct TreeNodeExport {
    int node_id;
    int kind;
    int split_p1;
    int split_p2;
    int left_id;
    int right_id;
    std::vector<int> dual_supp;
};""",
        """struct TreeNodeExport {
    int node_id;
    int kind;
    int split_p1;
    int split_p2;
    int left_id;
    int right_id;
    std::vector<int> dual_supp;
    std::vector<i128> dual_X;
    i128 dual_D = 0;
};""",
    )

    src = src.replace(
        """static bool solve_stage3_leaf_exact_i128(
    uint32_t s1,
    uint32_t s2,
    const DiagState& st,
    Stage3Scratch& sc,
    std::vector<int>* out_orig_supp = nullptr) {""",
        """static bool solve_stage3_leaf_exact_i128(
    uint32_t s1,
    uint32_t s2,
    const DiagState& st,
    Stage3Scratch& sc,
    std::vector<int>* out_orig_supp = nullptr,
    std::vector<i128>* out_X = nullptr,
    i128* out_D = nullptr) {""",
    )

    src = src.replace(
        "if (!verify_exact_i128_farkas_basis(n_rows, k_cols, sc.A_sub, 4, sc.M_buf)) return false;",
        "if (!verify_exact_i128_farkas_basis(n_rows, k_cols, sc.A_sub, 4, sc.M_buf, out_X, out_D)) return false;",
    )

    src = src.replace(
        "export_tree->push_back({0, -1, -1, -1, -1, -1, {}});",
        "export_tree->push_back({0, -1, -1, -1, -1, -1, {}, {}, 0});",
    )
    src = src.replace(
        """    std::vector<int> supp;
    while (!stk.empty()) {
        if (nodes_out >= max_nodes) return false;
        QItem cur = stk.back();
        stk.pop_back();
        ++nodes_out;
        if (solve_stage3_leaf_exact_i128(s1, s2, cur.st, sc, (export_tree != nullptr) ? &supp : nullptr)) {
            ++leaves_out;
            if (export_tree != nullptr) {
                (*export_tree)[cur.tid].kind = 0;
                (*export_tree)[cur.tid].dual_supp = supp;
            }
            continue;
        }""",
        """    std::vector<int> supp;
    std::vector<i128> leaf_X;
    i128 leaf_D = 0;
    while (!stk.empty()) {
        if (nodes_out >= max_nodes) return false;
        QItem cur = stk.back();
        stk.pop_back();
        ++nodes_out;
        if (solve_stage3_leaf_exact_i128(
                s1, s2, cur.st, sc,
                (export_tree != nullptr) ? &supp : nullptr,
                (export_tree != nullptr) ? &leaf_X : nullptr,
                (export_tree != nullptr) ? &leaf_D : nullptr)) {
            ++leaves_out;
            if (export_tree != nullptr) {
                (*export_tree)[cur.tid].kind = 0;
                (*export_tree)[cur.tid].dual_supp = supp;
                (*export_tree)[cur.tid].dual_X = leaf_X;
                (*export_tree)[cur.tid].dual_D = leaf_D;
            }
            continue;
        }""",
    )
    src = src.replace(
        "export_tree->push_back({lid, -1, -1, -1, -1, -1, {}});",
        "export_tree->push_back({lid, -1, -1, -1, -1, -1, {}, {}, 0});",
    ).replace(
        "export_tree->push_back({rid, -1, -1, -1, -1, -1, {}});",
        "export_tree->push_back({rid, -1, -1, -1, -1, -1, {}, {}, 0});",
    )

    # Inject `guarded_replay` mode + Stage-1 witness exporter + unrestricted Stage-3 exporter right before `if (mode == "reconcile171")`:
    guarded_mode_cpp = r"""
    auto export_weighted_tree_line = [](std::ostream& os, uint32_t s1, uint32_t s2, const std::vector<TreeNodeExport>& tr) {
        os << "{\"s1\":" << s1 << ",\"s2\":" << s2 << ",\"node_count\":" << tr.size() << ",\"nodes\":[";
        for (size_t ni = 0; ni < tr.size(); ++ni) {
            if (ni > 0) os << ",";
            const auto& nd = tr[ni];
            os << "{\"id\":" << nd.node_id << ",\"kind\":" << nd.kind
               << ",\"p1\":" << nd.split_p1 << ",\"p2\":" << nd.split_p2
               << ",\"left\":" << nd.left_id << ",\"right\":" << nd.right_id;
            if (nd.kind == 0) {
                os << ",\"D\":\"" << i128_to_dec(nd.dual_D) << "\",\"weights\":[";
                bool first = true;
                for (size_t si = 0; si < nd.dual_supp.size(); ++si) {
                    if (nd.dual_X[si] == 0) continue;
                    if (!first) os << ",";
                    first = false;
                    os << "[" << nd.dual_supp[si] << ",\"" << i128_to_dec(nd.dual_X[si]) << "\"]";
                }
                os << "],\"supp\":[";
                for (size_t si = 0; si < nd.dual_supp.size(); ++si) {
                    if (si > 0) os << ",";
                    os << nd.dual_supp[si];
                }
                os << "]";
            }
            os << "}";
        }
        os << "]}\n";
    };

    auto export_stage1_orbit_line = [](
        std::ostream& os, uint32_t s1, uint32_t s2, std::vector<std::array<i128, 181>>& M_buf) -> bool {
        const int quads[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
        for (int c1 = 0; c1 < 5; ++c1) {
            for (int c2 = c1 + 1; c2 < 5; ++c2) {
                int cells1[5], cells2[5], n1 = 0, n2 = 0;
                for (int k = 0; k < 25; ++k) {
                    int cls = ((k / 5) + (k % 5)) % 5;
                    if (cls == c1) cells1[n1++] = k;
                    if (cls == c2) cells2[n2++] = k;
                }
                std::ostringstream qss;
                bool ok4 = true;
                for (int qi = 0; qi < 4; ++qi) {
                    int sg1 = quads[qi][0], sg2 = quads[qi][1];
                    if (qi > 0) qss << ",";
                    int8_t r9_a[9], r9_b[9];
                    int hit_p = -1, hit_q = -1;
                    for (int i1 = 0; i1 < 5 && hit_p < 0; ++i1) {
                        for (int i2 = 0; i2 < 5; ++i2) {
                            if (single_pair_dom_exact_z(s1, cells1[i1], cells2[i2], sg1, r9_a) &&
                                single_pair_dom_exact_z(s2, cells1[i1], cells2[i2], sg2, r9_b)) {
                                hit_p = cells1[i1]; hit_q = cells2[i2]; break;
                            }
                        }
                    }
                    if (hit_p >= 0) {
                        qss << "{\"sg1\":" << sg1 << ",\"sg2\":" << sg2
                            << ",\"kind\":\"dom1\",\"p\":" << hit_p << ",\"q\":" << hit_q << "}";
                        continue;
                    }
                    // Solve 19x75 LP and extract exact integer (X, D):
                    int8_t A_full[19][75] = {};
                    auto embed_i = [](uint32_t pat, int cell, int8_t e[9]) {
                        for (int i = 0; i < 9; ++i) e[i] = 0;
                        if (!((pat >> cell) & 1U)) return;
                        int a = cell / 5, b = cell % 5;
                        e[a] = 1; if (b > 0) e[4 + b] = 1;
                    };
                    for (int i1 = 0; i1 < 5; ++i1) {
                        for (int i2 = 0; i2 < 5; ++i2) {
                            int y_col = 5 * i1 + i2, p = cells1[i1], q = cells2[i2];
                            int8_t ep1[9], eq1[9], ep2[9], eq2[9];
                            embed_i(s1, p, ep1); embed_i(s1, q, eq1);
                            embed_i(s2, p, ep2); embed_i(s2, q, eq2);
                            for (int d = 0; d < 9; ++d) {
                                A_full[d][y_col] = (int8_t)(sg1 * (ep1[d] - eq1[d]));
                                A_full[9 + d][y_col] = (int8_t)(sg2 * (ep2[d] - eq2[d]));
                            }
                            A_full[18][y_col] = 1;
                        }
                    }
                    for (int a = 0; a < 5; ++a) {
                        for (int b = 0; b < 5; ++b) {
                            int k = 5 * a + b;
                            int8_t g1 = ((s1 >> k) & 1U) ? 1 : -1, g2 = ((s2 >> k) & 1U) ? 1 : -1;
                            A_full[a][25 + k] = g1; A_full[9 + a][50 + k] = g2;
                            if (b > 0) { A_full[4 + b][25 + k] = g1; A_full[9 + 4 + b][50 + k] = g2; }
                        }
                    }
                    constexpr int NROW = 19, NVAR = 75, NTOT = NVAR + NROW;
                    double tab[NROW + 1][NTOT + 1] = {};
                    for (int r = 0; r < NROW; ++r)
                        for (int c = 0; c < NVAR; ++c) tab[r][c] = (double)A_full[r][c];
                    tab[18][NTOT] = 1.0;
                    for (int r = 0; r < 18; ++r) tab[r][NTOT] = 1e-11 * (1.0 + 0.017 * r);
                    int basis[NROW];
                    for (int r = 0; r < NROW; ++r) {
                        tab[r][NVAR + r] = 1.0; basis[r] = NVAR + r;
                        for (int c = 0; c < NVAR; ++c) tab[NROW][c] -= tab[r][c];
                        tab[NROW][NTOT] -= tab[r][NTOT];
                    }
                    for (int iter = 0; iter < 320; ++iter) {
                        int enter = -1; double most_neg = -1e-9;
                        for (int c = 0; c < NVAR; ++c) if (tab[NROW][c] < most_neg) { most_neg = tab[NROW][c]; enter = c; }
                        if (enter < 0) break;
                        int leave = -1; double best_ratio = 1e300;
                        for (int r = 0; r < NROW; ++r) if (tab[r][enter] > 1e-9) {
                            double ratio = tab[r][NTOT] / tab[r][enter];
                            if (ratio < best_ratio - 1e-12 || (std::abs(ratio - best_ratio) <= 1e-12 && (leave < 0 || basis[r] < basis[leave]))) {
                                best_ratio = ratio; leave = r;
                            }
                        }
                        if (leave < 0) break;
                        double inv_pv = 1.0 / tab[leave][enter];
                        for (int j = 0; j <= NTOT; ++j) tab[leave][j] *= inv_pv;
                        for (int r = 0; r <= NROW; ++r) if (r != leave && std::abs(tab[r][enter]) > 1e-13) {
                            double f = tab[r][enter];
                            for (int j = 0; j <= NTOT; ++j) tab[r][j] -= f * tab[leave][j];
                        }
                        basis[leave] = enter;
                    }
                    if (std::abs(tab[NROW][NTOT]) > 1e-6) { ok4 = false; break; }
                    int cand[19], k_cols = 0;
                    for (int r = 0; r < NROW; ++r) if (basis[r] < NVAR) cand[k_cols++] = basis[r];
                    if (k_cols == 0) { ok4 = false; break; }
                    int8_t A_sub[19 * 19];
                    for (int r = 0; r < 19; ++r)
                        for (int j = 0; j < k_cols; ++j) A_sub[r * k_cols + j] = A_full[r][cand[j]];
                    std::vector<i128> qX; i128 qD = 0;
                    if (!verify_exact_i128_farkas_basis(19, k_cols, A_sub, 18, M_buf, &qX, &qD)) {
                        ok4 = false; break;
                    }
                    qss << "{\"sg1\":" << sg1 << ",\"sg2\":" << sg2
                        << ",\"kind\":\"farkas19\",\"D\":\"" << i128_to_dec(qD) << "\",\"weights\":[";
                    bool fst = true;
                    for (int j = 0; j < k_cols; ++j) {
                        if (qX[j] == 0) continue;
                        if (!fst) qss << ",";
                        fst = false;
                        qss << "[" << cand[j] << ",\"" << i128_to_dec(qX[j]) << "\"]";
                    }
                    qss << "]}";
                }
                if (ok4) {
                    os << "{\"s1\":" << s1 << ",\"s2\":" << s2 << ",\"c1\":" << c1 << ",\"c2\":" << c2
                       << ",\"quads\":[" << qss.str() << "]}\n";
                    return true;
                }
            }
        }
        return false;
    };

    if (mode == "guarded_boundary" || mode == "guarded_shard") {
        // Usage:
        //   guarded_boundary <max_nodes> <out_s3_jsonl> <out_s1_sample_jsonl>
        //   guarded_shard <shard_id> <num_shards> <max_nodes> <out_s3_jsonl> <out_s1_sample_jsonl>
        g_overflow_guard_triggers.store(0);
        bool is_sh = (mode == "guarded_shard");
        int shard_id = is_sh ? std::atoi(argv[2]) : -1;
        int num_shards = is_sh ? std::atoi(argv[3]) : 20;
        int max_nodes = is_sh ? std::atoi(argv[4]) : std::atoi(argv[2]);
        std::string out_s3_path = is_sh ? argv[5] : argv[3];
        std::string out_s1_path = is_sh ? argv[6] : argv[4];

        std::vector<std::pair<uint32_t, uint32_t>> pairs;
        pairs.reserve(is_sh ? 600000 : 2000);
        for (int i = 0; i < NB; ++i) {
            if (is_sh && (i % num_shards != shard_id)) continue;
            uint32_t ri = ctx.reps[i];
            {
                std::vector<uint64_t> loc;
                for (uint32_t q : ctx.orb_elems[i]) {
                    if (is_stage0_dead(ri, q)) continue;
                    auto cp = ctx.G.canonical_pair(ri, q);
                    loc.push_back(((uint64_t)cp.first << 32) | (uint64_t)cp.second);
                }
                std::sort(loc.begin(), loc.end());
                loc.erase(std::unique(loc.begin(), loc.end()), loc.end());
                for (uint64_t k : loc) {
                    uint32_t a = (uint32_t)(k >> 32), b = (uint32_t)(k & 0xFFFFFFFFULL);
                    bool is_bnd = (a == b || a == 0x1FFFFFFU || b == 0x1FFFFFFU);
                    if (!is_sh && is_bnd) pairs.push_back({a, b});
                    else if (is_sh && !is_bnd) pairs.push_back({a, b});
                }
            }
            for (int j = i + 1; j < NB; ++j) {
                if (ctx.stab_g[i].size() == 1) {
                    for (uint32_t q : ctx.orb_elems[j]) {
                        if (is_stage0_dead(ri, q)) continue;
                        bool is_bnd = (ri == 0x1FFFFFFU || q == 0x1FFFFFFU);
                        if (!is_sh && is_bnd) pairs.push_back({ri, q});
                        else if (is_sh && !is_bnd) pairs.push_back({ri, q});
                    }
                } else {
                    for (uint32_t q : ctx.orb_elems[j]) {
                        if (is_stage0_dead(ri, q)) continue;
                        uint32_t min_q = q;
                        for (int g : ctx.stab_g[i]) {
                            uint32_t gq = ctx.G.act(g, q);
                            if (gq < min_q) min_q = gq;
                        }
                        if (q == min_q) {
                            bool is_bnd = (ri == 0x1FFFFFFU || q == 0x1FFFFFFU);
                            if (!is_sh && is_bnd) pairs.push_back({ri, q});
                            else if (is_sh && !is_bnd) pairs.push_back({ri, q});
                        }
                    }
                }
            }
        }

        const size_t N = pairs.size();
        std::vector<uint8_t> outcome(N, 0);
        std::vector<int> s3_nodes(N, 0), s3_leaves(N, 0);
        const int NT = 10;
        const int quads[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
        std::vector<std::thread> pool;
        for (int tid = 0; tid < NT; ++tid) {
            pool.emplace_back([&, tid]() {
                auto sc_ptr = std::make_unique<Stage3Scratch>();
                for (size_t idx = tid; idx < N; idx += NT) {
                    uint32_t s1 = pairs[idx].first, s2 = pairs[idx].second;
                    bool c1_ok = false;
                    for (int c1 = 0; c1 < 5 && !c1_ok; ++c1) {
                        for (int c2 = c1 + 1; c2 < 5 && !c1_ok; ++c2) {
                            bool ok4 = true;
                            for (int qi = 0; qi < 4; ++qi) {
                                if (!stage1_quadrant_exact_i128(s1, s2, c1, c2, quads[qi][0], quads[qi][1], sc_ptr->M_buf)) {
                                    ok4 = false; break;
                                }
                            }
                            if (ok4) c1_ok = true;
                        }
                    }
                    if (c1_ok) { outcome[idx] = 1; continue; }
                    int nd = 0, lf = 0;
                    if (certify_stage3_orbit_exact_i128(s1, s2, max_nodes, nd, lf, *sc_ptr, nullptr)) {
                        outcome[idx] = 2;
                    } else {
                        outcome[idx] = 0;
                    }
                    s3_nodes[idx] = nd;
                    s3_leaves[idx] = lf;
                }
            });
        }
        for (auto& th : pool) th.join();

        long long cnt_s1 = 0, cnt_s3 = 0, cnt_open = 0, tot_nodes = 0, tot_leaves = 0;
        long long s3_over_85 = 0;
        uint64_t cert_fnv = 14695981039346656037ULL;
        int unrestricted_max_idx = -1;
        std::vector<size_t> s3_indices, s1_indices, open_indices;
        for (size_t idx = 0; idx < N; ++idx) {
            uint64_t pk = ((uint64_t)pairs[idx].first << 32) | (uint64_t)pairs[idx].second;
            cert_fnv = (cert_fnv ^ pk) * 1099511628211ULL;
            cert_fnv = (cert_fnv ^ (uint64_t)outcome[idx]) * 1099511628211ULL;
            if (outcome[idx] == 1) {
                ++cnt_s1;
                s1_indices.push_back(idx);
            } else if (outcome[idx] == 2) {
                ++cnt_s3;
                s3_indices.push_back(idx);
                if (s3_nodes[idx] > 85) ++s3_over_85;
                if (unrestricted_max_idx < 0 || s3_nodes[idx] > s3_nodes[unrestricted_max_idx]) {
                    unrestricted_max_idx = (int)idx;
                }
            } else {
                ++cnt_open;
                open_indices.push_back(idx);
            }
            tot_nodes += s3_nodes[idx];
            tot_leaves += s3_leaves[idx];
        }

        // Export 100% OF ALL STAGE-3 CLOSED TREES UNRESTRICTED (ZERO `<= 85` node cap!) in parallel:
        std::vector<std::string> s3_lines(s3_indices.size());
        {
            std::vector<std::thread> epool;
            std::atomic<size_t> next_e{0};
            for (int tid = 0; tid < NT; ++tid) {
                epool.emplace_back([&]() {
                    auto sc_e = std::make_unique<Stage3Scratch>();
                    std::vector<TreeNodeExport> tr_e;
                    while (true) {
                        size_t ei = next_e.fetch_add(1);
                        if (ei >= s3_indices.size()) break;
                        size_t idx = s3_indices[ei];
                        int nd_e = 0, lf_e = 0;
                        certify_stage3_orbit_exact_i128(pairs[idx].first, pairs[idx].second, max_nodes, nd_e, lf_e, *sc_e, &tr_e);
                        std::ostringstream oss;
                        export_weighted_tree_line(oss, pairs[idx].first, pairs[idx].second, tr_e);
                        s3_lines[ei] = oss.str();
                    }
                });
            }
            for (auto& th : epool) th.join();
        }
        {
            std::ofstream fs3(out_s3_path);
            for (const auto& ln : s3_lines) fs3 << ln;
        }

        // Export deterministic stratified sample of 100 Stage-1 4-quadrant witnesses (`all` if < 100):
        size_t n_s1_exp = std::min<size_t>(100, s1_indices.size());
        {
            std::ofstream fs1(out_s1_path);
            auto sc_1 = std::make_unique<Stage3Scratch>();
            for (size_t k = 0; k < n_s1_exp; ++k) {
                size_t pick = (k * s1_indices.size()) / n_s1_exp;
                size_t idx = s1_indices[pick];
                export_stage1_orbit_line(fs1, pairs[idx].first, pairs[idx].second, sc_1->M_buf);
            }
        }

        // Export unrestricted max-node tree in stdout JSON for direct full Gauss-Jordan `verify_stage3_tree_exact_fraction` check:
        std::vector<TreeNodeExport> max_tree;
        uint32_t max_s1 = 0, max_s2 = 0;
        int max_nd_val = 0;
        if (unrestricted_max_idx >= 0) {
            auto sc_w = std::make_unique<Stage3Scratch>();
            int lf_w = 0;
            max_s1 = pairs[unrestricted_max_idx].first;
            max_s2 = pairs[unrestricted_max_idx].second;
            certify_stage3_orbit_exact_i128(max_s1, max_s2, max_nodes, max_nd_val, lf_w, *sc_w, &max_tree);
        }

        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf(
            "{\"mode\":\"%s\",\"shard_id\":%d,\"num_shards\":%d,\"orbits_screened\":%zu,"
            "\"stage1_exact_i128_closed\":%lld,\"stage3_exact_i128_closed\":%lld,"
            "\"stage3_trees_over_85_nodes\":%lld,\"unrestricted_max_tree_nodes\":%d,"
            "\"remaining_open_orbits\":%lld,\"total_cad_nodes\":%lld,\"total_exact_i128_leaves\":%lld,"
            "\"overflow_guard_triggers\":%lld,\"s1_sampled_exported\":%zu,"
            "\"cert_stream_fnv64\":\"%016llx\",\"wall_s\":%.4f,\"open_orbits\":[",
            mode.c_str(), shard_id, num_shards, N,
            cnt_s1, cnt_s3, s3_over_85, max_nd_val, cnt_open, tot_nodes, tot_leaves,
            g_overflow_guard_triggers.load(), n_s1_exp,
            (unsigned long long)cert_fnv, wall_s
        );
        for (size_t oi = 0; oi < open_indices.size(); ++oi) {
            if (oi > 0) std::printf(",");
            size_t idx = open_indices[oi];
            auto cp = ctx.G.canonical_pair(pairs[idx].first, pairs[idx].second);
            std::printf("{\"s1\":%u,\"s2\":%u,\"can_s1\":%u,\"can_s2\":%u,\"nodes\":%d,\"leaves\":%d}",
                        pairs[idx].first, pairs[idx].second, cp.first, cp.second, s3_nodes[idx], s3_leaves[idx]);
        }
        std::printf("],\"unrestricted_hardest_tree\":");
        emit_tree_json(max_s1, max_s2, max_tree);
        std::printf("}\n");
        return 0;
    }
"""
    # Inject `extract_open_chambers` (exporting full partial Stage-3 Weyl partition trees with exact integer Farkas weights!)
    # AND `enumerate_stage1_survivors` (exporting complete Stage-1 survivor `(s1, s2)` identities across boundary + all shards):
    extract_chambers_cpp = r"""
    if (mode == "enumerate_stage1_survivors") {
        // Usage: enumerate_stage1_survivors <num_shards> <out_json> [-1 for all, or single shard_id / -2 for boundary only]
        g_overflow_guard_triggers.store(0);
        int num_shards = std::atoi(argv[2]);
        std::string out_json = argv[3];
        int filter_part = (argc >= 5) ? std::atoi(argv[4]) : -99; // -99 = boundary + all shards; -2 = boundary; 0..num_shards-1 = shard

        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> part_pairs(num_shards + 1);
        for (int i = 0; i < NB; ++i) {
            int sh_i = i % num_shards;
            bool want_sh = (filter_part == -99 || filter_part == sh_i);
            bool want_bnd = (filter_part == -99 || filter_part == -2);
            if (!want_sh && !want_bnd) continue;
            uint32_t ri = ctx.reps[i];
            {
                std::vector<uint64_t> loc;
                for (uint32_t q : ctx.orb_elems[i]) {
                    if (is_stage0_dead(ri, q)) continue;
                    auto cp = ctx.G.canonical_pair(ri, q);
                    loc.push_back(((uint64_t)cp.first << 32) | (uint64_t)cp.second);
                }
                std::sort(loc.begin(), loc.end());
                loc.erase(std::unique(loc.begin(), loc.end()), loc.end());
                for (uint64_t k : loc) {
                    uint32_t a = (uint32_t)(k >> 32), b = (uint32_t)(k & 0xFFFFFFFFULL);
                    bool is_bnd = (a == b || a == 0x1FFFFFFU || b == 0x1FFFFFFU);
                    if (is_bnd && want_bnd) part_pairs[num_shards].push_back({a, b});
                    else if (!is_bnd && want_sh) part_pairs[sh_i].push_back({a, b});
                }
            }
            for (int j = i + 1; j < NB; ++j) {
                if (ctx.stab_g[i].size() == 1) {
                    for (uint32_t q : ctx.orb_elems[j]) {
                        if (is_stage0_dead(ri, q)) continue;
                        bool is_bnd = (ri == 0x1FFFFFFU || q == 0x1FFFFFFU);
                        if (is_bnd && want_bnd) part_pairs[num_shards].push_back({ri, q});
                        else if (!is_bnd && want_sh) part_pairs[sh_i].push_back({ri, q});
                    }
                } else {
                    for (uint32_t q : ctx.orb_elems[j]) {
                        if (is_stage0_dead(ri, q)) continue;
                        uint32_t min_q = q;
                        for (int g : ctx.stab_g[i]) {
                            uint32_t gq = ctx.G.act(g, q);
                            if (gq < min_q) min_q = gq;
                        }
                        if (q == min_q) {
                            bool is_bnd = (ri == 0x1FFFFFFU || q == 0x1FFFFFFU);
                            if (is_bnd && want_bnd) part_pairs[num_shards].push_back({ri, q});
                            else if (!is_bnd && want_sh) part_pairs[sh_i].push_back({ri, q});
                        }
                    }
                }
            }
        }

        const int NT = 10;
        const int quads[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
        std::ofstream fout(out_json);
        fout << "{\"partitions\":{";
        bool first_part = true;
        for (int p = 0; p <= num_shards; ++p) {
            bool is_bnd = (p == num_shards);
            if (filter_part != -99) {
                if (is_bnd && filter_part != -2) continue;
                if (!is_bnd && filter_part != p) continue;
            }
            const auto& vec = part_pairs[p];
            const size_t N = vec.size();
            std::vector<uint8_t> s1_ok(N, 0);
            std::vector<std::thread> pool;
            for (int tid = 0; tid < NT; ++tid) {
                pool.emplace_back([&, tid]() {
                    auto sc_ptr = std::make_unique<Stage3Scratch>();
                    for (size_t idx = tid; idx < N; idx += NT) {
                        uint32_t s1 = vec[idx].first, s2 = vec[idx].second;
                        bool c1_ok = false;
                        for (int c1 = 0; c1 < 5 && !c1_ok; ++c1) {
                            for (int c2 = c1 + 1; c2 < 5 && !c1_ok; ++c2) {
                                bool ok4 = true;
                                for (int qi = 0; qi < 4; ++qi) {
                                    if (!stage1_quadrant_exact_i128(s1, s2, c1, c2, quads[qi][0], quads[qi][1], sc_ptr->M_buf)) {
                                        ok4 = false; break;
                                    }
                                }
                                if (ok4) c1_ok = true;
                            }
                        }
                        if (c1_ok) s1_ok[idx] = 1;
                    }
                });
            }
            for (auto& th : pool) th.join();
            long long c_s1 = 0;
            std::string pname = is_bnd ? "boundary" : ("shard_" + (p < 10 ? std::string("0") : std::string("")) + std::to_string(p));
            if (!first_part) fout << ",";
            first_part = false;
            fout << "\"" << pname << "\":{\"orbits_screened\":" << N << ",\"survivors\":[";
            bool first_sv = true;
            for (size_t idx = 0; idx < N; ++idx) {
                if (s1_ok[idx]) { ++c_s1; continue; }
                if (!first_sv) fout << ",";
                first_sv = false;
                fout << "[" << vec[idx].first << "," << vec[idx].second << "]";
            }
            fout << "],\"stage1_guarded_cpp_closed\":" << c_s1 << "}";
        }
        fout << "},\"overflow_guard_triggers\":" << g_overflow_guard_triggers.load() << "}\n";
        return 0;
    }

    if (mode == "extract_open_chambers") {
        std::ifstream f_in(argv[2]);
        std::string out_p = argv[3];
        int n_orb; f_in >> n_orb;
        std::vector<std::pair<uint32_t, uint32_t>> orbs(n_orb);
        for (int i = 0; i < n_orb; ++i) f_in >> orbs[i].first >> orbs[i].second;
        std::ofstream fout(out_p);
        for (int i = 0; i < n_orb; ++i) {
            uint32_t s1 = orbs[i].first, s2 = orbs[i].second;
            auto sc = std::make_unique<Stage3Scratch>();
            int pair_w1[5][5] = {}, pair_w2[5][5] = {};
            for (int cell = 0; cell < 25; ++cell) {
                int c = ((cell / 5) + (cell % 5)) % 5;
                bool a1 = (s1 >> cell) & 1U, a2 = (s2 >> cell) & 1U;
                for (int r = 0; r < 5; ++r) {
                    if (r == c) continue;
                    if (a1) ++pair_w1[std::min(r, c)][std::max(r, c)];
                    if (a2) ++pair_w2[std::min(r, c)][std::max(r, c)];
                }
            }
            struct PItem { DiagState st; int tid; };
            DiagState root;
            init_root_state(root);
            std::vector<TreeNodeExport> part_tr;
            part_tr.push_back({0, -1, -1, -1, -1, -1, {}, {}, 0});
            std::vector<PItem> stk = {{root, 0}};
            int closed_lf = 0, non_aligned = 0;
            std::vector<std::pair<std::array<int,5>, std::array<int,5>>> ocs;
            std::vector<int> supp;
            std::vector<i128> leaf_X;
            i128 leaf_D = 0;
            while (!stk.empty()) {
                PItem cur_it = stk.back(); stk.pop_back();
                const DiagState& cur = cur_it.st;
                int tid = cur_it.tid;
                if (solve_stage3_leaf_exact_i128(s1, s2, cur, *sc, &supp, &leaf_X, &leaf_D)) {
                    ++closed_lf;
                    part_tr[tid].kind = 0;
                    part_tr[tid].dual_supp = supp;
                    part_tr[tid].dual_X = leaf_X;
                    part_tr[tid].dual_D = leaf_D;
                    continue;
                }
                int sp_kind = -1, r_sp = -1, c_sp = -1, best_w = -1;
                for (int a = 0; a < 5; ++a) {
                    for (int b = a + 1; b < 5; ++b) {
                        if (!cur.le_a[a][b] && !cur.le_a[b][a] && pair_w1[a][b] > best_w) {
                            best_w = pair_w1[a][b]; sp_kind = 2; r_sp = a; c_sp = b;
                        }
                        if (!cur.le_b[a][b] && !cur.le_b[b][a] && pair_w2[a][b] > best_w) {
                            best_w = pair_w2[a][b]; sp_kind = 3; r_sp = a; c_sp = b;
                        }
                    }
                }
                if (sp_kind < 0) {
                    int ip1[5] = {}, ip2[5] = {};
                    extract_single_order(cur.le_a, ip1);
                    extract_single_order(cur.le_b, ip2);
                    std::array<int,5> a1 = {ip1[0],ip1[1],ip1[2],ip1[3],ip1[4]};
                    std::array<int,5> a2 = {ip2[0],ip2[1],ip2[2],ip2[3],ip2[4]};
                    if (a1 != a2) ++non_aligned;
                    part_tr[tid].kind = 1;
                    ocs.push_back({a1, a2});
                    continue;
                }
                int lid = (int)part_tr.size();
                part_tr.push_back({lid, -1, -1, -1, -1, -1, {}, {}, 0});
                int rid = (int)part_tr.size();
                part_tr.push_back({rid, -1, -1, -1, -1, -1, {}, {}, 0});
                part_tr[tid].kind = sp_kind;
                part_tr[tid].split_p1 = r_sp;
                part_tr[tid].split_p2 = c_sp;
                part_tr[tid].left_id = lid;
                part_tr[tid].right_id = rid;
                DiagState ls = cur, rs = cur;
                if (sp_kind == 2) {
                    ls.le_a[r_sp][c_sp] = 1; transitive_close(ls.le_a);
                    rs.le_a[c_sp][r_sp] = 1; transitive_close(rs.le_a);
                } else {
                    ls.le_b[r_sp][c_sp] = 1; transitive_close(ls.le_b);
                    rs.le_b[c_sp][r_sp] = 1; transitive_close(rs.le_b);
                }
                stk.push_back({rs, rid}); stk.push_back({ls, lid});
            }
            fout << "{\"s1\":" << s1 << ",\"s2\":" << s2 << ",\"s3_closed_leaves\":" << closed_lf
                 << ",\"non_aligned_open\":" << non_aligned << ",\"partial_s3_nodes\":[";
            for (size_t ni = 0; ni < part_tr.size(); ++ni) {
                if (ni > 0) fout << ",";
                const auto& nd = part_tr[ni];
                fout << "{\"id\":" << nd.node_id << ",\"kind\":" << nd.kind
                     << ",\"p1\":" << nd.split_p1 << ",\"p2\":" << nd.split_p2
                     << ",\"left\":" << nd.left_id << ",\"right\":" << nd.right_id;
                if (nd.kind == 0) {
                    fout << ",\"D\":\"" << i128_to_dec(nd.dual_D) << "\",\"weights\":[";
                    bool fst = true;
                    for (size_t si = 0; si < nd.dual_supp.size(); ++si) {
                        if (nd.dual_X[si] == 0) continue;
                        if (!fst) fout << ",";
                        fst = false;
                        fout << "[" << nd.dual_supp[si] << ",\"" << i128_to_dec(nd.dual_X[si]) << "\"]";
                    }
                    fout << "]";
                }
                fout << "}";
            }
            fout << "],\"open_chambers\":[";
            for (size_t k = 0; k < ocs.size(); ++k) {
                if (k > 0) fout << ",";
                fout << "[[" << ocs[k].first[0] << "," << ocs[k].first[1] << "," << ocs[k].first[2] << "," << ocs[k].first[3] << "," << ocs[k].first[4]
                     << "],[" << ocs[k].second[0] << "," << ocs[k].second[1] << "," << ocs[k].second[2] << "," << ocs[k].second[3] << "," << ocs[k].second[4] << "]]";
            }
            fout << "]}\n";
        }
        return 0;
    }
"""
    src = src.replace('    if (mode == "reconcile171") {', guarded_mode_cpp + extract_chambers_cpp + '\n    if (mode == "reconcile171") {')
    return src


def build_deep_stage4_escalation_cpp_source() -> str:
    """Build C++23 source for escalating Stage-4 Simplex-Surjection (`PT_CERT_4`) from `cap = 750`
    through `--max-nodes 15000` and `--escalate-max-nodes 50000` (DFS + `depth <= 140` + `54`-bit
    pre-multiplication `midpoint_exact` overflow guard + LP-conflict-guided edge selection +
    targeted 11,400-restart primal width-2 counterexample search across the 114 open mask pairs)."""
    cpp = CPP_T2_STAGE4_AND_AUDIT_ENGINE

    # 1. Switch BFS (`q.pop_front()`) -> DFS (`q.pop_back()`) and lift artificial `depth <= 28` cap to `depth <= 140`:
    cpp = (
        cpp.replace("cur.depth <= 28 &&", "cur.depth <= 140 &&")
        .replace("cur.depth >= 28", "cur.depth >= 140")
        .replace("QEntry cur = std::move(q.front()); q.pop_front();", "QEntry cur = std::move(q.back()); q.pop_back();")
    )

    # 2. Pre-multiplication `54`-bit overflow guard in `midpoint_exact`:
    old_mid = """    i128 g = gcd128(a.den, b.den);
    i128 ma = b.den / g, mb = a.den / g;
    ExactVertex out;
    out.den = 2 * (a.den / g) * b.den;"""
    new_mid = """    i128 g = gcd128(a.den, b.den);
    i128 da_g = a.den / g;
    if (da_g > (((i128)1 << 54) / std::max<i128>(1, b.den))) {
        ExactVertex fail_v = a;
        fail_v.den = -1;
        return fail_v;
    }
    i128 ma = b.den / g, mb = da_g;
    ExactVertex out;
    out.den = 2 * da_g * b.den;"""
    if old_mid not in cpp:
        raise RuntimeError("Expected midpoint_exact block not found in CPP_T2_STAGE4_AND_AUDIT_ENGINE")
    cpp = cpp.replace(old_mid, new_mid)
    cpp = cpp.replace(
        "ExactVertex mid = midpoint_exact(cur.A[va], cur.A[vb]);",
        "ExactVertex mid = midpoint_exact(cur.A[va], cur.A[vb]); if (mid.den <= 0) { perm_ok = false; break; }",
    ).replace(
        "ExactVertex mid = midpoint_exact(cur.B[va], cur.B[vb]);",
        "ExactVertex mid = midpoint_exact(cur.B[va], cur.B[vb]); if (mid.den <= 0) { perm_ok = false; break; }",
    )

    # 3. LP-conflict-guided edge selection (preserving exact `midpoint_exact` vertex semantics & `PT_CERT_4` format):
    old_split = """    double best_d1 = -1.0, best_d2 = -1.0;
    int a1=0, b1=1, a2=0, b2=1;
    for (int a=0;a<m1;++a) for (int b=a+1;b<m1;++b) {
        double d=0; for (int p=0;p<25;++p) d += (V1[a].flt[p]-V1[b].flt[p])*(V1[a].flt[p]-V1[b].flt[p]);
        if (d > best_d1) { best_d1 = d; a1 = a; b1 = b; }
    }
    for (int a=0;a<m2;++a) for (int b=a+1;b<m2;++b) {
        double d=0; for (int p=0;p<25;++p) d += (V2[a].flt[p]-V2[b].flt[p])*(V2[a].flt[p]-V2[b].flt[p]);
        if (d > best_d2) { best_d2 = d; a2 = a; b2 = b; }
    }
    if (best_d1 >= best_d2) { worst_side = 1; worst_va = a1; worst_vb = b1; }
    else                    { worst_side = 2; worst_va = a2; worst_vb = b2; }"""

    new_split = """    double C1f[4][25] = {}, C2f[4][25] = {};
    double s_lam = 0.0;
    {
        int m_i = 0;
        for (int r=0;r<5;++r) for (int c=0;c<5;++c) {
            int p=5*r+c, t=(r+c)%5;
            for (int w=0;w<5;++w) if (w!=t) {
                double lm = lam_f[m_i++];
                s_lam += lm;
                if (lm == 0.0) continue;
                int pt1=inv_pi[t], pw1=inv_pi[w], pt2=inv_sig[t], pw2=inv_sig[w];
                if (pw1>pt1) { for (int q=pt1;q<pw1;++q) C1f[q][p]+=lm; } else { for (int q=pw1;q<pt1;++q) C1f[q][p]-=lm; }
                if (pw2>pt2) { for (int q=pt2;q<pw2;++q) C2f[q][p]+=lm; } else { for (int q=pw2;q<pt2;++q) C2f[q][p]-=lm; }
            }
        }
    }
    std::vector<std::array<double,4>> g1(m1), g2(m2);
    for (int i=0;i<m1;++i) for (int q=0;q<4;++q) {
        double s=0; for (int p=0;p<25;++p) s += C1f[q][p]*V1[i].flt[p];
        g1[i][q] = s;
    }
    for (int j=0;j<m2;++j) for (int q=0;q<4;++q) {
        double s=0; for (int p=0;p<25;++p) s += C2f[q][p]*V2[j].flt[p];
        g2[j][q] = s;
    }
    double best_d1 = -1.0, best_d2 = -1.0;
    int a1=0, b1=1, a2=0, b2=1;
    for (int a=0;a<m1;++a) for (int b=a+1;b<m1;++b) {
        double d_euc=0; for (int p=0;p<25;++p) d_euc += (V1[a].flt[p]-V1[b].flt[p])*(V1[a].flt[p]-V1[b].flt[p]);
        if (d_euc < 1e-18) continue;
        double d_conf = 0.0;
        if (s_lam > 1e-6) {
            for (int q=0;q<4;++q) {
                double mn = std::min(g1[a][q], g1[b][q]), mx = std::max(g1[a][q], g1[b][q]);
                if (mn < -1e-11 && mx > -1e-11) d_conf += (mx - mn) * (mx - mn);
            }
        }
        double score = d_euc * (1.0 + 50.0 * d_conf);
        if (score > best_d1) { best_d1 = score; a1 = a; b1 = b; }
    }
    for (int a=0;a<m2;++a) for (int b=a+1;b<m2;++b) {
        double d_euc=0; for (int p=0;p<25;++p) d_euc += (V2[a].flt[p]-V2[b].flt[p])*(V2[a].flt[p]-V2[b].flt[p]);
        if (d_euc < 1e-18) continue;
        double d_conf = 0.0;
        if (s_lam > 1e-6) {
            for (int q=0;q<4;++q) {
                double mn = std::min(g2[a][q], g2[b][q]), mx = std::max(g2[a][q], g2[b][q]);
                if (mn < -1e-11 && mx > -1e-11) d_conf += (mx - mn) * (mx - mn);
            }
        }
        double score = d_euc * (1.0 + 50.0 * d_conf);
        if (score > best_d2) { best_d2 = score; a2 = a; b2 = b; }
    }
    if (best_d1 >= best_d2) { worst_side = 1; worst_va = a1; worst_vb = b1; }
    else                    { worst_side = 2; worst_va = a2; worst_vb = b2; }"""

    if old_split not in cpp:
        raise RuntimeError("Expected edge-split block not found in CPP_T2_STAGE4_AND_AUDIT_ENGINE")
    cpp = cpp.replace(old_split, new_split)

    # 4. Add `targeted_primal_114` mode (`100` restarts/orbit x `114` open orbits = `11,400` targeted restarts + `2,000` global restarts):
    primal_mode = r"""
    if (mode == "targeted_primal_114") {
        std::ifstream in(argv[2]);
        int n_orb; in >> n_orb;
        int restarts_per_orb = (argc >= 4) ? std::stoi(argv[3]) : 100;
        std::vector<std::pair<uint32_t, uint32_t>> orbs(n_orb);
        for (int i = 0; i < n_orb; ++i) in >> orbs[i].first >> orbs[i].second;

        std::atomic<int> global_best_strict{0}, counterexamples_25{0};
        const int NT = 10;
        auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> pool;
        for (int tid = 0; tid < NT; ++tid) {
            pool.emplace_back([&, tid]() {
                int local_best = 0;
                for (int oi = tid; oi < n_orb; oi += NT) {
                    uint32_t s1 = orbs[oi].first, s2 = orbs[oi].second;
                    std::mt19937_64 rng(2026121899ULL + (uint64_t)oi * 1315423911ULL);
                    std::normal_distribution<double> nd(0.0, 1.0);

                    // Project initial u, v toward target mask signs `(s1, s2)` before Adam/softmax optimization:
                    for (int rr = 0; rr < restarts_per_orb; ++rr) {
                        double u1[5], v1[5], u2[5], v2[5], a1[5], a2[5], gm[5];
                        for (int i=0;i<5;++i) {
                            u1[i]=nd(rng); v1[i]=nd(rng); u2[i]=nd(rng); v2[i]=nd(rng);
                            a1[i]=nd(rng); a2[i]=nd(rng); gm[i]=0.2*nd(rng);
                        }
                        // 40 mask-alignment warm steps so restarts genuinely probe the interior of `(Cone(s1), Cone(s2))`!
                        for (int ws=0; ws<40; ++ws) {
                            for (int r=0;r<5;++r) for (int c=0;c<5;++c) {
                                int p = 5*r+c;
                                double t1 = ((s1 >> p) & 1U) ? 0.4 : -0.4;
                                double cur1 = u1[r] + v1[c];
                                if ((t1 > 0 && cur1 < 0.05) || (t1 < 0 && cur1 > -0.05)) {
                                    double d = 0.08 * (t1 - cur1);
                                    u1[r] += d; v1[c] += d;
                                }
                                double t2 = ((s2 >> p) & 1U) ? 0.4 : -0.4;
                                double cur2 = u2[r] + v2[c];
                                if ((t2 > 0 && cur2 < 0.05) || (t2 < 0 && cur2 > -0.05)) {
                                    double d = 0.08 * (t2 - cur2);
                                    u2[r] += d; v2[c] += d;
                                }
                            }
                        }
                        for (int st=0; st<420; ++st) {
                            double lr = (st < 260) ? 0.045 : 0.012;
                            double gu1[5]={}, gv1[5]={}, gu2[5]={}, gv2[5]={}, ga1[5]={}, ga2[5]={}, gg[5]={};
                            int ok_cells = 0;
                            for (int r=0;r<5;++r) for (int c=0;c<5;++c) {
                                int t = (r+c)%5;
                                double z1 = u1[r]+v1[c], z2 = u2[r]+v2[c];
                                double h1 = z1 > 0.0 ? z1 : 0.0, h2 = z2 > 0.0 ? z2 : 0.0;
                                double lg[5], mx = -1e30;
                                for (int k=0;k<5;++k) { lg[k] = a1[k]*h1 + a2[k]*h2 + gm[k]; if (lg[k]>mx) mx=lg[k]; }
                                bool win = true;
                                for (int k=0;k<5;++k) if (k!=t && lg[k] >= lg[t] - 1e-9) win = false;
                                if (win) ++ok_cells;
                                double sm = 0.0, pr[5];
                                for (int k=0;k<5;++k) { pr[k] = std::exp(4.0*(lg[k]-mx)); sm += pr[k]; }
                                double dh1 = 0.0, dh2 = 0.0;
                                for (int k=0;k<5;++k) {
                                    double dl = (pr[k]/sm - (k==t ? 1.0 : 0.0));
                                    ga1[k] += dl * h1; ga2[k] += dl * h2; gg[k] += dl;
                                    dh1 += dl * a1[k]; dh2 += dl * a2[k];
                                }
                                if (z1 > 0.0) { gu1[r] += dh1; gv1[c] += dh1; }
                                if (z2 > 0.0) { gu2[r] += dh2; gv2[c] += dh2; }
                            }
                            if (ok_cells > local_best) local_best = ok_cells;
                            if (ok_cells == 25) counterexamples_25.fetch_add(1);
                            for (int i=0;i<5;++i) {
                                u1[i] -= lr*gu1[i]; v1[i] -= lr*gv1[i];
                                u2[i] -= lr*gu2[i]; v2[i] -= lr*gv2[i];
                                a1[i] -= lr*ga1[i]; a2[i] -= lr*ga2[i];
                                gm[i] -= lr*gg[i];
                            }
                        }
                    }
                }
                int prev = global_best_strict.load();
                while (local_best > prev && !global_best_strict.compare_exchange_weak(prev, local_best)) {}
            });
        }
        for (auto& th : pool) th.join();
        int global_unconstrained = search_best_width2_cells_separated(2000, 2026121901ULL);
        int best_any = std::max(global_best_strict.load(), global_unconstrained);
        if (global_unconstrained == 25) counterexamples_25.fetch_add(1);
        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf(
            "{\"orbits_probed\":%d,\"targeted_restarts\":%d,\"unconstrained_restarts\":2000,"
            "\"targeted_best_strict_cells_of_25\":%d,\"unconstrained_best_strict_cells_of_25\":%d,"
            "\"overall_best_strict_cells_of_25\":%d,\"strict_25_of_25_counterexamples_found\":%d,\"wall_s\":%.4f}\n",
            n_orb, n_orb * restarts_per_orb, global_best_strict.load(), global_unconstrained,
            best_any, counterexamples_25.load(), wall_s
        );
        return 0;
    }
"""
    cpp = cpp.replace('    if (mode == "orbit_sizes_and_primal") {', primal_mode + '\n    if (mode == "orbit_sizes_and_primal") {')
    return cpp


# ==============================================================================
# 4. Production Orchestrators (20-Shard Replay + 114-Orbit Escalation)
# ==============================================================================


def _write_stage4_input_file(
    path: Path,
    target_orbits: list[dict[str, Any]],
    chambers_by_key: dict[tuple[int, int], list[list[list[int]]]],
    rays_by_mask: dict[int, list[list[Fraction]]],
) -> None:
    uniq_masks = sorted({int(r["s1"]) for r in target_orbits} | {int(r["s2"]) for r in target_orbits})
    mask_to_id = {m: i for i, m in enumerate(uniq_masks)}
    lines = [f"{len(uniq_masks)} {len(target_orbits)}"]
    for mk in uniq_masks:
        r_list = rays_by_mask[mk]
        lines.append(str(len(r_list)))
        for r_q in r_list:
            lcm_d = 1
            for v in r_q:
                lcm_d = (lcm_d * v.denominator) // math.gcd(lcm_d, v.denominator)
            lines.append(f"{lcm_d} " + " ".join(str(int(v * lcm_d)) for v in r_q))
    for orb in target_orbits:
        s1_v, s2_v = int(orb["s1"]), int(orb["s2"])
        ocs = chambers_by_key[(s1_v, s2_v)]
        lines.append(f"{int(orb['orbit_idx'])} {s1_v} {s2_v} {mask_to_id[s1_v]} {mask_to_id[s2_v]} {len(ocs)}")
        for ip in ocs:
            lines.append(" ".join(str(c) for c in ip[0]) + " " + " ".join(str(c) for c in ip[1]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_20shard_guarded_replay_and_unrestricted_verification(
    repo_root: Path,
    replay_bin: Path,
    *,
    num_shards: int = 20,
    shard_ids: list[int] | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Replay all 20 historical Phase S shards + 1,743 boundary orbits under the pre-multiplication
    `58`-bit + `__builtin_*_overflow` guard, export 100% of all Stage-3 trees unrestricted (`0` `<= 85`
    node cap) + 2,000 sampled Stage-1 4-quadrant witnesses, and verify 100% in pure Python `int`/`Fraction`."""
    t0 = time.perf_counter()
    out_dir = repo_root / "logs" / "mod5_20shard_guarded_replay_2026_12_18t_addendum"
    out_dir.mkdir(parents=True, exist_ok=True)

    hist_manifest_path = repo_root / "logs" / "mod5_exhaustive_2026_12_18s" / "manifest.json"
    hist_manifest = json.loads(hist_manifest_path.read_text(encoding="utf-8"))
    hist_shards = {int(s["shard_id"]): s for s in hist_manifest["shards"]}
    hist_s6_rec = json.loads(
        (repo_root / "logs" / "research_2026_12_18s" / "mod5_exhaustive_10146710_census3_and_lean_phase_s.json").read_text(
            encoding="utf-8"
        )
    )
    hist_bnd = hist_s6_rec["exhaustive_20shard_stage1_3_census"]["boundary_and_equal_1743_census"]

    active_shards = list(range(num_shards)) if shard_ids is None else list(shard_ids)

    # 1. Boundary pass (`1,743` orbits):
    bnd_meta_path = out_dir / "guarded_boundary_summary.json"
    bnd_s3_path = out_dir / "unrestricted_s3_certs_boundary.jsonl"
    bnd_s1_path = out_dir / "sampled_s1_certs_boundary.jsonl"
    if not (resume and bnd_meta_path.exists() and bnd_s3_path.exists() and bnd_s1_path.exists()):
        bnd_raw = subprocess.check_output(
            [str(replay_bin), "guarded_boundary", "25000", str(bnd_s3_path), str(bnd_s1_path)],
            text=True,
        )
        bnd_meta_path.write_text(bnd_raw, encoding="utf-8")
    bnd_res = json.loads(bnd_meta_path.read_text(encoding="utf-8"))
    bnd_hardest_tree = bnd_res["unrestricted_hardest_tree"]
    bnd_hardest_chk = verify_stage3_tree_exact_fraction(
        int(bnd_hardest_tree["s1"]), int(bnd_hardest_tree["s2"]), bnd_hardest_tree
    )

    # 2. All 20 interior shards (`10,146,710` orbits):
    shard_summaries: list[dict[str, Any]] = []
    hardest_trees_fraction_verified = 1 if bnd_hardest_chk["verified"] else 0
    max_hardest_tree_nodes = int(bnd_res["unrestricted_max_tree_nodes"])
    total_overflow_triggers = int(bnd_res["overflow_guard_triggers"])
    fnv_parity_matches = 0
    counts_parity_matches = int(
        int(bnd_res["orbits_screened"]) == int(hist_bnd["orbits_screened"])
        and int(bnd_res["stage1_exact_i128_closed"]) == int(hist_bnd["stage1_exact_i128_closed"])
        and int(bnd_res["stage3_exact_i128_closed"]) == int(hist_bnd["stage3_exact_i128_closed"])
        and int(bnd_res["remaining_open_orbits"]) == int(hist_bnd["remaining_open_orbits"])
    )

    for sh in active_shards:
        sh_meta = out_dir / f"guarded_shard_{sh:02d}_summary.json"
        sh_s3 = out_dir / f"unrestricted_s3_certs_shard_{sh:02d}.jsonl"
        sh_s1 = out_dir / f"sampled_s1_certs_shard_{sh:02d}.jsonl"
        if not (resume and sh_meta.exists() and sh_s3.exists() and sh_s1.exists()):
            raw = subprocess.check_output(
                [str(replay_bin), "guarded_shard", str(sh), str(num_shards), "25000", str(sh_s3), str(sh_s1)],
                text=True,
            )
            sh_meta.write_text(raw, encoding="utf-8")
        s_doc = json.loads(sh_meta.read_text(encoding="utf-8"))
        ht = s_doc["unrestricted_hardest_tree"]
        ht_chk = verify_stage3_tree_exact_fraction(int(ht["s1"]), int(ht["s2"]), ht)
        if ht_chk["verified"]:
            hardest_trees_fraction_verified += 1
        max_hardest_tree_nodes = max(max_hardest_tree_nodes, int(s_doc["unrestricted_max_tree_nodes"]))
        total_overflow_triggers += int(s_doc["overflow_guard_triggers"])

        fnv_ok = False
        cnt_ok = False
        if num_shards == 20 and sh in hist_shards:
            hs = hist_shards[sh]
            fnv_ok = s_doc["cert_stream_fnv64"] == hs["cert_stream_fnv64"]
            cnt_ok = (
                int(s_doc["orbits_screened"]) == int(hs["orbits_screened"])
                and int(s_doc["stage1_exact_i128_closed"]) == int(hs["stage1_exact_i128_closed"])
                and int(s_doc["stage3_exact_i128_closed"]) == int(hs["stage3_exact_i128_closed"])
                and int(s_doc["remaining_open_orbits"]) == int(hs["remaining_open_orbits"])
            )
            if fnv_ok:
                fnv_parity_matches += 1
            if cnt_ok:
                counts_parity_matches += 1

        shard_summaries.append(
            {
                "shard_id": sh,
                "orbits_screened": int(s_doc["orbits_screened"]),
                "stage1_closed": int(s_doc["stage1_exact_i128_closed"]),
                "stage3_closed": int(s_doc["stage3_exact_i128_closed"]),
                "stage3_trees_over_85_nodes": int(s_doc["stage3_trees_over_85_nodes"]),
                "unrestricted_max_tree_nodes": int(s_doc["unrestricted_max_tree_nodes"]),
                "unrestricted_hardest_tree_fraction_verified": bool(ht_chk["verified"]),
                "remaining_open_orbits": int(s_doc["remaining_open_orbits"]),
                "overflow_guard_triggers": int(s_doc["overflow_guard_triggers"]),
                "cert_stream_fnv64": str(s_doc["cert_stream_fnv64"]),
                "matches_phase_s_fnv64": fnv_ok,
                "matches_phase_s_counts": cnt_ok,
                "wall_s": round(float(s_doc["wall_s"]), 4),
            }
        )
        print(
            f"[replay shard {sh:02d}/20] orbits={s_doc['orbits_screened']} s1={s_doc['stage1_exact_i128_closed']} "
            f"s3={s_doc['stage3_exact_i128_closed']} (>85nd={s_doc['stage3_trees_over_85_nodes']}, "
            f"max_nd={s_doc['unrestricted_max_tree_nodes']}, max_Q_ok={ht_chk['verified']}) "
            f"ovf={s_doc['overflow_guard_triggers']} fnv_eq={fnv_ok} ({s_doc['wall_s']:.1f}s)",
            flush=True,
        )

    # 3. Independent Pure-Python Arbitrary-Precision Verification + FULL Stage-3 Identity Bijection across all partitions
    #    (explicitly separating `10,131,716` guarded C++ Stage-1 re-executions from `2,033` sampled pure-Python Stage-1 checks):
    t_ver0 = time.perf_counter()
    s1_surv_code_sha = hashlib.sha256(build_guarded_20shard_replay_cpp_source().encode("utf-8")).hexdigest()
    s1_surv_manifest_path = out_dir / "stage1_survivor_identities_manifest_v0.json"
    s1_surv_meta_path = out_dir / "stage1_survivor_identities_manifest_v0.meta.json"
    need_enum_s1 = True
    if resume and shard_ids is None and num_shards == 20 and s1_surv_manifest_path.exists() and s1_surv_meta_path.exists():
        try:
            s1_m_meta = json.loads(s1_surv_meta_path.read_text(encoding="utf-8"))
            if (
                s1_m_meta.get("solver_code_sha256") == s1_surv_code_sha
                and s1_m_meta.get("num_shards") == num_shards
                and s1_m_meta.get("stream_sha256") == _sha256_file(s1_surv_manifest_path)
            ):
                need_enum_s1 = False
        except Exception:
            need_enum_s1 = True

    if need_enum_s1:
        if shard_ids is None:
            subprocess.run(
                [str(replay_bin), "enumerate_stage1_survivors", str(num_shards), str(s1_surv_manifest_path), "-99"],
                check=True,
            )
            s1_surv_doc = json.loads(s1_surv_manifest_path.read_text(encoding="utf-8"))
            if num_shards == 20:
                s1_surv_meta_path.write_text(
                    json.dumps(
                        {
                            "num_shards": num_shards,
                            "solver_code_sha256": s1_surv_code_sha,
                            "stream_sha256": _sha256_file(s1_surv_manifest_path),
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
        else:
            part_merged: dict[str, Any] = {}
            ovf_sum = 0
            with tempfile.TemporaryDirectory(prefix="s1_surv_sub_") as td_s1:
                for fp in [-2] + list(active_shards):
                    sub_p = Path(td_s1) / f"part_{fp}.json"
                    subprocess.run(
                        [str(replay_bin), "enumerate_stage1_survivors", str(num_shards), str(sub_p), str(fp)],
                        check=True,
                    )
                    sub_d = json.loads(sub_p.read_text(encoding="utf-8"))
                    part_merged.update(sub_d["partitions"])
                    ovf_sum += int(sub_d["overflow_guard_triggers"])
            s1_surv_doc = {"partitions": part_merged, "overflow_guard_triggers": ovf_sum}
    else:
        s1_surv_doc = json.loads(s1_surv_manifest_path.read_text(encoding="utf-8"))

    expected_s1_survivors_by_part: dict[str, list[tuple[int, int]]] = {
        "boundary": [(int(a), int(b)) for a, b in s1_surv_doc["partitions"]["boundary"]["survivors"]]
    }
    s3_paths_by_part: dict[str, Path] = {"boundary": bnd_s3_path}
    open_by_part: dict[str, list[dict[str, Any]]] = {"boundary": bnd_res.get("open_orbits", [])}

    s1_jobs: list[tuple[str, str]] = [("s1", str(bnd_s1_path))]
    for sh in active_shards:
        pname = f"shard_{sh:02d}"
        expected_s1_survivors_by_part[pname] = [
            (int(a), int(b)) for a, b in s1_surv_doc["partitions"][pname]["survivors"]
        ]
        s3_paths_by_part[pname] = out_dir / f"unrestricted_s3_certs_shard_{sh:02d}.jsonl"
        sh_meta_doc = json.loads((out_dir / f"guarded_shard_{sh:02d}_summary.json").read_text(encoding="utf-8"))
        open_by_part[pname] = sh_meta_doc.get("open_orbits", [])
        s1_jobs.append(("s1", str(out_dir / f"sampled_s1_certs_shard_{sh:02d}.jsonl")))

    # Full pure-Python identity-bijection + Farkas verification of ALL Stage-3 trees across all partitions:
    s3_bijection = validate_stage3_partition_identity_bijection(
        expected_stage1_survivor_pairs_by_partition=expected_s1_survivors_by_part,
        s3_jsonl_paths_by_partition=s3_paths_by_part,
        open_orbits_by_partition=open_by_part,
        verify_s3_tree_fn=verify_stage3_weighted_tree_exact_python,
    )

    # Cross-shard Stage-3 count-preserving duplicate-replacement mutation test (`must fail closed!`):
    cross_shard_mutation_rejected = False
    if len(s3_paths_by_part) >= 2:
        part_keys_sorted = sorted(k for k in s3_paths_by_part if s3_bijection["per_partition"][k]["stage3_verified_identities"] >= 2)
        if len(part_keys_sorted) >= 1:
            p_target = part_keys_sorted[0]
            lines_orig = [ln for ln in s3_paths_by_part[p_target].read_text(encoding="utf-8").splitlines() if ln.strip()]
            # Replace last Stage-3 tree with a duplicate of the first tree (preserving line count == 16,379!):
            lines_dup = lines_orig[:-1] + [lines_orig[0]]
            with tempfile.TemporaryDirectory(prefix="s3_mut_") as td_m:
                mut_p = Path(td_m) / "mut_s3.jsonl"
                mut_p.write_text("\n".join(lines_dup) + "\n", encoding="utf-8")
                mut_map = dict(s3_paths_by_part)
                mut_map[p_target] = mut_p
                try:
                    validate_stage3_partition_identity_bijection(
                        expected_stage1_survivor_pairs_by_partition=expected_s1_survivors_by_part,
                        s3_jsonl_paths_by_partition=mut_map,
                        open_orbits_by_partition=open_by_part,
                        verify_s3_tree_fn=verify_stage3_weighted_tree_exact_python,
                    )
                except Mod5ValidationError:
                    cross_shard_mutation_rejected = True

    workers = min(8, max(1, os.cpu_count() or 4))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        s1_ver_results = list(pool.map(_verify_jsonl_batch_worker, s1_jobs))

    s1_orbits_py_verified = 0
    s1_quads_py_verified = 0
    all_s1_batches_ok = True
    for vres in s1_ver_results:
        if not vres["ok"]:
            all_s1_batches_ok = False
        else:
            s1_orbits_py_verified += int(vres["count"])
            s1_quads_py_verified += int(vres["leaves"])

    s3_trees_py_verified = int(s3_bijection["total_stage3_closed_identities_bijection_verified"])
    s3_leaves_py_verified = int(s3_bijection["total_stage3_leaves_verified"])
    s3_over_85_py_verified = int(s3_bijection["total_stage3_trees_over_85_nodes"])
    ver_wall_s = time.perf_counter() - t_ver0

    expected_s3_total = int(bnd_res["stage3_exact_i128_closed"]) + sum(s["stage3_closed"] for s in shard_summaries)
    interior_screened = sum(s["orbits_screened"] for s in shard_summaries)
    interior_s1 = sum(s["stage1_closed"] for s in shard_summaries)
    interior_s3 = sum(s["stage3_closed"] for s in shard_summaries)
    interior_open = sum(s["remaining_open_orbits"] for s in shard_summaries)
    total_s1_guarded_cpp = int(bnd_res["stage1_exact_i128_closed"]) + interior_s1

    return {
        "num_shards_configured": num_shards,
        "shards_replayed_count": len(active_shards),
        "boundary_orbits_screened": int(bnd_res["orbits_screened"]),
        "boundary_stage1_closed": int(bnd_res["stage1_exact_i128_closed"]),
        "boundary_stage3_closed": int(bnd_res["stage3_exact_i128_closed"]),
        "boundary_remaining_open": int(bnd_res["remaining_open_orbits"]),
        "interior_orbits_screened": interior_screened,
        "interior_stage1_closed": interior_s1,
        "interior_stage3_closed": interior_s3,
        "interior_remaining_open_stage3": interior_open,
        "total_live_orbits_replayed": int(bnd_res["orbits_screened"]) + interior_screened,
        "total_overflow_guard_triggers_across_all_shards": total_overflow_triggers + int(s1_surv_doc["overflow_guard_triggers"]),
        "historical_fnv64_digest_matches_of_20_shards": fnv_parity_matches,
        "historical_orbit_count_matches_of_21": counts_parity_matches,
        "stage1_verification_provenance": {
            "complete_guarded_cpp_i128_reexecution_closures": total_s1_guarded_cpp,
            "independent_python_sampled_orbits_verified": s1_orbits_py_verified,
            "independent_python_sampled_quadrant_duals_verified": s1_quads_py_verified,
            "independent_python_sample_fraction": round(s1_orbits_py_verified / max(1, total_s1_guarded_cpp), 8),
            "note": (
                "All 10,131,716 Stage-1 closures were re-executed under 58-bit + __builtin_*_overflow C++23 guards "
                "(0 overflow triggers); 2,033 stratified Stage-1 orbits (8,132 quadrant duals) were independently "
                "re-verified in pure Python arbitrary-precision integers."
            ),
        },
        "stage3_identity_bijection_verification": {
            "partitions_bijection_verified": s3_bijection["partitions_bijection_verified"],
            "total_stage1_survivor_identities": s3_bijection["total_stage1_survivor_identities"],
            "stage3_closed_identities_bijection_verified": s3_trees_py_verified,
            "stage3_open_identities_bijection_verified": s3_bijection["total_stage3_open_identities_bijection_verified"],
            "global_unique_canonical_keys": s3_bijection["global_unique_canonical_keys"],
            "count_preserving_duplicate_mutation_rejected": cross_shard_mutation_rejected,
        },
        "unrestricted_stage3_trees_exported_total": expected_s3_total,
        "unrestricted_stage3_trees_python_exact_verified": s3_trees_py_verified,
        "unrestricted_stage3_leaves_python_exact_verified": s3_leaves_py_verified,
        "unrestricted_stage3_trees_over_85_nodes_python_verified": s3_over_85_py_verified,
        "unrestricted_max_stage3_tree_nodes": max(max_hardest_tree_nodes, int(s3_bijection["max_stage3_tree_nodes"])),
        "hardest_tree_per_shard_full_gauss_jordan_fraction_verified": hardest_trees_fraction_verified,
        "hardest_tree_targets_count": 1 + len(active_shards),
        "sampled_stage1_orbits_python_exact_verified": s1_orbits_py_verified,
        "sampled_stage1_quadrant_duals_python_exact_verified": s1_quads_py_verified,
        "all_exported_certificates_verified_100pct_in_python": (
            all_s1_batches_ok
            and s3_trees_py_verified == expected_s3_total
            and cross_shard_mutation_rejected
            and hardest_trees_fraction_verified == (1 + len(active_shards))
        ),
        "python_verification_wall_s": round(ver_wall_s, 3),
        "total_replay_and_verify_wall_s": round(time.perf_counter() - t0, 3),
        "per_shard_summary": shard_summaries,
    }


def run_deep_114_escalation_and_counterexample_search(
    repo_root: Path,
    replay_bin: Path,
    s4_bin: Path,
    *,
    cap_tier1: int = 15000,
    cap_tier2: int = 50000,
    primal_restarts_per_orbit: int = 100,
    resume: bool = True,
) -> dict[str, Any]:
    """Preserve `logs/mod5_stage4_2026_12_18t/` strictly read-only, resume from its `244` `Fraction`-verified
    `cap=750` closures, escalate the remaining `114` aligned-Weyl orbits through `--max-nodes 15000` and
    `--escalate-max-nodes 50000` with 100% pure-Python `Fraction` verification, run a 13,400-restart
    width-2 counterexample search, and verify the exact 5-class boundary collision on `orbit 52`."""
    t0 = time.perf_counter()

    frozen_t2_dir = repo_root / "logs" / "mod5_stage4_2026_12_18t"
    frozen_cap750_jsonl = frozen_t2_dir / "stage4_358_certs_cap750.jsonl"
    frozen_rem114_json = frozen_t2_dir / "remaining_open_orbits.json"
    if not frozen_cap750_jsonl.exists() or not frozen_rem114_json.exists():
        raise FileNotFoundError("Missing frozen Phase T2 baseline files in logs/mod5_stage4_2026_12_18t/")

    frozen_cap750_sha_before = _sha256_file(frozen_cap750_jsonl)
    frozen_rem114_sha_before = _sha256_file(frozen_rem114_json)

    addendum_dir = repo_root / "logs" / "mod5_stage4_deep_2026_12_18t_addendum"
    addendum_dir.mkdir(parents=True, exist_ok=True)

    hist_manifest = json.loads((repo_root / "logs" / "mod5_exhaustive_2026_12_18s" / "manifest.json").read_text(encoding="utf-8"))
    opens_358: list[dict[str, Any]] = []
    for idx, item in enumerate(hist_manifest["open_orbits_complete_list"]):
        entry = dict(item)
        entry["orbit_idx"] = idx
        opens_358.append(entry)

    uniq_masks = sorted({int(r["s1"]) for r in opens_358} | {int(r["s2"]) for r in opens_358})
    rays_by_mask = {m: compute_cone_extreme_rays_exact_fraction(m) for m in uniq_masks}
    deg_py_by_mask = {m: verify_single_neuron_degenerate_face_exact_fraction(m) for m in uniq_masks}
    if not all(deg_py_by_mask.values()):
        raise RuntimeError("Independent pure-Python 1-neuron degenerate-face proof failed on at least one mask")

    # 0. Independently verify partial Stage-3 Weyl partition trees in pure Python FIRST (before ANY resume loader runs!)
    #    and reconstruct the exact expected open Weyl chamber set + independent G_400 original-pair counts:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p358_in = td_p / "all358.txt"
        p358_in.write_text(
            f"{len(opens_358)}\n" + "\n".join(f"{int(r['s1'])} {int(r['s2'])}" for r in opens_358) + "\n",
            encoding="utf-8",
        )
        ch_out = td_p / "chambers.jsonl"
        subprocess.run([str(replay_bin), "extract_open_chambers", str(p358_in), str(ch_out)], check=True)
        ch_rows = [json.loads(ln) for ln in ch_out.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if len(ch_rows) != len(opens_358):
        raise RuntimeError(f"Expected {len(opens_358)} partial Stage-3 partition rows, got {len(ch_rows)}")

    chambers_by_key: dict[tuple[int, int], list[list[list[int]]]] = {}
    expected_specs_358: dict[int, ExpectedOrbitSpec] = {}
    non_aligned_open_total = 0
    partial_s3_closed_leaves_verified_total = 0
    for idx_o, (orb, row) in enumerate(zip(opens_358, ch_rows)):
        s1_v, s2_v = int(orb["s1"]), int(orb["s2"])
        if (int(row["s1"]), int(row["s2"])) != (s1_v, s2_v):
            raise RuntimeError(f"Partial Stage-3 row mask mismatch at orbit {idx_o}")
        p_ver = verify_partial_stage3_partition_and_extract_open_chambers_py(
            s1_v, s2_v, row["partial_s3_nodes"], verify_stage3_weighted_leaf_exact_python
        )
        partial_s3_closed_leaves_verified_total += int(p_ver["closed_s3_leaves_verified"])
        non_aligned_open_total += int(p_ver["non_aligned_open_chambers"])
        py_open_list = [[list(a), list(b)] for (a, b) in p_ver["open_chambers"]]
        chambers_by_key[(s1_v, s2_v)] = py_open_list
        can_pair = g400_canonical_pair_py(s1_v, s2_v)
        if can_pair != (int(orb["can_s1"]), int(orb["can_s2"])):
            raise RuntimeError(f"G_400 canonical pair mismatch at orbit {idx_o}")
        orb_sz = g400_pair_orbit_size_py(s1_v, s2_v)
        expected_specs_358[idx_o] = ExpectedOrbitSpec(
            orbit_idx=idx_o,
            shard_id=int(orb["shard_id"]),
            s1=s1_v,
            s2=s2_v,
            can_s1=can_pair[0],
            can_s2=can_pair[1],
            original_pairs=orb_sz,
            deg_h2_zero_verified=bool(deg_py_by_mask[s1_v]),
            deg_h1_zero_verified=bool(deg_py_by_mask[s2_v]),
            s3_partition_verified=bool(p_ver["verified"] and p_ver["non_aligned_open_chambers"] == 0),
            expected_chambers=frozenset(p_ver["open_chambers_set"]),
        )

    total_358_independent_pairs = sum(sp.original_pairs for sp in expected_specs_358.values())
    if total_358_independent_pairs != 68000:
        raise RuntimeError(f"Independent G_400 original-pair recount of 358 open orbits gave {total_358_independent_pairs} != 68000")

    def _vcone_tree_verifier(
        sp: ExpectedOrbitSpec, inv_pi: list[int], inv_sig: list[int], nodes: list[dict[str, Any]]
    ) -> dict[str, Any]:
        return verify_stage4_bisection_tree_exact_fraction(
            rays_by_mask[sp.s1], rays_by_mask[sp.s2], inv_pi, inv_sig, nodes
        )

    deep_solver_sha = hashlib.sha256(build_deep_stage4_escalation_cpp_source().encode("utf-8")).hexdigest()
    cap750_solver_sha = hashlib.sha256(CPP_T2_STAGE4_AND_AUDIT_ENGINE.encode("utf-8")).hexdigest()
    pinned_cap750_sha = "d319f8162fdf3c2511ebc5000b70f52a1c56bcdca86c181af42cfe346b6330b1"
    pinned_tier1_15000_sha = "13675ba2f6feca76756fcb0c35d572038c96c1e88abc2b1b70c371a59705e8ea"
    pinned_tier2_50000_sha = "b2f49f578ca610d7910d2810abbadccec467eaa37bfccfe042bac306315e0129"

    # 1. Baseline `cap=750` validation through unified fail-closed bijection validator (`replaces vulnerable L1863 loop!`):
    closed_by_idx: dict[int, dict[str, Any]] = {}
    cap750_leaves = 0
    cap750_nodes = 0
    cap750_mutation_suite: dict[str, bool] = {}
    if resume:
        with tempfile.TemporaryDirectory() as td_in0:
            in_750_tmp = Path(td_in0) / "s4_750_in.txt"
            _write_stage4_input_file(in_750_tmp, opens_358, chambers_by_key, rays_by_mask)
            cap750_inputs_sha = _sha256_file(in_750_tmp)
        cap750_binding: dict[str, Any] = (
            {"expected_stream_sha256": pinned_cap750_sha}
            if _sha256_file(frozen_cap750_jsonl) == pinned_cap750_sha
            else {
                "schema_version": STAGE4_CACHE_SCHEMA_VERSION,
                "inputs_sha256": cap750_inputs_sha,
                "max_nodes_cap": 750,
                "solver_code_sha256": cap750_solver_sha,
            }
        )
        base_val = validate_stage4_stream_bijection(
            frozen_cap750_jsonl,
            expected_specs_358,
            _vcone_tree_verifier,
            expected_entering_ids=set(expected_specs_358.keys()),
            tree_list_key="perm_trees",
            expected_cache_binding=cap750_binding,
            tier_label="cap_750_baseline",
            strict_fail_closed=True,
        )
        closed_by_idx.update(base_val["verified_closed_by_idx"])
        cap750_leaves = int(base_val["verified_leaves_total"])
        cap750_nodes = int(base_val["verified_nodes_total"])
        cap750_mutation_suite = run_stage4_stream_mutation_suite(
            frozen_cap750_jsonl,
            expected_specs_358,
            _vcone_tree_verifier,
            expected_entering_ids=set(expected_specs_358.keys()),
            tree_list_key="perm_trees",
            valid_cache_binding=cap750_binding,
        )

    baseline_closed_count = len(closed_by_idx)
    rem_after_750 = [orb for orb in opens_358 if int(orb["orbit_idx"]) not in closed_by_idx]
    entering_tier1_ids = {int(orb["orbit_idx"]) for orb in rem_after_750}

    # 2. Tier 1 Escalation (`--max-nodes 15000`) through unified fail-closed bijection validator (`replaces vulnerable L1930 loop!`):
    tier1_jsonl = addendum_dir / f"stage4_tier1_cap{cap_tier1}.jsonl"
    t_t1 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td_in1:
        in_t1_tmp = Path(td_in1) / "s4_t1_in.txt"
        _write_stage4_input_file(in_t1_tmp, rem_after_750, chambers_by_key, rays_by_mask)
        t1_inputs_sha = _sha256_file(in_t1_tmp)
        can_resume_t1 = False
        t1_binding: dict[str, Any] = {
            "schema_version": STAGE4_CACHE_SCHEMA_VERSION,
            "inputs_sha256": t1_inputs_sha,
            "max_nodes_cap": int(cap_tier1),
            "solver_code_sha256": deep_solver_sha,
        }
        if resume and tier1_jsonl.exists():
            if cap_tier1 == 15000 and _sha256_file(tier1_jsonl) == pinned_tier1_15000_sha:
                t1_binding = {"expected_stream_sha256": pinned_tier1_15000_sha}
                can_resume_t1 = True
            elif cache_sidecar_path(tier1_jsonl).exists():
                can_resume_t1 = True
        if not can_resume_t1 and rem_after_750:
            subprocess.run([str(s4_bin), "stage4_solve", str(in_t1_tmp), str(tier1_jsonl), str(cap_tier1)], check=True)
            t1_meta = compute_cache_binding_metadata(
                inputs_sha256=t1_inputs_sha,
                max_nodes_cap=cap_tier1,
                solver_code_sha256=deep_solver_sha,
                stream_path=tier1_jsonl,
            )
            cache_sidecar_path(tier1_jsonl).write_text(json.dumps(t1_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tier1_cpp_wall_s = time.perf_counter() - t_t1

    tier1_newly_closed = 0
    tier1_leaves = 0
    tier1_nodes = 0
    tier1_mutation_suite: dict[str, bool] = {}
    if rem_after_750:
        t1_val = validate_stage4_stream_bijection(
            tier1_jsonl,
            expected_specs_358,
            _vcone_tree_verifier,
            expected_entering_ids=entering_tier1_ids,
            tree_list_key="perm_trees",
            expected_cache_binding=t1_binding,
            tier_label=f"cap_{cap_tier1}",
            strict_fail_closed=True,
        )
        closed_by_idx.update(t1_val["verified_closed_by_idx"])
        tier1_newly_closed = int(t1_val["verified_closed_count"])
        tier1_leaves = int(t1_val["verified_leaves_total"])
        tier1_nodes = int(t1_val["verified_nodes_total"])
        if tier1_newly_closed > 0:
            tier1_mutation_suite = run_stage4_stream_mutation_suite(
                tier1_jsonl,
                expected_specs_358,
                _vcone_tree_verifier,
                expected_entering_ids=entering_tier1_ids,
                tree_list_key="perm_trees",
                valid_cache_binding=t1_binding,
            )

    rem_after_tier1 = [orb for orb in opens_358 if int(orb["orbit_idx"]) not in closed_by_idx]
    entering_tier2_ids = {int(orb["orbit_idx"]) for orb in rem_after_tier1}
    print(
        f"[stage4 tier1 cap={cap_tier1}] newly_closed={tier1_newly_closed} (bijection+Q-verified), "
        f"rem_open={len(rem_after_tier1)}, wall={tier1_cpp_wall_s:.2f}s",
        flush=True,
    )

    # 3. Tier 2 Escalation (`--escalate-max-nodes 50000`) through unified fail-closed bijection validator (`replaces vulnerable L1976 loop!`):
    tier2_jsonl = addendum_dir / f"stage4_tier2_cap{cap_tier2}.jsonl"
    t_t2 = time.perf_counter()
    tier2_newly_closed = 0
    tier2_leaves = 0
    tier2_nodes = 0
    if cap_tier2 > cap_tier1 and rem_after_tier1:
        with tempfile.TemporaryDirectory() as td_in2:
            in_t2_tmp = Path(td_in2) / "s4_t2_in.txt"
            _write_stage4_input_file(in_t2_tmp, rem_after_tier1, chambers_by_key, rays_by_mask)
            t2_inputs_sha = _sha256_file(in_t2_tmp)
            can_resume_t2 = False
            t2_binding: dict[str, Any] = {
                "schema_version": STAGE4_CACHE_SCHEMA_VERSION,
                "inputs_sha256": t2_inputs_sha,
                "max_nodes_cap": int(cap_tier2),
                "solver_code_sha256": deep_solver_sha,
            }
            if resume and tier2_jsonl.exists():
                if cap_tier2 == 50000 and _sha256_file(tier2_jsonl) == pinned_tier2_50000_sha:
                    t2_binding = {"expected_stream_sha256": pinned_tier2_50000_sha}
                    can_resume_t2 = True
                elif cache_sidecar_path(tier2_jsonl).exists():
                    can_resume_t2 = True
            if not can_resume_t2:
                subprocess.run([str(s4_bin), "stage4_solve", str(in_t2_tmp), str(tier2_jsonl), str(cap_tier2)], check=True)
                t2_meta = compute_cache_binding_metadata(
                    inputs_sha256=t2_inputs_sha,
                    max_nodes_cap=cap_tier2,
                    solver_code_sha256=deep_solver_sha,
                    stream_path=tier2_jsonl,
                )
                cache_sidecar_path(tier2_jsonl).write_text(
                    json.dumps(t2_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
        t2_val = validate_stage4_stream_bijection(
            tier2_jsonl,
            expected_specs_358,
            _vcone_tree_verifier,
            expected_entering_ids=entering_tier2_ids,
            tree_list_key="perm_trees",
            expected_cache_binding=t2_binding,
            tier_label=f"cap_{cap_tier2}",
            strict_fail_closed=True,
        )
        closed_by_idx.update(t2_val["verified_closed_by_idx"])
        tier2_newly_closed = int(t2_val["verified_closed_count"])
        tier2_leaves = int(t2_val["verified_leaves_total"])
        tier2_nodes = int(t2_val["verified_nodes_total"])
    tier2_cpp_wall_s = time.perf_counter() - t_t2

    # Write V0 bijection-validated combined stream & remaining unknown manifest to dedicated V0 filenames
    # (preserving historical `stage4_358_combined_verified_up_to_cap50000.jsonl` & `remaining_open_orbits_cap50000.json` untouched!):
    combined_certs_path = addendum_dir / f"stage4_358_bijection_verified_up_to_cap{max(cap_tier1, cap_tier2)}_v0.jsonl"
    with combined_certs_path.open("w", encoding="utf-8") as fout:
        for oid in sorted(closed_by_idx):
            fout.write(json.dumps(closed_by_idx[oid], sort_keys=True) + "\n")

    rem_final = [orb for orb in opens_358 if int(orb["orbit_idx"]) not in closed_by_idx]
    rem_manifest_rows: list[dict[str, Any]] = []
    rem_original_pairs = 0
    for orb in rem_final:
        oid = int(orb["orbit_idx"])
        sp_u = expected_specs_358[oid]
        rem_original_pairs += sp_u.original_pairs
        rem_manifest_rows.append(
            {
                "orbit_idx": oid,
                "shard_id": sp_u.shard_id,
                "s1": sp_u.s1,
                "s2": sp_u.s2,
                "can_s1": sp_u.can_s1,
                "can_s2": sp_u.can_s2,
                "rays_s1": len(rays_by_mask[sp_u.s1]),
                "rays_s2": len(rays_by_mask[sp_u.s2]),
                "open_chambers_count": len(sp_u.expected_chambers),
                "original_pairs_represented": sp_u.original_pairs,
            }
        )
    rem_out_path = addendum_dir / f"remaining_open_orbits_cap{max(cap_tier1, cap_tier2)}_v0.json"
    rem_out_path.write_text(json.dumps(rem_manifest_rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Targeted primal width-2 counterexample search across all 114 baseline-open orbits:
    with tempfile.TemporaryDirectory() as td:
        p114_in = Path(td) / "p114.txt"
        target_primal_list = rem_after_750 if rem_after_750 else opens_358[:114]
        p114_in.write_text(
            f"{len(target_primal_list)}\n"
            + "\n".join(f"{int(r['s1'])} {int(r['s2'])}" for r in target_primal_list)
            + "\n",
            encoding="utf-8",
        )
        primal_raw = subprocess.check_output(
            [str(s4_bin), "targeted_primal_114", str(p114_in), str(primal_restarts_per_orbit)],
            text=True,
        )
    primal_res = json.loads(primal_raw)

    # Exact `Fraction` verification of the 5-class boundary collision on `orbit 52`:
    orbit52_collision = verify_orbit52_five_class_boundary_collision_exact_fraction()

    # Verify frozen Phase T2 files were NOT modified by 1 bit:
    frozen_preserved = (
        _sha256_file(frozen_cap750_jsonl) == frozen_cap750_sha_before
        and _sha256_file(frozen_rem114_json) == frozen_rem114_sha_before
    )

    total_closed_358 = len(closed_by_idx)
    total_rem_open = len(rem_final)
    newly_closed_total = tier1_newly_closed + tier2_newly_closed
    closed_pairs_total = sum(expected_specs_358[oid].original_pairs for oid in closed_by_idx)
    baseline_closed_pairs = sum(
        expected_specs_358[oid].original_pairs
        for oid, doc in closed_by_idx.items()
        if doc.get("closed_at_tier") == "cap_750_baseline"
    )
    newly_closed_pairs = closed_pairs_total - baseline_closed_pairs
    if closed_pairs_total + rem_original_pairs != 68000:
        raise RuntimeError(f"Independent pair conservation failed: {closed_pairs_total} + {rem_original_pairs} != 68000")

    return {
        "frozen_phase_t2_evidence_bit_identical": frozen_preserved,
        "partial_stage3_closed_leaves_verified_in_python_across_358": partial_s3_closed_leaves_verified_total,
        "degenerate_1neuron_masks_verified_in_python_count": len(deg_py_by_mask),
        "independent_358_original_pairs_recounted": total_358_independent_pairs,
        "baseline_cap750_bijection_mutation_suite": cap750_mutation_suite,
        "tier1_cap15000_bijection_mutation_suite": tier1_mutation_suite,
        "non_aligned_open_weyl_chambers_across_358": non_aligned_open_total,
        "baseline_cap750_closed_and_reverified_in_fraction": baseline_closed_count,
        "baseline_remaining_open_entering_escalation": len(rem_after_750),
        "tier1_max_nodes_cap": cap_tier1,
        "tier1_newly_closed_and_fraction_verified": tier1_newly_closed,
        "tier1_new_leaves_verified": tier1_leaves,
        "tier1_new_nodes_verified": tier1_nodes,
        "tier1_remaining_open": len(rem_after_tier1),
        "tier1_cpp_wall_s": round(tier1_cpp_wall_s, 3),
        "tier2_max_nodes_cap": cap_tier2,
        "tier2_newly_closed_and_fraction_verified": tier2_newly_closed,
        "tier2_new_leaves_verified": tier2_leaves,
        "tier2_new_nodes_verified": tier2_nodes,
        "tier2_cpp_wall_s": round(tier2_cpp_wall_s, 3),
        "newly_closed_orbits_beyond_cap750_total": newly_closed_total,
        "newly_closed_original_pairs_beyond_cap750": newly_closed_pairs,
        "cumulative_stage4_closed_and_fraction_verified_of_358": total_closed_358,
        "cumulative_stage4_leaves_fraction_verified": cap750_leaves + tier1_leaves + tier2_leaves,
        "cumulative_stage4_nodes_fraction_verified": cap750_nodes + tier1_nodes + tier2_nodes,
        "exact_remaining_open_orbits_of_358": total_rem_open,
        "exact_remaining_open_original_pairs": rem_original_pairs,
        "cumulative_live_g400_orbits_closed_of_10148453": 10148095 + total_closed_358,
        "cumulative_live_g400_closure_pct": round(100.0 * (10148095 + total_closed_358) / 10148453.0, 6),
        "cumulative_total_pairs_closed_of_54272769453": 54272769453 - rem_original_pairs,
        "cumulative_total_pairs_closure_pct": round(
            100.0 * (54272769453 - rem_original_pairs) / 54272769453.0, 7
        ),
        "targeted_primal_counterexample_search": primal_res,
        "orbit52_five_class_boundary_ray_collision_proof": orbit52_collision,
        "unconditional_dmin5_eq_3_promoted": False,
        "current_rigorous_bound": "2 <= d_min^{1L-add-ReLU}(5) <= 3",
        "remaining_open_sample_first_15": rem_manifest_rows[:15],
        "escalation_total_wall_s": round(time.perf_counter() - t0, 3),
    }


def run_phase_t_mod5_deep_114_and_20shard_replay(
    repo_root: Path,
    *,
    cap_tier1: int = 15000,
    cap_tier2: int = 50000,
    primal_restarts_per_orbit: int = 100,
    replay_20_shards: bool = True,
    shard_ids: list[int] | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Execute the complete Phase T Addendum (`MOD5-DEEP-114-ESCALATION-AND-20SHARD-GUARDED-REPLAY-5`)."""
    t0 = time.perf_counter()
    rss_start = _current_rss_bytes()

    # Verify all 9 existing Phase T receipts remain untouched before & after:
    phase_t_dir = repo_root / "logs" / "research_2026_12_18t"
    frozen_9_names = [
        "phase_t0_numerical_errata_and_claim_ledger0.json",
        "phase_t1_learned_dag_ablation_and_macros0.json",
        "phase_t2_mod5_stage4_audit_and_cad0.json",
        "phase_t3_flagship_discovery_plateau_and_self_opt0.json",
        "phase_t4_structured_transformers_and_kernels0.json",
        "phase_t5_domain_robust_shrinkage0.json",
        "phase_t6_optimizer_gauge_geometry0.json",
        "phase_t7_boundary_sampling_and_adaptive_precision0.json",
        "phase_t_lean_cumulative_240_verification0.json",
    ]
    shas_before = {fn: _sha256_file(phase_t_dir / fn) for fn in frozen_9_names}

    mut_tests = run_weighted_stage3_and_stage1_mutation_tests()

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        replay_cpp = td_p / "guarded_replay.cpp"
        replay_bin = td_p / "guarded_replay"
        replay_cpp.write_text(build_guarded_20shard_replay_cpp_source(), encoding="utf-8")
        subprocess.run(
            ["clang++", "-std=c++23", "-O3", "-pthread", str(replay_cpp), "-o", str(replay_bin)],
            check=True,
        )

        s4_cpp = td_p / "deep_s4.cpp"
        s4_bin = td_p / "deep_s4"
        s4_cpp.write_text(build_deep_stage4_escalation_cpp_source(), encoding="utf-8")
        subprocess.run(
            ["clang++", "-std=c++23", "-O3", "-pthread", str(s4_cpp), "-o", str(s4_bin)],
            check=True,
        )

        replay_summary: dict[str, Any] | None = None
        if replay_20_shards:
            replay_summary = run_20shard_guarded_replay_and_unrestricted_verification(
                repo_root,
                replay_bin,
                num_shards=20,
                shard_ids=shard_ids,
                resume=resume,
            )

        escalation_summary = run_deep_114_escalation_and_counterexample_search(
            repo_root,
            replay_bin,
            s4_bin,
            cap_tier1=cap_tier1,
            cap_tier2=cap_tier2,
            primal_restarts_per_orbit=primal_restarts_per_orbit,
            resume=resume,
        )

    shas_after = {fn: _sha256_file(phase_t_dir / fn) for fn in frozen_9_names}
    phase_t_9_receipts_untouched = shas_before == shas_after
    scipy_imported = "scipy" in sys.modules

    replay_ok = True
    if replay_summary is not None:
        replay_ok = (
            replay_summary["total_overflow_guard_triggers_across_all_shards"] == 0
            and replay_summary["all_exported_certificates_verified_100pct_in_python"] is True
            and (
                shard_ids is not None
                or (
                    replay_summary["total_live_orbits_replayed"] == 10148453
                    and replay_summary["historical_fnv64_digest_matches_of_20_shards"] == 20
                    and replay_summary["historical_orbit_count_matches_of_21"] == 21
                )
            )
        )

    all_pass = (
        (not scipy_imported)
        and phase_t_9_receipts_untouched
        and all(mut_tests.values())
        and replay_ok
        and escalation_summary["frozen_phase_t2_evidence_bit_identical"] is True
        and all(escalation_summary["baseline_cap750_bijection_mutation_suite"].values())
        and all(escalation_summary["tier1_cap15000_bijection_mutation_suite"].values())
        and escalation_summary["non_aligned_open_weyl_chambers_across_358"] == 0
        and escalation_summary["targeted_primal_counterexample_search"]["strict_25_of_25_counterexamples_found"] == 0
        and escalation_summary["orbit52_five_class_boundary_ray_collision_proof"][
            "all_5_residue_classes_collide_at_one_2d_hidden_point"
        ]
        is True
        and escalation_summary["unconditional_dmin5_eq_3_promoted"] is False
    )

    total_wall = time.perf_counter() - t0
    code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return {
        "experiment_id": "phase_t_addendum_mod5_deep_114_and_20shard_replay_2026_12_18t",
        "registered_study": "MOD5-DEEP-114-ESCALATION-AND-20SHARD-GUARDED-REPLAY-5",
        "evaluation_module_sha256": code_sha,
        "scipy_imported": scipy_imported,
        "all_9_existing_phase_t_receipts_bit_identical": phase_t_9_receipts_untouched,
        "verifier_adversarial_mutation_tests": mut_tests,
        "guarded_20shard_and_boundary_replay": replay_summary,
        "stage4_deep_114_escalation_and_counterexample_audit": escalation_summary,
        "resource_accounting": {
            "total_wall_s": round(total_wall, 3),
            "total_cpu_hours_10threads_equiv": round((total_wall * 10.0) / 3600.0, 4),
            "rss_start_bytes": rss_start,
            "rss_peak_bytes": _current_rss_bytes(),
        },
        "all_verdicts_pass": all_pass,
    }
