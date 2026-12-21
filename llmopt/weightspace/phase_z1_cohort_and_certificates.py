"""Evaluator-owned cohort generator, exact SHA-256 split, and permanent L0 certificates for Phase Z1.

Constructs:
  - `cohort_5v`: ALL simple loopless directed graphs on 5 vertices with fixed root 0,
    all vertices reachable from 0, quotiented by root-preserving isomorphisms (32,404).
  - `cohort_6v_le8`: ALL simple loopless directed graphs on 6 vertices with <= 8 edges,
    fixed root 0, all vertices reachable from 0, quotiented by root-preserving isomorphisms (11,552).

Initial instrument L0:
  - T(L): total walks of length L from root 0 (`e_0^T A^L 1`)
  - R(L): root returns of length L (`(A^L)_{0,0}`)
  - F1(a, d, r) = same_walk_coincidence(L=a+d+r, i=a, j=a+d): walks with w[a] == w[a+d]
  - F2(l1, l2)  = two_walk_endpoint_coincidence(l1, l2): ordered walk pairs with w1[l1] == w2[l2]

Provides:
  - Exact Python-`int` Faddeev-LeVerrier + Fraction monic LCM permanent-indistinguishability proofs.
  - Explicit separation of `INSUFFICIENT_EVIDENCE_FINITE_WINDOW_ONLY` vs
    `IMPOSSIBILITY_PROOF_PERMANENT_L0_INDISTINGUISHABILITY`.
  - Exact 5-vertex family split defined by ascending SHA-256 of compact JSON
    `[[R(k),T(k)] for k in range(10)]` without spaces, holding out the first
    `floor(n_collision_families / 3)` permanent-collision families.
"""

from __future__ import annotations

from collections import defaultdict, deque
from fractions import Fraction
import hashlib
import itertools
import json
from typing import Any

import numpy as np


def _build_perm_tables(n: int) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    out = []
    for p in itertools.permutations(range(1, n)):
        mp = (0,) + p
        inv = [0] * n
        for ni, oi in enumerate(mp):
            inv[oi] = ni
        out.append((mp, tuple(inv)))
    return out


_PERM_CACHE: dict[int, list[tuple[tuple[int, ...], tuple[int, ...]]]] = {}


def _perms_for(n: int) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    if n not in _PERM_CACHE:
        _PERM_CACHE[n] = _build_perm_tables(n)
    return _PERM_CACHE[n]


def canonical_rooted_digraph(g: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    """Canonical representation up to vertex relabeling fixing root 0."""
    n = len(g)
    best: tuple[tuple[int, ...], ...] | None = None
    for mp, inv in _perms_for(n):
        cand = tuple(tuple(sorted(inv[v] for v in g[mp[ni]])) for ni in range(n))
        if best is None or cand < best:
            best = cand
    assert best is not None
    return best


def _canonical_bitmasks(adj: tuple[int, ...], n: int, perm_tables: list[tuple[tuple[int, ...], tuple[int, ...]]]) -> tuple[int, ...]:
    best: tuple[int, ...] | None = None
    for mp, inv in perm_tables:
        cand = tuple(
            sum(1 << inv[v] for v in range(n) if (adj[mp[ni]] >> v) & 1)
            for ni in range(n)
        )
        if best is None or cand < best:
            best = cand
    assert best is not None
    return best


def all_reachable_from_root(g: list[list[int]]) -> bool:
    seen = {0}
    q = deque([0])
    while q:
        u = q.popleft()
        for v in g[u]:
            if v not in seen:
                seen.add(v)
                q.append(v)
    return len(seen) == len(g)


def enumerate_canonical_cohort(n: int, max_edges: int | None = None) -> list[list[list[int]]]:
    """Lossless enumeration of simple loopless root-reachable digraphs up to root-preserving isomorphism."""
    perm_tables = _perms_for(n)
    other = [[v for v in range(n) if v != u] for u in range(n)]
    full_mask = (1 << n) - 1
    seen: set[tuple[int, ...]] = set()
    adj = [0] * n
    edge_cap = n * (n - 1) if max_edges is None else max_edges

    def _dfs(u: int, rem_e: int, max_rch: int) -> None:
        if u == n:
            vis = 1 | adj[0]
            fr = adj[0]
            while fr:
                nxt = 0
                for x in range(1, n):
                    if (fr >> x) & 1:
                        nxt |= adj[x]
                fr = nxt & ~vis
                vis |= nxt
            if vis == full_mask:
                seen.add(_canonical_bitmasks(tuple(adj), n, perm_tables))
            return
        if u > max_rch:
            return
        if rem_e < (n - 1 - max_rch):
            return
        max_r = min(n - 1, rem_e)
        for r in range(max_r + 1):
            for c in itertools.combinations(other[u], r):
                # Lossless symmetry breaking: newly discovered vertices (> max_rch)
                # at row u form the contiguous block max_rch+1 .. max_rch+m.
                new_vs = [v for v in c if v > max_rch]
                if new_vs != list(range(max_rch + 1, max_rch + 1 + len(new_vs))):
                    continue
                adj[u] = sum(1 << v for v in c)
                new_max = max_rch + len(new_vs)
                if new_max == u and u < n - 1:
                    continue
                _dfs(u + 1, rem_e - r, new_max)
        adj[u] = 0

    for k in range(1, min(n, edge_cap + 1)):
        if edge_cap - k < (n - 1 - k):
            continue
        adj[0] = sum(1 << v for v in range(1, 1 + k))
        _dfs(1, edge_cap - k, k)

    graphs: list[list[list[int]]] = []
    for masks in sorted(seen):
        graphs.append([[v for v in range(n) if (masks[u] >> v) & 1] for u in range(n)])
    return graphs


def graph_to_adj_int(g: list[list[int]]) -> list[list[int]]:
    n = len(g)
    a = [[0] * n for _ in range(n)]
    for u, row in enumerate(g):
        for v in row:
            a[u][v] = 1
    return a


def _matmul_int(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    n = len(a)
    out = [[0] * n for _ in range(n)]
    for i in range(n):
        ai = a[i]
        oi = out[i]
        for k in range(n):
            aik = ai[k]
            if aik:
                bk = b[k]
                for j in range(n):
                    oi[j] += aik * bk[j]
    return out


def _matadd_scaled_id_int(a: list[list[int]], c: int) -> list[list[int]]:
    n = len(a)
    out = [list(r) for r in a]
    for i in range(n):
        out[i][i] += c
    return out


def faddeev_leverrier_charpoly_int(adj: list[list[int]]) -> list[int]:
    """Exact monic integer characteristic polynomial `[c_0, ..., c_{n-1}, 1]` (lowest degree first)."""
    n = len(adj)
    coeffs = [0] * (n + 1)
    coeffs[n] = 1
    m_prev = [[0] * n for _ in range(n)]
    for k in range(1, n + 1):
        am = _matmul_int(adj, m_prev)
        m_k = _matadd_scaled_id_int(am, coeffs[n - k + 1])
        am_k = _matmul_int(adj, m_k)
        tr = sum(am_k[i][i] for i in range(n))
        if tr % k != 0:
            raise ArithmeticError(f"Non-integer Faddeev-LeVerrier trace/k: {tr}/{k}")
        coeffs[n - k] = -(tr // k)
        m_prev = m_k
    return coeffs


def _eval_monic_poly_on_matrix_int(poly: list[int], adj: list[list[int]]) -> list[list[int]]:
    n = len(adj)
    res = [[0] * n for _ in range(n)]
    pwr = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    for coef in poly:
        if coef:
            for i in range(n):
                ri = res[i]
                pi = pwr[i]
                for j in range(n):
                    ri[j] += coef * pi[j]
        pwr = _matmul_int(pwr, adj)
    return res


def _poly_trim_frac(p: list[Fraction]) -> list[Fraction]:
    out = list(p)
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def _poly_divmod_frac(a: list[Fraction], b: list[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
    a = _poly_trim_frac(a)
    b = _poly_trim_frac(b)
    if len(b) == 1 and b[0] == 0:
        raise ZeroDivisionError("Polynomial division by zero")
    da, db = len(a) - 1, len(b) - 1
    if da < db:
        return [Fraction(0)], a
    rem = list(a)
    quot = [Fraction(0)] * (da - db + 1)
    lead_b = b[-1]
    for i in range(da - db, -1, -1):
        q = rem[i + db] / lead_b
        quot[i] = q
        if q != 0:
            for j in range(db + 1):
                rem[i + j] -= q * b[j]
    return _poly_trim_frac(quot), _poly_trim_frac(rem)


def _poly_mul_frac(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                out[i + j] += ai * bj
    return _poly_trim_frac(out)


def _poly_gcd_monic_frac(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    a = _poly_trim_frac(a)
    b = _poly_trim_frac(b)
    while not (len(b) == 1 and b[0] == 0):
        _, r = _poly_divmod_frac(a, b)
        a, b = b, r
    lead = a[-1]
    return [c / lead for c in a]


def poly_lcm_monic_int(p: list[int], q: list[int]) -> list[int]:
    """Exact monic integer LCM of two monic integer polynomials via Fraction GCD (Gauss's lemma)."""
    pf = [Fraction(c) for c in p]
    qf = [Fraction(c) for c in q]
    g = _poly_gcd_monic_frac(pf, qf)
    quot, rem = _poly_divmod_frac(qf, g)
    assert len(rem) == 1 and rem[0] == 0
    lcm_f = _poly_mul_frac(pf, quot)
    lead = lcm_f[-1]
    lcm_monic = [c / lead for c in lcm_f]
    out: list[int] = []
    for c in lcm_monic:
        if c.denominator != 1:
            raise ArithmeticError(f"Non-integer monic LCM coefficient: {c}")
        out.append(c.numerator)
    return out


def l0_exact_tables_int(g: list[list[int]], max_d: int) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    """Compute exact Python-int `(p_vec, diag_vec, s_vec)` up to index `max_d` inclusive."""
    n = len(g)
    p_vec = [[0] * n for _ in range(max_d + 1)]
    p_vec[0][0] = 1
    for a in range(max_d):
        pa = p_vec[a]
        pn = p_vec[a + 1]
        for u in range(n):
            val = pa[u]
            if val:
                for v in g[u]:
                    pn[v] += val
    s_vec = [[1] * n]
    for r in range(max_d):
        sr = s_vec[r]
        s_vec.append([sum(sr[v] for v in g[u]) for u in range(n)])
    a_pow = [[[1 if i == j else 0 for j in range(n)] for i in range(n)]]
    for d in range(max_d):
        prev = a_pow[d]
        nxt = [[0] * n for _ in range(n)]
        for i in range(n):
            row_p = prev[i]
            row_n = nxt[i]
            for u in range(n):
                val = row_p[u]
                if val:
                    for v in g[u]:
                        row_n[v] += val
        a_pow.append(nxt)
    diag_vec = [[a_pow[d][u][u] for u in range(n)] for d in range(max_d + 1)]
    return p_vec, diag_vec, s_vec


def rt_family_key(g: list[list[int]]) -> tuple[str, str, list[list[int]]]:
    """Compact JSON array of ten `[R(k), T(k)]` pairs for k=0..9 without spaces, plus SHA-256."""
    n = len(g)
    x = [0] * n
    x[0] = 1
    pairs: list[list[int]] = []
    for _ in range(10):
        pairs.append([x[0], sum(x)])
        nxt = [0] * n
        for u, row in enumerate(g):
            xu = x[u]
            if xu:
                for v in row:
                    nxt[v] += xu
        x = nxt
    rt_json = json.dumps(pairs, separators=(",", ":"))
    rt_sha = hashlib.sha256(rt_json.encode("utf-8")).hexdigest()
    return rt_json, rt_sha, pairs


def fast_l0_bucket_signature(g: list[list[int]], D: int) -> tuple[str, str, bytes]:
    """Fast int64 numpy L0 signature for cohort bucketing (overflow-guarded, re-verified in Python int)."""
    n = len(g)
    a = np.zeros((n, n), dtype=np.int64)
    for u, row in enumerate(g):
        for v in row:
            a[u, v] = 1
    p_arr = np.zeros((D + 1, n), dtype=np.int64)
    p_arr[0, 0] = 1
    s_arr = np.zeros((D + 1, n), dtype=np.int64)
    s_arr[0, :] = 1
    diag_arr = np.zeros((D, n), dtype=np.int64)
    pow_a = np.eye(n, dtype=np.int64)
    for k in range(D):
        diag_arr[k, :] = np.diag(pow_a)
        p_arr[k + 1] = p_arr[k] @ a
        s_arr[k + 1] = a @ s_arr[k]
        pow_a = pow_a @ a
    # Overflow safety check: max(p)*max(diag)*max(s)*n < 2^60
    max_p = int(p_arr.max())
    max_d = int(diag_arr.max())
    max_s = int(s_arr.max())
    if max_p * max_d * max_s * n >= (1 << 60):
        raise OverflowError("fast_l0_bucket_signature approached int64 limit; widen to Python int")
    rt_pairs = [[int(p_arr[k, 0]), int(s_arr[k, 0])] for k in range(10)]
    rt_json = json.dumps(rt_pairs, separators=(",", ":"))
    rt_sha = hashlib.sha256(rt_json.encode("utf-8")).hexdigest()
    # F2(l1, l2) for 1 <= l1 <= l2 <= D
    f2_mat = p_arr[1 : D + 1] @ p_arr[1 : D + 1].T
    iu = np.triu_indices(D)
    f2_vec = f2_mat[iu]
    # F1(a, d, r) for 0 <= a, d, r < D
    f1_tensor = np.einsum("au,du,ru->adr", p_arr[:D], diag_arr[:D], s_arr[:D])
    sig_bytes = f2_vec.tobytes() + f1_tensor.tobytes()
    return rt_json, rt_sha, sig_bytes


def certify_permanent_l0_indistinguishability(g1: list[list[int]], g2: list[list[int]]) -> dict[str, Any]:
    """Exact Python-int certificate proving `g1` and `g2` match ALL L0 measurements forever."""
    c1 = canonical_rooted_digraph(g1)
    c2 = canonical_rooted_digraph(g2)
    if c1 == c2:
        raise ValueError("Graphs are root-isomorphic; not a valid collision pair")
    a1 = graph_to_adj_int(g1)
    a2 = graph_to_adj_int(g2)
    chi1 = faddeev_leverrier_charpoly_int(a1)
    chi2 = faddeev_leverrier_charpoly_int(a2)
    lcm_p = poly_lcm_monic_int(chi1, chi2)
    z1 = _eval_monic_poly_on_matrix_int(lcm_p, a1)
    z2 = _eval_monic_poly_on_matrix_int(lcm_p, a2)
    p_a1_zero = all(x == 0 for r in z1 for x in r)
    p_a2_zero = all(x == 0 for r in z2 for x in r)
    if not (p_a1_zero and p_a2_zero):
        raise AssertionError("LCM polynomial failed to annihilate adjacency matrices")

    d_ord = len(lcm_p) - 1
    p1, diag1, s1 = l0_exact_tables_int(g1, d_ord)
    p2, diag2, s2 = l0_exact_tables_int(g2, d_ord)
    n1, n2 = len(g1), len(g2)

    f1_ok = True
    f1_count = 0
    for a in range(d_ord):
        pa1, pa2 = p1[a], p2[a]
        for d in range(d_ord):
            da1, da2 = diag1[d], diag2[d]
            for r in range(d_ord):
                sr1, sr2 = s1[r], s2[r]
                v1 = sum(pa1[u] * da1[u] * sr1[u] for u in range(n1))
                v2 = sum(pa2[u] * da2[u] * sr2[u] for u in range(n2))
                f1_count += 1
                if v1 != v2:
                    f1_ok = False
                    break
            if not f1_ok:
                break
        if not f1_ok:
            break

    f2_ok = True
    f2_count = 0
    for l1 in range(1, d_ord + 1):
        pl1_1, pl1_2 = p1[l1], p2[l1]
        for l2 in range(l1, d_ord + 1):
            pl2_1, pl2_2 = p1[l2], p2[l2]
            v1 = sum(pl1_1[u] * pl2_1[u] for u in range(n1))
            v2 = sum(pl1_2[u] * pl2_2[u] for u in range(n2))
            f2_count += 1
            if v1 != v2:
                f2_ok = False
                break
        if not f2_ok:
            break

    if not (f1_ok and f2_ok):
        raise ValueError("Graphs are NOT permanently L0-indistinguishable")

    e1 = sum(len(r) for r in g1)
    e2 = sum(len(r) for r in g2)
    return {
        "proof_class": "IMPOSSIBILITY_PROOF_PERMANENT_L0_INDISTINGUISHABILITY",
        "non_isomorphic_rooted": True,
        "g1_n": n1,
        "g2_n": n2,
        "g1_edges": e1,
        "g2_edges": e2,
        "cross_edge_count": e1 != e2,
        "charpoly_1": chi1,
        "charpoly_2": chi2,
        "lcm_poly_int": lcm_p,
        "lcm_degree": d_ord,
        "P_A1_zero": p_a1_zero,
        "P_A2_zero": p_a2_zero,
        "f1_base_grid_checked": f1_count,
        "f2_base_grid_checked": f2_count,
        "all_checks_exact_int": True,
        "proof_basis_note": (
            "By Cayley-Hamilton, P(A1)=0 and P(A2)=0 imply every axis of F1(a,d,r) and F2(l1,l2) "
            "satisfies the same linear recurrence of order deg(P). Exact equality on 0<=a,d,r<deg(P) "
            "(which contains R(L)=F1(0,L,0) and T(L)=F1(0,0,L)) and 1<=l1<=l2<=deg(P) proves "
            "unconditional equality for ALL nonnegative walk lengths forever."
        ),
    }


def classify_l0_evidence(
    g1: list[list[int]],
    g2: list[list[int]],
    obs_window_L: int,
    *,
    known_vertex_upper_bound: int | None = None,
) -> dict[str, Any]:
    """Explicitly distinguish `SEPARATED_BY_L0`, `INSUFFICIENT_EVIDENCE_FINITE_WINDOW_ONLY`, and `IMPOSSIBILITY_PROOF`."""
    n1, n2 = len(g1), len(g2)
    p1, d1, s1 = l0_exact_tables_int(g1, obs_window_L)
    p2, d2, s2 = l0_exact_tables_int(g2, obs_window_L)
    # Check all L0 queries observable within total walk length <= obs_window_L
    for L in range(obs_window_L + 1):
        for i in range(L + 1):
            for j in range(i, L + 1):
                a, d, r = i, j - i, L - j
                v1 = sum(p1[a][u] * d1[d][u] * s1[r][u] for u in range(n1))
                v2 = sum(p2[a][u] * d2[d][u] * s2[r][u] for u in range(n2))
                if v1 != v2:
                    return {
                        "status": "SEPARATED_BY_L0",
                        "obs_window_L": obs_window_L,
                        "witness": {"kind": "F1_same_walk_coincidence", "L": L, "i": i, "j": j, "v1": v1, "v2": v2},
                    }
    for l1 in range(1, obs_window_L + 1):
        for l2 in range(l1, obs_window_L + 1):
            v1 = sum(p1[l1][u] * p1[l2][u] for u in range(n1))
            v2 = sum(p2[l1][u] * p2[l2][u] for u in range(n2))
            if v1 != v2:
                return {
                    "status": "SEPARATED_BY_L0",
                    "obs_window_L": obs_window_L,
                    "witness": {"kind": "F2_two_walk_endpoint", "l1": l1, "l2": l2, "v1": v1, "v2": v2},
                }
    if known_vertex_upper_bound is None:
        return {
            "status": "INSUFFICIENT_EVIDENCE_FINITE_WINDOW_ONLY",
            "reason": "NO_VERTEX_BOUND_SUPPLIED",
            "obs_window_L": obs_window_L,
        }
    req_L = 3 * (2 * known_vertex_upper_bound - 1)
    if obs_window_L < req_L:
        return {
            "status": "INSUFFICIENT_EVIDENCE_FINITE_WINDOW_ONLY",
            "reason": "OBSERVED_WINDOW_BELOW_3X_JOINT_ORDER_BOUND",
            "obs_window_L": obs_window_L,
            "required_window_L_without_matrix_access": req_L,
        }
    cert = certify_permanent_l0_indistinguishability(g1, g2)
    return {
        "status": cert["proof_class"],
        "obs_window_L": obs_window_L,
        "certificate": cert,
    }


def _find_l0_separating_len(g1: list[list[int]], g2: list[list[int]], max_L: int = 6) -> int | None:
    res = classify_l0_evidence(g1, g2, max_L, known_vertex_upper_bound=None)
    if res["status"] == "SEPARATED_BY_L0":
        w = res["witness"]
        return int(w["L"]) if w["kind"] == "F1_same_walk_coincidence" else int(w["l2"])
    return None


def build_5v_cohort_and_split() -> dict[str, Any]:
    """Enumerate all 32,404 canonical 5v graphs and construct the exact SHA-256 [R,T]_{0..9} family split."""
    graphs = enumerate_canonical_cohort(5, max_edges=None)
    assert len(graphs) == 32404, f"Expected 32,404 canonical 5v graphs, got {len(graphs)}"
    rt_buckets: dict[str, list[int]] = defaultdict(list)
    rt_sha_map: dict[str, str] = {}
    full_buckets: dict[tuple[str, bytes], list[int]] = defaultdict(list)
    for idx, g in enumerate(graphs):
        rt_json, rt_sha, sig_bytes = fast_l0_bucket_signature(g, D=10)
        rt_buckets[rt_json].append(idx)
        rt_sha_map[rt_json] = rt_sha
        full_buckets[(rt_json, sig_bytes)].append(idx)

    # Identify all permanent full-L0 collision classes (verified exact via Python int!).
    coll_classes_by_rt: dict[str, list[list[int]]] = defaultdict(list)
    for (rt_json, _), idxs in full_buckets.items():
        if len(idxs) > 1:
            # Verify against exact Python-int certification to guard against any bucket artifact
            base_g = graphs[idxs[0]]
            subgroups: list[list[int]] = [[idxs[0]]]
            for other_i in idxs[1:]:
                matched = False
                for sg in subgroups:
                    try:
                        certify_permanent_l0_indistinguishability(graphs[sg[0]], graphs[other_i])
                        sg.append(other_i)
                        matched = True
                        break
                    except ValueError:
                        continue
                if not matched:
                    subgroups.append([other_i])
            for sg in subgroups:
                if len(sg) > 1:
                    coll_classes_by_rt[rt_json].append(sg)
            _ = base_g

    coll_fams_sorted = sorted(coll_classes_by_rt.keys(), key=lambda s: rt_sha_map[s])
    n_coll_fams = len(coll_fams_sorted)
    assert n_coll_fams == 138, f"Expected 138 5v collision families, got {n_coll_fams}"
    n_holdout = n_coll_fams // 3
    holdout_fams = set(coll_fams_sorted[:n_holdout])
    train_fams = set(coll_fams_sorted[n_holdout:])
    assert holdout_fams.isdisjoint(train_fams)

    # Select 24 deterministic [R,T]-ambiguous families that have NO permanent L0 collision
    # and DO separate under L0 within length <= 6 (for `ctrl_old_question_suffices`).
    non_coll_rt_candidates = sorted(
        (rt_j for rt_j, idxs in rt_buckets.items() if len(idxs) >= 2 and rt_j not in coll_classes_by_rt),
        key=lambda s: rt_sha_map[s],
    )
    old_suff_fams: list[dict[str, Any]] = []
    for rt_j in non_coll_rt_candidates:
        idxs = rt_buckets[rt_j]
        if len(idxs) != 2:
            continue
        sep_L = _find_l0_separating_len(graphs[idxs[0]], graphs[idxs[1]], max_L=6)
        if sep_L is not None:
            old_suff_fams.append({"rt_json": rt_j, "rt_sha256": rt_sha_map[rt_j], "indices": idxs, "sep_L": sep_L})
            if len(old_suff_fams) >= 24:
                break
    assert len(old_suff_fams) == 24
    ctrl_old_holdout = old_suff_fams[:8]
    ctrl_old_train = old_suff_fams[8:]

    # Also locate 2 shallow-window finite-agreement witnesses (agree on L<=3 or L<=4, diverge at L=4 or L=5).
    shallow_witnesses: list[dict[str, Any]] = []
    for rt_j in non_coll_rt_candidates:
        idxs = rt_buckets[rt_j]
        if len(idxs) < 2:
            continue
        ev3 = classify_l0_evidence(graphs[idxs[0]], graphs[idxs[1]], obs_window_L=3, known_vertex_upper_bound=5)
        if ev3["status"] == "INSUFFICIENT_EVIDENCE_FINITE_WINDOW_ONLY":
            ev6 = classify_l0_evidence(graphs[idxs[0]], graphs[idxs[1]], obs_window_L=6, known_vertex_upper_bound=5)
            if ev6["status"] == "SEPARATED_BY_L0":
                shallow_witnesses.append(
                    {
                        "g1": graphs[idxs[0]],
                        "g2": graphs[idxs[1]],
                        "at_L3": ev3,
                        "at_L6": ev6,
                    }
                )
                if len(shallow_witnesses) >= 2:
                    break

    # Verify zero graph overlap across train vs holdout!
    train_graph_ids = {i for rt_j in train_fams for i in rt_buckets[rt_j]}
    holdout_graph_ids = {i for rt_j in holdout_fams for i in rt_buckets[rt_j]}
    assert train_graph_ids.isdisjoint(holdout_graph_ids)

    return {
        "n_graphs_5v": len(graphs),
        "n_rt_families_total": len(rt_buckets),
        "n_rt_families_with_ge2_graphs": sum(1 for v in rt_buckets.values() if len(v) > 1),
        "n_collision_families": n_coll_fams,
        "n_holdout_families": n_holdout,
        "n_train_families": n_coll_fams - n_holdout,
        "graphs": graphs,
        "rt_sha_map": rt_sha_map,
        "coll_classes_by_rt": dict(coll_classes_by_rt),
        "coll_fams_sorted": coll_fams_sorted,
        "holdout_fams": sorted(holdout_fams, key=lambda s: rt_sha_map[s]),
        "train_fams": sorted(train_fams, key=lambda s: rt_sha_map[s]),
        "ctrl_old_train": ctrl_old_train,
        "ctrl_old_holdout": ctrl_old_holdout,
        "shallow_window_witnesses": shallow_witnesses,
    }


def build_6v_le8_cohort() -> dict[str, Any]:
    """Enumerate all 11,552 canonical 6v graphs with <= 8 edges and extract all permanent L0 collision classes."""
    graphs = enumerate_canonical_cohort(6, max_edges=8)
    assert len(graphs) == 11552, f"Expected 11,552 canonical 6v<=8 graphs, got {len(graphs)}"
    rt_buckets: dict[str, list[int]] = defaultdict(list)
    rt_sha_map: dict[str, str] = {}
    full_buckets: dict[tuple[str, bytes], list[int]] = defaultdict(list)
    for idx, g in enumerate(graphs):
        rt_json, rt_sha, sig_bytes = fast_l0_bucket_signature(g, D=12)
        rt_buckets[rt_json].append(idx)
        rt_sha_map[rt_json] = rt_sha
        full_buckets[(rt_json, sig_bytes)].append(idx)

    coll_classes: list[dict[str, Any]] = []
    for (rt_json, _), idxs in sorted(full_buckets.items(), key=lambda kv: rt_sha_map[kv[0][0]]):
        if len(idxs) <= 1:
            continue
        subgroups: list[list[int]] = [[idxs[0]]]
        for other_i in idxs[1:]:
            matched = False
            for sg in subgroups:
                try:
                    certify_permanent_l0_indistinguishability(graphs[sg[0]], graphs[other_i])
                    sg.append(other_i)
                    matched = True
                    break
                except ValueError:
                    continue
            if not matched:
                subgroups.append([other_i])
        for sg in subgroups:
            if len(sg) > 1:
                coll_classes.append(
                    {
                        "rt_json": rt_json,
                        "rt_sha256": rt_sha_map[rt_json],
                        "graph_indices": sg,
                        "graphs": [graphs[i] for i in sg],
                        "edge_counts": [sum(len(r) for r in graphs[i]) for i in sg],
                    }
                )
    return {
        "n_graphs_6v_le8": len(graphs),
        "n_rt_families_total": len(rt_buckets),
        "n_collision_classes": len(coll_classes),
        "n_collision_graphs": sum(len(c["graph_indices"]) for c in coll_classes),
        "collision_classes": coll_classes,
    }
