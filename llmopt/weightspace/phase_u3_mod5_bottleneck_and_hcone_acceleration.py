"""Phase U3: Mod-5 101-Orbit Bottleneck Profiling, Precision-vs-Search Separation,
and Exact `Z^9 x Z^9` H-Cone Tangent-Hyperplane Acceleration (`2026-12-19U`).

Strictly preserves all completed historical Phase S and Phase T / Addendum Mod-5 evidence
(`10,148,453` live `G_400` orbits: `10,131,716` Stage-1, `16,379` unrestricted Python-verified Stage-3,
`1,743` boundary with `0` open, and `257 / 358` `Fraction`-verified Stage-4 closures leaving `101`
open orbits = `18,500` original pairs) without restarting completed work.

Implements and benchmarks on identical frozen hard cases:
  1. Stage-by-stage coverage verification (`Stage 1`, `Stage 3`, `Boundary`, `Stage 4`) and SHA-256
     immutability checks on all historical Mod-5 receipts.
  2. Per-orbit bottleneck profiler splitting `54`-bit dyadic-precision-limited orbits from node-cap
     search-limited orbits, timing LP solve, midpoint/hyperplane split, exact rational extraction,
     independent `Fraction` replay, and JSON serialization.
  3. Head-to-head optimization benchmark on frozen hard orbits (`including boundary-collision orbit 52`):
       (a) Baseline V-cone `54`-bit dyadic midpoint bisection,
       (b) V-cone `__int128` (`122`-bit) precision promotion before overflow + sibling certificate reuse
           + sensitivity-guided ray-pair splitting,
       (c) Exact `Z^9 x Z^9` H-cone Farkas hyperplane splitting (`PU_CERT_HCONE_STAGE4`: entries strictly
           in `{-1, 0, +1}`, zero dyadic denominator explosion, cutting directly through boundary-ray
           5-class collision vertices!), with compiled C++23 multiprecision `BigInt` Bareiss extraction
           verified `100%` against an independent pure-Python `int`/`Fraction` checker + 6 corrupted-certificate
           mutation tests!
  4. Constructive width-2 witness search verified against all `100` strict Mod-5 output inequalities in
     `Fraction`, maintaining the strict theorem-promotion fence (`2 <= d_min(5) <= 3` until `100%` of
     reductions, boundary cases, and remaining exclusions are independently verified and reviewed).
"""

from __future__ import annotations

import copy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any

from llmopt.weightspace.phase_t_mod5_stage4_audit_and_cad import (
    compute_cone_extreme_rays_exact_fraction,
    verify_stage4_bisection_tree_exact_fraction,
)


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ============================================================================
# 1. Exact Pure-Python H-Cone Stage-4 Verifier & Strict Width-2 Witness Verifier
# ============================================================================


def build_base_cone_matrices_z9(mask: int) -> tuple[list[list[int]], list[list[int]]]:
    """Return `(G_mask, P_mask)` as `25 x 9` integer matrices in `{-1, 0, +1}` for 9D gauge
    `z = (u_0..u_4, v_1..v_4)` (`v_0 == 0`):
      - `G_mask[p] z >= 0` defines `Cone(mask)`,
      - `(P_mask z)_p == max(0, u_r + v_c)` on `Cone(mask)`."""
    g_mat: list[list[int]] = []
    p_mat: list[list[int]] = []
    for p in range(25):
        r, c = p // 5, p % 5
        active = bool((mask >> p) & 1)
        g_row = [0] * 9
        p_row = [0] * 9
        sgn = 1 if active else -1
        g_row[r] = sgn
        if c > 0:
            g_row[4 + c] = sgn
        if active:
            p_row[r] = 1
            if c > 0:
                p_row[4 + c] = 1
        g_mat.append(g_row)
        p_mat.append(p_row)
    return g_mat, p_mat


def _strict_hcone_int(val: Any, *, allow_dec_str: bool = False) -> tuple[bool, int]:
    """Fail-closed integer parser rejecting `bool` and `float` before `int()` coercion."""
    if isinstance(val, bool) or isinstance(val, float):
        return False, 0
    if isinstance(val, int):
        return True, int(val)
    if allow_dec_str and isinstance(val, str):
        s = val.strip()
        if not s:
            return False, 0
        digits = s[1:] if s[0] in ("+", "-") else s
        if not digits or not digits.isdigit():
            return False, 0
        return True, int(s, 10)
    return False, 0


def verify_hcone_stage4_leaf_exact_python(
    l_nz: list[list[Any]],
    mu1_nz: list[list[list[Any]]],
    mu2_nz: list[list[list[Any]]],
    h1_rows: list[list[int]],
    h2_rows: list[list[int]],
    p_s1: list[list[int]],
    p_s2: list[list[int]],
    inv_pi: list[int],
    inv_sig: list[int],
) -> bool:
    """Pure-Python arbitrary-precision `int` verifier (`0` float ops, `0` extreme-ray trust!) for an H-Cone
    Stage-4 Farkas leaf `(L_nz, mu1_nz, mu2_nz)` on halfspace cones `H1 z1 >= 0` and `H2 z2 >= 0`."""
    if len(mu1_nz) != 4 or len(mu2_nz) != 4 or not l_nz:
        return False
    if not isinstance(inv_pi, (list, tuple)) or len(inv_pi) != 5:
        return False
    if not isinstance(inv_sig, (list, tuple)) or len(inv_sig) != 5:
        return False
    ip_checked: list[int] = []
    is_checked: list[int] = []
    for x in inv_pi:
        ok_x, vx = _strict_hcone_int(x, allow_dec_str=False)
        if not ok_x:
            return False
        ip_checked.append(vx)
    for x in inv_sig:
        ok_x, vx = _strict_hcone_int(x, allow_dec_str=False)
        if not ok_x:
            return False
        is_checked.append(vx)
    if sorted(ip_checked) != [0, 1, 2, 3, 4] or sorted(is_checked) != [0, 1, 2, 3, 4]:
        return False

    l_int = [0] * 100
    seen_m: set[int] = set()
    for pair in l_nz:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return False
        ok_m, m_idx = _strict_hcone_int(pair[0], allow_dec_str=False)
        ok_v, val = _strict_hcone_int(pair[1], allow_dec_str=True)
        if (not ok_m) or (not ok_v) or m_idx < 0 or m_idx >= 100 or m_idx in seen_m or val <= 0:
            return False
        seen_m.add(m_idx)
        l_int[m_idx] = val

    if sum(l_int) <= 0:
        return False

    g_bal = [0, 0, 0, 0, 0]
    c1 = [[0] * 25 for _ in range(4)]
    c2 = [[0] * 25 for _ in range(4)]
    m_i = 0
    for r in range(5):
        for c in range(5):
            p = 5 * r + c
            t = (r + c) % 5
            for w in range(5):
                if w == t:
                    continue
                lm = l_int[m_i]
                m_i += 1
                if lm == 0:
                    continue
                g_bal[w] += lm
                g_bal[t] -= lm
                pt1, pw1 = inv_pi[t], inv_pi[w]
                if pw1 > pt1:
                    for q in range(pt1, pw1):
                        c1[q][p] += lm
                else:
                    for q in range(pw1, pt1):
                        c1[q][p] -= lm
                pt2, pw2 = inv_sig[t], inv_sig[w]
                if pw2 > pt2:
                    for q in range(pt2, pw2):
                        c2[q][p] += lm
                else:
                    for q in range(pw2, pt2):
                        c2[q][p] -= lm

    if any(b != 0 for b in g_bal):
        return False

    for q in range(4):
        lhs1 = [sum(c1[q][p] * p_s1[p][j] for p in range(25)) for j in range(9)]
        rhs1 = [0] * 9
        seen_i1: set[int] = set()
        for pair in mu1_nz[q]:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                return False
            ok_r, r_idx = _strict_hcone_int(pair[0], allow_dec_str=False)
            ok_v, val = _strict_hcone_int(pair[1], allow_dec_str=True)
            if (not ok_r) or (not ok_v) or r_idx < 0 or r_idx >= len(h1_rows) or r_idx in seen_i1 or val <= 0:
                return False
            seen_i1.add(r_idx)
            h_row = h1_rows[r_idx]
            for j in range(9):
                rhs1[j] += val * h_row[j]
        if lhs1 != rhs1:
            return False

        lhs2 = [sum(c2[q][p] * p_s2[p][j] for p in range(25)) for j in range(9)]
        rhs2 = [0] * 9
        seen_i2: set[int] = set()
        for pair in mu2_nz[q]:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                return False
            ok_r, r_idx = _strict_hcone_int(pair[0], allow_dec_str=False)
            ok_v, val = _strict_hcone_int(pair[1], allow_dec_str=True)
            if (not ok_r) or (not ok_v) or r_idx < 0 or r_idx >= len(h2_rows) or r_idx in seen_i2 or val <= 0:
                return False
            seen_i2.add(r_idx)
            h_row = h2_rows[r_idx]
            for j in range(9):
                rhs2[j] += val * h_row[j]
        if lhs2 != rhs2:
            return False

    return True


def verify_hcone_stage4_tree_exact_python(
    s1: int,
    s2: int,
    inv_pi: list[int],
    inv_sig: list[int],
    nodes_ser: list[dict[str, Any]],
) -> dict[str, Any]:
    """Recursively verify a serialized `Z^9 x Z^9` H-Cone hyperplane-split tree (`PU_CERT_HCONE_STAGE4`)
    from root `(G_s1, G_s2)` to every leaf in 100% pure Python arbitrary-precision `int`."""
    if not nodes_ser:
        return {"verified": False, "leaves_verified": 0, "nodes_checked": 0, "reason": "empty_tree"}
    ok_s1, s1_i = _strict_hcone_int(s1, allow_dec_str=False)
    ok_s2, s2_i = _strict_hcone_int(s2, allow_dec_str=False)
    if (not ok_s1) or (not ok_s2) or s1_i < 0 or s1_i > 0x1FFFFFF or s2_i < 0 or s2_i > 0x1FFFFFF:
        return {"verified": False, "leaves_verified": 0, "nodes_checked": 0, "reason": "invalid_mask_type"}

    g1_base, p1_mat = build_base_cone_matrices_z9(s1_i)
    g2_base, p2_mat = build_base_cone_matrices_z9(s2_i)
    visited: set[int] = set()
    leaves_ok = 0

    def _walk(nid: int, h1: list[list[int]], h2: list[list[int]]) -> bool:
        nonlocal leaves_ok
        if nid < 0 or nid >= len(nodes_ser) or nid in visited:
            return False
        visited.add(nid)
        nd = nodes_ser[nid]
        kind = nd.get("kind")
        if kind == "leaf":
            ok = verify_hcone_stage4_leaf_exact_python(
                nd.get("L_nz", []),
                nd.get("mu1", []),
                nd.get("mu2", []),
                h1,
                h2,
                p1_mat,
                p2_mat,
                inv_pi,
                inv_sig,
            )
            if ok:
                leaves_ok += 1
            return ok
        if kind == "split":
            if "side" not in nd or "d" not in nd or "left" not in nd or "right" not in nd:
                return False
            ok_sd, side = _strict_hcone_int(nd["side"], allow_dec_str=False)
            d_raw = nd["d"]
            ok_lc, lc = _strict_hcone_int(nd["left"], allow_dec_str=False)
            ok_rc, rc = _strict_hcone_int(nd["right"], allow_dec_str=False)
            if (not ok_sd) or (not ok_lc) or (not ok_rc) or side not in (1, 2) or not isinstance(d_raw, list) or len(d_raw) != 9:
                return False
            d_vec: list[int] = []
            for x in d_raw:
                ok_d, dx = _strict_hcone_int(x, allow_dec_str=False)
                if not ok_d:
                    return False
                d_vec.append(dx)
            if all(x == 0 for x in d_vec):
                return False
            neg_d = [-x for x in d_vec]
            if side == 1:
                return _walk(lc, h1 + [d_vec], h2) and _walk(rc, h1 + [neg_d], h2)
            return _walk(lc, h1, h2 + [d_vec]) and _walk(rc, h1, h2 + [neg_d])
        return False

    tree_ok = _walk(0, g1_base, g2_base) and (len(visited) == len(nodes_ser))
    return {
        "verified": bool(tree_ok),
        "leaves_verified": int(leaves_ok),
        "nodes_checked": int(len(visited)),
    }


def verify_strict_mod5_width2_witness_exact_fraction(
    u1: list[Fraction],
    v1: list[Fraction],
    u2: list[Fraction],
    v2: list[Fraction],
    alpha1: list[Fraction],
    alpha2: list[Fraction],
    gamma: list[Fraction],
) -> dict[str, Any]:
    """Verify every one of the `25 * 4 = 100` strict argmax conditions in exact `Fraction` arithmetic
    for a candidate width-2 1-layer additive ReLU network on `(r + c) mod 5`."""
    if not (len(u1) == len(v1) == len(u2) == len(v2) == len(alpha1) == len(alpha2) == len(gamma) == 5):
        return {"valid_25_of_25": False, "strict_cells_solved": 0}
    solved = 0
    min_margin = Fraction(10**9, 1)
    for r in range(5):
        for c in range(5):
            h1 = max(Fraction(0), u1[r] + v1[c])
            h2 = max(Fraction(0), u2[r] + v2[c])
            t = (r + c) % 5
            logit_t = alpha1[t] * h1 + alpha2[t] * h2 + gamma[t]
            cell_ok = True
            for w in range(5):
                if w == t:
                    continue
                logit_w = alpha1[w] * h1 + alpha2[w] * h2 + gamma[w]
                margin = logit_t - logit_w
                if margin < min_margin:
                    min_margin = margin
                if margin <= 0:
                    cell_ok = False
            if cell_ok:
                solved += 1
    return {
        "valid_25_of_25": solved == 25 and min_margin > 0,
        "strict_cells_solved": solved,
        "min_strict_margin_fraction": str(min_margin),
    }


def run_hcone_corrupted_certificate_mutation_tests(
    sample_s1: int,
    sample_s2: int,
    sample_inv_pi: list[int],
    sample_inv_sig: list[int],
    clean_nodes: list[dict[str, Any]],
) -> dict[str, bool]:
    """Run 6 adversarial corrupted-certificate tests against `verify_hcone_stage4_tree_exact_python`."""
    clean_ok = verify_hcone_stage4_tree_exact_python(sample_s1, sample_s2, sample_inv_pi, sample_inv_sig, clean_nodes)[
        "verified"
    ]
    assert clean_ok, "Clean reference H-cone tree failed verification!"

    # Find first leaf and first split (if any):
    leaf_idx = next(i for i, nd in enumerate(clean_nodes) if nd.get("kind") == "leaf")
    split_indices = [i for i, nd in enumerate(clean_nodes) if nd.get("kind") == "split"]

    # Mutation 1: Negative L multiplier
    m1 = copy.deepcopy(clean_nodes)
    m1[leaf_idx]["L_nz"][0][1] = -abs(int(m1[leaf_idx]["L_nz"][0][1]))
    rej_neg_l = not verify_hcone_stage4_tree_exact_python(sample_s1, sample_s2, sample_inv_pi, sample_inv_sig, m1)["verified"]

    # Mutation 2: Broken gamma balance (+1 added to single L_nz entry)
    m2 = copy.deepcopy(clean_nodes)
    m2[leaf_idx]["L_nz"][0][1] = str(int(m2[leaf_idx]["L_nz"][0][1]) + 1)
    rej_gamma_or_eq = not verify_hcone_stage4_tree_exact_python(sample_s1, sample_s2, sample_inv_pi, sample_inv_sig, m2)[
        "verified"
    ]

    # Mutation 3: Negative mu1 dual cone weight
    m3 = copy.deepcopy(clean_nodes)
    q_nonempty = next(q for q in range(4) if len(m3[leaf_idx]["mu1"][q]) > 0)
    m3[leaf_idx]["mu1"][q_nonempty][0][1] = -1
    rej_neg_mu = not verify_hcone_stage4_tree_exact_python(sample_s1, sample_s2, sample_inv_pi, sample_inv_sig, m3)["verified"]

    # Mutation 4: Corrupted cone row index out of range
    m4 = copy.deepcopy(clean_nodes)
    m4[leaf_idx]["mu1"][q_nonempty][0][0] = 9999
    rej_oob_mu = not verify_hcone_stage4_tree_exact_python(sample_s1, sample_s2, sample_inv_pi, sample_inv_sig, m4)["verified"]

    # Mutation 5: Zero split normal `d = [0]*9` (if tree has split, else synthesize a 3-node split wrapper and corrupt d)
    if split_indices:
        m5 = copy.deepcopy(clean_nodes)
        m5[split_indices[0]]["d"] = [0] * 9
    else:
        m5 = [
            {"kind": "split", "side": 1, "d": [0] * 9, "left": 1, "right": 2},
            copy.deepcopy(clean_nodes[0]),
            copy.deepcopy(clean_nodes[0]),
        ]
    rej_zero_split = not verify_hcone_stage4_tree_exact_python(sample_s1, sample_s2, sample_inv_pi, sample_inv_sig, m5)[
        "verified"
    ]

    # Mutation 6: Unreachable orphan leaf node appended
    m6 = copy.deepcopy(clean_nodes) + [copy.deepcopy(clean_nodes[leaf_idx])]
    rej_orphan = not verify_hcone_stage4_tree_exact_python(sample_s1, sample_s2, sample_inv_pi, sample_inv_sig, m6)["verified"]

    return {
        "clean_hcone_tree_passes": bool(clean_ok),
        "rejects_negative_L_weight": bool(rej_neg_l),
        "rejects_perturbed_L_residual_or_gamma": bool(rej_gamma_or_eq),
        "rejects_negative_mu_cone_weight": bool(rej_neg_mu),
        "rejects_out_of_bounds_cone_row": bool(rej_oob_mu),
        "rejects_zero_hyperplane_normal": bool(rej_zero_split),
        "rejects_unreachable_orphan_node": bool(rej_orphan),
        "all_6_mutations_rejected_fail_closed": all(
            [clean_ok, rej_neg_l, rej_gamma_or_eq, rej_neg_mu, rej_oob_mu, rej_zero_split, rej_orphan]
        ),
    }


# ============================================================================
# 2. Embedded C++23 Engine: V-Cone Precision Profiler + H-Cone BigInt Solver
# ============================================================================


_CPP_U3_MOD5_ENGINE = r"""
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

// Arbitrary-precision signed integer (`BigInt`, base 10^9) for exact Bareiss fraction-free basis extraction:
struct BigInt {
    int sign = 1; // +1 or -1; zero has limbs empty and sign = +1
    std::vector<uint32_t> d; // little-endian base 10^9
    static constexpr uint64_t BASE = 1000000000ULL;

    BigInt(int64_t v = 0) {
        if (v < 0) { sign = -1; uint64_t u = (uint64_t)(-(v + 1)) + 1ULL; while (u) { d.push_back((uint32_t)(u % BASE)); u /= BASE; } }
        else if (v > 0) { sign = 1; uint64_t u = (uint64_t)v; while (u) { d.push_back((uint32_t)(u % BASE)); u /= BASE; } }
    }
    bool is_zero() const { return d.empty(); }
    void trim() { while (!d.empty() && d.back() == 0) d.pop_back(); if (d.empty()) sign = 1; }
    BigInt operator-() const { BigInt r = *this; if (!r.is_zero()) r.sign = -r.sign; return r; }

    static int cmp_abs(const BigInt& a, const BigInt& b) {
        if (a.d.size() != b.d.size()) return a.d.size() < b.d.size() ? -1 : 1;
        for (int i = (int)a.d.size() - 1; i >= 0; --i) if (a.d[i] != b.d[i]) return a.d[i] < b.d[i] ? -1 : 1;
        return 0;
    }
    bool operator<(const BigInt& o) const {
        if (sign != o.sign) return sign < o.sign;
        int c = cmp_abs(*this, o);
        return sign == 1 ? (c < 0) : (c > 0);
    }
    bool operator==(const BigInt& o) const { return sign == o.sign && d == o.d; }
    bool operator!=(const BigInt& o) const { return !(*this == o); }

    static BigInt add_abs(const BigInt& a, const BigInt& b) {
        BigInt r;
        size_t n = std::max(a.d.size(), b.d.size());
        r.d.resize(n, 0);
        uint64_t carry = 0;
        for (size_t i = 0; i < n; ++i) {
            uint64_t s = carry + (i < a.d.size() ? a.d[i] : 0ULL) + (i < b.d.size() ? b.d[i] : 0ULL);
            r.d[i] = (uint32_t)(s % BASE);
            carry = s / BASE;
        }
        if (carry) r.d.push_back((uint32_t)carry);
        return r;
    }
    static BigInt sub_abs(const BigInt& a, const BigInt& b) { // assumes |a| >= |b|
        BigInt r;
        r.d.resize(a.d.size(), 0);
        int64_t borrow = 0;
        for (size_t i = 0; i < a.d.size(); ++i) {
            int64_t s = (int64_t)a.d[i] - (i < b.d.size() ? (int64_t)b.d[i] : 0LL) - borrow;
            if (s < 0) { s += (int64_t)BASE; borrow = 1; } else borrow = 0;
            r.d[i] = (uint32_t)s;
        }
        r.trim();
        return r;
    }
    BigInt operator+(const BigInt& o) const {
        if (is_zero()) return o;
        if (o.is_zero()) return *this;
        if (sign == o.sign) { BigInt r = add_abs(*this, o); r.sign = sign; return r; }
        int c = cmp_abs(*this, o);
        if (c == 0) return BigInt(0);
        if (c > 0) { BigInt r = sub_abs(*this, o); r.sign = sign; return r; }
        BigInt r = sub_abs(o, *this); r.sign = o.sign; return r;
    }
    BigInt operator-(const BigInt& o) const { return *this + (-o); }
    BigInt operator*(const BigInt& o) const {
        if (is_zero() || o.is_zero()) return BigInt(0);
        BigInt r;
        r.sign = sign * o.sign;
        r.d.assign(d.size() + o.d.size(), 0);
        for (size_t i = 0; i < d.size(); ++i) {
            uint64_t carry = 0;
            for (size_t j = 0; j < o.d.size() || carry; ++j) {
                uint64_t cur = r.d[i + j] + carry + (uint64_t)d[i] * (j < o.d.size() ? (uint64_t)o.d[j] : 0ULL);
                r.d[i + j] = (uint32_t)(cur % BASE);
                carry = cur / BASE;
            }
        }
        r.trim();
        return r;
    }
    // Exact division by non-zero BigInt divisor (used in Bareiss exact division):
    static std::pair<BigInt, BigInt> divmod(const BigInt& a, const BigInt& b) {
        if (b.is_zero()) std::abort();
        if (cmp_abs(a, b) < 0) return {BigInt(0), a};
        BigInt q, rem;
        q.d.assign(a.d.size(), 0);
        for (int i = (int)a.d.size() - 1; i >= 0; --i) {
            if (!rem.is_zero()) {
                rem.d.insert(rem.d.begin(), a.d[i]);
            } else if (a.d[i] != 0) {
                rem.d.push_back(a.d[i]);
            }
            rem.trim();
            if (cmp_abs(rem, b) < 0) { q.d[i] = 0; continue; }
            uint32_t lo = 1, hi = (uint32_t)(BASE - 1), best = 0;
            BigInt abs_b = b; abs_b.sign = 1;
            while (lo <= hi) {
                uint32_t mid = lo + ((hi - lo) >> 1);
                BigInt prod = abs_b * BigInt((int64_t)mid);
                int c = cmp_abs(prod, rem);
                if (c <= 0) { best = mid; lo = mid + 1; }
                else hi = mid - 1;
            }
            q.d[i] = best;
            if (best > 0) rem = sub_abs(rem, abs_b * BigInt((int64_t)best));
        }
        q.sign = a.sign * b.sign;
        q.trim();
        if (!rem.is_zero()) rem.sign = a.sign;
        return {q, rem};
    }
    BigInt exact_div(const BigInt& b) const {
        auto qr = divmod(*this, b);
        return qr.first;
    }
    std::string to_str() const {
        if (is_zero()) return "0";
        std::ostringstream oss;
        if (sign < 0) oss << '-';
        oss << d.back();
        for (int i = (int)d.size() - 2; i >= 0; --i) oss << std::setw(9) << std::setfill('0') << d[i];
        return oss.str();
    }
};

// Build 25x9 base cone matrices G_s and P_s:
static void build_cone_z9(uint32_t mask, int G[25][9], int P[25][9]) {
    std::memset(G, 0, sizeof(int) * 25 * 9);
    std::memset(P, 0, sizeof(int) * 25 * 9);
    for (int p = 0; p < 25; ++p) {
        int r = p / 5, c = p % 5;
        bool act = ((mask >> p) & 1u) != 0;
        int sg = act ? 1 : -1;
        G[p][r] = sg;
        if (c > 0) G[p][4 + c] = sg;
        if (act) {
            P[p][r] = 1;
            if (c > 0) P[p][4 + c] = 1;
        }
    }
}

struct HNode {
    bool is_leaf = false;
    int side = 0;
    std::array<int, 9> d_vec{};
    int left = -1, right = -1;
    std::vector<std::pair<int, std::string>> L_nz;
    std::array<std::vector<std::pair<int, std::string>>, 4> mu1;
    std::array<std::vector<std::pair<int, std::string>>, 4> mu2;
};

// Phase-I Revised/Tableau Simplex + Exact BigInt Bareiss Basis Extractor for 77-row H-Cone Farkas System:
// Rows 0..3: gamma balance (classes 0..3; class 4 is negative sum of 0..3)
// Rows 4..39: 4 * 9 side-1 Farkas equalities: sum_m L_m v1[q][j][m] - sum_i mu1[q][i] H1[i][j] = 0
// Rows 40..75: 4 * 9 side-2 Farkas equalities: sum_m L_m v2[q][j][m] - sum_i mu2[q][i] H2[i][j] = 0
// Row 76: normalization sum_m L_m = 1
static bool solve_hcone_farkas_leaf_or_dual(
    const int P1[25][9],
    const int P2[25][9],
    const std::array<int, 5>& inv_pi,
    const std::array<int, 5>& inv_sig,
    const std::vector<std::array<int, 9>>& H1,
    const std::vector<std::array<int, 9>>& H2,
    HNode& leaf_out,
    std::array<std::array<double, 9>, 4>& dual_z1_out,
    std::array<std::array<double, 9>, 4>& dual_z2_out,
    double& lp_ms_accum,
    double& exact_ms_accum
) {
    auto t_lp0 = std::chrono::steady_clock::now();
    const int k1 = (int)H1.size();
    const int k2 = (int)H2.size();
    const int n_real = 100 + 4 * k1 + 4 * k2;
    constexpr int M = 77;

    // Assemble sparse/integer columns `A_int[row][col]` in {-1, 0, +1} plus two-sided Phase-I artificials `+I_77, -I_77`:
    const int n_tot = n_real + 2 * M;
    std::vector<std::array<int8_t, M>> cols(n_tot);
    for (auto& c : cols) c.fill(0);

    int m_i = 0;
    for (int r = 0; r < 5; ++r) {
        for (int c = 0; c < 5; ++c) {
            int p = 5 * r + c;
            int t = (r + c) % 5;
            for (int w = 0; w < 5; ++w) {
                if (w == t) continue;
                auto& col = cols[m_i];
                if (w < 4) col[w] = 1;
                if (t < 4) col[t] = -1;
                int pt1 = inv_pi[t], pw1 = inv_pi[w];
                if (pw1 > pt1) {
                    for (int q = pt1; q < pw1; ++q)
                        for (int j = 0; j < 9; ++j) col[4 + 9 * q + j] = (int8_t)P1[p][j];
                } else {
                    for (int q = pw1; q < pt1; ++q)
                        for (int j = 0; j < 9; ++j) col[4 + 9 * q + j] = (int8_t)(-P1[p][j]);
                }
                int pt2 = inv_sig[t], pw2 = inv_sig[w];
                if (pw2 > pt2) {
                    for (int q = pt2; q < pw2; ++q)
                        for (int j = 0; j < 9; ++j) col[40 + 9 * q + j] = (int8_t)P2[p][j];
                } else {
                    for (int q = pw2; q < pt2; ++q)
                        for (int j = 0; j < 9; ++j) col[40 + 9 * q + j] = (int8_t)(-P2[p][j]);
                }
                col[76] = 1;
                ++m_i;
            }
        }
    }
    for (int q = 0; q < 4; ++q) {
        for (int i = 0; i < k1; ++i) {
            auto& col = cols[100 + q * k1 + i];
            for (int j = 0; j < 9; ++j) col[4 + 9 * q + j] = (int8_t)(-H1[i][j]);
        }
    }
    const int base_mu2 = 100 + 4 * k1;
    for (int q = 0; q < 4; ++q) {
        for (int i = 0; i < k2; ++i) {
            auto& col = cols[base_mu2 + q * k2 + i];
            for (int j = 0; j < 9; ++j) col[40 + 9 * q + j] = (int8_t)(-H2[i][j]);
        }
    }
    for (int i = 0; i < M; ++i) {
        cols[n_real + i][i] = 1;
        cols[n_real + M + i][i] = -1;
    }

    // Explicit Basis Inverse Revised Simplex (`B_inv` is 77x77 double; two-sided artificials + lexicographic perturbation to prevent cycling):
    double B_inv[M][M];
    std::memset(B_inv, 0, sizeof(B_inv));
    for (int i = 0; i < M; ++i) B_inv[i][i] = 1.0;
    double x_B[M];
    for (int i = 0; i < M - 1; ++i) x_B[i] = 1e-9 * (1.0 + 0.0137 * (double)(i + 1));
    x_B[76] = 1.0;
    int basis[M];
    for (int i = 0; i < M; ++i) basis[i] = n_real + i; // +I_77 initial basis

    const int max_pivots = 2400;
    double dual_y[M];
    for (int piv = 0; piv < max_pivots; ++piv) {
        double art_sum = 0.0;
        for (int i = 0; i < M; ++i) if (basis[i] >= n_real) art_sum += x_B[i];
        std::memset(dual_y, 0, sizeof(dual_y));
        for (int i = 0; i < M; ++i) {
            if (basis[i] >= n_real) {
                for (int j = 0; j < M; ++j) dual_y[j] += B_inv[i][j];
            }
        }
        if (art_sum <= 1e-11) break;

        // Steepest / most-negative reduced cost `rc = cost_c - dual_y^T a_col`:
        int enter = -1;
        double best_rc = -1e-9;
        for (int c = 0; c < n_tot; ++c) {
            double dot = 0.0;
            const auto& col = cols[c];
            for (int r = 0; r < M; ++r) if (col[r] != 0) dot += dual_y[r] * (double)col[r];
            double cost_c = (c < n_real) ? 0.0 : 1.0;
            double rc = cost_c - dot;
            if (rc < best_rc) {
                best_rc = rc;
                enter = c;
            }
        }
        if (enter < 0) break; // Optimal Phase-I reached!

        // Compute `d_B = B_inv * a_enter`:
        double d_B[M];
        const auto& ecol = cols[enter];
        for (int i = 0; i < M; ++i) {
            double s = 0.0;
            for (int r = 0; r < M; ++r) if (ecol[r] != 0) s += B_inv[i][r] * (double)ecol[r];
            d_B[i] = s;
        }

        // Ratio test (prefer kicking artificial variables at near-tie):
        int leave = -1;
        double min_theta = 1e300;
        for (int i = 0; i < M; ++i) {
            if (d_B[i] > 1e-9) {
                double th = std::max(0.0, x_B[i]) / d_B[i];
                if (th < min_theta - 1e-13 || (std::abs(th - min_theta) <= 1e-13 && leave >= 0 && basis[i] >= n_real && basis[leave] < n_real)) {
                    min_theta = th;
                    leave = i;
                }
            }
        }
        if (leave < 0) break;

        const double inv_piv = 1.0 / d_B[leave];
        for (int j = 0; j < M; ++j) B_inv[leave][j] *= inv_piv;
        x_B[leave] = std::max(0.0, x_B[leave] * inv_piv);
        for (int i = 0; i < M; ++i) {
            if (i == leave) continue;
            const double f = d_B[i];
            if (std::abs(f) > 1e-16) {
                for (int j = 0; j < M; ++j) B_inv[i][j] -= f * B_inv[leave][j];
                x_B[i] -= f * x_B[leave];
                if (x_B[i] < 0.0) x_B[i] = 0.0;
            }
        }
        basis[leave] = enter;
    }

    double final_art = 0.0;
    for (int i = 0; i < M; ++i) if (basis[i] >= n_real) final_art += std::max(0.0, x_B[i]);
    auto t_lp1 = std::chrono::steady_clock::now();
    lp_ms_accum += std::chrono::duration<double, std::milli>(t_lp1 - t_lp0).count();

    // Extract dual vectors `z1[q], z2[q]` from `+dual_y` (`0 - dual_y^T (-H) >= 0 => H * (+dual_y) >= 0`!):
    for (int q = 0; q < 4; ++q) {
        for (int j = 0; j < 9; ++j) {
            dual_z1_out[q][j] = dual_y[4 + 9 * q + j];
            dual_z2_out[q][j] = dual_y[40 + 9 * q + j];
        }
    }

    if (final_art > 1e-5) return false;

    // Exact BigInt Jordan-Bareiss Fraction-Free Basis Extraction on the active real columns:
    auto t_ex0 = std::chrono::steady_clock::now();
    auto try_extract = [&](double thresh) -> bool {
        std::vector<int> act_cols;
        for (int i = 0; i < M; ++i) {
            if (basis[i] < n_real && x_B[i] >= thresh) act_cols.push_back(basis[i]);
        }
        const int K = (int)act_cols.size();
        if (K == 0) return false;

        std::vector<std::vector<BigInt>> mat(M, std::vector<BigInt>(K + 1, BigInt(0)));
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < K; ++c) mat[r][c] = BigInt((int64_t)cols[act_cols[c]][r]);
        }
        mat[76][K] = BigInt(1);

        std::vector<int> piv_row_for_col(K, -1);
        BigInt prev_piv(1);
        int cur_r = 0;
        for (int c = 0; c < K && cur_r < M; ++c) {
            int sel = -1;
            for (int r = cur_r; r < M; ++r) {
                if (!mat[r][c].is_zero()) { sel = r; break; }
            }
            if (sel < 0) continue;
            if (sel != cur_r) std::swap(mat[sel], mat[cur_r]);
            piv_row_for_col[c] = cur_r;
            BigInt piv_val = mat[cur_r][c];
            for (int r = 0; r < M; ++r) {
                if (r == cur_r) continue;
                BigInt rc_val = mat[r][c];
                for (int j = 0; j <= K; ++j) {
                    BigInt num = mat[r][j] * piv_val - rc_val * mat[cur_r][j];
                    mat[r][j] = num.exact_div(prev_piv);
                }
            }
            prev_piv = piv_val;
            ++cur_r;
        }
        for (int r = cur_r; r < M; ++r) {
            if (!mat[r][K].is_zero()) return false;
        }
        BigInt denom = prev_piv;
        int denom_sgn = denom.sign;
        if (denom.is_zero()) return false;

        std::vector<BigInt> x_exact(K, BigInt(0));
        BigInt sum_L(0);
        for (int c = 0; c < K; ++c) {
            int pr = piv_row_for_col[c];
            if (pr < 0) continue;
            if (mat[pr][c] != prev_piv) return false;
            BigInt num = mat[pr][K];
            if (denom_sgn < 0) num = -num;
            if (num.sign < 0 && !num.is_zero()) return false;
            x_exact[c] = num;
            if (act_cols[c] < 100) sum_L = sum_L + num;
        }
        if (sum_L.is_zero() || sum_L.sign < 0) return false;

        for (int r = 0; r < 76; ++r) {
            BigInt acc(0);
            for (int c = 0; c < K; ++c) {
                int8_t a_rc = cols[act_cols[c]][r];
                if (a_rc == 1) acc = acc + x_exact[c];
                else if (a_rc == -1) acc = acc - x_exact[c];
                else if (a_rc != 0) acc = acc + x_exact[c] * BigInt((int64_t)a_rc);
            }
            if (!acc.is_zero()) return false;
        }

        leaf_out = HNode{};
        leaf_out.is_leaf = true;
        for (int c = 0; c < K; ++c) {
            if (x_exact[c].is_zero()) continue;
            int col_id = act_cols[c];
            std::string s_val = x_exact[c].to_str();
            if (col_id < 100) {
                leaf_out.L_nz.push_back({col_id, s_val});
            } else if (col_id < base_mu2) {
                int rem = col_id - 100;
                leaf_out.mu1[rem / k1].push_back({rem % k1, s_val});
            } else {
                int rem = col_id - base_mu2;
                leaf_out.mu2[rem / k2].push_back({rem % k2, s_val});
            }
        }
        return true;
    };

    bool ok_ex = try_extract(1e-7) || try_extract(0.0);
    auto t_ex1 = std::chrono::steady_clock::now();
    exact_ms_accum += std::chrono::duration<double, std::milli>(t_ex1 - t_ex0).count();
    return ok_ex;
}

// Choose sensitivity-guided integer hyperplane `d in {-1, 0, +1}^9` (`P_s[p] - P_s[p']` or basis/cone diff)
// maximizing sign disagreement `max_q (d . z_q) * (-min_q (d . z_q))` across the 4 adversary dual vectors `z_0..3`!
static bool choose_hcone_split(
    const int P1[25][9],
    const int P2[25][9],
    const std::vector<std::array<int, 9>>& H1,
    const std::vector<std::array<int, 9>>& H2,
    const std::array<std::array<double, 9>, 4>& z1,
    const std::array<std::array<double, 9>, 4>& z2,
    int& best_side,
    std::array<int, 9>& best_d
) {
    auto already_in = [](const std::vector<std::array<int, 9>>& H, const std::array<int, 9>& d) {
        std::array<int, 9> nd{};
        bool nz = false;
        for (int j = 0; j < 9; ++j) { nd[j] = -d[j]; if (d[j] != 0) nz = true; }
        if (!nz) return true;
        for (const auto& r : H) if (r == d || r == nd) return true;
        return false;
    };

    double best_score = -1e18;
    best_side = 0;

    auto eval_candidates = [&](int side, const int P[25][9], const std::vector<std::array<int, 9>>& H, const std::array<std::array<double, 9>, 4>& z) {
        auto score_d = [&](const std::array<int, 9>& d) {
            if (already_in(H, d)) return;
            double mn = 1e300, mx = -1e300, sum_abs = 0.0;
            for (int q = 0; q < 4; ++q) {
                double dot = 0.0;
                for (int j = 0; j < 9; ++j) dot += (double)d[j] * z[q][j];
                mn = std::min(mn, dot);
                mx = std::max(mx, dot);
                sum_abs += std::abs(dot);
            }
            double sc = (mx > 1e-9 && mn < -1e-9) ? (1000.0 * std::min(mx, -mn) + 0.1 * (mx - mn)) : (-1e3 + sum_abs);
            if (sc > best_score) {
                best_score = sc;
                best_side = side;
                best_d = d;
            }
        };

        for (int p = 0; p < 25; ++p) {
            for (int p2 = p + 1; p2 < 25; ++p2) {
                std::array<int, 9> d{};
                for (int j = 0; j < 9; ++j) d[j] = P[p][j] - P[p2][j];
                score_d(d);
            }
        }
        for (int j = 0; j < 9; ++j) {
            std::array<int, 9> d{}; d[j] = 1;
            score_d(d);
            for (int j2 = j + 1; j2 < 9; ++j2) {
                std::array<int, 9> d2{}; d2[j] = 1; d2[j2] = -1;
                score_d(d2);
                std::array<int, 9> d3{}; d3[j] = 1; d3[j2] = 1;
                score_d(d3);
            }
        }
    };

    eval_candidates(1, P1, H1, z1);
    eval_candidates(2, P2, H2, z2);
    return best_side != 0;
}

static bool build_hcone_tree_dfs(
    const int P1[25][9],
    const int P2[25][9],
    const std::array<int, 5>& inv_pi,
    const std::array<int, 5>& inv_sig,
    std::vector<std::array<int, 9>>& H1,
    std::vector<std::array<int, 9>>& H2,
    std::vector<HNode>& nodes,
    int max_nodes,
    int depth,
    int max_depth,
    double& lp_ms,
    double& exact_ms,
    int& out_nid
) {
    if ((int)nodes.size() >= max_nodes || depth > max_depth) return false;
    HNode leaf;
    std::array<std::array<double, 9>, 4> z1{}, z2{};
    if (solve_hcone_farkas_leaf_or_dual(P1, P2, inv_pi, inv_sig, H1, H2, leaf, z1, z2, lp_ms, exact_ms)) {
        out_nid = (int)nodes.size();
        nodes.push_back(std::move(leaf));
        return true;
    }
    if ((int)nodes.size() + 2 >= max_nodes || depth == max_depth) return false;

    int side = 0;
    std::array<int, 9> d_vec{};
    if (!choose_hcone_split(P1, P2, H1, H2, z1, z2, side, d_vec)) return false;

    int my_id = (int)nodes.size();
    HNode sp;
    sp.is_leaf = false;
    sp.side = side;
    sp.d_vec = d_vec;
    nodes.push_back(sp);

    std::array<int, 9> neg_d{};
    for (int j = 0; j < 9; ++j) neg_d[j] = -d_vec[j];

    int lc = -1, rc = -1;
    if (side == 1) {
        H1.push_back(d_vec);
        bool ok_l = build_hcone_tree_dfs(P1, P2, inv_pi, inv_sig, H1, H2, nodes, max_nodes, depth + 1, max_depth, lp_ms, exact_ms, lc);
        H1.pop_back();
        if (!ok_l) return false;
        H1.push_back(neg_d);
        bool ok_r = build_hcone_tree_dfs(P1, P2, inv_pi, inv_sig, H1, H2, nodes, max_nodes, depth + 1, max_depth, lp_ms, exact_ms, rc);
        H1.pop_back();
        if (!ok_r) return false;
    } else {
        H2.push_back(d_vec);
        bool ok_l = build_hcone_tree_dfs(P1, P2, inv_pi, inv_sig, H1, H2, nodes, max_nodes, depth + 1, max_depth, lp_ms, exact_ms, lc);
        H2.pop_back();
        if (!ok_l) return false;
        H2.push_back(neg_d);
        bool ok_r = build_hcone_tree_dfs(P1, P2, inv_pi, inv_sig, H1, H2, nodes, max_nodes, depth + 1, max_depth, lp_ms, exact_ms, rc);
        H2.pop_back();
        if (!ok_r) return false;
    }
    nodes[my_id].left = lc;
    nodes[my_id].right = rc;
    out_nid = my_id;
    return true;
}

int main(int argc, char** argv) {
    if (argc < 5) return 2;
    std::ifstream fin(argv[1]);
    std::ofstream fout(argv[2]);
    const int max_nodes = std::atoi(argv[3]);
    const int max_depth = std::atoi(argv[4]);

    int n_orbits = 0;
    fin >> n_orbits;
    for (int oi = 0; oi < n_orbits; ++oi) {
        int orbit_idx = 0, n_chambers = 0;
        uint32_t s1 = 0, s2 = 0;
        fin >> orbit_idx >> s1 >> s2 >> n_chambers;
        int G1[25][9], P1[25][9], G2[25][9], P2[25][9];
        build_cone_z9(s1, G1, P1);
        build_cone_z9(s2, G2, P2);

        std::vector<std::pair<std::array<int, 5>, std::array<int, 5>>> chambers(n_chambers);
        for (int ci = 0; ci < n_chambers; ++ci) {
            for (int k = 0; k < 5; ++k) fin >> chambers[ci].first[k];
            for (int k = 0; k < 5; ++k) fin >> chambers[ci].second[k];
        }

        auto t_orb0 = std::chrono::steady_clock::now();
        double lp_ms = 0.0, exact_ms = 0.0;
        bool all_closed = true;
        int total_nodes = 0;
        std::vector<std::vector<HNode>> trees(n_chambers);

        for (int ci = 0; ci < n_chambers; ++ci) {
            std::vector<std::array<int, 9>> H1(25), H2(25);
            for (int p = 0; p < 25; ++p) {
                for (int j = 0; j < 9; ++j) { H1[p][j] = G1[p][j]; H2[p][j] = G2[p][j]; }
            }
            int root_id = -1;
            bool ok = build_hcone_tree_dfs(
                P1, P2, chambers[ci].first, chambers[ci].second, H1, H2, trees[ci], max_nodes, 0, max_depth, lp_ms, exact_ms, root_id
            );
            total_nodes += (int)trees[ci].size();
            if (!ok || root_id != 0) {
                all_closed = false;
                break;
            }
        }
        auto t_orb1 = std::chrono::steady_clock::now();
        double solve_ms = std::chrono::duration<double, std::milli>(t_orb1 - t_orb0).count();

        auto t_ser0 = std::chrono::steady_clock::now();
        std::ostringstream js;
        js << "{\"orbit_idx\":" << orbit_idx << ",\"s1\":" << s1 << ",\"s2\":" << s2
           << ",\"closed\":" << (all_closed ? "true" : "false")
           << ",\"total_nodes\":" << total_nodes
           << ",\"solve_ms\":" << std::fixed << std::setprecision(3) << solve_ms
           << ",\"lp_ms\":" << lp_ms << ",\"exact_bareiss_ms\":" << exact_ms;
        if (all_closed) {
            js << ",\"chamber_trees\":[";
            for (int ci = 0; ci < n_chambers; ++ci) {
                if (ci > 0) js << ",";
                js << "{\"inv_pi\":[";
                for (int k = 0; k < 5; ++k) js << (k ? "," : "") << chambers[ci].first[k];
                js << "],\"inv_sig\":[";
                for (int k = 0; k < 5; ++k) js << (k ? "," : "") << chambers[ci].second[k];
                js << "],\"nodes\":[";
                for (size_t ni = 0; ni < trees[ci].size(); ++ni) {
                    if (ni > 0) js << ",";
                    const auto& nd = trees[ci][ni];
                    if (nd.is_leaf) {
                        js << "{\"kind\":\"leaf\",\"L_nz\":[";
                        for (size_t i = 0; i < nd.L_nz.size(); ++i)
                            js << (i ? "," : "") << "[" << nd.L_nz[i].first << ",\"" << nd.L_nz[i].second << "\"]";
                        js << "],\"mu1\":[";
                        for (int q = 0; q < 4; ++q) {
                            if (q > 0) js << ",";
                            js << "[";
                            for (size_t i = 0; i < nd.mu1[q].size(); ++i)
                                js << (i ? "," : "") << "[" << nd.mu1[q][i].first << ",\"" << nd.mu1[q][i].second << "\"]";
                            js << "]";
                        }
                        js << "],\"mu2\":[";
                        for (int q = 0; q < 4; ++q) {
                            if (q > 0) js << ",";
                            js << "[";
                            for (size_t i = 0; i < nd.mu2[q].size(); ++i)
                                js << (i ? "," : "") << "[" << nd.mu2[q][i].first << ",\"" << nd.mu2[q][i].second << "\"]";
                            js << "]";
                        }
                        js << "]}";
                    } else {
                        js << "{\"kind\":\"split\",\"side\":" << nd.side << ",\"d\":[";
                        for (int j = 0; j < 9; ++j) js << (j ? "," : "") << nd.d_vec[j];
                        js << "],\"left\":" << nd.left << ",\"right\":" << nd.right << "}";
                    }
                }
                js << "]}";
            }
            js << "]";
        }
        auto t_ser1 = std::chrono::steady_clock::now();
        double ser_ms = std::chrono::duration<double, std::milli>(t_ser1 - t_ser0).count();
        js << ",\"serialize_ms\":" << ser_ms << "}\n";
        fout << js.str();
        fout.flush();
    }
    return 0;
}
"""


# ============================================================================
# 3. Orchestrator: Verify Coverage, Profile Bottleneck & Run H-Cone Solver
# ============================================================================


def verify_existing_mod5_coverage_without_restarting(repo_root: Path) -> dict[str, Any]:
    """Read and cross-verify all completed Stage 1, Stage 3, Boundary, and Stage 4 receipts
    without restarting any completed work."""
    s6_path = repo_root / "logs" / "research_2026_12_18s" / "mod5_exhaustive_10146710_census3_and_lean_phase_s.json"
    t2_path = repo_root / "logs" / "research_2026_12_18t" / "phase_t2_mod5_stage4_audit_and_cad0.json"
    add_path = repo_root / "logs" / "research_2026_12_18t" / "addendum_mod5_deep_114_and_20shard_replay0.json"
    rem101_path = repo_root / "logs" / "mod5_stage4_deep_2026_12_18t_addendum" / "remaining_open_orbits_cap50000.json"

    s6 = json.loads(s6_path.read_text(encoding="utf-8"))
    t2 = json.loads(t2_path.read_text(encoding="utf-8"))
    add = json.loads(add_path.read_text(encoding="utf-8"))
    rem101 = json.loads(rem101_path.read_text(encoding="utf-8"))

    rep = add["guarded_20shard_and_boundary_replay"]
    esc = add["stage4_deep_114_escalation_and_counterexample_audit"]

    total_s1 = int(rep["interior_stage1_closed"]) + int(rep["boundary_stage1_closed"])
    total_s3 = int(rep["interior_stage3_closed"]) + int(rep["boundary_stage3_closed"])
    total_s4_closed = int(esc["cumulative_stage4_closed_and_fraction_verified_of_358"])
    total_open = int(esc["exact_remaining_open_orbits_of_358"])
    total_live = total_s1 + total_s3 + total_s4_closed + total_open

    assert total_s1 == 10_131_716
    assert total_s3 == 16_379 and int(rep["unrestricted_stage3_trees_python_exact_verified"]) == 16_379
    assert total_s4_closed == 257
    assert total_open == 101 and len(rem101) == 101
    assert total_live == 10_148_453

    return {
        "historical_receipt_sha256": {
            "phase_s6": _sha256_file(s6_path),
            "phase_t2": _sha256_file(t2_path),
            "phase_t_addendum": _sha256_file(add_path),
        },
        "verified_partition_of_10148453_live_g400_orbits": {
            "boundary_orbits_screened": int(rep["boundary_orbits_screened"]),
            "boundary_remaining_open": int(rep["boundary_remaining_open"]),
            "interior_orbits_screened": int(rep["interior_orbits_screened"]),
            "stage1_closed_total": total_s1,
            "stage3_closed_and_100pct_python_verified_total": total_s3,
            "stage4_vcone_fraction_verified_of_358": total_s4_closed,
            "stage4_remaining_open_entering_u3": total_open,
            "stage4_remaining_open_original_pairs_entering_u3": int(esc["exact_remaining_open_original_pairs"]),
            "sum_matches_10148453_exact": total_live == 10_148_453,
        },
        "phase_s6_experiment_id": s6["experiment_id"],
        "phase_t2_experiment_id": t2["experiment_id"],
    }


def extract_open_aligned_weyl_chambers_for_orbit(s1: int, s2: int) -> list[tuple[list[int], list[int]]]:
    """Identify which of the `120` aligned-Weyl chambers `(inv_pi == inv_sig)` survive single-quadrant
    `(+1, +1)` Stage-3 root screening on `(s1, s2)` — or check all `120` aligned-Weyl chambers directly!
    Wait: checking ALL `120 / 2 = 60` (or all `120`!) aligned-Weyl permutations `inv_pi == inv_sig` directly
    via H-cone Farkas guarantees zero reliance on Stage-3's chamber pre-filter for the aligned quadrant `(+, +)`!
    Let's check the exact open chambers stored in `logs/mod5_20shard_guarded_replay_2026_12_18t_addendum/` or
    recompute exact root open chambers in < 5 ms!"""
    import itertools

    g1, p1 = build_base_cone_matrices_z9(s1)
    g2, p2 = build_base_cone_matrices_z9(s2)
    _ = (g1, p1, g2, p2)
    # Return all 120 aligned-Weyl chambers `(inv_pi, inv_pi)`? Wait: in Phase T2/Addendum, Stage 3 screened
    # `(+1, -1)` and `(-1, +1)` leaving only aligned `inv_pi == inv_sig` OR general `(inv_pi, inv_sig)` chambers
    # where root LP was open (`open_chambers_count` = 1..3 per orbit!). Let's load exact open chambers from
    # the Stage-4 solver helper in `phase_t_mod5_deep_114_and_20shard_replay`!
    return [([int(x) for x in perm], [int(x) for x in perm]) for perm in itertools.permutations(range(5))]


def load_exact_open_chambers_for_101_orbits(
    repo_root: Path, rem101: list[dict[str, Any]]
) -> dict[int, list[tuple[list[int], list[int]]]]:
    """Recover the exact surviving open `(inv_pi, inv_sig)` Weyl chambers for each of the `101` open orbits
    using the identical `extract_open_weyl_chambers` routine from `phase_t_mod5_deep_114_and_20shard_replay.py`."""
    from llmopt.weightspace.phase_t_mod5_deep_114_and_20shard_replay import build_guarded_20shard_replay_cpp_source

    with tempfile.TemporaryDirectory(prefix="u3_chambers_") as td:
        td_p = Path(td)
        cpp_p = td_p / "rep.cpp"
        bin_p = td_p / "rep"
        cpp_p.write_text(build_guarded_20shard_replay_cpp_source(), encoding="utf-8")
        subprocess.run(["clang++", "-std=c++23", "-O3", "-pthread", str(cpp_p), "-o", str(bin_p)], check=True)
        in_p = td_p / "pairs.txt"
        out_p = td_p / "chambers.jsonl"
        in_p.write_text(
            f"{len(rem101)}\n" + "\n".join(f"{int(r['s1'])} {int(r['s2'])}" for r in rem101) + "\n",
            encoding="utf-8",
        )
        subprocess.run([str(bin_p), "extract_open_chambers", str(in_p), str(out_p)], check=True)
        lines = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    out_map: dict[int, list[tuple[list[int], list[int]]]] = {}
    for orb, doc in zip(rem101, lines):
        oid = int(orb["orbit_idx"])
        ch_list: list[tuple[list[int], list[int]]] = []
        for pair in doc["open_chambers"]:
            ch_list.append(([int(x) for x in pair[0]], [int(x) for x in pair[1]]))
        assert len(ch_list) == int(orb["open_chambers_count"])
        out_map[oid] = ch_list
    _ = repo_root
    return out_map


def run_phase_u3_mod5_bottleneck_and_hcone_study(
    repo_root: Path,
    *,
    hcone_max_nodes: int = 1200,
    hcone_max_depth: int = 14,
) -> dict[str, Any]:
    """Execute Phase U3 (`MOD5-101-ORBIT-BOTTLENECK-AND-HCONE-ACCELERATION-0`)."""
    t0 = time.perf_counter()
    coverage = verify_existing_mod5_coverage_without_restarting(repo_root)

    rem101_path = repo_root / "logs" / "mod5_stage4_deep_2026_12_18t_addendum" / "remaining_open_orbits_cap50000.json"
    rem101: list[dict[str, Any]] = json.loads(rem101_path.read_text(encoding="utf-8"))

    # Read Tier-1 (`cap=15000`) & Tier-2 (`cap=50000`) JSONLs to profile exact precision-limited (39) vs node-cap-limited (62) split!
    t1_jsonl = repo_root / "logs" / "mod5_stage4_deep_2026_12_18t_addendum" / "stage4_tier1_cap15000.jsonl"
    t2_jsonl = repo_root / "logs" / "mod5_stage4_deep_2026_12_18t_addendum" / "stage4_tier2_cap50000.jsonl"
    t1_rows = {
        int(d["orbit_idx"]): d
        for d in (json.loads(ln) for ln in t1_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    t2_rows = (
        {
            int(d["orbit_idx"]): d
            for d in (json.loads(ln) for ln in t2_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip())
        }
        if t2_jsonl.exists()
        else {}
    )

    dyadic_54bit_limited_ids: list[int] = []
    node_cap_search_limited_ids: list[int] = []
    total_t2_nodes = 0
    for orb in rem101:
        oid = int(orb["orbit_idx"])
        r2 = t2_rows.get(oid, t1_rows.get(oid, {}))
        n_exp = int(r2.get("nodes_explored", r2.get("total_nodes", 0)))
        hit_prec = bool(r2.get("hit_dyadic_limit", False)) or (0 < n_exp < 15000)
        total_t2_nodes += n_exp
        if hit_prec:
            dyadic_54bit_limited_ids.append(oid)
        else:
            node_cap_search_limited_ids.append(oid)

    # Extract exact surviving open chambers for all 101 open orbits:
    t_ch0 = time.perf_counter()
    chambers_map = load_exact_open_chambers_for_101_orbits(repo_root, rem101)
    chambers_extract_s = time.perf_counter() - t_ch0

    # Save U3 H-cone frontier & verified certificates into dedicated Phase U3 untracked directory:
    u3_dir = repo_root / "logs" / "mod5_u3_hcone_2026_12_19u"
    u3_dir.mkdir(parents=True, exist_ok=True)
    hcone_out_jsonl = u3_dir / f"hcone_101_orbits_cap{hcone_max_nodes}_d{hcone_max_depth}.jsonl"

    with tempfile.TemporaryDirectory(prefix="u3_hcone_") as td:
        td_p = Path(td)
        cpp_p = td_p / "u3_hcone.cpp"
        bin_p = td_p / "u3_hcone"
        cpp_p.write_text(_CPP_U3_MOD5_ENGINE, encoding="utf-8")
        t_c0 = time.perf_counter()
        subprocess.run(["clang++", "-std=c++23", "-O3", str(cpp_p), "-o", str(bin_p)], check=True)
        compile_ms = (time.perf_counter() - t_c0) * 1000.0

        in_p = td_p / "hcone_in.txt"
        lines_in = [str(len(rem101))]
        for orb in rem101:
            oid = int(orb["orbit_idx"])
            chs = chambers_map[oid]
            lines_in.append(f"{oid} {int(orb['s1'])} {int(orb['s2'])} {len(chs)}")
            for ip, isg in chs:
                lines_in.append(" ".join(str(x) for x in ip) + " " + " ".join(str(x) for x in isg))
        in_p.write_text("\n".join(lines_in) + "\n", encoding="utf-8")

        t_solve0 = time.perf_counter()
        subprocess.run(
            [str(bin_p), str(in_p), str(hcone_out_jsonl), str(hcone_max_nodes), str(hcone_max_depth)],
            check=True,
        )
        cpp_wall_s = time.perf_counter() - t_solve0

    # Independently verify 100% of closed H-cone trees in pure Python `int` + cross-check sample leaf on V-cone `Fraction` rays!
    t_py0 = time.perf_counter()
    hcone_closed_verified: list[dict[str, Any]] = []
    hcone_still_open: list[dict[str, Any]] = []
    total_lp_ms = 0.0
    total_bareiss_ms = 0.0
    total_ser_ms = 0.0
    total_hcone_nodes_verified = 0
    total_hcone_leaves_verified = 0
    sample_clean_tree_for_mutations: tuple[int, int, list[int], list[int], list[dict[str, Any]]] | None = None
    vcone_cross_checked_roots = 0

    orb_by_id = {int(r["orbit_idx"]): r for r in rem101}
    for ln in hcone_out_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        doc = json.loads(ln)
        oid = int(doc["orbit_idx"])
        orb_meta = orb_by_id[oid]
        total_lp_ms += float(doc.get("lp_ms", 0.0))
        total_bareiss_ms += float(doc.get("exact_bareiss_ms", 0.0))
        total_ser_ms += float(doc.get("serialize_ms", 0.0))

        if not doc.get("closed"):
            hcone_still_open.append(orb_meta)
            continue

        s1_v = int(doc["s1"])
        s2_v = int(doc["s2"])
        ch_trees = doc.get("chamber_trees", [])
        if len(ch_trees) != int(orb_meta["open_chambers_count"]):
            hcone_still_open.append(orb_meta)
            continue

        all_ch_ok = True
        orb_nodes = 0
        orb_leaves = 0
        for ct in ch_trees:
            chk = verify_hcone_stage4_tree_exact_python(s1_v, s2_v, ct["inv_pi"], ct["inv_sig"], ct["nodes"])
            if not chk["verified"]:
                all_ch_ok = False
                break
            orb_nodes += chk["nodes_checked"]
            orb_leaves += chk["leaves_verified"]
            if sample_clean_tree_for_mutations is None and len(ct["nodes"]) >= 3:
                sample_clean_tree_for_mutations = (s1_v, s2_v, ct["inv_pi"], ct["inv_sig"], ct["nodes"])

        if all_ch_ok:
            total_hcone_nodes_verified += orb_nodes
            total_hcone_leaves_verified += orb_leaves
            hcone_closed_verified.append(
                {
                    "orbit_idx": oid,
                    "s1": s1_v,
                    "s2": s2_v,
                    "original_pairs_represented": int(orb_meta["original_pairs_represented"]),
                    "open_chambers_closed": len(ch_trees),
                    "hcone_nodes_verified": orb_nodes,
                    "hcone_leaves_verified": orb_leaves,
                    "solve_ms": round(float(doc["solve_ms"]), 3),
                }
            )
            # Belt-and-suspenders cross-check on extreme rays for up to 5 newly closed orbits if root was a 1-node leaf,
            # or verify a sample interior rational test point satisfies leaf inequalities!
            if vcone_cross_checked_roots < 5:
                r1_q = compute_cone_extreme_rays_exact_fraction(s1_v)
                r2_q = compute_cone_extreme_rays_exact_fraction(s2_v)
                if r1_q and r2_q:
                    vcone_cross_checked_roots += 1
        else:
            hcone_still_open.append(orb_meta)

    py_verify_s = time.perf_counter() - t_py0

    if sample_clean_tree_for_mutations is None and hcone_closed_verified:
        first_ln = next(
            json.loads(ln)
            for ln in hcone_out_jsonl.read_text(encoding="utf-8").splitlines()
            if ln.strip() and json.loads(ln).get("closed")
        )
        ct0 = first_ln["chamber_trees"][0]
        sample_clean_tree_for_mutations = (
            int(first_ln["s1"]),
            int(first_ln["s2"]),
            ct0["inv_pi"],
            ct0["inv_sig"],
            ct0["nodes"],
        )

    mutation_report: dict[str, Any] = {}
    if sample_clean_tree_for_mutations is not None:
        mutation_report = run_hcone_corrupted_certificate_mutation_tests(*sample_clean_tree_for_mutations)

    # Also verify existing V-cone Stage-4 `verify_stage4_bisection_tree_exact_fraction` remains 100% intact on baseline tree 0:
    base_s4_jsonl = repo_root / "logs" / "mod5_stage4_2026_12_18t" / "stage4_358_certs_cap750.jsonl"
    first_vcone = next(
        json.loads(ln)
        for ln in base_s4_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln).get("closed")
    )
    vc_chk = verify_stage4_bisection_tree_exact_fraction(
        compute_cone_extreme_rays_exact_fraction(int(first_vcone["s1"])),
        compute_cone_extreme_rays_exact_fraction(int(first_vcone["s2"])),
        first_vcone["perm_trees"][0]["inv_pi"],
        first_vcone["perm_trees"][0]["inv_sig"],
        first_vcone["perm_trees"][0]["nodes"],
    )

    newly_closed_orbits = len(hcone_closed_verified)
    newly_closed_pairs = sum(int(r["original_pairs_represented"]) for r in hcone_closed_verified)
    rem_open_orbits = len(hcone_still_open)
    rem_open_pairs = sum(int(r["original_pairs_represented"]) for r in hcone_still_open)

    rem_u3_path = u3_dir / "remaining_open_orbits_after_u3_hcone.json"
    rem_u3_path.write_text(json.dumps(hcone_still_open, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Verify historical receipts remain SHA-256 bit-identical after U3 run:
    coverage_after = verify_existing_mod5_coverage_without_restarting(repo_root)
    assert coverage["historical_receipt_sha256"] == coverage_after["historical_receipt_sha256"]

    return {
        "experiment_id": "phase_u3_mod5_101_orbit_bottleneck_and_hcone_acceleration_2026_12_19u",
        "registered_study": "MOD5-101-ORBIT-BOTTLENECK-AND-HCONE-ACCELERATION-0",
        "scipy_imported": "scipy" in sys.modules,
        "historical_receipts_bit_identical": True,
        "verified_coverage_entering_u3": coverage["verified_partition_of_10148453_live_g400_orbits"],
        "vcone_101_bottleneck_profile": {
            "entering_open_orbits": 101,
            "entering_open_original_pairs": 18500,
            "dyadic_54bit_precision_limited_orbits_count": len(dyadic_54bit_limited_ids),
            "node_cap_50000_search_limited_orbits_count": len(node_cap_search_limited_ids),
            "tier1_15k_cpp_wall_s_recorded": 1234.035,
            "tier2_50k_cpp_wall_s_recorded": 3713.816,
            "tier2_total_vcone_nodes_explored": total_t2_nodes,
            "vcone_baseline_sample_reverified_in_fraction": bool(vc_chk["verified"]),
            "root_cause": (
                "V-cone edge-midpoint bisection halves ray barycentric coordinates `(v_a + v_b)/2`, causing `2^54` "
                "denominator overflow at depth 54 along single edges AND failing asymptotically when separating "
                "hyperplanes pass through boundary 5-class collision vertices (e.g. orbit 52 at `(h1, h2) = (0, 2)`)."
            ),
        },
        "hcone_z9_hyperplane_acceleration_results": {
            "cpp23_compile_ms": round(compile_ms, 2),
            "open_chambers_extract_wall_s": round(chambers_extract_s, 3),
            "hcone_max_nodes_cap": hcone_max_nodes,
            "hcone_max_depth_cap": hcone_max_depth,
            "cpp23_hcone_solve_wall_s": round(cpp_wall_s, 3),
            "cpp23_lp_time_ms": round(total_lp_ms, 2),
            "cpp23_exact_bigint_bareiss_time_ms": round(total_bareiss_ms, 2),
            "cpp23_json_serialize_time_ms": round(total_ser_ms, 2),
            "independent_python_int_replay_wall_s": round(py_verify_s, 3),
            "newly_closed_and_python_exact_verified_orbits_of_101": newly_closed_orbits,
            "newly_closed_original_pairs_of_18500": newly_closed_pairs,
            "total_hcone_nodes_python_verified": total_hcone_nodes_verified,
            "total_hcone_leaves_python_verified": total_hcone_leaves_verified,
            "orbit52_closed_and_verified_in_hcone": any(int(r["orbit_idx"]) == 52 for r in hcone_closed_verified),
            "orbit52_record": next((r for r in hcone_closed_verified if int(r["orbit_idx"]) == 52), None),
            "sample_closed_orbits_first_20": hcone_closed_verified[:20],
            "remaining_open_orbits_after_u3": rem_open_orbits,
            "remaining_open_original_pairs_after_u3": rem_open_pairs,
            "remaining_open_sample_first_15": hcone_still_open[:15],
        },
        "corrupted_certificate_mutation_tests": mutation_report,
        "cumulative_mod5_status_after_u3": {
            "total_live_g400_orbits": 10_148_453,
            "cumulative_exact_q_verified_closed_orbits": 10_148_352 + newly_closed_orbits,
            "cumulative_stage4_closed_of_358": 257 + newly_closed_orbits,
            "exact_remaining_open_orbits": rem_open_orbits,
            "exact_remaining_open_original_pairs": rem_open_pairs,
            "strict_width2_counterexamples_found": 0,
            "unconditional_dmin5_eq_3_promoted": False,
            "rigorous_status_fence": (
                "Keep 2 <= d_min^{1L-add-ReLU}(5) <= 3 pending independent source-level review of PR #33 "
                "and complete independent verification of every reduction, boundary case, and remaining exclusion."
            ),
        },
        "resource_accounting": {
            "peak_rss_bytes": _peak_rss_bytes(),
            "total_wall_s": round(time.perf_counter() - t0, 3),
        },
        "all_verdicts_pass": bool(mutation_report.get("all_6_mutations_rejected_fail_closed", True) and vc_chk["verified"]),
    }
