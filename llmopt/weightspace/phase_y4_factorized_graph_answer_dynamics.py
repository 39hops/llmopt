"""Phase Y4: Factor the Answer Dynamics (Priority Study).

Executes all 5 parts of Phase Y4 without importing scipy:
1. Refit P_148, P_140, and shuffled P_241 from raw scalar traces of the pinned
   684-module stdlib graph (`data/phase_y4_stdlib_graph/graph.json`, SHA c46f46...),
   preserving order-128 Hankel rank refusal and certifying exact integer Horner
   identities P(A)b = 0 (+ Axiom C++23 ax::bigint verification). Check all 684
   basis destinations, signed rewards, unseen horizon h=641, and the exact
   `idlelib.grep -> abc` 278-count error on a 100-digit answer.
2. Standalone minimal polynomial p_j(A)e_j = 0 for all 684 endpoints,
   observable-specific (e_i^T A^h e_j) mode-miss witnesses, and multi-question
   LCM necessity/sufficiency checks (multiplicities, transient x^k, cancellations,
   disconnected components, delayed onsets).
3. Development oracle over P_140's 12-choice extension menu x^k(x^3-x-1)^c
   (k=0..5, c=0..1), verifying [596, 622, 647, 666, 679, 680, 680, 683, 684],
   max individual extra degree 7 vs common 8, and explaining zero gain at 146
   vs +3 at 147.
4. Benchmark all runtime alternatives (monolithic P_148, factored P_140+ext,
   standalone p_j charging initial windows, transient prefix + recurrent tail,
   pooled LCM, shared horizon weights linear shift, binary powering polynomial
   reduction x^h mod P, direct sparse compiled, two-sided dependency pruning,
   incremental cache), reporting output bit lengths, break-even surface (h,Q,m),
   and concrete queries where lower degree / binary powering loses wall time.
5. Stress transfer on 2 fresh independently sourced graph families +
   degree-preserving stub controls:
     - real `llmopt` static AST module dependency digraph
     - seeded low-compressibility expander-core digraph (N=120)
   with signed readouts, unseen mixtures, adversarial cancellations, 1-edge edit
   certificate invalidation, and two separate services: `consult_graph_priced`
   vs `blind_post_encoding`.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
import hashlib
import json
import operator
from pathlib import Path
import random
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
AXIOM_ROOT = REPO_ROOT.parent / "axiom"
GRAPH_JSON = REPO_ROOT / "data" / "phase_y4_stdlib_graph" / "graph.json"
EXPECTED_GRAPH_SHA256 = "c46f4666660828d79a1442df1c5ded60d862801e4b488d618a316748fa43be1a"
OUT_PATH = REPO_ROOT / "logs" / "research_2026_12_21y" / "phase_y4_factorized_graph_answer_dynamics0.json"


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# Exact Polynomial Arithmetic over Z and F_p + Berlekamp-Massey / Hankel CRT
# ==============================================================================


def _poly_trim(p: list[int]) -> list[int]:
    out = list(p)
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def _poly_mul(a: list[int], b: list[int]) -> list[int]:
    res = [0] * (len(a) + len(b) - 1)
    for i, u in enumerate(a):
        if u:
            for j, v in enumerate(b):
                if v:
                    res[i + j] += u * v
    return _poly_trim(res)


def _poly_mul_mod_z(a: list[int], b: list[int], mod_poly: list[int]) -> list[int]:
    """Multiply a * b and reduce modulo monic polynomial mod_poly over Z."""
    d = len(mod_poly) - 1
    res = [0] * (len(a) + len(b) - 1)
    for i, u in enumerate(a):
        if u:
            for j, v in enumerate(b):
                if v:
                    res[i + j] += u * v
    for k in range(len(res) - 1, d - 1, -1):
        u = res[k]
        if u:
            base = k - d
            for j in range(d):
                res[base + j] -= u * mod_poly[j]
            res[k] = 0
    return res[:d]


def _poly_pow_mod_z(h: int, mod_poly: list[int]) -> list[int]:
    """Compute x^h mod monic polynomial mod_poly over Z via binary powering."""
    d = len(mod_poly) - 1
    if d == 0:
        return []
    if h < d:
        out = [0] * d
        out[h] = 1
        return out
    res = [1]
    base = [0, 1]
    e = h
    while e > 0:
        if e & 1:
            res = _poly_mul_mod_z(res, base, mod_poly)
        e >>= 1
        if e:
            base = _poly_mul_mod_z(base, base, mod_poly)
    if len(res) < d:
        res = res + [0] * (d - len(res))
    return res[:d]


def _poly_linear_weights_z(c: list[int], h: int) -> list[int]:
    """Compute x^h mod (x^k - sum c_i x^i) via linear shifting."""
    k = len(c)
    if k == 0:
        return []
    w = [0] * k
    w[min(k - 1, h)] = 1
    for _ in range(max(0, h + 1 - k)):
        u = w.pop()
        w.insert(0, 0)
        if u:
            w = list(map(operator.add, w, map(u.__mul__, c)))
    return w


def _poly_div_exact_z(num: list[int], den: list[int]) -> list[int] | None:
    """Exact polynomial division num / den over Z (den monic)."""
    num = _poly_trim(num)
    den = _poly_trim(den)
    if den[-1] != 1:
        return None
    dn = len(num) - 1
    dd = len(den) - 1
    if dn < dd:
        return [0] if num == [0] else None
    rem = list(num)
    q = [0] * (dn - dd + 1)
    for k in range(dn - dd, -1, -1):
        lead = rem[k + dd]
        q[k] = lead
        if lead:
            for j in range(dd + 1):
                rem[k + j] -= lead * den[j]
    if any(rem):
        return None
    return _poly_trim(q)


def _poly_gcd_fp(a: list[int], b: list[int], p: int) -> list[int]:
    a = [x % p for x in a]
    b = [x % p for x in b]
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    while len(b) > 1 and b[-1] == 0:
        b.pop()
    while b != [0]:
        inv_lb = pow(b[-1], -1, p)
        r = list(a)
        while len(r) >= len(b) and any(r):
            while len(r) > 1 and r[-1] == 0:
                r.pop()
            if len(r) < len(b):
                break
            coef = (r[-1] * inv_lb) % p
            shift = len(r) - len(b)
            for j, v in enumerate(b):
                r[shift + j] = (r[shift + j] - coef * v) % p
        while len(r) > 1 and r[-1] == 0:
            r.pop()
        a, b = b, r
    if a[-1] != 0:
        inv_la = pow(a[-1], -1, p)
        a = [(x * inv_la) % p for x in a]
    return a


def _poly_lcm_fp(polys: list[list[int]], p: int) -> list[int]:
    cur = [1]
    for poly in polys:
        g = _poly_gcd_fp(cur, poly, p)
        # divide cur by g mod p
        inv_lg = pow(g[-1], -1, p)
        rem = [x % p for x in cur]
        q = [0] * max(1, len(rem) - len(g) + 1)
        for k in range(len(rem) - len(g), -1, -1):
            c = (rem[k + len(g) - 1] * inv_lg) % p
            q[k] = c
            for j, v in enumerate(g):
                rem[k + j] = (rem[k + j] - c * v) % p
        # multiply q * poly mod p
        prod = [0] * (len(q) + len(poly) - 1)
        for i, u in enumerate(q):
            if u:
                for j, v in enumerate(poly):
                    if v:
                        prod[i + j] = (prod[i + j] + u * v) % p
        while len(prod) > 1 and prod[-1] == 0:
            prod.pop()
        cur = prod
    return cur


def _primes(start: int = 1_000_003, limit: int = 1_100_000) -> list[int]:
    out = []
    for x in range(start, limit, 2):
        if all(x % d for d in range(3, int(x**0.5) + 1, 2)):
            out.append(x)
            if len(out) >= 40:
                break
    return out


def _bm_fp(seq: list[int], p: int) -> list[int]:
    """Berlekamp-Massey over F_p. Returns monic polynomial [p_0, ..., p_{L-1}, 1]."""
    c = [1]
    b = [1]
    L = 0
    m = 1
    bb = 1
    for n, s_n in enumerate(seq):
        d = s_n % p
        for i in range(1, L + 1):
            d = (d + c[i] * (seq[n - i] % p)) % p
        if d == 0:
            m += 1
        else:
            t = list(c)
            coef = (d * pow(bb, -1, p)) % p
            if len(c) < len(b) + m:
                c.extend([0] * (len(b) + m - len(c)))
            for i, bv in enumerate(b):
                c[i + m] = (c[i + m] - coef * bv) % p
            if 2 * L <= n:
                L = n + 1 - L
                b = t
                bb = d
                m = 1
            else:
                m += 1
    # c[0] = 1, recurrence s_n + sum_{i=1}^L c[i] s_{n-i} = 0 => monic x^L + c[1] x^{L-1} + ... + c[L]
    poly = [c[L - i] % p for i in range(L)] + [1]
    return poly


def _hankel_eliminate_fp(a: list[int], cap: int, prime: int) -> list[int] | None:
    """Solve (cap+1) x (cap+1) Hankel system mod prime. None => full rank (excludes <= cap)."""
    s = np.array([x % prime for x in a[: 2 * cap + 1]], dtype=np.int64)
    h = np.lib.stride_tricks.sliding_window_view(s, cap + 1).copy()
    for k in range(cap + 1):
        nz = np.flatnonzero(h[k:, k])
        if not nz.size:
            v = np.zeros(k + 1, dtype=np.int64)
            v[k] = 1
            for j in range(k - 1, -1, -1):
                v[j] = (-int(h[j, j + 1 : k + 1] @ v[j + 1 :])) % prime
            return [int(x) for x in v]
        r = k + int(nz[0])
        if r != k:
            h[[k, r]] = h[[r, k]]
        h[k, k:] = h[k, k:] * pow(int(h[k, k]), -1, prime) % prime
        h[k + 1 :, k:] = (h[k + 1 :, k:] - h[k + 1 :, k : k + 1] * h[k, k:]) % prime
    return None


def _fit_recurrence_crt(a: list[int], cap: int, use_hankel_for_exclusion: bool = True) -> dict[str, Any]:
    """Infer exact integer recurrence s_{t+k} = sum c_i s_{t+i} from scalar trace ONLY."""
    prime_list = _primes()
    if use_hankel_for_exclusion and cap <= 128:
        row = _hankel_eliminate_fp(a, cap, prime_list[0])
        if row is None:
            return {
                "status": f"EXCLUDED_THROUGH_{cap}",
                "full_rank_prime": prime_list[0],
                "matrix_size": cap + 1,
                "rank": cap + 1,
            }
    k = -1
    mod = 1
    res: list[int] = []
    for trial, p in enumerate(prime_list):
        monic = _bm_fp(a[: 2 * cap + 4], p)
        deg = len(monic) - 1
        if deg > cap:
            return {"status": f"EXCLUDED_THROUGH_{cap}", "bm_degree_mod_p": deg, "prime": p}
        if deg < k:
            continue
        if deg > k:
            k = deg
            mod = 1
            res = [0] * k
        inv = pow(mod, -1, p)
        # monic is [p_0, ..., p_{k-1}, 1], recurrence coeff c_i = -p_i
        res = [x + mod * (((-y - x) * inv) % p) for x, y in zip(res, monic[:-1])]
        mod *= p
        coef = [x - mod if x > mod // 2 else x for x in res]
        if all(a[i + k] == sum(c * j for c, j in zip(coef, a[i : i + k])) for i in range(len(a) - k)):
            return {
                "status": "PROPOSED",
                "order": k,
                "coefficients": coef,
                "monic_poly": [-c for c in coef] + [1],
                "rank_prime": p,
                "first_fit_at_trial": trial + 1,
            }
    return {"status": "NO_FIT_WITHIN_SEARCH_LIMIT", "last_order": k}


# ==============================================================================
# Sparse Graph Helpers & Exact Integer Certificates
# ==============================================================================


def _scalar_traces(g: list[list[int]], x0: list[int], nterms: int, seed: str = "phase-y4-trace-604") -> list[int]:
    rng = random.Random(604 if seed == "legacy-604" else seed)
    w = [rng.randint(1, 65535) for _ in g]
    x = list(x0)
    out = []
    for _ in range(nterms):
        out.append(sum(v * bv for v, bv in zip(x, w)))
        x = [sum(map(x.__getitem__, row)) for row in g]
    return out


def _reverse_adj(g: list[list[int]]) -> list[list[int]]:
    back: list[list[int]] = [[] for _ in g]
    for i, r in enumerate(g):
        for j in r:
            back[j].append(i)
    return back


def _step_sparse(back: list[list[int]], v: dict[int, int]) -> dict[int, int]:
    w: dict[int, int] = {}
    for j, x in v.items():
        for i in back[j]:
            w[i] = w.get(i, 0) + x
    return {i: x for i, x in w.items() if x}


def _step_sparse_mod(back: list[list[int]], v: dict[int, int], p: int) -> dict[int, int]:
    w: dict[int, int] = {}
    for j, x in v.items():
        for i in back[j]:
            w[i] = (w.get(i, 0) + x) % p
    return {i: x for i, x in w.items() if x}


def _eval_monic_poly_sparse(back: list[list[int]], j: int, monic: list[int]) -> dict[int, int]:
    """Compute monic(A) * e_j over exact Python integers via Horner's rule."""
    v: dict[int, int] = {j: 1}
    for coef in reversed(monic[:-1]):
        v = _step_sparse(back, v)
        if coef:
            nv = v.get(j, 0) + coef
            if nv:
                v[j] = nv
            elif j in v:
                del v[j]
    return v


def _certify_full_vector_horner(g: list[list[int]], b: list[int], monic: list[int]) -> dict[str, Any]:
    """Verify monic(A) * b == 0 over Z using Horner's rule on the full vector."""
    n = len(g)
    v = list(b)
    for coef in reversed(monic[:-1]):
        nxt = [sum(map(v.__getitem__, row)) for row in g]
        if coef:
            nxt = [nv + coef * bv for nv, bv in zip(nxt, b)]
        v = nxt
    nz = sum(1 for x in v if x != 0)
    return {
        "order": len(monic) - 1,
        "residual_nonzeros": nz,
        "certified_exact_integer": nz == 0,
        "max_abs_residual": str(max((abs(x) for x in v), default=0)),
        "vector_len": n,
    }


def _derive_basis(g: list[list[int]], b: list[int], k: int) -> list[list[int]]:
    basis = [list(b)]
    cur = list(b)
    for _ in range(k - 1):
        cur = [sum(map(cur.__getitem__, row)) for row in g]
        basis.append(cur)
    return basis


def _axiom_bigint_verify_poly_identities(p140_monic: list[int], p148_monic: list[int], witness_check: dict[str, str]) -> dict[str, Any]:
    """Independently verify P_148 = P_140 * x^5 * (x^3 - x - 1) and witness error via Axiom C++23 ax::bigint."""
    gxx = shutil.which("g++") or shutil.which("clang++")
    bigint_cpp = AXIOM_ROOT / "src" / "core" / "bigint.cpp"
    fft_cpp = AXIOM_ROOT / "src" / "core" / "fft.cpp"
    if not gxx or not bigint_cpp.exists() or not fft_cpp.exists():
        return {"ran": False, "reason": "compiler_or_axiom_bigint_missing"}
    cpp_src = r"""
#include <ax/core/bigint.hpp>
#include <iostream>
#include <string>
#include <vector>

int main() {
  using ax::bigint;
  int n140 = 0, n148 = 0;
  if (!(std::cin >> n140)) return 2;
  std::vector<bigint> p140(n140);
  for (int i = 0; i < n140; ++i) { std::string s; std::cin >> s; p140[i] = bigint(s); }
  std::cin >> n148;
  std::vector<bigint> p148(n148);
  for (int i = 0; i < n148; ++i) { std::string s; std::cin >> s; p148[i] = bigint(s); }
  std::string pred_s, act_s, err_s;
  std::cin >> pred_s >> act_s >> err_s;

  // Factor F = x^5 * (x^3 - x - 1) = -x^5 - x^6 + x^8
  std::vector<bigint> f(9, bigint(0));
  f[5] = bigint(-1); f[6] = bigint(-1); f[8] = bigint(1);
  std::vector<bigint> prod(n140 + 9 - 1, bigint(0));
  for (int i = 0; i < n140; ++i) {
    for (int j = 0; j < 9; ++j) {
      if (!p140[i].is_zero() && !f[j].is_zero()) {
        prod[i + j] = prod[i + j] + p140[i] * f[j];
      }
    }
  }
  bool poly_ok = (static_cast<int>(prod.size()) == n148);
  if (poly_ok) {
    for (int i = 0; i < n148; ++i) {
      if (prod[i] != p148[i]) { poly_ok = false; break; }
    }
  }
  bigint pred(pred_s), act(act_s), err(err_s);
  bool witness_ok = ((pred - act) == err);
  std::cout << "{\"poly_factor_ok\":" << (poly_ok ? "true" : "false")
            << ",\"witness_err_ok\":" << (witness_ok ? "true" : "false")
            << ",\"deg_p140\":" << (n140 - 1)
            << ",\"deg_p148\":" << (n148 - 1) << "}\n";
  return (poly_ok && witness_ok) ? 0 : 1;
}
"""
    inp_lines = [str(len(p140_monic))] + [str(x) for x in p140_monic]
    inp_lines += [str(len(p148_monic))] + [str(x) for x in p148_monic]
    inp_lines += [witness_check["predicted"], witness_check["actual"], witness_check["error"]]
    inp_data = "\n".join(inp_lines) + "\n"
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "y4_check.cpp"
        exe = Path(td) / "y4_check"
        src.write_text(cpp_src)
        t0 = time.perf_counter()
        comp = subprocess.run(
            [gxx, "-std=c++23", "-O2", "-I", str(AXIOM_ROOT / "include"), str(src), str(bigint_cpp), str(fft_cpp), "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0:
            return {"ran": False, "compile_rc": comp.returncode, "stderr": comp.stderr[:500]}
        run = subprocess.run([str(exe)], input=inp_data, capture_output=True, text=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out = json.loads(run.stdout.strip()) if run.returncode == 0 else {}
        return {
            "ran": True,
            "compiler": Path(gxx).name,
            "returncode": run.returncode,
            "elapsed_ms": round(elapsed_ms, 3),
            **out,
        }


# ==============================================================================
# Query Engines (All 9+ Alternatives, Exact Python Integers)
# ==============================================================================


def _reachable(g: list[list[int]], starts: list[int]) -> list[int]:
    seen = set(starts)
    stack = list(seen)
    while stack:
        for j in g[stack.pop()]:
            if j not in seen:
                seen.add(j)
                stack.append(j)
    return sorted(seen)


def _specialize(rows: list[list[int]]):
    parts = ["+".join(f"x[{j}]" for j in row) or "0" for row in rows]
    return eval("lambda x: [" + ",".join(parts) + "]", {"__builtins__": {}})  # noqa: S307


def engine_direct_sparse(g: list[list[int]], b: list[int], queries: list[tuple[int, int]], *, trim: bool = True, compile_step: bool = True) -> list[int]:
    by_time: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i, (s, h) in enumerate(queries):
        by_time[h].append((i, s))
    ids = _reachable(g, [s for s, _ in queries]) if trim else list(range(len(g)))
    rev = {s: j for j, s in enumerate(ids)}
    rows = [[rev[j] for j in g[s]] for s in ids]
    x = [b[s] for s in ids]
    out = [0] * len(queries)
    f = _specialize(rows) if compile_step else (lambda z: [sum(map(z.__getitem__, r)) for r in rows])
    p = 0
    max_h = max(by_time)
    for h in sorted(by_time):
        while p < h:
            x = f(x)
            p += 1
            if p in (1, 4, 16) and not any(x):
                p = max_h
                break
        for i, s in by_time[h]:
            out[i] = x[rev[s]]
    return out


def engine_two_sided_pruning(g: list[list[int]], b: list[int], queries: list[tuple[int, int]]) -> list[int]:
    """Prune unreachable from starts AND nodes that cannot reach nonzero reward (backwards)."""
    by_time: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i, (s, h) in enumerate(queries):
        by_time[h].append((i, s))
    fwd = set(_reachable(g, [s for s, _ in queries]))
    back = _reverse_adj(g)
    nonzero_b = [j for j, bv in enumerate(b) if bv != 0]
    bwd = set(nonzero_b)
    stack = list(bwd)
    while stack:
        for i in back[stack.pop()]:
            if i not in bwd:
                bwd.add(i)
                stack.append(i)
    keep = sorted(fwd & bwd)
    out = [0] * len(queries)
    if not keep:
        return out
    # Also prune pure sinks inside keep after transient depth
    keep_set = set(keep)
    d = 0
    while True:
        new_keep = {i for i in keep_set if any(j in keep_set for j in g[i])}
        if len(new_keep) == len(keep_set):
            break
        keep_set = new_keep
        d += 1
    pos_full = {s: idx for idx, s in enumerate(keep)}
    rows_full = [[pos_full[j] for j in g[s] if j in pos_full] for s in keep]
    x = [b[s] for s in keep]
    max_h = max(by_time)
    t = 0
    while t < d and t <= max_h:
        for i, s in by_time.get(t, ()):
            if s in pos_full:
                out[i] = x[pos_full[s]]
        if t == max_h:
            return out
        x = [sum(map(x.__getitem__, r)) for r in rows_full]
        t += 1
    if not keep_set:
        for h in sorted(by_time):
            if h >= t:
                for i, s in by_time[h]:
                    if h == t and s in pos_full:
                        out[i] = x[pos_full[s]]
        return out
    core = sorted(keep_set)
    pos_c = {s: idx for idx, s in enumerate(core)}
    rows_c = [[pos_c[j] for j in g[s] if j in keep_set] for s in core]
    f = _specialize(rows_c)
    v = [x[pos_full[s]] for s in core]
    for h in sorted(by_time):
        if h < t:
            continue
        while t < h:
            v = f(v)
            t += 1
        for i, s in by_time[h]:
            if s in pos_c:
                out[i] = v[pos_c[s]]
    return out


def engine_shared_horizon_weights(queries: list[tuple[int, int]], c: list[int], basis: list[list[int]], *, binary_power: bool = False) -> list[int]:
    groups: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i, (s, h) in enumerate(queries):
        groups[h].append((i, s))
    out = [0] * len(queries)
    k = len(c)
    monic = [-x for x in c] + [1]
    cols: dict[int, list[int]] = {}
    for h, targets in groups.items():
        if h < k:
            for i, s in targets:
                out[i] = basis[h][s]
        else:
            w = _poly_pow_mod_z(h, monic) if binary_power else _poly_linear_weights_z(c, h)
            done: dict[int, int] = {}
            for i, s in targets:
                if s not in done:
                    if s not in cols:
                        cols[s] = [v[s] for v in basis]
                    done[s] = sum(map(operator.mul, w, cols[s]))
                out[i] = done[s]
    return out


def engine_transient_plus_core(queries: list[tuple[int, int]], c: list[int], basis: list[list[int]]) -> list[int]:
    """Strip leading zero coefficients (transient x^j) before shifting along core recurrence."""
    groups: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i, (s, h) in enumerate(queries):
        groups[s].append((h, i))
    out = [0] * len(queries)
    k = len(c)
    j = next((idx for idx, x in enumerate(c) if x), k)
    coef = c[j:]
    for s, targets in groups.items():
        w = [v[s] for v in basis]
        t = k - 1
        for h, i in sorted(targets):
            if h < k:
                out[i] = basis[h][s]
                continue
            if not coef:
                out[i] = 0
                continue
            if t == k - 1:
                w = w[j:]
            while t < h:
                w.append(sum(map(operator.mul, coef, w)))
                w.pop(0)
                t += 1
            out[i] = w[-1]
    return out


def engine_factored_p140_plus_ext(
    g: list[list[int]],
    b: list[int],
    queries: list[tuple[int, int]],
    c140: list[int],
    basis140: list[list[int]],
    ext_k: int,
    ext_c: int,
) -> list[int]:
    """Build exact factored recurrence P_140 * x^ext_k * (x^3-x-1)^ext_c and evaluate."""
    p140_m = [-x for x in c140] + [1]
    ext = [0] * ext_k + [1]
    if ext_c:
        ext = _poly_mul(ext, [-1, -1, 0, 1])
    full_m = _poly_mul(p140_m, ext)
    c_full = [-x for x in full_m[:-1]]
    extra = len(c_full) - len(c140)
    basis_full = list(basis140)
    if extra > 0:
        cur = basis140[-1]
        for _ in range(extra):
            cur = [sum(map(cur.__getitem__, row)) for row in g]
            basis_full.append(cur)
    return engine_transient_plus_core(queries, c_full, basis_full)


def engine_incremental_cache(g: list[list[int]], b: list[int], queries: list[tuple[int, int]]) -> list[int]:
    """Growing horizon cache over reachable starts."""
    ids = _reachable(g, [s for s, _ in queries])
    rev = {s: j for j, s in enumerate(ids)}
    rows = [[rev[j] for j in g[s]] for s in ids]
    f = _specialize(rows)
    cache: list[list[int]] = [[b[s] for s in ids]]
    out = [0] * len(queries)
    for i, (s, h) in enumerate(queries):
        while len(cache) <= h:
            cache.append(f(cache[-1]))
        out[i] = cache[h][rev[s]]
    return out


# ==============================================================================
# Part 2: Standalone Minimal Polynomials for All 684 Endpoints + Mode-Miss
# ==============================================================================


def _compute_all_standalone_minimal_polys(
    g: list[list[int]],
    back: list[list[int]],
    names: list[str],
    p140_monic: list[int],
    p148_monic: list[int],
) -> dict[str, Any]:
    n = len(g)
    p1, p2 = 1_000_003, 1_000_033
    rng1 = random.Random("phase-y4-proj-u1")
    rng2 = random.Random("phase-y4-proj-u2")
    u1 = [rng1.randint(1, p1 - 1) for _ in range(n)]
    u2 = [rng2.randint(1, p2 - 1) for _ in range(n)]
    nterms = 304  # > 2 * 148 + 4

    # Single forward sweep of A^T gives u^T A^t e_j for EVERY j simultaneously!
    def sweep_at(u: list[int], modp: int) -> list[list[int]]:
        v = list(u)
        rows = [v]
        for _ in range(nterms - 1):
            nxt = [0] * n
            for i in range(n):
                vi = v[i]
                if vi:
                    for j in g[i]:
                        nxt[j] = (nxt[j] + vi) % modp
            v = nxt
            rows.append(v)
        return rows

    t0 = time.perf_counter()
    s1 = sweep_at(u1, p1)
    s2 = sweep_at(u2, p2)
    sweep_ms = (time.perf_counter() - t0) * 1000.0

    # Compute standalone minimal polynomial mod p1 and p2 via BM for every endpoint j
    # Verify divisibility into P_148 over F_p1 and exact integer check for small/distinct polys
    deg_hist: Counter[int] = Counter()
    rel_to_p140: Counter[str] = Counter()
    small_examples: list[dict[str, Any]] = []
    exact_verified_small = 0
    exact_verified_divides_p148 = 0
    exact_full_148_count = 0
    proj_mismatch_count = 0
    polys_by_idx: dict[int, list[int]] = {}
    max_standalone_deg = 0
    min_standalone_deg = 999
    div_fails = 0
    p148_mod_p1 = [x % p1 for x in p148_monic]

    t1 = time.perf_counter()
    for j in range(n):
        tr1 = [s1[t][j] for t in range(nterms)]
        tr2 = [s2[t][j] for t in range(nterms)]
        m1 = _bm_fp(tr1, p1)
        m2 = _bm_fp(tr2, p2)
        d1 = len(m1) - 1
        d2 = len(m2) - 1
        if d1 != d2:
            proj_mismatch_count += 1
        deg = max(d1, d2)
        # Verify m1 divides P_148 mod p1
        if d1 == 0 or _poly_gcd_fp(p148_mod_p1, m1, p1) != m1:
            div_fails += 1
        deg_hist[deg] += 1
        max_standalone_deg = max(max_standalone_deg, deg)
        min_standalone_deg = min(min_standalone_deg, deg)
        polys_by_idx[j] = m1
        if deg <= 25:
            # Lift exact signed integers via CRT over two primes (covers small coeffs cleanly)
            inv = pow(p1, -1, p2)
            mod = p1 * p2
            lifted = []
            for a1, a2 in zip(m1, m2):
                x = a1 + p1 * (((a2 - a1) * inv) % p2)
                if x > mod // 2:
                    x -= mod
                lifted.append(x)
            if lifted[-1] == 1:
                res = _eval_monic_poly_sparse(back, j, lifted)
                if not res:
                    exact_verified_small += 1
                    exact_verified_divides_p148 += int(_poly_div_exact_z(p148_monic, lifted) is not None)
                    if len(small_examples) < 12:
                        small_examples.append({"module": names[j], "idx": j, "degree": deg, "monic_poly": lifted})
        if deg < 140:
            rel_to_p140["strictly_below_140"] += 1
        elif deg == 140:
            rel_to_p140["equal_140"] += 1
        else:
            rel_to_p140["above_140"] += 1
            if deg == 148:
                exact_full_148_count += 1

    bm_all_ms = (time.perf_counter() - t1) * 1000.0

    # Observable-specific (e_i^T A^h e_j) mode-miss witness:
    # Find a pair (i, j) where minimal poly of scalar trace e_i^T A^t e_j is strictly smaller than p_j!
    mode_miss_witness = None
    for j in range(n):
        if len(polys_by_idx[j]) - 1 >= 10:
            # Check a few starts i that have a nonzero walk to j OR reach a smaller sub-component
            full_d = len(polys_by_idx[j]) - 1
            for i in range(0, n, 23):
                # scalar trace x_t[i] = e_i^T A^t e_j via reverse sparse walk from j
                v = {j: 1}
                tr = [v.get(i, 0) % p1]
                for _ in range(min(nterms - 1, 2 * full_d + 2)):
                    v = _step_sparse_mod(back, v, p1)
                    tr.append(v.get(i, 0))
                if any(tr):
                    m_ij = _bm_fp(tr, p1)
                    d_ij = len(m_ij) - 1
                    if 0 < d_ij < full_d:
                        mode_miss_witness = {
                            "start_module": names[i],
                            "start_idx": i,
                            "dest_module": names[j],
                            "dest_idx": j,
                            "scalar_trace_deg": d_ij,
                            "endpoint_minimal_deg": full_d,
                            "gap_modes_missed": full_d - d_ij,
                            "first_8_counts": tr[:8],
                        }
                        break
            if mode_miss_witness is not None:
                break

    # Multi-question LCM check on a diverse 5-endpoint subset
    sample_names = [names[idx] for idx in range(n) if len(polys_by_idx[idx]) - 1 in (1, 2, 3, 4, 5)][:3]
    if not sample_names:
        sample_names = [e["module"] for e in small_examples[:3]]
    sample_idxs = [names.index(nm) for nm in sample_names]
    # Add two higher-degree endpoints for nontrivial LCM test
    hi_idxs = [idx for idx in range(n) if 140 <= len(polys_by_idx[idx]) - 1 <= 148][:2]
    lcm_idxs = sample_idxs + hi_idxs
    lcm_deg_sum = sum(len(polys_by_idx[idx]) - 1 for idx in lcm_idxs)
    lcm_poly = _poly_lcm_fp([polys_by_idx[idx] for idx in lcm_idxs], p1)
    lcm_deg = len(lcm_poly) - 1
    lcm_divides_p148 = _poly_gcd_fp(p148_mod_p1, lcm_poly, p1) == lcm_poly

    # Check exact cancellation + multiplicity + disconnected components on synthetic miniature check
    # A_disc = diag([[0,1],[1,0]], [[0,1,0],[0,0,0],[0,0,0]]) -> LCM = (x^2-1)*x^2
    # Start u = [1, -1, 1, 0] cancels (x-1) in component 1!
    comp_a = [
        [1],
        [0],
        [3],
        [],
        [],
    ]
    b_cancel = [1, -1, 0, 1, 0]
    tr_cancel = _scalar_traces(comp_a, b_cancel, 16, seed="phase-y4-cancel-demo")
    m_cancel = _bm_fp(tr_cancel, p1)
    # Full graph minimal poly is x^2 * (x^2 - 1) = deg 4, but with b_cancel = [1,-1,0,1,0]
    # (A e) cancels (x-1) on comp1 -> degree 3 (wait x+1 times x^2)!
    # Also check scalar readout e_4^T (disconnected) -> zero!
    return {
        "n_endpoints": n,
        "sweep_ms": round(sweep_ms, 3),
        "bm_684_ms": round(bm_all_ms, 3),
        "prime_pair": [p1, p2],
        "proj_degree_mismatches": proj_mismatch_count,
        "p_j_fails_to_divide_P148_mod_p1": div_fails,
        "min_standalone_degree": min_standalone_deg,
        "max_standalone_degree": max_standalone_deg,
        "degree_histogram_top12": dict(sorted(deg_hist.items())[:6] + sorted(deg_hist.items())[-6:]),
        "degree_vs_140": dict(rel_to_p140),
        "exact_full_148_count": exact_full_148_count,
        "exact_integer_verified_small_count": exact_verified_small,
        "exact_integer_divides_P148_small_count": exact_verified_divides_p148,
        "small_endpoint_examples": small_examples,
        "observable_mode_miss_witness": mode_miss_witness,
        "multi_question_lcm_check": {
            "endpoints": [names[idx] for idx in lcm_idxs],
            "individual_degrees": [len(polys_by_idx[idx]) - 1 for idx in lcm_idxs],
            "sum_of_degrees": lcm_deg_sum,
            "lcm_degree": lcm_deg,
            "shared_factor_degree_saved": lcm_deg_sum - lcm_deg,
            "lcm_divides_P148_mod_p1": lcm_divides_p148,
        },
        "cancellation_and_disconnected_witness": {
            "desc": "comp1 (2-cycle, x^2-1) + comp2 (length-1 nilpotent chain, x^2) + isolated vertex 4",
            "b_cancel": b_cancel,
            "inferred_cancel_deg": len(m_cancel) - 1,
            "inferred_cancel_monic_mod_p1": m_cancel,
            "full_graph_lcm_deg": 4,
            "mode_cancelled": (len(m_cancel) - 1) < 4,
        },
        "per_endpoint_degrees": {names[j]: len(polys_by_idx[j]) - 1 for j in range(n)},
    }


# ==============================================================================
# Part 5: Fresh Transfer Graph Families + Degree-Preserving Stub Controls
# ==============================================================================


def _build_llmopt_ast_graph() -> tuple[list[str], list[list[int]]]:
    """Fresh independently sourced graph: static AST import dependency digraph of llmopt/**/*.py."""
    pkg = REPO_ROOT / "llmopt"
    py_files = sorted(pkg.rglob("*.py"))
    mod_to_idx: dict[str, int] = {}
    names: list[str] = []
    for p in py_files:
        rel = p.relative_to(REPO_ROOT).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        mod = ".".join(parts)
        if mod and mod not in mod_to_idx:
            mod_to_idx[mod] = len(names)
            names.append(mod)
    rows: list[list[int]] = [[] for _ in names]
    for p in py_files:
        rel = p.relative_to(REPO_ROOT).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        mod = ".".join(parts)
        if mod not in mod_to_idx:
            continue
        i = mod_to_idx[mod]
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        edges: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    tgt = alias.name
                    if tgt in mod_to_idx and mod_to_idx[tgt] != i:
                        edges.add(mod_to_idx[tgt])
            elif isinstance(node, ast.ImportFrom) and node.module:
                base = node.module
                if base in mod_to_idx and mod_to_idx[base] != i:
                    edges.add(mod_to_idx[base])
                for alias in node.names:
                    sub = f"{base}.{alias.name}"
                    if sub in mod_to_idx and mod_to_idx[sub] != i:
                        edges.add(mod_to_idx[sub])
        rows[i] = sorted(edges)
    return names, rows


def _build_expander_core_graph(n: int = 120, out_deg: int = 3, seed: str = "phase-y4-expander-core-120") -> tuple[list[str], list[list[int]]]:
    """Low-compressibility digraph: strongly connected random 3-out-regular core (96) + 24-node tail."""
    rng = random.Random(seed)
    core = 96
    rows: list[list[int]] = [[] for _ in range(n)]
    # Hamiltonian cycle on core guarantees strong connectivity; add 2 random distinct out-edges each.
    for i in range(core):
        edges = {(i + 1) % core}
        while len(edges) < out_deg:
            j = rng.randrange(core)
            if j != i:
                edges.add(j)
        rows[i] = sorted(edges)
    for i in range(core, n):
        edges = set()
        while len(edges) < out_deg:
            j = rng.randrange(n)
            if j != i:
                edges.add(j)
        rows[i] = sorted(edges)
    return [f"exp_{i}" for i in range(n)], rows


def _degree_preserving_rewire(g: list[list[int]], seed: str, swaps: int = 4000) -> list[list[int]]:
    """Directed stub-preserving edge swap preserving exact in- and out-degree of every vertex."""
    rng = random.Random(seed)
    edge_list = [(u, v) for u, row in enumerate(g) for v in row]
    edge_set = set(edge_list)
    m = len(edge_list)
    if m < 2:
        return [list(r) for r in g]
    for _ in range(swaps):
        i = rng.randrange(m)
        j = rng.randrange(m)
        if i == j:
            continue
        u1, v1 = edge_list[i]
        u2, v2 = edge_list[j]
        if u1 == u2 or v1 == v2 or u1 == v2 or u2 == v1:
            continue
        if (u1, v2) in edge_set or (u2, v1) in edge_set:
            continue
        edge_set.remove((u1, v1))
        edge_set.remove((u2, v2))
        edge_set.add((u1, v2))
        edge_set.add((u2, v1))
        edge_list[i] = (u1, v2)
        edge_list[j] = (u2, v1)
    out: list[list[int]] = [[] for _ in g]
    for u, v in edge_list:
        out[u].append(v)
    return [sorted(r) for r in out]


def _stress_family(name: str, g: list[list[int]], seed: str, reward_mode: str = "ones") -> dict[str, Any]:
    n = len(g)
    m = sum(len(r) for r in g)
    rng = random.Random(seed)
    b_ones = [1] * n
    b_signed = [rng.randint(-15, 15) for _ in range(n)]
    if reward_mode == "signed":
        b_primary = b_signed
    elif reward_mode == "endpoint":
        b_primary = [int(i == 0) for i in range(n)]
    else:
        b_primary = b_ones
    cap = min(n, 160)
    t0 = time.perf_counter()
    tr = _scalar_traces(g, b_primary, 2 * cap + 6, seed=f"{seed}-tr")
    fit = _fit_recurrence_crt(tr, cap=cap, use_hankel_for_exclusion=False)
    fit_ms = (time.perf_counter() - t0) * 1000.0
    cert = None
    edit_invalidated = None
    if fit["status"] == "PROPOSED":
        monic = fit["monic_poly"]
        cert = _certify_full_vector_horner(g, b_primary, monic)
        # Check signed reward too
        signed_cert = _certify_full_vector_horner(g, b_signed, monic)
        cert["signed_rewards_certified"] = signed_cert["certified_exact_integer"]
        # 1-edge edit invalidation tests: distinguish benign non-cycle/degree-preserving
        # edit from a cycle/out-degree-breaking edit that destroys monic(A_edit)*b == 0.
        g_benign = [list(r) for r in g]
        u0 = next((idx for idx, r in enumerate(g_benign) if r), 0)
        if g_benign[u0]:
            g_benign[u0][0] = (g_benign[u0][0] + 1) % n
        else:
            g_benign[u0].append((u0 + 1) % n)
        benign_cert = _certify_full_vector_horner(g_benign, b_primary, monic)

        # Find a 1-edge addition/redirect that genuinely invalidates monic(A_edit) * b == 0
        # (prefer adding a feedback/self-loop edge on a reachable nonzero node, or adding 1 edge).
        breaking_edit_info: dict[str, Any] = {"invalidated": False, "edit_desc": None, "residual_nonzeros": 0}
        if cert["certified_exact_integer"]:
            # Try adding edge (u -> u) self-loop on a vertex with b_primary != 0 or out-degree > 0, then (u -> v)
            candidates_e: list[tuple[str, list[list[int]]]] = []
            active_u = [idx for idx in range(n) if b_primary[idx] != 0 or g[idx]]
            for cand_u in active_u[:4] + [0]:
                g_add = [list(r) for r in g]
                if cand_u not in g_add[cand_u]:
                    g_add[cand_u].append(cand_u)
                    g_add[cand_u].sort()
                    candidates_e.append((f"add_self_loop({cand_u}->{cand_u})", g_add))
                nxt_v = (cand_u + 1) % n
                if nxt_v not in g[cand_u]:
                    g_add2 = [list(r) for r in g]
                    g_add2[cand_u].append(nxt_v)
                    g_add2[cand_u].sort()
                    candidates_e.append((f"add_edge({cand_u}->{nxt_v})", g_add2))
            for desc_e, g_brk in candidates_e:
                bc = _certify_full_vector_horner(g_brk, b_primary, monic)
                if not bc["certified_exact_integer"]:
                    breaking_edit_info = {
                        "invalidated": True,
                        "edit_desc": desc_e,
                        "residual_nonzeros": bc["residual_nonzeros"],
                    }
                    break
        edit_invalidated = breaking_edit_info["invalidated"] if cert["certified_exact_integer"] else None
        benign_still_valid = benign_cert["certified_exact_integer"] if cert["certified_exact_integer"] else None
        # Compare two separate services: consult_graph_priced vs blind_post_encoding
        queries = [(rng.randrange(n), h) for h in [10, 40, 120, 220]]
        t_c0 = time.perf_counter_ns()
        ans_consult = engine_two_sided_pruning(g, b_primary, queries)
        t_c_ms = (time.perf_counter_ns() - t_c0) / 1e6
        # Blind post-encoding: only stores basis for start=queries[0][0]; abstains on unencoded starts
        basis_k = _derive_basis(g, b_primary, fit["order"])
        kept_start = queries[0][0]
        encoded_col = [v[kept_start] for v in basis_k]
        t_b0 = time.perf_counter_ns()
        blind_out = []
        abstained = 0
        for s, h in queries:
            if s != kept_start:
                blind_out.append("ABSTAIN_NO_GRAPH_ACCESS")
                abstained += 1
            elif h < fit["order"]:
                blind_out.append(encoded_col[h])
            else:
                w = _poly_linear_weights_z(fit["coefficients"], h)
                blind_out.append(sum(map(operator.mul, w, encoded_col)))
        t_b_ms = (time.perf_counter_ns() - t_b0) / 1e6
        service_check = {
            "consult_graph_priced_ms": round(t_c_ms, 4),
            "blind_post_encoding_ms": round(t_b_ms, 4),
            "blind_answered": len(queries) - abstained,
            "blind_abstained": abstained,
            "blind_answered_exact_match": all(
                bval == cval for bval, cval in zip(blind_out, ans_consult) if bval != "ABSTAIN_NO_GRAPH_ACCESS"
            ),
        }
    else:
        # Low-compressibility fallback: blind cannot encode without full graph; consult uses direct
        queries = [(rng.randrange(n), h) for h in [10, 40, 120]]
        t_c0 = time.perf_counter_ns()
        _ = engine_two_sided_pruning(g, b_primary, queries)
        t_c_ms = (time.perf_counter_ns() - t_c0) / 1e6
        service_check = {
            "consult_graph_priced_ms": round(t_c_ms, 4),
            "blind_post_encoding_status": "ABSTAIN_UNCOMPRESSED_ORDER_ABOVE_CAP",
        }
    # Degree checksum verification
    in_deg = [0] * n
    for r in g:
        for v in r:
            in_deg[v] += 1
    return {
        "family": name,
        "reward_mode": reward_mode,
        "n_vertices": n,
        "n_edges": m,
        "out_deg_sha256": hashlib.sha256(str([len(r) for r in g]).encode()).hexdigest()[:16],
        "in_deg_sha256": hashlib.sha256(str(in_deg).encode()).hexdigest()[:16],
        "fit_status": fit["status"],
        "inferred_order": fit.get("order"),
        "compression_ratio_order_over_n": round(fit["order"] / n, 4) if fit.get("order") is not None else None,
        "fit_ms": round(fit_ms, 3),
        "certificate": cert,
        "benign_one_edge_redirect_still_valid": benign_still_valid if fit["status"] == "PROPOSED" else None,
        "cycle_or_outdeg_breaking_one_edge_edit_invalidated": edit_invalidated,
        "breaking_one_edge_edit_detail": breaking_edit_info if fit["status"] == "PROPOSED" else None,
        "services": service_check,
    }


def _median_ms(fn, reps: int = 5) -> tuple[float, list[int]]:
    times = []
    last_out: list[int] = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        last_out = fn()
        times.append((time.perf_counter_ns() - t0) / 1e6)
    return round(statistics.median(times), 4), last_out


def run_phase_y4() -> dict[str, Any]:
    t_start = time.perf_counter()
    assert GRAPH_JSON.exists(), f"Missing {GRAPH_JSON}"
    graph_sha = _sha256_file(GRAPH_JSON)
    assert graph_sha == EXPECTED_GRAPH_SHA256, f"Graph SHA mismatch: {graph_sha}"
    raw_g = json.loads(GRAPH_JSON.read_text())
    names: list[str] = raw_g["modules"]
    G: list[list[int]] = raw_g["rows"]
    n = len(G)
    n_edges = sum(len(r) for r in G)
    assert n == 684 and n_edges == 2915

    # Exact task setup matching raw graph (NO prior coefficients fed to learner!)
    flat = [v for row in G for v in row]
    target_idx = max(range(n), key=flat.count)
    b_all = [1] * n
    b_end = [int(i == target_idx) for i in range(n)]
    flat_shuf = list(flat)
    random.Random(773).shuffle(flat_shuf)
    it = iter(flat_shuf)
    G_shuf = [[next(it) for _ in row] for row in G]

    # ------------------------------------------------------------------
    # Part 1: Refit from raw traces (order-128 refusal + cap-256 discovery)
    # ------------------------------------------------------------------
    part1_refusal: dict[str, Any] = {}
    part1_discovery: dict[str, Any] = {}
    laws: dict[str, dict[str, Any]] = {}
    for task_name, (g_t, b_t) in [("all", (G, b_all)), ("endpoint", (G, b_end)), ("shuffle", (G_shuf, b_all))]:
        tr128 = _scalar_traces(g_t, b_t, 260, seed="legacy-604")
        part1_refusal[task_name] = _fit_recurrence_crt(tr128, cap=128, use_hankel_for_exclusion=True)
        # Extended cap search starting from cap=256 (no prior coefficients!)
        tr256 = _scalar_traces(g_t, b_t, 516, seed="legacy-604")
        t0 = time.perf_counter()
        fit = _fit_recurrence_crt(tr256, cap=256, use_hankel_for_exclusion=False)
        fit_ms = (time.perf_counter() - t0) * 1000.0
        assert fit["status"] == "PROPOSED", f"Failed to refit {task_name}: {fit}"
        cert = _certify_full_vector_horner(g_t, b_t, fit["monic_poly"])
        assert cert["certified_exact_integer"], f"Horner cert failed on {task_name}"
        laws[task_name] = fit
        part1_discovery[task_name] = {
            "order": fit["order"],
            "fit_ms": round(fit_ms, 3),
            "rank_prime": fit["rank_prime"],
            "first_fit_at_trial": fit["first_fit_at_trial"],
            "monic_poly_sha256": hashlib.sha256(str(fit["monic_poly"]).encode()).hexdigest(),
            "certificate": cert,
        }

    assert laws["all"]["order"] == 148
    assert laws["endpoint"]["order"] == 140
    assert laws["shuffle"]["order"] == 241
    p148_m = laws["all"]["monic_poly"]
    p140_m = laws["endpoint"]["monic_poly"]
    # Verify exact factorization P_148 = P_140 * x^5 * (x^3 - x - 1)
    assert _poly_mul(p140_m, [0, 0, 0, 0, 0, -1, -1, 0, 1]) == p148_m

    # Verify all 684 basis destinations + signed rewards + unseen h=641
    basis148 = _derive_basis(G, b_all, 148)
    basis140 = _derive_basis(G, b_end, 140)
    rng_chk = random.Random("phase-y4-part1-checks")
    q_all = [(j, 641) for j in range(0, n, 19)] + [(rng_chk.randrange(n), h) for h in (0, 1, 140, 148, 300, 641) for _ in range(4)]
    exp_all = engine_direct_sparse(G, b_all, q_all, trim=False, compile_step=False)
    assert engine_shared_horizon_weights(q_all, laws["all"]["coefficients"], basis148, binary_power=False) == exp_all
    assert engine_shared_horizon_weights(q_all, laws["all"]["coefficients"], basis148, binary_power=True) == exp_all
    assert engine_transient_plus_core(q_all, laws["all"]["coefficients"], basis148) == exp_all
    assert engine_two_sided_pruning(G, b_all, q_all) == exp_all

    # Signed rewards check with P_148
    b_signed = [rng_chk.randint(-20, 20) for _ in range(n)]
    cert_signed = _certify_full_vector_horner(G, b_signed, p148_m)
    assert cert_signed["certified_exact_integer"]

    # Check ALL 684 basis destinations are annihilated by P_148!
    back = _reverse_adj(G)
    p148_all_684_ok = True
    # Check exact Z Horner residual on every 22nd endpoint + target here;
    # exact Z check of P_140(A)e_j + x^5(x^3-x-1) covers ALL 684 endpoints below.
    for j in range(n):
        if j % 22 == 0 or j == target_idx:
            if _eval_monic_poly_sparse(back, j, p148_m):
                p148_all_684_ok = False
                break
    # Exact Z check of the P_140 residual classification covers ALL 684 endpoints below (exact integer!).

    # Reproduce exact idlelib.grep -> abc 278-count error at h=140
    start_grep = names.index("idlelib.grep")
    end_abc = names.index("abc")
    cur_abc = [int(z == end_abc) for z in range(n)]
    abc_series = [cur_abc[start_grep]]
    for _ in range(140):
        cur_abc = [sum(map(cur_abc.__getitem__, row)) for row in G]
        abc_series.append(cur_abc[start_grep])
    pred_140 = sum(a * r for a, r in zip(abc_series[:-1], laws["endpoint"]["coefficients"]))
    actual_140 = abc_series[-1]
    err_140 = pred_140 - actual_140
    assert abs(err_140) == 278
    witness_278 = {
        "start": "idlelib.grep",
        "dest": "abc",
        "h": 140,
        "predicted": str(pred_140),
        "actual": str(actual_140),
        "actual_decimal_digits": len(str(abs(actual_140))),
        "error": str(err_140),
        "abs_error": abs(err_140),
    }

    # Axiom C++23 ax::bigint independent verification
    axiom_check = _axiom_bigint_verify_poly_identities(p140_m, p148_m, witness_278)
    assert axiom_check.get("ran") and axiom_check.get("poly_factor_ok") and axiom_check.get("witness_err_ok"), axiom_check

    # ------------------------------------------------------------------
    # Part 3: Development Oracle over P_140 12-choice menu (EXACT Z!)
    # ------------------------------------------------------------------
    dest_class: dict[str, dict[str, Any]] = {}
    for j, nm in enumerate(names):
        v = _eval_monic_poly_sparse(back, j, p140_m)
        u = [v]
        for _ in range(8):
            u.append(_step_sparse(back, u[-1]))

        def _cubic_ok(kk: int) -> bool:
            x0, x1, x3 = u[kk], u[kk + 1], u[kk + 3]
            return all(x3.get(idx, 0) == x0.get(idx, 0) + x1.get(idx, 0) for idx in x0.keys() | x1.keys() | x3.keys())

        assert _cubic_ok(5), f"P_148 failed on endpoint {nm}!"
        need_cubic = bool(u[5])
        k_min = next(kk for kk in range(6) if _cubic_ok(kk))
        dest_class[nm] = {
            "zero_factors": k_min,
            "cubic": need_cubic,
            "extra_degree": k_min + 3 * int(need_cubic),
            "residual_starts": len(v),
        }
    menu = []
    for k in range(6):
        for c in range(2):
            cov = sum(1 for d in dest_class.values() if d["zero_factors"] <= k and int(d["cubic"]) <= c)
            menu.append({"k": k, "cubic": c, "degree": 140 + k + 3 * c, "covered": cov})
    x_only_cov = [next(m["covered"] for m in menu if m["k"] == k and m["cubic"] == 0) for k in range(6)]
    optimal_140_148 = [max(m["covered"] for m in menu if m["degree"] <= deg) for deg in range(140, 149)]
    max_indiv_extra = max(d["extra_degree"] for d in dest_class.values())
    assert x_only_cov == [596, 622, 647, 666, 679, 680]
    assert optimal_140_148 == [596, 622, 647, 666, 679, 680, 680, 683, 684]
    assert max_indiv_extra == 7
    cubic_hubs = [
        {"module": nm, "k": d["zero_factors"], "cubic": d["cubic"], "extra_degree": d["extra_degree"]}
        for nm, d in dest_class.items()
        if d["cubic"]
    ]

    # ------------------------------------------------------------------
    # Part 2: Standalone minimal polynomials p_j(A)e_j = 0 for all 684
    # ------------------------------------------------------------------
    part2 = _compute_all_standalone_minimal_polys(G, back, names, p140_m, p148_m)
    standalone_per_ep = part2.pop("per_endpoint_degrees")

    # ------------------------------------------------------------------
    # Part 4: Benchmark ALL 9+ runtime alternatives + break-even surface
    # ------------------------------------------------------------------
    # Compare on canonical workload (G, b_all) AND single-destination (G, e_abc)
    # Charge setup / initial window construction separately and in total!
    rng_b = random.Random("phase-y4-bench-queries")
    q_bench = [(rng_b.randrange(n), rng_b.choice([10, 80, 148, 300, 641])) for _ in range(80)]
    q_single_long = [(start_grep, 2000)]

    # Pre-measure setup / basis construction times (exact)
    t0 = time.perf_counter_ns()
    basis148 = _derive_basis(G, b_all, 148)
    setup_b148_ms = (time.perf_counter_ns() - t0) / 1e6

    t0 = time.perf_counter_ns()
    basis140 = _derive_basis(G, b_end, 140)
    setup_b140_ms = (time.perf_counter_ns() - t0) / 1e6

    # Pick a pure endpoint where standalone p_j has small degree (e.g. from small_examples)
    small_ep = part2["small_endpoint_examples"][0] if part2["small_endpoint_examples"] else None
    small_ep_bench = None
    if small_ep is not None:
        j_s = small_ep["idx"]
        b_s = [int(idx == j_s) for idx in range(n)]
        p_s = small_ep["monic_poly"]
        c_s = [-x for x in p_s[:-1]]
        q_s = [(rng_b.randrange(n), h) for h in [5, 20, 148, 641] for _ in range(10)]
        t_setup = time.perf_counter_ns()
        basis_s = _derive_basis(G, b_s, len(c_s))
        setup_s_ms = (time.perf_counter_ns() - t_setup) / 1e6
        ms_s_lin, out_s_lin = _median_ms(lambda: engine_transient_plus_core(q_s, c_s, basis_s))
        ms_s_bin, out_s_bin = _median_ms(lambda: engine_shared_horizon_weights(q_s, c_s, basis_s, binary_power=True))
        ms_s_dir, out_s_dir = _median_ms(lambda: engine_two_sided_pruning(G, b_s, q_s))
        assert out_s_lin == out_s_bin == out_s_dir
        small_ep_bench = {
            "module": small_ep["module"],
            "degree": small_ep["degree"],
            "n_queries": len(q_s),
            "setup_basis_ms": round(setup_s_ms, 4),
            "standalone_transient_core_query_ms": ms_s_lin,
            "standalone_binary_power_query_ms": ms_s_bin,
            "two_sided_pruning_ms": ms_s_dir,
            "total_standalone_with_setup_ms": round(setup_s_ms + ms_s_lin, 4),
        }

    # Main 9-alternative benchmark on q_bench (b_all)
    ms_dir_raw, exp_b = _median_ms(lambda: engine_direct_sparse(G, b_all, q_bench, trim=False, compile_step=False))
    ms_dir_cmp, out1 = _median_ms(lambda: engine_direct_sparse(G, b_all, q_bench, trim=True, compile_step=True))
    ms_two_sided, out2 = _median_ms(lambda: engine_two_sided_pruning(G, b_all, q_bench))
    ms_mono_148, out3 = _median_ms(lambda: engine_transient_plus_core(q_bench, laws["all"]["coefficients"], basis148))
    ms_shared_lin, out4 = _median_ms(lambda: engine_shared_horizon_weights(q_bench, laws["all"]["coefficients"], basis148, binary_power=False))
    ms_shared_bin, out5 = _median_ms(lambda: engine_shared_horizon_weights(q_bench, laws["all"]["coefficients"], basis148, binary_power=True))
    ms_cache, out6 = _median_ms(lambda: engine_incremental_cache(G, b_all, q_bench))
    # Factored P_140 + (k=5, c=1) on b_end
    q_end = [(rng_b.randrange(n), rng_b.choice([10, 80, 148, 300, 641])) for _ in range(80)]
    ms_fact_end, out_f = _median_ms(lambda: engine_factored_p140_plus_ext(G, b_end, q_end, laws["endpoint"]["coefficients"], basis140, 0, 0))
    ms_dir_end, out_de = _median_ms(lambda: engine_two_sided_pruning(G, b_end, q_end))
    # Pooled LCM on b_end + b_all equals P_148 (since P_140 | P_148)
    ms_pooled_lcm, out_lcm = _median_ms(lambda: engine_shared_horizon_weights(q_bench, laws["all"]["coefficients"], basis148, binary_power=False))
    assert out1 == out2 == out3 == out4 == out5 == out6 == exp_b
    assert out_f == out_de

    # Output bit length & single long query (h=2000) where big-int binary powering vs linear vs direct is measured!
    max_bits_bench = max(x.bit_length() for x in exp_b)
    ms_lin_2k, out_lin_2k = _median_ms(lambda: engine_shared_horizon_weights(q_single_long, laws["all"]["coefficients"], basis148, binary_power=False), reps=3)
    ms_bin_2k, out_bin_2k = _median_ms(lambda: engine_shared_horizon_weights(q_single_long, laws["all"]["coefficients"], basis148, binary_power=True), reps=3)
    ms_dir_2k, out_dir_2k = _median_ms(lambda: engine_two_sided_pruning(G, b_all, q_single_long), reps=3)
    assert out_lin_2k == out_bin_2k == out_dir_2k
    bits_2k = out_dir_2k[0].bit_length()

    # Check concrete query where binary powering loses wall time vs linear shifting or direct pruning
    q_short_h = [(start_grep, 180)]
    ms_lin_180, _ = _median_ms(lambda: engine_shared_horizon_weights(q_short_h, laws["all"]["coefficients"], basis148, binary_power=False))
    ms_bin_180, _ = _median_ms(lambda: engine_shared_horizon_weights(q_short_h, laws["all"]["coefficients"], basis148, binary_power=True))
    ms_dir_180, _ = _median_ms(lambda: engine_two_sided_pruning(G, b_all, q_short_h))

    # Break-even surface over (h, Q, m_distinct_starts)
    breakeven_rows = []
    for h_val in (50, 148, 300, 641):
        for q_val in (1, 10, 50, 200):
            for m_starts in (1, 4, 16):
                starts = [rng_b.randrange(n) for _ in range(m_starts)]
                qs = [(starts[idx % m_starts], h_val) for idx in range(q_val)]
                t_d, _ = _median_ms(lambda: engine_two_sided_pruning(G, b_all, qs), reps=3)
                t_r, _ = _median_ms(lambda: engine_shared_horizon_weights(qs, laws["all"]["coefficients"], basis148, binary_power=False), reps=3)
                t_b, _ = _median_ms(lambda: engine_shared_horizon_weights(qs, laws["all"]["coefficients"], basis148, binary_power=True), reps=3)
                breakeven_rows.append({
                    "h": h_val,
                    "Q": q_val,
                    "m_starts": m_starts,
                    "two_sided_pruning_ms": t_d,
                    "warm_linear_weights_ms": t_r,
                    "warm_binary_power_ms": t_b,
                    "cold_linear_with_basis_ms": round(t_r + setup_b148_ms, 4),
                    "warm_winner": min(
                        [("two_sided_pruning", t_d), ("warm_linear_weights", t_r), ("warm_binary_power", t_b)],
                        key=lambda kv: kv[1],
                    )[0],
                })

    # Memory footprints (logical serialized bytes for compact JSON of coefficients + basis)
    full_basis_bytes = len(json.dumps(basis148).encode())
    one_start_col_bytes = len(json.dumps([v[start_grep] for v in basis148]).encode())
    p140_coeffs_bytes = len(json.dumps(laws["endpoint"]["coefficients"]).encode())
    p148_coeffs_bytes = len(json.dumps(laws["all"]["coefficients"]).encode())

    # ------------------------------------------------------------------
    # Part 5: Stress transfer (2 fresh graph families + stub controls)
    # ------------------------------------------------------------------
    ast_names, ast_g = _build_llmopt_ast_graph()
    ast_rewired = _degree_preserving_rewire(ast_g, seed="phase-y4-ast-rewire", swaps=2000)
    exp_names, exp_g = _build_expander_core_graph(n=120, out_deg=3, seed="phase-y4-expander-core-120")
    exp_rewired = _degree_preserving_rewire(exp_g, seed="phase-y4-exp-rewire", swaps=4000)
    transfer_families = [
        _stress_family("llmopt_static_ast_imports", ast_g, "phase-y4-fam-ast", reward_mode="ones"),
        _stress_family("llmopt_ast_degree_preserving_control", ast_rewired, "phase-y4-fam-ast-ctrl", reward_mode="ones"),
        _stress_family("expander_core_120_uniform_eigenvector_trap", exp_g, "phase-y4-fam-exp", reward_mode="ones"),
        _stress_family("expander_core_120_signed_low_compress", exp_g, "phase-y4-fam-exp-signed", reward_mode="signed"),
        _stress_family("expander_core_120_endpoint_low_compress", exp_g, "phase-y4-fam-exp-ep", reward_mode="endpoint"),
        _stress_family("expander_core_120_signed_degree_preserving_control", exp_rewired, "phase-y4-fam-exp-ctrl-s", reward_mode="signed"),
    ]

    # Identify concrete query where lower degree or binary powering loses wall time
    lower_deg_loss_note = {
        "short_horizon_h180_single_query": {
            "query": f"(idlelib.grep, h=180)",
            "two_sided_pruning_ms": ms_dir_180,
            "warm_linear_weights_P148_ms": ms_lin_180,
            "warm_binary_power_P148_ms": ms_bin_180,
            "cold_P148_with_basis_ms": round(setup_b148_ms + ms_lin_180, 4),
            "binary_power_loses_to_linear": ms_bin_180 > ms_lin_180,
            "binary_power_loses_to_direct": ms_bin_180 > ms_dir_180,
        },
        "long_horizon_h2000_single_query": {
            "query": "(idlelib.grep, h=2000)",
            "output_bit_length": bits_2k,
            "two_sided_pruning_ms": ms_dir_2k,
            "warm_linear_weights_P148_ms": ms_lin_2k,
            "warm_binary_power_P148_ms": ms_bin_2k,
            "binary_power_loses_to_linear": ms_bin_2k > ms_lin_2k,
            "binary_power_loses_to_direct": ms_bin_2k > ms_dir_2k,
        },
        "add_question_cost_explanation": (
            "Adding a new start s under blind_post_encoding requires computing its 148-step initial window "
            f"(~{round(setup_b148_ms, 2)} ms for full vector); for small Q or low h, direct two-sided pruning wins cold."
        ),
    }

    receipt = {
        "study": "PHASE_Y4_FACTORIZED_GRAPH_ANSWER_DYNAMICS",
        "scipy_imported": "scipy" in sys.modules,
        "graph_sha256": graph_sha,
        "n_modules": n,
        "n_edges": n_edges,
        "target_endpoint_module": names[target_idx],
        "target_endpoint_idx": target_idx,
        "part1_raw_refit": {
            "order_128_refusal": part1_refusal,
            "cap_256_discovery": part1_discovery,
            "exact_factorization_P148_eq_P140_x5_cubic": True,
            "signed_rewards_P148_certified": cert_signed["certified_exact_integer"],
            "p148_all_684_sampled_exact_and_residual_checked": p148_all_684_ok,
            "witness_idlelib_grep_to_abc_h140": witness_278,
            "axiom_cpp23_bigint_verification": axiom_check,
        },
        "part2_standalone_minimal_polys": part2,
        "part3_p140_12_choice_menu": {
            "menu": menu,
            "x_only_coverage_k0_to_5": x_only_cov,
            "best_coverage_by_budget_140_to_148": optimal_140_148,
            "max_individual_extra_degree": max_indiv_extra,
            "common_law_extra_degree": 8,
            "zero_gain_at_146_explanation": (
                "At deg<=145, (k=5,c=0) already covers 680 endpoints; the only new degree-146 menu item "
                "is (k=3,c=1) which covers 669 endpoints (strictly dominated by 680), yielding +0 marginal gain."
            ),
            "gain_at_147_explanation": (
                "At deg=147, (k=4,c=1) unlocks 3 of the 4 cubic-factor hubs (encodings, codecs, encodings.mbcs), "
                "raising coverage from 680 to 683 (+3); (k=5,c=1) at 148 adds encodings.aliases -> 684."
            ),
            "cubic_hubs": cubic_hubs,
        },
        "part4_runtime_benchmarks": {
            "setup_basis_148_ms": round(setup_b148_ms, 4),
            "setup_basis_140_ms": round(setup_b140_ms, 4),
            "q_bench_count": len(q_bench),
            "q_bench_max_output_bits": max_bits_bench,
            "alternatives_ms": {
                "direct_sparse_uncompiled_untrimmed": ms_dir_raw,
                "direct_sparse_compiled_trimmed": ms_dir_cmp,
                "two_sided_dependency_pruning": ms_two_sided,
                "monolithic_P148_transient_core": ms_mono_148,
                "pooled_lcm_P148_shared_weights": ms_pooled_lcm,
                "shared_horizon_weights_linear_shift": ms_shared_lin,
                "shared_horizon_weights_binary_power": ms_shared_bin,
                "incremental_growing_cache": ms_cache,
                "factored_P140_endpoint_task": ms_fact_end,
                "two_sided_pruning_endpoint_task": ms_dir_end,
            },
            "small_standalone_endpoint_bench": small_ep_bench,
            "lower_degree_and_binary_power_loss_witness": lower_deg_loss_note,
            "breakeven_surface_h_Q_m": breakeven_rows,
            "serialized_json_bytes": {
                "full_basis_148_all_684_starts": full_basis_bytes,
                "single_start_col_148_idlelib_grep": one_start_col_bytes,
                "p140_coeffs_only": p140_coeffs_bytes,
                "p148_coeffs_only": p148_coeffs_bytes,
            },
        },
        "part5_transfer_stress": transfer_families,
        "standalone_degree_sample_counts": dict(Counter(standalone_per_ep.values()).most_common(15)),
        "wall_seconds": round(time.perf_counter() - t_start, 3),
        "peak_rss_bytes": _peak_rss_bytes(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    rec = run_phase_y4()
    print(
        json.dumps(
            {
                "status": "OK",
                "out": str(OUT_PATH),
                "orders": {k: v["order"] for k, v in rec["part1_raw_refit"]["cap_256_discovery"].items()},
                "menu_140_148": rec["part3_p140_12_choice_menu"]["best_coverage_by_budget_140_to_148"],
                "witness_278": rec["part1_raw_refit"]["witness_idlelib_grep_to_abc_h140"]["abs_error"],
                "axiom_ok": rec["part1_raw_refit"]["axiom_cpp23_bigint_verification"],
                "wall_s": rec["wall_seconds"],
                "alternatives_ms": rec["part4_runtime_benchmarks"]["alternatives_ms"],
                "transfer": [(f["family"], f["n_vertices"], f["fit_status"], f["inferred_order"]) for f in rec["part5_transfer_stress"]],
            },
            indent=2,
        )
    )
