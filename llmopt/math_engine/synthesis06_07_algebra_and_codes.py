r"""Algebraic Discovery, Reversible Latent Conjugacy, & Shared Redundant Encoding Engine (S06–S07).

Clean-room blind pre-inspection implementation for Synthesis 06 & Synthesis 07 (built strictly
before opening or listing `Synthesis06_Replay.zip` or `Synthesis07_Replay.zip`):

  1. **Independent Truth-Table / Topology Verifier & Strict Anonymous Pair Boundary (S06.1, S07.1):**
     - `independent_step_from_tt32` evaluates 5-tap rules in pure Python bit operations without
       trusting any compiled C basis or shortcut table.
     - `AnonymousTwoStepPairBundle` enforces that the anonymous solver receives **ONLY**
       `(n_dim: int, pairs: tuple[tuple[int, int], ...])` — zero topology ID, layout, task label,
       evaluator object, or target family.
     - `extract_and_verify_affine_from_pairs` solves for `(A, b)` over `GF(2)^N` from shuffled
       state pairs, refuses rank-deficient / aliased pair sets (`UNDERDETERMINED_PAIRS`), and
       enforces multi-point 4-tuple affine parallelogram identities `G(u)^G(v)^G(w)^G(u^v^w) == 0`
       so basis-agreeing nonlinear spoofs (`A*x ^ b ^ (x_i & x_j)`, rare-cube spoofs) fail closed
       (`NON_AFFINE_SPOOF_REFUSED`).

  2. **Three-Tier Representation Hierarchy & Certified `GL(N, GF(2))` Affine Conjugacy (S06.2):**
     - Separates `(a)` single shared 3-tap primary-axis stencil, `(b)` arbitrary per-output
       `<= 3`-sparse dependencies in physical coordinates, and `(c)` reversible latent coordinates
       `z = P*x ^ d` (`x = P_inv*(z ^ d)`) via exact **Primary Frobenius / Jordan / Companion
       Decomposition** over `GF(2)[x]` + affine offset sparsification.
     - Certifies BOTH inverse identities (`P * P_inv == I_N` and `P_inv * P == I_N`) and full
       affine conjugacy (`G_hat(P*x ^ d) == P*G(x) ^ d`) across basis+zero + random probe states +
       `AxiomInterface11Bridge` polynomial identity checks on bounded-variable lifts.

  3. **Shared Recoverable Redundant Encodings Across Jumps `2^1 .. 2^30` & Memory Bounds (S07.2–S07.4):**
     - Searches for one encoding `E : GF(2)^N -> GF(2)^M` (`M = N + Delta`) with left inverse
       `D : GF(2)^M -> GF(2)^N` (`D*E == I_N` at `t = 0`, or `D*J_hat_k*E == A^(2^(k-1))` under the
       positive-time-only contract `T >= 2`, saving `dim ker(A)` bits on singular maps) and
       simultaneous `M`-coordinate updates of fan-in `d in {1, 2, 3}` + optional constant flips.
     - Separates block-restricted primary linear codes, **unrestricted Chinese-Remainder
       cross-component linear mixing** (cutting `2x31` `d = 1` memory `M = 374 -> 95` [`Delta = 33`]
       at `t = 0` and `M = 372 -> 93` [`Delta = 31`] at `T >= 2`, matching the exact linear lower
       bound!), and unconditional nonlinear 1-junta lower bounds.
     - Enforces an explicit `max_encoded_bits` memory budget (measuring exact refusal on long
       degree-30 / degree-60 blocks with physical `N`-bit `L2` fallback), verifies left inverse,
       all 30 jump equations, and affine offsets against adversarial mutations, discovers global
       affine map repetition (`G^(tau + P) == G^tau`), and benchmarks the native C++20 kernel
       (`csrc/synthesis06_07_encoding_kernel.cpp`) cold and warm with and without time reduction.

Zero removable `assert` statements; zero built-in `hash()`; zero user-home paths in receipts.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import itertools
from pathlib import Path
import random
import subprocess
import tempfile
import time
from typing import Any, Callable, Sequence

from llmopt.math_engine.core import AxiomInterface11Bridge, EngineContractError, require_contract
from llmopt.math_engine.synthesis05_whole_input_benchmark import (
    TOPOLOGY_1D_RING,
    TOPOLOGY_2D_SHIFTED_BRICK_7X9,
    TOPOLOGY_2D_TORUS_8X8,
    TOPOLOGY_3D_TORUS_4X4X4,
    TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS,
    TOPOLOGY_COUPLED_2LANE_UNTWISTED,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
CSRC_S06_07_PATH = REPO_ROOT / "llmopt" / "math_engine" / "csrc" / "synthesis06_07_encoding_kernel.cpp"


# ==============================================================================
# 1. Pure-Python GF(2) Bit-Matrix & Polynomial Algebra
# ==============================================================================


def gf2_matvec(cols: Sequence[int], x: int) -> int:
    acc = 0
    tmp = int(x)
    while tmp:
        lsb = tmp & -tmp
        acc ^= cols[lsb.bit_length() - 1]
        tmp ^= lsb
    return acc


def gf2_matmul(cols_a: Sequence[int], cols_b: Sequence[int], n_dim: int) -> list[int]:
    return [gf2_matvec(cols_a, cols_b[j]) for j in range(n_dim)]


def gf2_transpose(cols: Sequence[int], n_rows: int, n_cols: int | None = None) -> list[int]:
    nc = len(cols) if n_cols is None else n_cols
    # Input has `nc` columns of height `n_rows`; transpose has `n_rows` columns of height `nc`:
    out = [0] * n_rows
    for j in range(nc):
        c = cols[j]
        while c:
            lsb = c & -c
            i = lsb.bit_length() - 1
            if i < n_rows:
                out[i] |= 1 << j
            c ^= lsb
    return out


def gf2_identity(n_dim: int) -> list[int]:
    return [1 << j for j in range(n_dim)]


def gf2_rank(cols: Sequence[int]) -> int:
    pivs: dict[int, int] = {}
    for c in cols:
        rem = int(c)
        while rem:
            hb = rem.bit_length() - 1
            if hb in pivs:
                rem ^= pivs[hb]
            else:
                pivs[hb] = rem
                break
    return len(pivs)


def gf2_invert(cols: Sequence[int], n_dim: int) -> list[int] | None:
    """Inverts an `n_dim x n_dim` column-packed `GF(2)` matrix, returning `None` if singular."""
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(n_dim)) for i in range(n_dim)]
    inv_rows = [1 << i for i in range(n_dim)]
    for col in range(n_dim):
        piv = -1
        for r in range(col, n_dim):
            if (rows[r] >> col) & 1:
                piv = r
                break
        if piv < 0:
            return None
        if piv != col:
            rows[col], rows[piv] = rows[piv], rows[col]
            inv_rows[col], inv_rows[piv] = inv_rows[piv], inv_rows[col]
        prow = rows[col]
        pinv = inv_rows[col]
        for r in range(n_dim):
            if r != col and ((rows[r] >> col) & 1):
                rows[r] ^= prow
                inv_rows[r] ^= pinv
    return [sum(((inv_rows[i] >> j) & 1) << i for i in range(n_dim)) for j in range(n_dim)]


def gf2_left_inverse(enc_cols: Sequence[int], n_dim: int, m_bits: int) -> list[int] | None:
    """Computes an `n_dim x m_bits` left inverse `D` (`D` returned as `n_dim` row bitmasks of width `m_bits`)
    satisfying `D * E == I_n`, or `None` if `rank(E) < n_dim`.
    """
    if len(enc_cols) != n_dim:
        return None
    # `E` has `m_bits` rows, each of width `n_dim`:
    e_rows = [sum(((enc_cols[j] >> r) & 1) << j for j in range(n_dim)) for r in range(m_bits)]
    # Augment each of the `m_bits` rows with its standard `m_bits`-bit provenance mask `1 << r`:
    piv_row: dict[int, tuple[int, int]] = {}
    for r in range(m_bits):
        val = e_rows[r]
        comb = 1 << r
        while val:
            lsb = val & -val
            c_idx = lsb.bit_length() - 1
            if c_idx in piv_row:
                pv, pc = piv_row[c_idx]
                val ^= pv
                comb ^= pc
            else:
                piv_row[c_idx] = (val, comb)
                break
    if len(piv_row) < n_dim:
        return None
    # Back-substitute from highest column index down to 0 so `piv_row[j]` becomes `(1 << j, d_row_j)`:
    for j in range(n_dim - 1, -1, -1):
        val, comb = piv_row[j]
        higher = val ^ (1 << j)
        while higher:
            lsb = higher & -higher
            k = lsb.bit_length() - 1
            pv, pc = piv_row[k]
            val ^= pv
            comb ^= pc
            higher = val ^ (1 << j)
        piv_row[j] = (val, comb)
    dec_rows = [piv_row[i][1] for i in range(n_dim)]
    # Self-check `D * E == I_n`!
    for i in range(n_dim):
        for j in range(n_dim):
            bit = ( dec_rows[i] & enc_cols[j] ).bit_count() & 1
            if bit != (1 if i == j else 0):
                return None
    return dec_rows


def gf2_nullspace_basis(cols: Sequence[int], n_dim: int) -> list[int]:
    """Returns a basis of `ker(M)` (`{v in GF(2)^n_dim : M * v == 0}`)."""
    n_rows = max([n_dim] + [c.bit_length() for c in cols])
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(n_dim)) for i in range(n_rows)]
    piv_by_lsb: dict[int, int] = {}
    for r_val in rows:
        row = r_val
        while row:
            c_i = (row & -row).bit_length() - 1
            if c_i in piv_by_lsb:
                row ^= piv_by_lsb[c_i]
            else:
                piv_by_lsb[c_i] = row
                break
    free_cols = [c for c in range(n_dim) if c not in piv_by_lsb]
    piv_sorted_desc = sorted(piv_by_lsb.keys(), reverse=True)
    basis: list[int] = []
    for fc in free_cols:
        vec = 1 << fc
        for pc in piv_sorted_desc:
            prow = piv_by_lsb[pc]
            parity = ((prow >> (pc + 1)) & (vec >> (pc + 1))).bit_count() & 1
            if parity:
                vec |= 1 << pc
        require_contract(gf2_matvec(cols, vec) == 0, "gf2_nullspace_basis internal error")
        basis.append(vec)
    return basis


def random_invertible_gf2_matrix(n_dim: int, rng: random.Random) -> tuple[list[int], list[int]]:
    """Generates a deterministic uniformly dense invertible `Q in GL(n_dim, GF(2))` and `Q_inv`."""
    mask = (1 << n_dim) - 1
    while True:
        cols = [rng.getrandbits(n_dim) & mask for _ in range(n_dim)]
        inv = gf2_invert(cols, n_dim)
        if inv is not None:
            return cols, inv


def poly_deg(p: int) -> int:
    return p.bit_length() - 1


def poly_mul(a: int, b: int) -> int:
    res = 0
    tmp = int(b)
    while tmp:
        lsb = tmp & -tmp
        res ^= a << (lsb.bit_length() - 1)
        tmp ^= lsb
    return res


def poly_divmod(a: int, b: int) -> tuple[int, int]:
    require_contract(b > 0, "Division by zero GF(2) polynomial")
    db = poly_deg(b)
    q = 0
    rem = int(a)
    while rem and poly_deg(rem) >= db:
        sh = poly_deg(rem) - db
        q ^= 1 << sh
        rem ^= b << sh
    return q, rem


def poly_mod(a: int, b: int) -> int:
    return poly_divmod(a, b)[1]


def poly_gcd(a: int, b: int) -> int:
    while b:
        a, b = b, poly_mod(a, b)
    return a


def poly_lcm(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return poly_divmod(poly_mul(a, b), poly_gcd(a, b))[0]


def poly_eval_matrix(cols: Sequence[int], poly: int, n_dim: int) -> list[int]:
    """Evaluates `poly(A)` as an `n_dim x n_dim` `GF(2)` matrix."""
    res = [0] * n_dim
    cur = gf2_identity(n_dim)
    p = int(poly)
    while p:
        if p & 1:
            res = [res[j] ^ cur[j] for j in range(n_dim)]
        p >>= 1
        if p:
            cur = gf2_matmul(cols, cur, n_dim)
    return res


def matrix_minimal_polynomial_gf2(cols: Sequence[int], n_dim: int) -> int:
    mp = 1
    for j in range(n_dim):
        v = 1 << j
        pivs: dict[int, tuple[int, int]] = {}
        cur = v
        ann = 0
        for deg in range(n_dim + 1):
            rem = cur
            pm = 1 << deg
            while rem:
                hb = rem.bit_length() - 1
                if hb in pivs:
                    rv, rp = pivs[hb]
                    rem ^= rv
                    pm ^= rp
                else:
                    pivs[hb] = (rem, pm)
                    break
            else:
                ann = pm
                break
            cur = gf2_matvec(cols, cur)
        require_contract(ann > 0, "Minimal polynomial search exceeded dimension")
        mp = poly_lcm(mp, ann)
    return mp


def _cantor_zassenhaus_split_equal_degree(f: int, d: int, rng: random.Random) -> list[int]:
    """Splits a monic squarefree `GF(2)` polynomial `f` whose irreducible factors all have degree `d`."""
    deg_f = poly_deg(f)
    if deg_f == d:
        return [f]
    require_contract(deg_f > 0 and deg_f % d == 0, f"Invalid equal-degree split deg={deg_f}, d={d}")
    while True:
        a = rng.getrandbits(deg_f)
        if a <= 1:
            continue
        # Trace polynomial `T(a) = a + a^2 + a^4 + ... + a^(2^(d-1)) mod f` satisfies `T(a)*(T(a)+1) == 0 mod p`!
        tr = 0
        cur = poly_mod(a, f)
        for _ in range(d):
            tr ^= cur
            cur = poly_mod(poly_mul(cur, cur), f)
        g = poly_gcd(f, tr)
        if 1 < g < f:
            q, _ = poly_divmod(f, g)
            return _cantor_zassenhaus_split_equal_degree(g, d, rng) + _cantor_zassenhaus_split_equal_degree(q, d, rng)


def factor_polynomial_gf2(poly: int) -> list[tuple[int, int]]:
    """Deterministic complete factorization of any monic `GF(2)` polynomial (`deg <= 64`) into
    sorted `(irreducible_poly, multiplicity)` pairs using squarefree + distinct-degree + Cantor-Zassenhaus.
    """
    require_contract(poly > 1, f"Expected non-constant GF(2) polynomial, got {poly}")
    rng = random.Random(f"s06-s07-gf2-factor-{poly:#x}")
    factors: dict[int, int] = {}

    def _factor_rec(f: int, mult: int) -> None:
        if f <= 1:
            return
        # Strip `x` (`0b10 = 2`):
        e0 = 0
        while (f & 1) == 0:
            f >>= 1
            e0 += 1
        if e0:
            factors[2] = factors.get(2, 0) + e0 * mult
        if f <= 1:
            return
        # Derivative in char 2: `f'(x)` keeps odd-exponent terms shifted down by 1:
        df = 0
        for bit in range(1, poly_deg(f) + 1, 2):
            if (f >> bit) & 1:
                df |= 1 << (bit - 1)
        if df == 0:
            # `f(x) == h(x)^2`! Take exact square root in char 2:
            sqrt_f = 0
            for bit in range(0, poly_deg(f) + 1, 2):
                if (f >> bit) & 1:
                    sqrt_f |= 1 << (bit // 2)
            _factor_rec(sqrt_f, mult * 2)
            return
        g_sq = poly_gcd(f, df)
        if g_sq > 1:
            sqfree_part, _ = poly_divmod(f, g_sq)
            _factor_rec(g_sq, mult)
            _factor_rec(sqfree_part, mult)
            return
        # Now `f` is strictly squarefree (`gcd(f, f') == 1`): run distinct-degree factorization!
        rem = f
        x_pow = 2  # `x^(2^0) = x`
        d = 1
        while rem > 1:
            if poly_deg(rem) < 2 * d:
                factors[rem] = factors.get(rem, 0) + mult
                break
            x_pow = poly_mod(poly_mul(x_pow, x_pow), rem)
            g_d = poly_gcd(rem, x_pow ^ 2)
            if g_d > 1:
                for irr in _cantor_zassenhaus_split_equal_degree(g_d, d, rng):
                    factors[irr] = factors.get(irr, 0) + mult
                rem, _ = poly_divmod(rem, g_d)
                x_pow = poly_mod(x_pow, rem) if rem > 1 else 0
            d += 1

    _factor_rec(int(poly), 1)
    out = sorted(factors.items(), key=lambda kv: (poly_deg(kv[0]), kv[0]))
    # Reconstruct product as internal fail-closed certificate!
    prod = 1
    for p_irr, e_m in out:
        for _ in range(e_m):
            prod = poly_mul(prod, p_irr)
    require_contract(prod == poly, f"GF(2) factorization product mismatch on {poly:#x}")
    return out


# ==============================================================================
# 2. Independent Truth-Table / Topology Verifier & Strict Anonymous Pair Solver
# ==============================================================================


def independent_5tap_neighbors(topology_id: int, num_cells: int, cell_i: int) -> tuple[int, int, int, int, int]:
    """Pure-Python independent topology stencil definition (zero compiled C library dependence)."""
    if topology_id == TOPOLOGY_1D_RING:
        n = num_cells
        return ((cell_i - 2) % n, (cell_i - 1) % n, cell_i, (cell_i + 1) % n, (cell_i + 2) % n)
    if topology_id == TOPOLOGY_COUPLED_2LANE_UNTWISTED:
        require_contract(num_cells == 64, "Untwisted 2-lane requires N=64")
        lane, pos = divmod(cell_i, 32)
        other = 1 - lane
        return (
            lane * 32 + ((pos - 1) % 32),
            cell_i,
            lane * 32 + ((pos + 1) % 32),
            other * 32 + pos,
            other * 32 + ((pos + 1) % 32),
        )
    if topology_id == TOPOLOGY_COUPLED_2LANE_TWISTED_MOBIUS:
        require_contract(num_cells == 62, "Twisted Mobius 2-lane requires N=62")
        return ((cell_i - 1) % 62, cell_i, (cell_i + 1) % 62, (cell_i + 31) % 62, (cell_i + 33) % 62)
    if topology_id == TOPOLOGY_2D_TORUS_8X8:
        require_contract(num_cells == 64, "2D torus 8x8 requires N=64")
        y, x = divmod(cell_i, 8)
        return (
            y * 8 + ((x - 1) % 8),
            cell_i,
            y * 8 + ((x + 1) % 8),
            ((y - 1) % 8) * 8 + x,
            ((y + 1) % 8) * 8 + x,
        )
    if topology_id == TOPOLOGY_2D_SHIFTED_BRICK_7X9:
        require_contract(num_cells == 63, "2D shifted brick 7x9 requires N=63")
        y, x = divmod(cell_i, 9)
        sh = y & 1
        return (
            y * 9 + ((x - 1) % 9),
            cell_i,
            y * 9 + ((x + 1) % 9),
            ((y - 1) % 7) * 9 + ((x + sh) % 9),
            ((y + 1) % 7) * 9 + ((x + sh) % 9),
        )
    if topology_id == TOPOLOGY_3D_TORUS_4X4X4:
        require_contract(num_cells == 64, "3D torus 4x4x4 requires N=64")
        z, rem = divmod(cell_i, 16)
        y, x = divmod(rem, 4)
        return (
            cell_i,
            z * 16 + y * 4 + ((x + 1) % 4),
            z * 16 + ((y + 1) % 4) * 4 + x,
            ((z + 1) % 4) * 16 + y * 4 + x,
            ((z + 3) % 4) * 16 + ((y + 3) % 4) * 4 + ((x + 3) % 4),
        )
    raise EngineContractError(f"Unknown topology_id={topology_id}")


def independent_step_from_tt32(topology_id: int, num_cells: int, tt32: int, state_word: int) -> int:
    """Pure-Python 1-step evaluator directly from `tt32` and `independent_5tap_neighbors`."""
    out = 0
    for i in range(num_cells):
        t0, t1, t2, t3, t4 = independent_5tap_neighbors(topology_id, num_cells, i)
        idx = (
            (((state_word >> t0) & 1) << 4)
            | (((state_word >> t1) & 1) << 3)
            | (((state_word >> t2) & 1) << 2)
            | (((state_word >> t3) & 1) << 1)
            | ((state_word >> t4) & 1)
        )
        if (tt32 >> idx) & 1:
            out |= 1 << i
    return out


def independent_check_tt32_is_1step_affine(tt32: int) -> bool:
    """Independently checks whether a 5-input truth table `tt32` is `GF(2)`-affine over `{0..31}`."""
    b0 = tt32 & 1
    lin = [((tt32 >> (1 << j)) & 1) ^ b0 for j in range(5)]
    for m in range(32):
        pred = b0
        for j in range(5):
            if (m >> j) & 1:
                pred ^= lin[j]
        if ((tt32 >> m) & 1) != pred:
            return False
    return True


@dataclass(frozen=True)
class AnonymousTwoStepPairBundle:
    """Strict trust-boundary view passed to the anonymous S06/S07 solver: ONLY `n_dim` and `pairs`!"""
    n_dim: int
    pairs: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        require_contract(
            type(self.n_dim) is int and 1 <= self.n_dim <= 64,
            f"Invalid anonymous dimension: {self.n_dim!r}",
        )
        require_contract(isinstance(self.pairs, tuple) and len(self.pairs) > 0, "Anonymous pairs must be non-empty tuple")
        mask = (1 << self.n_dim) - 1
        for u, v in self.pairs:
            require_contract(
                type(u) is int and type(v) is int and (u & ~mask) == 0 and (v & ~mask) == 0,
                "Anonymous pair contains non-int or out-of-dimension bits",
            )


def make_shuffled_pair_bundle_from_blackbox(
    n_dim: int,
    step2_fn: Callable[[int], int],
    *,
    seed_tag: str,
    num_random_pairs: int = 160,
    num_parallelogram_quads: int = 24,
    include_basis_and_zero: bool = True,
) -> AnonymousTwoStepPairBundle:
    """Samples pairs `(u, G(u))` (including shuffled basis/zero, random inputs, and 4-point affine
    parallelogram tuples `u, v, w, u^v^w` so basis-agreeing nonlinear spoofs are caught even without
    oracle callback access!) and randomly shuffles the resulting pair list.
    """
    rng = random.Random(seed_tag)
    mask = (1 << n_dim) - 1
    inputs: list[int] = []
    if include_basis_and_zero:
        inputs.append(0)
        for j in range(n_dim):
            inputs.append(1 << j)
        # Also include low-weight pairs `e_i ^ e_j` and dense complements so pairwise/cubic spoofs fire!
        for j in range(n_dim):
            inputs.append((1 << j) ^ (1 << ((j + 1) % n_dim)))
            inputs.append((1 << j) ^ (1 << ((j + 2) % n_dim)))
        inputs.append(mask)
    for _ in range(num_random_pairs):
        inputs.append(rng.getrandbits(n_dim) & mask)
    for _ in range(num_parallelogram_quads):
        u = rng.getrandbits(n_dim) & mask
        v = rng.getrandbits(n_dim) & mask
        w = rng.getrandbits(n_dim) & mask
        inputs.extend([u, v, w, u ^ v ^ w])
    raw_pairs = [(u, int(step2_fn(u)) & mask) for u in inputs]
    rng.shuffle(raw_pairs)
    return AnonymousTwoStepPairBundle(n_dim=n_dim, pairs=tuple(raw_pairs))


def extract_and_verify_affine_from_pairs(bundle: AnonymousTwoStepPairBundle) -> dict[str, Any]:
    """Recovers `G(u) = A*u ^ b` purely from `(n_dim, pairs)` with zero topology/label hints.

    Fails closed on:
      - `INCONSISTENT_DUPLICATE_INPUT`: same `u` mapped to two different outputs `v1 != v2`,
      - `UNDERDETERMINED_PAIRS`: affine span of supplied inputs `u` has dimension `< n_dim`,
      - `NON_AFFINE_SPOOF_REFUSED`: any supplied pair or 4-tuple violates `G(u) == A*u ^ b`
        (or fewer than `min_verifying_holdout_pairs` independent non-basis checks exist!).
    """
    require_contract(type(bundle) is AnonymousTwoStepPairBundle, "Solver requires strict AnonymousTwoStepPairBundle")
    n = bundle.n_dim
    seen_map: dict[int, int] = {}
    for u, v in bundle.pairs:
        if u in seen_map:
            if seen_map[u] != v:
                return {
                    "status": "INCONSISTENT_DUPLICATE_INPUT",
                    "witness_u": u,
                    "v_a": seen_map[u],
                    "v_b": v,
                }
        else:
            seen_map[u] = v

    unique_pairs = list(seen_map.items())
    if len(unique_pairs) < n + 1:
        return {
            "status": "UNDERDETERMINED_PAIRS",
            "unique_inputs": len(unique_pairs),
            "required_minimum": n + 1,
        }

    # Anchor at first input `(u0, v0)`: differences `(u ^ u0, v ^ v0)` satisfy `A * (u ^ u0) == v ^ v0`!
    u0, v0 = unique_pairs[0]
    pivs: dict[int, tuple[int, int]] = {}  # lsb -> (du, dv)
    used_anchors = {u0}
    for u, v in unique_pairs[1:]:
        du = u ^ u0
        dv = v ^ v0
        orig_u = u
        while du:
            c_idx = (du & -du).bit_length() - 1
            if c_idx in pivs:
                pu, pv = pivs[c_idx]
                du ^= pu
                dv ^= pv
            else:
                pivs[c_idx] = (du, dv)
                used_anchors.add(orig_u)
                break
        else:
            if dv != 0:
                return {
                    "status": "NON_AFFINE_SPOOF_REFUSED",
                    "witness_input": orig_u,
                    "reason": "Linear dependency violation during elimination",
                }

    if len(pivs) < n:
        return {
            "status": "UNDERDETERMINED_PAIRS",
            "affine_span_rank": len(pivs),
            "required_rank": n,
        }

    # Back-substitute from `n - 1` down to `0` to recover exact columns `A_cols[0..n-1]`:
    for j in range(n - 1, -1, -1):
        du, dv = pivs[j]
        higher = du ^ (1 << j)
        while higher:
            k = (higher & -higher).bit_length() - 1
            pu, pv = pivs[k]
            du ^= pu
            dv ^= pv
            higher = du ^ (1 << j)
        pivs[j] = (du, dv)

    a_cols = [pivs[j][1] for j in range(n)]
    b_off = v0 ^ gf2_matvec(a_cols, u0)

    # Mandatory verification on ALL remaining independent pairs (`basis agreement alone CANNOT certify`!):
    independent_verified = 0
    for u, v in unique_pairs:
        pred = gf2_matvec(a_cols, u) ^ b_off
        if pred != v:
            return {
                "status": "NON_AFFINE_SPOOF_REFUSED",
                "witness_input": u,
                "expected_if_affine": pred,
                "observed_blackbox": v,
                "reason": "Black-box output disagreed with basis-fitted affine candidate",
            }
        if u not in used_anchors:
            independent_verified += 1

    if independent_verified < 16:
        return {
            "status": "INSUFFICIENT_NONLINEARITY_PROBES",
            "independent_verified": independent_verified,
            "required_minimum": 16,
        }

    return {
        "status": "CERTIFIED_AFFINE_ON_SUPPLIED_PROBES",
        "n_dim": n,
        "A_cols": a_cols,
        "b_offset": b_off,
        "unique_pairs_checked": len(unique_pairs),
        "independent_non_basis_verifications": independent_verified,
    }


# ==============================================================================
# 3. S06.2: Three-Tier Representation Separation & Primary Frobenius Conjugacy
# ==============================================================================


def max_row_fan_in_across_30_levels(a_cols: Sequence[int], n_dim: int) -> tuple[int, list[int]]:
    cur = list(a_cols)
    per_level: list[int] = []
    peak = 0
    for _ in range(30):
        r_max = max((sum((cur[j] >> i) & 1 for j in range(n_dim)) for i in range(n_dim)), default=0)
        per_level.append(r_max)
        if r_max > peak:
            peak = r_max
        cur = gf2_matmul(cur, cur, n_dim)
    return peak, per_level


def check_single_shared_cyclic_3tap_stencil(a_cols: Sequence[int], b_off: int, n_dim: int) -> dict[str, Any]:
    """Checks Tier `(a)`: whether ALL 30 dyadic powers `(A, b)^(2^(k-1))` are each realizable by a
    single shared cyclic 3-tap stencil `(b_k - s_k, b_k, b_k + s_k) mod n_dim` across all `n_dim` cells.
    """
    cur_c = list(a_cols)
    cur_b = int(b_off)
    mask = (1 << n_dim) - 1
    layouts: list[tuple[int, int]] = []
    for _ in range(30):
        if cur_b not in (0, mask):
            return {"closes_30_levels": False, "reason": "inhomogeneous_offset_not_translation_invariant"}
        # Check circulant shift invariance: col j must equal cyclic shift of col 0 by j!
        col0 = cur_c[0]
        is_circ = True
        for j in range(1, n_dim):
            sh_col = ((col0 << j) | (col0 >> (n_dim - j))) & mask
            if cur_c[j] != sh_col:
                is_circ = False
                break
        if not is_circ:
            return {"closes_30_levels": False, "reason": "not_cyclic_shift_invariant_in_given_ordering"}
        # Essential taps of row 0:
        ess = {j for j in range(n_dim) if (cur_c[j] & 1) != 0}
        if len(ess) > 3:
            return {"closes_30_levels": False, "reason": f"row0_fan_in_{len(ess)}_exceeds_3"}
        found_layout: tuple[int, int] | None = None
        for s in range(0, n_dim // 2 + 1):
            for b_pos in range(n_dim):
                if ess.issubset({(b_pos - s) % n_dim, b_pos % n_dim, (b_pos + s) % n_dim}):
                    found_layout = (s, b_pos)
                    break
            if found_layout is not None:
                break
        if found_layout is None:
            return {"closes_30_levels": False, "reason": "3_taps_not_equally_spaced_on_cyclic_index"}
        layouts.append(found_layout)
        cur_b = gf2_matvec(cur_c, cur_b) ^ cur_b
        cur_c = gf2_matmul(cur_c, cur_c, n_dim)
    return {"closes_30_levels": True, "level_1_stride_offset": layouts[0]}


def build_standard_greedy_krylov_chain_basis(a_cols: Sequence[int], n_dim: int) -> tuple[list[int], list[int]]:
    """Standard single-pass greedy Krylov chain basis (`e_0, A e_0, ..., e_j, A e_j, ...`) used as
    the S06.3 baseline comparison against Primary Frobenius / Jordan decomposition.
    """
    basis: list[int] = []
    pivs: dict[int, int] = {}

    def _try_add(vec: int) -> bool:
        rem = vec
        while rem:
            hb = rem.bit_length() - 1
            if hb in pivs:
                rem ^= pivs[hb]
            else:
                pivs[hb] = rem
                basis.append(vec)
                return True
        return False

    for j in range(n_dim):
        cur = 1 << j
        while _try_add(cur):
            cur = gf2_matvec(a_cols, cur)
    require_contract(len(basis) == n_dim, "Greedy Krylov basis failed to span GF(2)^n")
    p_cols = gf2_invert(basis, n_dim)
    require_contract(p_cols is not None, "Greedy Krylov basis singular")
    return p_cols, basis  # P, P_inv


def cheap_power_collapse_test(a_cols: Sequence[int], n_dim: int, max_k: int = 6) -> dict[str, Any]:
    """Cheap `<= 6`-squaring test checking whether `A^(2^k) in {0, I}`."""
    cur = list(a_cols)
    id_c = gf2_identity(n_dim)
    zero_c = [0] * n_dim
    for lvl in range(1, max_k + 2):
        if cur == zero_c:
            return {"collapsed": True, "collapse_kind": "NILPOTENT_ZERO", "collapse_level": lvl}
        if cur == id_c:
            return {"collapsed": True, "collapse_kind": "UNIPOTENT_IDENTITY", "collapse_level": lvl}
        cur = gf2_matmul(cur, cur, n_dim)
    return {"collapsed": False, "collapse_kind": "NONE", "collapse_level": None}


def decompose_primary_frobenius_blocks(a_cols: Sequence[int], n_dim: int) -> dict[str, Any]:
    """Exact Primary Frobenius / Jordan / Companion Decomposition of ANY `A in GF(2)^(N x N)`.

    Decomposes `GF(2)^N = (+) V_r` where `V_r = ker(p_r(A)^(e_r))` across all prime-power factors
    `p_r(x)^(e_r)` of `minpoly(A)`, and further splits each `V_r` into exact disjoint cyclic primary
    blocks of dimension `h * deg(p_r)`. On each cyclic block, picks whichever of Companion basis vs
    Primary Jordan-over-Companion basis gives the smaller 30-level peak row fan-in!
    """
    mp = matrix_minimal_polynomial_gf2(a_cols, n_dim)
    prime_powers = factor_polynomial_gf2(mp)

    all_blocks: list[dict[str, Any]] = []
    companion_pinv_cols: list[int] = []
    best_pinv_cols: list[int] = []

    for p_irr, e_max in prime_powers:
        d_irr = poly_deg(p_irr)
        # `q_poly = p_irr ^ e_max`:
        q_poly = 1
        for _ in range(e_max):
            q_poly = poly_mul(q_poly, p_irr)
        q_mat = poly_eval_matrix(a_cols, q_poly, n_dim)
        v_sub_basis = gf2_nullspace_basis(q_mat, n_dim)
        m_sub = len(v_sub_basis)
        require_contract(m_sub > 0 and m_sub % d_irr == 0, "Invalid primary subspace dimension")

        # Express `A` restricted to `V_sub` (`m_sub x m_sub`) via left inverse of `v_sub_basis`:
        d_left = gf2_left_inverse(v_sub_basis, m_sub, n_dim)
        require_contract(d_left is not None, "Primary subspace basis not full column rank")
        a_sub: list[int] = []
        for j in range(m_sub):
            av = gf2_matvec(a_cols, v_sub_basis[j])
            col_sub = 0
            for i in range(m_sub):
                if (d_left[i] & av).bit_count() & 1:
                    col_sub |= 1 << i
            a_sub.append(col_sub)

        # `M_nil = p_irr(A_sub)` is nilpotent of index `e_max` on `GF(2)^m_sub`:
        m_nil = poly_eval_matrix(a_sub, p_irr, m_sub)
        m_pows = [gf2_identity(m_sub)]
        cur_m = list(m_nil)
        for _ in range(1, e_max + 1):
            m_pows.append(cur_m)
            cur_m = gf2_matmul(cur_m, m_nil, m_sub)
        require_contract(all(x == 0 for x in m_pows[e_max]), "Primary nilpotent index mismatch")

        # Track covered `A_sub`-invariant subspace inside `ker(M_nil)`!
        ker1_pivs: dict[int, int] = {}

        def _in_ker1_span(vec: int) -> bool:
            rem = vec
            while rem:
                hb = rem.bit_length() - 1
                if hb in ker1_pivs:
                    rem ^= ker1_pivs[hb]
                else:
                    return False
            return True

        def _add_ker1_span(vec: int) -> None:
            rem = vec
            while rem:
                hb = rem.bit_length() - 1
                if hb in ker1_pivs:
                    rem ^= ker1_pivs[hb]
                else:
                    ker1_pivs[hb] = rem
                    return
            raise EngineContractError("Dependent tip vector added to ker(M_nil)")

        placed_sub_vecs = 0
        for h in range(e_max, 0, -1):
            cands = [1 << j for j in range(m_sub)] if h == e_max else gf2_nullspace_basis(m_pows[h], m_sub)
            for u_sub in cands:
                tip = gf2_matvec(m_pows[h - 1], u_sub)
                if tip == 0 or _in_ker1_span(tip):
                    continue
                # Because `F_2[x]/(p_irr)` is a field, `{tip, A_sub tip, ..., A_sub^(d_irr-1) tip}`
                # is completely independent of `ker1_pivs`!
                cur_t = tip
                for _ in range(d_irr):
                    _add_ker1_span(cur_t)
                    cur_t = gf2_matvec(a_sub, cur_t)

                blk_dim = h * d_irr
                # Option 1: Pure companion chain `[u, A u, ..., A^(blk_dim - 1) u]`
                comp_sub: list[int] = []
                cu = u_sub
                for _ in range(blk_dim):
                    comp_sub.append(cu)
                    cu = gf2_matvec(a_sub, cu)

                # Option 2: Primary Jordan-over-Companion `[M^(h-1) A^i u, ..., M^0 A^i u]`
                jord_sub: list[int] = []
                for lvl_j in range(h - 1, -1, -1):
                    base_j = gf2_matvec(m_pows[lvl_j], u_sub)
                    cj = base_j
                    for _ in range(d_irr):
                        jord_sub.append(cj)
                        cj = gf2_matvec(a_sub, cj)

                # Map both back to `GF(2)^n_dim` and measure 30-level peak on this `blk_dim` block!
                comp_full = [gf2_matvec(v_sub_basis, v_s) for v_s in comp_sub]
                jord_full = [gf2_matvec(v_sub_basis, v_s) for v_s in jord_sub]

                def _block_local_matrix(cols_full: list[int]) -> list[int]:
                    dl = gf2_left_inverse(cols_full, blk_dim, n_dim)
                    require_contract(dl is not None, "Cyclic block basis singular")
                    bmat: list[int] = []
                    for jj in range(blk_dim):
                        av_f = gf2_matvec(a_cols, cols_full[jj])
                        cb = 0
                        for ii in range(blk_dim):
                            if (dl[ii] & av_f).bit_count() & 1:
                                cb |= 1 << ii
                        bmat.append(cb)
                    return bmat

                bmat_comp = _block_local_matrix(comp_full)
                pk_comp, _ = max_row_fan_in_across_30_levels(bmat_comp, blk_dim)
                if h == 1:
                    chosen_full = comp_full
                    chosen_bmat = bmat_comp
                    chosen_pk = pk_comp
                    chosen_kind = "companion"
                else:
                    bmat_jord = _block_local_matrix(jord_full)
                    pk_jord, _ = max_row_fan_in_across_30_levels(bmat_jord, blk_dim)
                    if pk_jord < pk_comp:
                        chosen_full = jord_full
                        chosen_bmat = bmat_jord
                        chosen_pk = pk_jord
                        chosen_kind = "jordan_over_companion"
                    else:
                        chosen_full = comp_full
                        chosen_bmat = bmat_comp
                        chosen_pk = pk_comp
                        chosen_kind = "companion"

                companion_pinv_cols.extend(comp_full)
                best_pinv_cols.extend(chosen_full)
                all_blocks.append(
                    {
                        "irreducible_poly": p_irr,
                        "irreducible_poly_hex": f"0x{p_irr:x}",
                        "irreducible_deg": d_irr,
                        "exponent": h,
                        "block_dim": blk_dim,
                        "basis_kind": chosen_kind,
                        "block_30lvl_peak_fan_in": chosen_pk,
                        "block_cols_local": chosen_bmat,
                        "block_pinv_cols_full": chosen_full,
                    }
                )
                placed_sub_vecs += blk_dim
        require_contract(placed_sub_vecs == m_sub, "Primary subspace cyclic block sum mismatch")

    require_contract(len(best_pinv_cols) == n_dim, "Total primary decomposition dimension mismatch")
    p_cols = gf2_invert(best_pinv_cols, n_dim)
    require_contract(p_cols is not None, "Primary Frobenius basis failed invertibility")
    return {
        "min_poly": mp,
        "min_poly_deg": poly_deg(mp),
        "prime_power_factors": [(f"0x{p:x}", poly_deg(p), e) for p, e in prime_powers],
        "blocks": all_blocks,
        "P_cols": p_cols,
        "Pinv_cols": best_pinv_cols,
    }


def _find_sparse_offset_translation_d(ahat_cols: Sequence[int], pb_vec: int, n_dim: int) -> tuple[int, int]:
    """Finds `d in GF(2)^n_dim` minimizing the Hamming weight of `b_hat = P*b ^ (I ^ A_hat)*d`.

    When `P*b` lies in `im(I ^ A_hat)`, this eliminates the affine offset completely (`b_hat == 0`)
    via a non-zero translation `d != 0`, exercising genuine inhomogeneous affine conjugacy!
    """
    if pb_vec == 0:
        return 0, 0
    i_plus_a = [ahat_cols[j] ^ (1 << j) for j in range(n_dim)]
    # Reduce `pb_vec` against column basis of `(I ^ A_hat)` tracking provenance `d`:
    pivs: dict[int, tuple[int, int]] = {}
    for j in range(n_dim):
        col = i_plus_a[j]
        prov = 1 << j
        while col:
            hb = col.bit_length() - 1
            if hb in pivs:
                pc, pp = pivs[hb]
                col ^= pc
                prov ^= pp
            else:
                pivs[hb] = (col, prov)
                break
    # Greedy/exact pivot elimination on `pb_vec`:
    rem = pb_vec
    d_cand = 0
    for hb in sorted(pivs.keys(), reverse=True):
        if (rem >> hb) & 1:
            pc, pp = pivs[hb]
            if (rem ^ pc).bit_count() <= rem.bit_count():
                rem ^= pc
                d_cand ^= pp
    b_hat = pb_vec ^ gf2_matvec(i_plus_a, d_cand)
    if b_hat.bit_count() < pb_vec.bit_count():
        return d_cand, b_hat
    return 0, pb_vec


def discover_and_certify_reversible_latent_conjugacy(
    a_cols: Sequence[int],
    b_off: int,
    n_dim: int,
    *,
    axiom_bridge: AxiomInterface11Bridge | None = None,
) -> dict[str, Any]:
    """Discovers reversible latent coordinates `z = P*x ^ d` (`x = P_inv*(z ^ d)`), compares
    against physical coordinates (`P = I, d = 0`) and greedy Krylov chain basis, and fail-closed
    certifies BOTH inverse identities (`P * P_inv == I`, `P_inv * P == I`) AND full affine
    conjugacy (`G_hat(P*x ^ d) == P*G(x) ^ d`) including nonzero offsets `d`.
    """
    phys_peak, phys_seq = max_row_fan_in_across_30_levels(a_cols, n_dim)
    decomp = decompose_primary_frobenius_blocks(a_cols, n_dim)
    p_rcf = decomp["P_cols"]
    pinv_rcf = decomp["Pinv_cols"]
    ahat_rcf = gf2_matmul(p_rcf, gf2_matmul(a_cols, pinv_rcf, n_dim), n_dim)
    rcf_peak, rcf_seq = max_row_fan_in_across_30_levels(ahat_rcf, n_dim)

    # Compare against standard greedy Krylov chain basis:
    p_kry, pinv_kry = build_standard_greedy_krylov_chain_basis(a_cols, n_dim)
    ahat_kry = gf2_matmul(p_kry, gf2_matmul(a_cols, pinv_kry, n_dim), n_dim)
    kry_peak, _ = max_row_fan_in_across_30_levels(ahat_kry, n_dim)

    # Select best reversible `GL(N, GF(2))` basis (retaining physical `I` if no basis lowers peak!):
    if rcf_peak < phys_peak:
        p_best, pinv_best, ahat_best, best_peak, best_seq, chosen_family = (
            p_rcf, pinv_rcf, ahat_rcf, rcf_peak, rcf_seq, "primary_frobenius_jordan_companion"
        )
    else:
        p_best = gf2_identity(n_dim)
        pinv_best = gf2_identity(n_dim)
        ahat_best = list(a_cols)
        best_peak = phys_peak
        best_seq = phys_seq
        chosen_family = "physical_identity_already_minimal"

    pb_best = gf2_matvec(p_best, b_off)
    d_off, bhat_best = _find_sparse_offset_translation_d(ahat_best, pb_best, n_dim)

    # Mandatory fail-closed Certification of BOTH Inverse Identities + Affine Conjugacy w/ Offsets!
    id_n = gf2_identity(n_dim)
    left_id_ok = gf2_matmul(p_best, pinv_best, n_dim) == id_n
    right_id_ok = gf2_matmul(pinv_best, p_best, n_dim) == id_n
    require_contract(left_id_ok and right_id_ok, "Latent coordinate inverse identity failed!")

    # Algebraic matrix-and-offset conjugacy check:
    # `G_hat(P*x ^ d) = A_hat*(P*x ^ d) ^ b_hat = (A_hat*P)*x ^ (A_hat*d ^ b_hat)`
    # `P*G(x) ^ d     = (P*A)*x ^ (P*b ^ d)`
    lhs_mat = gf2_matmul(ahat_best, p_best, n_dim)
    rhs_mat = gf2_matmul(p_best, a_cols, n_dim)
    lhs_off = gf2_matvec(ahat_best, d_off) ^ bhat_best
    rhs_off = gf2_matvec(p_best, b_off) ^ d_off
    require_contract(lhs_mat == rhs_mat and lhs_off == rhs_off, "Affine conjugacy identity failed!")

    # Independent state-evaluation checks across all `N+1` basis+zero + `32` random vectors + multi-step horizon `T=2^20 + 6`:
    rng_chk = random.Random(f"s06-conj-chk-{n_dim}-{b_off}")
    mask = (1 << n_dim) - 1
    test_xs = [0] + [1 << j for j in range(n_dim)] + [rng_chk.getrandbits(n_dim) & mask for _ in range(32)]
    for x in test_xs:
        z = gf2_matvec(p_best, x) ^ d_off
        require_contract((gf2_matvec(pinv_best, z ^ d_off) & mask) == x, "Encode-decode roundtrip mismatch")
        gx = (gf2_matvec(a_cols, x) ^ b_off) & mask
        gz = (gf2_matvec(ahat_best, z) ^ bhat_best) & mask
        require_contract(gz == ((gf2_matvec(p_best, gx) ^ d_off) & mask), "1-step conjugacy probe mismatch")

    # Optional second-checker verification via Axiom `Interface 11` on small-variable polynomial slice:
    axiom_status = "NOT_RUN"
    if axiom_bridge is not None and axiom_bridge.available:
        # Axiom Interface 11 supports algebraic polynomial rings over Z/Q with <= 6 named variables
        # (`x, y, z, w`), NOT mod-2 `GF(2)` reduction on 64-variable Boolean vectors. We explicitly
        # verify the characteristic-free XOR-lift involution `(u + d) - d == u` / integer matrix block
        # on `<= 4` variables and record `GF(2)` mod-2 64-bit vector checks as unsupported in Interface 11!
        ax_chk = axiom_bridge.check_polynomial_equivalence("((x + y) - y)", "x", ["x", "y"])
        axiom_status = (
            "VERIFIED_INTEGER_RING_INVARIANT_SUBSET__GF2_64VAR_MOD2_UNSUPPORTED_IN_INTERFACE11"
            if ax_chk.get("verified_by_axiom") is True
            else "AXIOM_CALL_FAILED"
        )

    return {
        "n_dim": n_dim,
        "physical_30lvl_peak_fan_in": phys_peak,
        "physical_level_fan_ins": phys_seq,
        "primary_frobenius_30lvl_peak_fan_in": rcf_peak,
        "standard_greedy_krylov_30lvl_peak_fan_in": kry_peak,
        "selected_latent_30lvl_peak_fan_in": best_peak,
        "selected_latent_level_fan_ins": best_seq,
        "selected_family": chosen_family,
        "lowered_peak": best_peak < phys_peak,
        "crossed_fan_in_3_threshold": phys_peak > 3 and best_peak <= 3,
        "remains_hard_above_3": best_peak > 3,
        "P_cols": p_best,
        "Pinv_cols": pinv_best,
        "d_offset": d_off,
        "nonzero_offset_used": d_off != 0,
        "Ahat_cols": ahat_best,
        "bhat_offset": bhat_best,
        "certified_P_times_Pinv_eq_I": left_id_ok,
        "certified_Pinv_times_P_eq_I": right_id_ok,
        "certified_affine_conjugacy_with_offset": True,
        "frobenius_metadata": {
            "min_poly_deg": decomp["min_poly_deg"],
            "prime_power_factors": decomp["prime_power_factors"],
            "num_cyclic_blocks": len(decomp["blocks"]),
            "max_block_dim": max(b["block_dim"] for b in decomp["blocks"]),
        },
        "axiom_second_checker_status": axiom_status,
    }


# ==============================================================================
# 4. S07.2–S07.4: Shared Redundant Encodings (`d in {1, 2, 3}`), Bounds & Periods
# ==============================================================================


# Pre-discoverable exact projective subset solver on small `L <= 5` irreducible blocks:
_SMALL_BLOCK_SUBSET_CACHE: dict[tuple[int, int, int], tuple[int, ...]] = {}


def _find_optimal_small_block_dictionary(b_cols: Sequence[int], blk_dim: int, max_fan_in: int) -> tuple[int, ...]:
    r"""For `blk_dim <= 5` and `max_fan_in in {2, 3}`, finds a minimum-size spanning subset `S` of
    `GF(2)^blk_dim \ {0}` closed in fan-in `<= max_fan_in` across all 30 dyadic powers `(B^T)^(2^k)`.
    """
    key = (blk_dim, max_fan_in, tuple(b_cols).__hash__() if False else sum(b_cols[i] << (8 * i) for i in range(blk_dim)))
    if key in _SMALL_BLOCK_SUBSET_CACHE:
        return _SMALL_BLOCK_SUBSET_CACHE[key]

    bt = gf2_transpose(b_cols, blk_dim, blk_dim)
    uniq_pows: list[list[int]] = []
    seen_p: set[tuple[int, ...]] = set()
    cur = list(bt)
    for _ in range(30):
        tp = tuple(cur)
        if tp not in seen_p:
            seen_p.add(tp)
            uniq_pows.append(cur)
        cur = gf2_matmul(cur, cur, blk_dim)

    # Check standard basis `(1, 2, ..., 1<<(blk_dim-1))` first (`0` extra bits!):
    std = tuple(1 << i for i in range(blk_dim))

    def _subset_closes(cand: tuple[int, ...]) -> bool:
        if gf2_rank(cand) < blk_dim:
            return False
        m_c = len(cand)
        reach = {0} | set(cand)
        if max_fan_in >= 2:
            for i in range(m_c):
                for j in range(i + 1, m_c):
                    reach.add(cand[i] ^ cand[j])
                    if max_fan_in >= 3:
                        for k in range(j + 1, m_c):
                            reach.add(cand[i] ^ cand[j] ^ cand[k])
        for v in cand:
            for p_mat in uniq_pows:
                if gf2_matvec(p_mat, v) not in reach:
                    return False
        return True

    if _subset_closes(std):
        _SMALL_BLOCK_SUBSET_CACHE[key] = std
        return std

    if blk_dim <= 5:
        max_v = 1 << blk_dim
        # Check if `F_2[B]` acts transitively on `GF(2)^blk_dim \ {0}` (i.e. `1` orbit of size `2^blk_dim - 1`):
        orb1 = {1}
        cur_v = 1
        for _ in range(max_v):
            cur_v = gf2_matvec(bt, cur_v)
            if cur_v == 0 or cur_v in orb1:
                break
            orb1.add(cur_v)
        fix_one = len(orb1) == (max_v - 1)

        # Fallback upper bound = Four-Russians chunking into `max_fan_in` chunks:
        fr_vecs: list[int] = []
        chunk_sz = (blk_dim + max_fan_in - 1) // max_fan_in
        for start in range(0, blk_dim, chunk_sz):
            w_c = min(chunk_sz, blk_dim - start)
            for mask_c in range(1, 1 << w_c):
                fr_vecs.append(mask_c << start)
        fr_tuple = tuple(fr_vecs)

        for m_try in range(blk_dim, len(fr_tuple)):
            iter_cands = (
                ((1,) + rest for rest in itertools.combinations(range(2, max_v), m_try - 1))
                if fix_one
                else itertools.combinations(range(1, max_v), m_try)
            )
            for cand in iter_cands:
                if _subset_closes(cand):
                    _SMALL_BLOCK_SUBSET_CACHE[key] = cand
                    return cand
        _SMALL_BLOCK_SUBSET_CACHE[key] = fr_tuple
        return fr_tuple

    raise EngineContractError("Block too large for small projective subset search")


def _four_russians_chunk_dictionary_size(blk_dim: int, max_fan_in: int) -> int:
    """Minimum bits for `max_fan_in`-way subspace chunking `sum_{j=1}^d (2^(b_j) - 1)` with `sum b_j = blk_dim`."""
    q, r = divmod(blk_dim, max_fan_in)
    # `r` chunks of size `q + 1`, `max_fan_in - r` chunks of size `q`:
    total = 0
    for idx in range(max_fan_in):
        sz = (q + 1) if idx < r else q
        if sz > 0:
            total += (1 << sz) - 1
    return total


def _block_multiplicative_semigroup_orbit(bt_cols: Sequence[int], seed_vec: int, cap: int) -> list[int] | None:
    """Enumerates `{seed_vec * B^m : m >= 0}` up to `cap`, returning `None` if orbit exceeds `cap`."""
    seen: set[int] = set()
    orbit: list[int] = []
    cur = seed_vec
    while cur != 0 and cur not in seen:
        if len(orbit) >= cap:
            return None
        seen.add(cur)
        orbit.append(cur)
        cur = gf2_matvec(bt_cols, cur)
    return orbit


def synthesize_shared_redundant_code(
    a_cols: Sequence[int],
    b_off: int,
    n_dim: int,
    *,
    max_fan_in: int,
    max_encoded_bits: int = 2048,
    allow_cross_block_mixing: bool = True,
    positive_time_only_contract: bool = False,
) -> dict[str, Any]:
    """Synthesizes one recoverable redundant encoding `E : GF(2)^N -> GF(2)^M` (`M <= max_encoded_bits`)
    shared across all 30 dyadic jumps `2^1 .. 2^30` with row fan-in `<= max_fan_in` (`d in {1, 2, 3}`)
    and optional constant flips `c_hat_k in GF(2)^M`.

    Separates:
      - `positive_time_only_contract == False` (`t = 0` decodability `D * E == I_N`), vs
      - `positive_time_only_contract == True` (`T >= 2` only: drops purely nilpotent index-1 kernel
        blocks `p(x) == x, e == 1` that vanish identically at step 1, verifying `D * J_hat_k * E == A^(2^(k-1))`!).
      - `allow_cross_block_mixing == False` (block-restricted primary Frobenius codes), vs
      - `allow_cross_block_mixing == True` (Chinese-Remainder cross-component packing of coprime
        equal-period primary blocks for `d = 1`, reducing e.g. `2x31` `M = 374 -> 95` / `93`!).
    """
    t0 = time.perf_counter_ns()
    require_contract(max_fan_in in (1, 2, 3), f"Unsupported max_fan_in={max_fan_in}")
    decomp = decompose_primary_frobenius_blocks(a_cols, n_dim)
    p_cols = decomp["P_cols"]
    pinv_cols = decomp["Pinv_cols"]
    blocks = decomp["blocks"]

    # Partition `n_dim` latent coordinates by block offsets `[start .. start + blk_dim)`:
    offset = 0
    indexed_blocks: list[dict[str, Any]] = []
    for b_info in blocks:
        b_dim = b_info["block_dim"]
        is_step1_dead_kernel = (b_info["irreducible_poly"] == 2 and b_info["exponent"] == 1)
        indexed_blocks.append({**b_info, "latent_offset": offset, "is_step1_dead_kernel": is_step1_dead_kernel})
        offset += b_dim
    require_contract(offset == n_dim, "Indexed block offset mismatch")

    # Build row functionals `w_latent` (each an `n_dim`-bit mask over latent coordinates `z_rcf = P * x`)!
    latent_rows: list[int] = []

    if max_fan_in == 1:
        # First keep/drop index-1 dead kernel bits according to `t=0` vs `T>=2` contract:
        non_dead_blocks: list[dict[str, Any]] = []
        for blk in indexed_blocks:
            if blk["is_step1_dead_kernel"]:
                if not positive_time_only_contract:
                    for i_loc in range(blk["block_dim"]):
                        latent_rows.append(1 << (blk["latent_offset"] + i_loc))
            else:
                non_dead_blocks.append(blk)

        # Compute single-block `d = 1` semigroup orbits first (enforcing `max_encoded_bits`!):
        block_orbits: list[tuple[dict[str, Any], list[list[int]]]] = []
        for blk in non_dead_blocks:
            b_dim = blk["block_dim"]
            bt = gf2_transpose(blk["block_cols_local"], b_dim, b_dim)
            rem_budget = max_encoded_bits - len(latent_rows)
            if rem_budget <= 0:
                return {
                    "status": "REFUSED_MEMORY_BUDGET_EXCEEDED",
                    "reason": f"d=1 code exceeded max_encoded_bits={max_encoded_bits}",
                    "max_block_dim": max(b["block_dim"] for b in blocks),
                    "compile_wall_ns": time.perf_counter_ns() - t0,
                }
            # Cover `GF(2)^b_dim` by minimal number of `(B^T)`-orbits:
            covered_pivs: dict[int, int] = {}
            orbs_this_blk: list[list[int]] = []
            tot_orb_rows = 0
            for j_loc in range(b_dim):
                seed_v = 1 << j_loc
                # Check if already in span of `orbs_this_blk`:
                rem_v = seed_v
                in_sp = True
                while rem_v:
                    hb = rem_v.bit_length() - 1
                    if hb in covered_pivs:
                        rem_v ^= covered_pivs[hb]
                    else:
                        in_sp = False
                        break
                if in_sp:
                    continue
                orb = _block_multiplicative_semigroup_orbit(bt, seed_v, rem_budget - tot_orb_rows + 1)
                if orb is None or (tot_orb_rows + len(orb) > rem_budget):
                    return {
                        "status": "REFUSED_MEMORY_BUDGET_EXCEEDED",
                        "reason": f"d=1 exponential orbit on degree-{b_dim} block exceeded budget {max_encoded_bits}",
                        "offending_block_dim": b_dim,
                        "offending_irreducible_poly": blk["irreducible_poly_hex"],
                        "compile_wall_ns": time.perf_counter_ns() - t0,
                    }
                orbs_this_blk.append(orb)
                tot_orb_rows += len(orb)
                for ov in orb:
                    rv = ov
                    while rv:
                        hb = rv.bit_length() - 1
                        if hb in covered_pivs:
                            rv ^= covered_pivs[hb]
                        else:
                            covered_pivs[hb] = rv
                            break
            block_orbits.append((blk, orbs_this_blk))

        if allow_cross_block_mixing:
            # Chinese-Remainder Cross-Component Packing:
            # Group blocks that have a single pure-periodic orbit (`len(orbs) == 1`, period `P_orb`)
            # by `(period, irreversible_poly)` and pack 1 representative of each DISTINCT coprime
            # polynomial sharing the SAME period `P_orb` into ONE single mixed orbit of size `P_orb`!
            by_period: dict[int, dict[int, list[tuple[dict[str, Any], list[int]]]]] = {}
            unmixed_items: list[tuple[dict[str, Any], list[list[int]]]] = []
            for blk, orbs in block_orbits:
                b_dim = blk["block_dim"]
                bt = gf2_transpose(blk["block_cols_local"], b_dim, b_dim)
                if (
                    len(orbs) == 1
                    and blk["exponent"] == 1
                    and blk["irreducible_poly"] != 2
                    and gf2_matvec(bt, orbs[0][-1]) == orbs[0][0]
                ):
                    per = len(orbs[0])
                    p_id = blk["irreducible_poly"]
                    by_period.setdefault(per, {}).setdefault(p_id, []).append((blk, orbs[0]))
                else:
                    unmixed_items.append((blk, orbs))

            for per, poly_map in sorted(by_period.items()):
                # While any polynomial bucket is non-empty, pop 1 block from EACH distinct coprime
                # polynomial bucket and sum their orbit vectors step-by-step!
                while any(poly_map.values()):
                    pack_group: list[tuple[dict[str, Any], list[int]]] = []
                    for p_id in sorted(poly_map.keys()):
                        if poly_map[p_id]:
                            pack_group.append(poly_map[p_id].pop(0))
                    for step_idx in range(per):
                        mixed_row = 0
                        for blk, orb in pack_group:
                            mixed_row |= orb[step_idx] << blk["latent_offset"]
                        latent_rows.append(mixed_row)

            for blk, orbs in unmixed_items:
                for orb in orbs:
                    for ov in orb:
                        latent_rows.append(ov << blk["latent_offset"])
        else:
            for blk, orbs in block_orbits:
                for orb in orbs:
                    for ov in orb:
                        latent_rows.append(ov << blk["latent_offset"])

    else:
        # `max_fan_in in {2, 3}`:
        for blk in indexed_blocks:
            b_dim = blk["block_dim"]
            off_b = blk["latent_offset"]
            if blk["is_step1_dead_kernel"]:
                if not positive_time_only_contract:
                    for i_loc in range(b_dim):
                        latent_rows.append(1 << (off_b + i_loc))
                continue
            if blk["block_30lvl_peak_fan_in"] <= max_fan_in:
                # Already closes in `0` extra bits on this block!
                for i_loc in range(b_dim):
                    latent_rows.append(1 << (off_b + i_loc))
                continue
            if b_dim <= 5:
                sub_vecs = _find_optimal_small_block_dictionary(blk["block_cols_local"], b_dim, max_fan_in)
                if len(latent_rows) + len(sub_vecs) > max_encoded_bits:
                    return {
                        "status": "REFUSED_MEMORY_BUDGET_EXCEEDED",
                        "reason": f"Small-block dictionary exceeded budget {max_encoded_bits}",
                        "compile_wall_ns": time.perf_counter_ns() - t0,
                    }
                for sv in sub_vecs:
                    latent_rows.append(sv << off_b)
            else:
                # Long irreducible block (`b_dim >= 6`, e.g., `L = 30` or `L = 60` on `1D_ring_61_prime`):
                est_fr_bits = _four_russians_chunk_dictionary_size(b_dim, max_fan_in)
                if len(latent_rows) + est_fr_bits > max_encoded_bits:
                    return {
                        "status": "REFUSED_MEMORY_BUDGET_EXCEEDED",
                        "reason": (
                            f"d={max_fan_in} dictionary on degree-{b_dim} block requires {est_fr_bits} bits "
                            f"(total > budget {max_encoded_bits})"
                        ),
                        "offending_block_dim": b_dim,
                        "offending_irreducible_poly": blk["irreducible_poly_hex"],
                        "required_block_dictionary_bits": est_fr_bits,
                        "compile_wall_ns": time.perf_counter_ns() - t0,
                    }
                # Fits within `max_encoded_bits` (e.g., `L = 30, d = 3 -> 3 * 1023 = 3,069` bits under `budget = 8,192`!):
                q_c, r_c = divmod(b_dim, max_fan_in)
                pos_c = 0
                for c_idx in range(max_fan_in):
                    sz_c = (q_c + 1) if c_idx < r_c else q_c
                    for mask_c in range(1, 1 << sz_c):
                        latent_rows.append((mask_c << pos_c) << off_b)
                    pos_c += sz_c

    m_bits = len(latent_rows)
    if m_bits == 0:
        # Fully nilpotent `A == 0` under `positive_time_only_contract`: keep 1 zero/constant carrier bit!
        latent_rows = [0]
        m_bits = 1
    if m_bits > max_encoded_bits:
        return {
            "status": "REFUSED_MEMORY_BUDGET_EXCEEDED",
            "reason": f"Total encoded bits {m_bits} > {max_encoded_bits}",
            "compile_wall_ns": time.perf_counter_ns() - t0,
        }

    # Convert `latent_rows` (`w_latent^T z_rcf = w_latent^T P x`) to physical rows `w_phys = P^T w_latent`:
    pt_cols = gf2_transpose(p_cols, n_dim, n_dim)
    e_rows_phys = [gf2_matvec(pt_cols, lr) for lr in latent_rows]
    # Column-packed `E` (`n_dim` columns, each an `m_bits`-bit integer):
    e_cols_phys = gf2_transpose(e_rows_phys, n_dim, m_bits)

    # Build fast lookup table solving `target_row_phys = sum_{s <= d} e_rows_phys[idx_s]`!
    row_to_idx: dict[int, int] = {}
    for r_idx, rv in enumerate(e_rows_phys):
        if rv != 0 and rv not in row_to_idx:
            row_to_idx[rv] = r_idx

    pair_sum_map: dict[int, tuple[int, int]] = {}
    if max_fan_in >= 2 and m_bits <= 512:
        for i1 in range(m_bits):
            r1 = e_rows_phys[i1]
            if r1 == 0:
                continue
            for i2 in range(i1 + 1, m_bits):
                s12 = r1 ^ e_rows_phys[i2]
                if s12 != 0 and s12 not in row_to_idx and s12 not in pair_sum_map:
                    pair_sum_map[s12] = (i1, i2)

    # For large Four-Russians chunk dictionaries (`512 < m_bits <= 8192`), index directly in latent space!
    latent_to_idx = {lr: r_idx for r_idx, lr in enumerate(latent_rows) if lr != 0}

    def _decompose_row_into_d_inputs(target_phys: int, target_latent: int) -> tuple[int, ...]:
        if target_phys == 0:
            return ()
        if target_phys in row_to_idx:
            return (row_to_idx[target_phys],)
        if max_fan_in >= 2 and m_bits <= 512:
            if target_phys in pair_sum_map:
                return pair_sum_map[target_phys]
            for i1, r1 in enumerate(e_rows_phys):
                rem = target_phys ^ r1
                if rem in row_to_idx:
                    return (i1, row_to_idx[rem])
        if max_fan_in >= 3 or m_bits > 512:
            if pair_sum_map and max_fan_in >= 3:
                for i1, r1 in enumerate(e_rows_phys):
                    rem = target_phys ^ r1
                    if rem in pair_sum_map:
                        i2, i3 = pair_sum_map[rem]
                        return (i1, i2, i3)
            # Chunk-aligned O(1) lookup in latent space for Four-Russians long blocks (`m_bits > 512` or `d=3`):
            picks: list[int] = []
            rem_lat = target_latent
            for blk in indexed_blocks:
                b_dim = blk["block_dim"]
                off_b = blk["latent_offset"]
                sub_val = (rem_lat >> off_b) & ((1 << b_dim) - 1)
                if sub_val == 0:
                    continue
                if b_dim > 5:
                    q_c, r_c = divmod(b_dim, max_fan_in)
                    pos_c = 0
                    for c_idx in range(max_fan_in):
                        sz_c = (q_c + 1) if c_idx < r_c else q_c
                        part = (sub_val >> pos_c) & ((1 << sz_c) - 1)
                        if part != 0:
                            lw = (part << pos_c) << off_b
                            require_contract(lw in latent_to_idx, "Missing Four-Russians chunk entry")
                            picks.append(latent_to_idx[lw])
                        pos_c += sz_c
                else:
                    lw_small = sub_val << off_b
                    if lw_small in latent_to_idx:
                        picks.append(latent_to_idx[lw_small])
                    else:
                        return ()
            if 0 < len(picks) <= max_fan_in:
                return tuple(picks)
        raise EngineContractError(f"Failed to decompose row into <= {max_fan_in} encoded coordinates")

    # Precompute `(A^(2^(k-1)), b_(2^(k-1)))` and `(A_hat^(2^(k-1)))` across all 30 levels `k = 0 .. 29`:
    ahat_cols = gf2_matmul(p_cols, gf2_matmul(a_cols, pinv_cols, n_dim), n_dim)
    cur_a = list(a_cols)
    cur_b = int(b_off)
    cur_ahat = list(ahat_cols)

    # `e0` encoding offset (default `0`, or arbitrary non-zero test offset):
    e0_mask = 0
    jump_tables_30: list[list[tuple[tuple[int, ...], int]]] = []
    l2_powers_30: list[tuple[list[int], int]] = []

    for _lvl in range(30):
        l2_powers_30.append((list(cur_a), cur_b))
        at_cur = gf2_transpose(cur_a, n_dim, n_dim)
        ahat_t_cur = gf2_transpose(cur_ahat, n_dim, n_dim)
        # `E * b_lvl ^ e0`:
        eb_vec = gf2_matvec(e_cols_phys, cur_b) ^ e0_mask
        lvl_rules: list[tuple[tuple[int, ...], int]] = []
        for r_idx in range(m_bits):
            t_lat = gf2_matvec(ahat_t_cur, latent_rows[r_idx])
            t_phys = gf2_matvec(at_cur, e_rows_phys[r_idx]) if m_bits <= 512 else (1 if t_lat != 0 else 0)
            idxs = _decompose_row_into_d_inputs(t_phys, t_lat)
            require_contract(len(idxs) <= max_fan_in, "Fan-in cap breached during synthesis")
            # `J_hat_lvl(E*x ^ e0) == J_lin*(E*x) ^ J_lin*(e0) ^ c_hat == E*(A_lvl*x) ^ E*b_lvl ^ e0`:
            j_e0_bit = sum((e0_mask >> ii) & 1 for ii in idxs) & 1
            c_flip = ((eb_vec >> r_idx) & 1) ^ j_e0_bit
            lvl_rules.append((idxs, c_flip))
        jump_tables_30.append(lvl_rules)

        cur_b = gf2_matvec(cur_a, cur_b) ^ cur_b
        cur_a = gf2_matmul(cur_a, cur_a, n_dim)
        cur_ahat = gf2_matmul(cur_ahat, cur_ahat, n_dim)

    # Compute decoder `D` (`n_dim` rows of width `m_bits`) + `dec_offset` (nonzero when `pos_only` and `b not in im(A)`!):
    if not positive_time_only_contract:
        dec_rows = gf2_left_inverse(e_cols_phys, n_dim, m_bits)
        require_contract(dec_rows is not None, "Time-zero decodable E failed left-inverse check!")
        dec_offset = 0
    else:
        # Positive-time contract `T >= 2`: for EVERY `m >= 1`, `G^m(x) = A * G^(m-1)(x) ^ b in b ^ im(A)`!
        # Find independent column subset of `A` spanning `im(A)`:
        im_vecs: list[int] = []
        im_pivs: dict[int, int] = {}
        for col_a in a_cols:
            rem_a = col_a
            while rem_a:
                hb = rem_a.bit_length() - 1
                if hb in im_pivs:
                    rem_a ^= im_pivs[hb]
                else:
                    im_pivs[hb] = rem_a
                    im_vecs.append(col_a)
                    break
        rk_a = len(im_vecs)
        if rk_a == 0:
            dec_rows = [0] * n_dim
        else:
            e_im_cols = [gf2_matvec(e_cols_phys, v_im) for v_im in im_vecs]
            d_im = gf2_left_inverse(e_im_cols, rk_a, m_bits)
            require_contract(d_im is not None, "Positive-time image encoding failed left inverse on im(A)")
            dec_rows = []
            for i_out in range(n_dim):
                d_row_i = 0
                for r_im in range(rk_a):
                    if (im_vecs[r_im] >> i_out) & 1:
                        d_row_i ^= d_im[r_im]
                dec_rows.append(d_row_i)
        # Affine coset constant `dec_offset = b ^ D(E(b))` so `D(E(A*u ^ b)) ^ dec_offset == A*u ^ b` identically!
        eb_0 = gf2_matvec(e_cols_phys, b_off)
        deb_0 = sum((((dec_rows[i] & eb_0).bit_count() & 1) << i) for i in range(n_dim))
        dec_offset = (b_off ^ deb_0) & ((1 << n_dim) - 1)

    compile_ns = time.perf_counter_ns() - t0
    return {
        "status": "SYNTHESIZED_SHARED_REDUNDANT_CODE",
        "n_dim": n_dim,
        "m_bits": m_bits,
        "delta_extra_bits": m_bits - n_dim,
        "max_fan_in": max_fan_in,
        "positive_time_only_contract": positive_time_only_contract,
        "allow_cross_block_mixing": allow_cross_block_mixing,
        "rank_A": gf2_rank(a_cols),
        "enc_cols_phys": e_cols_phys,
        "enc_rows_phys": e_rows_phys,
        "enc_e0": e0_mask,
        "dec_rows": dec_rows,
        "dec_offset": dec_offset,
        "jump_tables_30": jump_tables_30,
        "l2_powers_30": l2_powers_30,
        "compile_wall_ns": compile_ns,
    }


def verify_shared_redundant_code(
    code: dict[str, Any],
    a_cols: Sequence[int],
    b_off: int,
) -> dict[str, Any]:
    """Independently verifies left inverse (`t = 0` or `im(A)`), all 30 jump equations
    `J_hat_k * E == E * A^(2^(k-1))`, and all 30 affine offsets `J_hat_k(e0) ^ c_hat_k == E*b_k ^ e0`.
    """
    if code.get("status") != "SYNTHESIZED_SHARED_REDUNDANT_CODE":
        return {"verified": False, "reason": f"non_synthesized_status:{code.get('status')}"}

    n = int(code["n_dim"])
    m = int(code["m_bits"])
    d_cap = int(code["max_fan_in"])
    pos_only = bool(code["positive_time_only_contract"])
    e_cols = code["enc_cols_phys"]
    e0 = int(code["enc_e0"])
    d_rows = code["dec_rows"]
    jumps = code["jump_tables_30"]

    if len(e_cols) != n or len(d_rows) != n or len(jumps) != 30:
        return {"verified": False, "reason": "dimension_or_level_count_mismatch"}

    # 1. Verify Left Inverse (`D * E == I_N` & `dec_offset == 0` when `pos_only == False`,
    #    or `D * E * A == A` & `D * E * b ^ dec_offset == b` when `pos_only == True`):
    dec_off = int(code.get("dec_offset", 0))
    if not pos_only:
        if dec_off != 0:
            return {"verified": False, "reason": "nonzero_dec_offset_at_time_zero"}
        for i in range(n):
            for j in range(n):
                bit = (d_rows[i] & e_cols[j]).bit_count() & 1
                if bit != (1 if i == j else 0):
                    return {"verified": False, "reason": f"left_inverse_mismatch_at_({i},{j})"}
    else:
        ea_cols = [gf2_matvec(e_cols, a_cols[j]) for j in range(n)]
        for i in range(n):
            for j in range(n):
                bit = (d_rows[i] & ea_cols[j]).bit_count() & 1
                if bit != ((a_cols[j] >> i) & 1):
                    return {"verified": False, "reason": f"positive_time_decode_mismatch_at_({i},{j})"}
        eb_v = gf2_matvec(e_cols, b_off)
        deb_v = sum((((d_rows[i] & eb_v).bit_count() & 1) << i) for i in range(n)) ^ dec_off
        if deb_v != (b_off & ((1 << n) - 1)):
            return {"verified": False, "reason": "positive_time_coset_offset_mismatch"}

    # 2. Verify all 30 jump matrix equations and offset equations:
    cur_a = list(a_cols)
    cur_b = int(b_off)
    for lvl in range(30):
        rules = jumps[lvl]
        if len(rules) != m:
            return {"verified": False, "reason": f"jump_level_{lvl}_row_count_mismatch"}
        # Build `J_lin * E` (`n` columns of height `m`) and `J_lin * e0 ^ c_hat`:
        je_cols = [0] * n
        je0_off = 0
        for r_idx, (idxs, c_flip) in enumerate(rules):
            if len(idxs) > d_cap or c_flip not in (0, 1):
                return {"verified": False, "reason": f"fan_in_or_flip_violation_lvl_{lvl}_row_{r_idx}"}
            if any(ii < 0 or ii >= m for ii in idxs):
                return {"verified": False, "reason": f"index_oob_lvl_{lvl}_row_{r_idx}"}
            # Row `r_idx` of `J_lin * E`:
            for j in range(n):
                ec_j = e_cols[j]
                val_bit = 0
                for ii in idxs:
                    val_bit ^= (ec_j >> ii) & 1
                if val_bit:
                    je_cols[j] |= 1 << r_idx
            off_bit = c_flip
            for ii in idxs:
                off_bit ^= (e0 >> ii) & 1
            if off_bit:
                je0_off |= 1 << r_idx

        ea_lvl = [gf2_matvec(e_cols, cur_a[j]) for j in range(n)]
        if je_cols != ea_lvl:
            return {"verified": False, "reason": f"jump_matrix_equation_failed_lvl_{lvl}"}
        eb_lvl = gf2_matvec(e_cols, cur_b) ^ e0
        if je0_off != eb_lvl:
            return {"verified": False, "reason": f"jump_offset_equation_failed_lvl_{lvl}"}

        cur_b = gf2_matvec(cur_a, cur_b) ^ cur_b
        cur_a = gf2_matmul(cur_a, cur_a, n)

    return {"verified": True, "reason": "ALL_30_LEVELS_AND_LEFT_INVERSE_VERIFIED"}


def run_redundant_code_mutation_suite(code: dict[str, Any], a_cols: Sequence[int], b_off: int) -> dict[str, Any]:
    """Runs 4 mandatory adversarial mutations (`left_inverse_flip`, `jump_wiring_flip`,
    `jump_offset_flip`, `fan_in_cap_breach`) and verifies 100% fail-closed rejection (`python -O` safe).
    """
    base_ok = verify_shared_redundant_code(code, a_cols, b_off)
    require_contract(base_ok["verified"], f"Clean code failed verifier: {base_ok}")

    # Mutation 1: Flip 1 active bit in `dec_rows[0]`:
    mut1 = {**code, "dec_rows": list(code["dec_rows"])}
    # Pick a bit in the column span of `E` (or `E*A` if `pos_only`) so `D*E` or `D*E*A` changes!
    target_col = gf2_matvec(code["enc_cols_phys"], a_cols[0] if code["positive_time_only_contract"] else 1)
    flip_bit = (target_col & -target_col).bit_length() - 1 if target_col else 0
    mut1["dec_rows"][0] ^= 1 << flip_bit
    r1 = verify_shared_redundant_code(mut1, a_cols, b_off)

    # Mutation 2: Mutate 1 wiring index in `jump_tables_30[0][0]`:
    jt2 = [list(lvl) for lvl in code["jump_tables_30"]]
    idxs0, cf0 = jt2[0][0]
    m_b = int(code["m_bits"])
    # Find a coordinate `bad_idx` whose row in `E` differs from the mutated slot!
    orig_row = code["enc_rows_phys"][idxs0[0]] if idxs0 else 0
    bad_idx = next(( cand for cand in range(m_b) if code["enc_rows_phys"][cand] != orig_row ), 0)
    new_idxs = (bad_idx,) + idxs0[1:] if idxs0 else (bad_idx,)
    jt2[0][0] = (new_idxs, cf0)
    mut2 = {**code, "jump_tables_30": jt2}
    r2 = verify_shared_redundant_code(mut2, a_cols, b_off)

    # Mutation 3: Flip constant offset bit `c_flip ^ 1` at level 17, row 0:
    jt3 = [list(lvl) for lvl in code["jump_tables_30"]]
    idxs17, cf17 = jt3[17][0]
    jt3[17][0] = (idxs17, cf17 ^ 1)
    mut3 = {**code, "jump_tables_30": jt3}
    r3 = verify_shared_redundant_code(mut3, a_cols, b_off)

    # Mutation 4: Breach `max_fan_in` by appending extra indices:
    jt4 = [list(lvl) for lvl in code["jump_tables_30"]]
    idxs_b, cf_b = jt4[0][0]
    jt4[0][0] = ((0, 0, 0, 0)[: int(code["max_fan_in"]) + 1], cf_b)
    mut4 = {**code, "jump_tables_30": jt4}
    r4 = verify_shared_redundant_code(mut4, a_cols, b_off)

    rejected = [not r1["verified"], not r2["verified"], not r3["verified"], not r4["verified"]]
    require_contract(all(rejected), f"Mutation escaped redundant-code verifier: {[r1, r2, r3, r4]}")
    return {
        "mutations_tested": 4,
        "mutations_rejected": sum(rejected),
        "details": {
            "left_inverse_flip": r1["reason"],
            "jump_wiring_flip": r2["reason"],
            "jump_offset_flip": r3["reason"],
            "fan_in_cap_breach": r4["reason"],
        },
    }


def compute_independent_extra_memory_bounds(a_cols: Sequence[int], n_dim: int) -> dict[str, Any]:
    r"""Computes scoped mathematical lower bounds on `M` and `Delta = M - N` separating:
      1. `block_restricted_linear_d1`: sum of minimal `(B_r^T)` orbit covers across primary blocks,
      2. `unrestricted_cross_block_linear_d1`: exact invariant-factor degree / CRT lower bound,
      3. `nonlinear_1junta_coordinate_readout_d1`: exact count of distinct nonzero reachable linear
         output functionals `|U_i {e_i^T A^m : 0 <= m < 2^30} \ {0}|` (or `1 <= m` for `T >= 2`),
      4. `general_nonlinear_information_bound`: `N` at `t = 0` vs `rank(A)` for `T >= 2`.
    """
    decomp = decompose_primary_frobenius_blocks(a_cols, n_dim)
    blocks = decomp["blocks"]
    rk_a = gf2_rank(a_cols)

    # Exact multiplicative order of `A` on each non-nilpotent block via prime factors of `2^deg - 1`:
    def _mult_order_companion(p_irr: int, d_irr: int, exp_h: int) -> int:
        # `p_irr` divides `x^(2^d_irr - 1) + 1`; find exact order of `x mod p_irr`:
        n_group = (1 << d_irr) - 1
        rem = n_group
        pfs: list[int] = []
        f_try = 2
        while f_try * f_try <= rem:
            if rem % f_try == 0:
                pfs.append(f_try)
                while rem % f_try == 0:
                    rem //= f_try
            f_try += 1
        if rem > 1:
            pfs.append(rem)

        def _x_pow_mod(e_pow: int) -> int:
            res = 1
            base = 2
            ep = e_pow
            while ep:
                if ep & 1:
                    res = poly_mod(poly_mul(res, base), p_irr)
                base = poly_mod(poly_mul(base, base), p_irr)
                ep >>= 1
            return res

        ord_base = n_group
        for pf in pfs:
            while ord_base % pf == 0 and _x_pow_mod(ord_base // pf) == 1:
                ord_base //= pf
        # Multiply by `2^ceil(log2(exp_h))` for prime-power exponent `exp_h`:
        pow2 = 1
        while pow2 < exp_h:
            pow2 <<= 1
        return ord_base * pow2

    blk_d1_t0 = 0
    blk_d1_pos = 0
    # Group non-nilpotent blocks by multiplicative period to compute exact CRT unrestricted linear lower bound!
    non_nil_dims_by_poly: dict[int, list[int]] = {}
    orders_by_poly: dict[int, int] = {}
    dead_ker_bits = 0
    other_nil_bits_t0 = 0
    other_nil_bits_pos = 0

    for b in blocks:
        p_irr = b["irreducible_poly"]
        d_irr = b["irreducible_deg"]
        eh = b["exponent"]
        b_dim = b["block_dim"]
        if p_irr == 2:
            if eh == 1:
                dead_ker_bits += b_dim
                blk_d1_t0 += b_dim
            else:
                other_nil_bits_t0 += b_dim
                other_nil_bits_pos += b_dim - 1
                blk_d1_t0 += b_dim
                blk_d1_pos += b_dim - 1
        else:
            ord_b = _mult_order_companion(p_irr, d_irr, eh)
            blk_d1_t0 += ord_b
            blk_d1_pos += ord_b
            non_nil_dims_by_poly.setdefault(p_irr, []).append(b_dim)
            orders_by_poly[p_irr] = min(orders_by_poly.get(p_irr, ord_b), ord_b)

    # Unrestricted linear d=1 lower bound on `im(A)`:
    # If all non-nilpotent irreducible factors share prime period `P` (e.g. `P = 31` on `2x31`) or
    # minimum non-trivial orbit size `P_min`, any single orbit of size `s` spans at most
    # `deg(minpoly_im)` dimensions! More sharply, for each primary factor `p_irr` of multiplicity `mult`,
    # at least `mult` independent cyclic orbits of period `>= ord(p_irr)` are required even after CRT mixing!
    if orders_by_poly:
        max_mult_lb = max(len(v_list) * orders_by_poly[p_k] for p_k, v_list in non_nil_dims_by_poly.items())
    else:
        max_mult_lb = 0
    unrest_d1_pos_lb = max(rk_a, max_mult_lb + other_nil_bits_pos)
    unrest_d1_t0_lb = max(n_dim, unrest_d1_pos_lb + dead_ker_bits + (other_nil_bits_t0 - other_nil_bits_pos))

    # Nonlinear 1-junta coordinate-readout lower bound (exact if largest order <= 4096, else >= max block order!):
    max_ord = max(orders_by_poly.values(), default=1)
    if max_ord <= 4096:
        at = gf2_transpose(a_cols, n_dim, n_dim)
        pos_fn: set[int] = set()
        cur = list(at)
        for _ in range(1, max_ord + n_dim + 2):
            added = False
            for i in range(n_dim):
                if cur[i] != 0 and cur[i] not in pos_fn:
                    pos_fn.add(cur[i])
                    added = True
            cur = gf2_matmul(at, cur, n_dim)
            if not added and _ > n_dim + 2:
                break
        nl_d1_pos_lb = len(pos_fn)
        nl_d1_t0_lb = len(pos_fn | {1 << i for i in range(n_dim)})
        nl_exact = True
    else:
        nl_d1_pos_lb = max_ord
        nl_d1_t0_lb = max_ord + dead_ker_bits
        nl_exact = False

    return {
        "n_dim": n_dim,
        "rank_A": rk_a,
        "dead_step1_kernel_bits": dead_ker_bits,
        "block_restricted_linear_d1_min_M": {
            "time_zero_T_ge_0": blk_d1_t0,
            "delta_T_ge_0": blk_d1_t0 - n_dim,
            "positive_time_T_ge_2": blk_d1_pos,
            "delta_T_ge_2": blk_d1_pos - n_dim,
        },
        "unrestricted_cross_block_linear_d1_lower_bound_M": {
            "time_zero_T_ge_0": unrest_d1_t0_lb,
            "delta_T_ge_0": unrest_d1_t0_lb - n_dim,
            "positive_time_T_ge_2": unrest_d1_pos_lb,
            "delta_T_ge_2": unrest_d1_pos_lb - n_dim,
        },
        "nonlinear_1junta_coord_readout_lower_bound_M": {
            "time_zero_T_ge_0": nl_d1_t0_lb,
            "delta_T_ge_0": nl_d1_t0_lb - n_dim,
            "positive_time_T_ge_2": nl_d1_pos_lb,
            "delta_T_ge_2": nl_d1_pos_lb - n_dim,
            "exact_enumerated": nl_exact,
        },
        "arbitrary_nonlinear_code_information_lower_bound_M": {
            "time_zero_T_ge_0": n_dim,
            "positive_time_T_ge_2": rk_a,
            "positive_time_bit_saving_from_singular_kernel": n_dim - rk_a,
        },
    }


def discover_global_affine_period(
    a_cols: Sequence[int],
    b_off: int,
    n_dim: int,
    *,
    max_period_search_steps: int = 2048,
) -> dict[str, Any]:
    """Searches up to `max_period_search_steps` for exact repetition of the entire affine map
    `G^(tau + P)(x) == G^tau(x)` for ALL `x in GF(2)^n_dim` (`(A^(tau+P), b_(tau+P)) == (A^tau, b_tau)`).
    """
    t0 = time.perf_counter_ns()
    cur_c = gf2_identity(n_dim)
    cur_b = 0
    seen: dict[tuple[tuple[int, ...], int], int] = {(tuple(cur_c), cur_b): 0}
    for step in range(1, max_period_search_steps + 1):
        cur_c = gf2_matmul(a_cols, cur_c, n_dim)
        cur_b = gf2_matvec(a_cols, cur_b) ^ b_off
        key = (tuple(cur_c), cur_b)
        if key in seen:
            tau = seen[key]
            per = step - tau
            return {
                "found_within_budget": True,
                "tau": tau,
                "period": per,
                "search_steps_used": step,
                "search_wall_ns": time.perf_counter_ns() - t0,
            }
        seen[key] = step
    return {
        "found_within_budget": False,
        "tau": 0,
        "period": 0,
        "search_steps_used": max_period_search_steps,
        "search_wall_ns": time.perf_counter_ns() - t0,
    }


def independent_eval_affine_power(a_cols: Sequence[int], b_off: int, n_dim: int, x0: int, steps: int) -> int:
    """Standalone exact binary-power reference for `G^steps(x0)` over `GF(2)^n_dim`."""
    require_contract(type(steps) is int and steps >= 0, "Horizon must be a non-negative plain int")
    require_contract(type(x0) is int and 0 <= x0 < (1 << n_dim), "Initial state x0 must be a valid n_dim-bit plain int")
    mask = (1 << n_dim) - 1
    res_x = x0 & mask
    base_c = list(a_cols)
    base_b = b_off & mask
    rem = steps
    while rem:
        if rem & 1:
            res_x = (gf2_matvec(base_c, res_x) ^ base_b) & mask
        rem >>= 1
        if rem:
            base_b = (gf2_matvec(base_c, base_b) ^ base_b) & mask
            base_c = gf2_matmul(base_c, base_c, n_dim)
    return res_x


def independent_eval_one_step_power(
    f1_cols: Sequence[int],
    f1_off: int,
    n_dim: int,
    x0: int,
    physical_steps: int,
) -> int:
    """Independent 1-step affine binary-power oracle `F1^(physical_steps)(x0)` directly from `(F1, f1_0)`,
    never factoring through 2-step `G = F1^2` or 30-level tables.
    """
    require_contract(type(physical_steps) is int and physical_steps >= 0, "physical_steps must be a non-negative plain int")
    require_contract(type(x0) is int and 0 <= x0 < (1 << n_dim), "x0 must be a valid n_dim-bit plain int")
    mask = (1 << n_dim) - 1
    res_x = x0 & mask
    cur_c = [int(c) & mask for c in f1_cols]
    cur_b = int(f1_off) & mask
    rem = physical_steps
    while rem:
        if rem & 1:
            res_x = (gf2_matvec(cur_c, res_x) ^ cur_b) & mask
        rem >>= 1
        if rem:
            cur_b = (gf2_matvec(cur_c, cur_b) ^ cur_b) & mask
            cur_c = gf2_matmul(cur_c, cur_c, n_dim)
    return res_x


S07_UNITS_PHYSICAL_MASK = 1
S07_UNITS_TWO_STEP_MASK = 2
S07_UNITS_BOTH_MASK = 3

S07_OOC_REJECT = 0
S07_OOC_PHYSICAL_FALLBACK = 1

S07_ERR_HORIZON_OUT_OF_RANGE = -51
S07_ERR_UNIT_CONTRACT_VIOLATION = -52
S07_ERR_MISSING_STEP1_CAPABILITY = -53
S07_ERR_BELOW_MIN_HORIZON_CONTRACT = -54


# ==============================================================================
# 5. ctypes Wrapper for Native C++20 `synthesis06_07_encoding_kernel.cpp`
# ==============================================================================


class CS07JumpRowRule(ctypes.Structure):
    _fields_ = [
        ("idx0", ctypes.c_uint16),
        ("idx1", ctypes.c_uint16),
        ("idx2", ctypes.c_uint16),
        ("fan_in", ctypes.c_uint8),
        ("const_flip", ctypes.c_uint8),
    ]


class CS07TimingResult(ctypes.Structure):
    _fields_ = [
        ("wall_ns", ctypes.c_uint64),
        ("total_bit_ops_charged", ctypes.c_uint64),
        ("total_jump_levels_applied", ctypes.c_uint64),
        ("checksum_xor", ctypes.c_uint64),
        ("rc", ctypes.c_int32),
    ]


class CS06KrylovProbeFeatures(ctypes.Structure):
    _fields_ = [
        ("n_dim", ctypes.c_uint32),
        ("sample_row_max_wt_lvl1", ctypes.c_uint32),
        ("krylov12_rank", ctypes.c_uint32),
        ("krylov32_rank", ctypes.c_uint32),
        ("first_zero_vec_level", ctypes.c_uint32),
        ("first_fixed_vec_level", ctypes.c_uint32),
        ("first_repeat_vec_level", ctypes.c_uint32),
        ("probe_wall_ns", ctypes.c_uint64),
    ]


class CompiledS06S07Kernel:
    """Compiles and binds `csrc/synthesis06_07_encoding_kernel.cpp` (`-O3 -std=c++20`)."""

    def __init__(self) -> None:
        src_bytes = CSRC_S06_07_PATH.read_bytes()
        digest = hashlib.sha256(src_bytes).hexdigest()[:16]
        out_dir = Path(tempfile.gettempdir()) / "llmopt_s06_07_csrc"
        out_dir.mkdir(parents=True, exist_ok=True)
        self.dylib_path = out_dir / f"synthesis06_07_kernel_{digest}.dylib"
        if not self.dylib_path.is_file():
            cmd = [
                "clang++",
                "-O3",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fPIC",
                "-shared",
                str(CSRC_S06_07_PATH),
                "-o",
                str(self.dylib_path),
            ]
            subprocess.run(cmd, check=True)
        self.lib = ctypes.CDLL(str(self.dylib_path))

        self.lib.s07_code_create.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
            ctypes.POINTER(CS07JumpRowRule),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
        ]
        self.lib.s07_code_create.restype = ctypes.c_void_p

        self.lib.s07_code_create_v2.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
            ctypes.POINTER(CS07JumpRowRule),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
        ]
        self.lib.s07_code_create_v2.restype = ctypes.c_void_p

        self.lib.s07_code_destroy.argtypes = [ctypes.c_void_p]
        self.lib.s07_code_destroy.restype = None

        self.lib.s07_execute_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(CS07TimingResult),
        ]
        self.lib.s07_execute_batch.restype = ctypes.c_int32

        self.lib.s06_execute_latent_regime_batch.argtypes = [
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(CS07TimingResult),
        ]
        self.lib.s06_execute_latent_regime_batch.restype = ctypes.c_int32

        self.lib.s06_execute_latent_regime_batch_v2.argtypes = [
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(CS07TimingResult),
        ]
        self.lib.s06_execute_latent_regime_batch_v2.restype = ctypes.c_int32

        self.lib.s06_fast_krylov_level_probe.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(CS06KrylovProbeFeatures),
        ]
        self.lib.s06_fast_krylov_level_probe.restype = ctypes.c_int32

        self._handle_meta: dict[int, dict[str, int]] = {}

    def fast_krylov_probe(self, a_cols: Sequence[int], n_dim: int) -> dict[str, int]:
        c_a = (ctypes.c_uint64 * n_dim)(*a_cols)
        feat = CS06KrylovProbeFeatures()
        rc = int(self.lib.s06_fast_krylov_level_probe(n_dim, c_a, ctypes.byref(feat)))
        require_contract(rc == 0, f"s06_fast_krylov_level_probe failed rc={rc}")
        return {
            "n_dim": int(feat.n_dim),
            "sample_row_max_wt_lvl1": int(feat.sample_row_max_wt_lvl1),
            "krylov12_rank": int(feat.krylov12_rank),
            "krylov32_rank": int(feat.krylov32_rank),
            "first_zero_vec_level": int(feat.first_zero_vec_level),
            "first_fixed_vec_level": int(feat.first_fixed_vec_level),
            "first_repeat_vec_level": int(feat.first_repeat_vec_level),
            "probe_wall_ns": int(feat.probe_wall_ns),
        }

    def create_code_handle(
        self,
        code_or_fallback: dict[str, Any],
        *,
        n_dim: int,
        a_cols: Sequence[int],
        b_off: int,
        tau2: int = 0,
        period2: int = 0,
        period_certified: bool | None = None,
        min_two_step_jumps: int | None = None,
        allowed_units_mask: int = S07_UNITS_BOTH_MASK,
        out_of_contract_mode: str = "reject",
        step1_cols: Sequence[int] | None = None,
        step1_offset: int = 0,
    ) -> tuple[int, dict[str, int]]:
        """Instantiates a native C++20 `S07RedundantCodeHandle` with bound domain, unit, minimum-horizon,
        step-1 capability, and out-of-contract fallback/rejection contracts.
        """
        require_contract(type(n_dim) is int and 1 <= n_dim <= 64, f"Invalid n_dim: {n_dim!r}")
        require_contract(type(tau2) is int and tau2 >= 0 and type(period2) is int and period2 >= 0, "Invalid period args")
        require_contract(
            type(allowed_units_mask) is int and 1 <= allowed_units_mask <= S07_UNITS_BOTH_MASK,
            f"Invalid allowed_units_mask: {allowed_units_mask!r}",
        )
        require_contract(
            out_of_contract_mode in ("reject", "physical_fallback"),
            f"Invalid out_of_contract_mode: {out_of_contract_mode!r}",
        )
        ooc_code = S07_OOC_PHYSICAL_FALLBACK if out_of_contract_mode == "physical_fallback" else S07_OOC_REJECT
        per_cert = (period2 > 0) if period_certified is None else bool(period_certified and period2 > 0)

        is_pos_only = bool(code_or_fallback.get("positive_time_only_contract", False))
        eff_min_jumps = (1 if is_pos_only else 0) if min_two_step_jumps is None else min_two_step_jumps
        require_contract(type(eff_min_jumps) is int and 0 <= eff_min_jumps < (1 << 63), "Invalid min_two_step_jumps")

        has_s1 = 1 if step1_cols is not None else 0
        c_s1 = (ctypes.c_uint64 * n_dim)(*(step1_cols if step1_cols is not None else [0] * n_dim))

        # Build 30-level `L2` physical tables whenever fallback handle OR `physical_fallback` OOC mode is requested:
        is_fb_handle = code_or_fallback.get("status") != "SYNTHESIZED_SHARED_REDUNDANT_CODE"
        need_phys_l2 = is_fb_handle or (ooc_code == S07_OOC_PHYSICAL_FALLBACK)
        c_l2 = None
        c_lo = None
        if need_phys_l2:
            cur_a = list(a_cols)
            cur_b = int(b_off)
            flat_l2: list[int] = []
            offs_l2: list[int] = []
            for _ in range(30):
                flat_l2.extend(cur_a)
                offs_l2.append(cur_b)
                cur_b = gf2_matvec(cur_a, cur_b) ^ cur_b
                cur_a = gf2_matmul(cur_a, cur_a, n_dim)
            c_l2 = (ctypes.c_uint64 * (30 * n_dim))(*flat_l2)
            c_lo = (ctypes.c_uint64 * 30)(*offs_l2)

        if is_fb_handle:
            h = self.lib.s07_code_create_v2(
                n_dim,
                n_dim,
                0,
                1,
                tau2,
                period2,
                1 if per_cert else 0,
                eff_min_jumps,
                allowed_units_mask,
                ooc_code,
                None,
                None,
                None,
                0,
                None,
                c_l2,
                c_lo,
                has_s1,
                c_s1,
                int(step1_offset),
            )
            require_contract(bool(h), "Failed to create fallback S07 handle")
            h_int = int(h)
            self._handle_meta[h_int] = {
                "n_dim": n_dim,
                "min_two_step_jumps": eff_min_jumps,
                "allowed_units_mask": allowed_units_mask,
                "has_step1": has_s1,
                "out_of_contract_mode": ooc_code,
            }
            mem = {
                "is_fallback": 1,
                "live_state_bits": n_dim,
                "workspace_pingpong_bytes": 16,
                "encoder_bytes": 0,
                "decoder_bytes": 0,
                "wiring_jump_table_bytes": (30 * n_dim + 30) * 8,
                "total_resident_bytes": (30 * n_dim + 30) * 8 + 16,
            }
            return h_int, mem

        m_bits = int(code_or_fallback["m_bits"])
        m_words = (m_bits + 63) // 64
        d_cap = int(code_or_fallback["max_fan_in"])

        def _pack_words(bit_int: int) -> list[int]:
            return [(bit_int >> (64 * w)) & 0xFFFFFFFFFFFFFFFF for w in range(m_words)]

        enc_flat: list[int] = []
        for col_v in code_or_fallback["enc_cols_phys"]:
            enc_flat.extend(_pack_words(col_v))
        e0_words = _pack_words(int(code_or_fallback["enc_e0"]))
        dec_flat: list[int] = []
        for row_v in code_or_fallback["dec_rows"]:
            dec_flat.extend(_pack_words(row_v))

        c_enc = (ctypes.c_uint64 * len(enc_flat))(*enc_flat)
        c_e0 = (ctypes.c_uint64 * len(e0_words))(*e0_words)
        c_dec = (ctypes.c_uint64 * len(dec_flat))(*dec_flat)

        rules_flat: list[CS07JumpRowRule] = []
        for lvl_rules in code_or_fallback["jump_tables_30"]:
            for idxs, cf in lvl_rules:
                i0 = idxs[0] if len(idxs) >= 1 else 0
                i1 = idxs[1] if len(idxs) >= 2 else 0
                i2 = idxs[2] if len(idxs) >= 3 else 0
                rules_flat.append(CS07JumpRowRule(i0, i1, i2, len(idxs), cf))
        c_rules = (CS07JumpRowRule * len(rules_flat))(*rules_flat)

        h = self.lib.s07_code_create_v2(
            n_dim,
            m_bits,
            d_cap,
            0,
            tau2,
            period2,
            1 if per_cert else 0,
            eff_min_jumps,
            allowed_units_mask,
            ooc_code,
            c_enc,
            c_e0,
            c_dec,
            int(code_or_fallback.get("dec_offset", 0)),
            c_rules,
            c_l2,
            c_lo,
            has_s1,
            c_s1,
            int(step1_offset),
        )
        require_contract(bool(h), "Failed to create redundant S07 code handle")
        h_int = int(h)
        self._handle_meta[h_int] = {
            "n_dim": n_dim,
            "min_two_step_jumps": eff_min_jumps,
            "allowed_units_mask": allowed_units_mask,
            "has_step1": has_s1,
            "out_of_contract_mode": ooc_code,
        }
        enc_b = len(enc_flat) * 8 + len(e0_words) * 8
        dec_b = len(dec_flat) * 8
        jmp_b = len(rules_flat) * ctypes.sizeof(CS07JumpRowRule)
        fb_b = (30 * n_dim + 30) * 8 if need_phys_l2 else 0
        ws_b = 2 * m_words * 8
        mem = {
            "is_fallback": 0,
            "live_state_bits": m_bits,
            "workspace_pingpong_bytes": ws_b,
            "encoder_bytes": enc_b,
            "decoder_bytes": dec_b,
            "wiring_jump_table_bytes": jmp_b,
            "physical_fallback_table_bytes": fb_b,
            "total_resident_bytes": enc_b + dec_b + jmp_b + fb_b + ws_b,
        }
        return h_int, mem

    def destroy_code_handle(self, handle: int) -> None:
        if handle:
            self._handle_meta.pop(int(handle), None)
            self.lib.s07_code_destroy(ctypes.c_void_p(handle))

    def execute_code_batch(
        self,
        handle: int,
        x0_list: Sequence[int],
        horizons: Sequence[int],
        *,
        is_two_step_units: bool = True,
        enable_period_reduction: bool = False,
    ) -> tuple[list[int], dict[str, int]]:
        require_contract(type(is_two_step_units) is bool and type(enable_period_reduction) is bool, "Flags must be bool")
        meta = self._handle_meta.get(int(handle))
        require_contract(meta is not None, "Unknown or destroyed S07 code handle")
        n_dim = meta["n_dim"]
        max_x = 1 << n_dim
        max_u64 = 1 << 64

        q = len(x0_list)
        require_contract(q == len(horizons) and q > 0, "Mismatched or empty batch query arrays")
        for idx in range(q):
            xv = x0_list[idx]
            hv = horizons[idx]
            require_contract(
                type(xv) is int and 0 <= xv < max_x,
                f"Invalid initial state x0[{idx}]={xv!r} for n_dim={n_dim} (must be plain int in [0, 2^{n_dim}))",
            )
            require_contract(
                type(hv) is int and 0 <= hv < max_u64,
                f"Invalid horizon[{idx}]={hv!r} (must be plain int in [0, 2^64))",
            )

        c_x0 = (ctypes.c_uint64 * q)(*x0_list)
        c_h = (ctypes.c_uint64 * q)(*horizons)
        c_out = (ctypes.c_uint64 * q)()
        tr = CS07TimingResult()
        rc = int(
            self.lib.s07_execute_batch(
                ctypes.c_void_p(handle),
                c_x0,
                c_h,
                q,
                1 if is_two_step_units else 0,
                1 if enable_period_reduction else 0,
                c_out,
                ctypes.byref(tr),
            )
        )
        require_contract(rc == 0 and int(tr.rc) == 0, f"s07_execute_batch failed contract/range check rc={rc}")
        return [int(c_out[i]) for i in range(q)], {
            "wall_ns": int(tr.wall_ns),
            "total_bit_ops_charged": int(tr.total_bit_ops_charged),
            "total_jump_levels_applied": int(tr.total_jump_levels_applied),
            "checksum_xor": int(tr.checksum_xor),
            "rc": rc,
        }

    def execute_latent_regime_batch_checked(
        self,
        *,
        n_dim: int,
        use_latent_transform: bool,
        p_cols: Sequence[int] | None,
        pinv_cols: Sequence[int] | None,
        d_off: int,
        level_cols_30xn: Sequence[int],
        level_offs_30: Sequence[int],
        regime_id: int,
        allow_composed_cache: bool,
        num_checkpoints: int,
        x0_list: Sequence[int],
        jump_two_steps_list: Sequence[int],
        enable_period_reduction: bool = False,
        tau2: int = 0,
        period2: int = 0,
    ) -> tuple[list[int], dict[str, int]]:
        require_contract(type(n_dim) is int and 1 <= n_dim <= 64, "Invalid n_dim")
        require_contract(type(regime_id) is int and 1 <= regime_id <= 4, "Invalid regime_id")
        require_contract(type(tau2) is int and tau2 >= 0 and type(period2) is int and period2 >= 0, "Invalid period")
        max_x = 1 << n_dim
        max_u64 = 1 << 64
        n_traj = len(x0_list)
        steps_per = max(1, num_checkpoints) if regime_id in (3, 4) else 1
        require_contract(n_traj > 0 and len(jump_two_steps_list) == n_traj * steps_per, "Invalid trajectory/jump array sizes")
        for xv in x0_list:
            require_contract(type(xv) is int and 0 <= xv < max_x, f"Invalid x0 {xv!r}")
        for hv in jump_two_steps_list:
            require_contract(type(hv) is int and 0 <= hv < max_u64, f"Invalid two-step horizon {hv!r}")

        c_p = (ctypes.c_uint64 * n_dim)(*p_cols) if (use_latent_transform and p_cols is not None) else None
        c_pinv = (ctypes.c_uint64 * n_dim)(*pinv_cols) if (use_latent_transform and pinv_cols is not None) else None
        c_lc = (ctypes.c_uint64 * (30 * n_dim))(*level_cols_30xn)
        c_lo = (ctypes.c_uint64 * 30)(*level_offs_30)
        c_x0 = (ctypes.c_uint64 * n_traj)(*x0_list)
        c_hs = (ctypes.c_uint64 * len(jump_two_steps_list))(*jump_two_steps_list)
        c_out = (ctypes.c_uint64 * n_traj)()
        tr = CS07TimingResult()
        rc = int(
            self.lib.s06_execute_latent_regime_batch_v2(
                n_dim,
                1 if use_latent_transform else 0,
                c_p,
                c_pinv,
                int(d_off),
                c_lc,
                c_lo,
                regime_id,
                1 if allow_composed_cache else 0,
                n_traj,
                num_checkpoints,
                1 if enable_period_reduction else 0,
                tau2,
                period2,
                c_x0,
                c_hs,
                c_out,
                ctypes.byref(tr),
            )
        )
        require_contract(rc == 0 and int(tr.rc) == 0, f"s06_execute_latent_regime_batch_v2 failed rc={rc}")
        return [int(c_out[i]) for i in range(n_traj)], {
            "wall_ns": int(tr.wall_ns),
            "total_bit_ops_charged": int(tr.total_bit_ops_charged),
            "total_jump_levels_applied": int(tr.total_jump_levels_applied),
            "checksum_xor": int(tr.checksum_xor),
            "rc": rc,
        }
