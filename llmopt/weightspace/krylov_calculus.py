"""Structured operator calculus, Krylov subspace representations, exact Gaussian-rational
Q[i] verification of coupled-block nilpotent operators, and Lean 4 formal certificates.

Implements `STRUCTURED-OPERATOR-COST-0` and `KRYLOV-REPRESENTATION-0` (100% `scipy`-free):
  1. Exact Gaussian-rational Q[i] arithmetic (`GaussianRational`) and exact finite-block
     verification of Claude's coupled-block nilpotent construction (`hexagon:2612.00240v1`,
     Lemma 3.2) and Lesniewski's Krylov formulation (`arXiv:2612.05491v1`).
  2. Pure-NumPy CSR sparse complex operator (`SparseComplexCSR`), reproducing the exact
     `n = 2304` (`d = 3, D = 768, nnz = 6,160`) block without `scipy.sparse`, plus pure-NumPy
     orthonormal 2D DCT-II / IDCT-II and rank-revealing column-pivoted Householder QR.
  3. Seven structured evaluation strategies (`explicit_matrix_powers`, `sequential_matvec`,
     `matrix_free_rule`, `horner_nested`, `chebyshev_clenshaw_recurrence`,
     `closed_form_or_fft_spectral`, `arnoldi_reorthogonalized`) across shifts, nilpotent blocks,
     diagonals, 2x2 plane rotations, circulants, and 3-term recurrences.
  4. Self-decoding IEEE CRC-32 `WKRY` container (`encode_krylov_representation_container` /
     `decode_krylov_representation_container`) pricing complete `(operator T, state x, coeffs c)`
     serialized byte budgets.
  5. Lean 4 (`v4.33.0-rc2`, `0` `sorry`, `0` `native_decide`) formal theorem emitter for exact
     6x6 rational coupled-block nilpotency/splitting/invariant-subspaces, impossibility of real
     Lemma 3.1 multipliers for `d >= 3`, unitary plane-rotation power homomorphism
     `R(theta)^n = R(n*theta)`, Chebyshev operator calculus (`k = 2, 3, 4`), and eigenvector
     1D Krylov rank trapping.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import struct
from typing import Any
import zlib

import numpy as np


# ============================================================================
# 1. Exact Gaussian-Rational Q[i] Arithmetic & Finite Claude-Block Verifier
# ============================================================================


@dataclass(frozen=True)
class GaussianRational:
    """Exact element `re + im * i` in Q[i] (`0` floating-point error)."""

    re: Fraction = Fraction(0)
    im: Fraction = Fraction(0)

    @staticmethod
    def zero() -> GaussianRational:
        return GaussianRational(Fraction(0), Fraction(0))

    @staticmethod
    def one() -> GaussianRational:
        return GaussianRational(Fraction(1), Fraction(0))

    @staticmethod
    def from_val(v: GaussianRational | Fraction | int | tuple[int | Fraction, int | Fraction]) -> GaussianRational:
        if isinstance(v, GaussianRational):
            return v
        if isinstance(v, (int, Fraction)):
            return GaussianRational(Fraction(v), Fraction(0))
        return GaussianRational(Fraction(v[0]), Fraction(v[1]))

    def is_zero(self) -> bool:
        return self.re == 0 and self.im == 0

    def conj(self) -> GaussianRational:
        return GaussianRational(self.re, -self.im)

    def norm_sq(self) -> Fraction:
        return self.re * self.re + self.im * self.im

    def __add__(self, other: GaussianRational) -> GaussianRational:
        return GaussianRational(self.re + other.re, self.im + other.im)

    def __sub__(self, other: GaussianRational) -> GaussianRational:
        return GaussianRational(self.re - other.re, self.im - other.im)

    def __neg__(self) -> GaussianRational:
        return GaussianRational(-self.re, -self.im)

    def __mul__(self, other: GaussianRational) -> GaussianRational:
        return GaussianRational(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )

    def __truediv__(self, other: GaussianRational) -> GaussianRational:
        ns = other.norm_sq()
        if ns == 0:
            raise ZeroDivisionError("GaussianRational division by zero")
        num = self * other.conj()
        return GaussianRational(num.re / ns, num.im / ns)


QIMatrix = list[list[GaussianRational]]


def _qi_zeros(rows: int, cols: int) -> QIMatrix:
    z = GaussianRational.zero()
    return [[z for _ in range(cols)] for _ in range(rows)]


def _qi_eye(n: int) -> QIMatrix:
    out = _qi_zeros(n, n)
    one = GaussianRational.one()
    for i in range(n):
        out[i][i] = one
    return out


def _qi_add(a: QIMatrix, b: QIMatrix) -> QIMatrix:
    return [[a[r][c] + b[r][c] for c in range(len(a[0]))] for r in range(len(a))]


def _qi_sub(a: QIMatrix, b: QIMatrix) -> QIMatrix:
    return [[a[r][c] - b[r][c] for c in range(len(a[0]))] for r in range(len(a))]


def _qi_scale(s: GaussianRational, a: QIMatrix) -> QIMatrix:
    return [[s * a[r][c] for c in range(len(a[0]))] for r in range(len(a))]


def _qi_matmul(a: QIMatrix, b: QIMatrix) -> QIMatrix:
    m = len(a)
    k_dim = len(a[0])
    n = len(b[0])
    out = _qi_zeros(m, n)
    for i in range(m):
        for p in range(k_dim):
            aip = a[i][p]
            if aip.is_zero():
                continue
            for j in range(n):
                bj = b[p][j]
                if not bj.is_zero():
                    out[i][j] = out[i][j] + aip * bj
    return out


def _qi_matvec(a: QIMatrix, x: list[GaussianRational]) -> list[GaussianRational]:
    out = [GaussianRational.zero() for _ in range(len(a))]
    for i, row in enumerate(a):
        acc = GaussianRational.zero()
        for j, v in enumerate(row):
            if not v.is_zero() and not x[j].is_zero():
                acc = acc + v * x[j]
        out[i] = acc
    return out


def _qi_is_zero_mat(a: QIMatrix) -> bool:
    return all(v.is_zero() for row in a for v in row)


def _qi_rref_rows(rows_in: QIMatrix) -> tuple[QIMatrix, int]:
    """Exact Gauss-Jordan row-reduced echelon form over Q[i] (`0` rounding error)."""
    if not rows_in or not rows_in[0]:
        return [], 0
    mat = [[v for v in r] for r in rows_in]
    m = len(mat)
    n = len(mat[0])
    piv_row = 0
    for col in range(n):
        if piv_row >= m:
            break
        sel = None
        for r in range(piv_row, m):
            if not mat[r][col].is_zero():
                sel = r
                break
        if sel is None:
            continue
        mat[piv_row], mat[sel] = mat[sel], mat[piv_row]
        inv_p = GaussianRational.one() / mat[piv_row][col]
        mat[piv_row] = [v * inv_p for v in mat[piv_row]]
        for r in range(m):
            if r != piv_row and not mat[r][col].is_zero():
                fac = mat[r][col]
                mat[r] = [mat[r][c] - fac * mat[piv_row][c] for c in range(n)]
        piv_row += 1
    return mat, piv_row


def verify_exact_claude_block_identities_qi(
    d: int = 2,
    d_copies: int = 3,
    u_multipliers: list[GaussianRational] | None = None,
    s_shift: Fraction = Fraction(1, 4),
    tau: Fraction = Fraction(1, 2),
    eps: Fraction = Fraction(1, 16),
) -> dict[str, Any]:
    """Construct Lemma 3.2 coupled nilpotent block `S` over exact Gaussian rationals Q[i]
    and verify all algebraic, invariant-subspace, and slot-triangular properties with `0` error.
    Note: For `d >= 3`, Lemma 3.1 requires `sum u_j = 0` AND `sum u_j^2 = 0`, which is impossible
    over R when `u_0 = -1, u_{D-1} = 1` (`sum u_j^2 >= 2`), necessitating complex `Q[i]` multipliers!"""
    if u_multipliers is None:
        if d == 2 and d_copies == 3:
            u_multipliers = [
                GaussianRational(Fraction(-1), Fraction(0)),
                GaussianRational(Fraction(0), Fraction(0)),
                GaussianRational(Fraction(1), Fraction(0)),
            ]
        elif d == 3 and d_copies == 4:
            u_multipliers = [
                GaussianRational(Fraction(-1), Fraction(0)),
                GaussianRational(Fraction(0), Fraction(1)),
                GaussianRational(Fraction(0), Fraction(-1)),
                GaussianRational(Fraction(1), Fraction(0)),
            ]
        elif d == 3 and d_copies == 10:
            u_multipliers = (
                [GaussianRational(Fraction(-1), Fraction(0))]
                + [GaussianRational(Fraction(0), Fraction(1, 2)), GaussianRational(Fraction(0), Fraction(-1, 2))] * 4
                + [GaussianRational(Fraction(1), Fraction(0))]
            )
        else:
            raise ValueError("Provide explicit u_multipliers satisfying prod(1 - u_j z) == 1 mod z^d")
    assert len(u_multipliers) == d_copies

    # Verify Lemma 3.1 polynomial congruence `prod_{j=0}^{D-1} (1 - u_j z) == 1 (mod z^d)` over Q[i]:
    poly = [GaussianRational.one()]
    for uj in u_multipliers:
        nxt = [GaussianRational.zero() for _ in range(len(poly) + 1)]
        for idx, coeff in enumerate(poly):
            nxt[idx] = nxt[idx] + coeff
            nxt[idx + 1] = nxt[idx + 1] - uj * coeff
        poly = nxt[:d]
    lemma31_mod_zd_holds = poly[0] == GaussianRational.one() and all(c.is_zero() for c in poly[1:d])

    n = d * d_copies
    s_qi = GaussianRational.from_val(s_shift)
    tau_qi = GaussianRational.from_val(tau)
    eps_qi = GaussianRational.from_val(eps)

    # X = I_D kron t (where t_{a+1, a} = s_shift)
    x_mat = _qi_zeros(n, n)
    for j in range(d_copies):
        for i in range(d - 1):
            x_mat[d * j + i + 1][d * j + i] = s_qi

    # Y = diag(u) kron t + tau * (J_D kron I_d)
    y_mat = _qi_zeros(n, n)
    for j in range(d_copies):
        uj = u_multipliers[j]
        for i in range(d - 1):
            y_mat[d * j + i + 1][d * j + i] = uj * s_qi
    for j in range(d_copies - 1):
        for i in range(d):
            y_mat[d * (j + 1) + i][d * j + i] = tau_qi

    # Verify [X, Y] == 0 and Y^D == 0:
    comm_xy = _qi_sub(_qi_matmul(x_mat, y_mat), _qi_matmul(y_mat, x_mat))
    xy_commute = _qi_is_zero_mat(comm_xy)
    y_pow = _qi_eye(n)
    for _ in range(d_copies):
        y_pow = _qi_matmul(y_pow, y_mat)
    y_to_d_copies_is_zero = _qi_is_zero_mat(y_pow)

    # Basis columns g_{i + d*j} = (X/s)^i (Y/tau)^j e_0:
    g_mat = _qi_zeros(n, n)
    v = [GaussianRational.zero() for _ in range(n)]
    v[0] = GaussianRational.one()
    inv_s = GaussianRational.one() / s_qi
    inv_tau = GaussianRational.one() / tau_qi
    for j in range(d_copies):
        w = list(v)
        for i in range(d):
            col = d * j + i
            for r in range(n):
                g_mat[r][col] = w[r]
            w = [c * inv_s for c in _qi_matvec(x_mat, w)]
        v = [c * inv_tau for c in _qi_matvec(y_mat, v)]

    # Verify G is unit upper-triangular and K = G - I satisfies K^d == 0:
    unit_upper_triangular = all(
        (g_mat[r][c] == GaussianRational.one() if r == c else (g_mat[r][c].is_zero() if r > c else True))
        for r in range(n)
        for c in range(n)
    )
    eye_n = _qi_eye(n)
    k_mat = _qi_sub(g_mat, eye_n)
    g_inv = _qi_eye(n)
    k_pow = _qi_eye(n)
    for step_k in range(1, d):
        k_pow = _qi_matmul(k_pow, k_mat)
        if step_k % 2 == 1:
            g_inv = _qi_sub(g_inv, k_pow)
        else:
            g_inv = _qi_add(g_inv, k_pow)
    k_to_d = _qi_matmul(k_pow, k_mat)
    k_nilpotent_order_d = _qi_is_zero_mat(k_to_d)
    g_ginv_identity = _qi_is_zero_mat(_qi_sub(_qi_matmul(g_mat, g_inv), eye_n))

    # Build J_R and R = G J_R G^{-1}, S = X + eps * R:
    jr_mat = _qi_zeros(n, n)
    jump_scale = tau_qi / (GaussianRational.from_val(s_shift ** (d - 1)))
    for j in range(d_copies - 1):
        jr_mat[d * (j + 1)][d * j + (d - 1)] = jump_scale
    r_mat = _qi_matmul(_qi_matmul(g_mat, jr_mat), g_inv)
    s_mat = _qi_add(x_mat, _qi_scale(eps_qi, r_mat))

    # Check S^d == eps * Y, S^n == 0, S^{n-1} e_0 != 0, and kernel dimensions dim ker(S^k) == k:
    s_powers: list[QIMatrix] = [eye_n]
    cur = eye_n
    for _ in range(1, n + 1):
        cur = _qi_matmul(cur, s_mat)
        s_powers.append(cur)

    sd_equals_eps_y = _qi_is_zero_mat(_qi_sub(s_powers[d], _qi_scale(eps_qi, y_mat)))
    sn_is_zero = _qi_is_zero_mat(s_powers[n])
    e0 = [GaussianRational.one() if idx == 0 else GaussianRational.zero() for idx in range(n)]
    sn_minus_1_e0 = _qi_matvec(s_powers[n - 1], e0)
    sn_minus_1_nonzero = any(not c.is_zero() for c in sn_minus_1_e0)

    kernel_dims: list[int] = []
    for k_idx in range(1, n):
        _, rk = _qi_rref_rows(s_powers[k_idx])
        kernel_dims.append(n - rk)

    # Verify slot-triangular canonical Krylov subspace identity for EVERY m in 0..n-1:
    # span_{Q[i]}{e_0, S e_0, ..., S^m e_0} == span_{Q[i]}{e_0, e_1, ..., e_m}
    krylov_vectors: list[list[GaussianRational]] = []
    cur_v = e0
    slot_subspace_exact_match = True
    for m_deg in range(n):
        krylov_vectors.append(cur_v)
        rref_k, rk_k = _qi_rref_rows(krylov_vectors)
        # RREF of span{e_0, ..., e_m} is `[I_{m+1} | 0]`:
        expected_rref = [
            [GaussianRational.one() if r_i == c_i else GaussianRational.zero() for c_i in range(n)]
            for r_i in range(m_deg + 1)
        ]
        if rk_k != m_deg + 1 or rref_k != expected_rref:
            slot_subspace_exact_match = False
        cur_v = _qi_matvec(s_mat, cur_v)

    # Explicit proper nontrivial invariant subspace witness: last column of G is in ker(S)
    v_last_g = [g_mat[r][n - 1] for r in range(n)]
    s_v_last_g = _qi_matvec(s_mat, v_last_g)
    nontrivial_eigenvector_in_ker_s = any(not c.is_zero() for c in v_last_g) and all(c.is_zero() for c in s_v_last_g)

    return {
        "d": d,
        "D": d_copies,
        "n": n,
        "lemma31_mod_zd_holds": lemma31_mod_zd_holds,
        "xy_commute_exact": xy_commute,
        "y_nilpotent_D_exact": y_to_d_copies_is_zero,
        "g_unit_upper_triangular_exact": unit_upper_triangular,
        "k_nilpotent_d_exact": k_nilpotent_order_d,
        "g_ginv_identity_exact": g_ginv_identity,
        "s_to_d_equals_eps_y_exact": sd_equals_eps_y,
        "s_to_n_zero_cayley_hamilton_exact": sn_is_zero,
        "s_to_n_minus_1_e0_nonzero_minimal_poly_deg_n": sn_minus_1_nonzero,
        "proper_invariant_subspace_kernel_dims_1_to_n_minus_1": kernel_dims,
        "expected_kernel_dims_1_to_n_minus_1": list(range(1, n)),
        "slot_triangular_canonical_subspace_equals_coordinate_prefix_all_m": slot_subspace_exact_match,
        "nontrivial_1d_invariant_eigenvector_in_ker_s": nontrivial_eigenvector_in_ker_s,
        "s_matrix_rational_entries": (
            [[str(v.re) if v.im == 0 else f"({v.re})+({v.im})i" for v in row] for row in s_mat] if n <= 12 else None
        ),
        "_raw_qi": {"S": s_mat, "Y": y_mat, "G": g_mat, "K": k_mat} if n <= 12 else None,
    }


# ============================================================================
# 2. Pure-NumPy Sparse CSR Complex Matrix, Orthonormal 2D DCT-II, & Pivoted QR
# ============================================================================


@dataclass
class SparseComplexCSR:
    """100% `scipy`-free Compressed Sparse Row complex matrix with vectorized SpMV."""

    shape: tuple[int, int]
    row_ptr: np.ndarray  # int32[nrows + 1]
    col_ind: np.ndarray  # int32[nnz]
    data: np.ndarray  # complex128[nnz]
    row_ind: np.ndarray  # int32[nnz] cached for O(nnz) vectorized np.add.at / bincount SpMV

    @property
    def nnz(self) -> int:
        return int(self.data.shape[0])

    @staticmethod
    def from_coo(
        rows: np.ndarray,
        cols: np.ndarray,
        vals: np.ndarray,
        shape: tuple[int, int],
        tol: float = 0.0,
    ) -> SparseComplexCSR:
        nrows, ncols = shape
        r_arr = np.asarray(rows, dtype=np.int64)
        c_arr = np.asarray(cols, dtype=np.int64)
        v_arr = np.asarray(vals, dtype=np.complex128)
        if r_arr.size == 0:
            return SparseComplexCSR(
                shape=shape,
                row_ptr=np.zeros(nrows + 1, dtype=np.int32),
                col_ind=np.zeros(0, dtype=np.int32),
                data=np.zeros(0, dtype=np.complex128),
                row_ind=np.zeros(0, dtype=np.int32),
            )
        keys = r_arr * ncols + c_arr
        order = np.argsort(keys, kind="mergesort")
        keys_s = keys[order]
        vals_s = v_arr[order]
        uniq_mask = np.empty(keys_s.shape[0], dtype=bool)
        uniq_mask[0] = True
        uniq_mask[1:] = keys_s[1:] != keys_s[:-1]
        grp_starts = np.flatnonzero(uniq_mask)
        summed_vals = np.add.reduceat(vals_s, grp_starts)
        uniq_keys = keys_s[grp_starts]

        keep = np.abs(summed_vals) > tol
        uniq_keys = uniq_keys[keep]
        summed_vals = summed_vals[keep]
        u_rows = (uniq_keys // ncols).astype(np.int32)
        u_cols = (uniq_keys % ncols).astype(np.int32)
        counts = np.bincount(u_rows, minlength=nrows)
        row_ptr = np.zeros(nrows + 1, dtype=np.int32)
        row_ptr[1:] = np.cumsum(counts, dtype=np.int32)
        return SparseComplexCSR(shape=shape, row_ptr=row_ptr, col_ind=u_cols, data=summed_vals, row_ind=u_rows)

    def matvec(self, x: np.ndarray) -> np.ndarray:
        xv = np.asarray(x, dtype=np.complex128)
        prod = self.data * xv[self.col_ind]
        re = np.bincount(self.row_ind, weights=prod.real, minlength=self.shape[0])
        im = np.bincount(self.row_ind, weights=prod.imag, minlength=self.shape[0])
        return re + 1j * im

    def matmul_sparse(self, other: SparseComplexCSR, tol: float = 0.0) -> SparseComplexCSR:
        """Exact sparse-sparse CSR product without `scipy.sparse`."""
        assert self.shape[1] == other.shape[0]
        rows_out: list[int] = []
        cols_out: list[int] = []
        vals_out: list[complex] = []
        o_ptr = other.row_ptr
        o_col = other.col_ind
        o_dat = other.data
        for r in range(self.shape[0]):
            s_a, e_a = int(self.row_ptr[r]), int(self.row_ptr[r + 1])
            if s_a == e_a:
                continue
            acc: dict[int, complex] = {}
            for idx_a in range(s_a, e_a):
                k = int(self.col_ind[idx_a])
                va = complex(self.data[idx_a])
                s_b, e_b = int(o_ptr[k]), int(o_ptr[k + 1])
                for idx_b in range(s_b, e_b):
                    c = int(o_col[idx_b])
                    acc[c] = acc.get(c, 0j) + va * complex(o_dat[idx_b])
            for c, val in acc.items():
                if abs(val) > tol:
                    rows_out.append(r)
                    cols_out.append(c)
                    vals_out.append(val)
        return SparseComplexCSR.from_coo(
            np.array(rows_out, dtype=np.int64),
            np.array(cols_out, dtype=np.int64),
            np.array(vals_out, dtype=np.complex128),
            shape=(self.shape[0], other.shape[1]),
            tol=tol,
        )

    def add_scaled(self, other: SparseComplexCSR, alpha: complex = 1.0, tol: float = 0.0) -> SparseComplexCSR:
        rows = np.concatenate([self.row_ind, other.row_ind])
        cols = np.concatenate([self.col_ind, other.col_ind])
        vals = np.concatenate([self.data, alpha * other.data])
        return SparseComplexCSR.from_coo(rows, cols, vals, shape=self.shape, tol=tol)

    def frobenius_norm(self) -> float:
        return float(np.linalg.norm(self.data))

    def norm_1(self) -> float:
        if self.nnz == 0:
            return 0.0
        col_sums = np.bincount(self.col_ind, weights=np.abs(self.data), minlength=self.shape[1])
        return float(np.max(col_sums))

    def norm_inf(self) -> float:
        if self.nnz == 0:
            return 0.0
        row_sums = np.bincount(self.row_ind, weights=np.abs(self.data), minlength=self.shape[0])
        return float(np.max(row_sums))


def build_claude_block_sparse_np(
    d_copies: int,
    d: int = 3,
    s: float = 0.25,
    tau: float = 0.5,
    eps: float | None = None,
) -> tuple[SparseComplexCSR, dict[str, Any]]:
    """Pure-NumPy reproduction of Lesniewski's `block_sparse(D, s=0.25, tau=0.5)` (`anc/claude_48x48.py`).
    For `D = 768` (`n = 2304`), uses `u = [-1] + [0.5j, -0.5j]*4 + [0]*(D-10) + [1]` and `eps = 0.0232276`,
    reproducing `nnz = 6,160` and `||S^3 - eps*Y||_F / ||eps*Y||_F < 1e-14` without `scipy`."""
    assert d == 3 and d_copies >= 10, "Standard d=3 Lemma 3.1/3.2 multiplier vector requires D >= 10"
    n = d * d_copies
    u = np.array([-1.0 + 0j] + [0.5j, -0.5j] * 4 + [0.0 + 0j] * (d_copies - 10) + [1.0 + 0j], dtype=np.complex128)

    # X = I_D kron t (subdiagonal s inside each 3x3 block):
    x_rows: list[int] = []
    x_cols: list[int] = []
    x_vals: list[complex] = []
    for j in range(d_copies):
        for i in range(d - 1):
            x_rows.append(d * j + i + 1)
            x_cols.append(d * j + i)
            x_vals.append(complex(s))
    x_csr = SparseComplexCSR.from_coo(np.array(x_rows), np.array(x_cols), np.array(x_vals), (n, n))

    # Y = diag(u) kron t + tau * (J_D kron I_d):
    y_rows: list[int] = []
    y_cols: list[int] = []
    y_vals: list[complex] = []
    for j in range(d_copies):
        if u[j] != 0:
            for i in range(d - 1):
                y_rows.append(d * j + i + 1)
                y_cols.append(d * j + i)
                y_vals.append(complex(u[j] * s))
    for j in range(d_copies - 1):
        for i in range(d):
            y_rows.append(d * (j + 1) + i)
            y_cols.append(d * j + i)
            y_vals.append(complex(tau))
    y_csr = SparseComplexCSR.from_coo(np.array(y_rows), np.array(y_cols), np.array(y_vals), (n, n))

    # Build sparse G directly by sparse dictionary propagation (O(D) instead of O(D^2) dense scans!):
    g_rows: list[int] = []
    g_cols: list[int] = []
    g_vals: list[complex] = []
    v_sparse: dict[int, complex] = {0: 1.0 + 0j}
    for j in range(d_copies):
        w_sparse = dict(v_sparse)
        for i in range(d):
            col = d * j + i
            for r_idx, val in w_sparse.items():
                if val != 0:
                    g_rows.append(r_idx)
                    g_cols.append(col)
                    g_vals.append(val)
            # Apply X / s (shifts intra-slot index `a -> a + 1` if `a < d - 1`):
            nxt_w: dict[int, complex] = {}
            for r_idx, val in w_sparse.items():
                if (r_idx % d) < d - 1:
                    nxt_w[r_idx + 1] = nxt_w.get(r_idx + 1, 0j) + val
            w_sparse = nxt_w
        # Apply Y / tau:
        nxt_v: dict[int, complex] = {}
        for r_idx, val in v_sparse.items():
            slot_j = r_idx // d
            intra_i = r_idx % d
            if intra_i < d - 1 and u[slot_j] != 0:
                c_intra = val * (u[slot_j] * s / tau)
                nxt_v[r_idx + 1] = nxt_v.get(r_idx + 1, 0j) + c_intra
            if slot_j < d_copies - 1:
                nxt_v[r_idx + d] = nxt_v.get(r_idx + d, 0j) + val
        v_sparse = nxt_v

    g_csr = SparseComplexCSR.from_coo(np.array(g_rows), np.array(g_cols), np.array(g_vals), (n, n))
    eye_csr = SparseComplexCSR.from_coo(np.arange(n), np.arange(n), np.ones(n, dtype=np.complex128), (n, n))
    k_csr = g_csr.add_scaled(eye_csr, alpha=-1.0, tol=1e-15)
    k2_csr = k_csr.matmul_sparse(k_csr, tol=1e-15)
    k3_csr = k2_csr.matmul_sparse(k_csr, tol=1e-15)
    ginv_csr = eye_csr.add_scaled(k_csr, alpha=-1.0).add_scaled(k2_csr, alpha=1.0, tol=1e-15)
    gginv_err = g_csr.matmul_sparse(ginv_csr).add_scaled(eye_csr, alpha=-1.0).frobenius_norm()

    jr_rows = np.arange(d, n, d, dtype=np.int64)
    jr_cols = np.arange(d - 1, n - 1, d, dtype=np.int64)
    jr_vals = np.full(d_copies - 1, tau / (s ** (d - 1)), dtype=np.complex128)
    jr_csr = SparseComplexCSR.from_coo(jr_rows, jr_cols, jr_vals, (n, n))
    r_csr = g_csr.matmul_sparse(jr_csr).matmul_sparse(ginv_csr, tol=1e-15)
    upper = math.sqrt(r_csr.norm_1() * r_csr.norm_inf())
    if eps is None:
        eps = 0.0232276 if d_copies == 768 else float(0.99 * tau / max(upper, 1e-12))
    assert eps * upper <= tau + 1e-12, f"Perturbation bound violated: {eps * upper} > {tau}"

    s_csr = x_csr.add_scaled(r_csr, alpha=eps, tol=1e-15)
    s3_csr = s_csr.matmul_sparse(s_csr).matmul_sparse(s_csr, tol=1e-15)
    diff_s3 = s3_csr.add_scaled(y_csr, alpha=-eps, tol=0.0)
    rel_frob = diff_s3.frobenius_norm() / (abs(eps) * y_csr.frobenius_norm())

    meta = {
        "n": n,
        "d": d,
        "D": d_copies,
        "nnz_S": s_csr.nnz,
        "nnz_G": g_csr.nnz,
        "k3_frobenius_norm": k3_csr.frobenius_norm(),
        "g_ginv_minus_eye_frobenius": gginv_err,
        "eps": float(eps),
        "r_norm_upper_bound": upper,
        "certified_perturbation_bound_eps_R": float(eps * upper),
        "tau": float(tau),
        "s3_minus_eps_y_rel_frobenius": rel_frob,
    }
    return s_csr, meta


def dct1d_ortho_matrix(size: int) -> np.ndarray:
    """Exact orthonormal 1D DCT-II matrix `C` (`C @ C.T = I`, matching `scipy.fft.dct(..., norm='ortho')`)."""
    k = np.arange(size, dtype=np.float64)[:, None]
    i = np.arange(size, dtype=np.float64)[None, :]
    mat = np.cos(np.pi * (2.0 * i + 1.0) * k / (2.0 * size))
    mat[0, :] *= math.sqrt(1.0 / size)
    if size > 1:
        mat[1:, :] *= math.sqrt(2.0 / size)
    return mat


def idct2_ortho_batch_np(f_batch: np.ndarray, c1d: np.ndarray | None = None) -> np.ndarray:
    """Pure-NumPy orthonormal 2D IDCT-II over `f_batch` of shape `(S, S, K)` -> `(S*S, K)`."""
    s = f_batch.shape[0]
    assert f_batch.shape[1] == s
    if c1d is None:
        c1d = dct1d_ortho_matrix(s)
    # 2D IDCT: `C.T @ F_k @ C` across batch `K`:
    tmp = np.einsum("ia,ajk->ijk", c1d.T, f_batch, optimize=True)
    out = np.einsum("ijk,jb->ibk", tmp, c1d, optimize=True)
    return out.reshape(s * s, f_batch.shape[2])


def arnoldi_reorthogonalized_np(
    matvec_fn: Any,
    x0: np.ndarray,
    count: int,
    tol: float = 1e-12,
) -> np.ndarray:
    """2-pass reorthogonalized complex Arnoldi iteration (`0` `scipy`), returning `(n, k)` unitary columns."""
    x = np.asarray(x0, dtype=np.complex128)
    n = x.shape[0]
    q = np.empty((n, count), dtype=np.complex128)
    nx = float(np.linalg.norm(x))
    if nx <= tol:
        return q[:, :0]
    q[:, 0] = x / nx
    for i in range(1, count):
        v = np.asarray(matvec_fn(q[:, i - 1]), dtype=np.complex128)
        a = q[:, :i]
        for _ in range(2):
            v = v - a @ (a.conj().T @ v)
        nv = float(np.linalg.norm(v))
        if nv < tol:
            return q[:, :i]
        q[:, i] = v / nv
    return q


def rank_revealing_real_orthonormal_append(
    c_prev: np.ndarray,
    q_new_complex: np.ndarray,
    sv_tol: float = 1e-9,
) -> np.ndarray:
    """Pure-NumPy SVD-based rank-revealing orthonormal real basis extension
    (replaces `scipy.linalg.qr(..., pivoting=True)` with exact singular-value rank threshold)."""
    n = q_new_complex.shape[0]
    v = np.column_stack([q_new_complex.real, -q_new_complex.imag]).astype(np.float64, copy=False)
    if c_prev.shape[1] > 0:
        for _ in range(2):
            v = v - c_prev @ (c_prev.T @ v)
    if v.shape[1] == 0:
        return c_prev
    u_svd, s_vals, _ = np.linalg.svd(v, full_matrices=False)
    rank = min(n - c_prev.shape[1], int(np.count_nonzero(s_vals > sv_tol)))
    if rank <= 0:
        return c_prev
    e_new = u_svd[:, :rank]
    if c_prev.shape[1] > 0:
        for _ in range(2):
            e_new = e_new - c_prev @ (c_prev.T @ e_new)
        e_new, _ = np.linalg.qr(e_new, mode="reduced")
    return np.column_stack([c_prev, e_new])


# ============================================================================
# 3. STRUCTURED-OPERATOR-COST-0: Polynomial Operator Calculus Evaluators
# ============================================================================


def eval_poly_explicit_matrix_powers(t_dense: np.ndarray, x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Strategy 1: Explicit dense matrix powers `T^k` (`O(m n^3)` time, `O(n^2)` workspace)."""
    n = t_dense.shape[0]
    acc = coeffs[0] * x.copy()
    t_pow = np.eye(n, dtype=t_dense.dtype)
    for k in range(1, len(coeffs)):
        t_pow = t_pow @ t_dense
        acc = acc + coeffs[k] * (t_pow @ x)
    return acc


def eval_poly_sequential_matvec(matvec_fn: Any, x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Strategy 2: Sequential operator application `v_k = T v_{k-1}` (`m` applications, `O(n)` workspace)."""
    v = x.copy()
    acc = coeffs[0] * v
    for k in range(1, len(coeffs)):
        v = matvec_fn(v)
        acc = acc + coeffs[k] * v
    return acc


def eval_poly_horner(matvec_fn: Any, x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Strategy 3: Nested Horner scheme `p(T)x = c_0 x + T(c_1 x + T(...))` (`m` applications, optimal stability)."""
    m = len(coeffs) - 1
    acc = coeffs[m] * x.copy()
    for k in range(m - 1, -1, -1):
        acc = coeffs[k] * x + matvec_fn(acc)
    return acc


def eval_chebyshev_clenshaw_operator(matvec_fn: Any, x: np.ndarray, cheb_coeffs: np.ndarray) -> np.ndarray:
    """Strategy 4: 3-term Clenshaw recurrence for `sum_{k=0}^m c_k T_k(A) x` (`kappa ~ 1` on `spec(A) subset [-1, 1]`)."""
    m = len(cheb_coeffs) - 1
    if m == 0:
        return cheb_coeffs[0] * x.copy()
    b_kplus1 = np.zeros_like(x, dtype=np.result_type(x, cheb_coeffs))
    b_kplus2 = np.zeros_like(b_kplus1)
    for k in range(m, 0, -1):
        b_k = cheb_coeffs[k] * x + 2.0 * matvec_fn(b_kplus1) - b_kplus2
        b_kplus2 = b_kplus1
        b_kplus1 = b_k
    return cheb_coeffs[0] * x + matvec_fn(b_kplus1) - b_kplus2


def eval_forward_shift_fft_or_conv(x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Strategy 5a: Closed-form causal Toeplitz convolution `(p(J_n) x)_i = sum_{k=0}^{min(m, i)} c_k x_{i-k}` via FFT."""
    n = len(x)
    m = min(len(coeffs), n)
    L = 1 << (n + m - 1).bit_length()
    fx = np.fft.fft(x, n=L)
    fc = np.fft.fft(coeffs[:m], n=L)
    conv = np.fft.ifft(fx * fc)[:n]
    return conv.real if (np.isrealobj(x) and np.isrealobj(coeffs)) else conv


def eval_cyclic_shift_fft(x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Strategy 5b: Closed-form unitary DFT spectral evaluation for cyclic shift `C_n e_k = e_{(k+1) mod n}`:
    `C_n` has eigenvalues `omega^{-j}` (`omega = exp(2*pi*i/n)`), so `p(C_n)x = IFFT(p(omega^{-j}) * FFT(x))`."""
    n = len(x)
    c_pad = np.zeros(n, dtype=np.complex128)
    for k, ck in enumerate(coeffs):
        c_pad[k % n] += ck
    out = np.fft.ifft(np.fft.fft(c_pad) * np.fft.fft(x))
    return out.real if (np.isrealobj(x) and np.isrealobj(coeffs)) else out


def eval_circulant_fft(first_col: np.ndarray, x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Strategy 5c: Closed-form FFT functional calculus `p(Circ(a)) x = IFFT(p(FFT(a)) * FFT(x))` (`O(n log n + m n)` -> `O(n log n)`!)."""
    lam = np.fft.fft(first_col)
    # Evaluate scalar polynomial `p(lam)` across the `n` eigenvalues via vectorized Horner:
    p_lam = np.full_like(lam, complex(coeffs[-1]), dtype=np.complex128)
    for k in range(len(coeffs) - 2, -1, -1):
        p_lam = coeffs[k] + lam * p_lam
    out = np.fft.ifft(p_lam * np.fft.fft(x))
    return out.real if (np.isrealobj(first_col) and np.isrealobj(x) and np.isrealobj(coeffs)) else out


def eval_plane_rotations_closed_form(thetas: np.ndarray, x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Strategy 5d: Closed-form Lie-group homomorphism `R(theta)^k = R(k*theta)` across `n/2` 2x2 planes:
    Notice `sum_{k=0}^m c_k R(k*theta)` reduces to ONE 2x2 matrix per plane:
      `alpha(theta) = sum_{k=0}^m c_k cos(k*theta)`, `beta(theta) = sum_{k=0}^m c_k sin(k*theta)`
      `p(R(theta)) [x_{2r}, x_{2r+1}]^T = [alpha*x_{2r} - beta*x_{2r+1}, beta*x_{2r} + alpha*x_{2r+1}]^T`!"""
    ks = np.arange(len(coeffs), dtype=np.float64)[None, :]
    ang = thetas[:, None] * ks  # (n_planes, m+1)
    alpha = np.cos(ang) @ coeffs
    beta = np.sin(ang) @ coeffs
    x0 = x[0::2]
    x1 = x[1::2]
    out = np.empty_like(x, dtype=np.result_type(x, coeffs, np.float64))
    out[0::2] = alpha * x0 - beta * x1
    out[1::2] = beta * x0 + alpha * x1
    return out


# ============================================================================
# 4. Self-Decoding `WKRY` Container (Full `(T, x, c)` Byte-Budget Accounting)
# ============================================================================

_WKRY_MAGIC = b"WKRY"
_OP_SHIFT_FWD = 1
_OP_SHIFT_CYC = 2
_OP_DIAG_CHEB_MUL = 3  # Multiplication operator `(M_u f)(u_i) = u_i f(u_i)` on uniform grid [-1, 1] (`3-term Chebyshev`)
_OP_PLANE_ROT_UNIFORM = 4
_OP_CLAUDE_BLOCK_SEEDED = 5
_OP_CLAUDE_BLOCK_EXPLICIT_SPARSE = 6
_OP_DENSE_RAW_FP32 = 7

_INIT_CANONICAL_E0 = 1
_INIT_CONSTANT_ONES = 2
_INIT_GEOM_OUTER = 3
_INIT_PRNG_GAUSSIAN_SEED = 4
_INIT_RAW_FP16 = 5
_INIT_RAW_COMPLEX_FP32 = 6


def _pack_quantized_int_array(q_vals: np.ndarray, bits: int) -> bytes:
    """Bit-pack signed `bits`-bit integers (`bits in {8, 12, 16}`) + `zlib-9` entropy coding."""
    assert bits in (8, 12, 16)
    bias = 1 << (bits - 1)
    u_vals = (q_vals.astype(np.int64) + bias).astype(np.uint64)
    if bits == 8:
        raw = u_vals.astype(np.uint8).tobytes()
    elif bits == 16:
        raw = u_vals.astype("<u2").tobytes()
    else:
        # Pack two 12-bit ints per 3 bytes:
        if len(u_vals) % 2 == 1:
            u_vals = np.append(u_vals, np.uint64(bias))
        a = u_vals[0::2]
        b = u_vals[1::2]
        b0 = (a & 0xFF).astype(np.uint8)
        b1 = (((a >> 8) & 0x0F) | ((b & 0x0F) << 4)).astype(np.uint8)
        b2 = ((b >> 4) & 0xFF).astype(np.uint8)
        raw = np.column_stack([b0, b1, b2]).ravel().tobytes()
    comp = zlib.compress(raw, level=9)
    if len(comp) + 1 < len(raw):
        return b"\x01" + comp
    return b"\x00" + raw


def _unpack_quantized_int_array(buf: bytes, count: int, bits: int) -> np.ndarray:
    is_comp = buf[0] == 1
    raw = zlib.decompress(buf[1:]) if is_comp else buf[1:]
    bias = 1 << (bits - 1)
    if bits == 8:
        u = np.frombuffer(raw, dtype=np.uint8)[:count].astype(np.int64)
    elif bits == 16:
        u = np.frombuffer(raw, dtype="<u2")[:count].astype(np.int64)
    else:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        a = arr[:, 0].astype(np.int64) | ((arr[:, 1].astype(np.int64) & 0x0F) << 8)
        b = ((arr[:, 1].astype(np.int64) >> 4) & 0x0F) | (arr[:, 2].astype(np.int64) << 4)
        u = np.column_stack([a, b]).ravel()[:count]
    return u - bias


def encode_krylov_representation_container(
    n_dim: int,
    op_kind: int,
    init_kind: int,
    coeffs: np.ndarray,
    coeff_bits: int = 16,
    use_chebyshev_recurrence: bool = False,
    op_extra: bytes = b"",
    init_extra: bytes = b"",
) -> tuple[bytes, dict[str, int]]:
    """Serialize a complete self-decoding Krylov representation `(T, x, c)` into a `WKRY` container
    with IEEE CRC-32 integrity and exact componentwise byte breakdown."""
    c_arr = np.asarray(coeffs, dtype=np.float64).ravel()
    m_len = int(c_arr.shape[0])
    qmax = (1 << (coeff_bits - 1)) - 1
    max_abs = float(np.max(np.abs(c_arr))) if m_len > 0 else 0.0
    scale = max(max_abs / qmax, 1e-30)
    q_c = np.clip(np.round(c_arr / scale), -qmax, qmax).astype(np.int64)
    coeff_payload = struct.pack("<f", float(scale)) + _pack_quantized_int_array(q_c, coeff_bits)

    flags = (1 if use_chebyshev_recurrence else 0) | ((coeff_bits & 0x1F) << 1)
    header = struct.pack(
        "<4sBBBHHIHH",
        _WKRY_MAGIC,
        1,  # version
        op_kind,
        init_kind,
        flags,
        n_dim,
        m_len,
        len(op_extra),
        len(init_extra),
    )
    body = header + op_extra + init_extra + coeff_payload
    crc = zlib.crc32(body) & 0xFFFFFFFF
    full = body + struct.pack("<I", crc)
    breakdown = {
        "header_and_crc_bytes": len(header) + 4,
        "operator_bytes": len(op_extra),
        "init_state_bytes": len(init_extra),
        "coeff_bytes": len(coeff_payload),
        "total_bytes": len(full),
    }
    return full, breakdown


def decode_krylov_representation_container(blob: bytes) -> dict[str, Any]:
    """Verify CRC-32 and decode `WKRY` container back to `(op_kind, init_kind, coeffs_dequantized)`."""
    if len(blob) < 23 or blob[:4] != _WKRY_MAGIC:
        raise ValueError("Invalid WKRY header")
    expected_crc = struct.unpack("<I", blob[-4:])[0]
    actual_crc = zlib.crc32(blob[:-4]) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError("WKRY CRC-32 integrity check failed")
    _, ver, op_kind, init_kind, flags, n_dim, m_len, len_op, len_init = struct.unpack("<4sBBBHHIHH", blob[:19])
    assert ver == 1
    use_cheb = bool(flags & 1)
    coeff_bits = (flags >> 1) & 0x1F
    off = 19
    op_extra = blob[off : off + len_op]
    off += len_op
    init_extra = blob[off : off + len_init]
    off += len_init
    coeff_buf = blob[off:-4]
    scale = struct.unpack("<f", coeff_buf[:4])[0]
    q_c = _unpack_quantized_int_array(coeff_buf[4:], m_len, coeff_bits)
    coeffs_deq = q_c.astype(np.float64) * float(scale)
    return {
        "n_dim": n_dim,
        "op_kind": op_kind,
        "init_kind": init_kind,
        "use_chebyshev_recurrence": use_cheb,
        "coeff_bits": coeff_bits,
        "op_extra": op_extra,
        "init_extra": init_extra,
        "coeffs": coeffs_deq,
    }


_WPAD_MAGIC = b"WPAD"


def encode_pade_chebyshev_container(
    p_coeffs: np.ndarray,
    q_coeffs: np.ndarray,
    *,
    domain_half_width: float = 1.0,
) -> bytes:
    """Self-decoding IEEE CRC-32 `WPAD` container for `[deg_p / deg_q]` Chebyshev-basis Padé
    rational `P(u) / (1 + Q(u))` (`14 B` header + `2 * (deg_p + 1 + deg_q) B` int16 payload + `4 B` CRC-32)."""
    pc = np.asarray(p_coeffs, dtype=np.float64).ravel()
    qc = np.asarray(q_coeffs, dtype=np.float64).ravel()
    deg_p = len(pc) - 1
    deg_q = len(qc)
    assert 0 <= deg_p <= 63 and 0 <= deg_q <= 63
    pq_all = np.concatenate([pc, qc])
    raw_sc = max(float(np.max(np.abs(pq_all))) / 32767.0, 1e-12)
    (sc_f32,) = struct.unpack("<f", struct.pack("<f", float(raw_sc)))
    pq_q = np.clip(np.round(pq_all / sc_f32), -32767, 32767).astype("<i2")
    hdr = struct.pack("<4sBBBff", _WPAD_MAGIC, 1, deg_p, deg_q, float(domain_half_width), float(sc_f32))
    # Wait: `<4sBBBff` is 4 + 1 + 1 + 1 + 4 + 4 = 15 B; pack `(deg_p << 4) | deg_q` when <= 15 for exact 14 B header:
    assert deg_p <= 15 and deg_q <= 15
    hdr = struct.pack("<4sBBff", _WPAD_MAGIC, 1, (deg_p << 4) | deg_q, float(domain_half_width), float(sc_f32))
    body = hdr + pq_q.tobytes()
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", crc)


def decode_pade_chebyshev_container(blob: bytes) -> dict[str, Any]:
    """Decode a `WPAD` Chebyshev-basis Padé container and verify CRC-32 integrity."""
    if len(blob) < 18 or blob[:4] != _WPAD_MAGIC:
        raise ValueError("Invalid WPAD container magic or truncated header")
    body, crc_b = blob[:-4], blob[-4:]
    (crc_exp,) = struct.unpack("<I", crc_b)
    if (zlib.crc32(body) & 0xFFFFFFFF) != crc_exp:
        raise ValueError("WPAD CRC-32 integrity check failed")
    _, ver, deg_byte, half_w, sc_f32 = struct.unpack("<4sBBff", body[:14])
    if ver != 1:
        raise ValueError(f"Unsupported WPAD version: {ver}")
    deg_p = (deg_byte >> 4) & 0x0F
    deg_q = deg_byte & 0x0F
    n_tot = (deg_p + 1) + deg_q
    if len(body) != 14 + 2 * n_tot:
        raise ValueError("WPAD payload length mismatch")
    pq_q = np.frombuffer(body, dtype="<i2", count=n_tot, offset=14).astype(np.float64) * float(sc_f32)
    p_hat = pq_q[: deg_p + 1]
    q_hat = pq_q[deg_p + 1 :]

    def _eval(x_in: np.ndarray) -> np.ndarray:
        u_arr = np.clip(np.asarray(x_in, dtype=np.float64) / float(half_w), -1.0, 1.0)
        num_v = np.polynomial.chebyshev.chebval(u_arr, p_hat)
        den_v = np.polynomial.chebyshev.chebval(u_arr, np.concatenate([[1.0], q_hat]))
        return num_v / den_v

    return {"deg_p": deg_p, "deg_q": deg_q, "domain_half_width": half_w, "p_coeffs": p_hat, "q_coeffs": q_hat, "eval": _eval}


# ============================================================================
# 5. Lean 4 Formal Theorem Emitter (`0` `sorry`, `0` `native_decide`)
# ============================================================================


def emit_lean_krylov_operator_calculus_suite() -> str:
    """Emit a machine-checkable Lean 4 (`v4.33.0-rc2` + Mathlib, `0` `sorry`, `0` `native_decide`)
    source file proving five finite-dimensional operator-calculus and Krylov theorems:
      1. Exact 6x6 rational coupled-block Claude operator (`d = 2, D = 3, u = (-1, 0, 1), s = 1/4,
         tau = 1/2, eps = 1/16`): proves `(G - 1)^2 = 0`, `G * G_inv = 1`, `S^2 = (1/16) • Y`,
         `S^6 = 0` (Cayley-Hamilton nilpotency), `S^5 ≠ 0` (exact minimal polynomial degree 6),
         and existence of a proper nontrivial 1D invariant subspace (`v_inv ≠ 0 ∧ S.mulVec v_inv = 0`).
      2. Complex-field necessity theorem for Lemma 3.1 (`d >= 3`): over `ℝ`, no multiplier tuple
         with boundary endpoints `u_0 = -1, u_last = 1` can satisfy both `∑ u_j = 0` and `e_2(u) = 0`
         because `∑ u_j^2 ≥ 2 > 0`, whereas complex `i` cancels `(-1)^2 + 1^2 + i^2 + (-i)^2 = 0`.
      3. Plane-rotation Lie-group power homomorphism: `∀ (θ : ℝ) (n : ℕ), (rot2 θ) ^ n = rot2 (n * θ)`.
      4. Chebyshev 3-term operator calculus trigonometric equivalence:
         `T_2(cos θ) = cos(2θ)`, `T_3(cos θ) = cos(3θ)`, `T_4(cos θ) = cos(4θ)`.
      5. Eigenvector non-cyclic 1D Krylov rank trap:
         `T.mulVec v = c • v → ∀ k : ℕ, (T ^ k).mulVec v = (c ^ k) • v`."""
    ex = verify_exact_claude_block_identities_qi(
        d=2,
        d_copies=3,
        s_shift=Fraction(1, 4),
        tau=Fraction(1, 2),
        eps=Fraction(1, 16),
    )
    raw = ex["_raw_qi"]
    assert raw is not None

    def _lcm_mat_den(m6: QIMatrix) -> int:
        lcm_v = 1
        for r in range(6):
            for c in range(6):
                assert m6[r][c].im == 0
                den = m6[r][c].re.denominator
                lcm_v = (lcm_v * den) // math.gcd(lcm_v, den)
        return lcm_v

    lg = _lcm_mat_den(raw["G"])
    ly = _lcm_mat_den(raw["Y"])
    ls = _lcm_mat_den(raw["S"])
    # S^2 = (1/16) * Y  <=>  16 * ly * (ls * S)^2 = (ls^2) * (ly * Y):
    lhs_s2_scale = 16 * ly
    rhs_s2_scale = ls * ls
    g_s2 = math.gcd(lhs_s2_scale, rhs_s2_scale)
    lhs_s2_scale //= g_s2
    rhs_s2_scale //= g_s2

    def _fmt_mat6_int(m6: QIMatrix, scale: int) -> str:
        arms = []
        for r in range(6):
            for c in range(6):
                q_scaled = m6[r][c].re * scale
                assert q_scaled.denominator == 1
                iv = int(q_scaled.numerator)
                if iv != 0:
                    s_iv = f"({iv} : ℤ)" if iv < 0 else f"({iv} : ℤ)"
                    arms.append(f"    | {r}, {c} => {s_iv}")
        arms.append("    | _, _ => (0 : ℤ)")
        body = "\n".join(arms)
        return f"fun i j =>\n    match i.val, j.val with\n{body}"

    s_lean = _fmt_mat6_int(raw["S"], ls)
    y_lean = _fmt_mat6_int(raw["Y"], ly)
    g_lean = _fmt_mat6_int(raw["G"], lg)

    return f"""import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Data.Real.Basic
import Mathlib.Analysis.Complex.Trigonometric

open BigOperators

namespace KrylovOperatorCalculusCert

abbrev Mat (n : ℕ) (α : Type*) := Fin n → Fin n → α

def matId (n : ℕ) [Zero α] [One α] : Mat n α :=
  fun i j => if i = j then 1 else 0

def matSub {{n : ℕ}} [Sub α] (A B : Mat n α) : Mat n α :=
  fun i j => A i j - B i j

def matSmul {{n : ℕ}} [Mul α] (c : α) (A : Mat n α) : Mat n α :=
  fun i j => c * A i j

def matMul {{n : ℕ}} [AddCommMonoid α] [Mul α] (A B : Mat n α) : Mat n α :=
  fun i k => ∑ j : Fin n, A i j * B j k

def matVec {{n : ℕ}} [AddCommMonoid α] [Mul α] (A : Mat n α) (v : Fin n → α) : Fin n → α :=
  fun i => ∑ j : Fin n, A i j * v j

def matPow {{n : ℕ}} [One α] [AddCommMonoid α] [Mul α] (A : Mat n α) : ℕ → Mat n α
  | 0 => matId n
  | k + 1 => matMul A (matPow A k)

def matMul6 (A B : Mat 6 ℤ) : Mat 6 ℤ :=
  fun i k =>
    A i 0 * B 0 k + A i 1 * B 1 k + A i 2 * B 2 k +
    A i 3 * B 3 k + A i 4 * B 4 k + A i 5 * B 5 k

def matVec6 (A : Mat 6 ℤ) (v : Fin 6 → ℤ) : Fin 6 → ℤ :=
  fun i =>
    A i 0 * v 0 + A i 1 * v 1 + A i 2 * v 2 +
    A i 3 * v 3 + A i 4 * v 4 + A i 5 * v 5

def claudeGZ6 : Mat 6 ℤ :=
  {g_lean}

def claudeYZ6 : Mat 6 ℤ :=
  {y_lean}

def claudeSZ6 : Mat 6 ℤ :=
  {s_lean}

def claudeIdScaledG6 : Mat 6 ℤ := matSmul ({lg} : ℤ) (matId 6)

def claudeKZ6 : Mat 6 ℤ := matSub claudeGZ6 claudeIdScaledG6

def claudeGinvZ6 : Mat 6 ℤ := matSub claudeIdScaledG6 claudeKZ6

def claudeSZ6_2 : Mat 6 ℤ := matMul6 claudeSZ6 claudeSZ6

def claudeSZ6_4 : Mat 6 ℤ := matMul6 claudeSZ6_2 claudeSZ6_2

def claudeSZ6_5 : Mat 6 ℤ := matMul6 claudeSZ6 claudeSZ6_4

def claudeSZ6_6 : Mat 6 ℤ := matMul6 claudeSZ6_2 claudeSZ6_4

def claudeInvWitnessZ6 : Fin 6 → ℤ := fun i => claudeGZ6 i 5

/-- Theorem 1: Exact denominator-cleared 6x6 coupled-block Claude operator identities
    (`d = 2, D = 3, L_G = {lg}, L_Y = {ly}, L_S = {ls}`):
    (L_G K)^2 = 0, (L_G G)(L_G G_inv) = L_G^2 I, {lhs_s2_scale} (L_S S)^2 = {rhs_s2_scale} (L_Y Y)
    (i.e. S^2 = (1/16) Y), S^6 = 0, S^5 ≠ 0 (minimal polynomial z^6),
    and explicit proper nontrivial invariant subspace witness v ≠ 0 with S v = 0. -/
theorem claude_block_6x6_exact_identities :
    (∀ i j : Fin 6, matMul6 claudeKZ6 claudeKZ6 i j = 0) ∧
    (∀ i j : Fin 6, matMul6 claudeGZ6 claudeGinvZ6 i j = matSmul ({lg * lg} : ℤ) (matId 6) i j) ∧
    (∀ i j : Fin 6, matSmul ({lhs_s2_scale} : ℤ) claudeSZ6_2 i j = matSmul ({rhs_s2_scale} : ℤ) claudeYZ6 i j) ∧
    (∀ i j : Fin 6, claudeSZ6_6 i j = 0) ∧
    (claudeSZ6_5 5 0 ≠ 0) ∧
    (claudeInvWitnessZ6 5 ≠ 0) ∧
    (∀ i : Fin 6, matVec6 claudeSZ6 claudeInvWitnessZ6 i = 0) := by
  decide

/-- Theorem 2: Complex-field necessity for Lemma 3.1 at degree `d ≥ 3`:
    Over ℝ, any multiplier vector `u` containing endpoints `-1` and `+1` satisfies
    `∑ u_j^2 ≥ 2 > 0`, making `2 * e_2(u) = (∑ u_j)^2 - ∑ u_j^2 = 0` impossible when `∑ u_j = 0`. -/
theorem real_lemma31_multipliers_impossible_d_ge_3 {{k : ℕ}} (mid : Fin k → ℝ)
    (h_sum1 : (-1 : ℝ) + (∑ j : Fin k, mid j) + 1 = 0) :
    ((-1 : ℝ) + (∑ j : Fin k, mid j) + 1) ^ 2 -
      ((-1 : ℝ) ^ 2 + (∑ j : Fin k, (mid j) ^ 2) + (1 : ℝ) ^ 2) ≤ -2 := by
  have h_nonneg : (0 : ℝ) ≤ ∑ j : Fin k, (mid j) ^ 2 :=
    Finset.sum_nonneg (fun j _ => sq_nonneg (mid j))
  rw [h_sum1]
  nlinarith

noncomputable def rot2 (θ : ℝ) : Mat 2 ℝ :=
  fun i j =>
    if i.val = 0 then
      if j.val = 0 then Real.cos θ else -Real.sin θ
    else
      if j.val = 0 then Real.sin θ else Real.cos θ

def mul2 (A B : Mat 2 ℝ) : Mat 2 ℝ :=
  fun i j => A i 0 * B 0 j + A i 1 * B 1 j

def pow2 (A : Mat 2 ℝ) : ℕ → Mat 2 ℝ
  | 0 => matId 2
  | k + 1 => mul2 A (pow2 A k)

lemma fin2_cases {{P : Fin 2 → Prop}} (h0 : P 0) (h1 : P 1) : ∀ i : Fin 2, P i
  | ⟨0, _⟩ => h0
  | ⟨1, _⟩ => h1
  | ⟨_ + 2, h⟩ => absurd h (by omega)

/-- Theorem 3: Closed-form unitary plane-rotation power law `R(θ)^n = R(n * θ)` for all `n : ℕ`. -/
theorem plane_rotation_power_homomorphism (θ : ℝ) :
    ∀ n : ℕ, ∀ i j : Fin 2, pow2 (rot2 θ) n i j = rot2 ((n : ℝ) * θ) i j := by
  intro n
  induction n with
  | zero =>
    refine fin2_cases ?_ ?_ <;> refine fin2_cases ?_ ?_ <;>
      simp [pow2, matId, rot2]
  | succ k ih =>
    have hcast : ((k + 1 : ℕ) : ℝ) * θ = θ + (k : ℝ) * θ := by push_cast; ring
    refine fin2_cases ?_ ?_ <;> refine fin2_cases ?_ ?_ <;>
      simp only [pow2, mul2, ih 0 0, ih 0 1, ih 1 0, ih 1 1, hcast] <;>
      simp [rot2, Real.cos_add, Real.sin_add] <;>
      ring

/-- Theorem 4: Chebyshev 3-term operator calculus reproduces exact harmonic rotation modes
    `T_k(cos θ) = cos(k * θ)` (`k = 2, 3, 4`). -/
theorem chebyshev_three_term_cos_calculus (θ : ℝ) :
    (2 * (Real.cos θ) ^ 2 - 1 = Real.cos (2 * θ)) ∧
    (4 * (Real.cos θ) ^ 3 - 3 * Real.cos θ = Real.cos (3 * θ)) ∧
    (8 * (Real.cos θ) ^ 4 - 8 * (Real.cos θ) ^ 2 + 1 = Real.cos (4 * θ)) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [Real.cos_two_mul]
  · have hpy : (Real.sin θ) ^ 2 = 1 - (Real.cos θ) ^ 2 := by
      linarith [Real.sin_sq_add_cos_sq θ]
    have h3 : (3 : ℝ) * θ = 2 * θ + θ := by ring
    calc
      4 * (Real.cos θ) ^ 3 - 3 * Real.cos θ
          = (2 * (Real.cos θ) ^ 2 - 1) * Real.cos θ - 2 * Real.cos θ * (1 - (Real.cos θ) ^ 2) := by ring
      _ = (2 * (Real.cos θ) ^ 2 - 1) * Real.cos θ - 2 * Real.cos θ * (Real.sin θ) ^ 2 := by rw [← hpy]
      _ = Real.cos (2 * θ) * Real.cos θ - Real.sin (2 * θ) * Real.sin θ := by
          rw [Real.cos_two_mul, Real.sin_two_mul]
          ring
      _ = Real.cos (2 * θ + θ) := by rw [← Real.cos_add]
      _ = Real.cos ((3 : ℝ) * θ) := by rw [h3]
  · have h4 : (4 : ℝ) * θ = 2 * (2 * θ) := by ring
    rw [h4, Real.cos_two_mul, Real.cos_two_mul]
    ring

lemma matVec_matMul {{m : ℕ}} (A B : Mat m ℂ) (v : Fin m → ℂ) (i : Fin m) :
    matVec (matMul A B) v i = matVec A (matVec B v) i := by
  simp only [matVec, matMul, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  refine Finset.sum_congr rfl (fun k _ => ?_)
  ring

lemma matVec_smul_vec {{m : ℕ}} (A : Mat m ℂ) (c : ℂ) (v : Fin m → ℂ) (i : Fin m) :
    matVec A (fun j => c * v j) i = c * matVec A v i := by
  simp only [matVec, Finset.mul_sum]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  ring

/-- Theorem 5: Negative control — any eigenvector `T v = c • v` traps all Krylov powers `T^k v`
    inside a 1-dimensional invariant ray `(c^k) • v` forever (non-cyclic rank collapse). -/
theorem eigenvector_krylov_1d_trap {{m : ℕ}} (T : Mat m ℂ)
    (v : Fin m → ℂ) (c : ℂ) (h : ∀ i : Fin m, matVec T v i = c * v i) :
    ∀ k : ℕ, ∀ i : Fin m, matVec (matPow T k) v i = (c ^ k) * v i := by
  intro k
  induction k with
  | zero =>
    intro i
    simp [matPow, matId, matVec]
  | succ j ih =>
    intro i
    simp only [matPow]
    rw [matVec_matMul]
    have h_eq : matVec (matPow T j) v = fun l => (c ^ j) * v l := funext ih
    rw [h_eq, matVec_smul_vec, h i]
    ring

end KrylovOperatorCalculusCert
"""
