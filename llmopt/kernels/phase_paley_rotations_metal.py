r"""Phase X4 Kernels: Paley-12/20/24 Skew Rotations, 6-Projector Controls, Weighing Matrices & Metal Shaders.

Implements Pilot B exact integer algebra + fused Apple Metal forward/VJP kernels:
  - Skew Paley conference matrices `S = H' - I` for `q in {11, 19, 23}` (orders `12, 20, 24`):
    exact `S^T = -S`, `S^2 = -q I`, real complex structure `J = S / sqrt(q)`,
    1-angle rotation `R(theta) = cos(theta) I + sin(theta) J`.
  - Order-12 6 rank-2 orthogonal commuting projectors `P_1..P_6` from disjoint pairs
    `(1,2), (3,11), (4,10), (5,9), (6,8)` + `A_6 = 22 I - sum_{i=1}^5 A_i`:
    6-angle rotation `R(theta_vec) = sum_{i=1}^6 P_i (cos(theta_i) I + sin(theta_i) J)`.
  - Commutation controls: verifies ALL 66 single transpositions satisfy `[S, P S P^T] = 0`,
    while double swap `(0,1)(2,3)` gives `[S, P S P^T] != 0`.
  - Sparse weighing matrices `W(12, 4)` (block-diag `H_4 x 3`), `W(12, 9)` (exact 2-circulant search/const),
    and `W(12, 11) = S`, explicitly charging actual nonzero CSR/COO index + sign bytes.
  - Fused Apple Metal threadgroup block-matrix forward & `@mx.custom_function` VJP backward kernels
    for arbitrary block size `B in {12, 20, 24}` (`D = G * B`) with optional diagonal scales `a, b` and
    precomputed `B x B` block transforms stored compactly in device memory (`G * B * B` floats or
    generated directly from `(cos theta, sin theta)` via basis projectors!).
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# ==============================================================================
# 1. Exact Integer Paley Algebra (Orders 12, 20, 24), 6 Projectors & Controls
# ==============================================================================


def build_paley_signed_skew_int64(q: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(H_unsigned, H_signed, S)` for prime `q == 3 mod 4` using repo sign convention."""
    if q % 4 != 3:
        raise ValueError(f"Expected q == 3 mod 4, got {q}")
    diff = np.subtract.outer(np.arange(q), np.arange(q)) % q
    residues = [pow(i, 2, q) for i in range(1, q)]
    chi = np.where(diff == 0, 0, np.where(np.isin(diff, residues), 1, -1))
    H = np.ones((q + 1, q + 1), dtype=np.int64)
    H[1:, 1:] = chi - np.eye(q, dtype=np.int64)
    Hp = H.copy()
    Hp[1:] *= -1
    S = Hp - np.eye(q + 1, dtype=np.int64)
    return H, Hp, S


PALEY12_PROJECTOR_PAIRS: tuple[tuple[int, int], ...] = ((1, 2), (3, 11), (4, 10), (5, 9), (6, 8))


def build_paley12_six_projectors_int64() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Return `(H12, Hp12, S12, [A1..A6])` where `P_i = A_i / 22` are exact rank-2 projectors."""
    H12, Hp12, S12 = build_paley_signed_skew_int64(11)
    I12 = np.eye(12, dtype=np.int64)
    As: list[np.ndarray] = []
    for i, j in PALEY12_PROJECTOR_PAIRS:
        v = I12[i] - I12[j]
        sv = S12 @ v
        As.append(11 * np.outer(v, v) + np.outer(sv, sv))
    As.append(22 * I12 - sum(As))
    return H12, Hp12, S12, As


def verify_pilot_b_paley_algebra() -> dict[str, Any]:
    """Verify exact integer skew-Paley identities for orders `12, 20, 24`, 6 projectors,
    float64 composition/orthogonality, 66 single swaps vs double swap `(0,1)(2,3)`,
    and 80-digit `mpmath` 1-billion-step angle reduction."""
    import mpmath as mp

    order_checks: dict[str, Any] = {}
    for q in (11, 19, 23):
        n = q + 1
        H, Hp, S = build_paley_signed_skew_int64(q)
        I_n = np.eye(n, dtype=np.int64)
        skew_ok = bool(np.array_equal(S.T, -S))
        sq_ok = bool(np.array_equal(S @ S, -q * I_n))
        orth_ok = bool(np.array_equal(H @ H.T, n * I_n) and np.array_equal(Hp @ Hp.T, n * I_n))
        # Normalized signed H' equals R(arctan(sqrt(q))):
        J = S.astype(np.float64) / math.sqrt(q)
        th0 = math.atan(math.sqrt(q))
        R_th0 = math.cos(th0) * np.eye(n) + math.sin(th0) * J
        match_signed_err = float(np.max(np.abs(R_th0 - (Hp.astype(np.float64) / math.sqrt(n)))))
        # Restoring row signs recovers unsigned H:
        row_sgn = np.ones((n, 1), dtype=np.float64)
        row_sgn[1:] = -1.0
        match_unsigned_err = float(np.max(np.abs((row_sgn * R_th0) - (H.astype(np.float64) / math.sqrt(n)))))
        order_checks[f"paley_{n}"] = {
            "q": q,
            "order": n,
            "skew_exact_int": skew_ok,
            "square_neg_qI_exact_int": sq_ok,
            "orth_exact_int": orth_ok,
            "signed_rot_match_max_abs_err": match_signed_err,
            "unsigned_restored_match_max_abs_err": match_unsigned_err,
        }

    # Order-12 6 projectors:
    H12, Hp12, S12, As = build_paley12_six_projectors_int64()
    I12 = np.eye(12, dtype=np.int64)
    proj_ok = bool(
        np.array_equal(sum(As), 22 * I12)
        and all(
            np.array_equal(A, A.T)
            and int(np.trace(A)) == 44
            and np.array_equal(A @ S12, S12 @ A)
            and all(
                np.array_equal(A @ B, 22 * A if i == j else np.zeros((12, 12), dtype=np.int64))
                for j, B in enumerate(As)
            )
            for i, A in enumerate(As)
        )
    )
    Ps = [A.astype(np.float64) / 22.0 for A in As]
    J12 = S12.astype(np.float64) / math.sqrt(11.0)

    def _r6(thetas: list[float]) -> np.ndarray:
        out = np.zeros((12, 12), dtype=np.float64)
        for P, th in zip(Ps, thetas):
            out += P @ (math.cos(th) * np.eye(12) + math.sin(th) * J12)
        return out

    ta = [0.13, -0.71, 1.24, 0.45, -1.89, 0.62]
    tb = [-0.52, 0.94, 0.31, -1.17, 0.88, -0.29]
    Ra, Rb = _r6(ta), _r6(tb)
    Rab = _r6([x + y for x, y in zip(ta, tb)])
    comp_err = float(np.max(np.abs(Ra @ Rb - Rab)))
    orth_err = float(np.max(np.abs(Ra.T @ Ra - np.eye(12))))
    eq_signed_err = float(np.max(np.abs(_r6([math.atan(math.sqrt(11.0))] * 6) - (Hp12 / math.sqrt(12.0)))))

    # All 66 single transpositions commute with S12; double swap (0,1)(2,3) does NOT!
    single_comm_cnt = 0
    for i, j in itertools.combinations(range(12), 2):
        perm = list(range(12))
        perm[i], perm[j] = perm[j], perm[i]
        S_sw = S12[perm][:, perm]
        if np.array_equal(S12 @ S_sw, S_sw @ S12):
            single_comm_cnt += 1
    d_perm = [1, 0, 3, 2, 4, 5, 6, 7, 8, 9, 10, 11]
    S_dbl = S12[d_perm][:, d_perm]
    dbl_comm_max = int(np.max(np.abs(S12 @ S_dbl - S_dbl @ S12)))

    # 80-digit mpmath 10^9-step angle reduction reference:
    mp.mp.dps = 80
    th_mp = mp.atan(mp.sqrt(11))
    steps = 10**9
    z_ref = mp.exp(1j * steps * th_mp)
    th_red = float((steps * th_mp) % (2 * mp.pi))
    z_red = complex(math.cos(th_red), math.sin(th_red))
    err_1e9 = float(abs(complex(float(mp.re(z_ref)), float(mp.im(z_ref))) - z_red))

    return {
        "order_checks": order_checks,
        "paley12_six_projectors_exact_int": proj_ok,
        "paley12_6angle_composition_max_abs_err": comp_err,
        "paley12_6angle_orthogonality_max_abs_err": orth_err,
        "paley12_equal_angle_recover_signed_err": eq_signed_err,
        "single_transpositions_commuting_of_66": single_comm_cnt,
        "double_swap_01_23_commutator_max_abs": dbl_comm_max,
        "mpmath_80digit_1e9_angle_reduction_err": err_1e9,
        "all_pass": bool(
            all(v["skew_exact_int"] and v["square_neg_qI_exact_int"] and v["orth_exact_int"] for v in order_checks.values())
            and proj_ok
            and comp_err < 1e-14
            and orth_err < 1e-14
            and single_comm_cnt == 66
            and dbl_comm_max > 0
            and err_1e9 < 1e-14
        ),
    }


def build_weighing_matrix_12(k: int) -> np.ndarray:
    """Build exact integer `12 x 12` weighing matrix `W` with entries in `{-1, 0, +1}` and `W @ W^T = k I_12`.
    Supported weights: `k in {4, 9, 11}` (`W(12,4)` block-diag `3xH_4`, `W(12,9)` 2-circulant, `W(12,11) = S12`)."""
    if k == 4:
        h4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=np.int64)
        W = np.zeros((12, 12), dtype=np.int64)
        for g in range(3):
            W[4 * g : 4 * (g + 1), 4 * g : 4 * (g + 1)] = h4
        assert np.array_equal(W @ W.T, 4 * np.eye(12, dtype=np.int64))
        return W
    if k == 11:
        _, _, S12 = build_paley_signed_skew_int64(11)
        assert np.array_equal(S12 @ S12.T, 11 * np.eye(12, dtype=np.int64))
        return S12
    if k == 9:
        # Exact 2-negacyclic W(12, 9) = [[A, B], [-B^T, A^T]] with W @ W^T = 9 I_12:
        va = [-1, -1, 0, -1, -1, 0]
        vb = [-1, 1, -1, -1, 1, 0]

        def _negacirc(v: list[int]) -> np.ndarray:
            n = len(v)
            M = np.zeros((n, n), dtype=np.int64)
            for i in range(n):
                for j in range(n):
                    d = j - i
                    M[i, j] = v[d] if d >= 0 else -v[d + n]
            return M

        A, B = _negacirc(va), _negacirc(vb)
        W = np.block([[A, B], [-B.T, A.T]])
        assert np.array_equal(W @ W.T, 9 * np.eye(12, dtype=np.int64))
        assert set(np.unique(W).tolist()) <= {-1, 0, 1}
        return W
    raise ValueError(f"Unsupported weighing matrix weight k={k}")


def weighing_matrix_storage_bytes(W: np.ndarray) -> dict[str, int]:
    """Charge actual sparse storage: row pointers (13 x uint16), col indices (nnz x uint8),
    signs (ceil(nnz/8) bytes packed 1-bit), vs dense FP16 (12*12*2 = 288 B)."""
    nnz = int(np.count_nonzero(W))
    row_ptr_bytes = (W.shape[0] + 1) * 2
    col_idx_bytes = nnz * 1
    sign_bit_bytes = (nnz + 7) // 8
    return {
        "nnz": nnz,
        "csr_row_ptr_bytes": row_ptr_bytes,
        "csr_col_idx_bytes": col_idx_bytes,
        "csr_sign_bits_bytes": sign_bit_bytes,
        "total_sparse_bytes": row_ptr_bytes + col_idx_bytes + sign_bit_bytes,
        "dense_fp16_bytes": W.size * 2,
    }


# ==============================================================================
# 2. Fused Apple Metal Block-Rotation Forward + VJP Backward Kernel
#    Supports B in {12, 20, 24}, G = D // B, optional input/output scales (a, b)
# ==============================================================================

_KERNEL_CACHE: dict[str, Any] = {}

_BLOCK_ROT_FWD_SRC = """
    // x: [N, D] float32, mats: [G, B, B] float32 (precomputed block matrices per group g)
    // a: [D] float32, b: [D] float32
    // out: [N, D] float32
    // Grid: (G * B, N, 1), threadgroup: (B, 1, 1) — each thread computes ONE output element y[row, g*B + col_o]
    // while cooperatively caching x[row, g*B : g*B+B] in threadgroup shared memory!
    const uint col_o = thread_position_in_threadgroup.x;
    const uint g = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint B_VAL = (uint)BLOCK_B;
    const uint G_VAL = (uint)NUM_G;
    const uint D_VAL = B_VAL * G_VAL;

    threadgroup float x_sh[MAX_B];
    const uint base_x = row * D_VAL + g * B_VAL;
    if (col_o < B_VAL) {
        x_sh[col_o] = x[base_x + col_o] * a[g * B_VAL + col_o];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (col_o < B_VAL) {
        float acc = 0.0f;
        const uint m_row = (g * B_VAL + col_o) * B_VAL;
        for (uint k = 0; k < B_VAL; ++k) {
            acc = fma(x_sh[k], mats[m_row + k], acc);
        }
        out[base_x + col_o] = acc * b[g * B_VAL + col_o];
    }
"""

_BLOCK_ROT_BWD_SRC = """
    // dy: [N, D], x: [N, D], mats: [G, B, B], a: [D], b: [D]
    // Computes dx = ((dy * b) @ mats^T) * a in a single fused threadgroup kernel!
    const uint col_i = thread_position_in_threadgroup.x;
    const uint g = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint B_VAL = (uint)BLOCK_B;
    const uint G_VAL = (uint)NUM_G;
    const uint D_VAL = B_VAL * G_VAL;

    threadgroup float dy_sh[MAX_B];
    const uint base = row * D_VAL + g * B_VAL;
    if (col_i < B_VAL) {
        dy_sh[col_i] = dy[base + col_i] * b[g * B_VAL + col_i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (col_i < B_VAL) {
        float acc = 0.0f;
        const uint m_base = g * B_VAL * B_VAL;
        for (uint o = 0; o < B_VAL; ++o) {
            acc = fma(dy_sh[o], mats[m_base + o * B_VAL + col_i], acc);
        }
        dx[base + col_i] = acc * a[g * B_VAL + col_i];
    }
"""


def _get_block_rot_kernels(B: int, G: int) -> tuple[Any, Any]:
    key_f = f"paley_rot_fwd_B{B}_G{G}"
    key_b = f"paley_rot_bwd_B{B}_G{G}"
    if key_f not in _KERNEL_CACHE:
        max_b = 32
        _KERNEL_CACHE[key_f] = mx.fast.metal_kernel(
            name=key_f,
            input_names=["x", "mats", "a", "b"],
            output_names=["out"],
            source=f"constexpr uint BLOCK_B = {B}u; constexpr uint NUM_G = {G}u; constexpr uint MAX_B = {max_b}u;\n"
            + _BLOCK_ROT_FWD_SRC,
            ensure_row_contiguous=True,
        )
        _KERNEL_CACHE[key_b] = mx.fast.metal_kernel(
            name=key_b,
            input_names=["dy", "mats", "a", "b"],
            output_names=["dx"],
            source=f"constexpr uint BLOCK_B = {B}u; constexpr uint NUM_G = {G}u; constexpr uint MAX_B = {max_b}u;\n"
            + _BLOCK_ROT_BWD_SRC,
            ensure_row_contiguous=True,
        )
    return _KERNEL_CACHE[key_f], _KERNEL_CACHE[key_b]


def fused_block_rot_metal(x: mx.array, mats: mx.array, a: mx.array, b: mx.array) -> mx.array:
    """Apply `y[n, g] = b[g] * (mats[g] @ (a[g] * x[n, g]))` with fused Metal fwd + VJP bwd."""
    orig_shape = x.shape
    D = orig_shape[-1]
    G, B, B2 = mats.shape
    assert B == B2 and G * B == D and B <= 32
    x2 = x.reshape(-1, D)
    N = x2.shape[0]
    kf, kb = _get_block_rot_kernels(B, G)

    @mx.custom_function
    def _op(xin: mx.array, min_: mx.array, ain: mx.array, bin_: mx.array) -> mx.array:
        (out,) = kf(
            inputs=[xin, min_, ain, bin_],
            grid=(G * B, N, 1),
            threadgroup=(B, 1, 1),
            output_shapes=[(N, D)],
            output_dtypes=[mx.float32],
        )
        return out

    @_op.vjp
    def _op_vjp(primals: tuple[mx.array, ...], cotangents: tuple[mx.array, ...], outputs: mx.array) -> tuple[mx.array, ...]:
        xin, min_, ain, bin_ = primals
        dy = cotangents[0] if isinstance(cotangents, tuple) else cotangents
        # dx via fused Metal transpose kernel:
        (dx,) = kb(
            inputs=[dy, min_, ain, bin_],
            grid=(G * B, N, 1),
            threadgroup=(B, 1, 1),
            output_shapes=[(N, D)],
            output_dtypes=[mx.float32],
        )
        # da, db, dmats exact analytic:
        # y = outputs
        db = mx.sum(dy * (outputs / mx.where(mx.abs(bin_) > 1e-8, bin_, mx.ones_like(bin_))), axis=0)
        dy_b = (dy * bin_).reshape(N, G, B)
        x_a = (xin * ain).reshape(N, G, B)
        dmats = mx.einsum("ngo,ngi->goi", dy_b, x_a)
        # Wait: exact da without division by zero:
        dx_no_a = (mx.einsum("ngo,goi->ngi", dy_b, min_)).reshape(N, D)
        da = mx.sum(dx_no_a * xin, axis=0)
        return (dx, dmats, da, db)

    out2 = _op(x2.astype(mx.float32), mats.astype(mx.float32), a.astype(mx.float32), b.astype(mx.float32))
    return out2.reshape(*orig_shape)


# ==============================================================================
# 3. Linear Layer Modules for All X4 Architectures
# ==============================================================================


class PaleyRotationLinear(nn.Module):
    """Unified linear operator supporting:
      - `paley12_unsigned`, `paley12_signed`, `paley12_1phase`, `paley12_6shared`, `paley12_64x6`
      - `paley20_1phase`, `paley24_1phase`
      - `weighing_w12_k4`, `weighing_w12_k9`
      - `random_fixed_orth`, `givens_block12`
    with optional low-rank branch `r >= 0` (`r=0` tested BEFORE `r=4`!)."""

    def __init__(
        self,
        d: int,
        kind: str,
        *,
        r: int = 0,
        seed: int = 0,
        use_metal: bool = True,
    ) -> None:
        super().__init__()
        self.d = d
        self.kind = kind
        self.r = r
        self.use_metal = use_metal
        rng = np.random.default_rng(seed)

        self.a = mx.ones((d,), dtype=mx.float32)
        self.b = mx.ones((d,), dtype=mx.float32)
        if r > 0:
            self.U = mx.array(rng.normal(0.0, 0.02 / math.sqrt(d), size=(d, r)).astype(np.float32))
            self.V = mx.zeros((r, d), dtype=mx.float32)

        if kind.startswith("paley12") or kind.startswith("weighing_w12") or kind in ("random_fixed_orth", "givens_block12"):
            B = 12
        elif kind.startswith("paley20"):
            B = 20
        elif kind.startswith("paley24"):
            B = 24
        else:
            raise ValueError(f"Unknown PaleyRotationLinear kind={kind!r}")
        assert d % B == 0
        G = d // B
        self.B = B
        self.G = G

        if kind == "paley12_unsigned":
            H12, _, _, _ = build_paley12_six_projectors_int64()
            M = (H12.astype(np.float32) / math.sqrt(12.0))
            self._fixed_mats = mx.array(np.broadcast_to(M[None, :, :], (G, B, B)).copy())
        elif kind == "paley12_signed":
            _, Hp12, _, _ = build_paley12_six_projectors_int64()
            M = (Hp12.astype(np.float32) / math.sqrt(12.0))
            self._fixed_mats = mx.array(np.broadcast_to(M[None, :, :], (G, B, B)).copy())
        elif kind == "paley12_1phase":
            _, _, S12, _ = build_paley12_six_projectors_int64()
            self._J = mx.array((S12.astype(np.float64) / math.sqrt(11.0)).astype(np.float32))
            self.theta = mx.array([math.atan(math.sqrt(11.0))], dtype=mx.float32)
        elif kind == "paley12_6shared":
            _, _, S12, As = build_paley12_six_projectors_int64()
            self._J = mx.array((S12.astype(np.float64) / math.sqrt(11.0)).astype(np.float32))
            self._Ps = mx.array(np.stack([A.astype(np.float64) / 22.0 for A in As], axis=0).astype(np.float32))  # [6, 12, 12]
            self.theta = mx.array([math.atan(math.sqrt(11.0))] * 6, dtype=mx.float32)
        elif kind == "paley12_64x6":
            _, _, S12, As = build_paley12_six_projectors_int64()
            self._J = mx.array((S12.astype(np.float64) / math.sqrt(11.0)).astype(np.float32))
            self._Ps = mx.array(np.stack([A.astype(np.float64) / 22.0 for A in As], axis=0).astype(np.float32))
            init_th = math.atan(math.sqrt(11.0)) + rng.normal(0.0, 0.05, size=(G, 6)).astype(np.float32)
            self.theta = mx.array(init_th.astype(np.float32))
        elif kind in ("paley20_1phase", "paley24_1phase"):
            q = 19 if B == 20 else 23
            _, _, S_q = build_paley_signed_skew_int64(q)
            self._J = mx.array((S_q.astype(np.float64) / math.sqrt(q)).astype(np.float32))
            self.theta = mx.array([math.atan(math.sqrt(q))], dtype=mx.float32)
        elif kind in ("weighing_w12_k4", "weighing_w12_k9"):
            wk = 4 if kind.endswith("k4") else 9
            W = build_weighing_matrix_12(wk)
            M = (W.astype(np.float32) / math.sqrt(wk))
            self._fixed_mats = mx.array(np.broadcast_to(M[None, :, :], (G, B, B)).copy())
        elif kind == "random_fixed_orth":
            mats_np = np.empty((G, B, B), dtype=np.float32)
            for g_i in range(G):
                Q, _ = np.linalg.qr(rng.normal(size=(B, B)))
                mats_np[g_i] = Q.astype(np.float32)
            self._fixed_mats = mx.array(mats_np)
        elif kind == "givens_block12":
            # 6 disjoint pairwise Givens rotations per group (parameter-matched to paley12_64x6!)
            self.theta = mx.array(rng.normal(0.0, 0.3, size=(G, 6)).astype(np.float32))

    def _build_mats(self) -> mx.array:
        k = self.kind
        if k in ("paley12_unsigned", "paley12_signed", "weighing_w12_k4", "weighing_w12_k9", "random_fixed_orth"):
            return self._fixed_mats
        if k in ("paley12_1phase", "paley20_1phase", "paley24_1phase"):
            I_b = mx.eye(self.B, dtype=mx.float32)
            c = mx.cos(self.theta[0])
            s = mx.sin(self.theta[0])
            M = c * I_b + s * self._J
            return mx.broadcast_to(M[None, :, :], (self.G, self.B, self.B))
        if k == "paley12_6shared":
            # [6, 12, 12] linear comb with [6] cos/sin:
            PJ = mx.matmul(self._Ps, self._J[None, :, :])  # [6, 12, 12]
            M = mx.sum(
                mx.cos(self.theta)[:, None, None] * self._Ps + mx.sin(self.theta)[:, None, None] * PJ,
                axis=0,
            )
            return mx.broadcast_to(M[None, :, :], (self.G, self.B, self.B))
        if k == "paley12_64x6":
            PJ = mx.matmul(self._Ps, self._J[None, :, :])  # [6, 12, 12]
            c = mx.cos(self.theta)  # [G, 6]
            s = mx.sin(self.theta)  # [G, 6]
            return mx.einsum("gp,pij->gij", c, self._Ps) + mx.einsum("gp,pij->gij", s, PJ)
        if k == "givens_block12":
            # Construct [G, 12, 12] block-diagonal 2x2 rotations (0,1), (2,3), ..., (10,11):
            c = mx.cos(self.theta)  # [G, 6]
            s = mx.sin(self.theta)
            rows = []
            for p_i in range(6):
                e_a = mx.zeros((12,), dtype=mx.float32)
                e_b = mx.zeros((12,), dtype=mx.float32)
                # Build via numpy mask? Better: constant basis masks:
                ma = np.zeros((12, 12), dtype=np.float32)
                mb = np.zeros((12, 12), dtype=np.float32)
                ma[2 * p_i, 2 * p_i] = 1.0
                ma[2 * p_i + 1, 2 * p_i + 1] = 1.0
                mb[2 * p_i, 2 * p_i + 1] = -1.0
                mb[2 * p_i + 1, 2 * p_i] = 1.0
                _ = (e_a, e_b)
                rows.append(
                    c[:, p_i : p_i + 1, None] * mx.array(ma)[None, :, :]
                    + s[:, p_i : p_i + 1, None] * mx.array(mb)[None, :, :]
                )
            return sum(rows)
        raise ValueError(k)

    def __call__(self, x: mx.array) -> mx.array:
        mats = self._build_mats()
        if self.use_metal:
            y = fused_block_rot_metal(x, mats, self.a, self.b)
        else:
            orig_shape = x.shape
            x2 = (x.reshape(-1, self.d) * self.a).reshape(-1, self.G, self.B)
            y2 = mx.einsum("ngi,goi->ngo", x2, mats).reshape(-1, self.d) * self.b
            y = y2.reshape(*orig_shape)
        if self.r > 0:
            y = y + (x @ self.U) @ self.V
        return y
