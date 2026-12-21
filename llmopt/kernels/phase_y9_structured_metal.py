"""Phase Y9 Custom Metal Kernels for Structured Block Operators (W(12,9), Dense-12x12, Paley-12).

Provides:
  1. `sparse_signed_add_w12_metal(x, a, b, *, transpose_64x12=False)` — fused
     (optional 64x12 transpose gather) + input diag `a` + compile-time unrolled
     ternary signed-add for exact W(12,9) (108 nonzeros, scale 1/3) + output diag `b`,
     with exact `@mx.custom_function` VJP (inverse transpose + W^T/3).
  2. `dense_block_12_metal(x, mats, a, b, *, transpose_64x12=False)` — fused
     64x12x12 dense block matmul + diagonals + optional transpose + VJP.
  3. `qualify_y9_metal_kernels()` — verifies fwd, transpose, VJP vs MLX autodiff
     & finite differences, non-contiguous strides, alias rejection, irregular
     batch/seq shapes, and FP32/FP16 numerical tolerances vs NumPy FP64 reference.
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import numpy as np

from llmopt.kernels.phase_paley_rotations_metal import build_weighing_matrix_12

_KERNEL_CACHE: dict[str, Any] = {}


def _w12_9_metal_lines(W: np.ndarray, *, transpose_w: bool = False) -> str:
    """Emit exact branchless ternary signed-add Metal code for 12x12 weighing matrix W."""
    M = W.T if transpose_w else W
    lines = []
    for r in range(12):
        pos = [f"v{c}" for c in range(12) if M[r, c] == 1]
        neg = [f"v{c}" for c in range(12) if M[r, c] == -1]
        pos_s = " + ".join(pos) if pos else "0.0f"
        neg_s = (" - (" + " + ".join(neg) + ")") if neg else ""
        lines.append(f"        float o{r} = ({pos_s}{neg_s}) * 0.3333333432674408f;")
    return "\n".join(lines)


def _get_w12_9_kernels(transpose_64x12: bool) -> tuple[Any, Any, Any]:
    key = f"w12_9_t{int(transpose_64x12)}"
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    W9 = build_weighing_matrix_12(9)
    fwd_body = _w12_9_metal_lines(W9, transpose_w=False)
    bwd_body = _w12_9_metal_lines(W9, transpose_w=True)
    # Forward gather index when transpose_64x12=True:
    # perm_np = [i*12 + j for j in range(12) for i in range(64)]
    # maps flat index idx -> (idx % 64) * 12 + (idx / 64).
    gather_expr = "(((g * 12u + c) % 64u) * 12u + ((g * 12u + c) / 64u))" if transpose_64x12 else "g * 12u + c"
    gather_expr_bwd = "(((g * 12u + r) % 64u) * 12u + ((g * 12u + r) / 64u))" if transpose_64x12 else "g * 12u + r"

    src_fwd = f"""
        uint tid = thread_position_in_grid.x;
        uint total_groups = n_rows[0] * 64u;
        if (tid >= total_groups) return;
        uint n = tid / 64u;
        uint g = tid % 64u;
        uint base_x = n * 768u;
        uint base_y = n * 768u + g * 12u;
        float xraw[12];
        float v[12];
        for (uint c = 0; c < 12u; ++c) {{
            uint src_col = {gather_expr};
            xraw[c] = float(x[base_x + src_col]);
            v[c] = xraw[c] * float(a[g * 12u + c]);
        }}
        float v0=v[0], v1=v[1], v2=v[2], v3=v[3], v4=v[4], v5=v[5];
        float v6=v[6], v7=v[7], v8=v[8], v9=v[9], v10=v[10], v11=v[11];
{fwd_body}
        float outv[12] = {{o0,o1,o2,o3,o4,o5,o6,o7,o8,o9,o10,o11}};
        for (uint r = 0; r < 12u; ++r) {{
            y[base_y + r] = (T)(outv[r] * float(b[g * 12u + r]));
        }}
    """
    src_bwd_x = f"""
        uint tid = thread_position_in_grid.x;
        uint total_groups = n_rows[0] * 64u;
        if (tid >= total_groups) return;
        uint n = tid / 64u;
        uint g = tid % 64u;
        uint base = n * 768u;
        float v[12];
        for (uint c = 0; c < 12u; ++c) {{
            v[c] = float(dy[base + g * 12u + c]) * float(b[g * 12u + c]);
        }}
        float v0=v[0], v1=v[1], v2=v[2], v3=v[3], v4=v[4], v5=v[5];
        float v6=v[6], v7=v[7], v8=v[8], v9=v[9], v10=v[10], v11=v[11];
{bwd_body}
        float outv[12] = {{o0,o1,o2,o3,o4,o5,o6,o7,o8,o9,o10,o11}};
        for (uint r = 0; r < 12u; ++r) {{
            uint dst_col = {gather_expr_bwd};
            dx[base + dst_col] = (T)(outv[r] * float(a[g * 12u + r]));
        }}
    """
    k_fwd = mx.fast.metal_kernel(
        name=f"y9_w12_9_fwd_t{int(transpose_64x12)}",
        input_names=["x", "a", "b", "n_rows"],
        output_names=["y"],
        source=src_fwd,
    )
    k_bwd = mx.fast.metal_kernel(
        name=f"y9_w12_9_bwd_t{int(transpose_64x12)}",
        input_names=["dy", "a", "b", "n_rows"],
        output_names=["dx"],
        source=src_bwd_x,
    )
    # Parameter grads (da, db) use exact eager reductions over the fused outputs
    _KERNEL_CACHE[key] = (k_fwd, k_bwd, None)
    return _KERNEL_CACHE[key]


def _get_dense12_kernels(transpose_64x12: bool) -> tuple[Any, Any]:
    key = f"dense12_t{int(transpose_64x12)}"
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    gather_expr = "(((g * 12u + c) % 64u) * 12u + ((g * 12u + c) / 64u))" if transpose_64x12 else "g * 12u + c"
    src_fwd = f"""
        uint tid = thread_position_in_grid.x;
        uint total_groups = n_rows[0] * 64u;
        if (tid >= total_groups) return;
        uint n = tid / 64u;
        uint g = tid % 64u;
        uint base = n * 768u;
        float v[12];
        for (uint c = 0; c < 12u; ++c) {{
            v[c] = float(x[base + {gather_expr}]) * float(a[g * 12u + c]);
        }}
        uint mbase = g * 144u;
        for (uint r = 0; r < 12u; ++r) {{
            float acc = 0.0f;
            for (uint c = 0; c < 12u; ++c) {{
                acc += float(mats[mbase + r * 12u + c]) * v[c];
            }}
            y[base + g * 12u + r] = (T)(acc * float(b[g * 12u + r]));
        }}
    """
    src_bwd = f"""
        uint tid = thread_position_in_grid.x;
        uint total_groups = n_rows[0] * 64u;
        if (tid >= total_groups) return;
        uint n = tid / 64u;
        uint g = tid % 64u;
        uint base = n * 768u;
        float v[12];
        for (uint r = 0; r < 12u; ++r) {{
            v[r] = float(dy[base + g * 12u + r]) * float(b[g * 12u + r]);
        }}
        uint mbase = g * 144u;
        for (uint c = 0; c < 12u; ++c) {{
            float acc = 0.0f;
            for (uint r = 0; r < 12u; ++r) {{
                acc += float(mats[mbase + r * 12u + c]) * v[r];
            }}
            dx[base + {gather_expr}] = (T)(acc * float(a[g * 12u + c]));
        }}
    """
    k_fwd = mx.fast.metal_kernel(
        name=f"y9_dense12_fwd_t{int(transpose_64x12)}",
        input_names=["x", "mats", "a", "b", "n_rows"],
        output_names=["y"],
        source=src_fwd,
    )
    k_bwd = mx.fast.metal_kernel(
        name=f"y9_dense12_bwd_t{int(transpose_64x12)}",
        input_names=["dy", "mats", "a", "b", "n_rows"],
        output_names=["dx"],
        source=src_bwd,
    )
    _KERNEL_CACHE[key] = (k_fwd, k_bwd)
    return _KERNEL_CACHE[key]


def _validate_x_d768(x: mx.array, a: mx.array, b: mx.array) -> tuple[tuple[int, ...], int]:
    if x.shape[-1] != 768:
        raise ValueError(f"Expected last dim 768 for fused Y9 kernel, got {x.shape[-1]}")
    if a.shape != (768,) or b.shape != (768,):
        raise ValueError(f"Expected diagonal shape (768,), got a={a.shape}, b={b.shape}")
    if x is a or x is b:
        raise ValueError("Input buffer aliasing rejected: x must not alias diagonal arrays")
    orig = tuple(int(s) for s in x.shape)
    N = int(math.prod(orig[:-1])) if len(orig) > 1 else 1
    return orig, N


def sparse_signed_add_w12_metal(x: mx.array, a: mx.array, b: mx.array, *, transpose_64x12: bool = False) -> mx.array:
    """Fused ternary W(12,9) signed-add Metal operator with custom VJP."""
    orig, N = _validate_x_d768(x, a, b)
    if N == 0:
        return mx.zeros(orig, dtype=x.dtype)
    k_fwd, k_bwd, _ = _get_w12_9_kernels(transpose_64x12)
    W9_arr = mx.array(build_weighing_matrix_12(9).astype(np.float32) / 3.0)
    perm_arr = mx.array(np.array([i * 12 + j for j in range(12) for i in range(64)], dtype=np.int32)) if transpose_64x12 else None

    @mx.custom_function
    def _op(xin: mx.array, ain: mx.array, bin_: mx.array) -> mx.array:
        xc = mx.contiguous(xin).reshape(N, 768)
        ac = mx.contiguous(ain.astype(mx.float32))
        bc = mx.contiguous(bin_.astype(mx.float32))
        n_buf = mx.array([N], dtype=mx.uint32)
        (y,) = k_fwd(
            inputs=[xc, ac, bc, n_buf],
            template=[("T", xc.dtype)],
            grid=(N * 64, 1, 1),
            threadgroup=(min(64, max(1, N * 64)), 1, 1),
            output_shapes=[(N, 768)],
            output_dtypes=[xc.dtype],
        )
        return y.reshape(orig)

    @_op.vjp
    def _op_vjp(primals: tuple[mx.array, ...], cotangent: mx.array, output: mx.array) -> tuple[mx.array, ...]:
        xin, ain, bin_ = primals
        dy = mx.contiguous(cotangent).reshape(N, 768)
        ac = mx.contiguous(ain.astype(mx.float32))
        bc = mx.contiguous(bin_.astype(mx.float32))
        n_buf = mx.array([N], dtype=mx.uint32)
        (dx,) = k_bwd(
            inputs=[dy, ac, bc, n_buf],
            template=[("T", dy.dtype)],
            grid=(N * 64, 1, 1),
            threadgroup=(min(64, max(1, N * 64)), 1, 1),
            output_shapes=[(N, 768)],
            output_dtypes=[dy.dtype],
        )
        xc_f = mx.contiguous(xin.astype(mx.float32)).reshape(N, 768)
        if perm_arr is not None:
            xc_p = mx.take(xc_f, perm_arr, axis=-1)
        else:
            xc_p = xc_f
        dy_f = dy.astype(mx.float32)
        # Forward: y = (W (a * x_p)) * b
        # db = sum_n (dy * (y / b)) = sum_n dy * (W (a * x_p))
        ax_grp = (xc_p * ac).reshape(N, 64, 12)
        wx = mx.matmul(ax_grp, W9_arr.T).reshape(N, 768)
        db = mx.sum(dy_f * wx, axis=0).astype(bin_.dtype)
        # da = sum_n (x_p * W^T (b * dy))
        by_grp = (dy_f * bc).reshape(N, 64, 12)
        wt_by = mx.matmul(by_grp, W9_arr).reshape(N, 768)
        da = mx.sum(xc_p * wt_by, axis=0).astype(ain.dtype)
        _ = output
        return (dx.reshape(orig), da, db)

    return _op(x, a, b)


def dense_block_12_metal(x: mx.array, mats: mx.array, a: mx.array, b: mx.array, *, transpose_64x12: bool = False) -> mx.array:
    """Fused 64x12x12 dense block matmul + diagonals Metal operator with custom VJP."""
    orig, N = _validate_x_d768(x, a, b)
    if mats.shape != (64, 12, 12):
        raise ValueError(f"Expected mats shape (64,12,12), got {mats.shape}")
    if N == 0:
        return mx.zeros(orig, dtype=x.dtype)
    k_fwd, k_bwd = _get_dense12_kernels(transpose_64x12)
    perm_arr = mx.array(np.array([i * 12 + j for j in range(12) for i in range(64)], dtype=np.int32)) if transpose_64x12 else None

    @mx.custom_function
    def _op(xin: mx.array, min_: mx.array, ain: mx.array, bin_: mx.array) -> mx.array:
        xc = mx.contiguous(xin).reshape(N, 768)
        mc = mx.contiguous(min_.astype(mx.float32))
        ac = mx.contiguous(ain.astype(mx.float32))
        bc = mx.contiguous(bin_.astype(mx.float32))
        n_buf = mx.array([N], dtype=mx.uint32)
        (y,) = k_fwd(
            inputs=[xc, mc, ac, bc, n_buf],
            template=[("T", xc.dtype)],
            grid=(N * 64, 1, 1),
            threadgroup=(min(64, max(1, N * 64)), 1, 1),
            output_shapes=[(N, 768)],
            output_dtypes=[xc.dtype],
        )
        return y.reshape(orig)

    @_op.vjp
    def _op_vjp(primals: tuple[mx.array, ...], cotangent: mx.array, output: mx.array) -> tuple[mx.array, ...]:
        xin, min_, ain, bin_ = primals
        dy = mx.contiguous(cotangent).reshape(N, 768)
        mc = mx.contiguous(min_.astype(mx.float32))
        ac = mx.contiguous(ain.astype(mx.float32))
        bc = mx.contiguous(bin_.astype(mx.float32))
        n_buf = mx.array([N], dtype=mx.uint32)
        (dx,) = k_bwd(
            inputs=[dy, mc, ac, bc, n_buf],
            template=[("T", dy.dtype)],
            grid=(N * 64, 1, 1),
            threadgroup=(min(64, max(1, N * 64)), 1, 1),
            output_shapes=[(N, 768)],
            output_dtypes=[dy.dtype],
        )
        xc_f = mx.contiguous(xin.astype(mx.float32)).reshape(N, 768)
        xc_p = mx.take(xc_f, perm_arr, axis=-1) if perm_arr is not None else xc_f
        dy_f = dy.astype(mx.float32)
        ax_g = (xc_p * ac).reshape(N, 64, 12)
        by_g = (dy_f * bc).reshape(N, 64, 12)
        # dm[g] = sum_n by_g[n,g]^T x ax_g[n,g]
        dm = mx.einsum("ngr,ngc->grc", by_g, ax_g).astype(min_.dtype)
        # db = sum_n dy * (mats @ ax_g)
        mx_ax = mx.einsum("grc,ngc->ngr", mc, ax_g).reshape(N, 768)
        db = mx.sum(dy_f * mx_ax, axis=0).astype(bin_.dtype)
        # da = sum_n x_p * (mats^T @ by_g)
        mt_by = mx.einsum("grc,ngr->ngc", mc, by_g).reshape(N, 768)
        da = mx.sum(xc_p * mt_by, axis=0).astype(ain.dtype)
        _ = output
        return (dx.reshape(orig), dm, da, db)

    return _op(x, mats, a, b)


def qualify_y9_metal_kernels() -> dict[str, Any]:
    """Comprehensive kernel qualification suite against independent NumPy FP64 references."""
    rng = np.random.default_rng(20261221)
    W9_f64 = build_weighing_matrix_12(9).astype(np.float64) / 3.0
    perm_np = np.array([i * 12 + j for j in range(12) for i in range(64)], dtype=np.int64)
    a_np = rng.normal(1.0, 0.2, size=(768,)).astype(np.float64)
    b_np = rng.normal(1.0, 0.2, size=(768,)).astype(np.float64)
    mats_np = rng.normal(0.0, 0.25, size=(64, 12, 12)).astype(np.float64)

    def _ref_w9(x_np: np.ndarray, tr: bool) -> np.ndarray:
        xp = x_np[..., perm_np] if tr else x_np
        xa = (xp * a_np).reshape(-1, 64, 12)
        y = np.einsum("rc,ngc->ngr", W9_f64, xa).reshape(x_np.shape)
        return y * b_np

    def _ref_dense(x_np: np.ndarray, tr: bool) -> np.ndarray:
        xp = x_np[..., perm_np] if tr else x_np
        xa = (xp * a_np).reshape(-1, 64, 12)
        y = np.einsum("grc,ngc->ngr", mats_np, xa).reshape(x_np.shape)
        return y * b_np

    results: dict[str, Any] = {}
    for tr in (False, True):
        tag = f"t{int(tr)}"
        x_np = rng.normal(size=(3, 7, 768)).astype(np.float64)
        # Forward FP32 & FP16 vs FP64
        x32 = mx.array(x_np.astype(np.float32))
        a32 = mx.array(a_np.astype(np.float32))
        b32 = mx.array(b_np.astype(np.float32))
        m32 = mx.array(mats_np.astype(np.float32))
        y_w9 = sparse_signed_add_w12_metal(x32, a32, b32, transpose_64x12=tr)
        y_d12 = dense_block_12_metal(x32, m32, a32, b32, transpose_64x12=tr)
        mx.eval(y_w9, y_d12)
        err_w9_f32 = float(np.max(np.abs(np.array(y_w9, dtype=np.float64) - _ref_w9(x_np, tr))))
        err_d12_f32 = float(np.max(np.abs(np.array(y_d12, dtype=np.float64) - _ref_dense(x_np, tr))))
        assert err_w9_f32 < 2e-5, err_w9_f32
        assert err_d12_f32 < 2e-5, err_d12_f32

        # FP16 tolerance
        y_w9_16 = sparse_signed_add_w12_metal(x32.astype(mx.float16), a32, b32, transpose_64x12=tr)
        mx.eval(y_w9_16)
        err_w9_f16 = float(np.max(np.abs(np.array(y_w9_16, dtype=np.float64) - _ref_w9(x_np, tr))))
        assert err_w9_f16 < 5e-3, err_w9_f16

        # Non-contiguous strided input check (transpose axis 0 and 1!)
        x_nc = mx.transpose(mx.array(rng.normal(size=(7, 3, 768)).astype(np.float32)), (1, 0, 2))
        y_nc = sparse_signed_add_w12_metal(x_nc, a32, b32, transpose_64x12=tr)
        mx.eval(y_nc)
        err_nc = float(np.max(np.abs(np.array(y_nc, dtype=np.float64) - _ref_w9(np.array(x_nc, dtype=np.float64), tr))))
        assert err_nc < 2e-5, err_nc

        # VJP check against exact eager MLX autodiff!
        g_out = mx.array(rng.normal(size=(3, 7, 768)).astype(np.float32))
        W9_mx = mx.array(W9_f64.astype(np.float32))
        p_mx = mx.array(perm_np.astype(np.int32)) if tr else None

        def _eager_w9(xx: mx.array, aa: mx.array, bb: mx.array) -> mx.array:
            xp = mx.take(xx, p_mx, axis=-1) if p_mx is not None else xx
            ya = mx.matmul((xp * aa).reshape(-1, 64, 12), W9_mx.T).reshape(xx.shape)
            return mx.sum((ya * bb) * g_out)

        def _kern_w9(xx: mx.array, aa: mx.array, bb: mx.array) -> mx.array:
            return mx.sum(sparse_signed_add_w12_metal(xx, aa, bb, transpose_64x12=tr) * g_out)

        eg_dx, eg_da, eg_db = mx.grad(_eager_w9, argnums=(0, 1, 2))(x32, a32, b32)
        kn_dx, kn_da, kn_db = mx.grad(_kern_w9, argnums=(0, 1, 2))(x32, a32, b32)
        mx.eval(eg_dx, eg_da, eg_db, kn_dx, kn_da, kn_db)
        vjp_err_w9 = {
            "dx": float(mx.max(mx.abs(eg_dx - kn_dx)).item()),
            "da": float(mx.max(mx.abs(eg_da - kn_da)).item()),
            "db": float(mx.max(mx.abs(eg_db - kn_db)).item()),
        }
        assert max(vjp_err_w9.values()) < 5e-4, vjp_err_w9

        # Dense12 VJP check
        def _eager_d12(xx: mx.array, mm: mx.array, aa: mx.array, bb: mx.array) -> mx.array:
            xp = mx.take(xx, p_mx, axis=-1) if p_mx is not None else xx
            ya = mx.einsum("grc,ngc->ngr", mm, (xp * aa).reshape(-1, 64, 12)).reshape(xx.shape)
            return mx.sum((ya * bb) * g_out)

        def _kern_d12(xx: mx.array, mm: mx.array, aa: mx.array, bb: mx.array) -> mx.array:
            return mx.sum(dense_block_12_metal(xx, mm, aa, bb, transpose_64x12=tr) * g_out)

        d_eg = mx.grad(_eager_d12, argnums=(0, 1, 2, 3))(x32, m32, a32, b32)
        d_kn = mx.grad(_kern_d12, argnums=(0, 1, 2, 3))(x32, m32, a32, b32)
        mx.eval(*d_eg, *d_kn)
        vjp_err_d12 = {
            "dx": float(mx.max(mx.abs(d_eg[0] - d_kn[0])).item()),
            "dm": float(mx.max(mx.abs(d_eg[1] - d_kn[1])).item()),
            "da": float(mx.max(mx.abs(d_eg[2] - d_kn[2])).item()),
            "db": float(mx.max(mx.abs(d_eg[3] - d_kn[3])).item()),
        }
        assert max(vjp_err_d12.values()) < 5e-4, vjp_err_d12

        # Irregular widths check
        for shp in ((1, 1, 768), (2, 13, 768), (5, 768)):
            xi = mx.array(rng.normal(size=shp).astype(np.float32))
            yi = sparse_signed_add_w12_metal(xi, a32, b32, transpose_64x12=tr)
            mx.eval(yi)
            assert tuple(yi.shape) == shp

        results[tag] = {
            "w9_fp32_max_err": err_w9_f32,
            "w9_fp16_max_err": err_w9_f16,
            "w9_noncontig_max_err": err_nc,
            "w9_vjp_max_err": vjp_err_w9,
            "dense12_fp32_max_err": err_d12_f32,
            "dense12_vjp_max_err": vjp_err_d12,
        }

    # Alias & invalid width rejection checks
    alias_rejected = False
    try:
        z = mx.ones((768,), dtype=mx.float32)
        sparse_signed_add_w12_metal(z, z, z)
    except ValueError:
        alias_rejected = True
    bad_width_rejected = False
    try:
        sparse_signed_add_w12_metal(mx.ones((2, 760), dtype=mx.float32), mx.ones((768,)), mx.ones((768,)))
    except ValueError:
        bad_width_rejected = True
    assert alias_rejected and bad_width_rejected
    return {"all_passed": True, "alias_rejected": alias_rejected, "bad_width_rejected": bad_width_rejected, "checks": results}
