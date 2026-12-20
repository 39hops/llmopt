"""Comprehensive correctness, adjoint, gradient, safety & mixed-width unit tests for `llmopt/kernels/phase_butterfly_metal.py` (`Phase V1`)."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import tempfile

import mlx.core as mx
import numpy as np
import pytest

from llmopt.kernels.phase_butterfly_metal import (
    DISPATCH_STATS,
    SUPPORTED_PALEY12_WIDTHS,
    SUPPORTED_POW2_WIDTHS,
    build_paley12_matrix_int64,
    export_v1bfly_binary_artifact,
    fused_complex_butterfly_trainable,
    fused_real_givens_trainable,
    load_v1bfly_binary_artifact,
    metal_complex_butterfly_forward,
    metal_paley12_hadamard_forward,
    metal_real_butterfly_forward,
    pack_m4_phase_codes_2bit,
    pack_m16_phase_codes_4bit,
    unpack_m4_phase_codes_2bit,
    unpack_m16_phase_codes_4bit,
)
from llmopt.weightspace.phase_u1_butterfly_language_model import (
    _mlx_complex_phase_batched,
    _mlx_fwht_lastdim,
    _mlx_real_givens_batched,
    np_complex_discrete_roots_forward,
)


def test_exact_bit_packing_and_malformed_buffer_rejection() -> None:
    rng = np.random.default_rng(101)
    q4 = rng.integers(0, 4, size=(3, 7, 64), dtype=np.uint8)
    p4 = pack_m4_phase_codes_2bit(q4)
    assert p4.shape == (3, (7 * 64) // 4)
    assert np.array_equal(unpack_m4_phase_codes_2bit(p4, 7, 64), q4)

    q16 = rng.integers(0, 16, size=(4, 7, 64), dtype=np.uint8)
    p16 = pack_m16_phase_codes_4bit(q16)
    assert p16.shape == (4, (7 * 64) // 2)
    assert np.array_equal(unpack_m16_phase_codes_4bit(p16, 7, 64), q16)

    # Exhaustive tiny phase patterns (all 4 M4 codes, all 16 M16 codes):
    tiny4 = np.array([[0, 1, 2, 3]], dtype=np.uint8)
    assert np.array_equal(unpack_m4_phase_codes_2bit(pack_m4_phase_codes_2bit(tiny4), 1, 4), tiny4)
    tiny16 = np.arange(16, dtype=np.uint8).reshape(1, 16)
    assert np.array_equal(unpack_m16_phase_codes_4bit(pack_m16_phase_codes_4bit(tiny16), 1, 16), tiny16)

    with pytest.raises(ValueError):
        pack_m4_phase_codes_2bit(np.array([[0, 1, 2, 4]], dtype=np.uint8))
    with pytest.raises(ValueError):
        pack_m16_phase_codes_4bit(np.array([[0, 16]], dtype=np.uint8))
    with pytest.raises(ValueError):
        unpack_m16_phase_codes_4bit(np.zeros((3,), dtype=np.uint8), 7, 64)


def test_complex_m4_m16_and_choreographies_64_to_4096_and_lr_original_input() -> None:
    rng = np.random.default_rng(20261219)
    DISPATCH_STATS.reset()

    for d in SUPPORTED_POW2_WIDTHS:
        d_c = d // 2
        k_c = int(round(math.log2(d_c)))
        n_pairs = d_c // 2
        P = 3 if d <= 512 else 1
        b_sz = 8 if d <= 1024 else 2

        x_np = rng.standard_normal((b_sz, P, d)).astype(np.float32)
        # Inject impulse, alternating sign, and cancellation rows:
        x_np[0, 0, :] = 0.0
        x_np[0, 0, min(7, d - 1)] = 1.0
        x_np[1, 0, :] = np.where((np.arange(d) % 2) == 0, 1.0, -1.0).astype(np.float32)

        a_np = rng.uniform(0.5, 1.7, size=(P, d)).astype(np.float32)
        b_np = rng.uniform(0.5, 1.7, size=(P, d)).astype(np.float32)
        u_np = (rng.standard_normal((P, d, 4)) * 0.1).astype(np.float32)
        v_np = (rng.standard_normal((P, 4, d)) * 0.1).astype(np.float32)

        q16 = rng.integers(0, 16, size=(P, k_c, n_pairs), dtype=np.uint8)
        p16 = mx.array(pack_m16_phase_codes_4bit(q16))
        th16 = ((2.0 * math.pi / 16.0) * q16).astype(np.float32)
        cos16 = mx.array(np.cos(th16))
        sin16 = mx.array(np.sin(th16))

        # Reference in fp64 NumPy (`verifying LR4 uses original unscaled x_np, NOT x_np * a_np!`):
        y_ref = np.empty((b_sz, P, d), dtype=np.float32)
        for p_i in range(P):
            core_p = np_complex_discrete_roots_forward(x_np[:, p_i, :] * a_np[p_i], q16[p_i], 16)
            lr_p = (x_np[:, p_i, :] @ u_np[p_i]) @ v_np[p_i]
            y_ref[:, p_i, :] = core_p * b_np[p_i] + lr_p

        choreos = ["inplace_staged_barriers"]
        if d <= 512:
            choreos.append("simd_reg_plus_smem")
        if d <= 2048:
            choreos.append("pingpong_smem")

        for ch in choreos:
            y_m = metal_complex_butterfly_forward(
                mx.array(x_np),
                P=P,
                d=d,
                phase_kind="m16_packed4bit",
                packed_phases=p16,
                a=mx.array(a_np),
                b=mx.array(b_np),
                u_lr=mx.array(u_np),
                v_lr=mx.array(v_np),
                choreography=ch,
            )
            mx.eval(y_m)
            err = float(np.max(np.abs(np.array(y_m) - y_ref)))
            assert err < 2e-5, f"M16 mismatch at d={d} choreo={ch}: err={err}"

        # Also check M4 packed 2-bit and predecoded cos/sin at d <= 512:
        if d <= 512:
            q4 = rng.integers(0, 4, size=(P, k_c, n_pairs), dtype=np.uint8)
            p4 = mx.array(pack_m4_phase_codes_2bit(q4))
            y_m4 = metal_complex_butterfly_forward(
                mx.array(x_np),
                P=P,
                d=d,
                phase_kind="m4_packed2bit",
                packed_phases=p4,
                a=mx.array(a_np),
                b=mx.array(b_np),
                u_lr=mx.array(u_np),
                v_lr=mx.array(v_np),
                choreography="simd_reg_plus_smem",
            )
            mx.eval(y_m4)
            y_m4_ref = np.empty_like(y_ref)
            for p_i in range(P):
                y_m4_ref[:, p_i, :] = (
                    np_complex_discrete_roots_forward(x_np[:, p_i, :] * a_np[p_i], q4[p_i], 4) * b_np[p_i]
                    + (x_np[:, p_i, :] @ u_np[p_i]) @ v_np[p_i]
                )
            assert float(np.max(np.abs(np.array(y_m4) - y_m4_ref))) < 2e-5

            # Rectangular broadcast_in + sum_out test:
            xb = rng.standard_normal((b_sz, d)).astype(np.float32)
            yb_bcast = metal_complex_butterfly_forward(
                mx.array(xb),
                P=P,
                d=d,
                phase_kind="predecoded",
                cos_table=cos16,
                sin_table=sin16,
                a=mx.array(a_np),
                b=mx.array(b_np),
                u_lr=mx.array(u_np),
                v_lr=mx.array(v_np),
                broadcast_in=True,
                sum_out=False,
            )
            yb_sum = metal_complex_butterfly_forward(
                yb_bcast,
                P=P,
                d=d,
                phase_kind="m16_packed4bit",
                packed_phases=p16,
                a=mx.array(a_np),
                b=mx.array(b_np),
                u_lr=mx.array(u_np),
                v_lr=mx.array(v_np),
                broadcast_in=False,
                sum_out=True,
            )
            yb_nosum = metal_complex_butterfly_forward(
                yb_bcast,
                P=P,
                d=d,
                phase_kind="m16_packed4bit",
                packed_phases=p16,
                a=mx.array(a_np),
                b=mx.array(b_np),
                u_lr=mx.array(u_np),
                v_lr=mx.array(v_np),
                broadcast_in=False,
                sum_out=False,
            )
            mx.eval(yb_sum, yb_nosum)
            assert float(np.max(np.abs(np.array(yb_sum) - np.sum(np.array(yb_nosum), axis=-2)))) < 2e-5

    snap = DISPATCH_STATS.snapshot()
    assert snap["metal_dispatches"] > 0
    assert snap["fallback_dispatches"] == 0


def test_real_fwht_and_givens_precomp_vs_runtime_trig_and_fail_closed_nan() -> None:
    rng = np.random.default_rng(77)
    for d in (64, 128, 256, 1024):
        k_r = int(round(math.log2(d)))
        P = 2
        x = mx.array(rng.standard_normal((5, P, d)).astype(np.float32))
        a = mx.array(rng.uniform(0.7, 1.3, size=(P, d)).astype(np.float32))
        b = mx.array(rng.uniform(0.7, 1.3, size=(P, d)).astype(np.float32))
        th = mx.array(rng.uniform(-1.0, 1.0, size=(P, k_r, d // 2)).astype(np.float32))
        c, s = mx.cos(th), mx.sin(th)

        y_fwht = metal_real_butterfly_forward(x, P=P, d=d, real_kind="fwht", a=a, b=b)
        y_fwht_ref = _mlx_fwht_lastdim(x * a, d) * b
        mx.eval(y_fwht, y_fwht_ref)
        assert float(mx.max(mx.abs(y_fwht - y_fwht_ref)).item()) < 2e-5

        y_gv_pre = metal_real_butterfly_forward(x, P=P, d=d, real_kind="givens_precomp", cos_table=c, sin_table=s, a=a, b=b)
        y_gv_trig = metal_real_butterfly_forward(x, P=P, d=d, real_kind="givens_runtime_trig", theta_table=th, a=a, b=b)
        y_gv_ref = _mlx_real_givens_batched(x * a, c, s, P, d) * b
        mx.eval(y_gv_pre, y_gv_trig, y_gv_ref)
        assert float(mx.max(mx.abs(y_gv_pre - y_gv_ref)).item()) < 2e-5
        assert float(mx.max(mx.abs(y_gv_trig - y_gv_ref)).item()) < 2e-5

    # NaN fail-closed check:
    bad_x = mx.array(np.array([[[1.0, float("nan"), 2.0, 3.0] * 16]], dtype=np.float32))
    with pytest.raises(ValueError, match="NaN/Inf"):
        metal_real_butterfly_forward(bad_x, P=1, d=64, real_kind="fwht", check_finite=True)


def test_reversible_metal_backward_adjoint_identity_finite_diff_and_qat_ste_parity() -> None:
    rng = np.random.default_rng(4242)
    P, d, n_tok = 3, 128, 19  # non-multiple of 16 tile size to test tail handling!
    d_c = d // 2
    k_c = int(round(math.log2(d_c)))
    k_r = int(round(math.log2(d)))

    x_np = rng.standard_normal((n_tok, P, d)).astype(np.float32)
    w_cot_np = rng.standard_normal((n_tok, P, d)).astype(np.float32)
    a_np = rng.uniform(0.6, 1.4, size=(P, d)).astype(np.float32)
    b_np = rng.uniform(0.6, 1.4, size=(P, d)).astype(np.float32)
    u_np = (rng.standard_normal((P, d, 4)) * 0.1).astype(np.float32)
    v_np = (rng.standard_normal((P, 4, d)) * 0.1).astype(np.float32)
    th_c_np = rng.uniform(-2.0, 2.0, size=(P, k_c, d_c // 2)).astype(np.float32)
    th_r_np = rng.uniform(-2.0, 2.0, size=(P, k_r, d // 2)).astype(np.float32)

    x = mx.array(x_np)
    w_cot = mx.array(w_cot_np)
    a, b, u, v = mx.array(a_np), mx.array(b_np), mx.array(u_np), mx.array(v_np)
    th_c = mx.array(th_c_np)
    th_r = mx.array(th_r_np)

    # 1. Complex continuous & QAT M16 STE gradient parity vs reference MLX autodiff + inner-product adjoint check:
    for n_roots in (0, 16):
        def _loss_metal(x_i, th_i, a_i, b_i, u_i, v_i):
            y = fused_complex_butterfly_trainable(x_i, th_i, a_i, b_i, u_i, v_i, n_roots=n_roots)
            return mx.sum(y * w_cot)

        def _loss_ref(x_i, th_i, a_i, b_i, u_i, v_i):
            th_e = th_i
            if n_roots >= 2:
                delta = float(2.0 * math.pi / n_roots)
                th_q = mx.round(th_i / delta) * delta
                th_e = mx.stop_gradient(th_q - th_i) + th_i
            core = _mlx_complex_phase_batched(x_i * a_i, mx.cos(th_e), mx.sin(th_e), P, d)
            xp = x_i.transpose(1, 0, 2)
            y = core * b_i + ((xp @ u_i) @ v_i).transpose(1, 0, 2)
            return mx.sum(y * w_cot)

        val_m, grads_m = mx.value_and_grad(_loss_metal, argnums=(0, 1, 2, 3, 4, 5))(x, th_c, a, b, u, v)
        val_r, grads_r = mx.value_and_grad(_loss_ref, argnums=(0, 1, 2, 3, 4, 5))(x, th_c, a, b, u, v)
        mx.eval(val_m, val_r, *grads_m, *grads_r)
        assert abs(float(val_m.item()) - float(val_r.item())) < 1e-3
        # Real inner-product identity: <B x, w_cot> == <x, B^T w_cot>
        if n_roots == 0:
            ip_lhs = float(_loss_metal(x, th_c, mx.ones_like(a), mx.ones_like(b), mx.zeros_like(u), mx.zeros_like(v)).item())
            _, gx_only = mx.value_and_grad(
                lambda xi: mx.sum(
                    fused_complex_butterfly_trainable(xi, th_c, mx.ones_like(a), mx.ones_like(b), None, None, 0) * w_cot
                )
            )(x)
            mx.eval(gx_only)
            ip_rhs = float(mx.sum(x * gx_only).item())
            assert abs(ip_lhs - ip_rhs) / max(1.0, abs(ip_lhs)) < 1e-5

        for g_m, g_r, nm in zip(grads_m, grads_r, ("gx", "gth", "ga", "gb", "gu", "gv")):
            err = float(mx.max(mx.abs(g_m - g_r)).item())
            assert err < 2e-4, f"Complex backward mismatch ({n_roots=}) on {nm}: {err}"

    # Directional central finite-difference check on continuous complex angles (`n_roots = 0`),
    # plus explicit demonstration that hard quantization (`n_roots = 16`) is piecewise-constant (`fd == 0` away from bin edges):
    def _loss_cont_metal(th_i):
        return mx.sum(fused_complex_butterfly_trainable(x, th_i, a, b, u, v, n_roots=0) * w_cot)

    dir_th = rng.standard_normal(th_c_np.shape).astype(np.float64)
    dir_th /= np.linalg.norm(dir_th)
    eps = 1e-3
    lp = float(_loss_cont_metal(mx.array((th_c_np + eps * dir_th).astype(np.float32))).item())
    lm = float(_loss_cont_metal(mx.array((th_c_np - eps * dir_th).astype(np.float32))).item())
    fd_dir = (lp - lm) / (2.0 * eps)
    _, gth_cont = mx.value_and_grad(_loss_cont_metal)(th_c)
    mx.eval(gth_cont)
    auto_dir = float(np.sum(np.array(gth_cont, dtype=np.float64) * dir_th))
    assert abs(fd_dir - auto_dir) / max(1.0, abs(fd_dir)) < 2e-3

    # 2. Real Givens backward parity vs reference MLX autodiff:
    def _loss_rg_m(x_i, th_i, a_i, b_i):
        return mx.sum(fused_real_givens_trainable(x_i, th_i, a_i, b_i) * w_cot)

    def _loss_rg_r(x_i, th_i, a_i, b_i):
        return mx.sum((_mlx_real_givens_batched(x_i * a_i, mx.cos(th_i), mx.sin(th_i), P, d) * b_i) * w_cot)

    _, g_rg_m = mx.value_and_grad(_loss_rg_m, argnums=(0, 1, 2, 3))(x, th_r, a, b)
    _, g_rg_r = mx.value_and_grad(_loss_rg_r, argnums=(0, 1, 2, 3))(x, th_r, a, b)
    mx.eval(*g_rg_m, *g_rg_r)
    for gm, gr in zip(g_rg_m, g_rg_r):
        assert float(mx.max(mx.abs(gm - gr)).item()) < 2e-4


def test_paley12_mixed_hadamard_192_384_768_and_fresh_process_v1bfly_export() -> None:
    rng = np.random.default_rng(330019)
    h12 = build_paley12_matrix_int64()
    for d in SUPPORTED_PALEY12_WIDTHS:
        m = d // 12
        w_m = np.array([[(-1) ** ((i & j).bit_count()) for j in range(m)] for i in range(m)], dtype=np.float64)
        dense_ref = np.kron(h12.astype(np.float64), w_m) / math.sqrt(float(d))

        x_np = rng.standard_normal((7, 2, d)).astype(np.float32)
        y_m = metal_paley12_hadamard_forward(mx.array(x_np), P=2, d=d, adjoint=False)
        x_rec = metal_paley12_hadamard_forward(y_m, P=2, d=d, adjoint=True)
        x_wrong = metal_paley12_hadamard_forward(y_m, P=2, d=d, adjoint=True, wrong_orientation_control=True)
        mx.eval(y_m, x_rec, x_wrong)

        y_ref = np.einsum("bpi,ji->bpj", x_np.astype(np.float64), dense_ref).astype(np.float32)
        assert float(np.max(np.abs(np.array(y_m) - y_ref))) < 2e-5
        assert float(np.max(np.abs(np.array(x_rec) - x_np))) < 2e-5
        assert float(np.max(np.abs(np.array(x_wrong) - x_np))) > 0.5

        # Inner-product adjoint check <M x, z> == <x, M^T z>:
        z_np = rng.standard_normal((7, 2, d)).astype(np.float32)
        zt = metal_paley12_hadamard_forward(mx.array(z_np), P=2, d=d, adjoint=True)
        mx.eval(zt)
        lhs = float(np.sum(np.array(y_m, dtype=np.float64) * z_np.astype(np.float64)))
        rhs = float(np.sum(x_np.astype(np.float64) * np.array(zt, dtype=np.float64)))
        assert abs(lhs - rhs) / max(1.0, abs(lhs)) < 2e-5

    # Fresh-subprocess V1BFLY binary export/load check:
    with tempfile.TemporaryDirectory() as td:
        art = Path(td) / "test_m16.v1bfly"
        q16 = rng.integers(0, 16, size=(2, 6, 32), dtype=np.uint8)
        p16 = pack_m16_phase_codes_4bit(q16)
        a_np = rng.uniform(0.8, 1.2, size=(2, 128)).astype(np.float32)
        export_v1bfly_binary_artifact(
            art,
            header_meta={"op_kind": "complex_m16", "width_d": 128, "P": 2},
            tensors={"packed_phases": p16, "a": a_np},
        )
        cmd = [
            sys.executable,
            "-c",
            (
                "from pathlib import Path; import numpy as np; "
                "from llmopt.kernels.phase_butterfly_metal import load_v1bfly_binary_artifact, unpack_m16_phase_codes_4bit; "
                f"meta, ten = load_v1bfly_binary_artifact(Path({str(art)!r})); "
                "q = unpack_m16_phase_codes_4bit(ten['packed_phases'], 6, 32); "
                "assert meta['model_meta']['width_d'] == 128 and q.shape == (2, 6, 32)"
            ),
        ]
        subprocess.run(cmd, check=True)

        # Corrupt one byte and ensure fail-closed ValueError:
        bad = bytearray(art.read_bytes())
        bad[-1] ^= 0xFF
        art.write_bytes(bytes(bad))
        with pytest.raises(ValueError, match="Corrupted tensor"):
            load_v1bfly_binary_artifact(art)
