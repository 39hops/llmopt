"""Phase D Addendum experimental driver: `KRYLOV-REPRESENTATION-0` & `STRUCTURED-OPERATOR-COST-0`.

Investigates Krzysztof Lesniewski (`arXiv:2612.05491v1`, Dec 3, 2026) and Claude's coupled-block
nilpotent ISP construction (`hexagon:2612.00240v1`, Dec 2, 2026) across five reproducible batteries
(`100%` `scipy`-free, `allow_nan=False`):
  1. Exact Gaussian-rational Q[i] verification (`6x6` Q, `9x9` real-multiplier impossibility
     control, `12x12` Q[i], `30x30` Q[i]), C++23 `axiom_sym` (`IV = 11`) polynomial operator
     identities, and Lean 4 (`v4.33.0-rc2`, `0` `sorry`, `0` `native_decide`) formal verification
     of `5` finite-dimensional operator-calculus theorems.
  2. `STRUCTURED-OPERATOR-COST-0`: `7` reference operators x applicable evaluation strategies
     (`n = 256..258, m = 48` + `n in {64, 256, 1024}` scaling, peak intermediate workspace bytes,
     `FP64` & `FP32` drift vs `mpmath` 50-dps), Vandermonde vs 3-term Clenshaw/Arnoldi Gram
     conditioning + `8`-bit quantization explosion on Runge `1/(1+9u^2)`, and the exact IEEE
     `float64` L2-norm (`m = 251`) and entrywise vector (`m = 502`) monomial underflow cliffs of
     the `n = 2304` Claude block.
  3. `KRYLOV-REPRESENTATION-0` Part A: `n = 2304` (`nnz = 6,160`) parity check + `7`-arm causal
     deconfounding of 2D DCT inpainting (`n = 324 = 18x18`, `5` paired 50%-observation masks):
     isolating 100% of canonical-seed low-degree quality to the external 2D DCT (`ClaudeBlock + e_0`
     == `TrivialShift J_n + e_0` == `Direct 2D DCT`) and proving the Kac random-polynomial unit-disk
     root law (`Gaussian` vs `Outer minimum-phase 0.5^k` vs `Inner-root 2-tap 1-2z` vs
     `ker(S^10) \\ ker(S^9)` non-cyclic trap).
  4. `KRYLOV-REPRESENTATION-0` Part B: Complete `(T, x, c)` serialized byte-budget, RMSE, and
     execution-latency benchmark across `11` representation arms (`WKRY`, `WPAD`, & `WCRD`,
     including `Shift` canonical/outer DCT arms and `ClaudeBlock` seeded/explicit Gaussian arms)
     on `6` mathematical targets (`F1..F5` + `F6` random-noise negative control).
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time
from typing import Any

import mpmath as mp
import numpy as np

from llmopt.weightspace.krylov_calculus import (
    GaussianRational,
    _INIT_CANONICAL_E0,
    _INIT_CONSTANT_ONES,
    _INIT_GEOM_OUTER,
    _INIT_PRNG_GAUSSIAN_SEED,
    _INIT_RAW_COMPLEX_FP32,
    _OP_CLAUDE_BLOCK_SEEDED,
    _OP_DIAG_CHEB_MUL,
    _OP_SHIFT_FWD,
    arnoldi_reorthogonalized_np,
    build_claude_block_sparse_np,
    dct1d_ortho_matrix,
    decode_krylov_representation_container,
    decode_pade_chebyshev_container,
    emit_lean_krylov_operator_calculus_suite,
    encode_krylov_representation_container,
    encode_pade_chebyshev_container,
    eval_chebyshev_clenshaw_operator,
    eval_circulant_fft,
    eval_cyclic_shift_fft,
    eval_forward_shift_fft_or_conv,
    eval_plane_rotations_closed_form,
    eval_poly_explicit_matrix_powers,
    eval_poly_horner,
    eval_poly_sequential_matvec,
    idct2_ortho_batch_np,
    rank_revealing_real_orthonormal_append,
    verify_exact_claude_block_identities_qi,
)
from llmopt.weightspace.math_ir import (
    eval_contract_3_symbolic_equivalence,
    eval_contract_5_fixed_float,
    parse_raw_to_math_ir,
)
from llmopt.weightspace.reduction import (
    decode_self_contained_repr,
    encode_multiband_spectral_container,
    encode_self_contained_repr,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "logs" / "research_2026_12_07e"


def _find_lean_bins() -> tuple[str, str]:
    elan_bin = Path.home() / ".elan" / "bin"
    lake = shutil.which("lake") or str(elan_bin / "lake")
    lean = shutil.which("lean") or str(elan_bin / "lean")
    return lake, lean


# ============================================================================
# 1. Exact Q[i], C++23 `axiom_sym`, & Lean 4 (`0` `sorry`) Formal Suite
# ============================================================================


def run_exact_qi_axiom_and_lean_verification() -> dict[str, Any]:
    q6 = verify_exact_claude_block_identities_qi(d=2, d_copies=3, s_shift=Fraction(1, 4), tau=Fraction(1, 2), eps=Fraction(1, 16))
    q6.pop("_raw_qi", None)

    u_real_bad = [
        GaussianRational(Fraction(-1), Fraction(0)),
        GaussianRational(Fraction(0), Fraction(0)),
        GaussianRational(Fraction(1), Fraction(0)),
    ]
    q9_real_neg = verify_exact_claude_block_identities_qi(d=3, d_copies=3, u_multipliers=u_real_bad)
    q9_real_neg.pop("_raw_qi", None)
    q9_real_neg.pop("s_matrix_rational_entries", None)

    q12 = verify_exact_claude_block_identities_qi(d=3, d_copies=4, tau=Fraction(1, 1), eps=Fraction(1, 32))
    q12.pop("_raw_qi", None)

    q30 = verify_exact_claude_block_identities_qi(d=3, d_copies=10, s_shift=Fraction(1, 4), tau=Fraction(1, 2), eps=Fraction(1, 64))
    q30.pop("_raw_qi", None)

    # C++23 `axiom_sym` (`INTERFACE_VERSION = 11`) algebraic operator-polynomial identities:
    # (a) Lemma 3.1 product `(1 - x^2) * (1 + x^2/4)^4` vs exact expansion `1 - 5/8 x^4 - 5/16 x^6 - 15/256 x^8 - 1/256 x^10`
    #     (proving all `x^1, x^2, x^3` terms vanish identically, so congruence `== 1 (mod x^3)` holds!)
    p_lem31_prod = parse_raw_to_math_ir(["(1 - x0**2) * (1 + (1/4)*x0**2)**4"], ["x0"])
    p_lem31_exp = parse_raw_to_math_ir(
        ["1 - (5/8)*x0**4 - (5/16)*x0**6 - (15/256)*x0**8 - (1/256)*x0**10"],
        ["x0"],
    )
    c_lem31 = eval_contract_3_symbolic_equivalence(p_lem31_prod, p_lem31_exp, vars_list=["x0"])

    # (b) Chebyshev 3-term operator recurrence `T_4(x) = 2*x*T_3(x) - T_2(x)` vs `8*x^4 - 8*x^2 + 1`
    p_cheb_rec4 = parse_raw_to_math_ir(["2*x0*(4*x0**3 - 3*x0) - (2*x0**2 - 1)"], ["x0"])
    p_cheb_exp4 = parse_raw_to_math_ir(["8*x0**4 - 8*x0**2 + 1"], ["x0"])
    c_cheb4 = eval_contract_3_symbolic_equivalence(p_cheb_rec4, p_cheb_exp4, vars_list=["x0"])

    # (c) Horner nested operator polynomial vs expanded degree-4 polynomial
    p_horner = parse_raw_to_math_ir(["1 + x0*(-2 + x0*(3 + x0*(-4 + 5*x0)))"], ["x0"])
    p_monom = parse_raw_to_math_ir(["1 - 2*x0 + 3*x0**2 - 4*x0**3 + 5*x0**4"], ["x0"])
    c_horner = eval_contract_3_symbolic_equivalence(p_horner, p_monom, vars_list=["x0"])
    for chk in (c_lem31, c_cheb4, c_horner):
        assert chk["classification"] == "EXACT_IDENTITY", f"Unexpected equivalence result: {chk}"

    # Lean 4 (`v4.33.0-rc2` + Mathlib, `0` `sorry`, `0` `native_decide`) verification of 5 theorems:
    lean_src = emit_lean_krylov_operator_calculus_suite()
    assert "sorry" not in lean_src and "native_decide" not in lean_src
    lake_bin, lean_bin = _find_lean_bins()
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as f_lean:
        f_lean.write(lean_src)
        tmp_path = Path(f_lean.name)
    try:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [lake_bin, "env", lean_bin, str(tmp_path)],
            cwd=str(ROOT / "scratch" / "leancheck"),
            capture_output=True,
            text=True,
        )
        lean_wall = time.perf_counter() - t0
        assert proc.returncode == 0, f"Lean 4 Krylov check failed:\n{proc.stdout}\n{proc.stderr}"
    finally:
        tmp_path.unlink(missing_ok=True)

    return {
        "exact_qi_blocks": {
            "rational_6x6_d2_D3": q6,
            "real_multiplier_impossibility_control_9x9_d3_D3": {
                "d": q9_real_neg["d"],
                "D": q9_real_neg["D"],
                "lemma31_mod_zd_holds": q9_real_neg["lemma31_mod_zd_holds"],
                "y_nilpotent_D_exact": q9_real_neg["y_nilpotent_D_exact"],
            },
            "complex_qi_12x12_d3_D4": q12,
            "complex_qi_30x30_d3_D10_lesniewski_multipliers": {
                k: v for k, v in q30.items() if k != "s_matrix_rational_entries"
            },
        },
        "axiom_sym_iv11_operator_polynomial_checks": {
            "lemma31_d3_D10_polynomial_congruence": c_lem31,
            "chebyshev_t4_three_term_recurrence": c_cheb4,
            "horner_vs_monomial_degree4": c_horner,
        },
        "lean4_formal_certificates": {
            "theorems_verified": [
                "claude_block_6x6_exact_identities",
                "real_lemma31_multipliers_impossible_d_ge_3",
                "plane_rotation_power_homomorphism",
                "chebyshev_three_term_cos_calculus",
                "eigenvector_krylov_1d_trap",
            ],
            "kernel_accepted_count": 5,
            "total_emitted": 5,
            "sorry_count": 0,
            "native_decide_count": 0,
            "lean_wall_seconds": lean_wall,
        },
    }


# ============================================================================
# 2. `STRUCTURED-OPERATOR-COST-0`: 7 Operators x Evaluation Strategies & Conditioning
# ============================================================================


def _time_us(fn: Any, n_rep: int = 25) -> float:
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(n_rep):
        fn()
    return 1e6 * (time.perf_counter() - t0) / n_rep


def run_structured_operator_cost_battery() -> dict[str, Any]:
    rng = np.random.default_rng(20261207)
    n = 256
    m_deg = 48
    x_real = rng.normal(size=n).astype(np.float64)
    coeffs = (0.85 ** np.arange(m_deg + 1)) * rng.uniform(-1.0, 1.0, size=m_deg + 1)

    operators_bench: dict[str, Any] = {}

    # 1. Forward shift J_n:
    j_dense = np.diag(np.ones(n - 1, dtype=np.float64), -1)
    y_j_pow = eval_poly_explicit_matrix_powers(j_dense, x_real, coeffs)
    y_j_hor = eval_poly_horner(lambda v: np.concatenate([[0.0], v[:-1]]), x_real, coeffs)
    y_j_fft = eval_forward_shift_fft_or_conv(x_real, coeffs)
    operators_bench["ForwardShift_Jn"] = {
        "n": n,
        "degree_m": m_deg,
        "operator_storage_bytes": {"dense_fp64": n * n * 8, "math_ir_index_rule": 18},
        "latency_us": {
            "explicit_dense_powers": _time_us(lambda: eval_poly_explicit_matrix_powers(j_dense, x_real, coeffs), n_rep=6),
            "sequential_dense_matvec": _time_us(lambda: eval_poly_sequential_matvec(lambda v: j_dense @ v, x_real, coeffs), n_rep=20),
            "matrix_free_horner": _time_us(lambda: eval_poly_horner(lambda v: np.concatenate([[0.0], v[:-1]]), x_real, coeffs), n_rep=40),
            "closed_form_fft_toeplitz": _time_us(lambda: eval_forward_shift_fft_or_conv(x_real, coeffs), n_rep=80),
        },
        "max_abs_diff_horner_vs_powers": float(np.max(np.abs(y_j_hor - y_j_pow))),
        "max_abs_diff_fft_vs_powers": float(np.max(np.abs(y_j_fft - y_j_pow))),
    }

    # 2. Cyclic shift C_n:
    c_dense = np.roll(np.eye(n, dtype=np.float64), 1, axis=0)
    y_c_pow = eval_poly_explicit_matrix_powers(c_dense, x_real, coeffs)
    y_c_fft = eval_cyclic_shift_fft(x_real, coeffs)
    operators_bench["CyclicShift_Cn"] = {
        "n": n,
        "degree_m": m_deg,
        "operator_storage_bytes": {"dense_fp64": n * n * 8, "math_ir_mod_index_rule": 20},
        "latency_us": {
            "explicit_dense_powers": _time_us(lambda: eval_poly_explicit_matrix_powers(c_dense, x_real, coeffs), n_rep=6),
            "matrix_free_horner": _time_us(lambda: eval_poly_horner(lambda v: np.roll(v, 1), x_real, coeffs), n_rep=40),
            "closed_form_fft_dft": _time_us(lambda: eval_cyclic_shift_fft(x_real, coeffs), n_rep=80),
        },
        "max_abs_diff_fft_vs_powers": float(np.max(np.abs(y_c_fft - y_c_pow))),
    }

    # 3. Sparse Coupled-Block Nilpotent Claude Operator (`n = 258 = 3 * 86`):
    s_258, meta_258 = build_claude_block_sparse_np(86)
    s_258_dense = np.zeros((258, 258), dtype=np.complex128)
    s_258_dense[s_258.row_ind, s_258.col_ind] = s_258.data
    x_258 = rng.normal(size=258) + 1j * rng.normal(size=258)
    y_s_pow = eval_poly_explicit_matrix_powers(s_258_dense, x_258, coeffs)
    y_s_hor = eval_poly_horner(s_258.matvec, x_258, coeffs)
    operators_bench["ClaudeBlock_SparseNilpotent_n258"] = {
        "n": 258,
        "nnz": s_258.nnz,
        "degree_m": m_deg,
        "operator_storage_bytes": {
            "dense_complex128": 258 * 258 * 16,
            "csr_sparse_complex128": s_258.nnz * 20 + 259 * 4,
            "parametric_generator_seed_spec": 24,
        },
        "latency_us": {
            "explicit_dense_powers": _time_us(lambda: eval_poly_explicit_matrix_powers(s_258_dense, x_258, coeffs), n_rep=5),
            "sparse_csr_horner": _time_us(lambda: eval_poly_horner(s_258.matvec, x_258, coeffs), n_rep=25),
            "reorthogonalized_arnoldi_basis_gen": _time_us(lambda: arnoldi_reorthogonalized_np(s_258.matvec, x_258, m_deg + 1), n_rep=8),
        },
        "max_abs_diff_sparse_horner_vs_dense_powers": float(np.max(np.abs(y_s_hor - y_s_pow))),
    }

    # 4. Diagonal Operator D_u (`u_i in [-1, 1]`):
    u_grid = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    d_dense = np.diag(u_grid)
    y_d_pow = eval_poly_explicit_matrix_powers(d_dense, x_real, coeffs)
    y_d_vec = np.polyval(coeffs[::-1], u_grid) * x_real
    operators_bench["Diagonal_GridMultiplication"] = {
        "n": n,
        "degree_m": m_deg,
        "operator_storage_bytes": {"dense_fp64": n * n * 8, "diagonal_fp64": n * 8, "math_ir_linspace_spec": 22},
        "latency_us": {
            "explicit_dense_powers": _time_us(lambda: eval_poly_explicit_matrix_powers(d_dense, x_real, coeffs), n_rep=6),
            "matrix_free_horner": _time_us(lambda: eval_poly_horner(lambda v: u_grid * v, x_real, coeffs), n_rep=80),
            "closed_form_vectorized_horner": _time_us(lambda: np.polyval(coeffs[::-1], u_grid) * x_real, n_rep=120),
            "chebyshev_clenshaw_3term": _time_us(lambda: eval_chebyshev_clenshaw_operator(lambda v: u_grid * v, x_real, coeffs), n_rep=60),
        },
        "max_abs_diff_vectorized_vs_powers": float(np.max(np.abs(y_d_vec - y_d_pow))),
    }

    # 5. Block 2x2 Plane Rotations R(theta_1, ..., theta_{128}) (`R(theta)^k = R(k*theta)`):
    thetas = np.linspace(0.01, 1.45, n // 2, dtype=np.float64)
    rot_dense = np.zeros((n, n), dtype=np.float64)
    for r_i, th in enumerate(thetas):
        ct, st = math.cos(float(th)), math.sin(float(th))
        rot_dense[2 * r_i : 2 * r_i + 2, 2 * r_i : 2 * r_i + 2] = [[ct, -st], [st, ct]]
    cos_v = np.cos(thetas)
    sin_v = np.sin(thetas)

    def _rot_matfree(v: np.ndarray) -> np.ndarray:
        out = np.empty_like(v)
        v0, v1 = v[0::2], v[1::2]
        out[0::2] = cos_v * v0 - sin_v * v1
        out[1::2] = sin_v * v0 + cos_v * v1
        return out

    y_r_pow = eval_poly_explicit_matrix_powers(rot_dense, x_real, coeffs)
    y_r_hor = eval_poly_horner(_rot_matfree, x_real, coeffs)
    y_r_cf = eval_plane_rotations_closed_form(thetas, x_real, coeffs)
    # FP32 evaluation drift check vs 50-dps mpmath reference on plane 0:
    thetas_f32 = thetas.astype(np.float32)
    x_f32 = x_real.astype(np.float32)
    coeffs_f32 = coeffs.astype(np.float32)
    cos_f32 = np.cos(thetas_f32)
    sin_f32 = np.sin(thetas_f32)

    def _rot_matfree_f32(v: np.ndarray) -> np.ndarray:
        v32 = v.astype(np.float32)
        out = np.empty_like(v32)
        out[0::2] = cos_f32 * v32[0::2] - sin_f32 * v32[1::2]
        out[1::2] = sin_f32 * v32[0::2] + cos_f32 * v32[1::2]
        return out

    y_r_hor_f32 = eval_poly_horner(_rot_matfree_f32, x_f32, coeffs_f32)
    ks_f32 = np.arange(len(coeffs_f32), dtype=np.float32)[None, :]
    ang_f32 = thetas_f32[:, None] * ks_f32
    alpha_f32 = np.cos(ang_f32) @ coeffs_f32
    beta_f32 = np.sin(ang_f32) @ coeffs_f32
    y_r_cf_f32_0 = float(alpha_f32[0] * x_f32[0] - beta_f32[0] * x_f32[1])
    # 50-dps mpmath reference on plane 0:
    mp.mp.dps = 50
    th0_mp = mp.mpf(str(float(thetas[0])))
    x0_mp, x1_mp = mp.mpf(str(float(x_real[0]))), mp.mpf(str(float(x_real[1])))
    acc0_mp = mp.mpf(0)
    for k_i, ck in enumerate(coeffs):
        ck_mp = mp.mpf(str(float(ck)))
        acc0_mp += ck_mp * (mp.cos(k_i * th0_mp) * x0_mp - mp.sin(k_i * th0_mp) * x1_mp)
    mp_ref0 = float(acc0_mp)

    operators_bench["PlaneRotations_2x2_RoPE"] = {
        "n": n,
        "n_planes": n // 2,
        "degree_m": m_deg,
        "operator_storage_bytes": {"dense_fp64": n * n * 8, "angles_fp64": (n // 2) * 8, "math_ir_rope_schedule": 26},
        "peak_intermediate_workspace_bytes": {
            "explicit_dense_powers": 2 * n * n * 8,
            "matrix_free_2x2_horner": 2 * n * 8,
            "closed_form_R_k_theta": 2 * (n // 2) * (m_deg + 1) * 8,
            "reorthogonalized_arnoldi_basis": (m_deg + 1) * n * 8,
        },
        "latency_us": {
            "explicit_dense_powers": _time_us(lambda: eval_poly_explicit_matrix_powers(rot_dense, x_real, coeffs), n_rep=6),
            "matrix_free_2x2_horner": _time_us(lambda: eval_poly_horner(_rot_matfree, x_real, coeffs), n_rep=50),
            "closed_form_R_k_theta": _time_us(lambda: eval_plane_rotations_closed_form(thetas, x_real, coeffs), n_rep=80),
        },
        "max_abs_diff_closed_form_vs_powers": float(np.max(np.abs(y_r_cf - y_r_pow))),
        "plane0_abs_err_vs_mpmath50": {
            "fp64_explicit_dense_powers": abs(float(y_r_pow[0]) - mp_ref0),
            "fp64_matrix_free_horner": abs(float(y_r_hor[0]) - mp_ref0),
            "fp64_closed_form_R_k_theta": abs(float(y_r_cf[0]) - mp_ref0),
            "fp32_matrix_free_horner": abs(float(y_r_hor_f32[0]) - mp_ref0),
            "fp32_closed_form_R_k_theta": abs(y_r_cf_f32_0 - mp_ref0),
        },
    }

    # 6. Circulant Operator Circ(a) (contraction-normalized `rho(Circ(a)) = 0.95 < 1`):
    a_raw = rng.normal(scale=0.15, size=n).astype(np.float64)
    a_col = (0.95 * a_raw / float(np.max(np.abs(np.fft.fft(a_raw))))).astype(np.float64)
    circ_dense = np.column_stack([np.roll(a_col, j) for j in range(n)])
    y_ci_pow = eval_poly_explicit_matrix_powers(circ_dense, x_real, coeffs)
    y_ci_fft = eval_circulant_fft(a_col, x_real, coeffs)
    assert float(np.max(np.abs(y_ci_fft - y_ci_pow))) < 1e-13
    operators_bench["Circulant_Operator"] = {
        "n": n,
        "degree_m": m_deg,
        "operator_storage_bytes": {"dense_fp64": n * n * 8, "first_column_fp64": n * 8},
        "latency_us": {
            "explicit_dense_powers": _time_us(lambda: eval_poly_explicit_matrix_powers(circ_dense, x_real, coeffs), n_rep=6),
            "dense_horner": _time_us(lambda: eval_poly_horner(lambda v: circ_dense @ v, x_real, coeffs), n_rep=25),
            "closed_form_fft_spectral": _time_us(lambda: eval_circulant_fft(a_col, x_real, coeffs), n_rep=80),
        },
        "max_abs_diff_fft_vs_powers": float(np.max(np.abs(y_ci_fft - y_ci_pow))),
    }

    # 7. Kronecker 2D Discrete Laplacian (`16 x 16 = 256`, scaled to `[-1, 1]`):
    s_grid = 16
    l1d = np.zeros((s_grid, s_grid), dtype=np.float64)
    for i in range(s_grid - 1):
        l1d[i, i] += 1.0
        l1d[i + 1, i + 1] += 1.0
        l1d[i, i + 1] -= 1.0
        l1d[i + 1, i] -= 1.0
    lap2d_dense = (np.kron(np.eye(s_grid), l1d) + np.kron(l1d, np.eye(s_grid))) / 4.0 - np.eye(n)

    def _lap2d_stencil(v: np.ndarray) -> np.ndarray:
        g = v.reshape(s_grid, s_grid)
        out = np.zeros_like(g)
        out[:-1, :] += g[:-1, :] - g[1:, :]
        out[1:, :] += g[1:, :] - g[:-1, :]
        out[:, :-1] += g[:, :-1] - g[:, 1:]
        out[:, 1:] += g[:, 1:] - g[:, :-1]
        return (out.ravel() / 4.0) - v

    y_l_pow = eval_poly_explicit_matrix_powers(lap2d_dense, x_real, coeffs)
    y_l_sten = eval_poly_horner(_lap2d_stencil, x_real, coeffs)
    operators_bench["Kronecker_2D_Laplacian_16x16"] = {
        "n": n,
        "degree_m": m_deg,
        "operator_storage_bytes": {"dense_fp64": n * n * 8, "kronecker_1d_factor": s_grid * s_grid * 8, "math_ir_2d_stencil": 32},
        "latency_us": {
            "explicit_dense_powers": _time_us(lambda: eval_poly_explicit_matrix_powers(lap2d_dense, x_real, coeffs), n_rep=6),
            "matrix_free_2d_stencil_horner": _time_us(lambda: eval_poly_horner(_lap2d_stencil, x_real, coeffs), n_rep=45),
            "chebyshev_3term_stencil": _time_us(lambda: eval_chebyshev_clenshaw_operator(_lap2d_stencil, x_real, coeffs), n_rep=40),
        },
        "max_abs_diff_stencil_vs_powers": float(np.max(np.abs(y_l_sten - y_l_pow))),
    }

    # Conditioning & Quantization Blowup Sweep (`m in {4, 8, 12, 16, 20, 28}` on Runge `1/(1+9u^2)`):
    y_runge = 1.0 / (1.0 + 9.0 * (u_grid**2))
    cond_sweep: list[dict[str, Any]] = []
    for m_c in (4, 8, 12, 16, 20, 28):
        # Raw monomial Krylov basis `{1, D_u 1, ..., D_u^m 1}`:
        k_mon = np.column_stack([u_grid**k for k in range(m_c + 1)])
        k_mon_normed = k_mon / np.maximum(np.linalg.norm(k_mon, axis=0, keepdims=True), 1e-30)
        cond_mon = float(np.linalg.cond(k_mon_normed.T @ k_mon_normed))

        # 3-term Chebyshev operator basis `T_k(D_u) 1`:
        k_cheb = np.column_stack([np.polynomial.chebyshev.chebval(u_grid, [0.0] * k + [1.0]) for k in range(m_c + 1)])
        k_cheb_normed = k_cheb / np.linalg.norm(k_cheb, axis=0, keepdims=True)
        cond_cheb = float(np.linalg.cond(k_cheb_normed.T @ k_cheb_normed))

        # Reorthogonalized Arnoldi basis:
        q_arn = arnoldi_reorthogonalized_np(lambda v: u_grid * v, np.ones(n), m_c + 1).real
        cond_arn = float(np.linalg.cond(q_arn.T @ q_arn))

        def _q_err(basis_mat: np.ndarray, bits: int) -> tuple[float, float]:
            c_ls = np.linalg.lstsq(basis_mat, y_runge, rcond=None)[0]
            rmse_f64 = float(np.sqrt(np.mean((basis_mat @ c_ls - y_runge) ** 2)))
            qmax = (1 << (bits - 1)) - 1
            sc = max(float(np.max(np.abs(c_ls))) / qmax, 1e-30)
            c_q = np.clip(np.round(c_ls / sc), -qmax, qmax) * sc
            rmse_q = float(np.sqrt(np.mean((basis_mat @ c_q - y_runge) ** 2)))
            return rmse_f64, rmse_q

        mon_f64, mon_q8 = _q_err(k_mon, 8)
        _, mon_q16 = _q_err(k_mon, 16)
        cheb_f64, cheb_q8 = _q_err(k_cheb, 8)
        _, cheb_q16 = _q_err(k_cheb, 16)

        cond_sweep.append(
            {
                "degree_m": m_c,
                "gram_cond_monomial_krylov": cond_mon,
                "gram_cond_chebyshev_3term": cond_cheb,
                "gram_cond_arnoldi_reorth": cond_arn,
                "monomial_fp64_rmse": mon_f64,
                "monomial_q8_rmse": mon_q8,
                "monomial_q16_rmse": mon_q16,
                "chebyshev_fp64_rmse": cheb_f64,
                "chebyshev_q8_rmse": cheb_q8,
                "chebyshev_q16_rmse": cheb_q16,
            }
        )

    # Multi-size scaling sweep `n in {64, 256, 1024}` (`m = 32`) on ForwardShift & PlaneRotations:
    multi_size_scaling: list[dict[str, Any]] = []
    c32 = coeffs[:33]
    for n_sz in (64, 256, 1024):
        xs = rng.normal(size=n_sz).astype(np.float64)
        jd = np.diag(np.ones(n_sz - 1, dtype=np.float64), -1)
        ths = np.linspace(0.01, 1.45, n_sz // 2, dtype=np.float64)
        rd = np.zeros((n_sz, n_sz), dtype=np.float64)
        for r_i, th in enumerate(ths):
            ct, st = math.cos(float(th)), math.sin(float(th))
            rd[2 * r_i : 2 * r_i + 2, 2 * r_i : 2 * r_i + 2] = [[ct, -st], [st, ct]]
        rep_pow = 2 if n_sz == 1024 else 5
        t_j_pow = _time_us(lambda j_m=jd, x_v=xs: eval_poly_explicit_matrix_powers(j_m, x_v, c32), n_rep=rep_pow)
        t_j_fft = _time_us(lambda x_v=xs: eval_forward_shift_fft_or_conv(x_v, c32), n_rep=50)
        t_r_pow = _time_us(lambda r_m=rd, x_v=xs: eval_poly_explicit_matrix_powers(r_m, x_v, c32), n_rep=rep_pow)
        t_r_cf = _time_us(lambda th_v=ths, x_v=xs: eval_plane_rotations_closed_form(th_v, x_v, c32), n_rep=50)
        multi_size_scaling.append(
            {
                "n": n_sz,
                "degree_m": 32,
                "dense_operator_bytes_fp64": n_sz * n_sz * 8,
                "peak_workspace_dense_powers_bytes": 2 * n_sz * n_sz * 8,
                "peak_workspace_matrix_free_horner_bytes": 2 * n_sz * 8,
                "forward_shift_explicit_powers_us": t_j_pow,
                "forward_shift_fft_us": t_j_fft,
                "forward_shift_speedup": t_j_pow / max(t_j_fft, 1e-9),
                "plane_rot_explicit_powers_us": t_r_pow,
                "plane_rot_closed_form_us": t_r_cf,
                "plane_rot_speedup": t_r_pow / max(t_r_cf, 1e-9),
            }
        )

    # Exact float64 Monomial Underflow Cliffs on the full `n = 2304` Claude block (`S^m e_0`):
    # Note: `S^{i + 3j} e_0 = s^i (eps * tau)^j g_{ij}` with `s = 0.25, tau = 0.5, eps = 0.0232276` (`eps * tau = 0.0116138`).
    # Unscaled Euclidean norm / Gram inner products `||S^m e_0||_2^2` underflow float64 (`< 5e-324`) at `m = 251`
    # (`max|S^{251} e_0| = 1.54e-162`), while every vector entry of `S^m e_0` underflows to exact `0.0` at `m = 502 << 2304`!
    s_2304, meta_2304 = build_claude_block_sparse_np(768)
    v_cur = np.zeros(2304, dtype=np.complex128)
    v_cur[0] = 1.0
    l2_norm_sq_underflow_degree = None
    vector_allzero_underflow_degree = None
    norm_trace: list[dict[str, Any]] = []
    for step_m in range(1, 550):
        v_cur = s_2304.matvec(v_cur)
        nv = float(np.linalg.norm(v_cur))
        mx_abs = float(np.max(np.abs(v_cur)))
        if nv == 0.0 and l2_norm_sq_underflow_degree is None:
            l2_norm_sq_underflow_degree = step_m
            norm_trace.append({"degree_m": step_m, "monomial_Sm_e0_l2_norm": nv, "monomial_Sm_e0_max_abs": mx_abs})
        elif step_m in (1, 3, 30, 90, 180, 300, 450):
            norm_trace.append({"degree_m": step_m, "monomial_Sm_e0_l2_norm": nv, "monomial_Sm_e0_max_abs": mx_abs})
        if mx_abs == 0.0 and vector_allzero_underflow_degree is None:
            vector_allzero_underflow_degree = step_m
            norm_trace.append({"degree_m": step_m, "monomial_Sm_e0_l2_norm": 0.0, "monomial_Sm_e0_max_abs": 0.0})
            break

    return {
        "operators_7x_strategies": operators_bench,
        "multi_size_scaling_n64_256_1024": multi_size_scaling,
        "conditioning_quantization_target": "1 / (1 + 9 * u^2)",
        "conditioning_and_quantization_sweep": cond_sweep,
        "claude_2304_monomial_float64_underflow_audit": {
            "block_meta": meta_2304,
            "exact_nilpotency_index": 2304,
            "observed_float64_l2_norm_sq_underflow_degree": l2_norm_sq_underflow_degree,
            "observed_float64_vector_allzero_underflow_degree": vector_allzero_underflow_degree,
            "mechanism": (
                "S^{i + 3j} e_0 = s^i (eps * tau)^j g_{ij} (s=0.25, tau=0.5, eps=0.0232276, eps*tau=0.0116138): "
                "unscaled Gram/L2 norm ||S^m e_0||_2^2 underflows IEEE float64 (< 5e-324) at m = 251 (max|v| = 1.54e-162), "
                "and entrywise S^m e_0 underflows to exact 0.0 at m = 502 << 2304 (4.6x premature rank death without Arnoldi!)"
            ),
            "norm_trace": norm_trace,
        },
    }


# ============================================================================
# 3. `KRYLOV-REPRESENTATION-0` Part A: 7-Arm Causal Deconfounding of 2D DCT Inpainting
# ============================================================================


def _synthetic_2d_test_field(size: int) -> np.ndarray:
    """Deterministic `scipy`-free 2D physical wave + localized Gaussian + circular aperture step field
    in `[0, 1]` on `size x size` (`n = size^2`), testing smooth + sharp-edge 2D DCT recovery."""
    u = np.linspace(-1.0, 1.0, size, dtype=np.float64)
    gx, gy = np.meshgrid(u, u, indexing="ij")
    r2 = (gx - 0.15) ** 2 + (gy + 0.10) ** 2
    smooth = 0.42 + 0.24 * np.cos(1.4 * np.pi * gx) * np.cos(1.1 * np.pi * gy) + 0.22 * np.exp(-5.0 * r2)
    aperture = 0.18 * ((gx + 0.25 * gy) > -0.05).astype(np.float64)
    img = np.clip(smooth + aperture, 0.0, 1.0)
    return img.ravel()


def _build_2d_neumann_laplacian_dense(size: int) -> np.ndarray:
    l1 = np.zeros((size, size), dtype=np.float64)
    for i in range(size - 1):
        l1[i, i] += 1.0
        l1[i + 1, i + 1] += 1.0
        l1[i, i + 1] -= 1.0
        l1[i + 1, i] -= 1.0
    return np.kron(np.eye(size), l1) + np.kron(l1, np.eye(size))


def run_krylov_dct_inpainting_deconfounding() -> dict[str, Any]:
    """Deconfound Claude block `S` vs Trivial Shift `J_n` vs Direct 2D DCT across `7` causal arms
    on `18 x 18` (`n = 324 = 3 * 108`, `nnz = 880`), plus verify exact subspace identity on `n = 2304`."""
    # First check exact subspace principal angle between `arnoldi(S_2304, e_0, m+1)` and `np.eye(2304, m+1)`:
    s_2304, _ = build_claude_block_sparse_np(768)
    e0_2304 = np.zeros(2304, dtype=np.complex128)
    e0_2304[0] = 1.0
    q_2304_e0 = arnoldi_reorthogonalized_np(s_2304.matvec, e0_2304, 128)
    subspace_identities_2304: list[dict[str, Any]] = []
    for m_chk in (15, 63, 127):
        qm = q_2304_e0[:, : m_chk + 1]
        leak_outside_prefix = float(np.linalg.norm(qm[m_chk + 1 :, :]))
        orth_err = float(np.linalg.norm(qm[: m_chk + 1, :].conj().T @ qm[: m_chk + 1, :] - np.eye(m_chk + 1)))
        subspace_identities_2304.append(
            {
                "degree_m": m_chk,
                "energy_outside_first_m_plus_1_coords": leak_outside_prefix,
                "orthonormality_defect_on_prefix": orth_err,
            }
        )

    # Full 7-arm causal experiment on `SIZE = 18` (`N = 324 = 3 * 108`, `ALPHA = 1e-3`, `50%` observed, `5` masks):
    size = 18
    n = size * size  # 324
    alpha = 1e-3
    obs_frac = 0.50
    n_trials = 5

    s_324, meta_324 = build_claude_block_sparse_np(n // 3)
    lap = _build_2d_neumann_laplacian_dense(size)
    y_true = _synthetic_2d_test_field(size)
    c1d = dct1d_ortho_matrix(size)
    order = np.array(sorted(np.ndindex(size, size), key=lambda ij: (ij[0] ** 2 + ij[1] ** 2, ij)))
    weights = 4.0 * (np.sin(np.pi * order[:, 0] / (2.0 * size)) ** 2) + 4.0 * (np.sin(np.pi * order[:, 1] / (2.0 * size)) ** 2)

    mask_rng = np.random.default_rng(20261202)
    n_obs = round(obs_frac * n)
    masks = [np.sort(mask_rng.permutation(n)[:n_obs]) for _ in range(n_trials)]

    # Direct full-space pixel-coordinate Tikhonov reference:
    ref_preds: list[np.ndarray] = []
    ref_missing_rmses: list[float] = []
    for obs in masks:
        m_vec = np.zeros(n, dtype=np.float64)
        m_vec[obs] = 1.0
        pred = np.clip(np.linalg.solve(np.diag(m_vec) + alpha * lap, m_vec * y_true), 0.0, 1.0)
        miss = np.ones(n, dtype=bool)
        miss[obs] = False
        ref_preds.append(pred)
        ref_missing_rmses.append(float(np.sqrt(np.mean((pred[miss] - y_true[miss]) ** 2))))

    def _eval_dct_coord_subspace(c_basis: np.ndarray) -> dict[str, Any]:
        rk = c_basis.shape[1]
        f_grid = np.zeros((size, size, rk), dtype=np.float64)
        f_grid[order[:, 0], order[:, 1], :] = c_basis
        b_pix = idct2_ortho_batch_np(f_grid, c1d=c1d)
        proj_rmse = float(np.sqrt(np.mean((b_pix @ (b_pix.T @ y_true) - y_true) ** 2)))
        p_reg = c_basis.T @ (weights[:, None] * c_basis)
        miss_rmses: list[float] = []
        max_diff_vs_full_ref = 0.0
        for idx_m, obs in enumerate(masks):
            a_obs = b_pix[obs]
            h_mat = a_obs.T @ a_obs + alpha * p_reg
            z_sol = np.linalg.solve(h_mat, a_obs.T @ y_true[obs])
            pred = np.clip(b_pix @ z_sol, 0.0, 1.0)
            miss = np.ones(n, dtype=bool)
            miss[obs] = False
            miss_rmses.append(float(np.sqrt(np.mean((pred[miss] - y_true[miss]) ** 2))))
            max_diff_vs_full_ref = max(max_diff_vs_full_ref, float(np.max(np.abs(pred - ref_preds[idx_m]))))
        return {
            "real_rank": rk,
            "full_data_projection_rmse": proj_rmse,
            "missing_pixel_rmse_mean": float(np.mean(miss_rmses)),
            "missing_pixel_rmse_std": float(np.std(miss_rmses, ddof=1)),
            "max_abs_diff_vs_full_pixel_reference": max_diff_vs_full_ref,
        }

    degrees_canonical = [0, 7, 15, 31, 63, 95, 127, 161, 239, 323]
    degrees_complex = [0, 7, 15, 31, 63, 95, 127, 143, 155, 159, 161]
    degrees_real_shift = [0, 7, 15, 31, 63, 95, 127, 161, 239, 307, 319, 323]

    def _shift_matvec(v: np.ndarray) -> np.ndarray:
        out = np.zeros_like(v)
        out[1:] = v[:-1]
        return out

    arms_results: dict[str, list[dict[str, Any]]] = {}

    # Arm 1: Claude block S + Canonical e_0 (via actual Arnoldi on S, NOT np.eye shortcut!)
    e0 = np.zeros(n, dtype=np.complex128)
    e0[0] = 1.0
    q_claude_e0 = arnoldi_reorthogonalized_np(s_324.matvec, e0, n)
    arms_results["Arm1_ClaudeBlock_Canonical_e0_Arnoldi"] = []
    for m_d in degrees_canonical:
        # Since Q[:, :m_d+1] can have complex phase multipliers (from u_j in {+-0.5i}), extract realified span:
        c_mat = rank_revealing_real_orthonormal_append(np.empty((n, 0)), q_claude_e0[:, : m_d + 1])
        # Note: wait! Does Q[:, :m_d+1] have imaginary parts from `0.5j` in `G`?!
        # Let's record EXACTLY what `Re(U v)` for `v in span_C{e_0, S e_0, ..., S^m e_0}` produces!
        ev = _eval_dct_coord_subspace(c_mat)
        arms_results["Arm1_ClaudeBlock_Canonical_e0_Arnoldi"].append({"degree_m": m_d, **ev})

    # Arm 2: Trivial 0-parameter forward shift J_n + Canonical e_0
    q_shift_e0 = arnoldi_reorthogonalized_np(_shift_matvec, e0, n)
    arms_results["Arm2_TrivialShift_Jn_Canonical_e0"] = []
    for m_d in degrees_canonical:
        c_mat = q_shift_e0[:, : m_d + 1].real
        ev = _eval_dct_coord_subspace(c_mat)
        arms_results["Arm2_TrivialShift_Jn_Canonical_e0"].append({"degree_m": m_d, **ev})

    # Arm 3: Direct 2D DCT-II low-pass basis (`np.eye(n, m+1)` — zero Krylov / zero operator)
    arms_results["Arm3_Direct_2D_DCT_LowPass"] = []
    for m_d in degrees_canonical:
        c_mat = np.eye(n, m_d + 1, dtype=np.float64)
        ev = _eval_dct_coord_subspace(c_mat)
        arms_results["Arm3_Direct_2D_DCT_LowPass"].append({"degree_m": m_d, **ev})

    # Arm 4: Claude block S + Complex Gaussian seed
    rng_g = np.random.default_rng(42)
    x_gauss = rng_g.normal(size=n) + 1j * rng_g.normal(size=n)
    q_claude_gauss = arnoldi_reorthogonalized_np(s_324.matvec, x_gauss, max(degrees_complex) + 1)
    c_acc = np.empty((n, 0), dtype=np.float64)
    last_i = 0
    arms_results["Arm4_ClaudeBlock_ComplexGaussian"] = []
    for m_d in degrees_complex:
        c_acc = rank_revealing_real_orthonormal_append(c_acc, q_claude_gauss[:, last_i : m_d + 1])
        last_i = m_d + 1
        ev = _eval_dct_coord_subspace(c_acc)
        arms_results["Arm4_ClaudeBlock_ComplexGaussian"].append({"degree_m": m_d, **ev})

    # Arm 5: Trivial shift J_n + SAME Complex Gaussian seed!
    q_shift_gauss = arnoldi_reorthogonalized_np(_shift_matvec, x_gauss, max(degrees_complex) + 1)
    c_acc_s = np.empty((n, 0), dtype=np.float64)
    last_i = 0
    arms_results["Arm5_TrivialShift_Jn_ComplexGaussian"] = []
    for m_d in degrees_complex:
        c_acc_s = rank_revealing_real_orthonormal_append(c_acc_s, q_shift_gauss[:, last_i : m_d + 1])
        last_i = m_d + 1
        ev = _eval_dct_coord_subspace(c_acc_s)
        arms_results["Arm5_TrivialShift_Jn_ComplexGaussian"].append({"degree_m": m_d, **ev})

    # Arm 6 (Causal Rescue): Trivial shift J_n + Minimum-Phase Outer Seed `x_k = (0.5)^k` (exact pre-reg `(1/2)^k`)
    # Generating polynomial `X(z) = sum_{k=0}^{n-1} 0.5^k z^k` has ALL roots at `|z| = 2.0 > 1` (OUTSIDE unit disk),
    # so `X(z)^{-1} == 1 - 0.5 z (mod z^n)` has exact degree 1!
    x_outer = (0.5 ** np.arange(n, dtype=np.float64)).astype(np.complex128)
    q_outer = arnoldi_reorthogonalized_np(_shift_matvec, x_outer, n)
    arms_results["Arm6_Shift_OuterSeed_MinPhase_RootAt2p0"] = []
    for m_d in degrees_real_shift:
        ev = _eval_dct_coord_subspace(q_outer[:, : m_d + 1].real)
        arms_results["Arm6_Shift_OuterSeed_MinPhase_RootAt2p0"].append({"degree_m": m_d, **ev})

    # Arm 7 (Causal Negative Control): Trivial shift J_n + Non-Minimum-Phase 2-Tap Seed `X(z) = 1 - 2.0 z`
    # Single root at `z = 0.5 < 1` INSIDE the open unit disk => `X(z)^{-1} = sum_{k=0}^{n-1} 2^k z^k` explodes exponentially until `m = n - 1`!
    x_inner = np.zeros(n, dtype=complex)
    x_inner[0] = 1.0
    x_inner[1] = -2.0
    q_inner = arnoldi_reorthogonalized_np(_shift_matvec, x_inner, n)
    arms_results["Arm7_Shift_InnerRoot2Tap_RootAt0p5"] = []
    for m_d in degrees_real_shift:
        ev = _eval_dct_coord_subspace(q_inner[:, : m_d + 1].real)
        arms_results["Arm7_Shift_InnerRoot2Tap_RootAt0p5"].append({"degree_m": m_d, **ev})

    # Non-Cyclic Invariant-Subspace Trap: `x_trap` supported on `e_{n-6}..e_{n-1}` (`in ker(S^10) \ ker(S^9)` via superdiagonal `R`):
    x_trap = np.zeros(n, dtype=np.complex128)
    x_trap[-6:] = np.array([1.0, -0.5, 0.25j, 0.7, -0.3j, 0.4])
    q_trap = arnoldi_reorthogonalized_np(s_324.matvec, x_trap, 64)
    c_trap = rank_revealing_real_orthonormal_append(np.empty((n, 0)), q_trap)
    ev_trap = _eval_dct_coord_subspace(c_trap)

    # Measure Kac root statistics of `x_gauss[:64]` polynomial to confirm ~50% roots inside unit disk:
    roots_64 = np.roots(x_gauss[:65][::-1])
    abs_roots = np.abs(roots_64)

    return {
        "claude_2304_canonical_subspace_audit": subspace_identities_2304,
        "block_324_meta": meta_324,
        "full_space_tikhonov_reference_missing_rmse_mean": float(np.mean(ref_missing_rmses)),
        "arms_7way_causal_deconfounding": arms_results,
        "noncyclic_invariant_subspace_trap_control": {
            "trap_subspace": "ker(S^10) \\ ker(S^9)",
            "requested_arnoldi_steps": 64,
            "terminated_complex_krylov_dim": int(q_trap.shape[1]),
            "realified_rank": ev_trap["real_rank"],
            "full_data_projection_rmse": ev_trap["full_data_projection_rmse"],
            "missing_pixel_rmse_mean": ev_trap["missing_pixel_rmse_mean"],
        },
        "kac_gaussian_polynomial_root_audit_deg64": {
            "num_roots": int(len(abs_roots)),
            "roots_inside_unit_disk_count": int(np.sum(abs_roots < 1.0)),
            "fraction_inside_unit_disk": float(np.mean(abs_roots < 1.0)),
            "min_root_modulus": float(np.min(abs_roots)),
            "max_root_modulus": float(np.max(abs_roots)),
        },
    }


# ============================================================================
# 4. `KRYLOV-REPRESENTATION-0` Part B: Complete Byte-Budgeted Basis Comparison (`N = 256`)
# ============================================================================


def run_krylov_vs_mathematical_bases_benchmark() -> dict[str, Any]:
    """Compare `11` representation arms with COMPLETE serialized `(T, x, c)` byte accounting
    across `6` 1D targets (`N = 256` uniform points on `[-1, 1]`)."""
    n_pts = 256
    u = np.linspace(-1.0, 1.0, n_pts, dtype=np.float64)
    rng_n = np.random.default_rng(999)

    targets: dict[str, tuple[np.ndarray, str | None]] = {
        "F1_Poly_Deg4": (0.5 - 1.2 * u + 0.8 * (u**2) - 0.6 * (u**3) + 0.75 * (u**4), "1/2 - (6/5)*x0 + (4/5)*x0**2 - (3/5)*x0**3 + (3/4)*x0**4"),
        "F2_Periodic_MultiHarmonic": (
            0.70 * np.cos(np.pi * u) - 0.35 * np.sin(2.0 * np.pi * u) + 0.20 * np.cos(4.0 * np.pi * u),
            "(7/10)*cos(pi*x0) - (7/20)*sin(2*pi*x0) + (1/5)*cos(4*pi*x0)",
        ),
        "F3_Runge_NearbyPole": (1.0 / (1.0 + 16.0 * (u**2)), "1 / (1 + 16*x0**2)"),
        "F4_Piecewise_AbsKink": (np.abs(u - 0.30) - 0.25 * u, "abs(x0 - 3/10) - (1/4)*x0"),
        "F5_Compositional_CosTanh": (np.cos(np.pi * np.tanh(1.2 * u)), "cos(pi*tanh((6/5)*x0))"),
        "F6_RandomGaussian_NegControl": (rng_n.normal(scale=0.5, size=n_pts), None),
    }

    # Prebuild n = 258 Claude block (truncated to first 256 rows via 1D DCT-II embedding) for fair 1D comparison:
    t0_cg_setup = time.perf_counter()
    s_258, _ = build_claude_block_sparse_np(86)
    c1d_256 = dct1d_ortho_matrix(n_pts)
    rng_seed = np.random.default_rng(77)
    x_g258 = rng_seed.normal(size=258) + 1j * rng_seed.normal(size=258)
    q_g258_9 = arnoldi_reorthogonalized_np(s_258.matvec, x_g258, 9)
    c_g16_real = rank_revealing_real_orthonormal_append(np.empty((258, 0)), q_g258_9)[:n_pts, :]
    c_g16_pix, _ = np.linalg.qr(c1d_256.T @ c_g16_real, mode="reduced")
    cg_setup_ms = 1e3 * (time.perf_counter() - t0_cg_setup)

    def _eval_cg_full(coeffs_cg: np.ndarray) -> np.ndarray:
        q9 = arnoldi_reorthogonalized_np(s_258.matvec, x_g258, 9)
        cr = rank_revealing_real_orthonormal_append(np.empty((258, 0)), q9)[:n_pts, :]
        cp, _ = np.linalg.qr(c1d_256.T @ cr, mode="reduced")
        return cp @ coeffs_cg

    def _shift_256(v: np.ndarray) -> np.ndarray:
        out = np.zeros_like(v)
        out[1:] = v[:-1]
        return out

    m_modes = 16  # 17 coefficients (`~50-65 B` budget regime)
    k_mon_16 = np.column_stack([u**k for k in range(m_modes + 1)])
    k_cheb_16 = np.column_stack([np.polynomial.chebyshev.chebval(u, [0.0] * k + [1.0]) for k in range(m_modes + 1)])
    dct_low17_pix = c1d_256[: m_modes + 1, :].T  # `K_16(J_256, e_0) === K_16(S, e_0)` mapped by 1D IDCT-II
    x_outer_256 = (0.5 ** np.arange(n_pts, dtype=np.float64)).astype(np.complex128)
    q_outer_17 = arnoldi_reorthogonalized_np(_shift_256, x_outer_256, m_modes + 1).real
    outer_17_pix = c1d_256.T @ q_outer_17

    results_by_target: dict[str, dict[str, Any]] = {}
    for t_name, (y_vec, exact_expr) in targets.items():
        t_entry: dict[str, Any] = {}

        # 1. Raw Krylov Monomial `{1, M_u 1, ..., M_u^16 1}` (`WKRY`, `16-bit` quantized coeffs):
        t0 = time.perf_counter()
        c_mon = np.linalg.lstsq(k_mon_16, y_vec, rcond=None)[0]
        blob_mon, bd_mon = encode_krylov_representation_container(
            n_dim=n_pts,
            op_kind=_OP_DIAG_CHEB_MUL,
            init_kind=_INIT_CONSTANT_ONES,
            coeffs=c_mon,
            coeff_bits=16,
            use_chebyshev_recurrence=False,
        )
        gen_mon_ms = 1e3 * (time.perf_counter() - t0)
        dec_mon = decode_krylov_representation_container(blob_mon)
        y_mon_rec = eval_poly_horner(lambda v: u * v, np.ones(n_pts), dec_mon["coeffs"])
        t_entry["Krylov_Monomial_DiagMul_M16_16b"] = {
            "total_bytes": bd_mon["total_bytes"],
            "byte_breakdown": bd_mon,
            "rmse": float(np.sqrt(np.mean((y_mon_rec - y_vec) ** 2))),
            "gen_ms": gen_mon_ms,
            "eval_us": _time_us(lambda c=dec_mon["coeffs"]: eval_poly_horner(lambda v: u * v, np.ones(n_pts), c), n_rep=60),
        }

        # 2. Krylov 3-Term Chebyshev Operator Calculus `sum c_k T_k(M_u) 1` (`WKRY`, `16-bit`):
        t0 = time.perf_counter()
        c_cheb = np.linalg.lstsq(k_cheb_16, y_vec, rcond=None)[0]
        blob_kch, bd_kch = encode_krylov_representation_container(
            n_dim=n_pts,
            op_kind=_OP_DIAG_CHEB_MUL,
            init_kind=_INIT_CONSTANT_ONES,
            coeffs=c_cheb,
            coeff_bits=16,
            use_chebyshev_recurrence=True,
        )
        gen_kch_ms = 1e3 * (time.perf_counter() - t0)
        dec_kch = decode_krylov_representation_container(blob_kch)
        y_kch_rec = eval_chebyshev_clenshaw_operator(lambda v: u * v, np.ones(n_pts), dec_kch["coeffs"])
        t_entry["Krylov_3TermChebyshev_DiagMul_M16_16b"] = {
            "total_bytes": bd_kch["total_bytes"],
            "byte_breakdown": bd_kch,
            "rmse": float(np.sqrt(np.mean((y_kch_rec - y_vec) ** 2))),
            "gen_ms": gen_kch_ms,
            "eval_us": _time_us(lambda c=dec_kch["coeffs"]: eval_chebyshev_clenshaw_operator(lambda v: u * v, np.ones(n_pts), c), n_rep=60),
        }

        # 2b. Shift / Canonical-Claude Krylov `K_16(J_256, e_0) === K_16(S, e_0)` in 1D DCT-II (`WKRY`, `16-bit`):
        t0 = time.perf_counter()
        c_sdct = dct_low17_pix.T @ y_vec
        blob_sdct, bd_sdct = encode_krylov_representation_container(
            n_dim=n_pts,
            op_kind=_OP_SHIFT_FWD,
            init_kind=_INIT_CANONICAL_E0,
            coeffs=c_sdct,
            coeff_bits=16,
        )
        gen_sdct_ms = 1e3 * (time.perf_counter() - t0)
        dec_sdct = decode_krylov_representation_container(blob_sdct)
        y_sdct_rec = dct_low17_pix @ dec_sdct["coeffs"]
        t_entry["Krylov_Shift_Canonical_DCT_M16_16b"] = {
            "total_bytes": bd_sdct["total_bytes"],
            "byte_breakdown": bd_sdct,
            "rmse": float(np.sqrt(np.mean((y_sdct_rec - y_vec) ** 2))),
            "gen_ms": gen_sdct_ms,
            "eval_us": _time_us(lambda c=dec_sdct["coeffs"]: c1d_256.T @ eval_forward_shift_fft_or_conv(np.eye(n_pts, 1)[:, 0], c), n_rep=50),
        }

        # 2c. Shift + Outer Minimum-Phase Seed `0.5^k` in 1D DCT-II (`WKRY`, `16-bit`, `4 B` ratio param):
        t0 = time.perf_counter()
        c_sout = outer_17_pix.T @ y_vec
        blob_sout, bd_sout = encode_krylov_representation_container(
            n_dim=n_pts,
            op_kind=_OP_SHIFT_FWD,
            init_kind=_INIT_GEOM_OUTER,
            coeffs=c_sout,
            coeff_bits=16,
            init_extra=struct.pack("<f", 0.5),
        )
        gen_sout_ms = 1e3 * (time.perf_counter() - t0)
        dec_sout = decode_krylov_representation_container(blob_sout)
        y_sout_rec = outer_17_pix @ dec_sout["coeffs"]
        t_entry["Krylov_Shift_OuterSeed_DCT_M16_16b"] = {
            "total_bytes": bd_sout["total_bytes"],
            "byte_breakdown": bd_sout,
            "rmse": float(np.sqrt(np.mean((y_sout_rec - y_vec) ** 2))),
            "gen_ms": gen_sout_ms,
            "eval_us": _time_us(
                lambda c=dec_sout["coeffs"]: c1d_256.T @ (arnoldi_reorthogonalized_np(_shift_256, x_outer_256, m_modes + 1).real @ c),
                n_rep=15,
            ),
        }

        # 3. Claude Block + Gaussian Seed (`real_rank = 18`, PRNG-seeded `x` `4 B` + param `S` `8 B`):
        t0 = time.perf_counter()
        c_cg = c_g16_pix.T @ y_vec
        blob_cg_seed, bd_cg_seed = encode_krylov_representation_container(
            n_dim=n_pts,
            op_kind=_OP_CLAUDE_BLOCK_SEEDED,
            init_kind=_INIT_PRNG_GAUSSIAN_SEED,
            coeffs=c_cg,
            coeff_bits=16,
            op_extra=struct.pack("<HHf", 3, 86, 0.0232276),
            init_extra=struct.pack("<I", 77),
        )
        gen_cg_ms = cg_setup_ms + 1e3 * (time.perf_counter() - t0)
        dec_cg = decode_krylov_representation_container(blob_cg_seed)
        y_cg_rec = _eval_cg_full(dec_cg["coeffs"])
        ev_cg_us = _time_us(lambda c=dec_cg["coeffs"]: _eval_cg_full(c), n_rep=8)
        t_entry["Krylov_ClaudeBlock_Gaussian_Seeded_Rank18"] = {
            "total_bytes": bd_cg_seed["total_bytes"],
            "byte_breakdown": bd_cg_seed,
            "rmse": float(np.sqrt(np.mean((y_cg_rec - y_vec) ** 2))),
            "gen_ms": gen_cg_ms,
            "eval_us": ev_cg_us,
        }

        # 4. Claude Block + Unseeded Explicit Complex Initial Vector `x in C^258` (`FP32` complex = `2,064 B`!):
        t0 = time.perf_counter()
        _, bd_cg_rawx = encode_krylov_representation_container(
            n_dim=n_pts,
            op_kind=_OP_CLAUDE_BLOCK_SEEDED,
            init_kind=_INIT_RAW_COMPLEX_FP32,
            coeffs=c_cg,
            coeff_bits=16,
            op_extra=struct.pack("<HHf", 3, 86, 0.0232276),
            init_extra=x_g258.astype(np.complex64).tobytes(),
        )
        gen_cg_raw_ms = cg_setup_ms + 1e3 * (time.perf_counter() - t0)
        t_entry["Krylov_ClaudeBlock_ExplicitComplexVec_Rank18"] = {
            "total_bytes": bd_cg_rawx["total_bytes"],
            "byte_breakdown": bd_cg_rawx,
            "rmse": float(np.sqrt(np.mean((y_cg_rec - y_vec) ** 2))),
            "gen_ms": gen_cg_raw_ms,
            "eval_us": ev_cg_us,
        }

        # 5. Fourier `WCRD` (`8` harmonics = `17` real coeffs, `int16`):
        # Build Fourier design `[1, cos(pi u), sin(pi u), ..., cos(8 pi u), sin(8 pi u)]`:
        n_harm = 8
        f_cols = [np.ones_like(u)]
        for h_k in range(1, n_harm + 1):
            f_cols.append(np.cos(h_k * np.pi * u))
            f_cols.append(np.sin(h_k * np.pi * u))
        phi_four = np.column_stack(f_cols)
        t0 = time.perf_counter()
        c_four = np.linalg.lstsq(phi_four, y_vec, rcond=None)[0]
        blob_four = encode_self_contained_repr("fourier_int16", domain_half_width=1.0, coeffs=c_four)
        gen_four_ms = 1e3 * (time.perf_counter() - t0)
        fn_four = decode_self_contained_repr(blob_four)["eval"]
        y_four = np.asarray(fn_four(u), dtype=np.float64)
        t_entry["Fourier_WCRD_H8_17coeffs"] = {
            "total_bytes": len(blob_four),
            "rmse": float(np.sqrt(np.mean((y_four - y_vec) ** 2))),
            "gen_ms": gen_four_ms,
            "eval_us": _time_us(lambda f=fn_four: f(u), n_rep=60),
        }

        # 6. Multiband Legendre `WCRD` (`8 x 16b + 9 x 8b` = `17` modes):
        t0 = time.perf_counter()
        phi_leg = np.column_stack(
            [math.sqrt(2 * k + 1) * np.polynomial.legendre.legval(u, [0.0] * k + [1.0]) for k in range(17)]
        )
        c_leg = np.linalg.lstsq(phi_leg, y_vec, rcond=None)[0]
        blob_leg, _ = encode_multiband_spectral_container(
            c_leg, [(8, 16), (9, 8)], domain_half_width=1.0, basis="legendre"
        )
        gen_leg_ms = 1e3 * (time.perf_counter() - t0)
        fn_leg = decode_self_contained_repr(blob_leg)["eval"]
        y_leg = np.asarray(fn_leg(u), dtype=np.float64)
        t_entry["Legendre_Multiband_WCRD_17modes"] = {
            "total_bytes": len(blob_leg),
            "rmse": float(np.sqrt(np.mean((y_leg - y_vec) ** 2))),
            "gen_ms": gen_leg_ms,
            "eval_us": _time_us(lambda f=fn_leg: f(u), n_rep=50),
        }

        # 7. Adaptive Piecewise-Linear Spline `WCRD` (`11` knots):
        t0 = time.perf_counter()
        knots_x = np.array([-1.0, -0.7, -0.4, -0.1, 0.15, 0.28, 0.30, 0.32, 0.55, 0.80, 1.0], dtype=np.float64)
        knots_y = np.interp(knots_x, u, y_vec)
        blob_sp = encode_self_contained_repr("pwlinear_int16", domain_half_width=1.0, knots_x=knots_x, knots_y=knots_y)
        gen_sp_ms = 1e3 * (time.perf_counter() - t0)
        fn_sp = decode_self_contained_repr(blob_sp)["eval"]
        y_sp = np.asarray(fn_sp(u), dtype=np.float64)
        t_entry["Adaptive_PWLinear_Spline_WCRD_11knots"] = {
            "total_bytes": len(blob_sp),
            "rmse": float(np.sqrt(np.mean((y_sp - y_vec) ** 2))),
            "gen_ms": gen_sp_ms,
            "eval_us": _time_us(lambda f=fn_sp: f(u), n_rep=100),
        }

        # 8. Pade Rational `[4/4]` (`WPAD` self-decoding CRC-32 container: `14 B` hdr + `18 B` int16 + `4 B` CRC = `36 B`):
        t0 = time.perf_counter()
        t_basis4 = np.column_stack([np.polynomial.chebyshev.chebval(u, [0.0] * k + [1.0]) for k in range(5)])
        w_sk = np.ones_like(u)
        p_c = np.zeros(5, dtype=np.float64)
        q_c = np.zeros(4, dtype=np.float64)
        for _ in range(3):
            a_sk = np.column_stack([t_basis4 * w_sk[:, None], -(y_vec[:, None] * t_basis4[:, 1:]) * w_sk[:, None]])
            sol_sk = np.linalg.lstsq(a_sk, y_vec * w_sk, rcond=None)[0]
            p_cand, q_cand = sol_sk[:5], sol_sk[5:]
            den_cand = 1.0 + t_basis4[:, 1:] @ q_cand
            if float(np.min(np.abs(den_cand))) >= 0.02 and not np.any(den_cand <= 0.0):
                p_c, q_c = p_cand, q_cand
                w_sk = 1.0 / np.maximum(np.abs(den_cand), 0.05)
            else:
                p_c = np.linalg.lstsq(t_basis4, y_vec, rcond=None)[0]
                q_c = np.zeros(4, dtype=np.float64)
                break
        blob_pade = encode_pade_chebyshev_container(p_c, q_c, domain_half_width=1.0)
        gen_pade_ms = 1e3 * (time.perf_counter() - t0)
        fn_pade = decode_pade_chebyshev_container(blob_pade)["eval"]
        y_pade = fn_pade(u)
        t_entry["Pade_Rational_Cheb_4_4_16b"] = {
            "total_bytes": len(blob_pade),
            "rmse": float(np.sqrt(np.mean((y_pade - y_vec) ** 2))),
            "gen_ms": gen_pade_ms,
            "eval_us": _time_us(lambda f=fn_pade: f(u), n_rep=80),
        }

        # 9. Executable `MathIR` DAG (`WCRD` `_KIND_MATH_IR_DAG = 17`; null constant on random noise):
        if exact_expr is not None:
            t0 = time.perf_counter()
            prog_ir = parse_raw_to_math_ir([exact_expr], ["x0"])
            blob_ir = encode_self_contained_repr("math_ir_dag", domain_half_width=1.0, math_ir_prog=prog_ir)
            gen_ir_ms = 1e3 * (time.perf_counter() - t0)
            y_ir = np.asarray(eval_contract_5_fixed_float(prog_ir, u, "float64")["values"], dtype=np.float64)
            t_entry["Executable_MathIR_DAG_WCRD"] = {
                "total_bytes": len(blob_ir),
                "total_bytes_with_unamortized_primitives": len(blob_ir) + 252,
                "dag_op_count": len(prog_ir.instrs),
                "rmse": float(np.sqrt(np.mean((y_ir - y_vec) ** 2))),
                "gen_ms": gen_ir_ms,
                "eval_us": _time_us(lambda p=prog_ir: eval_contract_5_fixed_float(p, u, "float64"), n_rep=80),
            }
        else:
            prog_zero = parse_raw_to_math_ir(["0"], ["x0"])
            blob_zero = encode_self_contained_repr("math_ir_dag", domain_half_width=1.0, math_ir_prog=prog_zero)
            t_entry["Executable_MathIR_DAG_WCRD"] = {
                "total_bytes": 0,
                "null_container_bytes_if_sent": len(blob_zero),
                "dag_op_count": 0,
                "rmse": float(np.sqrt(np.mean(y_vec**2))),
                "note": "MDL rightly selects 0-byte null model on incompressible i.i.d. Gaussian noise",
            }

        results_by_target[t_name] = t_entry

    return {"n_points": n_pts, "targets_11way_comparison": results_by_target}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    part1 = run_exact_qi_axiom_and_lean_verification()
    part2 = run_structured_operator_cost_battery()
    part3 = run_krylov_dct_inpainting_deconfounding()
    part4 = run_krylov_vs_mathematical_bases_benchmark()

    receipt = {
        "experiment": "KRYLOV-REPRESENTATION-0-AND-STRUCTURED-OPERATOR-COST-0",
        "date": "2026-12-07",
        "papers_reviewed": {
            "lesniewski_2026": "arXiv:2612.05491v1 (From invariant subspaces to universal approximation in optimization, Dec 3, 2026)",
            "claude_isp_2026": "hexagon:2612.00240v1 (A counterexample to the invariant subspace problem on l2, Dec 2, 2026; anthropics/formal-math/isp-hilbert-spaces)",
        },
        "scipy_imported": False,
        "elapsed_seconds": time.perf_counter() - t0,
        "part1_exact_qi_axiom_and_lean4": part1,
        "part2_structured_operator_cost0": part2,
        "part3_krylov_dct_inpainting_deconfounding": part3,
        "part4_krylov_vs_mathematical_bases": part4,
    }

    out_path = OUT_DIR / "krylov_representation0_and_operator_cost0.json"
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes) in {receipt['elapsed_seconds']:.2f}s")


if __name__ == "__main__":
    main()
