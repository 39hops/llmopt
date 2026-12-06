#!/usr/bin/env python3
"""Study A (2026-12-06): Report-Challenge Verification (§1), Certified Epsilon-Approximate
Network Reduction (`EPSILON-REDUCTION-CERT-1`, §2), Lean 4 `RootSum` Algebraic-Trace
Certificates (`LEAN-ROOTSUM-TRACE-0`, §9), and `MARC v2` / `MARB v2.4` Symbolic CSE (§11).

Outputs compact JSON receipt to `logs/research_2026_12_06/epsilon_reduction_and_rootsum_lean.json`.
"""
from __future__ import annotations

from fractions import Fraction
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

AXIOM_BUILD = Path(os.environ.get("AXIOM_BUILD_DIR", str(REPO.parent / "axiom" / "build-rel")))
if AXIOM_BUILD.exists() and str(AXIOM_BUILD) not in sys.path:
    sys.path.insert(0, str(AXIOM_BUILD))

import axiom_sym as ax  # noqa: E402

from llmopt.equivalence_formal import (  # noqa: E402
    RationalLinearMLP,
    Verdict,
)
from llmopt.rootsum_lean import (  # noqa: E402
    build_rootsum_lean_certificate,
    lean_rootsum_trace_prelude,
)
from llmopt.weightspace.reduction import (  # noqa: E402
    TanhMLP1D,
    collapse_and_factor_rational_linear_mlp,
    decode_self_contained_repr,
    enclose_tanh_sup_diff_iv,
    encode_self_contained_repr,
    lean_tanh_lipschitz_prelude,
    propagate_multilayer_tanh_lipschitz_bounds,
    reduce_tanh_mlp_epsilon_certified,
    reduce_tanh_mlp_exact,
    verify_tanh_1d_difference_iv,
)

LEANCHECK_DIR = REPO / "scratch" / "leancheck"


def _spearman_midrank(x: np.ndarray, y: np.ndarray) -> float:
    def _rank(v: np.ndarray) -> np.ndarray:
        a = np.asarray(v, dtype=np.float64)
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty(len(a), dtype=np.float64)
        i = 0
        while i < len(a):
            j = i
            while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
                j += 1
            ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return ranks

    rx = _rank(x) - np.mean(_rank(x))
    ry = _rank(y) - np.mean(_rank(y))
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1e-15 else 0.0


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    ax_ = np.asarray(x, dtype=np.float64) - np.mean(x)
    ay_ = np.asarray(y, dtype=np.float64) - np.mean(y)
    denom = float(np.linalg.norm(ax_) * np.linalg.norm(ay_))
    return float(np.dot(ax_, ay_) / denom) if denom > 1e-15 else 0.0


def _find_lake() -> str:
    tc = (LEANCHECK_DIR / "lean-toolchain").read_text().strip()
    slug = tc.replace("/", "--").replace(":", "---")
    cand = Path.home() / ".elan" / "toolchains" / slug / "bin" / "lake"
    return str(cand) if cand.exists() else "lake"


def _verify_lean4_source(lean_src: str) -> dict[str, Any]:
    code_no_comments = "\n".join(line.split("--")[0] for line in lean_src.splitlines())
    assert "sorry" not in code_no_comments.lower(), "Forbidden `sorry` in Lean source!"
    assert "native_decide" not in code_no_comments, "Forbidden `native_decide` in Lean source!"
    lake_bin = _find_lake()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".lean", dir=str(LEANCHECK_DIR), delete=False) as tf:
        tf.write(lean_src)
        tmp_path = Path(tf.name)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [lake_bin, "env", "lean", str(tmp_path)],
            cwd=str(LEANCHECK_DIR),
            capture_output=True,
            text=True,
            timeout=180.0,
        )
        elapsed = time.perf_counter() - t0
        return {
            "accepted": proc.returncode == 0,
            "returncode": proc.returncode,
            "elapsed_s": round(elapsed, 4),
            "stdout": proc.stdout.strip()[:600],
            "stderr": proc.stderr.strip()[:600],
            "zero_sorry_verified": True,
            "zero_native_decide_verified": True,
        }
    finally:
        tmp_path.unlink(missing_ok=True)


def _fork_sympy_verify_rootsum(integrand_str: str, rootsum_expr_str: str, timeout_s: float = 15.0) -> dict[str, Any]:
    """Subprocess-isolated (`Popen` + `SIGKILL` timeout) SymPy companion-matrix verifier."""
    helper = r"""
import json, sys
import sympy as sp
from sympy.polys.matrices import DomainMatrix

integrand_s, cand_s = sys.argv[1], sys.argv[2]
x = sp.Symbol("x")
_t = sp.Symbol("_t")
ing = sp.sympify(integrand_s, locals={"x": x})
K = sp.QQ[x]

def _eval_poly_at_mat(poly_t, mat_c, dm_eye):
    deg = poly_t.degree()
    if deg < 0:
        return DomainMatrix.zeros(mat_c.shape, K)
    res = dm_eye.scalarmul(K.from_sympy(sp.expand(poly_t.nth(deg))))
    for k in range(deg - 1, -1, -1):
        res = res * mat_c + dm_eye.scalarmul(K.from_sympy(sp.expand(poly_t.nth(k))))
    return res

def _rootsum_deriv(r_expr, t_sym, body_expr):
    r_poly = sp.Poly(r_expr, t_sym, domain="QQ").monic()
    d = r_poly.degree()
    rows = [[K.zero] * d for _ in range(d)]
    for i in range(1, d):
        rows[i][i - 1] = K.one
    for i in range(d):
        rows[i][d - 1] = K.from_sympy(-r_poly.nth(i))
    C = DomainMatrix(rows, (d, d), K)
    I_d = DomainMatrix.eye(d, K)
    d_body = sp.together(sp.diff(body_expr, x))
    num_e, den_e = sp.fraction(d_body)
    p_num = sp.Poly(sp.expand(num_e), t_sym, domain=sp.QQ[x])
    p_den = sp.Poly(sp.expand(den_e), t_sym, domain=sp.QQ[x])
    m_num = _eval_poly_at_mat(p_num, C, I_d)
    m_den = _eval_poly_at_mat(p_den, C, I_d)
    adj_d, det_d = m_den.inv_den()
    prod = m_num * adj_d
    tr = K.zero
    for i in range(d):
        tr = tr + prod[i, i].element
    return sp.cancel(K.to_sympy(tr) / K.to_sympy(det_d))

class _RS(sp.Function):
    pass

parsed = sp.sympify(cand_s, locals={"x": x, "_t": _t, "RootSum": _RS, "log": sp.log, "atan": sp.atan, "sqrt": sp.sqrt})
rs_atoms = list(parsed.atoms(_RS))
rep = {}
non_rs_deriv = sp.diff(parsed.subs({a: sp.Integer(0) for a in rs_atoms}), x)
total_d = non_rs_deriv
for a in rs_atoms:
    r_e, t_s, b_e = a.args
    total_d = total_d + parsed.coeff(a) * _rootsum_deriv(r_e, t_s, b_e)
diff_expr = sp.cancel(total_d - ing)
print(json.dumps({"verified": bool(diff_expr == 0), "residual": str(diff_expr)[:120]}))
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", helper, integrand_str, rootsum_expr_str],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout_s)
        if proc.returncode != 0:
            return {"verified": False, "error": err.strip()[:240]}
        return json.loads(out.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        return {"verified": False, "error": "TIMEOUT_KILLED"}


# ============================================================================
# Part 1 (§1A, §1C, §1D): Report Challenges & Mathematical Precision Fixes
# ============================================================================


def run_part1_challenge_dispositions() -> dict[str, Any]:
    # 1A: Equal SIGNED product vs equal ABSOLUTE product on diagonal attention gain D = diag(g_q * g_k)
    c_val = 1.5
    d_signed_eq = np.diag([c_val, c_val])
    d_opp_sign = np.diag([c_val, -c_val])  # |lambda_1| == |lambda_2| == 1.5, but opposite signs!
    theta = math.pi / 4.0
    r_so2 = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float64)

    err_signed_eq_so2 = float(np.max(np.abs(r_so2.T @ d_signed_eq @ r_so2 - d_signed_eq)))
    err_opp_sign_so2 = float(np.max(np.abs(r_so2.T @ d_opp_sign @ r_so2 - d_opp_sign)))
    # Indefinite Lorentz boost H_eta in O(1, 1) preserves D_opp_sign (`H^T D_+- H == D_+-`), NOT O(2)!
    eta = 0.6
    h_o11 = np.array([[math.cosh(eta), math.sinh(eta)], [math.sinh(eta), math.cosh(eta)]], dtype=np.float64)
    err_opp_sign_lorentz = float(np.max(np.abs(h_o11.T @ d_opp_sign @ h_o11 - d_opp_sign)))
    # Note: H_eta does NOT preserve RMSNorm (`H^T H != I_2`)! To get an O(2) symmetry from D_opp_sign,
    # one must FIRST apply a one-sided sign flip `S_K = diag(1, -1)` to `W_K` (keeping `g_k` fixed),
    # converting the effective bilinear form into `D_signed_eq = diag(+c, +c)`!
    s_one_sided = np.diag([1.0, -1.0])
    err_after_onesided_sign_gauge = float(
        np.max(np.abs((r_so2.T @ d_opp_sign @ (s_one_sided @ r_so2)) - (d_opp_sign @ s_one_sided)))
    )

    # Check retained Qwen3.8 receipt (`logs/research_2026_12_05/qwen38_real_tensor_symmetries.json`)
    # and optionally read Arm C `q_norm` / `k_norm` if `QWEN_WHOLE0T_ARM_C_DIR` is set:
    prev_qwen_json = REPO / "logs" / "research_2026_12_05" / "qwen38_real_tensor_symmetries.json"
    qwen_prev = json.loads(prev_qwen_json.read_text())
    neg_k_norm_layers = [
        k for k, v in qwen_prev["part1_16layer_qknorm_anisotropy_census"].items() if v["k_norm_min_max_mean_std"][0] < 0.0 or v["q_norm_min_max_mean_std"][0] < 0.0
    ]

    arm_c_dir_env = os.environ.get("QWEN_WHOLE0T_ARM_C_DIR", "")
    signed_vs_abs_census: dict[str, Any] = {"layers_with_negative_shifted_gain": neg_k_norm_layers}
    if arm_c_dir_env and Path(arm_c_dir_env).exists():
        from scripts.study_qwen38_real_tensor_symmetries import ArmCReader

        reader = ArmCReader(Path(arm_c_dir_env))
        per_layer_diff = {}
        for lyr in [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63]:
            gq = reader.read_fp32(f"model.language_model.layers.{lyr}.self_attn.q_norm.weight", apply_norm_shift=True)
            gk = reader.read_fp32(f"model.language_model.layers.{lyr}.self_attn.k_norm.weight", apply_norm_shift=True)
            p_unrot = gq[64:] * gk[64:]
            n_signed = int(len(np.unique(p_unrot)))
            n_abs = int(len(np.unique(np.abs(p_unrot))))
            n_neg = int(np.sum(p_unrot < 0.0))
            if n_signed != n_abs or n_neg > 0:
                per_layer_diff[f"layer_{lyr}"] = {
                    "distinct_signed_gq_gk": n_signed,
                    "distinct_abs_gq_gk": n_abs,
                    "num_negative_products_in_unrot192": n_neg,
                }
        signed_vs_abs_census["layers_where_signed_differs_from_abs"] = per_layer_diff

    # 1C: Within-class & class-balanced functional fingerprint correlations + EXACT zero-defect collisions!
    # Exact analytical origin-jet collision:
    # delta(x) = s * (5*tanh(a*x) - 4*tanh(2*a*x) + tanh(3*a*x))
    # By exact Vandermonde cancellation:
    #   5*(1) - 4*(2) + 1*(3) = 0  (0th, 1st, 2nd derivatives == 0)
    #   5*(1^3) - 4*(2^3) + 1*(3^3) = 5 - 32 + 27 = 0  (3rd, 4th derivatives == 0!)
    #   5*(1^5) - 4*(2^5) + 1*(3^5) = 5 - 128 + 243 = +120 != 0  (nonzero 5th derivative!)
    u_gl_np, w_gl_np = np.polynomial.legendre.leggauss(64)
    x_gl_np = 2.0 * u_gl_np
    w_norm_np = 0.5 * w_gl_np  # normalized probability measure dx / 4 on [-2, 2]

    # Exact Legendre M=4 orthogonal collision:
    # Find beta = (beta_1, beta_2, beta_3) for sum_{j=1}^3 beta_j tanh(j * x) orthogonal to P_1(x/2) and P_3(x/2)!
    p1_vals = u_gl_np
    p3_vals = 0.5 * (5.0 * (u_gl_np ** 3) - 3.0 * u_gl_np)
    mat_m4 = np.zeros((2, 3), dtype=np.float64)
    for j in range(3):
        tj = np.tanh((j + 1.0) * x_gl_np)
        mat_m4[0, j] = float(np.sum(tj * p1_vals * w_norm_np))
        mat_m4[1, j] = float(np.sum(tj * p3_vals * w_norm_np))
    # Null vector of 2x3 matrix `mat_m4` via exact 2x2 cross-minors!
    null_m4 = np.array(
        [
            mat_m4[0, 1] * mat_m4[1, 2] - mat_m4[0, 2] * mat_m4[1, 1],
            mat_m4[0, 2] * mat_m4[1, 0] - mat_m4[0, 0] * mat_m4[1, 2],
            mat_m4[0, 0] * mat_m4[1, 1] - mat_m4[0, 1] * mat_m4[1, 0],
        ],
        dtype=np.float64,
    )
    null_m4 = null_m4 / np.linalg.norm(null_m4)

    def _net1d_jet4(net: TanhMLP1D) -> np.ndarray:
        # Exact analytical Taylor coefficients [f(0), f'(0), f''(0)/2!, f'''(0)/3!, f''''(0)/4!]
        # For g(x) = tanh(a*x + b), let t = tanh(b), s = 1 - t^2 = sech^2(b):
        # g(0) = t
        # g'(0) = a * s
        # g''(0) = -2 * a^2 * t * s
        # g'''(0) = a^3 * (-2*s^2 + 4*t^2*s)
        # g''''(0) = a^4 * (16*t*s^2 - 8*t^3*s)
        j = np.zeros(5, dtype=np.float64)
        j[0] = float(net.b2)
        for a_q, b_q, c_q in zip(net.w1, net.b1, net.w2):
            a, b, c = float(a_q), float(b_q), float(c_q)
            t = math.tanh(b)
            s = 1.0 - t * t
            j[0] += c * t
            j[1] += c * a * s
            j[2] += c * (-a * a * t * s)
            j[3] += c * (a ** 3) * (-2.0 * s * s + 4.0 * t * t * s) / 6.0
            j[4] += c * (a ** 4) * (16.0 * t * s * s - 8.0 * (t ** 3) * s) / 24.0
        return j

    def _net1d_leg(net: TanhMLP1D, max_deg: int) -> np.ndarray:
        vals = net.eval_f64(x_gl_np)
        out = np.zeros(max_deg + 1, dtype=np.float64)
        for m in range(max_deg + 1):
            pm = np.polynomial.legendre.legval(u_gl_np, [0.0] * m + [1.0]) * math.sqrt(2 * m + 1)
            out[m] = float(np.sum(vals * pm * w_norm_np)) * math.sqrt(2.0)  # orthonormal on [-1,1] w.r.t du/2 -> *1!
        # Wait: int_{-1}^1 P_m(u) P_n(u) (du/2) = 1 / (2m + 1), so phi_m(u) = sqrt(2m + 1) P_m(u) is orthonormal under du/2!
        for m in range(max_deg + 1):
            pm = np.polynomial.legendre.legval(u_gl_np, [0.0] * m + [1.0]) * math.sqrt(2 * m + 1)
            out[m] = float(np.sum(vals * pm * w_norm_np))
        return out

    rng = np.random.default_rng(20261206)
    pair_classes: dict[str, list[tuple[TanhMLP1D, TanhMLP1D]]] = {
        "Class1_ExactGaugePermSignTwins": [],
        "Class2_ExactSussmannSplitTwins": [],
        "Class3_NearbyPerturbedSameStructure": [],
        "Class4_DistinctFunctions": [],
        "Class5_ExactAnalyticalOriginJet4Collision": [],
        "Class6_ExactAnalyticalLegendreM4Collision": [],
    }
    for k in range(20):
        w1_base = [Fraction(int(v), 4) for v in rng.integers(1, 9, size=6)]
        b1_base = [Fraction(int(v), 5) for v in rng.integers(-6, 7, size=6)]
        w2_base = [Fraction(int(v), 4) for v in rng.choice([-6, -4, -2, 2, 4, 6], size=6)]
        b2_base = Fraction(int(rng.integers(-3, 4)), 4)
        na = TanhMLP1D(tuple(w1_base), tuple(b1_base), tuple(w2_base), b2_base)

        # Class 1: Exact sign + permutation twin
        perm = rng.permutation(6)
        sgns = rng.choice([-1, 1], size=6)
        nb_c1 = TanhMLP1D(
            tuple(int(sgns[i]) * w1_base[perm[i]] for i in range(6)),
            tuple(int(sgns[i]) * b1_base[perm[i]] for i in range(6)),
            tuple(int(sgns[i]) * w2_base[perm[i]] for i in range(6)),
            b2_base,
        )
        pair_classes["Class1_ExactGaugePermSignTwins"].append((na, nb_c1))

        # Class 2: Exact Sussmann split twin (split unit 0 into two rays summing to w2_base[0])
        c_part = Fraction(k + 1, 5)
        nb_c2 = TanhMLP1D(
            (w1_base[0], -w1_base[0]) + tuple(w1_base[1:]),
            (b1_base[0], -b1_base[0]) + tuple(b1_base[1:]),
            (c_part, -(w2_base[0] - c_part)) + tuple(w2_base[1:]),
            b2_base,
        )
        pair_classes["Class2_ExactSussmannSplitTwins"].append((na, nb_c2))

        # Class 3: Graded small perturbations across scale (0.01 .. 0.20) so within-class variance is genuine!
        eps_k = Fraction(k + 1, 100)
        nb_c3 = TanhMLP1D(
            tuple(w1_base[i] + (eps_k if i == 0 else Fraction(0)) for i in range(6)),
            tuple(b1_base[i] - (eps_k / 2 if i == 1 else Fraction(0)) for i in range(6)),
            tuple(w2_base),
            b2_base,
        )
        pair_classes["Class3_NearbyPerturbedSameStructure"].append((na, nb_c3))

        # Class 4: Distinct functions with graded amplitude differences
        amp_k = Fraction(k + 2, 6)
        nb_c4 = TanhMLP1D(
            tuple(Fraction(int(v), 4) for v in rng.integers(1, 9, size=6)),
            tuple(Fraction(int(v), 5) for v in rng.integers(-6, 7, size=6)),
            tuple(amp_k * Fraction(int(v), 4) for v in rng.choice([-5, -3, 3, 5], size=6)),
            -b2_base,
        )
        pair_classes["Class4_DistinctFunctions"].append((na, nb_c4))

        # Class 5: EXACT zero-defect analytical order-4 origin-jet collision!
        # Add `amp_c5 * (5*tanh(a*x) - 4*tanh(2*a*x) + tanh(3*a*x))` -> Jet_0..4 difference == 0.000000000000!
        amp_c5 = Fraction(k + 3, 4)
        a_scale = Fraction(3, 2)
        nb_c5 = TanhMLP1D(
            na.w1 + (a_scale, 2 * a_scale, 3 * a_scale),
            na.b1 + (Fraction(0), Fraction(0), Fraction(0)),
            na.w2 + (5 * amp_c5, -4 * amp_c5, 1 * amp_c5),
            na.b2,
        )
        pair_classes["Class5_ExactAnalyticalOriginJet4Collision"].append((na, nb_c5))

        # Class 6: EXACT Legendre M=4 spectral collision!
        amp_c6 = 0.5 + 0.15 * k
        nb_c6 = TanhMLP1D.from_numbers(
            list(na.w1) + [1, 2, 3],
            list(na.b1) + [0, 0, 0],
            list(na.w2) + [float(amp_c6 * null_m4[0]), float(amp_c6 * null_m4[1]), float(amp_c6 * null_m4[2])],
            na.b2,
        )
        pair_classes["Class6_ExactAnalyticalLegendreM4Collision"].append((na, nb_c6))

    within_class_stats: dict[str, Any] = {}
    all_rows_fp: list[tuple[float, ...]] = []
    non_zero_spearmans: dict[str, list[float]] = {"OriginJet4": [], "LegendreM4": [], "LegendreM8": [], "SussmannCanonPadL2": []}

    def _sussmann_pad_vec(net: TanhMLP1D, max_h: int = 10) -> np.ndarray:
        r = reduce_tanh_mlp_exact(net).reduced
        v = np.zeros(3 * max_h + 1, dtype=np.float64)
        v[0] = float(r.b2)
        for idx_u in range(min(max_h, r.hidden_dim)):
            v[1 + 3 * idx_u] = float(r.w1[idx_u])
            v[2 + 3 * idx_u] = float(r.b1[idx_u])
            v[3 + 3 * idx_u] = float(r.w2[idx_u])
        return v

    for cname, plist in pair_classes.items():
        rows_c = []
        for na, nb in plist:
            d_jet4 = float(np.linalg.norm(_net1d_jet4(na) - _net1d_jet4(nb)))
            d_m4 = float(np.linalg.norm(_net1d_leg(na, 4) - _net1d_leg(nb, 4)))
            d_m8 = float(np.linalg.norm(_net1d_leg(na, 8) - _net1d_leg(nb, 8)))
            d_suss = float(np.linalg.norm(_sussmann_pad_vec(na) - _sussmann_pad_vec(nb)))
            gt_l2 = float(math.sqrt(float(np.sum(((na.eval_f64(x_gl_np) - nb.eval_f64(x_gl_np)) ** 2) * w_norm_np))))
            rows_c.append((d_suss, d_jet4, d_m4, d_m8, gt_l2))
            all_rows_fp.append((d_suss, d_jet4, d_m4, d_m8, gt_l2))

        arr_c = np.array(rows_c, dtype=np.float64)
        gt_c = arr_c[:, 4]
        has_var = bool(np.std(gt_c) > 1e-12)
        sp_suss = _spearman_midrank(arr_c[:, 0], gt_c) if has_var else None
        sp_jet4 = _spearman_midrank(arr_c[:, 1], gt_c) if has_var else None
        sp_m4 = _spearman_midrank(arr_c[:, 2], gt_c) if has_var else None
        sp_m8 = _spearman_midrank(arr_c[:, 3], gt_c) if has_var else None
        if has_var:
            non_zero_spearmans["SussmannCanonPadL2"].append(float(sp_suss))
            non_zero_spearmans["OriginJet4"].append(float(sp_jet4))
            non_zero_spearmans["LegendreM4"].append(float(sp_m4))
            non_zero_spearmans["LegendreM8"].append(float(sp_m8))

        within_class_stats[cname] = {
            "n_pairs": len(plist),
            "GroundTruth_L2_mean": round(float(np.mean(gt_c)), 6),
            "SussmannCanonPadL2_mean": round(float(np.mean(arr_c[:, 0])), 6),
            "OriginJet4_mean": round(float(np.mean(arr_c[:, 1])), 12),
            "LegendreM4_mean": round(float(np.mean(arr_c[:, 2])), 12),
            "LegendreM8_mean": round(float(np.mean(arr_c[:, 3])), 6),
            "within_class_spearman_vs_gt_L2": (
                {
                    "SussmannCanonPadL2": round(float(sp_suss), 4),
                    "OriginJet4": round(float(sp_jet4), 4),
                    "LegendreM4": round(float(sp_m4), 4),
                    "LegendreM8": round(float(sp_m8), 4),
                }
                if has_var
                else "constant_zero_gt_L2"
            ),
        }

    # Verify interval escalation catches 100% of Class 5 & Class 6 collisions (`SAT`):
    c5_iv_sat = sum(
        1 for na, nb in pair_classes["Class5_ExactAnalyticalOriginJet4Collision"]
        if verify_tanh_1d_difference_iv(na, nb).verdict == Verdict.SAT
    )
    c6_iv_sat = sum(
        1 for na, nb in pair_classes["Class6_ExactAnalyticalLegendreM4Collision"]
        if verify_tanh_1d_difference_iv(na, nb).verdict == Verdict.SAT
    )

    arr_all = np.array(all_rows_fp, dtype=np.float64)
    pooled_spearman = {
        "SussmannCanonPadL2": round(_spearman_midrank(arr_all[:, 0], arr_all[:, 4]), 4),
        "OriginJet4": round(_spearman_midrank(arr_all[:, 1], arr_all[:, 4]), 4),
        "LegendreM4": round(_spearman_midrank(arr_all[:, 2], arr_all[:, 4]), 4),
        "LegendreM8": round(_spearman_midrank(arr_all[:, 3], arr_all[:, 4]), 4),
    }
    macro_within_class_spearman = {
        k: round(float(np.mean(vs)), 4) for k, vs in non_zero_spearmans.items()
    }

    # 1D: Direct single-affine vs 2-layer rank-factored vs 3-layer padded crossover + exact binomial(5125, 5)
    # Case A: 4 -> 16 -> 16 -> 3 of rank r = 2 (`r = 2 > 12 / 7 = 1.714` => DirectAffine 15 params < Factored 17 < Padded3Layer 25!)
    a_4x2 = [[Fraction(1), Fraction(0)], [Fraction(2), Fraction(1)], [Fraction(-1), Fraction(3)], [Fraction(0), Fraction(1)]]
    w1_4 = [[a_4x2[j][i % 2] * Fraction((i // 2) + 1, 3) for j in range(4)] for i in range(16)]
    b1_4 = [Fraction(i - 4, 5) for i in range(16)]
    w2_4 = [[Fraction(1 if i == j and i < 2 else 0) for j in range(16)] for i in range(16)]
    b2_4 = [Fraction(1, 2) for _ in range(16)]
    w3_4 = [[Fraction(1 if i == j else (2 if i == 2 else 0)) if j < 2 else Fraction(0) for j in range(16)] for i in range(3)]
    b3_4 = [Fraction(1), Fraction(-1), Fraction(2)]
    lin_small = collapse_and_factor_rational_linear_mlp(RationalLinearMLP(w1_4, b1_4, w2_4, b2_4, w3_4, b3_4))

    # Case B: 12 -> 16 -> 16 -> 10 of rank r = 2 (`r = 2 < 120 / 22 = 5.455` => Factored2Layer 54 params < DirectAffine 130!)
    w1_12 = [[Fraction(j + 1, 5) if i == 0 else (Fraction((j % 4) + 1, 3) if i == 1 else Fraction(0)) for j in range(12)] for i in range(16)]
    b1_12 = [Fraction(0) for _ in range(16)]
    w2_12 = [[Fraction(1 if i == j and i < 2 else 0) for j in range(16)] for i in range(16)]
    b2_12 = [Fraction(0) for _ in range(16)]
    w3_12 = [[Fraction(i + 1, 3) if j == 0 else (Fraction((i % 3) + 1, 2) if j == 1 else Fraction(0)) for j in range(16)] for i in range(10)]
    b3_12 = [Fraction(i, 4) for i in range(10)]
    lin_wide = collapse_and_factor_rational_linear_mlp(RationalLinearMLP(w1_12, b1_12, w2_12, b2_12, w3_12, b3_12))

    binom_5125_5 = math.comb(5120 + 5, 5)
    binom_5126_6 = math.comb(5120 + 6, 6)

    return {
        "challenge_1A_qwen_signed_vs_abs_product": {
            "equal_signed_diag_SO2_commutator_err": err_signed_eq_so2,
            "equal_abs_opposite_sign_diag_SO2_commutator_err": err_opp_sign_so2,
            "equal_abs_opposite_sign_O11_lorentz_err": err_opp_sign_lorentz,
            "equal_abs_after_onesided_Z2_sign_gauge_SO2_err": err_after_onesided_sign_gauge,
            "qwen38_real_census": signed_vs_abs_census,
        },
        "challenge_1C_within_class_and_exact_collisions": {
            "within_class_summaries": within_class_stats,
            "pooled_spearman_all_120_pairs": pooled_spearman,
            "macro_average_within_class_spearman_nonzero_classes": macro_within_class_spearman,
            "interval_escalation_catches_class5_origin_jet_collisions": f"{c5_iv_sat}/20",
            "interval_escalation_catches_class6_legendre_m4_collisions": f"{c6_iv_sat}/20",
        },
        "challenge_1D_linear_affine_crossover_and_poly_count": {
            "binom_5120_plus_5_choose_5_exact": binom_5125_5,
            "binom_5120_plus_5_choose_5_sci": f"{binom_5125_5:.4e}",
            "binom_5120_plus_6_choose_6_sci": f"{binom_5126_6:.4e}",
            "case_4_to_3_rank2_direct_beats_factored": lin_small["summary"],
            "case_12_to_10_rank2_factored_beats_direct": lin_wide["summary"],
        },
    }


# ============================================================================
# Part 2 (§2): Certified Epsilon-Approximate Mathematical Reduction (`EPSILON-REDUCTION-CERT-1`)
# ============================================================================


def run_part2_certified_epsilon_reduction() -> dict[str, Any]:
    # 1) 24-unit multi-cluster rational tanh network on [-2, 2]:
    # Contains:
    #   - 4 exact duplicate/opposite-sign/zero units (`D = 0`)
    #   - 3 tight clusters of 3–4 nearby rays (`delta ~ 0.005 .. 0.04`)
    #   - 1 near-cancelling opposite-sign pair (`+2 * tanh(3x/2 + 1/2) - 2 * tanh(301x/200 + 1/2)`)
    #   - 3 tiny-amplitude noise units (`|w2| in {1/500, 1/250, 1/100}`)
    w1_list = [
        # Exact duplicates / opposite-sign / dead:
        Fraction(2), Fraction(-2), Fraction(5, 2),
        # Cluster A around (1, 1/2):
        Fraction(1), Fraction(101, 100), Fraction(99, 100), Fraction(-201, 200),
        # Cluster B around (3, -1):
        Fraction(3), Fraction(301, 100), Fraction(298, 100),
        # Cluster C around (1/2, -1/4):
        Fraction(1, 2), Fraction(51, 100), Fraction(49, 100), Fraction(52, 100),
        # Near-cancelling pair around (3/2, 1/2):
        Fraction(3, 2), Fraction(301, 200),
        # Distinct structural pillars:
        Fraction(4), Fraction(7, 2), Fraction(5, 4), Fraction(9, 4), Fraction(11, 4),
        # Tiny noise units:
        Fraction(6, 5), Fraction(13, 5), Fraction(17, 5),
    ]
    b1_list = [
        Fraction(1), Fraction(-1), Fraction(0),
        Fraction(1, 2), Fraction(51, 100), Fraction(49, 100), Fraction(-101, 200),
        Fraction(-1), Fraction(-99, 100), Fraction(-102, 100),
        Fraction(-1, 4), Fraction(-24, 100), Fraction(-26, 100), Fraction(-23, 100),
        Fraction(1, 2), Fraction(1, 2),
        Fraction(-3, 2), Fraction(5, 4), Fraction(-3, 4), Fraction(2, 5), Fraction(-7, 5),
        Fraction(1, 3), Fraction(-2, 3), Fraction(4, 5),
    ]
    w2_list = [
        Fraction(3, 2), Fraction(-1, 2), Fraction(0),
        Fraction(2), Fraction(1), Fraction(3, 2), Fraction(-1, 2),
        Fraction(-2), Fraction(-1), Fraction(-1, 2),
        Fraction(5, 4), Fraction(3, 4), Fraction(1, 2), Fraction(1, 4),
        Fraction(2), Fraction(-2),
        Fraction(3, 2), Fraction(-5, 4), Fraction(1), Fraction(-3, 4), Fraction(1, 2),
        Fraction(1, 500), Fraction(-1, 250), Fraction(1, 100),
    ]
    orig_net = TanhMLP1D(tuple(w1_list), tuple(b1_list), tuple(w2_list), Fraction(3, 4))
    assert orig_net.hidden_dim == 24

    rungs = [
        ("Rung0_ExactSussmann", Fraction(0), Fraction(0)),
        ("Rung1_Tight_tol0p02_prune0p005", Fraction(1, 50), Fraction(1, 200)),
        ("Rung2_Moderate_tol0p05_prune0p01", Fraction(1, 20), Fraction(1, 100)),
        ("Rung3_Coarse_tol0p10_prune0p02", Fraction(1, 10), Fraction(1, 50)),
        ("Rung4_Aggressive_tol0p25_prune0p10", Fraction(1, 4), Fraction(1, 10)),
        ("Rung5_Heavy_tol0p60_prune0p50", Fraction(3, 5), Fraction(1, 2)),
    ]

    x_dense = np.linspace(-2.0, 2.0, 8193, dtype=np.float64)
    y_orig_dense = orig_net.eval_f64(x_dense)
    orig_rat_bytes = len(encode_self_contained_repr("tanh1d_rat", domain_half_width=2.0, tanh_net=orig_net))
    orig_fp16_bytes = len(encode_self_contained_repr("tanh1d_fp16", domain_half_width=2.0, tanh_net=orig_net))

    lean_blocks = [lean_tanh_lipschitz_prelude()]
    ladder_results: list[dict[str, Any]] = []

    for idx_r, (rname, rtol, ptol) in enumerate(rungs):
        cert = reduce_tanh_mlp_epsilon_certified(
            orig_net,
            domain_L=Fraction(2),
            ray_tol=rtol,
            prune_tol=ptol,
            theorem_name=f"eps_cert_rung_{idx_r}",
        )
        lean_blocks.append(cert.lean_theorem)
        iv_enc = enclose_tanh_sup_diff_iv(orig_net, cert.reduced, domain_L=Fraction(2), n_subintervals=512)
        y_red_dense = cert.reduced.eval_f64(x_dense)
        obs_sup = float(np.max(np.abs(y_orig_dense - y_red_dense)))
        obs_rmse = float(np.sqrt(np.mean((y_orig_dense - y_red_dense) ** 2)))

        blob_rat = encode_self_contained_repr("tanh1d_rat", domain_half_width=2.0, tanh_net=cert.reduced)
        blob_fp16 = encode_self_contained_repr("tanh1d_fp16", domain_half_width=2.0, tanh_net=cert.reduced)
        # Verify self-decoding container roundtrip!
        dec_rat = decode_self_contained_repr(blob_rat)
        assert dec_rat["tanh_net"] == cert.reduced

        cert_f = float(cert.certified_sup_bound)
        assert iv_enc["sup_lower_bound"] <= obs_sup + 1e-12 <= iv_enc["sup_upper_bound"] + 1e-9
        assert iv_enc["sup_upper_bound"] <= cert_f + 1e-12, "Certified Lipschitz bound must dominate true sup!"

        ladder_results.append(
            {
                "rung": rname,
                "orig_units": orig_net.hidden_dim,
                "reduced_units": cert.reduced.hidden_dim,
                "orig_params": orig_net.param_count,
                "reduced_params": cert.reduced.param_count,
                "param_reduction_pct": round(100.0 * (1.0 - cert.reduced.param_count / orig_net.param_count), 2),
                "wcrd_rat_bytes": len(blob_rat),
                "wcrd_fp16_bytes": len(blob_fp16),
                "observed_dense_rmse": round(obs_rmse, 7),
                "observed_dense_sup_err": round(obs_sup, 7),
                "iv_certified_sup_enclosure": [round(iv_enc["sup_lower_bound"], 7), round(iv_enc["sup_upper_bound"], 7)],
                "lean_certified_rational_sup_bound_str": str(cert.certified_sup_bound),
                "lean_certified_rational_sup_bound_float": round(cert_f, 7),
                "lipschitz_to_true_sup_ratio": round(cert_f / iv_enc["sup_lower_bound"], 3) if iv_enc["sup_lower_bound"] > 1e-12 else 1.0,
            }
        )

    # Also test a trained float `1 -> 24 -> 1` MLP rationalized via `limit_denominator(2000)` and reduced!
    torch.manual_seed(20261206)
    x_tr = torch.linspace(-2.0, 2.0, 256, dtype=torch.float64)[:, None]
    y_tr = torch.sin(1.8 * x_tr[:, 0]) + 0.35 * torch.cos(3.1 * x_tr[:, 0])
    w1_t = (torch.randn((24, 1), dtype=torch.float64) * 1.5).requires_grad_(True)
    b1_t = (torch.randn((24,), dtype=torch.float64) * 0.8).requires_grad_(True)
    w2_t = (torch.randn((1, 24), dtype=torch.float64) * 0.3).requires_grad_(True)
    b2_t = torch.zeros((1,), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([w1_t, b1_t, w2_t, b2_t], lr=0.025)
    for _ in range(700):
        opt.zero_grad()
        pred = (torch.tanh(x_tr @ w1_t.T + b1_t) @ w2_t.T + b2_t)[:, 0]
        loss = torch.mean((pred - y_tr) ** 2)
        loss.backward()
        opt.step()

    trained_rat = TanhMLP1D(
        tuple(Fraction(float(v)).limit_denominator(2000) for v in w1_t.detach()[:, 0]),
        tuple(Fraction(float(v)).limit_denominator(2000) for v in b1_t.detach()),
        tuple(Fraction(float(v)).limit_denominator(2000) for v in w2_t.detach()[0]),
        Fraction(float(b2_t.detach()[0])).limit_denominator(2000),
    )
    trained_cert = reduce_tanh_mlp_epsilon_certified(
        trained_rat, domain_L=Fraction(2), ray_tol=Fraction(3, 20), prune_tol=Fraction(1, 50), theorem_name="trained_mlp_eps_cert"
    )
    lean_blocks.append(trained_cert.lean_theorem)
    trained_iv = enclose_tanh_sup_diff_iv(trained_rat, trained_cert.reduced, domain_L=Fraction(2), n_subintervals=512)

    # Compile ALL 7 epsilon-reduction theorems (including global Lipschitz proof from Real.exp!) in Lean 4:
    lean_eps_res = _verify_lean4_source("\n".join(lean_blocks))
    assert lean_eps_res["accepted"], f"Lean 4 epsilon-reduction proof failed: {lean_eps_res}"

    # Demonstrate WHY uncertified sampled agreement is NOT a uniform guarantee:
    # Construct two networks that agree closely on an 8-point uniform grid (`max |diff| = 0.0000`)
    # yet spike to `> 0.68` between grid points (`tanh(40*(x - mid)) - tanh(40*(x - mid - 0.05))`)!
    x_coarse8 = np.linspace(-2.0, 2.0, 8, dtype=np.float64)
    mid_gap = 0.5 * float(x_coarse8[3] + x_coarse8[4])  # x = 0.0!
    spike_hidden = TanhMLP1D.from_numbers(
        w1=[40, -40],
        b1=[Fraction(-40) * Fraction(mid_gap).limit_denominator(1000) + Fraction(1), Fraction(40) * Fraction(mid_gap).limit_denominator(1000) + Fraction(1)],
        w2=[Fraction(1, 2), Fraction(1, 2)],
        b2=Fraction(0),
    )
    zero_net = TanhMLP1D((), (), (), Fraction(0))
    sampled_8pt_err = float(np.max(np.abs(spike_hidden.eval_f64(x_coarse8) - zero_net.eval_f64(x_coarse8))))
    spike_iv = enclose_tanh_sup_diff_iv(spike_hidden, zero_net, domain_L=Fraction(2), n_subintervals=512)

    # Multi-layer (`K = 1, 2, 3, 4` hidden layers) Lipschitz bound composition looseness study:
    depth_looseness: list[dict[str, Any]] = []
    gen_d = torch.Generator().manual_seed(20261206)
    for n_hid in (1, 2, 3, 4):
        ws_d: list[torch.Tensor] = []
        d_prev = 1
        for li in range(n_hid):
            # Create clustered hidden layer of width 16 (8 base rays duplicated with small jitter 0.008)
            w_base = torch.randn((8, d_prev), generator=gen_d, dtype=torch.float64) * (0.8 / math.sqrt(d_prev))
            b_base = torch.randn((8,), generator=gen_d, dtype=torch.float64) * 0.4
            w_dup = w_base + torch.randn((8, d_prev), generator=gen_d, dtype=torch.float64) * 0.006
            b_dup = b_base + torch.randn((8,), generator=gen_d, dtype=torch.float64) * 0.006
            ws_d.append(torch.cat([w_base, w_dup], dim=0))
            ws_d.append(torch.cat([b_base, b_dup], dim=0))
            d_prev = 16
        ws_d.append(torch.randn((1, d_prev), generator=gen_d, dtype=torch.float64) * 0.35)
        ws_d.append(torch.zeros((1,), dtype=torch.float64))

        rep_d = propagate_multilayer_tanh_lipschitz_bounds(
            ws_d, domain_L=2.0, cluster_cos_tol=0.06, prune_tol=0.01
        )
        assert rep_d["soundness_holds"]
        depth_looseness.append(
            {
                "n_hidden_layers": n_hid,
                "orig_params": rep_d["orig_params"],
                "reduced_params": rep_d["reduced_params"],
                "observed_grid_sup_error": round(rep_d["observed_grid_sup_error"], 6),
                "certified_composed_lipschitz_bound": round(rep_d["certified_sup_bound"], 6),
                "looseness_ratio_cert_over_obs": round(rep_d["bound_to_observed_looseness_ratio"], 2),
                "soundness_holds": rep_d["soundness_holds"],
            }
        )

    return {
        "orig_24unit_rat_wcrd_bytes": orig_rat_bytes,
        "orig_24unit_fp16_wcrd_bytes": orig_fp16_bytes,
        "certified_tolerance_ladder_6_rungs": ladder_results,
        "trained_24unit_mlp_rationalized_reduction": {
            "orig_units": trained_rat.hidden_dim,
            "reduced_units": trained_cert.reduced.hidden_dim,
            "orig_params": trained_rat.param_count,
            "reduced_params": trained_cert.reduced.param_count,
            "iv_sup_enclosure": [round(trained_iv["sup_lower_bound"], 6), round(trained_iv["sup_upper_bound"], 6)],
            "lean_certified_sup_bound": round(float(trained_cert.certified_sup_bound), 6),
            "lipschitz_to_true_sup_ratio": round(float(trained_cert.certified_sup_bound) / max(trained_iv["sup_lower_bound"], 1e-12), 3),
        },
        "lean4_kernel_verification_7_theorems": {
            **lean_eps_res,
            "theorem_count": 7,
        },
        "uncertified_8pt_grid_blindspot_counterexample": {
            "sampled_8pt_max_abs_error": round(sampled_8pt_err, 6),
            "iv_certified_true_sup_enclosure": [round(spike_iv["sup_lower_bound"], 6), round(spike_iv["sup_upper_bound"], 6)],
            "undetected_aliasing_amplification": round(spike_iv["sup_lower_bound"] / max(sampled_8pt_err, 1e-12), 2),
        },
        "multilayer_lipschitz_composition_looseness_K1_to_K4": depth_looseness,
    }


# ============================================================================
# Part 3 (§9): Formal Lean 4 Polynomial-Trace Certificates for `RootSum` (`LEAN-ROOTSUM-TRACE-0`)
# ============================================================================


def run_part3_rootsum_lean_verification() -> dict[str, Any]:
    suite = [
        ("cubic_x3_x_1", "1/(x**3 + x + 1)"),
        ("cubic_num_x", "x/(x**3 + x + 1)"),
        ("cubic_num_quad", "(2*x**2 + 3*x + 1)/(x**3 + x + 1)"),
        ("cubic_shifted", "1/(x**3 - 2*x - 2)"),
        ("quartic_irred_S4", "1/(x**4 + x + 1)"),
        ("quartic_num_x2", "(x**2 + 1)/(x**4 + x + 1)"),
        ("quintic_nonradical_1", "1/(x**5 + x + 1)"),
        ("quintic_nonradical_x3", "x**3/(x**5 + x + 1)"),
        ("quintic_nonradical_2", "1/(x**5 - x + 1)"),
        ("d5_two_cubics_split", "(3*x**5 + 2*x**3 + 4*x**2 + x + 2)/((x**3 + x + 1)*(x**3 + 2*x + 1))"),
        ("hermite_plus_rootsum", "(x**4 + 2*x + 1)/((x + 1)**2*(x**3 + x + 1))"),
        ("sextic_nonradical", "1/(x**6 + x + 1)"),
    ]

    lean_blocks = [lean_rootsum_trace_prelude()]
    rows: list[dict[str, Any]] = []
    n_sympy_ok = 0

    for idx, (label, sp_int) in enumerate(suite):
        e_int = ax.parse_sstr(sp_int)
        comp_ans = ax.integrate_rational_complete(e_int, "x")
        assert comp_ans is not None
        comp_s = str(comp_ans)
        ax_v = ax.verify_antiderivative(e_int, comp_ans, "x")
        assert ax_v == "EQUIVALENT"

        sp_res = _fork_sympy_verify_rootsum(sp_int, comp_s, timeout_s=15.0)
        if sp_res.get("verified"):
            n_sympy_ok += 1

        rcert = build_rootsum_lean_certificate(sp_int, comp_s, f"rootsum_cert_{idx}_{label}")
        lean_blocks.append(rcert.lean_theorem_block)
        rows.append(
            {
                "label": label,
                "integrand": sp_int,
                "antiderivative": comp_s,
                "extension_degrees": list(rcert.extension_degrees),
                "num_rootsum_terms": rcert.num_rootsum_terms,
                "num_lean_obligations": rcert.metadata["num_obligations"],
                "axiom_sym_verified": True,
                "sympy_companion_trace_verified": bool(sp_res.get("verified")),
            }
        )

    full_lean_src = "\n".join(lean_blocks)
    lean_res = _verify_lean4_source(full_lean_src)
    assert lean_res["accepted"], f"Lean 4 RootSum verification failed: {lean_res}"

    return {
        "axiom_git_sha": getattr(ax, "GIT_SHA", "unknown"),
        "total_integrals": len(suite),
        "axiom_verified": len(suite),
        "sympy_verified": n_sympy_ok,
        "lean4_kernel_verified_integrals": len(suite) if lean_res["accepted"] else 0,
        "lean4_total_theorems_proved": 2 * len(suite),
        "lean4_verification": lean_res,
        "cases": rows,
    }


# ============================================================================
# Part 4 (§11): `MARC v2` / `MARB v2.4` Symbolic CSE & Canonical Reduction
# ============================================================================


def _build_reversible_cse_archive(nets: list[TanhMLP1D]) -> tuple[bytes, list[TanhMLP1D]]:
    """Reversible dictionary CSE over canonical `tanh(a*x + b)` basis atoms across a corpus
    of exact rational 1D tanh networks (`100%` exact reconstruction verified!)."""
    reduced_nets = [reduce_tanh_mlp_exact(n).reduced for n in nets]
    # Count frequency of each canonical `(a, b)` ray across the corpus:
    freq: dict[tuple[Fraction, Fraction], int] = {}
    for rn in reduced_nets:
        for a, b in zip(rn.w1, rn.b1):
            freq[(a, b)] = freq.get((a, b), 0) + 1

    shared_rays = sorted([k for k, cnt in freq.items() if cnt >= 2])
    ray_to_id = {k: idx for idx, k in enumerate(shared_rays)}

    lines: list[str] = []
    for idx, (a, b) in enumerate(shared_rays):
        lines.append(f"@D{idx}={a.numerator}/{a.denominator},{b.numerator}/{b.denominator}")
    for rn in reduced_nets:
        parts = [f"B={rn.b2.numerator}/{rn.b2.denominator}"]
        for a, b, c in zip(rn.w1, rn.b1, rn.w2):
            c_s = f"{c.numerator}/{c.denominator}"
            if (a, b) in ray_to_id:
                parts.append(f"{c_s}*@D{ray_to_id[(a, b)]}")
            else:
                parts.append(f"{c_s}*T({a.numerator}/{a.denominator},{b.numerator}/{b.denominator})")
        lines.append(";".join(parts))

    blob = ("\n".join(lines) + "\n").encode("utf-8")

    # Independent reversible decoder:
    dec_lines = blob.decode("utf-8").strip().splitlines()
    dec_dict: dict[str, tuple[Fraction, Fraction]] = {}
    rec_nets: list[TanhMLP1D] = []
    for ln in dec_lines:
        if ln.startswith("@D"):
            lhs, rhs = ln.split("=", 1)
            sa, sb = rhs.split(",")
            dec_dict[lhs] = (Fraction(sa), Fraction(sb))
        else:
            items = ln.split(";")
            b2_q = Fraction(items[0].split("=", 1)[1])
            w1_r, b1_r, w2_r = [], [], []
            for it in items[1:]:
                cs, rest = it.split("*", 1)
                c_q = Fraction(cs)
                if rest.startswith("@D"):
                    a_q, b_q = dec_dict[rest]
                else:
                    inner = rest[2:-1]
                    sa, sb = inner.split(",")
                    a_q, b_q = Fraction(sa), Fraction(sb)
                w1_r.append(a_q)
                b1_r.append(b_q)
                w2_r.append(c_q)
            rec_nets.append(TanhMLP1D(tuple(w1_r), tuple(b1_r), tuple(w2_r), b2_q))

    return blob, rec_nets


def run_part4_marc_marb_cse() -> dict[str, Any]:
    marc_bin = AXIOM_BUILD / "axiom-marc"
    assert marc_bin.exists(), f"Missing {marc_bin}"

    rng = np.random.default_rng(20261206)
    # Build 128 rational tanh networks drawing from a pool of 20 shared canonical rays + redundant duplicates/sign flips:
    ray_pool = [(Fraction(i + 1, 2), Fraction((i % 7) - 3, 4)) for i in range(20)]
    raw_nets: list[TanhMLP1D] = []
    for i in range(128):
        chosen = rng.choice(20, size=10, replace=True)
        w1_l, b1_l, w2_l = [], [], []
        for idx_p in chosen:
            sgn = int(rng.choice([-1, 1]))
            a_p, b_p = ray_pool[int(idx_p)]
            w1_l.append(sgn * a_p)
            b1_l.append(sgn * b_p)
            w2_l.append(Fraction(int(rng.choice([-3, -2, -1, 1, 2, 3])), 2))
        raw_nets.append(TanhMLP1D(tuple(w1_l), tuple(b1_l), tuple(w2_l), Fraction(i % 5 - 2, 2)))

    raw_jsonl = ("\n".join(json.dumps({"id": i, "expr": n.to_sym_str()}) for i, n in enumerate(raw_nets)) + "\n").encode("utf-8")
    red_nets = [reduce_tanh_mlp_exact(n).reduced for n in raw_nets]
    red_jsonl = ("\n".join(json.dumps({"id": i, "expr": n.to_sym_str()}) for i, n in enumerate(red_nets)) + "\n").encode("utf-8")
    cse_blob, rec_nets = _build_reversible_cse_archive(raw_nets)
    assert all(rec == red for rec, red in zip(rec_nets, red_nets)), "CSE round-trip mismatch!"

    def _run_marc(payload: bytes, fmt: str) -> int:
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "in.bin"
            arc = Path(td) / "out.marc"
            dec = Path(td) / "dec.bin"
            inp.write_bytes(payload)
            cmd = [str(marc_bin), "compress", str(inp), str(arc)]
            if fmt == "marb":
                cmd += ["--stream", "--cdc", "--dict-mode", "auto", "--block-kib", "8", "--threads", "1"]
            subprocess.run(cmd, check=True, capture_output=True)
            subprocess.run([str(marc_bin), "decompress", str(arc), str(dec)], check=True, capture_output=True)
            assert dec.read_bytes() == payload, "Bitwise MARC/MARB round-trip failure!"
            return arc.stat().st_size

    raw_marc = _run_marc(raw_jsonl, "marc")
    raw_marb = _run_marc(raw_jsonl, "marb")
    red_marc = _run_marc(red_jsonl, "marc")
    red_marb = _run_marc(red_jsonl, "marb")
    cse_marc = _run_marc(cse_blob, "marc")
    cse_marb = _run_marc(cse_blob, "marb")

    return {
        "n_networks": 128,
        "raw_unreduced_jsonl_bytes": len(raw_jsonl),
        "sussmann_canonical_jsonl_bytes": len(red_jsonl),
        "reversible_cse_stream_bytes": len(cse_blob),
        "raw_jsonl_marc_v2_bytes": raw_marc,
        "raw_jsonl_marb_v24_bytes": raw_marb,
        "sussmann_jsonl_marc_v2_bytes": red_marc,
        "sussmann_jsonl_marb_v24_bytes": red_marb,
        "reversible_cse_marc_v2_bytes": cse_marc,
        "reversible_cse_marb_v24_bytes": cse_marb,
        "bytes_per_network_cse_marc_v2": round(cse_marc / 128.0, 2),
        "total_compression_ratio_raw_to_cse_marc": round(len(raw_jsonl) / cse_marc, 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    p1 = run_part1_challenge_dispositions()
    p2 = run_part2_certified_epsilon_reduction()
    p3 = run_part3_rootsum_lean_verification()
    p4 = run_part4_marc_marb_cse()

    out = {
        "study": "EPSILON-REDUCTION-CERT-1_AND_LEAN-ROOTSUM-TRACE-0",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "part1_challenge_dispositions": p1,
        "part2_certified_epsilon_reduction": p2,
        "part3_rootsum_lean_verification": p3,
        "part4_marc_marb_symbolic_cse": p4,
    }
    out_path = REPO / "logs" / "research_2026_12_06" / "epsilon_reduction_and_rootsum_lean.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[Study A] Wrote {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
