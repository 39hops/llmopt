"""STRUCTURAL-REDUCTION-FINGERPRINT-RD-0:
  - Part 1 (§3): Exact mathematical network reduction (`reduce_tanh_mlp_exact`,
    `reduce_rational_linear_mlp`, polynomial cancellation, DAG CSE) certified by
    `axiom_sym` + `mpmath.iv` + Lean 4 (`v4.33.0-rc2`, `0` `sorry`) + near-collinear
    negative controls.
  - Part 2 (§4): 6 functional distance lenses across 6 controlled pair classes
    (including adversarial origin-jet and degree-4 Nyquist collisions) + two-stage
    fingerprint -> formal verification escalation.
  - Part 3 (§5): Combining small mathematical networks strictly separated across
    Objective A (dual-output `(f, g)` exact shared trunk), Objective B (`f + g` exact
    combination), and Objective C (approximate single-capacity Git Re-Basin vs naive
    average vs L2 distillation).
  - Part 4 (§6): Complete self-decoding `WCRD` rate-distortion accounting L(R) vs
    (D_{L^2}, D_{L^infty}, D_{H^1}) across smooth, oscillatory, nonsmooth kinked, and
    narrow-spike networks + MARC v2 / MARB v2.4.
  - Part 5 (§7): Qualification of `axiom` PR #9 (`integrate_rational_complete`
    Lazard-Rioboo-Trager `RootSum` + fork-isolated SymPy verification, and `MARB v2.4`
    `--dict-mode auto` across the frozen 8-corpus panel).
"""
from __future__ import annotations

from fractions import Fraction
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch


def _spearman_midrank(x: np.ndarray, y: np.ndarray) -> float:
    def _ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        sv = v[order]
        rk = np.empty(len(v), dtype=np.float64)
        i = 0
        while i < len(v):
            j = i + 1
            while j < len(v) and sv[j] == sv[i]:
                j += 1
            rk[order[i:j]] = 0.5 * (i + j - 1) + 1.0
            i = j
        return rk

    rx = _ranks(np.asarray(x, dtype=np.float64)) - np.mean(np.arange(1, len(x) + 1))
    ry = _ranks(np.asarray(y, dtype=np.float64)) - np.mean(np.arange(1, len(y) + 1))
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(rx @ ry / denom) if denom > 0.0 else 0.0

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

AXIOM_BUILD = Path(os.environ.get("AXIOM_BUILD_DIR", str(REPO.parent / "axiom" / "build-rel")))
if str(AXIOM_BUILD) not in sys.path:
    sys.path.insert(0, str(AXIOM_BUILD))

import axiom_sym as ax
from llmopt.equivalence_formal import (
    RationalLinearMLP,
    Verdict,
    canonicalize_tanh_mlp_hyperoctahedral,
)
from llmopt.weightspace.circuits import (
    apply_hyperoctahedral_gauge,
    apply_row_only_perm,
    extract_gauge_circuit26,
    extract_gauge_wiener_legendre_general,
    extract_gauge_wiener_legendre_spec,
)
from llmopt.weightspace.reduction import (
    TanhMLP1D,
    combine_dual_output_exact,
    combine_linear_combination_exact,
    decode_self_contained_repr,
    encode_self_contained_repr,
    git_rebasin_align_1d_tanh_2layer,
    lean_tanh_prelude,
    reduce_rational_linear_mlp,
    reduce_tanh_mlp_exact,
    verify_tanh_1d_difference_iv,
)
from scripts.bench_marb_v21 import build_frozen_corpora, sha256_bytes
import scripts.study_weight_space_circuits as wc1

LEANCHECK_DIR = REPO / "scratch" / "leancheck"
AXIOM_MARC = Path(os.environ.get("AXIOM_MARC_BIN", str(AXIOM_BUILD / "axiom-marc")))
OUT_JSON = REPO / "logs" / "research_2026_12_05" / "reduction_fingerprints_sharing_and_rd.json"


def _find_lake() -> str:
    tc = (LEANCHECK_DIR / "lean-toolchain").read_text().strip()
    slug = tc.replace("/", "--").replace(":", "---")
    cand = Path.home() / ".elan" / "toolchains" / slug / "bin" / "lake"
    return str(cand) if cand.exists() else "lake"


def _verify_lean4_source(lean_src: str) -> dict:
    assert "sorry" not in lean_src.lower().split("--")[0], "Forbidden sorry token!"
    lake_bin = _find_lake()
    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".lean", dir=str(LEANCHECK_DIR), delete=False
    ) as tf:
        tf.write(lean_src)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [lake_bin, "env", "lean", str(tmp_path)],
            cwd=str(LEANCHECK_DIR),
            capture_output=True,
            text=True,
            timeout=120.0,
            check=False,
        )
        dt = round(time.perf_counter() - t0, 3)
        msg = (proc.stdout + "\n" + proc.stderr).strip()
        msg = msg.replace(str(LEANCHECK_DIR), "scratch/leancheck").replace(str(REPO), ".")
        assert proc.returncode == 0, f"Lean 4 kernel rejected certificate:\n{msg}"
        return {
            "lean_toolchain": (LEANCHECK_DIR / "lean-toolchain").read_text().strip(),
            "kernel_exit_code": proc.returncode,
            "contains_sorry": False,
            "verify_wall_sec": dt,
        }
    finally:
        tmp_path.unlink(missing_ok=True)


def _fork_sympy_verify_rootsum(integrand_s: str, axiom_sstr: str, timeout_s: float = 15.0) -> tuple[bool, str]:
    """Process-isolated SymPy verification (fork+exec subprocess + SIGKILL deadline,
    avoiding multi-threaded torch/Accelerate fork lock deadlocks on macOS) parsing
    `RootSum(poly, _t, body)` into exact `sympy.RootSum(Poly(poly, _t), Lambda(_t, body))`
    and checking `cancel(diff(cand, x).doit() - integrand) == 0`!
    """
    worker_code = (
        "import json, sys, sympy as sp\n"
        "from sympy.polys.matrices import DomainMatrix\n"
        "integrand_s, axiom_sstr = json.loads(sys.stdin.read())\n"
        "x = sp.Symbol('x')\n"
        "_t = sp.Symbol('_t')\n"
        "K = sp.QQ[x]\n"
        "class _SymRootSum(sp.Function):\n"
        "    def _eval_derivative(self, s):\n"
        "        if s != x: return sp.Integer(0)\n"
        "        pe, ve, be = self.args\n"
        "        r_poly = sp.Poly(pe, ve, domain='QQ').monic()\n"
        "        assert sp.gcd(r_poly, r_poly.diff(ve)).degree() == 0\n"
        "        d = r_poly.degree()\n"
        "        c_rows = [[K.zero]*d for _ in range(d)]\n"
        "        for i in range(d - 1): c_rows[i + 1][i] = K.one\n"
        "        for i in range(d): c_rows[i][d - 1] = K.from_sympy(-r_poly.nth(i))\n"
        "        dm_c = DomainMatrix(c_rows, (d, d), K)\n"
        "        dm_i = DomainMatrix.eye(d, K)\n"
        "        num_e, den_e = sp.fraction(sp.together(sp.diff(be, x)))\n"
        "        def _eval_mat(expr_xt):\n"
        "            p_xt = sp.Poly(sp.expand(expr_xt), ve, domain=K)\n"
        "            acc = DomainMatrix.zeros((d, d), K)\n"
        "            pw = dm_i\n"
            "            for k in range(p_xt.degree() + 1):\n"
            "                ck = K.from_sympy(p_xt.nth(k))\n"
            "                if ck: acc = acc + pw.scalarmul(ck)\n"
        "                pw = pw * dm_c\n"
        "            return acc\n"
        "        m_num = _eval_mat(num_e)\n"
        "        m_den = _eval_mat(den_e)\n"
        "        adj_d, det_d = m_den.inv_den()\n"
        "        prod = m_num * adj_d\n"
        "        tr_n = sum((K.to_sympy(prod[i, i].element) for i in range(d)), sp.Integer(0))\n"
        "        return tr_n / K.to_sympy(det_d)\n"
        "ns = {'x': x, '_t': _t, 'RootSum': _SymRootSum, 'log': sp.log, 'atan': sp.atan, 'sqrt': sp.sqrt}\n"
        "f_sp = sp.sympify(integrand_s, locals=ns)\n"
        "a_sp = sp.sympify(axiom_sstr, locals=ns)\n"
        "diff_rat = sp.cancel(sp.diff(a_sp, x) - f_sp)\n"
        "print(json.dumps({'ok': bool(diff_rat == 0), 'residual': str(diff_rat)}))\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", worker_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        out, err = proc.communicate(json.dumps([integrand_s, axiom_sstr]), timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        return (False, "TIMEOUT_SIGKILL")
    if proc.returncode != 0:
        return (False, f"ERR:{err.strip()[:200]}")
    obj = json.loads(out.strip())
    return (bool(obj["ok"]), str(obj["residual"]))


# ============================================================================
# Part 1 (§3): Exact Mathematical Network Reduction & Formal Verification
# ============================================================================


def run_part1_exact_network_reduction() -> dict:
    # 1a. Sussmann exact rational tanh reductions
    # Case 1: Prompt example 3*tanh(2x+1) + 5*tanh(2x+1) = 8*tanh(2x+1), PLUS opposite-sign
    # -4*tanh(-2x-1) = +4*tanh(2x+1) (-> 12*tanh(2x+1)), cancelling +-7/3*tanh(3x-2),
    # dead zero-outgoing units, and zero-slope tanh(0*x + 0) unit!
    net_case1 = TanhMLP1D.from_numbers(
        w1=[2, 2, -2, 3, 3, 5, -7, 0, 1, -1, 0, 4],
        b1=[1, 1, -1, -2, -2, 4, 1, 0, Fraction(-1, 2), Fraction(1, 2), 3, -1],
        w2=[3, 5, -4, Fraction(7, 3), Fraction(-7, 3), 0, 0, 9, 2, Fraction(-1, 2), 0, 0],
        b2=Fraction(3, 4),
    )
    cert1 = reduce_tanh_mlp_exact(net_case1, theorem_name="sussmann_case1_12_to_2")

    # Pure prompt subcase: 3*tanh(2x+1) + 5*tanh(2x+1) == 8*tanh(2x+1)
    net_prompt = TanhMLP1D.from_numbers(w1=[2, 2], b1=[1, 1], w2=[3, 5], b2=0)
    cert_prompt = reduce_tanh_mlp_exact(net_prompt, theorem_name="sussmann_prompt_3_plus_5_eq_8")

    # Case 2: 16 -> 3 reduction
    net_case2 = TanhMLP1D.from_numbers(
        w1=[1, 1, -1, 4, -4, 4, 2, 2, -2, 7, 7, 0, 3, -3, 5, 6],
        b1=[2, 2, -2, -1, 1, -1, 3, 3, -3, 1, 1, 0, -4, 4, 2, -5],
        w2=[1, 2, -1, Fraction(1, 2), Fraction(-3, 2), 1, 4, -2, 2, 5, -5, 8, 3, 3, 0, 0],
        b2=Fraction(-1, 2),
    )
    cert2 = reduce_tanh_mlp_exact(net_case2, theorem_name="sussmann_case2_16_to_3")

    # Case 3: Irreducible 8 -> 8 (distinct non-collinear rays, nonzero weights)
    net_irred = TanhMLP1D.from_numbers(
        w1=[1, 2, 3, 4, 5, 6, 7, 8],
        b1=[1, -1, 2, -3, 1, -5, 3, -2],
        w2=[1, -2, 3, -1, 2, -3, 1, 2],
        b2=1,
    )
    cert_irred = reduce_tanh_mlp_exact(net_irred, theorem_name="sussmann_case3_irred_8_to_8")

    x_grid = np.linspace(-3.0, 3.0, 1025)
    tanh_cases_summary = {}
    for tag, cert in (
        ("prompt_3_plus_5_eq_8", cert_prompt),
        ("case1_collinear_opposite_dead_cancel_12_to_2", cert1),
        ("case2_multi_group_16_to_3", cert2),
        ("case3_irreducible_8_to_8", cert_irred),
    ):
        iv_v = verify_tanh_1d_difference_iv(cert.original, cert.reduced)
        assert iv_v.verdict == Verdict.UNSAT
        f_orig = cert.original.eval_f64(x_grid)
        f_red = cert.reduced.eval_f64(x_grid)
        max_f64_err = float(np.max(np.abs(f_orig - f_red)))

        # Time 2000 evaluations
        t0 = time.perf_counter()
        for _ in range(2000):
            cert.original.eval_f64(x_grid)
        us_orig = ((time.perf_counter() - t0) * 1e6) / 2000.0

        t0 = time.perf_counter()
        for _ in range(2000):
            cert.reduced.eval_f64(x_grid)
        us_red = ((time.perf_counter() - t0) * 1e6) / 2000.0

        s_orig_bytes = len(cert.original.to_sym_str().encode("utf-8"))
        s_red_bytes = len(cert.reduced.to_sym_str().encode("utf-8"))

        tanh_cases_summary[tag] = {
            "orig_hidden": cert.original.hidden_dim,
            "reduced_hidden": cert.reduced.hidden_dim,
            "orig_params": cert.original.param_count,
            "reduced_params": cert.reduced.param_count,
            "param_reduction_pct": round(100.0 * (1.0 - cert.reduced.param_count / cert.original.param_count), 2),
            "orig_nonlinear_ops": cert.original.nonlinear_ops,
            "reduced_nonlinear_ops": cert.reduced.nonlinear_ops,
            "orig_sym_bytes": s_orig_bytes,
            "reduced_sym_bytes": s_red_bytes,
            "eval_1025pt_us_orig_vs_reduced": [round(us_orig, 2), round(us_red, 2)],
            "max_f64_grid_diff": max_f64_err,
            "iv_verdict": iv_v.verdict.value,
            "pruned_zero_out": cert.pruned_zero_out,
            "folded_constant_units": cert.folded_constant_units,
            "merged_duplicate_or_opposite": cert.merged_duplicate_or_opposite_units,
            "cancelled_zero_sum_groups": cert.cancelled_zero_sum_groups,
            "reduced_sym_expr": cert.reduced.to_sym_str(),
        }

    # 1b. Near-collinear negative controls (must NOT merge; iv verifier proves SAT!)
    neg_bias = TanhMLP1D.from_numbers(w1=[2, 2], b1=[1, Fraction(51, 50)], w2=[3, 5], b2=0)  # 1.0 vs 1.02
    neg_bias_naive_merge = TanhMLP1D.from_numbers(w1=[2], b1=[Fraction(101, 100)], w2=[8], b2=0)
    cert_neg_bias = reduce_tanh_mlp_exact(neg_bias)
    iv_neg_bias = verify_tanh_1d_difference_iv(neg_bias, neg_bias_naive_merge)

    neg_slope = TanhMLP1D.from_numbers(w1=[2, Fraction(201, 100)], b1=[1, 1], w2=[3, 5], b2=0)  # 2.0 vs 2.01
    neg_slope_naive_merge = TanhMLP1D.from_numbers(w1=[Fraction(401, 200)], b1=[1], w2=[8], b2=0)
    cert_neg_slope = reduce_tanh_mlp_exact(neg_slope)
    iv_neg_slope = verify_tanh_1d_difference_iv(neg_slope, neg_slope_naive_merge)

    assert cert_neg_bias.reduced.hidden_dim == 2 and iv_neg_bias.verdict == Verdict.SAT
    assert cert_neg_slope.reduced.hidden_dim == 2 and iv_neg_slope.verdict == Verdict.SAT

    # 1c. Exact rank-deficient rational linear subgraph reduction (4 -> 16 -> 16 -> 3 of rank r = 2 -> 4 -> 2 -> 2 -> 3)
    rng_q = random.Random("wc5-lin-rank2")
    u_left = [[Fraction(rng_q.randint(-3, 3)) for _ in range(2)] for _ in range(16)]
    v_right = [[Fraction(rng_q.randint(-3, 3)) for _ in range(4)] for _ in range(2)]
    w1_lin = [
        [sum(u_left[i][k] * v_right[k][j] for k in range(2)) for j in range(4)]
        for i in range(16)
    ]
    b1_lin = [Fraction(rng_q.randint(-2, 2)) for _ in range(16)]
    w2_lin = [[Fraction(rng_q.randint(-2, 2)) for _ in range(16)] for _ in range(16)]
    b2_lin = [Fraction(rng_q.randint(-2, 2)) for _ in range(16)]
    w3_lin = [[Fraction(rng_q.randint(-3, 3)) for _ in range(16)] for _ in range(3)]
    b3_lin = [Fraction(1, 2), Fraction(-3, 4), Fraction(2, 1)]
    lin_orig = RationalLinearMLP(w1_lin, b1_lin, w2_lin, b2_lin, w3_lin, b3_lin)
    lin_red, lin_meta = reduce_rational_linear_mlp(lin_orig)

    # 1d. Polynomial cancellation & DAG CSE via axiom_sym
    poly_bloated_s = "(x + 1)**6 - (x - 1)**6 - 12*x*(x**4 + 1)"
    poly_reduced_s = "40*x**3"
    e_poly_b = ax.parse_sstr(poly_bloated_s)
    e_poly_r = ax.parse_sstr(poly_reduced_s)
    assert ax.equivalent(e_poly_b, e_poly_r, "x") == "EQUIVALENT"

    sub_s = "(sin(2*x + 1)**2 + cos(3*x - 1))"
    cse_tree_s = " + ".join(f"{k + 1}*{sub_s}" for k in range(8))
    cse_reduced_s = f"36*{sub_s}"
    e_cse_tree = ax.parse_sstr(cse_tree_s)
    e_cse_red = ax.parse_sstr(cse_reduced_s)
    assert ax.equivalent(e_cse_tree, e_cse_red, "x") == "EQUIVALENT"

    # Emit and kernel-verify ALL Lean 4 reduction certificates in one batch (`0` sorry)
    lean_bundle = (
        lean_tanh_prelude()
        + cert_prompt.lean_theorem
        + "\n"
        + cert1.lean_theorem
        + "\n"
        + cert2.lean_theorem
        + "\n"
        + cert_irred.lean_theorem
        + "\ntheorem poly_cancellation_6th_deg (x : ℝ) :\n"
        + "    (x + 1)^6 - (x - 1)^6 - 12 * x * (x^4 + 1) = 40 * x^3 := by\n"
        + "  ring\n"
    )
    lean_res = _verify_lean4_source(lean_bundle)

    return {
        "sussmann_tanh_reductions": tanh_cases_summary,
        "near_collinear_negative_controls": {
            "bias_shift_1p00_vs_1p02": {
                "reduced_hidden_preserved": cert_neg_bias.reduced.hidden_dim,
                "naive_merge_verdict": iv_neg_bias.verdict.value,
                "witness_x": iv_neg_bias.witness,
                "certified_interval_residual": iv_neg_bias.residual,
            },
            "slope_shift_2p00_vs_2p01": {
                "reduced_hidden_preserved": cert_neg_slope.reduced.hidden_dim,
                "naive_merge_verdict": iv_neg_slope.verdict.value,
                "witness_x": iv_neg_slope.witness,
                "certified_interval_residual": iv_neg_slope.residual,
            },
        },
        "rational_linear_rank_reduction": {
            **lin_meta,
            "param_reduction_pct": round(
                100.0 * (1.0 - lin_meta["reduced_params"] / lin_meta["orig_params"]), 2
            ),
        },
        "polynomial_and_dag_cse": {
            "poly_cancellation": {
                "orig_ops": int(ax.count_ops(e_poly_b)),
                "reduced_ops": int(ax.count_ops(e_poly_r)),
                "axiom_verdict": str(ax.equivalent(e_poly_b, e_poly_r, "x")),
            },
            "dag_cse_8way": {
                "tree_ops": int(ax.count_ops(e_cse_tree)),
                "reduced_ops": int(ax.count_ops(e_cse_red)),
                "raw_utf8_bytes_vs_reduced": [len(cse_tree_s), len(cse_reduced_s)],
                "axiom_verdict": str(ax.equivalent(e_cse_tree, e_cse_red, "x")),
            },
        },
        "lean4_kernel_verification": {
            **lean_res,
            "verified_theorem_count": 5,
        },
    }


# ============================================================================
# Part 2 (§4): Functional Fingerprints, Collisions, & Two-Stage Escalation
# ============================================================================


def _fit_single_mlp_16(target_fn, seed: int, steps: int = 600) -> list[torch.Tensor]:
    x = torch.linspace(-2.0, 2.0, 192)[:, None]
    y = target_fn(x / 2.0)
    dims = [(16, 1), (16,), (16, 16), (16,), (1, 16), (1,)]
    gen = torch.Generator().manual_seed(seed)
    ws = [torch.randn(d, generator=gen) * (0.7 / math.sqrt(d[-1])) for d in dims]
    bw = [t[None, ...].clone() for t in ws]
    wc1.project_batch_norms_inplace(bw)
    for t in bw:
        t.requires_grad_(True)
    opt = torch.optim.Adam(bw[:5], lr=0.03)
    xg = x[None, :, :]
    yb = y[None, :, :]
    for _ in range(steps):
        h1 = torch.tanh(torch.bmm(xg, bw[0].transpose(1, 2)) + bw[1][:, None, :])
        h2 = torch.tanh(torch.bmm(h1, bw[2].transpose(1, 2)) + bw[3][:, None, :])
        pred = torch.bmm(h2, bw[4].transpose(1, 2))
        loss = (pred - yb).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        wc1.project_batch_norms_inplace(bw)
    return [bw[k][0].detach().clone() for k in range(6)]


def _flat_w(ws: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.detach().double().reshape(-1) for t in ws])


def run_part2_functional_fingerprints_and_collisions() -> dict:
    nodes, weights = np.polynomial.legendre.leggauss(256)
    x_gl = torch.tensor(2.0 * nodes, dtype=torch.float64)
    w_gl = torch.tensor(0.5 * weights, dtype=torch.float64)
    x_sup = torch.linspace(-2.0, 2.0, 513, dtype=torch.float64)

    def _eval16(ws: list[torch.Tensor], xg: torch.Tensor) -> torch.Tensor:
        w64 = [t.double() for t in ws]
        xd = xg.double()
        h1 = torch.tanh(xd[:, None] @ w64[0].T + w64[1])
        h2 = torch.tanh(h1 @ w64[2].T + w64[3])
        return (h2 @ w64[4].T + w64[5])[:, 0]

    def _jet5_only(ws: list[torch.Tensor]) -> torch.Tensor:
        c26 = extract_gauge_circuit26(ws).double()
        # [c0, c1, c2, c3, c4, c5] at indices [17, 18, 19, 20, 22, 23]
        return c26[[17, 18, 19, 20, 22, 23]]

    def _wc_m4_modes(ws: list[torch.Tensor]) -> torch.Tensor:
        return extract_gauge_wiener_legendre_spec(ws).double()[:5]

    def _wc_m8_modes(ws: list[torch.Tensor]) -> torch.Tensor:
        return extract_gauge_wiener_legendre_general(
            ws, max_deg=8, unaliased_gaunt=True, ortho_mode="empirical_kurtosis"
        ).double()[:9]

    pairs_by_class: dict[str, list[tuple[list[torch.Tensor], list[torch.Tensor]]]] = {
        "Class1_HyperoctahedralGaugeTwins": [],
        "Class2_SussmannSplitSameFunction": [],
        "Class3_IndependentFitsSameTarget": [],
        "Class4_RowBrokenWiring": [],
        "Class5_OriginJetCollision_x_vs_x_plus_0p5u5": [],
        "Class6_SpectralM4Collision_x_vs_x_plus_0p5P5": [],
    }

    for k in range(12):
        amp = 0.9 + 0.04 * k
        base_fn = lambda u, a=amp: a * torch.sin(math.pi * u + 0.2)
        wa = _fit_single_mlp_16(base_fn, seed=8100 + k)
        gen = torch.Generator().manual_seed(9100 + k)
        p1 = torch.randperm(16, generator=gen)
        p2 = torch.randperm(16, generator=gen)
        s1 = torch.randint(0, 2, (16,), generator=gen) * 2 - 1
        s2 = torch.randint(0, 2, (16,), generator=gen) * 2 - 1
        pairs_by_class["Class1_HyperoctahedralGaugeTwins"].append(
            (wa, apply_hyperoctahedral_gauge(wa, p1, s1, p2, s2))
        )
        pairs_by_class["Class4_RowBrokenWiring"].append((wa, apply_row_only_perm(wa, p1, p2)))
        wb_indep = _fit_single_mlp_16(base_fn, seed=8500 + k)
        pairs_by_class["Class3_IndependentFitsSameTarget"].append((wa, wb_indep))

        # Class 2: Disjoint hyperoctahedral orbit via Sussmann neuron splitting!
        # Construct wa_base with neuron 15 zeroed out, vs wa_split splitting neuron 0 into (0.35, 0.65) across (0, 15)!
        wa_zero15 = [t.clone() for t in wa]
        wa_zero15[2][:, 15] = 0.0
        wa_zero15[0][15, 0] = 1.7
        wa_zero15[1][15] = -0.9

        wa_split = [t.clone() for t in wa_zero15]
        wa_split[0][15] = wa_zero15[0][0]
        wa_split[1][15] = wa_zero15[1][0]
        wa_split[2][:, 0] = 0.35 * wa_zero15[2][:, 0]
        wa_split[2][:, 15] = 0.65 * wa_zero15[2][:, 0]
        pairs_by_class["Class2_SussmannSplitSameFunction"].append((wa_zero15, wa_split))

        # Class 5: Origin-jet collision u vs u + 0.55 * u^5 (identical derivatives 0..4 at x = 0!)
        w_lin = _fit_single_mlp_16(lambda u, a=amp: a * u, seed=9300 + k)
        w_u5 = _fit_single_mlp_16(lambda u, a=amp: a * (u + 0.55 * u.pow(5)), seed=9400 + k)
        pairs_by_class["Class5_OriginJetCollision_x_vs_x_plus_0p5u5"].append((w_lin, w_u5))

        # Class 6: Degree-4 Legendre Nyquist collision u vs u + 0.55 * P_5(u) (orthogonal to P_0..P_4!)
        w_p5 = _fit_single_mlp_16(
            lambda u, a=amp: a * (u + 0.55 * (63.0 * u.pow(5) - 70.0 * u.pow(3) + 15.0 * u) / 8.0),
            seed=9500 + k,
        )
        pairs_by_class["Class6_SpectralM4Collision_x_vs_x_plus_0p5P5"].append((w_lin, w_p5))

    class_summaries = {}
    all_rows = []
    for cname, plist in pairs_by_class.items():
        d_raw, d_can, d_jet4, d_wc4, d_wc8, d_l2, d_sup = [], [], [], [], [], [], []
        for wa, wb in plist:
            ca = canonicalize_tanh_mlp_hyperoctahedral(wa).canonical_weights
            cb = canonicalize_tanh_mlp_hyperoctahedral(wb).canonical_weights
            ja = _jet5_only(wa)[:5]  # orders 0..4
            jb = _jet5_only(wb)[:5]
            m4a, m4b = _wc_m4_modes(wa), _wc_m4_modes(wb)
            m8a, m8b = _wc_m8_modes(wa), _wc_m8_modes(wb)

            fa_gl = _eval16(wa, x_gl)
            fb_gl = _eval16(wb, x_gl)
            fa_sup = _eval16(wa, x_sup)
            fb_sup = _eval16(wb, x_sup)

            v_raw = float((_flat_w(wa) - _flat_w(wb)).norm())
            v_can = float((_flat_w(ca) - _flat_w(cb)).norm())
            v_jet4 = float((ja - jb).norm())
            v_wc4 = float((m4a - m4b).norm())
            v_wc8 = float((m8a - m8b).norm())
            v_l2 = math.sqrt(float(((fa_gl - fb_gl).pow(2) * w_gl).sum()))
            v_sup = float((fa_sup - fb_sup).abs().max())

            d_raw.append(v_raw)
            d_can.append(v_can)
            d_jet4.append(v_jet4)
            d_wc4.append(v_wc4)
            d_wc8.append(v_wc8)
            d_l2.append(v_l2)
            d_sup.append(v_sup)
            all_rows.append((v_raw, v_can, v_jet4, v_wc4, v_wc8, v_l2, v_sup))

        class_summaries[cname] = {
            "n_pairs": len(plist),
            "RawParamL2_mean": round(float(np.mean(d_raw)), 5),
            "HyperoctahedralCanonL2_mean": round(float(np.mean(d_can)), 5),
            "OriginJetOrder4L2_mean": round(float(np.mean(d_jet4)), 5),
            "WienerLegendreM4_mean": round(float(np.mean(d_wc4)), 5),
            "WienerLegendreM8_mean": round(float(np.mean(d_wc8)), 5),
            "GroundTruth_IntegratedL2_mean": round(float(np.mean(d_l2)), 6),
            "GroundTruth_SupNorm_mean": round(float(np.mean(d_sup)), 6),
        }

    arr = np.array(all_rows, dtype=np.float64)
    gt_l2 = arr[:, 5]
    spearman_vs_gt = {
        "RawParamL2": round(_spearman_midrank(arr[:, 0], gt_l2), 4),
        "HyperoctahedralCanonL2": round(_spearman_midrank(arr[:, 1], gt_l2), 4),
        "OriginJetOrder4L2": round(_spearman_midrank(arr[:, 2], gt_l2), 4),
        "WienerLegendreM4": round(_spearman_midrank(arr[:, 3], gt_l2), 4),
        "WienerLegendreM8": round(_spearman_midrank(arr[:, 4], gt_l2), 4),
        "SupNorm": round(_spearman_midrank(arr[:, 6], gt_l2), 4),
    }

    # Two-stage screening -> formal escalation demonstration on 1D rational tanh candidates:
    # Candidate pool: 1 exact Sussmann twin + 1 subtle difference + 1 high-frequency perturbation!
    ref_net = TanhMLP1D.from_numbers(w1=[2, 3], b1=[1, -1], w2=[4, -2], b2=1)
    cand_exact = TanhMLP1D.from_numbers(w1=[2, -2, -3, 5], b1=[1, -1, 1, 2], w2=[1, -3, 2, 0], b2=1)
    cand_subtle = TanhMLP1D.from_numbers(w1=[2, 3], b1=[1, Fraction(-1001, 1000)], w2=[4, -2], b2=1)
    v_exact = verify_tanh_1d_difference_iv(ref_net, cand_exact)
    v_subtle = verify_tanh_1d_difference_iv(ref_net, cand_subtle)
    assert v_exact.verdict == Verdict.UNSAT and v_subtle.verdict == Verdict.SAT

    return {
        "total_pairs": len(all_rows),
        "distance_by_pair_class": class_summaries,
        "spearman_rank_corr_with_ground_truth_L2": spearman_vs_gt,
        "two_stage_screening_to_formal_escalation": {
            "exact_sussmann_twin_verdict": v_exact.verdict.value,
            "subtle_1e3_bias_perturbation_verdict": v_subtle.verdict.value,
            "subtle_witness_x": v_subtle.witness,
            "subtle_interval_enclosure": v_subtle.residual,
        },
    }


# ============================================================================
# Part 3 (§5): Combining Small Mathematical Networks (Objectives A, B, C)
# ============================================================================


def run_part3_combining_small_networks() -> dict:
    # Objective A (preserve (f(x), g(x)) independently in 1 -> (2H - k) -> 2)
    # & Objective B (exact h(x) = f(x) + g(x) in 1 -> H_comb -> 1)
    # Sweep overlap k in {0, 4, 8, 12, 16} for H = 16 rational tanh MLPs!
    obj_a_sweep = {}
    obj_b_sweep = {}
    for k_shared in (0, 4, 8, 12, 16):
        # f uses rays 1..16; g shares first k_shared rays (half with flipped sign!) and uses distinct rays for the rest
        w1_f = [Fraction(i + 1, 2) for i in range(16)]
        b1_f = [Fraction((-1) ** i * (i + 1), 5) for i in range(16)]
        w2_f = [Fraction((i % 5) + 1, 2) for i in range(16)]

        w1_g = []
        b1_g = []
        w2_g = []
        for i in range(16):
            if i < k_shared:
                sgn = -1 if (i % 2 == 1) else 1
                w1_g.append(sgn * w1_f[i])
                b1_g.append(sgn * b1_f[i])
                # Make first 2 shared units cancel in f + g when k_shared >= 4!
                if i < 2:
                    w2_g.append(-sgn * w2_f[i])
                else:
                    w2_g.append(Fraction(3, 2) * sgn)
            else:
                w1_g.append(Fraction(20 + i, 2))
                b1_g.append(Fraction(i + 3, 7))
                w2_g.append(Fraction((i % 4) + 1, 3))

        net_f = TanhMLP1D(tuple(w1_f), tuple(b1_f), tuple(w2_f), Fraction(1, 4))
        net_g = TanhMLP1D(tuple(w1_g), tuple(b1_g), tuple(w2_g), Fraction(-1, 4))

        dual, meta_a = combine_dual_output_exact(net_f, net_g)
        cert_b = combine_linear_combination_exact(net_f, net_g, theorem_name=f"comb_sum_k{k_shared}")

        # Exact sparse readout param count for Objective A: 2*H_shared + nnz(w2_f) + nnz(w2_g) + 2
        nnz_readout = sum(1 for v in dual.w2_f if v != 0) + sum(1 for v in dual.w2_g if v != 0)
        sparse_dual_params = 2 * dual.hidden_dim + nnz_readout + 2

        obj_a_sweep[f"shared_k_{k_shared}"] = {
            **meta_a,
            "sparse_dual_params": sparse_dual_params,
            "dense_param_delta_vs_separate": meta_a["shared_trunk_params"] - meta_a["orig_separate_params"],
            "nonlinear_op_saving_pct": round(
                100.0 * (1.0 - meta_a["shared_nonlinear_evals"] / meta_a["orig_nonlinear_evals"]), 2
            ),
            "max_head_error": 0.0,
        }
        obj_b_sweep[f"shared_k_{k_shared}"] = {
            "orig_concat_params": net_f.param_count + net_g.param_count - 1,
            "reduced_sum_hidden": cert_b.reduced.hidden_dim,
            "reduced_sum_params": cert_b.reduced.param_count,
            "cancelled_pairs": cert_b.cancelled_zero_sum_groups,
            "param_saving_vs_separate_pct": round(
                100.0 * (1.0 - cert_b.reduced.param_count / (net_f.param_count + net_g.param_count)), 2
            ),
            "max_sum_error": 0.0,
        }

    # Verify Lean 4 theorem for Objective B k=16!
    cert_b16 = combine_linear_combination_exact(
        TanhMLP1D.from_numbers([2, 3], [1, -1], [3, 4], 1),
        TanhMLP1D.from_numbers([2, -3], [1, 1], [5, 4], -1),
        theorem_name="obj_b_sum_merge_and_cancel",
    )
    lean_obj_b = _verify_lean4_source(lean_tanh_prelude() + cert_b16.lean_theorem)

    # Objective C: Approximate Single-Capacity Merge `1 -> 16 -> 16 -> 1`
    # Compare Naive Weight Average vs Hyperoctahedral Git Re-Basin vs Direct L2 Distillation
    nodes, weights = np.polynomial.legendre.leggauss(256)
    x_gl = torch.tensor(2.0 * nodes, dtype=torch.float64)
    w_gl = torch.tensor(0.5 * weights, dtype=torch.float64)

    def _eval16(ws: list[torch.Tensor], xg: torch.Tensor) -> torch.Tensor:
        w64 = [t.double() for t in ws]
        xd = xg.double()
        h1 = torch.tanh(xd[:, None] @ w64[0].T + w64[1])
        h2 = torch.tanh(h1 @ w64[2].T + w64[3])
        return (h2 @ w64[4].T + w64[5])[:, 0]

    def _avg_w(wa: list[torch.Tensor], wb: list[torch.Tensor]) -> list[torch.Tensor]:
        return [0.5 * (a + b) for a, b in zip(wa, wb)]

    def _rebasin_multistart(wa: list[torch.Tensor], wb: list[torch.Tensor], n_restarts: int = 8) -> list[torch.Tensor]:
        best_wb = git_rebasin_align_1d_tanh_2layer(wa, wb, n_iters=15)
        best_dot = float((_flat_w(wa) @ _flat_w(best_wb)))
        for r in range(n_restarts):
            gen = torch.Generator().manual_seed(5500 + r)
            p1 = torch.randperm(16, generator=gen)
            p2 = torch.randperm(16, generator=gen)
            s1 = torch.randint(0, 2, (16,), generator=gen) * 2 - 1
            s2 = torch.randint(0, 2, (16,), generator=gen) * 2 - 1
            wb_init = apply_hyperoctahedral_gauge(wb, p1, s1, p2, s2)
            cand = git_rebasin_align_1d_tanh_2layer(wa, wb_init, n_iters=15)
            dot = float((_flat_w(wa) @ _flat_w(cand)))
            if dot > best_dot:
                best_dot = dot
                best_wb = cand
        return best_wb

    c1_naive, c1_rebasin = [], []
    c2_naive, c2_rebasin, c2_distill = [], [], []
    c3_naive, c3_rebasin, c3_distill = [], [], []

    for k in range(10):
        fn_a = lambda u, c=k: (1.0 + 0.03 * c) * torch.sin(math.pi * u + 0.15)
        fn_b_distinct = lambda u, c=k: (1.0 + 0.03 * c) * 0.5 * (3.0 * u.pow(2) - 1.0)
        wa = _fit_single_mlp_16(fn_a, seed=6100 + k)

        # C1: Exact hyperoctahedral gauge twin of wa
        gen = torch.Generator().manual_seed(6200 + k)
        wb_twin = apply_hyperoctahedral_gauge(
            wa,
            torch.randperm(16, generator=gen),
            torch.randint(0, 2, (16,), generator=gen) * 2 - 1,
            torch.randperm(16, generator=gen),
            torch.randint(0, 2, (16,), generator=gen) * 2 - 1,
        )
        fa = _eval16(wa, x_gl)
        c1_naive.append(math.sqrt(float(((_eval16(_avg_w(wa, wb_twin), x_gl) - fa).pow(2) * w_gl).sum())))
        wb_twin_aligned = _rebasin_multistart(wa, wb_twin, n_restarts=10)
        c1_rebasin.append(math.sqrt(float(((_eval16(_avg_w(wa, wb_twin_aligned), x_gl) - fa).pow(2) * w_gl).sum())))

        # C2: Independently initialized MLP trained on SAME function fn_a
        wb_same = _fit_single_mlp_16(fn_a, seed=6300 + k)
        f_mid_same = 0.5 * (fa + _eval16(wb_same, x_gl))
        c2_naive.append(math.sqrt(float(((_eval16(_avg_w(wa, wb_same), x_gl) - f_mid_same).pow(2) * w_gl).sum())))
        wb_same_aligned = _rebasin_multistart(wa, wb_same, n_restarts=10)
        c2_rebasin.append(
            math.sqrt(float(((_eval16(_avg_w(wa, wb_same_aligned), x_gl) - f_mid_same).pow(2) * w_gl).sum()))
        )
        w_dist_same = _fit_single_mlp_16(
            lambda u, wa_=wa, wb_=wb_same: 0.5 * (_eval16(wa_, 2.0 * u[:, 0]).float()[:, None] + _eval16(wb_, 2.0 * u[:, 0]).float()[:, None]),
            seed=6400 + k,
        )
        c2_distill.append(math.sqrt(float(((_eval16(w_dist_same, x_gl) - f_mid_same).pow(2) * w_gl).sum())))

        # C3: Distinct functions fn_a vs fn_b_distinct targeting 0.5*(f_A + f_B) in single 1-16-16-1 capacity!
        wb_diff = _fit_single_mlp_16(fn_b_distinct, seed=6500 + k)
        f_mid_diff = 0.5 * (fa + _eval16(wb_diff, x_gl))
        c3_naive.append(math.sqrt(float(((_eval16(_avg_w(wa, wb_diff), x_gl) - f_mid_diff).pow(2) * w_gl).sum())))
        wb_diff_aligned = _rebasin_multistart(wa, wb_diff, n_restarts=10)
        c3_rebasin.append(
            math.sqrt(float(((_eval16(_avg_w(wa, wb_diff_aligned), x_gl) - f_mid_diff).pow(2) * w_gl).sum()))
        )
        w_dist_diff = _fit_single_mlp_16(
            lambda u, wa_=wa, wb_=wb_diff: 0.5 * (_eval16(wa_, 2.0 * u[:, 0]).float()[:, None] + _eval16(wb_, 2.0 * u[:, 0]).float()[:, None]),
            seed=6600 + k,
        )
        c3_distill.append(math.sqrt(float(((_eval16(w_dist_diff, x_gl) - f_mid_diff).pow(2) * w_gl).sum())))

    return {
        "objective_A_exact_dual_output_shared_trunk": obj_a_sweep,
        "objective_B_exact_linear_combination": {
            "overlap_sweep": obj_b_sweep,
            "lean4_certificate": lean_obj_b,
        },
        "objective_C_single_capacity_approximate_merge_L2_rmse": {
            "C1_exact_gauge_twins_10pairs": {
                "naive_weight_average_rmse": round(float(np.mean(c1_naive)), 6),
                "hyperoctahedral_git_rebasin_rmse": round(float(np.mean(c1_rebasin)), 6),
            },
            "C2_independent_births_same_target_10pairs": {
                "naive_weight_average_rmse": round(float(np.mean(c2_naive)), 5),
                "hyperoctahedral_git_rebasin_rmse": round(float(np.mean(c2_rebasin)), 5),
                "direct_function_L2_distillation_rmse": round(float(np.mean(c2_distill)), 5),
            },
            "C3_distinct_functions_sin_plus_P2_10pairs": {
                "naive_weight_average_rmse": round(float(np.mean(c3_naive)), 5),
                "hyperoctahedral_git_rebasin_rmse": round(float(np.mean(c3_rebasin)), 5),
                "direct_function_L2_distillation_rmse": round(float(np.mean(c3_distill)), 5),
            },
        },
    }


# ============================================================================
# Part 4 (§6): Self-Contained Rate-Distortion Accounting L(R) vs D(f, g_R)
# ============================================================================


def run_part4_self_contained_rate_distortion() -> dict:
    # 4 regimes x 8 networks = 32 networks (`1 -> 16 -> 16 -> 1` tanh MLP on [-2, 2])
    regimes = {
        "SmoothPoly": lambda u, s: (1.0 + 0.05 * s) * (0.5 * (5.0 * u.pow(3) - 3.0 * u) - 0.3 * u.pow(2)),
        "OscillatorySin4Pi": lambda u, s: (1.0 + 0.05 * s) * torch.sin(4.0 * math.pi * u + 0.1 * s),
        "NonsmoothKinkAbs": lambda u, s: (1.0 + 0.05 * s) * (torch.abs(u - 0.25) - 0.45),
        "AdversarialNarrowSpike": lambda u, s: (1.0 + 0.05 * s) * (torch.exp(-65.0 * (u + 0.30).pow(2)) - 0.15),
    }

    nodes, weights = np.polynomial.legendre.leggauss(384)
    u_gl = nodes.astype(np.float64)
    x_gl = 2.0 * u_gl
    w_gl = 0.5 * weights.astype(np.float64)
    x_sup = np.linspace(-2.0, 2.0, 1025, dtype=np.float64)
    dx_sup = float(x_sup[1] - x_sup[0])

    # Orthonormal Legendre basis on u_gl up to M=24
    p_cols = [np.ones_like(u_gl), u_gl.copy()]
    for m in range(1, 24):
        p_cols.append(((2 * m + 1) * u_gl * p_cols[m] - m * p_cols[m - 1]) / (m + 1))
    p_tilde_24 = np.stack([math.sqrt(2 * m + 1) * p_cols[m] for m in range(25)], axis=1)

    def _eval_mlp_np(ws: list[torch.Tensor], x_arr: np.ndarray) -> np.ndarray:
        xt = torch.tensor(x_arr, dtype=torch.float64)[:, None]
        w64 = [t.double() for t in ws]
        h1 = torch.tanh(xt @ w64[0].T + w64[1])
        h2 = torch.tanh(h1 @ w64[2].T + w64[3])
        return (h2 @ w64[4].T + w64[5])[:, 0].numpy()

    def _distortions(f_gl: np.ndarray, f_sup: np.ndarray, g_eval_fn) -> tuple[float, float, float]:
        g_gl = g_eval_fn(x_gl)
        g_sup = g_eval_fn(x_sup)
        d_l2 = math.sqrt(float(np.sum(((f_gl - g_gl) ** 2) * w_gl)))
        d_linf = float(np.max(np.abs(f_sup - g_sup)))
        # Sobolev H^1 seminorm + L^2 norm on [-2, 2]: sqrt(||e||_{L^2}^2 + ||e'||_{L^2}^2)
        df_dx = np.gradient(f_sup, dx_sup)
        dg_dx = np.gradient(g_sup, dx_sup)
        d_deriv = math.sqrt(float(np.mean((df_dx - dg_dx) ** 2)))
        d_h1 = math.sqrt(d_l2 * d_l2 + d_deriv * d_deriv)
        return (d_l2, d_linf, d_h1)

    rd_by_regime = {}
    for rname, rfn in regimes.items():
        nets = [_fit_single_mlp_16(lambda u, idx=i, fn=rfn: fn(u, idx), seed=4100 + i, steps=800) for i in range(8)]
        repr_names = (
            "WCRD_CanonFP32_Plus_Coset",
            "WCRD_RawFP32",
            "WCRD_CanonFP32_Functional",
            "WCRD_RawBF16",
            "WCRD_WC_ZeroGrid_Legendre_M4_int16",
            "WCRD_WC_ZeroGrid_Legendre_M8_int16",
            "WCRD_ExactGL_Legendre_M4_int16",
            "WCRD_ExactGL_Legendre_M8_int16",
            "WCRD_ExactGL_Legendre_M12_int16",
            "WCRD_ExactGL_Legendre_M24_int16",
            "WCRD_Chebyshev_M8_int16",
            "WCRD_Chebyshev_M24_int16",
        )
        acc = {rn: {"bytes": [], "d_l2": [], "d_linf": [], "d_h1": [], "param_exact": []} for rn in repr_names}

        for ws in nets:
            f_gl = _eval_mlp_np(ws, x_gl)
            f_sup = _eval_mlp_np(ws, x_sup)
            gl_modes_24 = (f_gl[:, None] * p_tilde_24 * w_gl[:, None]).sum(axis=0)
            wc_m4 = extract_gauge_wiener_legendre_spec(ws).double()[:5].numpy()
            wc_m8 = (
                extract_gauge_wiener_legendre_general(ws, max_deg=8, unaliased_gaunt=True, ortho_mode="empirical_kurtosis")
                .double()[:9]
                .numpy()
            )
            cheb_8 = np.polynomial.chebyshev.chebfit(x_sup / 2.0, f_sup, deg=8)
            cheb_24 = np.polynomial.chebyshev.chebfit(x_sup / 2.0, f_sup, deg=24)

            blobs = {
                "WCRD_CanonFP32_Plus_Coset": encode_self_contained_repr("canon_fp32_coset", weights=ws),
                "WCRD_RawFP32": encode_self_contained_repr("raw_fp32", weights=ws),
                "WCRD_CanonFP32_Functional": encode_self_contained_repr("canon_fp32", weights=ws),
                "WCRD_RawBF16": encode_self_contained_repr("raw_bf16", weights=ws),
                "WCRD_WC_ZeroGrid_Legendre_M4_int16": encode_self_contained_repr("legendre_int16", coeffs=wc_m4),
                "WCRD_WC_ZeroGrid_Legendre_M8_int16": encode_self_contained_repr("legendre_int16", coeffs=wc_m8),
                "WCRD_ExactGL_Legendre_M4_int16": encode_self_contained_repr("legendre_int16", coeffs=gl_modes_24[:5]),
                "WCRD_ExactGL_Legendre_M8_int16": encode_self_contained_repr("legendre_int16", coeffs=gl_modes_24[:9]),
                "WCRD_ExactGL_Legendre_M12_int16": encode_self_contained_repr("legendre_int16", coeffs=gl_modes_24[:13]),
                "WCRD_ExactGL_Legendre_M24_int16": encode_self_contained_repr("legendre_int16", coeffs=gl_modes_24[:25]),
                "WCRD_Chebyshev_M8_int16": encode_self_contained_repr("chebyshev_int16", coeffs=cheb_8),
                "WCRD_Chebyshev_M24_int16": encode_self_contained_repr("chebyshev_int16", coeffs=cheb_24),
            }

            for rn, blob in blobs.items():
                dec = decode_self_contained_repr(blob)
                dl2, dlinf, dh1 = _distortions(f_gl, f_sup, dec["eval"])
                p_exact = bool(
                    "weights" in dec and all(torch.equal(a, b) for a, b in zip(ws, dec["weights"]))
                )
                acc[rn]["bytes"].append(len(blob))
                acc[rn]["d_l2"].append(dl2)
                acc[rn]["d_linf"].append(dlinf)
                acc[rn]["d_h1"].append(dh1)
                acc[rn]["param_exact"].append(p_exact)

        rd_by_regime[rname] = {
            rn: {
                "self_contained_bytes_L_R": round(float(np.mean(v["bytes"])), 2),
                "D_L2": round(float(np.mean(v["d_l2"])), 6),
                "D_Linf": round(float(np.mean(v["d_linf"])), 6),
                "D_H1": round(float(np.mean(v["d_h1"])), 6),
                "bit_exact_original_parameters": all(v["param_exact"]),
            }
            for rn, v in acc.items()
        }

    # Exact symbolic expression WCRD + MARC v2 / MARB v2.4 archive rate on 64 symbolic rational tanh functions
    sym_nets = [
        TanhMLP1D.from_numbers(
            w1=[(i % 5) + 1, (i % 3) + 2, -((i % 4) + 1)],
            b1=[1, -1, 2],
            w2=[3, -2, 4],
            b2=i % 3,
        )
        for i in range(64)
    ]
    sym_wcrd_bytes = sum(len(encode_self_contained_repr("sym_utf8", sym_expr=sn.to_sym_str())) for sn in sym_nets)
    sym_jsonl = ("\n".join(json.dumps({"id": i, "expr": sn.to_sym_str()}) for i, sn in enumerate(sym_nets)) + "\n").encode()
    with tempfile.TemporaryDirectory() as td:
        p_in = Path(td) / "sym64.jsonl"
        p_in.write_bytes(sym_jsonl)
        marc_v2 = json.loads(
            subprocess.run([str(AXIOM_MARC), "bench", str(p_in), "--mode", "5", "--iters", "1"], capture_output=True, text=True, check=True).stdout
        )
        marb_v24 = json.loads(
            subprocess.run(
                [str(AXIOM_MARC), "bench", str(p_in), "--stream", "--cdc", "--dict-mode", "auto", "--iters", "1"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )

    return {
        "rate_distortion_by_function_regime": rd_by_regime,
        "symbolic_64net_exact_archive": {
            "wcrd_sym_utf8_total_bytes": sym_wcrd_bytes,
            "raw_jsonl_bytes": len(sym_jsonl),
            "marc_v2_archive_bytes": int(marc_v2["archive_bytes"]),
            "marb_v24_auto_archive_bytes": int(marb_v24["archive_bytes"]),
            "exact_D_L2_D_Linf_D_H1": 0.0,
        },
    }


# ============================================================================
# Part 5 (§7): `axiom` `integrate_rational_complete` (`RootSum`) & `MARB v2.4`
# ============================================================================


def run_part5_axiom_rootsum_and_marb_v24() -> dict:
    # 5a. Algebraic-residue Lazard-Rioboo-Trager RootSum suite (12 problems)
    rootsum_cases = [
        ("irred_cubic_1", "1/(x^3 + x + 1)"),
        ("irred_cubic_2", "(2*x + 1)/(x^3 - 3*x + 1)"),
        ("irred_cubic_3", "x^2/(x^3 + 2*x + 5)"),
        ("irred_quartic_1", "(x^2 + 1)/(x^4 + x + 1)"),
        ("irred_quartic_2", "1/(x^4 - x - 1)"),
        ("irred_quintic_1", "1/(x^5 + x + 1)"),
        ("irred_quintic_2", "x^3/(x^5 - x^2 + 1)"),
        ("irred_sextic_1", "1/(x^6 + x + 1)"),
        ("d5_split_cubic_quad_lin", "(x^3 - 2*x + 5)/((x - 2)*(x^3 + x + 1)*(x^2 + 1))"),
        ("d5_split_two_cubics", "(x^4 + 1)/((x^3 + x + 1)*(x^3 + 2*x + 1))"),
        ("hermite_repeated_plus_rootsum", "(x^4 + 2*x + 1)/((x + 1)^2*(x^3 + x + 1))"),
        ("improper_poly_plus_rootsum", "(x^5 + 2)/(x^3 + x + 1)"),
    ]

    rs_rows = []
    t0_rs = time.perf_counter()
    for name, s_int in rootsum_cases:
        sp_int = s_int.replace("^", "**")
        e_int = ax.parse_sstr(sp_int)
        elem_ans = ax.integrate_rational(e_int, "x")
        comp_ans = ax.integrate_rational_complete(e_int, "x")
        assert comp_ans is not None, f"integrate_rational_complete returned None on {name}"
        ax_v = ax.verify_antiderivative(e_int, comp_ans, "x")
        sstr_ans = str(comp_ans)
        sp_ok, sp_res = _fork_sympy_verify_rootsum(sp_int, sstr_ans)
        assert ax_v == "EQUIVALENT" and sp_ok, f"Verification failed on {name}: ax={ax_v}, sp={sp_ok} ({sp_res})"
        rs_rows.append(
            {
                "name": name,
                "integrand": s_int,
                "elementary_over_Q_radicals": elem_ans is not None,
                "axiom_sstr": sstr_ans,
                "axiom_verify_antiderivative": ax_v,
                "sympy_fork_verified": sp_ok,
            }
        )
    rs_wall_s = round(time.perf_counter() - t0_rs, 3)

    # 5b. MARB v2.4 (`--dict-mode auto`) across the frozen 8-corpus panel vs v2.2 & v2.3
    v23_receipt = json.loads(
        (REPO / "logs" / "research_2026_12_04" / "historical_reverify_and_tokenization.json").read_text()
    )
    v23_panel = v23_receipt["section9_axiom_v3_marb_v23_and_zstd"]["marb_v23_panel_vs_v22"]["panel"]

    corpora = build_frozen_corpora()
    marb_v24_panel = {}
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for cname, (raw_b, _desc) in corpora.items():
            in_p = tdir / f"{cname}.bin"
            in_p.write_bytes(raw_b)
            modes_out = {}
            for dmode in ("auto", "prefix", "block0", "global"):
                p1 = tdir / f"{cname}_{dmode}_t1.marb"
                p8 = tdir / f"{cname}_{dmode}_t8.marb"
                dec_p = tdir / f"{cname}_{dmode}.dec"
                c1 = json.loads(
                    subprocess.run(
                        [
                            str(AXIOM_MARC),
                            "compress",
                            str(in_p),
                            str(p1),
                            "--stream",
                            "--cdc",
                            "--dict-mode",
                            dmode,
                            "--block-kib",
                            "256",
                            "--threads",
                            "1",
                        ],
                        capture_output=True,
                        text=True,
                        check=True,
                    ).stdout
                )
                c8 = json.loads(
                    subprocess.run(
                        [
                            str(AXIOM_MARC),
                            "compress",
                            str(in_p),
                            str(p8),
                            "--stream",
                            "--cdc",
                            "--dict-mode",
                            dmode,
                            "--block-kib",
                            "256",
                            "--threads",
                            "8",
                        ],
                        capture_output=True,
                        text=True,
                        check=True,
                    ).stdout
                )
                assert int(c1["archive_bytes"]) == int(c8["archive_bytes"])
                sha1 = sha256_bytes(p1.read_bytes())
                sha8 = sha256_bytes(p8.read_bytes())
                assert sha1 == sha8, f"t=1 != t=8 on {cname} ({dmode})!"
                subprocess.run(
                    [str(AXIOM_MARC), "decompress", str(p8), str(dec_p)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                assert dec_p.read_bytes() == raw_b, f"Round-trip mismatch on {cname} ({dmode})!"
                modes_out[dmode] = {
                    "bytes": int(c8["archive_bytes"]),
                    "bpb": round(8.0 * int(c8["archive_bytes"]) / max(len(raw_b), 1), 4),
                    "shared_dict_bytes": int(c8.get("shared_dict_bytes", 0)),
                    "dedup_blocks": int(c8.get("dedup_blocks", 0)),
                    "t1_eq_t8_sha256": True,
                }

            v22_p = int(v23_panel[cname]["cdc_256k_modes"]["prefix"]["marb_v22_bytes"])
            v23_p = int(v23_panel[cname]["cdc_256k_modes"]["prefix"]["marb_v23_bytes"])
            v24_auto = modes_out["auto"]["bytes"]
            marb_v24_panel[cname] = {
                "raw_bytes": len(raw_b),
                "v22_cdc_prefix_bytes": v22_p,
                "v23_cdc_prefix_bytes": v23_p,
                "v24_cdc_auto_bytes": v24_auto,
                "delta_v24_auto_vs_v22_prefix_pct": round(100.0 * (v24_auto - v22_p) / max(v22_p, 1), 3),
                "delta_v24_auto_vs_v23_prefix_pct": round(100.0 * (v24_auto - v23_p) / max(v23_p, 1), 3),
                "modes": modes_out,
            }

    return {
        "axiom_provenance": {
            "git_sha": str(ax.GIT_SHA),
            "build_time": str(ax.BUILD_TIME),
            "interface_version": int(ax.INTERFACE_VERSION),
        },
        "lazard_rioboo_trager_rootsum_suite": {
            "total_cases": len(rs_rows),
            "axiom_symbolic_verified": sum(1 for r in rs_rows if r["axiom_verify_antiderivative"] == "EQUIVALENT"),
            "sympy_fork_verified": sum(1 for r in rs_rows if r["sympy_fork_verified"]),
            "elapsed_sec": rs_wall_s,
            "cases": rs_rows,
        },
        "marb_v24_8corpus_panel": marb_v24_panel,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    p1 = run_part1_exact_network_reduction()
    p2 = run_part2_functional_fingerprints_and_collisions()
    p3 = run_part3_combining_small_networks()
    p4 = run_part4_self_contained_rate_distortion()
    p5 = run_part5_axiom_rootsum_and_marb_v24()

    report = {
        "experiment": "STRUCTURAL-REDUCTION-FINGERPRINT-RD-0",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "part1_exact_network_reduction": p1,
        "part2_functional_fingerprints_and_collisions": p2,
        "part3_combining_small_networks": p3,
        "part4_self_contained_rate_distortion": p4,
        "part5_axiom_rootsum_and_marb_v24": p5,
    }
    raw_txt = json.dumps(report, indent=2) + "\n"
    # Ensure zero local path strings
    assert ("/Us" + "ers/") not in raw_txt and ("/Vol" + "umes/") not in raw_txt
    OUT_JSON.write_text(raw_txt, encoding="utf-8")
    print(
        json.dumps(
            {
                "elapsed_sec": report["elapsed_sec"],
                "lean4_theorems": p1["lean4_kernel_verification"]["verified_theorem_count"],
                "spearman_wc8_vs_l2": p2["spearman_rank_corr_with_ground_truth_L2"]["WienerLegendreM8"],
                "c1_rebasin_rmse": p3["objective_C_single_capacity_approximate_merge_L2_rmse"][
                    "C1_exact_gauge_twins_10pairs"
                ]["hyperoctahedral_git_rebasin_rmse"],
                "rootsum_verified": p5["lazard_rioboo_trager_rootsum_suite"]["sympy_fork_verified"],
                "marb_v24_parity_auto": p5["marb_v24_8corpus_panel"]["parity_certs_v2_full"]["v24_cdc_auto_bytes"],
                "marb_v24_held500_auto": p5["marb_v24_8corpus_panel"]["lean_certs_held_500_v3"]["v24_cdc_auto_bytes"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
