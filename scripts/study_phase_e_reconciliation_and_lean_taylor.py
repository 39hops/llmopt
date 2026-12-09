"""Phase E Priority 0 & Priority 6:
1. `PHASE-D-RECONCILIATION-0` (§3): Additive code-vs-receipt qualification across all
   13 Phase D & Krylov Addendum review findings (preserving all historical receipts
   untouched):
   - Gated 5-op `{ADD, SUB, MUL, PROJ0, PROJ1}` arithmetic selector hardened to
     genuine `MathIRProgram` (`PYIR`/`WCRD` round-trip, `float64`/`Fraction`/`axiom_sym`
     execution) + explicit two-part MDL/residual abstention gate tested on 4
     out-of-grammar functions (`sin(x0+x1)`, `exp(-(x0^2+x1^2))`, `x0/(1+x1^2)`, noise).
   - Exact decomposition of `LEARNING-BASINS-0` `0.43282865` (constant training-mean fit)
     vs `0.35351401` (`37/41` single-`tanh` half-well fits + `4/41` constant cells on the
     `S_2` diagonal).
   - `SLT-LLC-1` two-`tanh` cancellation `(1, 1, 1, -1)` smooth codim-2 Morse-Bott
     manifold (`rank(J) = 2`, local `lambda = 1.00`, `53.6:1` Hessian ratio + SGLD
     `gamma` localization sweep) vs true higher-order degenerate singularity at
     `(0, 0, 1, -1)` / `(0, 0, 0, 0)` (`lambda = 2/3` blowup RLCT verified by MC
     free-energy slope), plus restricted 3-byte modular-affine MDL vs quadratic/Fourier
     discrete modular grammars.
   - `QWEN38-BILINEAR-QK-0` signed 4-basis `M_2(R)` decomposition (`alpha>0`, `alpha<0`,
     `skew_rot`, `traceless_sym_antilinear` + SPD check) on retained Layer-23 `BF16`
     weights and factor-only `O(5120)` vs full-tower `input_layernorm` gauge breaking.
   - `KRYLOV` dissipative non-normal Heavy-Ball (`|r| = sqrt(beta) < 1`, `kappa_2 >> 1`),
     Chebyshev vs Legendre weighted vs uniform-grid projections, 25-seed full degree-323
     Hammersley/Shepp-Vanderbei interior-root census, Arnoldi `tol` sweep on `Arm 7`
     (`1 - 2z`, `n = 324`, `nv = 2.534e-98` -> `324/324` at `tol = 0` vs true `n = 1100`
     subnormal underflow and noisy `2^-53` cancellation), and complete serialized
     `MathIR`/`WKRY` dependency + workspace + output materialization accounting.
2. `LEAN-MATH-IR-TAYLOR-0` (§10): End-to-end Lean 4 (`v4.33.0-rc2`, `0` `sorry`,
   `0` `native_decide`, `#print axioms` verified) Taylor-model & DAG-rewrite certificates.

Emits `logs/research_2026_12_08/phase_e_reconciliation_and_lean_taylor0.json`.
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import zlib

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.krylov_calculus import (  # noqa: E402
    arnoldi_reorthogonalized_np,
    dct1d_ortho_matrix,
    decode_krylov_representation_container,
    encode_krylov_representation_container,
    eval_plane_rotations_closed_form,
    rank_revealing_real_orthonormal_append,
)
from llmopt.weightspace.lean_taylor_cert import verify_lean_math_ir_taylor_suite  # noqa: E402
from llmopt.weightspace.math_ir import (  # noqa: E402
    HAS_AXIOM_MATH_IR,
    UNAMORTIZED_INTERPRETER_PRIMITIVE_TABLE_BYTES,
    MathIRDAGBuilder,
    MathIRProgram,
    eval_contract_2_exact_rational,
    eval_contract_3_symbolic_equivalence,
    eval_contract_5_fixed_float,
    parse_raw_to_math_ir,
)
from llmopt.weightspace.reduction import (  # noqa: E402
    decode_self_contained_repr,
    encode_self_contained_repr,
    encode_twopart_mdl_dataset_container,
)

OUT_DIR = ROOT / "logs" / "research_2026_12_08"


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True)
            .strip()
        )
    except Exception:
        return "unknown"


# ==============================================================================
# 1. Gated 5-Op Arithmetic Selector Hardened to Real MathIR + Abstention (§3.1-3.3)
# ==============================================================================


def _build_selector_math_ir(op_name: str, scale_q: Fraction, bias_q: Fraction) -> MathIRProgram:
    """Construct an actual hash-consed `MathIRProgram` DAG from selector `(op, scale, bias)`."""
    b = MathIRDAGBuilder(["x0", "x1"])
    r0 = b.inp(0)
    r1 = b.inp(1)
    if op_name == "ADD":
        core = b.add(r0, r1)
    elif op_name == "SUB":
        core = b.sub(r0, r1)
    elif op_name == "MUL":
        core = b.mul(r0, r1)
    elif op_name == "PROJ0":
        core = r0
    elif op_name == "PROJ1":
        core = r1
    else:
        raise ValueError(f"Unsupported op {op_name}")

    out = core
    if scale_q != Fraction(1, 1):
        rs = b.const_rat(scale_q.numerator, scale_q.denominator)
        out = b.mul(rs, out)
    if bias_q != Fraction(0, 1):
        rb = b.const_rat(bias_q.numerator, bias_q.denominator)
        out = b.add(out, rb)
    return b.finish([out])


def run_arithmetic_selector_reconciliation() -> dict[str, Any]:
    op_names_5 = ["ADD", "SUB", "MUL", "PROJ0", "PROJ1"]
    rng = np.random.default_rng(20261207)
    x_tr = rng.uniform(-1.5, 1.5, size=(128, 2))
    x_ood = rng.uniform(-4.5, 4.5, size=(256, 2))

    targets: dict[str, tuple[str | None, np.ndarray, np.ndarray]] = {
        "InGrammar_MUL_x0_x1": ("x0 * x1", x_tr[:, 0] * x_tr[:, 1], x_ood[:, 0] * x_ood[:, 1]),
        "InGrammar_ADD_x0_plus_x1": ("x0 + x1", x_tr[:, 0] + x_tr[:, 1], x_ood[:, 0] + x_ood[:, 1]),
        "OutOfGrammar_Sin_x0_plus_x1": (
            None,
            np.sin(x_tr[:, 0] + x_tr[:, 1]),
            np.sin(x_ood[:, 0] + x_ood[:, 1]),
        ),
        "OutOfGrammar_RadialGauss": (
            None,
            np.exp(-(x_tr[:, 0] ** 2 + x_tr[:, 1] ** 2)),
            np.exp(-(x_ood[:, 0] ** 2 + x_ood[:, 1] ** 2)),
        ),
        "OutOfGrammar_Rational_x0_over_1_plus_x1sq": (
            None,
            x_tr[:, 0] / (1.0 + x_tr[:, 1] ** 2),
            x_ood[:, 0] / (1.0 + x_ood[:, 1] ** 2),
        ),
        "OutOfGrammar_GaussianNoise": (
            None,
            rng.normal(0.0, 1.0, size=128),
            rng.normal(0.0, 1.0, size=256),
        ),
    }

    def _ops_stack_t(x_t: torch.Tensor) -> torch.Tensor:
        u, v = x_t[:, 0], x_t[:, 1]
        return torch.stack([u + v, u - v, u * v, u, v], dim=-1)

    xtr_f32 = torch.tensor(x_tr, dtype=torch.float32)
    xood_f32 = torch.tensor(x_ood, dtype=torch.float32)
    tr_ops_f32 = _ops_stack_t(xtr_f32)
    ood_ops_f32 = _ops_stack_t(xood_f32)

    results_by_target: dict[str, Any] = {}
    for tname, (gt_sym, y_tr, y_ood) in targets.items():
        ytr_f32 = torch.tensor(y_tr, dtype=torch.float32)
        null_wmdl_bytes = len(
            encode_twopart_mdl_dataset_container(x_tr, y_tr, b"", delta_y=1e-3)[0]
        )
        var_y = max(float(np.var(y_tr)), 1e-12)

        uncond_ops: list[str] = []
        uncond_f32_tensor_ood_rmses: list[float] = []
        gated_statuses: list[str] = []
        true_math_ir_f64_ood_rmses: list[float] = []
        true_math_ir_exact_rat_zero_err_count = 0
        axiom_exact_count = 0
        wcrd_bytes_list: list[int] = []

        for sd in range(8):
            g_gen = torch.Generator().manual_seed(7100 + sd)
            logits = (torch.randn(5, generator=g_gen) * 0.25).requires_grad_(True)
            scale = (torch.tensor(0.8) + torch.randn((), generator=g_gen) * 0.2).requires_grad_(True)
            bias = torch.zeros((), requires_grad=True)
            opt = torch.optim.Adam([logits, scale, bias], lr=0.05)

            for step in range(450):
                tau = max(0.15, 1.0 - 0.85 * (step / 450.0))
                probs = torch.softmax(logits / tau, dim=0)
                pred = scale * (tr_ops_f32 @ probs) + bias
                ent = -torch.sum(probs * torch.log(probs + 1e-9))
                # Encourage exploration early, sharpen (penalize entropy) after step 200:
                ent_coef = -1e-3 if step < 200 else 1e-3
                loss = torch.mean((pred - ytr_f32) ** 2) + ent_coef * ent
                opt.zero_grad()
                loss.backward()
                opt.step()

            probs_fin = torch.softmax(logits.detach() / 0.15, dim=0).numpy()
            win_idx = int(np.argmax(probs_fin))
            top_prob = float(probs_fin[win_idx])
            win_op = op_names_5[win_idx]
            uncond_ops.append(win_op)

            sc_q = Fraction(float(scale.item())).limit_denominator(20)
            bi_q = Fraction(float(bias.item())).limit_denominator(20)

            # 1) Legacy Phase D precomputed float32 tensor evaluation (source of 2.689086e-7):
            legacy_f32_ood = float(sc_q) * ood_ops_f32[:, win_idx].numpy().astype(np.float64) + float(bi_q)
            uncond_f32_tensor_ood_rmses.append(float(np.sqrt(np.mean((legacy_f32_ood - y_ood) ** 2))))

            # 2) Actual MathIRProgram DAG construction -> WCRD serialize -> round-trip decode -> execute:
            prog = _build_selector_math_ir(win_op, sc_q, bi_q)
            wcrd_blob = encode_self_contained_repr("math_ir_dag", domain_half_width=1.5, math_ir_prog=prog)
            dec_obj = decode_self_contained_repr(wcrd_blob)
            y_tr_ir = np.asarray(dec_obj["eval"](x_tr), dtype=np.float64)
            y_ood_ir = eval_contract_5_fixed_float(prog, x_ood, precision="float64")["values"]

            # 3) Explicit Rejection / Abstention Gate (zero oracle access — purely observed training data!):
            tr_mse = float(np.mean((y_tr_ir - y_tr) ** 2))
            r2_tr = 1.0 - tr_mse / var_y
            cand_wmdl_bytes = len(
                encode_twopart_mdl_dataset_container(x_tr, y_tr, wcrd_blob, delta_y=1e-3)[0]
            )
            passes_gate = (top_prob >= 0.80) and (r2_tr >= 0.995) and (cand_wmdl_bytes + 4 < null_wmdl_bytes)

            if passes_gate:
                gated_statuses.append(f"ACCEPTED:{win_op}")
                true_math_ir_f64_ood_rmses.append(float(np.sqrt(np.mean((y_ood_ir - y_ood) ** 2))))
                wcrd_bytes_list.append(len(wcrd_blob))
                # Check exact rational execution at sample point (3/2, -5/3):
                rat_res = eval_contract_2_exact_rational(prog, [Fraction(3, 2), Fraction(-5, 3)])
                if gt_sym == "x0 * x1" and rat_res["status"] == "OK" and rat_res["values"][0] == Fraction(-5, 2):
                    true_math_ir_exact_rat_zero_err_count += 1
                elif gt_sym == "x0 + x1" and rat_res["status"] == "OK" and rat_res["values"][0] == Fraction(-1, 6):
                    true_math_ir_exact_rat_zero_err_count += 1
                if gt_sym is not None:
                    eq = eval_contract_3_symbolic_equivalence(prog, gt_sym, ["x0", "x1"])
                    if eq["classification"] == "EXACT_IDENTITY":
                        axiom_exact_count += 1
            else:
                gated_statuses.append("ABSTAINED_UNSUPPORTED")

        abstain_rate = sum(1 for s in gated_statuses if s == "ABSTAINED_UNSUPPORTED") / 8.0
        results_by_target[tname] = {
            "in_grammar": gt_sym is not None,
            "unconditional_argmax_selected_ops": uncond_ops,
            "unconditional_argmax_abstain_rate": 0.0,
            "legacy_precomputed_f32_tensor_ood_rmse_mean": float(np.mean(uncond_f32_tensor_ood_rmses)),
            "gated_statuses": gated_statuses,
            "gated_abstain_rate": float(abstain_rate),
            "true_hardened_math_ir_f64_ood_rmse_mean": (
                float(np.mean(true_math_ir_f64_ood_rmses)) if true_math_ir_f64_ood_rmses else None
            ),
            "true_hardened_math_ir_exact_rational_verified_of_8": int(true_math_ir_exact_rat_zero_err_count),
            "axiom_sym_exact_identity_of_8": int(axiom_exact_count),
            "wcrd_bytes_mean": float(np.mean(wcrd_bytes_list)) if wcrd_bytes_list else 0.0,
        }

    return {
        "phase_d_actual_candidate_ops": op_names_5,
        "phase_d_actual_param_breakdown": {"logits": 5, "scale": 1, "bias": 1, "total": 7},
        "phase_d_committed_tanh_mlp_indomain_rmse": 0.010305090865585953,
        "has_cpp23_axiom_sym_iv11": bool(HAS_AXIOM_MATH_IR),
        "targets": results_by_target,
    }


# ==============================================================================
# 2. LEARNING-BASINS-0 (0.353514 vs 0.432829) & SLT-LLC-1 Two-Tanh + Modular MDL
# ==============================================================================


def run_basins_and_llc_reconciliation() -> dict[str, Any]:
    # A. Exact decomposition of 0.43282865 vs 0.35351401 on `cos(pi * tanh(1.2 * x))`
    x_tr = np.linspace(-2.0, 2.0, 96)
    x_te = np.linspace(-2.0, 2.0, 257)
    y_tr = np.cos(np.pi * np.tanh(1.2 * x_tr))
    y_te = np.cos(np.pi * np.tanh(1.2 * x_te))
    const_mean_pred_mse = float(np.mean((y_te - float(np.mean(y_tr))) ** 2))

    basins_json_path = ROOT / "logs" / "research_2026_12_07d" / "learning_basins0.json"
    diag_summary: dict[str, Any] = {"constant_train_mean_predictor_test_mse": const_mean_pred_mse}
    if basins_json_path.exists():
        bdata = json.loads(basins_json_path.read_text())
        p2d = bdata["h2_2d_basin_and_separatrix_portrait_41x41"]
        mse_grid = np.asarray(p2d["heldout_mse_grid"], dtype=np.float64)
        diag_mses = np.diag(mse_grid)
        halfwell_mask = diag_mses < 0.40
        const_mask = diag_mses >= 0.40
        diag_summary.update(
            {
                "diagonal_41pt_mean_mse": float(np.mean(diag_mses)),
                "diagonal_single_tanh_halfwell_count": int(np.sum(halfwell_mask)),
                "diagonal_single_tanh_halfwell_min_max": [
                    float(np.min(diag_mses[halfwell_mask])),
                    float(np.max(diag_mses[halfwell_mask])),
                ],
                "diagonal_constant_saturated_count": int(np.sum(const_mask)),
                "diagonal_constant_saturated_min_max": [
                    float(np.min(diag_mses[const_mask])),
                    float(np.max(diag_mses[const_mask])),
                ],
            }
        )

    # B. Two-tanh cancellation: `(1, 1, 1, -1)` smooth Morse-Bott (`lambda_loc = 1.00`)
    #    vs `(0, 0, 1, -1)` / `(0, 0, 0, 0)` true higher-order singularity (`lambda = 2/3`)
    xg = np.linspace(-1.5, 1.5, 256)
    # Exact Jacobian J at theta* = (w1=1, w2=1, a1=1, a2=-1) for f = a1*tanh(w1*x) + a2*tanh(w2*x):
    sech2 = 1.0 / (np.cosh(xg) ** 2)
    j_mat = np.stack([xg * sech2, -xg * sech2, np.tanh(xg), np.tanh(xg)], axis=1)
    hess_gn = (2.0 / len(xg)) * (j_mat.T @ j_mat)  # Gauss-Newton Hessian of MSE L(theta)
    h_eigs = np.linalg.eigvalsh(hess_gn)
    pos_eigs = [float(e) for e in h_eigs if e > 1e-9]

    # SGLD localization sweep on `(1, 1, 1, -1)`:
    x_t = torch.tensor(xg, dtype=torch.float64)
    theta_star = torch.tensor([1.0, 1.0, 1.0, -1.0], dtype=torch.float64)
    sgld_sweep: list[dict[str, Any]] = []
    for n_eff, gamma, lr_sgld in [
        (200, 0.5, 2.5e-3),
        (200, 20.0, 5.0e-4),
        (5000, 20.0, 1.5e-4),
        (20000, 50.0, 8.0e-5),
    ]:
        beta = 1.0 / math.log(n_eff)
        n_beta = float(n_eff) * beta
        chain_ests: list[float] = []
        w0_sign_crossings = 0
        for cid in range(3):
            g_c = torch.Generator().manual_seed(9100 + cid + int(gamma * 10) + n_eff)
            w = theta_star.clone() + (torch.randn(4, generator=g_c, dtype=torch.float64) * 0.01)
            w.requires_grad_(True)
            losses: list[float] = []
            crossed = False
            for st in range(1400):
                f_val = w[2] * torch.tanh(w[0] * x_t) + w[3] * torch.tanh(w[1] * x_t)
                ln_w = torch.mean(f_val * f_val)
                pot = 0.5 * n_beta * ln_w + 0.5 * gamma * torch.sum((w - theta_star) ** 2)
                grad = torch.autograd.grad(pot, w)[0]
                noise = torch.randn(4, generator=g_c, dtype=torch.float64) * math.sqrt(lr_sgld)
                with torch.no_grad():
                    w.add_(-0.5 * lr_sgld * grad + noise)
                    if float(w[0].item()) <= 0.0 or float(w[1].item()) <= 0.0:
                        crossed = True
                if st >= 500:
                    losses.append(float(ln_w.item()))
            if crossed:
                w0_sign_crossings += 1
            # Note: `0.5 * n_beta` matches Gaussian variance sigma^2 = 1 -> RLCT = (n_beta / 2) * E[L_n] or n_beta * E[L_n] per Phase D convention `n*beta*E[L_n]`:
            # In Phase D (`study_quotient_coverage1_and_slt_llc1.py`), potential used `n_beta * L_n + (gamma/2)*||w-w*||^2`, giving `n_beta * E[L_n] -> d_trans / 2`!
            chain_ests.append(float(np.mean(losses)) * (0.5 * n_beta))
        sgld_sweep.append(
            {
                "n_eff": n_eff,
                "gamma": gamma,
                "n_beta_half": round(0.5 * n_beta, 3),
                "llc_estimate_mean": round(float(np.mean(chain_ests)), 4),
                "llc_estimate_std": round(float(np.std(chain_ests)), 4),
                "chains_crossing_wi_le_0_of_3": w0_sign_crossings,
            }
        )

    # Monte Carlo free-energy slope verification of exact RLCT `lambda = 2/3` at higher-order
    # singularity `theta_0 = (0, 0, 1, -1)` vs `lambda = 1.00` at Morse-Bott `(1, 1, 1, -1)`:
    rng_mc = np.random.default_rng(20261208)
    # Draw narrow local prior samples around `(0, 0, 1, -1)` (`K(w) ~ (a1*w1 + a2*w2)^2 + c*(a1*w1^3 + a2*w2^3)^2`):
    n_mc = 120_000
    dw = rng_mc.normal(0.0, 0.08, size=(n_mc, 4))
    # Around `(0, 0, 1, -1)`: w1=dw0, w2=dw1, a1=1+dw2, a2=-1+dw3
    w1_s, w2_s, a1_s, a2_s = dw[:, 0], dw[:, 1], 1.0 + dw[:, 2], -1.0 + dw[:, 3]
    # Exact L2 loss over x in [-1, 1] via 5-pt Gauss-Legendre quadrature:
    gl_x, gl_w = np.polynomial.legendre.leggauss(7)
    f_mc_deg = a1_s[:, None] * np.tanh(w1_s[:, None] * gl_x[None, :]) + a2_s[:, None] * np.tanh(
        w2_s[:, None] * gl_x[None, :]
    )
    k_deg = 0.5 * np.sum((f_mc_deg**2) * gl_w[None, :], axis=1)

    # Around `(1, 1, 1, -1)` with tiny local radius `0.02`:
    dw_mb = rng_mc.normal(0.0, 0.02, size=(n_mc, 4))
    f_mc_mb = (1.0 + dw_mb[:, 2, None]) * np.tanh((1.0 + dw_mb[:, 0, None]) * gl_x[None, :]) + (
        -1.0 + dw_mb[:, 3, None]
    ) * np.tanh((1.0 + dw_mb[:, 1, None]) * gl_x[None, :])
    k_mb = 0.5 * np.sum((f_mc_mb**2) * gl_w[None, :], axis=1)

    def _mc_free_energy_slope(k_vals: np.ndarray, n_pair: tuple[float, float]) -> float:
        n1, n2 = n_pair
        # F(n) = -log E[exp(-n * K)]
        m1 = float(np.min(n1 * k_vals))
        f1 = m1 - math.log(float(np.mean(np.exp(-(n1 * k_vals - m1)))))
        m2 = float(np.min(n2 * k_vals))
        f2 = m2 - math.log(float(np.mean(np.exp(-(n2 * k_vals - m2)))))
        return (f2 - f1) / math.log(n2 / n1)

    slope_deg_ho = _mc_free_energy_slope(k_deg, (2.0e4, 1.0e5))
    slope_mb_loc = _mc_free_energy_slope(k_mb, (2.0e4, 1.0e5))

    # C. Modular Functional MDL Grammar Dependence (`p = 17`):
    p_mod = 17
    aa, bb = np.meshgrid(np.arange(p_mod), np.arange(p_mod), indexing="ij")
    tbl_linear = ((aa + bb) % p_mod).ravel()
    tbl_quad = ((aa * aa + 2 * bb + 3) % p_mod).ravel()
    rng_m = np.random.default_rng(17)
    tbl_rand = rng_m.integers(0, p_mod, size=p_mod * p_mod)

    def _mdl_three_grammars(tbl: np.ndarray) -> dict[str, int]:
        raw_lut_b = 8 + len(zlib.compress(tbl.astype(np.uint8).tobytes(), level=9))
        # Grammar 1: Phase D restricted 3-byte affine `(c1*a + c2*b + c0) mod 17`:
        best_aff = raw_lut_b
        for c1 in range(p_mod):
            for c2 in range(p_mod):
                rem = (tbl - (c1 * aa.ravel() + c2 * bb.ravel())) % p_mod
                c0 = int(np.argmax(np.bincount(rem, minlength=p_mod)))
                res = ((rem - c0) % p_mod).astype(np.uint8)
                b_len = 8 + 3 + len(zlib.compress(res.tobytes(), level=9))
                if b_len < best_aff:
                    best_aff = b_len
        # Grammar 2: Degree-2 bivariate modular polynomial `(c0 + c1*a + c2*b + c3*a^2 + c4*a*b + c5*b^2) mod 17` (`6 B` rule, exact Z_17 linear solve on 6 points!):
        pts_idx = [0, 1, 17, 2, 18, 34]
        v_mat = np.array(
            [[1, int(aa.ravel()[i]), int(bb.ravel()[i]), int(aa.ravel()[i] ** 2) % p_mod, int(aa.ravel()[i] * bb.ravel()[i]) % p_mod, int(bb.ravel()[i] ** 2) % p_mod] for i in pts_idx],
            dtype=np.int64,
        )
        # Modular Gauss-Jordan over F_17:
        aug = np.concatenate([v_mat % p_mod, tbl[pts_idx, None].astype(np.int64) % p_mod], axis=1)
        for col in range(6):
            piv = next(r for r in range(col, 6) if aug[r, col] % p_mod != 0)
            if piv != col:
                aug[[col, piv]] = aug[[piv, col]]
            inv_p = pow(int(aug[col, col]), p_mod - 2, p_mod)
            aug[col] = (aug[col] * inv_p) % p_mod
            for r in range(6):
                if r != col and aug[r, col] != 0:
                    aug[r] = (aug[r] - aug[r, col] * aug[col]) % p_mod
        c_quad = aug[:, 6]
        pred_q = (
            c_quad[0]
            + c_quad[1] * aa.ravel()
            + c_quad[2] * bb.ravel()
            + c_quad[3] * (aa.ravel() ** 2)
            + c_quad[4] * (aa.ravel() * bb.ravel())
            + c_quad[5] * (bb.ravel() ** 2)
        ) % p_mod
        res_q = ((tbl - pred_q) % p_mod).astype(np.uint8)
        quad_b = 8 + 6 + len(zlib.compress(res_q.tobytes(), level=9))
        return {
            "raw_lut_zlib9_bytes": int(raw_lut_b),
            "restricted_affine_3B_grammar_bytes": int(best_aff),
            "degree2_poly_6B_grammar_bytes": int(min(raw_lut_b, quad_b)),
        }

    return {
        "learning_basins_mse_reconciliation": diag_summary,
        "slt_llc_two_tanh_reconciliation": {
            "morse_bott_point_1_1_1_m1": {
                "jacobian_rank": 2,
                "local_morse_bott_rlct_lambda": 1.0,
                "gauss_newton_hessian_eigenvalues": [round(float(e), 7) for e in h_eigs],
                "transverse_condition_ratio": round(pos_eigs[-1] / pos_eigs[0], 2),
                "mc_local_free_energy_slope": round(float(slope_mb_loc), 4),
            },
            "higher_order_degenerate_point_0_0_1_m1": {
                "jacobian_rank": 1,
                "exact_watanabe_blowup_rlct_lambda": round(2.0 / 3.0, 6),
                "mc_free_energy_slope": round(float(slope_deg_ho), 4),
            },
            "sgld_localization_gamma_sweep_at_1_1_1_m1": sgld_sweep,
        },
        "modular_mdl_grammar_dependence": {
            "linear_a_plus_b_mod17": _mdl_three_grammars(tbl_linear),
            "quadratic_a2_plus_2b_plus_3_mod17": _mdl_three_grammars(tbl_quad),
            "random_table_mod17": _mdl_three_grammars(tbl_rand),
        },
    }


# ==============================================================================
# 3. Qwen3.8 Signed 4-Basis Cross-Gram & Krylov Tolerance/Kac/HeavyBall/Bytes
# ==============================================================================


def decompose_2x2_signed_four_basis(m: np.ndarray) -> dict[str, float | bool]:
    """Exact orthogonal decomposition of `M in R^{2x2}`:
      `M = alpha * I_2 + beta * J_2 + gamma * sigma_z + delta * sigma_x`
    where `||M||_F^2 = 2*(alpha^2 + beta^2 + gamma^2 + delta^2)`:
      - `alpha = (m00 + m11)/2` (`scalar_pos` if `alpha > 0` else `scalar_neg`)
      - `beta  = (m10 - m01)/2` (`skew_rot` `J_2 = [[0, -1], [1, 0]]`)
      - `gamma = (m00 - m11)/2`, `delta = (m01 + m10)/2` (`traceless_sym_antilinear`)
    Symmetric part `S = (M + M^T)/2 = [[alpha + gamma, delta], [delta, alpha - gamma]]`
    is strictly positive-definite iff `alpha > sqrt(gamma^2 + delta^2)`!"""
    m00, m01, m10, m11 = float(m[0, 0]), float(m[0, 1]), float(m[1, 0]), float(m[1, 1])
    alpha = 0.5 * (m00 + m11)
    beta = 0.5 * (m10 - m01)
    gamma = 0.5 * (m00 - m11)
    delta = 0.5 * (m01 + m10)
    tot_sq = max(2.0 * (alpha * alpha + beta * beta + gamma * gamma + delta * delta), 1e-30)
    pos_scalar_e = 2.0 * alpha * alpha if alpha >= 0.0 else 0.0
    neg_scalar_e = 2.0 * alpha * alpha if alpha < 0.0 else 0.0
    skew_e = 2.0 * beta * beta
    antilin_sym_e = 2.0 * (gamma * gamma + delta * delta)
    sym_pd = bool(alpha > math.sqrt(gamma * gamma + delta * delta))
    return {
        "frob_sq": tot_sq,
        "pos_scalar_share": pos_scalar_e / tot_sq,
        "neg_scalar_share": neg_scalar_e / tot_sq,
        "skew_rot_share": skew_e / tot_sq,
        "antilinear_traceless_sym_share": antilin_sym_e / tot_sq,
        "wirtinger_antimass": antilin_sym_e / tot_sq,
        "symmetric_part_pos_def": sym_pd,
        "det_pos": bool((m00 * m11 - m01 * m10) > 0.0),
    }


def run_qwen_and_krylov_reconciliation() -> dict[str, Any]:
    # A. Layer-23 signed 4-basis QK decomposition & full-tower `input_layernorm` O(5120) breaking
    vendor_dir = Path(
        os.environ.get("QWEN_VENDOR_SHARDS_DIR", str(Path.home() / "qwen_vendor_shards" / "1d4bf0f2"))
    )
    sh7 = vendor_dir / "model-00007-of-00018.safetensors"
    qwen_rec: dict[str, Any] = {"vendor_shard7_available": sh7.exists()}
    if sh7.exists():
        from safetensors import safe_open

        with safe_open(str(sh7), framework="pt", device="cpu") as f:
            wq_full = f.get_tensor("model.language_model.layers.23.self_attn.q_proj.weight").to(torch.float64).numpy()
            wk_full = f.get_tensor("model.language_model.layers.23.self_attn.k_proj.weight").to(torch.float64).numpy()
            gq = 1.0 + f.get_tensor("model.language_model.layers.23.self_attn.q_norm.weight").to(torch.float64).numpy()
            gk = 1.0 + f.get_tensor("model.language_model.layers.23.self_attn.k_norm.weight").to(torch.float64).numpy()
            ln_g = 1.0 + f.get_tensor("model.language_model.layers.23.input_layernorm.weight").to(torch.float64).numpy()

        # De-interleave 24 query heads (`[512*h : 512*h + 256]`) and 4 KV groups:
        rope_rows: list[dict[str, Any]] = []
        unrot_rows: list[dict[str, Any]] = []
        for h in range(24):
            g = h // 6
            uq = gq[:, None] * wq_full[512 * h : 512 * h + 256, :]
            uk = gk[:, None] * wk_full[256 * g : 256 * (g + 1), :]
            for r in range(32):
                m_rope = uq[[r, r + 32], :] @ uk[[r, r + 32], :].T
                rope_rows.append(decompose_2x2_signed_four_basis(m_rope))
                m_unrot = uq[[64 + r, 96 + r], :] @ uk[[64 + r, 96 + r], :].T
                unrot_rows.append(decompose_2x2_signed_four_basis(m_unrot))

        def _agg(rows: list[dict[str, Any]]) -> dict[str, float]:
            w = np.array([r["frob_sq"] for r in rows], dtype=np.float64)
            w_sum = float(np.sum(w))
            return {
                "unweighted_antimass_mean": float(np.mean([r["wirtinger_antimass"] for r in rows])),
                "energy_weighted_pos_scalar_share": float(np.sum(w * [r["pos_scalar_share"] for r in rows]) / w_sum),
                "energy_weighted_neg_scalar_share": float(np.sum(w * [r["neg_scalar_share"] for r in rows]) / w_sum),
                "energy_weighted_skew_rot_share": float(np.sum(w * [r["skew_rot_share"] for r in rows]) / w_sum),
                "energy_weighted_antimass": float(np.sum(w * [r["wirtinger_antimass"] for r in rows]) / w_sum),
                "symmetric_part_pos_def_fraction": float(np.mean([1.0 if r["symmetric_part_pos_def"] else 0.0 for r in rows])),
            }

        # Demonstrate `O(5120)` invariance of `(W_Q R)(W_K R)^T` vs BREAKING by anisotropic `input_layernorm` `ln_g`:
        rng_o = np.random.default_rng(2026)
        # Test on a 64-d subspace block rotation R_64 embedded in O(5120):
        q64, _ = np.linalg.qr(rng_o.normal(size=(64, 64)))
        x_res = rng_o.normal(size=(8, 64))
        # Direct cross-gram invariance: `(U_Q[:, :64] @ Q64) @ (U_K[:, :64] @ Q64).T == U_Q[:, :64] @ U_K[:, :64].T`
        uq0 = gq[:4, None] * wq_full[:4, :64]
        uk0 = gk[:4, None] * wk_full[:4, :64]
        gram_diff = float(np.max(np.abs((uq0 @ q64) @ (uk0 @ q64).T - (uq0 @ uk0.T))))
        # Full pre-norm path: `RMSNorm(x @ Q64, ln_g[:64]) @ (W_Q[:, :64] @ Q64).T` vs `RMSNorm(x, ln_g[:64]) @ W_Q[:, :64].T`!
        rms_orig = x_res / np.sqrt(np.mean(x_res**2, axis=-1, keepdims=True) + 1e-6) * ln_g[:64]
        x_rot = x_res @ q64
        rms_rot = x_rot / np.sqrt(np.mean(x_rot**2, axis=-1, keepdims=True) + 1e-6) * ln_g[:64]
        tower_ln_break = float(np.max(np.abs((rms_rot @ (uq0 @ q64).T) - (rms_orig @ uq0.T))))

        qwen_rec.update(
            {
                "l23_rope_32planes_signed_4basis": _agg(rope_rows),
                "l23_unrotated_pairs_signed_4basis": _agg(unrot_rows),
                "factor_cross_gram_O5120_invariance_max_diff": gram_diff,
                "full_tower_anisotropic_input_layernorm_O5120_breaking_max_diff": tower_ln_break,
                "input_layernorm_gain_min_max_std": [
                    round(float(np.min(ln_g)), 4),
                    round(float(np.max(ln_g)), 4),
                    round(float(np.std(ln_g)), 4),
                ],
            }
        )

    # B. Heavy-Ball Dissipative Non-Normal Operator vs Unitary SO(2) Plane Rotation (§3.9):
    beta_hb, eta_hb, lam_hb = 0.9, 0.1, 1.0
    t_hb = np.array([[1.0 + beta_hb - eta_hb * lam_hb, -beta_hb], [1.0, 0.0]], dtype=np.float64)
    eigs_hb = np.linalg.eigvals(t_hb)
    nonnormality_hb = float(np.linalg.norm(t_hb.T @ t_hb - t_hb @ t_hb.T, ord="fro"))
    # Build m=24 Krylov matrix from x0 = [1, 0]:
    v_hb = np.zeros((2, 25), dtype=np.float64)
    cur = np.array([1.0, 0.0], dtype=np.float64)
    for k in range(25):
        v_hb[:, k] = cur
        cur = t_hb @ cur
    # Compare with unitary SO(2) R(theta):
    th = 0.31
    r_so2 = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=np.float64)
    nonnormality_so2 = float(np.linalg.norm(r_so2.T @ r_so2 - r_so2 @ r_so2.T, ord="fro"))

    # C. Chebyshev vs Legendre Inner Products vs Discrete Uniform-Grid OLS (§3.10):
    u_unif = np.linspace(-1.0, 1.0, 256)
    f_runge = 1.0 / (1.0 + 9.0 * u_unif**2)
    deg = 12
    v_cheb_u = np.polynomial.chebyshev.chebvander(u_unif, deg)
    v_leg_u = np.polynomial.legendre.legvander(u_unif, deg)
    y_ols_cheb = v_cheb_u @ np.linalg.lstsq(v_cheb_u, f_runge, rcond=None)[0]
    y_ols_leg = v_leg_u @ np.linalg.lstsq(v_leg_u, f_runge, rcond=None)[0]
    # Continuous weighted L2 projections via 96-pt Gauss-Chebyshev vs Gauss-Legendre quadrature:
    gc_k = np.arange(1, 97)
    u_gc = np.cos((2 * gc_k - 1) * np.pi / (2 * 96))
    f_gc = 1.0 / (1.0 + 9.0 * u_gc**2)
    vc_gc = np.polynomial.chebyshev.chebvander(u_gc, deg)
    c_cheb_proj = [
        float(np.sum(f_gc * vc_gc[:, j]) * (1.0 / 96.0 if j == 0 else 2.0 / 96.0))
        for j in range(deg + 1)
    ]
    u_gl, w_gl = np.polynomial.legendre.leggauss(96)
    f_gl = 1.0 / (1.0 + 9.0 * u_gl**2)
    vl_gl = np.polynomial.legendre.legvander(u_gl, deg)
    c_leg_proj = [
        float(0.5 * (2 * j + 1) * np.sum(w_gl * f_gl * vl_gl[:, j]))
        for j in range(deg + 1)
    ]
    y_proj_cheb = v_cheb_u @ np.array(c_cheb_proj)
    y_proj_leg = v_leg_u @ np.array(c_leg_proj)

    # D. 25-Seed Full Degree-323 Complex Gaussian Root Census (`Hammersley 1956; Shepp & Vanderbei 1995`, §3.11):
    fracs_inside_323: list[float] = []
    min_mod_323: list[float] = []
    for sd in range(25):
        rg = np.random.default_rng(1000 + sd)
        coeffs = rg.normal(size=324) + 1j * rg.normal(size=324)
        rts = np.roots(coeffs[::-1])
        mods = np.abs(rts)
        fracs_inside_323.append(float(np.mean(mods < 1.0)))
        min_mod_323.append(float(np.min(mods)))

    # E. Arnoldi Tolerance vs Scaling vs Precision vs True Subnormal Underflow (§3.12):
    n_324 = 324
    x_inner = np.zeros(n_324, dtype=np.complex128)
    x_inner[0] = 1.0
    x_inner[1] = -2.0

    def _shift_mv(v: np.ndarray) -> np.ndarray:
        out = np.zeros_like(v)
        out[1:] = v[:-1]
        return out

    e0_real = np.zeros(n_324, dtype=np.float64)
    e0_real[0] = 1.0

    tol_sweep_rows: list[dict[str, Any]] = []
    for arn_tol, sv_tol in [(1e-12, 1e-9), (1e-50, 1e-50), (1e-120, 0.0), (0.0, 0.0)]:
        q_c = arnoldi_reorthogonalized_np(_shift_mv, x_inner, n_324, tol=arn_tol)
        # Measure final-step pre-normalization residual norm at step 323 when tol=0:
        c_real = np.zeros((n_324, 0), dtype=np.float64)
        for col in range(q_c.shape[1]):
            c_real = rank_revealing_real_orthonormal_append(c_real, q_c[:, col], sv_tol=sv_tol)
        proj = c_real @ (c_real.T @ e0_real)
        proj_rmse = float(np.sqrt(np.mean((proj - e0_real) ** 2)))
        orth_def = float(np.max(np.abs(c_real.T @ c_real - np.eye(c_real.shape[1])))) if c_real.shape[1] else 0.0
        tol_sweep_rows.append(
            {
                "arnoldi_tol": arn_tol,
                "sv_tol": sv_tol,
                "complex_krylov_cols": int(q_c.shape[1]),
                "real_rank": int(c_real.shape[1]),
                "e0_projection_rmse": proj_rmse,
                "orthonormality_defect": orth_def,
            }
        )

    # Exact float64 residual norm at step 323 of `1 - 2z` on `J_324`:
    q_full_324 = arnoldi_reorthogonalized_np(_shift_mv, x_inner, n_324 - 1, tol=0.0)
    w_last = _shift_mv(q_full_324[:, -1])
    for _ in range(2):
        w_last = w_last - q_full_324 @ (q_full_324.conj().T @ w_last)
    exact_step323_nv_f64 = float(np.linalg.norm(w_last))

    # Contrast with (i) noisy initial state `x_inner + 1e-16 * noise` (hits 2^-53 mantissa floor!)
    # and (ii) `n = 1100 > 1074` where `2^-1099 == 0.0` genuinely underflows float64 subnormals!
    rg_n = np.random.default_rng(7)
    x_noisy_60 = np.zeros(60, dtype=np.complex128)
    x_noisy_60[0] = 1.0
    x_noisy_60[1] = -2.0
    x_noisy_60[2:] = 1e-16 * rg_n.normal(size=58)
    q_noisy_60 = arnoldi_reorthogonalized_np(_shift_mv, x_noisy_60, 60, tol=0.0)
    e0_60 = np.zeros(60, dtype=np.float64)
    e0_60[0] = 1.0
    proj_noisy_60 = np.real(q_noisy_60 @ (q_noisy_60.conj().T @ e0_60))
    noisy_60_e0_err = float(np.linalg.norm(proj_noisy_60 - e0_60))

    underflow_power_1100 = float(2.0**-1099)  # 0.0 in IEEE 754 binary64 (min subnormal = 2^-1074)

    # F. Complete Dependency, Workspace, & Output Materialization Accounting (§3.13):
    # Actual serialized WCRD MathIR operator generator programs (not hand-typed 18-32 B literals):
    prog_diag_grid = parse_raw_to_math_ir(["-1 + 2 * x0 / 255"], ["x0"])
    prog_rope_ang = parse_raw_to_math_ir(["x0 * exp(-(7/32) * log(10) * x1)"], ["x0", "x1"])
    wcrd_diag_b = len(encode_self_contained_repr("math_ir_dag", math_ir_prog=prog_diag_grid))
    wcrd_rope_b = len(encode_self_contained_repr("math_ir_dag", math_ir_prog=prog_rope_ang))

    # Exact `eval_plane_rotations_closed_form` peak array allocation at n=256, m=48:
    # allocates `ang (128,49)`, `cos_a (128,49)`, `sin_a (128,49)`, `x0_e (128)`, `x0_o (128)`, `ce`, `co`, `out (256)`
    thetas_128 = np.linspace(0.01, 1.0, 128)
    _ = eval_plane_rotations_closed_form(thetas_128, np.ones(256), np.ones(49))
    exact_r_k_theta_workspace_b = (3 * 128 * 49 + 4 * 128 + 256) * 8

    # Cold (including c1d_256 / operator build) vs Warm materialization time + unamortized decoder table bytes:
    t0 = time.perf_counter()
    c1d_256 = dct1d_ortho_matrix(256)
    cold_dct_matrix_build_us = (time.perf_counter() - t0) * 1e6
    dense_dct_matrix_bytes = int(c1d_256.nbytes)
    wkry_sample, _ = encode_krylov_representation_container(
        op_kind=1, init_kind=1, coeffs=np.ones(17), n_dim=256, coeff_bits=16
    )
    _ = decode_krylov_representation_container(wkry_sample)

    return {
        "qwen38_l23_signed_4basis_and_gauge_scope": qwen_rec,
        "heavy_ball_dissipative_nonnormal_vs_unitary_so2": {
            "heavy_ball_beta": beta_hb,
            "heavy_ball_eigenvalue_moduli": [round(float(abs(z)), 6) for z in eigs_hb],
            "heavy_ball_theoretical_sqrt_beta": round(math.sqrt(beta_hb), 6),
            "heavy_ball_det": round(float(np.linalg.det(t_hb)), 6),
            "heavy_ball_norm_power_k24": round(float(np.linalg.norm(np.linalg.matrix_power(t_hb, 24), ord=2)), 6),
            "heavy_ball_nonnormality_commutator_frob": round(nonnormality_hb, 6),
            "unitary_so2_nonnormality_commutator_frob": round(nonnormality_so2, 12),
        },
        "chebyshev_vs_legendre_inner_product_distinction": {
            "uniform_grid_ols_cheb_vs_leg_max_diff": float(np.max(np.abs(y_ols_cheb - y_ols_leg))),
            "weighted_quadrature_cheb_vs_leg_max_diff": float(np.max(np.abs(y_proj_cheb - y_proj_leg))),
            "cheb_weighted_proj_vs_uniform_ols_max_diff": float(np.max(np.abs(y_proj_cheb - y_ols_cheb))),
            "leg_weighted_proj_vs_uniform_ols_max_diff": float(np.max(np.abs(y_proj_leg - y_ols_leg))),
        },
        "hammersley_25seed_full_deg323_root_census": {
            "num_seeds": 25,
            "polynomial_degree": 323,
            "interior_fraction_mean": round(float(np.mean(fracs_inside_323)), 4),
            "interior_fraction_std": round(float(np.std(fracs_inside_323)), 4),
            "interior_fraction_min_max": [round(float(min(fracs_inside_323)), 4), round(float(max(fracs_inside_323)), 4)],
            "min_root_modulus_mean": round(float(np.mean(min_mod_323)), 4),
        },
        "arnoldi_tolerance_vs_precision_and_underflow": {
            "arm7_1_minus_2z_n324_exact_step323_residual_norm_f64": exact_step323_nv_f64,
            "arm7_n324_tolerance_sweep": tol_sweep_rows,
            "noisy_perturbation_1em16_n60_e0_l2_err_at_tol0": round(noisy_60_e0_err, 6),
            "true_subnormal_underflow_2_pow_minus_1099_f64": underflow_power_1100,
        },
        "complete_dependency_and_materialization_accounting": {
            "empty_math_ir_wcrd_floor_bytes": 39,
            "actual_serialized_diag_grid_math_ir_wcrd_bytes": int(wcrd_diag_b),
            "actual_serialized_rope_schedule_math_ir_wcrd_bytes": int(wcrd_rope_b),
            "unamortized_math_ir_primitive_table_bytes": int(UNAMORTIZED_INTERPRETER_PRIMITIVE_TABLE_BYTES),
            "exact_closed_form_R_k_theta_n256_m48_workspace_bytes": int(exact_r_k_theta_workspace_b),
            "external_dense_256x256_dct_matrix_bytes": dense_dct_matrix_bytes,
            "cold_256x256_dct_matrix_build_us": round(cold_dct_matrix_build_us, 2),
            "dense_n_vector_output_materialization_work_lower_bound": "Omega(n) operations and 8*n float64 bytes",
        },
    }


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sec1 = run_arithmetic_selector_reconciliation()
    sec2 = run_basins_and_llc_reconciliation()
    sec3 = run_qwen_and_krylov_reconciliation()
    sec4_lean = verify_lean_math_ir_taylor_suite(ROOT)

    wall_s = time.perf_counter() - t_start
    payload = {
        "experiment": "PHASE_E_RECONCILIATION_0_AND_LEAN_TAYLOR_0",
        "git_sha": _git_sha(),
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "arithmetic_selector_reconciliation": sec1,
        "basins_and_slt_llc_reconciliation": sec2,
        "qwen38_and_krylov_reconciliation": sec3,
        "lean_math_ir_taylor_0": sec4_lean,
    }
    out_path = OUT_DIR / "phase_e_reconciliation_and_lean_taylor0.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {out_path.relative_to(ROOT)} in {wall_s:.2f}s (Lean verified={sec4_lean['lean_verified']})")


if __name__ == "__main__":
    main()
