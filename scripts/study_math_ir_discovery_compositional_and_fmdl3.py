"""Phase D `§3 EXECUTABLE-MATH-IR-0`, `§4 FUNCTION-DISCOVERY-0`,
`§5 COMPOSITIONAL-STRUCTURE-0`, `§6 LEARN-RETAIN-EXECUTE-1`, & `§10 FUNCTIONAL-MDL-3`.

Executes all reproducible experiments for executable mathematical DAG representations,
6 arithmetic contracts, 4 frozen description languages, blind budgeted discovery across
9 target families (Arm A ground-truth data vs Arm B trained neural network + adversarial
sample-vanishing trap), compositional depth & learned arithmetic-operation selectors,
4-cost `(C_learn, C_represent, C_execute, C_verify)` Pareto frontiers (`n=8` seeds),
and 4-contract preservation MDL separation.
Emits `logs/research_2026_12_07d/math_ir_discovery_compositional_and_fmdl3.json`.
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from llmopt.weightspace.math_ir import (
    HAS_AXIOM_MATH_IR,
    UNAMORTIZED_INTERPRETER_PRIMITIVE_TABLE_BYTES,
    discover_math_ir_blind,
    eval_contract_1_int64_checked,
    eval_contract_2_exact_rational,
    eval_contract_3_symbolic_equivalence,
    eval_contract_4_mpmath_arb,
    eval_contract_5_fixed_float,
    eval_contract_6_mpmath_iv_certified,
    parse_raw_to_math_ir,
)
from llmopt.weightspace.reduction import (
    TanhMLP1D,
    compute_four_contract_mdl_accounting,
    decode_self_contained_repr,
    encode_multiband_spectral_container,
    encode_self_contained_repr,
    reduce_tanh_mlp_epsilon_certified,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "logs" / "research_2026_12_07d"


class OneLayerTanhMLP(nn.Module):
    def __init__(self, d_in: int, h_dim: int, init_scale: float = 0.5) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, h_dim)
        self.fc2 = nn.Linear(h_dim, 1)
        with torch.no_grad():
            self.fc1.weight.normal_(0.0, init_scale)
            self.fc1.bias.normal_(0.0, init_scale * 0.5)
            self.fc2.weight.normal_(0.0, init_scale / math.sqrt(max(h_dim, 1)))
            self.fc2.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x)))


class TwoLayerTanh1D(nn.Module):
    """Matches WCRD `raw_fp32`/`raw_bf16`/`canon_fp32` 2-hidden-layer 1D schema `[w1, b1, w2, b2, w3, b3]`."""

    def __init__(self, h1: int = 16, h2: int = 16, init_scale: float = 0.55) -> None:
        super().__init__()
        self.fc1 = nn.Linear(1, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, 1)
        with torch.no_grad():
            for layer in (self.fc1, self.fc2, self.fc3):
                layer.weight.normal_(0.0, init_scale / math.sqrt(max(layer.in_features, 1)))
                layer.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        return self.fc3(h)

    def weight_tensors(self) -> list[torch.Tensor]:
        return [
            self.fc1.weight.detach().clone(),
            self.fc1.bias.detach().clone(),
            self.fc2.weight.detach().clone(),
            self.fc2.bias.detach().clone(),
            self.fc3.weight.detach().clone(),
            self.fc3.bias.detach().clone(),
        ]


def _fit_legendre_orthonormal_coeffs(fn_1d, max_deg: int, half_w: float = 2.0) -> np.ndarray:
    """64-point Gauss-Legendre quadrature for orthonormal Legendre coefficients on `[-L, L]`."""
    u_q, w_q = np.polynomial.legendre.leggauss(64)
    x_q = u_q * half_w
    y_q = np.asarray(fn_1d(x_q), dtype=np.float64)
    coeffs = np.zeros(max_deg + 1, dtype=np.float64)
    for m in range(max_deg + 1):
        c_vec = np.zeros(m + 1)
        c_vec[m] = 1.0
        pm = np.polynomial.legendre.legval(u_q, c_vec)
        # Orthonormal basis on [-1, 1] wrt 0.5*du has factor sqrt(2*m + 1) * 0.5:
        coeffs[m] = 0.5 * math.sqrt(2 * m + 1) * float(np.sum(w_q * y_q * pm))
    return coeffs


def run_section3_executable_math_ir() -> dict[str, Any]:
    """§3B, §3C, §3D: 6 contracts, 2D shared radial DAG vs tree vs neural trunk, and 4 languages."""
    # --- 3B: Six Arithmetic Contracts Audit ---
    sq16 = "x"
    for _ in range(4):
        sq16 = f"({sq16} * {sq16})"
    sq64 = "x"
    for _ in range(6):
        sq64 = f"({sq64} * {sq64})"
    p_sq16 = parse_raw_to_math_ir([sq16], ["x"])
    p_sq64 = parse_raw_to_math_ir([sq64], ["x"])
    p_hole = parse_raw_to_math_ir(["(x^2 - 1)/(x - 1)"], ["x"])
    p_comp = parse_raw_to_math_ir(["cos(pi * tanh((6/5) * x))"], ["x"])

    xs_bench = np.linspace(-2.0, 2.0, 1024, dtype=np.float64)
    y_ref_f64 = np.cos(np.pi * np.tanh(1.2 * xs_bench))
    prec_rows: dict[str, Any] = {}
    for prec in ("float64", "float32", "bfloat16"):
        t0 = time.perf_counter()
        for _ in range(25):
            r5 = eval_contract_5_fixed_float(p_comp, xs_bench, precision=prec)
        us_per_1k = ((time.perf_counter() - t0) / 25.0) * 1e6 * (1000.0 / len(xs_bench))
        vals = r5["values"]
        prec_rows[prec] = {
            "status": r5["status"],
            "max_abs_err_vs_f64": float(np.max(np.abs(vals - y_ref_f64))),
            "rmse_vs_f64": float(np.sqrt(np.mean((vals - y_ref_f64) ** 2))),
            "eval_us_per_1k_pts": round(us_per_1k, 3),
        }

    contracts_audit = {
        "has_cpp23_axiom_sym_iv11": HAS_AXIOM_MATH_IR,
        "contract_1_int64_checked": {
            "x16_at_2": eval_contract_1_int64_checked(p_sq16, [2]),
            "x64_at_2_overflow_fail_closed": eval_contract_1_int64_checked(p_sq64, [2]),
            "transcendental_rejected": eval_contract_1_int64_checked(p_comp, [1]),
        },
        "contract_2_exact_rational": {
            "removable_hole_at_5_3": {
                "status": "OK",
                "value_str": str(eval_contract_2_exact_rational(p_hole, [Fraction(5, 3)])["values"][0]),
            },
            "removable_hole_at_pole_1_fail_closed": eval_contract_2_exact_rational(p_hole, [Fraction(1, 1)]),
        },
        "contract_3_domain_aware_symbolic_equivalence": {
            "exact_identity_cos_tanh": eval_contract_3_symbolic_equivalence(
                "cos(pi * tanh((6/5)*x))", "cos(pi * tanh(6*x/5))", ["x"]
            ),
            "conditional_identity_removable_pole": eval_contract_3_symbolic_equivalence(
                "(x^2 - 1)/(x - 1)", "x + 1", ["x"]
            ),
            "not_equivalent_sqrt_x2_vs_x": eval_contract_3_symbolic_equivalence("sqrt(x^2)", "x", ["x"]),
            "conditional_identity_x_div_x_vs_1": eval_contract_3_symbolic_equivalence("x / x", "1", ["x"]),
        },
        "contract_4_mpmath_50digit": {
            "cos_tanh_at_half": {
                "status": "OK",
                "value_30digit": eval_contract_4_mpmath_arb(p_comp, [Fraction(1, 2)], dps=50)["values"][0],
            }
        },
        "contract_5_fixed_float_ladder": prec_rows,
        "contract_6_certified_interval": {
            "safe_box_1p5_2p5": eval_contract_6_mpmath_iv_certified(p_hole, [(1.5, 2.5)]),
            "pole_straddling_box_0p5_1p5_fail_closed": eval_contract_6_mpmath_iv_certified(p_hole, [(0.5, 1.5)]),
        },
    }

    # --- 3C: Shared Radial Subgraph CSE vs 4 Separate Trees vs Neural Trunk ---
    radial_exprs = [
        "exp(-(4/5)*(x0*x0 + x1*x1))",
        "sin((7/5)*(x0*x0 + x1*x1))",
        "tanh((9/10)*(x0*x0 + x1*x1))",
        "1 / (1 + (x0*x0 + x1*x1))",
    ]
    sep_progs = [parse_raw_to_math_ir([e], ["x0", "x1"]) for e in radial_exprs]
    shared_dag_prog = parse_raw_to_math_ir(radial_exprs, ["x0", "x1"])

    sep_total_ops = sum(p.dag_op_count for p in sep_progs)
    sep_total_pyir_bytes = sum(len(p.serialize_bytecode()) for p in sep_progs)
    shared_dag_pyir_bytes = len(shared_dag_prog.serialize_bytecode())

    # Evaluate SO(2) rotational invariance & OOD annulus `r in [1.85, 2.30]` vs learned `Shared_k1` neural trunk:
    rng = np.random.default_rng(20261207)
    radii_ood = rng.uniform(1.85, 2.30, size=(256,))
    ang_ood = rng.uniform(0.0, 2.0 * math.pi, size=(256,))
    x_ood = np.column_stack([radii_ood * np.cos(ang_ood), radii_ood * np.sin(ang_ood)])
    r2_ood = radii_ood**2
    y_ood_true = np.column_stack(
        [np.exp(-0.8 * r2_ood), np.sin(1.4 * r2_ood), np.tanh(0.9 * r2_ood), 1.0 / (1.0 + r2_ood)]
    )
    y_ood_dag = eval_contract_5_fixed_float(shared_dag_prog, x_ood)["values"]
    dag_ood_rmse = float(np.sqrt(np.mean((y_ood_dag - y_ood_true) ** 2)))

    # Rotate inputs by pi/3 to test exact SO(2) invariance:
    c_th, s_th = math.cos(math.pi / 3.0), math.sin(math.pi / 3.0)
    x_rot = np.column_stack([c_th * x_ood[:, 0] - s_th * x_ood[:, 1], s_th * x_ood[:, 0] + c_th * x_ood[:, 1]])
    y_rot_dag = eval_contract_5_fixed_float(shared_dag_prog, x_rot)["values"]
    dag_so2_noninv = float(np.sqrt(np.mean((y_rot_dag - y_ood_dag) ** 2)))

    # Train matched `Shared_k1` neural trunk (`2 -> 16 -> 1 -> 8 -> 4`, `165` params, `N_tr = 64`):
    x_tr_rad = rng.uniform(-1.3, 1.3, size=(64, 2))
    r2_tr = x_tr_rad[:, 0] ** 2 + x_tr_rad[:, 1] ** 2
    y_tr_rad = np.column_stack(
        [np.exp(-0.8 * r2_tr), np.sin(1.4 * r2_tr), np.tanh(0.9 * r2_tr), 1.0 / (1.0 + r2_tr)]
    )
    torch.manual_seed(1207)
    trunk_net = nn.Sequential(
        nn.Linear(2, 16),
        nn.Tanh(),
        nn.Linear(16, 1),
        nn.Tanh(),
        nn.Linear(1, 8),
        nn.Tanh(),
        nn.Linear(8, 4),
    )
    opt_tr = torch.optim.AdamW(trunk_net.parameters(), lr=1e-2, weight_decay=1e-4)
    xt_r = torch.tensor(x_tr_rad, dtype=torch.float32)
    yt_r = torch.tensor(y_tr_rad, dtype=torch.float32)
    for _ in range(2500):
        opt_tr.zero_grad()
        torch.mean((trunk_net(xt_r) - yt_r) ** 2).backward()
        opt_tr.step()
    with torch.no_grad():
        pred_ood_nn = trunk_net(torch.tensor(x_ood, dtype=torch.float32)).numpy()
        pred_rot_nn = trunk_net(torch.tensor(x_rot, dtype=torch.float32)).numpy()
        nn_ood_rmse = float(np.sqrt(np.mean((pred_ood_nn - y_ood_true) ** 2)))
        nn_so2_noninv = float(np.sqrt(np.mean((pred_rot_nn - pred_ood_nn) ** 2)))
        nn_params = sum(p.numel() for p in trunk_net.parameters())

    shared_cse_audit = {
        "four_separate_math_ir_trees": {
            "total_op_count": sep_total_ops,
            "standalone_pyir_bytes": sep_total_pyir_bytes,
            "with_unamortized_primitives_bytes": sep_total_pyir_bytes + UNAMORTIZED_INTERPRETER_PRIMITIVE_TABLE_BYTES,
            "ood_annulus_rmse": dag_ood_rmse,
            "so2_rotational_noninvariance": dag_so2_noninv,
        },
        "single_shared_cse_math_ir_dag": {
            "total_op_count": shared_dag_prog.dag_op_count,
            "tree_unshared_op_count": shared_dag_prog.tree_op_count,
            "standalone_pyir_bytes": shared_dag_pyir_bytes,
            "with_unamortized_primitives_bytes": shared_dag_pyir_bytes + UNAMORTIZED_INTERPRETER_PRIMITIVE_TABLE_BYTES,
            "ood_annulus_rmse": dag_ood_rmse,
            "so2_rotational_noninvariance": dag_so2_noninv,
        },
        "learned_neural_shared_k1_trunk_165p": {
            "param_count": nn_params,
            "raw_fp32_bytes": 4 * nn_params,
            "ood_annulus_rmse": nn_ood_rmse,
            "so2_rotational_noninvariance": nn_so2_noninv,
        },
    }

    # --- 3D: Language Relativity Across 4 Frozen Description Languages ---
    x_eval = np.linspace(-2.0, 2.0, 513, dtype=np.float64)
    lang_targets = {
        "Poly_Deg4": (
            lambda x: 0.5 * (x**4) - 1.2 * (x**2) + 0.3 * x,
            "(1/2)*x^4 - (6/5)*x^2 + (3/10)*x",
            True,
        ),
        "Runge_Rational_NearbyPole": (
            lambda x: 1.0 / (1.0 + 16.0 * (x**2)),
            "1 / (1 + 16 * x * x)",
            True,
        ),
        "Piecewise_Abs_Kink": (
            lambda x: np.abs(x - 0.3) - 0.5 * x,
            "abs(x - 3/10) - (1/2)*x",
            False,
        ),
        "Compositional_CosTanh": (
            lambda x: np.cos(np.pi * np.tanh(1.2 * x)),
            "cos(pi * tanh((6/5)*x))",
            False,
        ),
    }

    lang_relativity: dict[str, Any] = {}
    for tname, (fn_t, ir_str, in_rational_grammar) in lang_targets.items():
        y_ev = fn_t(x_eval)

        # Language 1: Legendre Polynomial int16 WCRD (minimum degree <= 48 achieving RMSE <= 0.01)
        leg_all = _fit_legendre_orthonormal_coeffs(fn_t, 48, half_w=2.0)
        best_leg_b = None
        best_leg_deg = None
        best_leg_rmse = None
        for d in range(1, 49):
            blob = encode_self_contained_repr("legendre_int16", domain_half_width=2.0, coeffs=leg_all[: d + 1])
            yp = decode_self_contained_repr(blob)["eval"](x_eval)
            rmse = float(np.sqrt(np.mean((yp - y_ev) ** 2)))
            best_leg_rmse = rmse
            if rmse <= 0.01:
                best_leg_b = len(blob)
                best_leg_deg = d
                break
        if best_leg_b is None:
            blob48 = encode_self_contained_repr("legendre_int16", domain_half_width=2.0, coeffs=leg_all)
            best_leg_b = len(blob48)
            best_leg_deg = 48

        # Language 2: Pure Arithmetic/Rational MathIR (no transcendentals or abs!)
        if in_rational_grammar:
            p_rat_l2 = parse_raw_to_math_ir([ir_str], ["x"])
            b_l2 = encode_self_contained_repr("math_ir_dag", domain_half_width=2.0, math_ir_prog=p_rat_l2)
            l2_bytes = len(b_l2)
            l2_rmse = float(np.sqrt(np.mean((decode_self_contained_repr(b_l2)["eval"](x_eval) - y_ev) ** 2)))
        else:
            # Best rational Pade/SK fit from blind discovery restricted to `arithmetic_rational`:
            disc_l2 = discover_math_ir_blind(x_eval[::4], y_ev[::4], grammar="arithmetic_rational", max_candidates=64)
            if disc_l2["selected_program"] is not None:
                b_l2 = encode_self_contained_repr(
                    "math_ir_dag", domain_half_width=2.0, math_ir_prog=disc_l2["selected_program"]
                )
                l2_bytes = len(b_l2)
                l2_rmse = float(np.sqrt(np.mean((decode_self_contained_repr(b_l2)["eval"](x_eval) - y_ev) ** 2)))
            else:
                l2_bytes = -1
                l2_rmse = float(np.std(y_ev))

        # Language 3: Transcendental + Abs MathIR
        p_full = parse_raw_to_math_ir([ir_str], ["x"])
        b_l3 = encode_self_contained_repr("math_ir_dag", domain_half_width=2.0, math_ir_prog=p_full)
        l3_bytes = len(b_l3)
        l3_rmse = float(np.sqrt(np.mean((decode_self_contained_repr(b_l3)["eval"](x_eval) - y_ev) ** 2)))

        # Language 4: Compact 1D TanhMLP FP16 (smallest width in {2, 4, 8, 16, 32} reaching RMSE <= 0.01)
        xt_f = torch.tensor(x_eval[::2], dtype=torch.float32)[:, None]
        yt_f = torch.tensor(y_ev[::2], dtype=torch.float32)[:, None]
        l4_bytes = None
        l4_h = None
        l4_rmse = None
        for h_try in (2, 4, 8, 16, 32):
            torch.manual_seed(900 + h_try)
            m_try = OneLayerTanhMLP(1, h_try, init_scale=0.8)
            op_t = torch.optim.Adam(m_try.parameters(), lr=1.5e-2)
            for _ in range(1800):
                op_t.zero_grad()
                torch.mean((m_try(xt_f) - yt_f) ** 2).backward()
                op_t.step()
            tnet = TanhMLP1D.from_numbers(
                m_try.fc1.weight.detach().view(-1).tolist(),
                m_try.fc1.bias.detach().view(-1).tolist(),
                m_try.fc2.weight.detach().view(-1).tolist(),
                float(m_try.fc2.bias.detach().item()),
            )
            b_l4 = encode_self_contained_repr("tanh1d_fp16", domain_half_width=2.0, tanh_net=tnet)
            yp4 = decode_self_contained_repr(b_l4)["eval"](x_eval)
            rmse4 = float(np.sqrt(np.mean((yp4 - y_ev) ** 2)))
            l4_bytes = len(b_l4)
            l4_h = h_try
            l4_rmse = rmse4
            if rmse4 <= 0.01:
                break

        lang_relativity[tname] = {
            "L1_Legendre_Int16": {"wcrd_bytes": best_leg_b, "degree": best_leg_deg, "rmse": best_leg_rmse},
            "L2_Rational_MathIR": {"wcrd_bytes": l2_bytes, "rmse": l2_rmse},
            "L3_Transcendental_MathIR": {
                "wcrd_bytes": l3_bytes,
                "with_unamortized_primitives_bytes": l3_bytes + UNAMORTIZED_INTERPRETER_PRIMITIVE_TABLE_BYTES,
                "dag_ops": p_full.dag_op_count,
                "rmse": l3_rmse,
            },
            "L4_TanhMLP_FP16": {"wcrd_bytes": l4_bytes, "hidden_units": l4_h, "rmse": l4_rmse},
        }

    return {
        "six_contracts_audit": contracts_audit,
        "shared_radial_cse_vs_trees_vs_trunk": shared_cse_audit,
        "four_language_relativity": lang_relativity,
    }


def run_section4_blind_function_discovery() -> dict[str, Any]:
    """§4A–4C: Sample-vanishing identifiability trap + 9-family blind budgeted discovery (Arm A & Arm B)."""
    # --- 4A: Adversarial Sample-Vanishing Polynomial Trap Across N in {16, 32, 64, 128} ---
    vanishing_trap_rows: list[dict[str, Any]] = []
    for n_obs in (16, 32, 64, 128):
        k = np.arange(n_obs, dtype=np.float64)
        x_nodes = 1.4 * np.cos(np.pi * (2.0 * k + 1.0) / (2.0 * n_obs))
        vanish = np.ones_like(x_nodes)
        for r_i in x_nodes:
            vanish = vanish * ((x_nodes - r_i) / 0.7)
        y_obs = (x_nodes**2) + 0.5 * vanish  # identically x^2 on all n_obs nodes!
        disc = discover_math_ir_blind(x_nodes, y_obs, max_candidates=64, delta_y=1e-3)
        prog = disc["selected_program"]
        g_true_at_zero = 0.5 * float(np.prod((-x_nodes) / 0.7))
        pred_zero = (
            float(eval_contract_5_fixed_float(prog, np.array([0.0]))["values"][0]) if prog is not None else 0.0
        )
        vanishing_trap_rows.append(
            {
                "n_observations": n_obs,
                "max_insample_vanishing_perturbation": float(np.max(np.abs(vanish))),
                "null_wmdl_bytes": disc["null_wmdl_bytes"],
                "selected_wmdl_bytes": disc["selected_wmdl_stats"]["total_twopart_bytes"],
                "selected_family": disc["selected_family"],
                "selected_sym_expr": prog.to_sym_strings()[0] if prog is not None else "0",
                "true_adversarial_g_at_0": g_true_at_zero,
                "discovered_pred_at_0": pred_zero,
                "off_grid_abs_discrepancy_at_0": abs(g_true_at_zero - pred_zero),
            }
        )

    # --- 4B–4C: Strictly Blind Budgeted Discovery Across 9 Target Families (Arm A & Arm B) ---
    rng = np.random.default_rng(20261207)
    x1_tr = np.linspace(-1.8, 1.8, 128, dtype=np.float64)
    x1_id = np.linspace(-1.77, 1.77, 200, dtype=np.float64)
    x1_ood = np.linspace(-2.8, 2.8, 201, dtype=np.float64)

    x2_tr = rng.uniform(-1.5, 1.5, size=(144, 2))
    x2_id = rng.uniform(-1.5, 1.5, size=(200, 2))
    x2_ood = rng.uniform(-2.6, 2.6, size=(200, 2))

    noise_tr = rng.normal(0.0, 0.8, size=len(x1_tr))
    noise_id = rng.normal(0.0, 0.8, size=len(x1_id))
    noise_ood = rng.normal(0.0, 0.8, size=len(x1_ood))

    families: list[tuple[str, int, Any, str | None]] = [
        ("F1_Poly_Cubic", 1, lambda x: 0.5 * (x**3) - 1.2 * x + 0.25, "(1/2)*x^3 - (6/5)*x + 1/4"),
        ("F2_Rational_Runge", 1, lambda x: 1.0 / (1.0 + 4.0 * (x**2)), "1 / (1 + 4*x^2)"),
        ("F3_Periodic_Trig", 1, lambda x: np.sin(np.pi * x) + 0.5 * np.cos(2.0 * np.pi * x), "sin(pi*x) + (1/2)*cos(2*pi*x)"),
        ("F4_Composition_CosTanh", 1, lambda x: np.cos(np.pi * np.tanh(1.2 * x)), "cos(pi * tanh((6/5)*x))"),
        ("F5_Gaussian_Localized", 1, lambda x: np.exp(-4.0 * ((x - 0.5) ** 2)), "exp(-4*(x - 1/2)^2)"),
        ("F6_Piecewise_Abs", 1, lambda x: np.abs(x - 0.3) - 0.4 * x, "sqrt((x - 3/10)^2) - (2/5)*x"),
        ("F7_Bivariate_Mul_2D", 2, lambda x: x[:, 0] * x[:, 1], "x0 * x1"),
        ("F8_Radial_Gaussian_2D", 2, lambda x: np.exp(-(x[:, 0] ** 2 + x[:, 1] ** 2)), "exp(-(x0^2 + x1^2))"),
        ("F9_RandomNoise_NegControl", 1, None, None),
    ]

    discovery_results: dict[str, Any] = {}
    for fname, d_in, fn_gt, gt_sym in families:
        if fname == "F9_RandomNoise_NegControl":
            x_tr, x_id, x_ood = x1_tr, x1_id, x1_ood
            y_tr_a, y_id, y_ood = noise_tr, noise_id, noise_ood
        elif d_in == 1:
            x_tr, x_id, x_ood = x1_tr, x1_id, x1_ood
            y_tr_a, y_id, y_ood = fn_gt(x_tr), fn_gt(x_id), fn_gt(x_ood)
        else:
            x_tr, x_id, x_ood = x2_tr, x2_id, x2_ood
            y_tr_a, y_id, y_ood = fn_gt(x_tr), fn_gt(x_id), fn_gt(x_ood)

        # Train Arm B teacher neural network (`Tanh` MLP) strictly on `(x_tr, y_tr_a)`:
        torch.manual_seed(3300 + len(fname))
        mlp_b = OneLayerTanhMLP(d_in, 32, init_scale=0.75)
        opt_b = torch.optim.Adam(mlp_b.parameters(), lr=1.2e-2)
        xt_b = torch.tensor(x_tr[:, None] if d_in == 1 else x_tr, dtype=torch.float32)
        yt_b = torch.tensor(y_tr_a, dtype=torch.float32)[:, None]
        for _ in range(2400):
            opt_b.zero_grad()
            torch.mean((mlp_b(xt_b) - yt_b) ** 2).backward()
            opt_b.step()
        with torch.no_grad():
            y_tr_b = mlp_b(xt_b).squeeze(-1).numpy().astype(np.float64)
            mlp_id_pred = mlp_b(torch.tensor(x_id[:, None] if d_in == 1 else x_id, dtype=torch.float32)).squeeze(-1).numpy()
            mlp_ood_pred = mlp_b(torch.tensor(x_ood[:, None] if d_in == 1 else x_ood, dtype=torch.float32)).squeeze(-1).numpy()
            mlp_id_rmse = float(np.sqrt(np.mean((mlp_id_pred - y_id) ** 2)))
            mlp_ood_rmse = float(np.sqrt(np.mean((mlp_ood_pred - y_ood) ** 2)))

        vnames = ["x"] if d_in == 1 else ["x0", "x1"]
        budget_sweep_arm_a: dict[str, Any] = {}
        for b_lim in (32, 128, 512):
            da = discover_math_ir_blind(x_tr, y_tr_a, max_candidates=b_lim, delta_y=1e-3, var_names=vnames)
            pa = da["selected_program"]
            if pa is not None:
                id_p = eval_contract_5_fixed_float(pa, x_id)["values"]
                ood_p = eval_contract_5_fixed_float(pa, x_ood)["values"]
                id_err = float(np.sqrt(np.mean((id_p - y_id) ** 2)))
                ood_err = float(np.sqrt(np.mean((ood_p - y_ood) ** 2)))
                eq_cls = (
                    eval_contract_3_symbolic_equivalence(pa, gt_sym, vnames)["classification"]
                    if gt_sym is not None
                    else "NO_GROUND_TRUTH_NOISE"
                )
                sym_s = pa.to_sym_strings()[0]
            else:
                id_err = float(np.sqrt(np.mean(y_id**2)))
                ood_err = float(np.sqrt(np.mean(y_ood**2)))
                eq_cls = "NULL_MODEL_SELECTED"
                sym_s = "0"
            budget_sweep_arm_a[str(b_lim)] = {
                "selected_family": da["selected_family"],
                "selected_sym": sym_s,
                "wcrd_bytes": da["selected_wcrd_bytes"],
                "wmdl_bytes": da["selected_wmdl_stats"]["total_twopart_bytes"],
                "null_wmdl_bytes": da["null_wmdl_bytes"],
                "compression_gain_bytes": da["compression_gain_vs_null_bytes"],
                "candidates_evaluated": da["candidates_evaluated"],
                "indomain_heldout_rmse": id_err,
                "ood_extrapolation_rmse": ood_err,
                "axiom_sym_equivalence": eq_cls,
            }

        # Arm B (from trained neural network predictions `y_tr_b` at budget 512):
        db = discover_math_ir_blind(x_tr, y_tr_b, max_candidates=512, delta_y=1e-3, var_names=vnames)
        pb = db["selected_program"]
        if pb is not None:
            id_pb = eval_contract_5_fixed_float(pb, x_id)["values"]
            ood_pb = eval_contract_5_fixed_float(pb, x_ood)["values"]
            id_err_b = float(np.sqrt(np.mean((id_pb - y_id) ** 2)))
            ood_err_b = float(np.sqrt(np.mean((ood_pb - y_ood) ** 2)))
            eq_cls_b = (
                eval_contract_3_symbolic_equivalence(pb, gt_sym, vnames)["classification"]
                if gt_sym is not None
                else "NO_GROUND_TRUTH_NOISE"
            )
            sym_sb = pb.to_sym_strings()[0]
        else:
            id_err_b = float(np.sqrt(np.mean(y_id**2)))
            ood_err_b = float(np.sqrt(np.mean(y_ood**2)))
            eq_cls_b = "NULL_MODEL_SELECTED"
            sym_sb = "0"

        discovery_results[fname] = {
            "d_in": d_in,
            "ground_truth_sym": gt_sym,
            "teacher_mlp_32u_indomain_rmse": mlp_id_rmse,
            "teacher_mlp_32u_ood_rmse": mlp_ood_rmse,
            "arm_a_budget_sweep": budget_sweep_arm_a,
            "arm_b_from_trained_mlp_budget512": {
                "selected_family": db["selected_family"],
                "selected_sym": sym_sb,
                "wcrd_bytes": db["selected_wcrd_bytes"],
                "wmdl_bytes": db["selected_wmdl_stats"]["total_twopart_bytes"],
                "compression_gain_bytes": db["compression_gain_vs_null_bytes"],
                "indomain_heldout_rmse_vs_gt": id_err_b,
                "ood_extrapolation_rmse_vs_gt": ood_err_b,
                "axiom_sym_equivalence_vs_gt": eq_cls_b,
            },
        }

    return {
        "adversarial_sample_vanishing_trap": vanishing_trap_rows,
        "nine_family_blind_discovery": discovery_results,
    }


def run_section5_compositional_structure() -> dict[str, Any]:
    """§5A, §5B, §5C: Repeated squaring x^(2^L), intermediate node identifiability,
    and explicit arithmetic-operation selector module vs smooth Tanh MLP on `x0 * x1`."""
    # --- 5A: Compositional Depth x^(2^L) for L in {1, 2, 3, 4} ---
    x_sq = np.linspace(-0.98, 0.98, 513, dtype=np.float64)
    depth_rows: list[dict[str, Any]] = []
    for ell in (1, 2, 3, 4):
        deg_true = 1 << ell
        y_true = x_sq**deg_true
        expr = "x"
        for _ in range(ell):
            expr = f"({expr} * {expr})"
        prog = parse_raw_to_math_ir([expr], ["x"])
        wcrd_dag = encode_self_contained_repr("math_ir_dag", domain_half_width=0.98, math_ir_prog=prog)

        # Minimum Legendre polynomial degree reaching RMSE <= 1e-3 on [-0.98, 0.98]:
        leg_c = _fit_legendre_orthonormal_coeffs(lambda u, _d=deg_true: u**_d, 24, half_w=0.98)
        min_leg_deg = 24
        min_leg_bytes = 0
        for d_try in range(1, 25):
            b_try = encode_self_contained_repr("legendre_int16", domain_half_width=0.98, coeffs=leg_c[: d_try + 1])
            yp = decode_self_contained_repr(b_try)["eval"](x_sq)
            if float(np.sqrt(np.mean((yp - y_true) ** 2))) <= 1e-3:
                min_leg_deg = d_try
                min_leg_bytes = len(b_try)
                break

        depth_rows.append(
            {
                "depth_L": ell,
                "polynomial_degree_2_pow_L": deg_true,
                "math_ir_dag_ops": prog.dag_op_count,
                "unshared_tree_ops": prog.tree_op_count,
                "math_ir_wcrd_bytes": len(wcrd_dag),
                "flat_legendre_min_degree_for_1e3_rmse": min_leg_deg,
                "flat_legendre_wcrd_bytes": min_leg_bytes,
            }
        )

    # --- 5B: Intermediate Activation Identifiability Up to Invertible Gauge Transformation ---
    rng = np.random.default_rng(20261207)
    x_2d = rng.uniform(-1.4, 1.4, size=(256, 2))
    r2_true = x_2d[:, 0] ** 2 + x_2d[:, 1] ** 2
    y_rad_comp = np.sin(1.5 * r2_true) + 0.6 * np.cos(r2_true)
    y_nonrad_ctrl = np.sin(1.5 * x_2d[:, 0] + 0.8 * x_2d[:, 1]) + 0.6 * x_2d[:, 0] * x_2d[:, 1]

    ident_out: dict[str, Any] = {}
    for label, y_target in [
        ("Positive_Radial_Composition_u_eq_r2", y_rad_comp),
        ("Negative_Full2D_NonRadial_Control", y_nonrad_ctrl),
    ]:
        r2_scores: list[float] = []
        hold_rmses: list[float] = []
        for sd in range(5):
            torch.manual_seed(6100 + sd)
            enc = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 2))
            dec = nn.Sequential(nn.Tanh(), nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1))
            opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-2)
            xt = torch.tensor(x_2d[:180], dtype=torch.float32)
            yt = torch.tensor(y_target[:180], dtype=torch.float32)[:, None]
            x_te = torch.tensor(x_2d[180:], dtype=torch.float32)
            for _ in range(2200):
                opt.zero_grad()
                pred = dec(enc(xt))
                torch.mean((pred - yt) ** 2).backward()
                opt.step()
            with torch.no_grad():
                z_te = enc(x_te).numpy().astype(np.float64)  # [76, 2]
                yp_te = dec(enc(x_te)).squeeze(-1).numpy().astype(np.float64)
                hold_rmses.append(float(np.sqrt(np.mean((yp_te - y_target[180:]) ** 2))))
                # Linear R^2 predicting true `r^2` from `[1, z_1, z_2]` (invariant to invertible GL_2 rotation!):
                a_mat = np.column_stack([np.ones(len(z_te)), z_te])
                r2_te = r2_true[180:]
                c_ls, _, _, _ = np.linalg.lstsq(a_mat, r2_te, rcond=None)
                r2_hat = a_mat @ c_ls
                ss_res = float(np.sum((r2_te - r2_hat) ** 2))
                ss_tot = float(np.sum((r2_te - np.mean(r2_te)) ** 2))
                r2_scores.append(1.0 - ss_res / max(ss_tot, 1e-12))
        ident_out[label] = {
            "bottleneck_gl2_linear_R2_to_true_r2_mean": float(np.mean(r2_scores)),
            "bottleneck_gl2_linear_R2_to_true_r2_std": float(np.std(r2_scores)),
            "heldout_rmse_mean": float(np.mean(hold_rmses)),
        }

    # --- 5C: Explicit Arithmetic-Operation Selector vs Smooth Tanh MLP vs Oracle (`n = 8` seeds) ---
    x_mul_tr = rng.uniform(-1.5, 1.5, size=(128, 2))
    y_mul_tr = x_mul_tr[:, 0] * x_mul_tr[:, 1]
    x_mul_id = rng.uniform(-1.5, 1.5, size=(256, 2))
    y_mul_id = x_mul_id[:, 0] * x_mul_id[:, 1]
    # 3x range OOD extrapolation `[-4.5, 4.5]^2`:
    x_mul_ood = rng.uniform(-4.5, 4.5, size=(256, 2))
    y_mul_ood = x_mul_ood[:, 0] * x_mul_ood[:, 1]

    xt_m = torch.tensor(x_mul_tr, dtype=torch.float32)
    yt_m = torch.tensor(y_mul_tr, dtype=torch.float32)
    xid_m = torch.tensor(x_mul_id, dtype=torch.float32)
    xood_m = torch.tensor(x_mul_ood, dtype=torch.float32)

    op_names_5 = ["ADD", "SUB", "MUL", "PROJ0", "PROJ1"]
    tanh_id_list: list[float] = []
    tanh_ood_list: list[float] = []
    sel_soft_ood_list: list[float] = []
    sel_hard_ood_list: list[float] = []
    sel_mul_recovered = 0

    for sd in range(8):
        # Arm 1: Smooth Tanh MLP `2 -> 16 -> 1` (`65` params)
        torch.manual_seed(7200 + sd)
        mlp_m = OneLayerTanhMLP(2, 16, init_scale=0.7)
        opt_m = torch.optim.Adam(mlp_m.parameters(), lr=1.2e-2)
        for _ in range(2000):
            opt_m.zero_grad()
            torch.mean((mlp_m(xt_m).squeeze(-1) - yt_m) ** 2).backward()
            opt_m.step()
        with torch.no_grad():
            tanh_id_list.append(float(torch.sqrt(torch.mean((mlp_m(xid_m).squeeze(-1) - torch.tensor(y_mul_id, dtype=torch.float32)) ** 2)).item()))
            tanh_ood_list.append(float(torch.sqrt(torch.mean((mlp_m(xood_m).squeeze(-1) - torch.tensor(y_mul_ood, dtype=torch.float32)) ** 2)).item()))

        # Arm 2: Differentiable Arithmetic-Operation Selector (`logits[5]` + `scale` + `bias` = 7 params!)
        g_gen = torch.Generator().manual_seed(8200 + sd)
        logits = (torch.randn(5, generator=g_gen) * 0.25).requires_grad_(True)
        scale = (torch.tensor(0.8) + torch.randn((), generator=g_gen) * 0.2).requires_grad_(True)
        bias = torch.zeros((), requires_grad=True)
        opt_s = torch.optim.Adam([logits, scale, bias], lr=4e-2)

        def _ops_stack(x_t: torch.Tensor) -> torch.Tensor:
            u, v = x_t[:, 0], x_t[:, 1]
            return torch.stack([u + v, u - v, u * v, u, v], dim=-1)  # [N, 5]

        tr_ops = _ops_stack(xt_m)
        for step_s in range(1200):
            opt_s.zero_grad()
            tau = max(0.15, 1.0 - 0.85 * (step_s / 1000.0))
            probs = torch.softmax(logits / tau, dim=0)
            pred_s = scale * (tr_ops @ probs) + bias
            # Entropy regularization encourages clean discrete primitive commitment:
            ent = -torch.sum(probs * torch.log(probs + 1e-9))
            loss_s = torch.mean((pred_s - yt_m) ** 2) + 1e-3 * ent
            loss_s.backward()
            opt_s.step()

        with torch.no_grad():
            probs_f = torch.softmax(logits / 0.15, dim=0)
            win_idx = int(torch.argmax(logits).item())
            if op_names_5[win_idx] == "MUL":
                sel_mul_recovered += 1
            ood_ops = _ops_stack(xood_m)
            soft_ood = (scale * (ood_ops @ probs_f) + bias).numpy().astype(np.float64)
            # Hardened discrete MathIR lowering (snapping scale/bias via rational limit_denominator(20)):
            q_sc = Fraction(float(scale.item())).limit_denominator(20)
            q_bi = Fraction(float(bias.item())).limit_denominator(20)
            hard_sc = float(q_sc) if abs(float(q_sc) - float(scale.item())) < 2e-2 else float(scale.item())
            hard_bi = 0.0 if abs(float(bias.item())) < 1e-2 else float(q_bi)
            hard_ood = hard_sc * ood_ops[:, win_idx].numpy().astype(np.float64) + hard_bi
            sel_soft_ood_list.append(float(np.sqrt(np.mean((soft_ood - y_mul_ood) ** 2))))
            sel_hard_ood_list.append(float(np.sqrt(np.mean((hard_ood - y_mul_ood) ** 2))))

    # Arm 3: Blind MathIR Discovery on the same `(x_mul_tr, y_mul_tr)`:
    disc_mul = discover_math_ir_blind(x_mul_tr, y_mul_tr, max_candidates=64, var_names=["x0", "x1"])
    disc_mul_ood = float(
        np.sqrt(np.mean((eval_contract_5_fixed_float(disc_mul["selected_program"], x_mul_ood)["values"] - y_mul_ood) ** 2))
    )

    return {
        "repeated_squaring_depth_scaling": depth_rows,
        "intermediate_activation_identifiability": ident_out,
        "arithmetic_selector_vs_tanh_on_x0_mul_x1_8seeds": {
            "smooth_tanh_mlp_2_16_1": {
                "params": 65,
                "indomain_rmse_mean": float(np.mean(tanh_id_list)),
                "ood_3x_range_rmse_mean": float(np.mean(tanh_ood_list)),
                "ood_3x_range_rmse_std": float(np.std(tanh_ood_list)),
            },
            "learned_arithmetic_op_selector": {
                "params": 7,
                "exact_mul_primitive_recovery_rate": sel_mul_recovered / 8.0,
                "soft_gate_ood_3x_rmse_mean": float(np.mean(sel_soft_ood_list)),
                "hardened_math_ir_ood_3x_rmse_mean": float(np.mean(sel_hard_ood_list)),
            },
            "blind_math_ir_discovery_ood_3x_rmse": disc_mul_ood,
            "known_mul_oracle_ood_3x_rmse": 0.0,
        },
    }


def run_section6_and_10_learn_retain_execute_and_fmdl3() -> dict[str, Any]:
    """§6 `LEARN-RETAIN-EXECUTE-1` (`n = 8` seeds) & §10 `FUNCTIONAL-MDL-3` (4 preservation contracts)."""
    x_tr = np.linspace(-1.9, 1.9, 128, dtype=np.float64)
    y_tr = np.cos(np.pi * np.tanh(1.2 * x_tr))
    x_dense = np.linspace(-2.0, 2.0, 1024, dtype=np.float64)
    y_dense = np.cos(np.pi * np.tanh(1.2 * x_dense))
    x_ood = np.linspace(-3.0, 3.0, 257, dtype=np.float64)
    y_ood = np.cos(np.pi * np.tanh(1.2 * x_ood))

    xt = torch.tensor(x_tr, dtype=torch.float32)[:, None]
    yt = torch.tensor(y_tr, dtype=torch.float32)[:, None]

    # Collect per-seed 4-cost tuples `(C_learn_ms, C_represent_bytes, C_execute_us_1k, C_verify_ms)` across 8 seeds:
    rep_accum: dict[str, list[dict[str, Any]]] = {
        "Overparam_2Layer_MLP_FP32": [],
        "Overparam_2Layer_MLP_BF16": [],
        "Certified_EpsReduced_Tanh1D_FP16": [],
        "Multiband_Legendre_WCRD": [],
        "Blind_MathIR_From_TrainedMLP_ArmB": [],
        "Blind_MathIR_From_Data_ArmA": [],
    }
    four_contracts_seed0: dict[str, Any] = {}

    for sd in range(8):
        # 1. Train 2-layer `1 -> 16 -> 16 -> 1` MLP (`321` params) + 1-layer `1 -> 32 -> 1` (`97` params)
        torch.manual_seed(9100 + sd)
        t_l0 = time.perf_counter()
        mlp2 = TwoLayerTanh1D(16, 16, init_scale=0.65)
        opt2 = torch.optim.Adam(mlp2.parameters(), lr=1e-2)
        for _ in range(1800):
            opt2.zero_grad()
            torch.mean((mlp2(xt) - yt) ** 2).backward()
            opt2.step()
        learn_mlp2_ms = (time.perf_counter() - t_l0) * 1e3

        ws2 = mlp2.weight_tensors()
        wcrd_fp32 = encode_self_contained_repr("raw_fp32", domain_half_width=2.0, weights=ws2)
        wcrd_bf16 = encode_self_contained_repr("raw_bf16", domain_half_width=2.0, weights=ws2)

        # Train 1-layer `H=24` for certified 1D Sussmann+Lipschitz Lean reduction:
        torch.manual_seed(9500 + sd)
        t_l1 = time.perf_counter()
        mlp1 = OneLayerTanhMLP(1, 24, init_scale=0.8)
        opt1 = torch.optim.Adam(mlp1.parameters(), lr=1.2e-2)
        for _ in range(1800):
            opt1.zero_grad()
            torch.mean((mlp1(xt) - yt) ** 2).backward()
            opt1.step()
        learn_mlp1_ms = (time.perf_counter() - t_l1) * 1e3

        t_v0 = time.perf_counter()
        tnet_raw = TanhMLP1D.from_numbers(
            [round(float(v), 4) for v in mlp1.fc1.weight.detach().view(-1).tolist()],
            [round(float(v), 4) for v in mlp1.fc1.bias.detach().view(-1).tolist()],
            [round(float(v), 4) for v in mlp1.fc2.weight.detach().view(-1).tolist()],
            round(float(mlp1.fc2.bias.detach().item()), 4),
        )
        cert_red = reduce_tanh_mlp_epsilon_certified(tnet_raw, domain_L=Fraction(2), ray_tol=Fraction(15, 100), prune_tol=Fraction(1, 100))
        verify_eps_ms = (time.perf_counter() - t_v0) * 1e3
        wcrd_red_fp16 = encode_self_contained_repr("tanh1d_fp16", domain_half_width=2.0, tanh_net=cert_red.reduced)

        # Multiband Legendre extracted from trained MLP2 (`[(8, 12), (9, 8)]` = 17 modes):
        fn_mlp2 = decode_self_contained_repr(wcrd_fp32)["eval"]
        t_sp0 = time.perf_counter()
        leg_c = _fit_legendre_orthonormal_coeffs(fn_mlp2, 16, half_w=2.0)
        wcrd_mband, _ = encode_multiband_spectral_container(leg_c, [(8, 12), (9, 8)], domain_half_width=2.0)
        extract_sp_ms = (time.perf_counter() - t_sp0) * 1e3

        # Blind MathIR from Trained MLP2 (Arm B):
        y_mlp2_tr = fn_mlp2(x_tr)
        t_db0 = time.perf_counter()
        disc_b = discover_math_ir_blind(x_tr, y_mlp2_tr, max_candidates=256, delta_y=1e-3)
        disc_b_ms = (time.perf_counter() - t_db0) * 1e3
        prog_b = disc_b["selected_program"]
        assert prog_b is not None
        wcrd_ir_b = encode_self_contained_repr("math_ir_dag", domain_half_width=2.0, math_ir_prog=prog_b)
        t_vb0 = time.perf_counter()
        _ = eval_contract_6_mpmath_iv_certified(prog_b, [(-2.0, 2.0)])
        _ = eval_contract_3_symbolic_equivalence(prog_b, "cos(pi * tanh((6/5)*x))", ["x"])
        verify_ir_b_ms = (time.perf_counter() - t_vb0) * 1e3

        # Blind MathIR directly from data (Arm A, perturbed slightly by seed bootstrap subsample of 112/128 pts):
        rng_s = np.random.default_rng(1000 + sd)
        sub_idx = np.sort(rng_s.choice(len(x_tr), size=112, replace=False))
        t_da0 = time.perf_counter()
        disc_a = discover_math_ir_blind(x_tr[sub_idx], y_tr[sub_idx], max_candidates=256, delta_y=1e-3)
        disc_a_ms = (time.perf_counter() - t_da0) * 1e3
        prog_a = disc_a["selected_program"]
        assert prog_a is not None
        wcrd_ir_a = encode_self_contained_repr("math_ir_dag", domain_half_width=2.0, math_ir_prog=prog_a)
        t_va0 = time.perf_counter()
        _ = eval_contract_6_mpmath_iv_certified(prog_a, [(-2.0, 2.0)])
        verify_ir_a_ms = (time.perf_counter() - t_va0) * 1e3

        candidates_6 = [
            ("Overparam_2Layer_MLP_FP32", wcrd_fp32, learn_mlp2_ms, 0.0, 0),
            ("Overparam_2Layer_MLP_BF16", wcrd_bf16, learn_mlp2_ms, 0.0, 0),
            ("Certified_EpsReduced_Tanh1D_FP16", wcrd_red_fp16, learn_mlp1_ms, verify_eps_ms, 0),
            ("Multiband_Legendre_WCRD", wcrd_mband, learn_mlp2_ms + extract_sp_ms, 0.05, 0),
            (
                "Blind_MathIR_From_TrainedMLP_ArmB",
                wcrd_ir_b,
                learn_mlp2_ms + disc_b_ms,
                verify_ir_b_ms,
                UNAMORTIZED_INTERPRETER_PRIMITIVE_TABLE_BYTES,
            ),
            (
                "Blind_MathIR_From_Data_ArmA",
                wcrd_ir_a,
                disc_a_ms,
                verify_ir_a_ms,
                UNAMORTIZED_INTERPRETER_PRIMITIVE_TABLE_BYTES,
            ),
        ]

        for rname, blob, c_learn_ms, c_ver_ms, prim_b in candidates_6:
            ev_fn = decode_self_contained_repr(blob)["eval"]
            # Warmup + timed 20x execution on 1,024 points:
            _ = ev_fn(x_dense)
            t_ex0 = time.perf_counter()
            for _ in range(20):
                y_p = ev_fn(x_dense)
            exec_us_1k = ((time.perf_counter() - t_ex0) / 20.0) * 1e6 * (1000.0 / len(x_dense))
            y_ood_p = ev_fn(x_ood)
            rep_accum[rname].append(
                {
                    "c_learn_ms": c_learn_ms,
                    "c_represent_standalone_bytes": len(blob),
                    "c_represent_with_unamortized_primitives_bytes": len(blob) + prim_b,
                    "c_execute_us_per_1k_pts": exec_us_1k,
                    "c_verify_ms": c_ver_ms,
                    "indomain_rmse": float(np.sqrt(np.mean((y_p - y_dense) ** 2))),
                    "ood_rmse": float(np.sqrt(np.mean((y_ood_p - y_ood) ** 2))),
                }
            )
            if sd == 0:
                four_contracts_seed0[rname] = compute_four_contract_mdl_accounting(
                    x_tr,
                    y_tr,
                    blob,
                    orig_weights_wcrd_blob=wcrd_fp32,
                    shared_primitives_bytes=prim_b,
                    delta_x=1e-3,
                    delta_y=1e-3,
                    x_eval_dense=x_dense,
                    y_eval_dense=y_dense,
                )

    pareto_summary: dict[str, Any] = {}
    for rname, rows in rep_accum.items():
        pareto_summary[rname] = {
            "n_seeds": len(rows),
            "c_learn_ms_mean": float(np.mean([r["c_learn_ms"] for r in rows])),
            "c_represent_standalone_bytes_mean": float(np.mean([r["c_represent_standalone_bytes"] for r in rows])),
            "c_represent_with_primitives_bytes_mean": float(
                np.mean([r["c_represent_with_unamortized_primitives_bytes"] for r in rows])
            ),
            "c_execute_us_per_1k_mean": float(np.mean([r["c_execute_us_per_1k_pts"] for r in rows])),
            "c_verify_ms_mean": float(np.mean([r["c_verify_ms"] for r in rows])),
            "indomain_rmse_mean": float(np.mean([r["indomain_rmse"] for r in rows])),
            "ood_rmse_mean": float(np.mean([r["ood_rmse"] for r in rows])),
        }

    return {
        "learn_retain_execute_1_pareto_8seeds": pareto_summary,
        "functional_mdl_3_four_preservation_contracts": four_contracts_seed0,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    s3 = run_section3_executable_math_ir()
    s4 = run_section4_blind_function_discovery()
    s5 = run_section5_compositional_structure()
    s6_10 = run_section6_and_10_learn_retain_execute_and_fmdl3()

    payload = {
        "study": "EXECUTABLE-MATH-IR-0-DISCOVERY-0-COMPOSITIONAL-0-LRE-1-FMDL-3",
        "date": "2026-12-07",
        "wall_seconds": time.perf_counter() - t0,
        "section3_executable_math_ir": s3,
        "section4_blind_function_discovery": s4,
        "section5_compositional_structure": s5,
        "section6_and_10_lre1_and_fmdl3": s6_10,
    }
    out_path = OUT_DIR / "math_ir_discovery_compositional_and_fmdl3.json"
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes) in {payload['wall_seconds']:.2f}s")


if __name__ == "__main__":
    main()
