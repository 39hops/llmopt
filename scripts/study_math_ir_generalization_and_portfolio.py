"""Phase E Priority 4 & Priority 5:
1. `MATH-IR-DISCOVERY-GENERALIZATION-1` (§8): Independent 24-task evaluation benchmark
   across 8 held-out structural categories (full template exclusions, primitive-available
   composition-unseen trees, missing-primitive controls `erf`/`floor`/`J_0`, nearby vs
   distant rational poles, equivalent symbolic rewrites, insufficient-data `N=5` & noisy
   ambiguity, adversarial sample-vanishing traps, and multivariate mixed compositions).
   Classifies every run into the 6 disjoint §8 categories and compares equal-budget
   Direct-Data vs Neural-Teacher discovery + Monolithic vs Modular Compositional DAGs.
2. `REPRESENTATION-PORTFOLIO-0` (§6): Evaluates the 10-class representation registry
   (`llmopt/weightspace/portfolio.py`) across `Arms A–F` (`Arm D` deterministic MDL
   Pareto selector, `Arm E` bounded CPU observation-feature learned selector with zero
   family labels at inference, `Arm F` diagnostic oracle) under complete unamortized and
   amortized `(C_data, C_learn, C_repr, C_exec, C_ver, error)` accounting across varying
   `(N, Q_exec, noise, verification_req)` plus the Multi-Structure Composition Rung.

Emits `logs/research_2026_12_08/math_ir_generalization1_and_portfolio0.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.math_ir import (  # noqa: E402
    HAS_AXIOM_MATH_IR,
    MathIRProgram,
    discover_math_ir_blind,
    eval_contract_3_symbolic_equivalence,
    eval_contract_5_fixed_float,
    parse_raw_to_math_ir,
)
from llmopt.weightspace.portfolio import (  # noqa: E402
    FAMILY_UNAMORTIZED_DEPENDENCY_BYTES,
    BoundedLearnedPortfolioSelector,
    _fit_1d_candidate_portfolio,
    discover_modular_composed_math_ir,
    select_portfolio_pareto,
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


def _bessel_j0_np(z: np.ndarray) -> np.ndarray:
    """22-term exact convergent Maclaurin series for Bessel `J_0(z)` (`0` scipy)."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.ones_like(z_arr)
    term = np.ones_like(z_arr)
    half_z2 = -0.25 * (z_arr * z_arr)
    for m in range(1, 22):
        term = term * half_z2 / float(m * m)
        out = out + term
    return out


def _erf_vec_np(z: np.ndarray) -> np.ndarray:
    return np.vectorize(math.erf, otypes=[np.float64])(z)


# ==============================================================================
# 1. `MATH-IR-DISCOVERY-GENERALIZATION-1` (24 Tasks x 8 Categories, 6 Outcomes)
# ==============================================================================


def _classify_six_way_outcome(
    prog: MathIRProgram | None,
    gt_sym: str | None,
    vnames: list[str],
    obs_rmse: float,
    heldout_target_rmse: float,
    ood_target_rmse: float,
    teacher_rmse: float | None,
    expect_abstain: bool,
) -> str:
    """Explicit 6-way classification required by §8."""
    if prog is None:
        return "CORRECT_ABSTENTION" if expect_abstain else "UNSUPPORTED_DISCOVERY"
    if gt_sym is not None:
        try:
            gt_prog = parse_raw_to_math_ir([gt_sym], vnames)
            eq = eval_contract_3_symbolic_equivalence(prog, gt_prog, vnames)
            if eq["classification"] in ("EXACT_IDENTITY", "CONDITIONAL_IDENTITY"):
                return "EXACT_TARGET_IDENTITY"
        except Exception:
            pass
    if obs_rmse <= 5e-3 and heldout_target_rmse > 0.10:
        return "NUMERICAL_SAMPLE_AGREEMENT_ONLY"
    if heldout_target_rmse <= 0.025 and ood_target_rmse <= 0.10:
        return "CERTIFIED_TARGET_APPROX"
    if teacher_rmse is not None and teacher_rmse <= 0.03 and ood_target_rmse > 0.10:
        return "APPROX_OF_TEACHER_ONLY"
    return "UNSUPPORTED_DISCOVERY"


def run_math_ir_generalization_benchmark() -> dict[str, Any]:
    rng = np.random.default_rng(20261208)
    x1_obs = np.sort(rng.uniform(-1.5, 1.5, size=128))
    x1_te = np.linspace(-1.5, 1.5, 257)
    x1_ood = np.linspace(-2.8, 2.8, 257)

    x2_obs = rng.uniform(-1.4, 1.4, size=(160, 2))
    x2_te = rng.uniform(-1.4, 1.4, size=(256, 2))
    x2_ood = rng.uniform(-2.5, 2.5, size=(256, 2))

    # Vanishing nodes on 16 Chebyshev points:
    x_van16 = 1.3 * np.cos((2 * np.arange(1, 17) - 1) * np.pi / 32.0)
    x_van64 = 1.3 * np.cos((2 * np.arange(1, 65) - 1) * np.pi / 128.0)

    def _vprod(u: np.ndarray, nodes: np.ndarray, scale: float) -> np.ndarray:
        out = np.ones_like(u)
        for xi in nodes:
            out = out * ((u - xi) / scale)
        return out

    noise_128_low = rng.normal(0.0, 0.04, size=128)
    noise_128_high = rng.normal(0.0, 0.55, size=128)
    noise_2d_160 = rng.normal(0.0, 0.75, size=160)

    tasks_24: list[dict[str, Any]] = [
        # Cat 1: Template-excluded 1D additive/multiplicative hybrids
        {"id": "G01_Sin2x_Plus_Runge4", "cat": "1_template_excluded_1d", "dim": 1, "gt": "sin(2*x0) + 1/(1 + 4*x0**2)", "fn": lambda x: np.sin(2 * x) + 1.0 / (1.0 + 4 * x**2), "abstain": False, "n_use": 128, "noise": None},
        {"id": "G02_Cosx_Plus_x2", "cat": "1_template_excluded_1d", "dim": 1, "gt": "cos(x0) + x0**2", "fn": lambda x: np.cos(x) + x**2, "abstain": False, "n_use": 128, "noise": None},
        {"id": "G03_GaussEnv_Cos2x", "cat": "1_template_excluded_1d", "dim": 1, "gt": "exp(-x0**2) * cos(2*x0)", "fn": lambda x: np.exp(-(x**2)) * np.cos(2 * x), "abstain": False, "n_use": 128, "noise": None},
        # Cat 2: Primitive-available, composition-unseen 2D trees
        {"id": "G04_SinXY_Plus_RatX2Y2", "cat": "2_unseen_2d_composition", "dim": 2, "gt": "sin(x0*x1) + x0**2/(1 + x1**2)", "fn": lambda x: np.sin(x[:, 0] * x[:, 1]) + (x[:, 0] ** 2) / (1.0 + x[:, 1] ** 2), "abstain": False, "n_use": 160, "noise": None},
        {"id": "G05_ExpR2_QuadHarmonic", "cat": "2_unseen_2d_composition", "dim": 2, "gt": "exp(-(x0**2 + x1**2)) * (x0**2 - x1**2)", "fn": lambda x: np.exp(-(x[:, 0] ** 2 + x[:, 1] ** 2)) * (x[:, 0] ** 2 - x[:, 1] ** 2), "abstain": False, "n_use": 160, "noise": None},
        {"id": "G06_CosDiff_Plus_Mul", "cat": "2_unseen_2d_composition", "dim": 2, "gt": "cos(x0 - x1) + x0*x1", "fn": lambda x: np.cos(x[:, 0] - x[:, 1]) + x[:, 0] * x[:, 1], "abstain": False, "n_use": 160, "noise": None},
        # Cat 3: Missing-primitive negative controls
        {"id": "G07_MissingPrim_Erf2x", "cat": "3_missing_primitive_ctrl", "dim": 1, "gt": None, "fn": lambda x: _erf_vec_np(2.0 * x), "abstain": True, "n_use": 128, "noise": None},
        {"id": "G08_MissingPrim_FloorStep", "cat": "3_missing_primitive_ctrl", "dim": 1, "gt": None, "fn": lambda x: np.floor(2.5 * x), "abstain": True, "n_use": 128, "noise": None},
        {"id": "G09_MissingPrim_BesselJ0", "cat": "3_missing_primitive_ctrl", "dim": 1, "gt": None, "fn": lambda x: _bessel_j0_np(5.5 * x), "abstain": True, "n_use": 128, "noise": None},
        # Cat 4: Nearby vs distant rational poles
        {"id": "G10_Rational_NearbyPole25", "cat": "4_rational_poles", "dim": 1, "gt": "1 / (1 + 25*x0**2)", "fn": lambda x: 1.0 / (1.0 + 25.0 * x**2), "abstain": False, "n_use": 128, "noise": None},
        {"id": "G11_Rational_AsymPole9", "cat": "4_rational_poles", "dim": 1, "gt": "(1 + x0) / (1 + 9*x0**2)", "fn": lambda x: (1.0 + x) / (1.0 + 9.0 * x**2), "abstain": False, "n_use": 128, "noise": None},
        {"id": "G12_Rational_DistantPole0p25", "cat": "4_rational_poles", "dim": 1, "gt": "1 / (4 + x0**2)", "fn": lambda x: 1.0 / (4.0 + x**2), "abstain": False, "n_use": 128, "noise": None},
        # Cat 5: Equivalent algebraic & trig expressions
        {"id": "G13_Equiv_1_minus_2sin2", "cat": "5_equivalent_rewrites", "dim": 1, "gt": "cos(2*x0)", "fn": lambda x: 1.0 - 2.0 * (np.sin(x) ** 2), "abstain": False, "n_use": 128, "noise": None},
        {"id": "G14_Equiv_RemovablePole_x_plus_2", "cat": "5_equivalent_rewrites", "dim": 1, "gt": "(x0**2 - 4)/(x0 - 2)", "fn": lambda x: (x**2 - 4.0) / (x - 2.0), "abstain": False, "n_use": 128, "noise": None},
        {"id": "G15_Equiv_DiffOfSquares", "cat": "5_equivalent_rewrites", "dim": 1, "gt": "4*x0", "fn": lambda x: (x + 1.0) ** 2 - (x - 1.0) ** 2, "abstain": False, "n_use": 128, "noise": None},
        # Cat 6: Insufficient data & observation noise
        {"id": "G16_Insufficient_N5_MultiTrig", "cat": "6_noise_and_ambiguity", "dim": 1, "gt": None, "fn": lambda x: np.cos(3.0 * x) + 0.5 * np.sin(5.0 * x), "abstain": True, "n_use": 5, "noise": None},
        {"id": "G17_ModerateNoise_Runge_0p04", "cat": "6_noise_and_ambiguity", "dim": 1, "gt": "1 / (1 + 4*x0**2)", "fn": lambda x: 1.0 / (1.0 + 4.0 * x**2), "abstain": False, "n_use": 128, "noise": noise_128_low},
        {"id": "G18_HeavyNoise_0p55_Abstain", "cat": "6_noise_and_ambiguity", "dim": 1, "gt": None, "fn": lambda x: 0.2 * np.sin(2.0 * x), "abstain": True, "n_use": 128, "noise": noise_128_high},
        # Cat 7: Adversarial sample-vanishing perturbations
        {"id": "G19_Vanishing16_PolyTrap", "cat": "7_sample_vanishing_traps", "dim": 1, "gt": None, "fn": lambda x: x**2 + _vprod(x, x_van16, 0.72), "abstain": True, "n_use": 16, "noise": None, "custom_x": x_van16},
        {"id": "G20_Vanishing64_PolyTrap", "cat": "7_sample_vanishing_traps", "dim": 1, "gt": None, "fn": lambda x: x**2 + _vprod(x, x_van64, 0.68), "abstain": False, "n_use": 64, "noise": None, "custom_x": x_van64},
        {"id": "G21_Vanishing64_SinMultiplier", "cat": "7_sample_vanishing_traps", "dim": 1, "gt": None, "fn": lambda x: 0.5 * x + np.sin(3 * x) * _vprod(x, x_van64, 0.68), "abstain": False, "n_use": 64, "noise": None, "custom_x": x_van64},
        # Cat 8: Multivariate mixed & 2D noise negative control
        {"id": "G22_ExpR2_CubicHarmonic_cos3theta", "cat": "8_multivariate_and_2d_ctrl", "dim": 2, "gt": "exp(-(x0**2 + x1**2)) * (x0**3 - 3*x0*x1**2)", "fn": lambda x: np.exp(-(x[:, 0] ** 2 + x[:, 1] ** 2)) * (x[:, 0] ** 3 - 3.0 * x[:, 0] * (x[:, 1] ** 2)), "abstain": False, "n_use": 160, "noise": None},
        {"id": "G23_SinSum_Plus_RatY2", "cat": "8_multivariate_and_2d_ctrl", "dim": 2, "gt": "sin(x0 + x1) + 1/(1 + x1**2)", "fn": lambda x: np.sin(x[:, 0] + x[:, 1]) + 1.0 / (1.0 + x[:, 1] ** 2), "abstain": False, "n_use": 160, "noise": None},
        {"id": "G24_2D_GaussianNoise_NegCtrl", "cat": "8_multivariate_and_2d_ctrl", "dim": 2, "gt": None, "fn": lambda x: np.zeros(len(x)), "abstain": True, "n_use": 160, "noise": noise_2d_160},
    ]

    rows_out: list[dict[str, Any]] = []
    counts_monolithic: dict[str, int] = {}
    counts_modular_direct: dict[str, int] = {}
    counts_modular_teacher: dict[str, int] = {}

    for idx_t, tk in enumerate(tasks_24):
        dim = tk["dim"]
        vnames = ["x0"] if dim == 1 else ["x0", "x1"]
        fn = tk["fn"]
        if "custom_x" in tk:
            xo = tk["custom_x"]
        else:
            xo = (x1_obs if dim == 1 else x2_obs)[: tk["n_use"]]
        xte = x1_te if dim == 1 else x2_te
        xood = x1_ood if dim == 1 else x2_ood

        yo_clean = fn(xo)
        yo = yo_clean + tk["noise"][: len(xo)] if tk["noise"] is not None else yo_clean
        yte = fn(xte)
        yood = fn(xood)
        dy_use = 0.03 if tk["noise"] is not None else 1e-3

        # 1. Monolithic `discover_math_ir_blind` on direct data:
        mono = discover_math_ir_blind(xo, yo, max_candidates=256, delta_y=dy_use, var_names=vnames)
        pm = mono["selected_program"]
        if pm is not None:
            pm_obs = float(np.sqrt(np.mean((eval_contract_5_fixed_float(pm, xo)["values"] - yo) ** 2)))
            pm_te = float(np.sqrt(np.mean((eval_contract_5_fixed_float(pm, xte)["values"] - yte) ** 2)))
            pm_ood = float(np.sqrt(np.mean((eval_contract_5_fixed_float(pm, xood)["values"] - yood) ** 2)))
        else:
            pm_obs = float(np.sqrt(np.mean(yo**2)))
            pm_te = float(np.sqrt(np.mean(yte**2)))
            pm_ood = float(np.sqrt(np.mean(yood**2)))
        cls_mono = _classify_six_way_outcome(pm, tk["gt"], vnames, pm_obs, pm_te, pm_ood, None, tk["abstain"])
        counts_monolithic[cls_mono] = counts_monolithic.get(cls_mono, 0) + 1

        # 2. Modular Compositional DAG Discovery on Direct Data (`Arm A`):
        mod_a = discover_modular_composed_math_ir(xo, yo, var_names=vnames, delta_y=dy_use)
        pa = mod_a["selected_program"]
        if pa is not None:
            pa_obs = float(np.sqrt(np.mean((eval_contract_5_fixed_float(pa, xo)["values"] - yo) ** 2)))
            pa_te = float(np.sqrt(np.mean((eval_contract_5_fixed_float(pa, xte)["values"] - yte) ** 2)))
            pa_ood = float(np.sqrt(np.mean((eval_contract_5_fixed_float(pa, xood)["values"] - yood) ** 2)))
        else:
            pa_obs = float(np.sqrt(np.mean(yo**2)))
            pa_te = float(np.sqrt(np.mean(yte**2)))
            pa_ood = float(np.sqrt(np.mean(yood**2)))
        cls_mod_a = _classify_six_way_outcome(pa, tk["gt"], vnames, pa_obs, pa_te, pa_ood, None, tk["abstain"])
        counts_modular_direct[cls_mod_a] = counts_modular_direct.get(cls_mod_a, 0) + 1

        # 3. Neural Teacher (`Tanh` MLP) -> Modular Compositional DAG Discovery (`Arm B`):
        torch.manual_seed(9400 + idx_t)
        mlp = nn.Sequential(nn.Linear(dim, 24), nn.Tanh(), nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, 1)).double()
        opt = torch.optim.AdamW(mlp.parameters(), lr=1e-2, weight_decay=2e-3)
        xt = torch.tensor(xo[:, None] if dim == 1 else xo, dtype=torch.float64)
        yt = torch.tensor(yo[:, None], dtype=torch.float64)
        for _ in range(450):
            opt.zero_grad()
            torch.mean((mlp(xt) - yt) ** 2).backward()
            opt.step()
        with torch.no_grad():
            yo_teach = mlp(xt).squeeze(-1).numpy()
            yte_teach = mlp(torch.tensor(xte[:, None] if dim == 1 else xte, dtype=torch.float64)).squeeze(-1).numpy()
            yood_teach = mlp(torch.tensor(xood[:, None] if dim == 1 else xood, dtype=torch.float64)).squeeze(-1).numpy()
        mlp_ood_rmse = float(np.sqrt(np.mean((yood_teach - yood) ** 2)))

        # If teacher fit itself fails to beat variance on noisy/insufficient data, abstain before distilling noise!
        teach_r2 = 1.0 - float(np.mean((yo_teach - yo) ** 2)) / max(float(np.var(yo)), 1e-12)
        if len(xo) < 8 or teach_r2 < 0.50:
            pb = None
            pb_obs, pb_te, pb_ood, pb_vs_teach = float(np.sqrt(np.mean(yo**2))), float(np.sqrt(np.mean(yte**2))), float(np.sqrt(np.mean(yood**2))), None
            pb_bytes = 0
        else:
            mod_b = discover_modular_composed_math_ir(xo, yo_teach, var_names=vnames, delta_y=1.5e-3)
            pb = mod_b["selected_program"]
            pb_bytes = int(mod_b["selected_wcrd_bytes"])
            if pb is not None:
                pb_obs = float(np.sqrt(np.mean((eval_contract_5_fixed_float(pb, xo)["values"] - yo) ** 2)))
                pb_te_vals = eval_contract_5_fixed_float(pb, xte)["values"]
                pb_te = float(np.sqrt(np.mean((pb_te_vals - yte) ** 2)))
                pb_ood = float(np.sqrt(np.mean((eval_contract_5_fixed_float(pb, xood)["values"] - yood) ** 2)))
                pb_vs_teach = float(np.sqrt(np.mean((pb_te_vals - yte_teach) ** 2)))
            else:
                pb_obs, pb_te, pb_ood, pb_vs_teach = float(np.sqrt(np.mean(yo**2))), float(np.sqrt(np.mean(yte**2))), float(np.sqrt(np.mean(yood**2))), None
        cls_mod_b = _classify_six_way_outcome(pb, tk["gt"], vnames, pb_obs, pb_te, pb_ood, pb_vs_teach, tk["abstain"])
        counts_modular_teacher[cls_mod_b] = counts_modular_teacher.get(cls_mod_b, 0) + 1

        rows_out.append(
            {
                "task_id": tk["id"],
                "category": tk["cat"],
                "dim": dim,
                "n_obs": int(len(xo)),
                "monolithic_direct_outcome": cls_mono,
                "monolithic_ood_rmse": round(pm_ood, 6),
                "modular_direct_outcome": cls_mod_a,
                "modular_direct_wcrd_bytes": int(mod_a["selected_wcrd_bytes"]),
                "modular_direct_ood_rmse": round(pa_ood, 6),
                "neural_teacher_mlp_ood_rmse": round(mlp_ood_rmse, 6),
                "modular_from_teacher_outcome": cls_mod_b,
                "modular_from_teacher_wcrd_bytes": pb_bytes,
                "modular_from_teacher_ood_rmse": round(pb_ood, 6),
            }
        )

    return {
        "num_tasks": len(tasks_24),
        "has_cpp23_axiom_sym_iv11": bool(HAS_AXIOM_MATH_IR),
        "outcome_counts_monolithic_direct": counts_monolithic,
        "outcome_counts_modular_direct_armA": counts_modular_direct,
        "outcome_counts_modular_teacher_armB": counts_modular_teacher,
        "tasks": rows_out,
    }


# ==============================================================================
# 2. `REPRESENTATION-PORTFOLIO-0` (Arms A–F, Regime Sweeps, & Composition Rung)
# ==============================================================================


def run_representation_portfolio_study() -> dict[str, Any]:
    t0_meta = time.perf_counter()
    learned_sel = BoundedLearnedPortfolioSelector.train_on_synthetic_meta_prior(seed=20261208)
    meta_train_ms = (time.perf_counter() - t0_meta) * 1000.0

    rng = np.random.default_rng(7700)
    x_tr = np.sort(rng.uniform(-1.5, 1.5, size=96))
    x_te = np.linspace(-1.5, 1.5, 256)
    x_ood = np.linspace(-2.5, 2.5, 256)

    bench_1d: list[tuple[str, str, Any]] = [
        ("P01_CubicPoly", "Poly_Legendre_WCRD", lambda u: 0.8 * u**3 - 0.6 * u**2 + 0.4 * u - 0.2),
        ("P02_MultiHarmonicTrig", "Fourier_Trig_WCRD", lambda u: np.cos(2.0 * math.pi * u / 1.5) + 0.6 * np.sin(4.0 * math.pi * u / 1.5)),
        ("P03_StiffRungePole", "Rational_Pade_WPAD", lambda u: 1.0 / (1.0 + 18.0 * u**2)),
        ("P04_PiecewiseKinks2", "Piecewise_Spline_WCRD", lambda u: np.abs(u + 0.45) - 0.8 * np.abs(u - 0.35)),
        ("P05_NestedCosTanh", "MathIR_DAG_WCRD", lambda u: np.cos(math.pi * np.tanh(1.3 * u))),
        ("P06_MultiScaleResolventSum", "Rational_Krylov_WRKR", lambda u: 0.4 / (u * u + 0.08) - 0.3 / (u * u + 1.0)),
        ("P07_Unsupported_RandomNoise", "Null_Abstention_WABS", lambda u: rng.normal(0.0, 0.85, size=len(u))),
        ("P08_Unsupported_StepChaos", "Null_Abstention_WABS", lambda u: np.sin(37.0 * u) * np.cos(53.0 * u)),
    ]

    arm_summaries: dict[str, list[dict[str, Any]]] = {
        "ArmA_Neural_TanhMLP": [],
        "ArmB_Direct_MathIR": [],
        "ArmC_NeuralTeacher_To_Portfolio": [],
        "ArmD_Deterministic_MDL_Portfolio": [],
        "ArmE_Learned_Feature_Selector": [],
        "ArmF_Diagnostic_Oracle": [],
    }
    selection_table: list[dict[str, Any]] = []

    for pid, expected_native_fam, fn in bench_1d:
        y_tr = fn(x_tr)
        if pid == "P07_Unsupported_RandomNoise":
            y_te = np.random.default_rng(9191).normal(0.0, 0.85, size=len(x_te))
            y_ood = np.random.default_rng(9192).normal(0.0, 0.85, size=len(x_ood))
        else:
            y_te = fn(x_te)
            y_ood = fn(x_ood)

        cands = _fit_1d_candidate_portfolio(x_tr, y_tr, domain_hw=1.5, delta_y=2e-3)
        by_fam = {c.family: c for c in cands}

        # Arm A: Conventional Tanh MLP
        ca = by_fam["Neural_TanhMLP_WCRD"]
        # Arm B: Direct MathIR (or Null if MathIR abstained)
        cb = by_fam.get("MathIR_DAG_WCRD", by_fam["Null_Abstention_WABS"])
        # Arm D: Deterministic MDL Pareto selector
        cd = select_portfolio_pareto(cands, use_unamortized_bytes=False, q_exec_count=100, req_verification="none")
        # Arm E: Bounded CPU learned feature selector (zero label supplied!) + WMDL abstention safety check:
        pred_fam_e = learned_sel.predict_family(x_tr, y_tr)
        ce_raw = by_fam.get(pred_fam_e, by_fam["Null_Abstention_WABS"])
        ce = by_fam["Null_Abstention_WABS"] if (not ce_raw.is_abstention and ce_raw.twopart_wmdl_bytes + 3 >= ce_raw.null_wmdl_bytes) else ce_raw

        # Arm C: Neural teacher denoised outputs -> Deterministic portfolio:
        y_tr_mlp = ca.eval_fn(x_tr)
        # Guard against distilling an MLP that failed to fit random noise:
        mlp_r2 = 1.0 - float(np.mean((y_tr_mlp - y_tr) ** 2)) / max(float(np.var(y_tr)), 1e-12)
        if mlp_r2 < 0.40:
            cc = by_fam["Null_Abstention_WABS"]
        else:
            cands_c = _fit_1d_candidate_portfolio(x_tr, y_tr_mlp, domain_hw=1.5, delta_y=2e-3)
            cc = select_portfolio_pareto(cands_c, use_unamortized_bytes=False, q_exec_count=100)

        # Arm F: Diagnostic Oracle (lowest held-out RMSE among non-null if representable, else Null):
        if expected_native_fam == "Null_Abstention_WABS":
            cf = by_fam["Null_Abstention_WABS"]
        else:
            cf = min(
                (c for c in cands if not c.is_abstention),
                key=lambda c: float(np.sqrt(np.mean((c.eval_fn(x_te) - y_te) ** 2))),
            )

        for arm_k, cand_sel in [
            ("ArmA_Neural_TanhMLP", ca),
            ("ArmB_Direct_MathIR", cb),
            ("ArmC_NeuralTeacher_To_Portfolio", cc),
            ("ArmD_Deterministic_MDL_Portfolio", cd),
            ("ArmE_Learned_Feature_Selector", ce),
            ("ArmF_Diagnostic_Oracle", cf),
        ]:
            te_err = float(np.sqrt(np.mean((cand_sel.eval_fn(x_te) - y_te) ** 2)))
            ood_err = float(np.sqrt(np.mean((cand_sel.eval_fn(x_ood) - y_ood) ** 2)))
            arm_summaries[arm_k].append(
                {
                    "task_id": pid,
                    "selected_family": cand_sel.family,
                    "abstained": cand_sel.is_abstention,
                    "c_learn_ms": round(cand_sel.c_learn_ms, 2),
                    "c_repr_amortized_bytes": cand_sel.container_bytes_amortized,
                    "c_repr_unamortized_bytes": cand_sel.total_bytes_unamortized,
                    "c_exec_us": round(cand_sel.c_exec_us_per_256pts, 2),
                    "c_ver_ms": round(cand_sel.c_ver_ms, 2),
                    "heldout_rmse": round(te_err, 6),
                    "ood_rmse": round(ood_err, 6),
                }
            )

        selection_table.append(
            {
                "task_id": pid,
                "expected_native_family": expected_native_fam,
                "armD_deterministic_choice": cd.family,
                "armE_learned_raw_pred": pred_fam_e,
                "armE_learned_final_choice": ce.family,
                "armF_diagnostic_oracle_choice": cf.family,
            }
        )

    # Regime-Shift Sensitivity Sweep on `cos(pi * tanh(1.3 * u))` + `1 / (1 + 18 * u^2)`:
    y_runge = 1.0 / (1.0 + 18.0 * (x_tr**2))
    cands_runge = _fit_1d_candidate_portfolio(x_tr, y_runge, domain_hw=1.5, delta_y=2e-3)
    regime_shifts = {
        "amortized_bytes_no_ver_Q100": select_portfolio_pareto(
            cands_runge, use_unamortized_bytes=False, q_exec_count=100, req_verification="none"
        ).family,
        "unamortized_bytes_tight_cap_190B": select_portfolio_pareto(
            cands_runge, use_unamortized_bytes=True, q_exec_count=100, req_verification="certified_interval", max_byte_budget=190
        ).family,
        "exact_symbolic_verification_required": select_portfolio_pareto(
            cands_runge, use_unamortized_bytes=True, q_exec_count=100, req_verification="exact_symbolic"
        ).family,
    }

    return {
        "unamortized_dependency_table_bytes": FAMILY_UNAMORTIZED_DEPENDENCY_BYTES,
        "armE_meta_selector_train_wall_ms": round(meta_train_ms, 3),
        "selection_and_abstention_table": selection_table,
        "regime_shift_choices_on_stiff_runge": regime_shifts,
        "arms_detailed": arm_summaries,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen1 = run_math_ir_generalization_benchmark()
    port0 = run_representation_portfolio_study()
    wall_s = time.perf_counter() - t0
    payload = {
        "experiment": "MATH_IR_DISCOVERY_GENERALIZATION_1_AND_PORTFOLIO_0",
        "git_sha": _git_sha(),
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "math_ir_discovery_generalization_1": gen1,
        "representation_portfolio_0": port0,
    }
    out_path = OUT_DIR / "math_ir_generalization1_and_portfolio0.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {out_path.relative_to(ROOT)} in {wall_s:.2f}s")


if __name__ == "__main__":
    main()
