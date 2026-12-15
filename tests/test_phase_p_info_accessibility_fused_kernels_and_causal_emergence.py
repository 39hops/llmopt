"""Offline, CI-portable unit tests for Phase P (`2026-12-15`):
  - Zero network access, zero external checkpoints, zero `scipy`, zero `safetensors`, zero `mlx`,
    and zero `lean` binary required at test runtime (compatible with Linux & macOS GitHub Actions CI).
  - Verifies cold-subprocess lazy-import hygiene across all 6 Phase P `llmopt.weightspace` modules,
    Lean 4 `PP_CERT_1..PP_CERT_16` emission (including explicitly typed distinct-module graded BPL),
    distinct-dimension `[17, 29, 20, 9] -> [1, 3, 2, 1]` rational BPL SDR laws, `CAME_v2` prospective
    soundness (`3x = 1` rounded-zero residual trap, Veltkamp/FMA `Dot2`, near-singular defect `eta >= 1`,
    CLI `pack`/`inspect`/`solve` round-trip), 4-term computational information accessibility frontier,
    cancellation-free `RMSNorm` JVP/VJP & tail-safe `SwiGLU` Hyper-Dual / `IntervalHyperDual` enclosure,
    physical `Delta_WA` coupling (`PP_CERT_10`), deconfounded cross-task alignment controls (`PP_CERT_7`),
    2-step SGD Lie-bracket commutator (`PP_CERT_15`), discrete conditional entropy `H(B | A)`, and
    exact rational Mod-5 convex-hull & constructive biasless `d = 3` verification (`PP_CERT_16`).
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import sys

import mpmath
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from llmopt.weightspace.causal_law_emergence_grokking4k_precision_and_lie_mobius import (
    build_phase_p_guarded_dataset,
    run_synthetic_alignment_deconfounding_controls,
)
from llmopt.weightspace.certified_adaptive_engine_resistor_schur_and_mesh_hpt import (
    CertifiedAdaptiveMathEngine,
    EngineFailClosedAbstentionError,
)
from llmopt.weightspace.compiled_exact_acc_logit_margins_interval_hd_and_crt import (
    IntervalHyperDual,
    ihd_unary,
)
from llmopt.weightspace.fused_kernels_simd_exact_packed_wrpr3_and_coupling import (
    _physical_2x2_coupling_metrics,
    fused_orth_rmsnorm_fwd_jvp_vjp_fp64,
    fused_tailsafe_swiglu_hyperdual_fp64,
)
from llmopt.weightspace.info_accessibility_frontier_and_disjoint_cmi_repair import (
    run_computational_information_accessibility_frontier_study,
)
from llmopt.weightspace.kimi_compositional_visibility_and_conditional_redundancy import (
    _empirical_joint_and_conditional_entropy_u8,
    _extract_nibbles_u8,
)
from llmopt.weightspace.phase_p_reconciliation_typed_bpl_came2_and_248k_sound import (
    CertifiedAdaptiveMathEngineV2,
    Dot2DomainEscalationError,
    dot2_compensated_fp64,
    emit_lean_phase_p_suite,
    run_came2_prospective_soundness_and_decision_atlas_study,
    run_distinct_dimension_typed_bpl_fillin_study,
    serialize_cold_engine_query_v2,
    twoprod_hardware_fma_fp64,
    twoprod_veltkamp_fp64,
    verify_foundations_ba_to_bf_mp100,
)
from llmopt.weightspace.sparse_kron_amortization_and_streamed_mod5_census import (
    verify_mod5_survivor_exact_q_convex_hull_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cold_subprocess_lazy_imports_zero_forbidden_packages() -> None:
    """Importing all 6 Phase P modules in a cold Python subprocess must load zero `scipy`,
    `safetensors`, or `mlx` modules (guaranteeing `core-deps` and Linux wheel CI portability)."""
    code = (
        "import sys; "
        "import llmopt.weightspace.phase_p_reconciliation_typed_bpl_came2_and_248k_sound; "
        "import llmopt.weightspace.info_accessibility_frontier_and_disjoint_cmi_repair; "
        "import llmopt.weightspace.fused_kernels_simd_exact_packed_wrpr3_and_coupling; "
        "import llmopt.weightspace.causal_law_emergence_grokking4k_precision_and_lie_mobius; "
        "import llmopt.weightspace.kimi_compositional_visibility_and_conditional_redundancy; "
        "import llmopt.weightspace.sparse_kron_amortization_and_streamed_mod5_census; "
        "bad = [m for m in sys.modules if m in ('scipy','safetensors','mlx') "
        "or m.startswith(('scipy.','safetensors.','mlx.'))]; "
        "assert not bad, f'Forbidden eager imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0


def test_lean_phase_p_16_theorems_and_foundations_ba_to_bf() -> None:
    lean_src, specs = emit_lean_phase_p_suite()
    assert len(specs) == 16
    assert [s.cert_id for s in specs] == [f"PP_CERT_{i}" for i in range(1, 17)]
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
    assert "\naxiom " not in lean_src
    # Explicitly verify distinct ambient/reduced modules & R-linear maps in `PP_CERT_1`:
    for sig in ("(p0 : C0 →ₗ[R] H0)", "(p1 : C1 →ₗ[R] H1)", "(p2 : C2 →ₗ[R] H2)", "(h2 : C2 →ₗ[R] C3)"):
        assert sig in lean_src

    fnd = verify_foundations_ba_to_bf_mp100()
    assert fnd["all_checks_below_1e_98"] is True


def test_distinct_dimension_typed_bpl_over_q() -> None:
    bpl = run_distinct_dimension_typed_bpl_fillin_study()
    assert bpl["distinct_ambient_c_dims"] == [17, 29, 20, 9]
    assert bpl["distinct_reduced_h_dims"] == [1, 3, 2, 1]
    assert bpl["all_ambient_dims_strictly_distinct"] is True
    assert bpl["base_sdr_all_8_laws_exact"] is True
    assert bpl["perturbation_genuinely_non_nilpotent"] is True
    assert bpl["perturbed_sdr_all_8_laws_exact_over_q"] is True
    assert bpl["exact_betti_agreement"] is True


def test_dot2_veltkamp_and_fma_product_residual_and_domain_guards() -> None:
    a = 1.0 + 2.0**-27
    b = 1.0 - 2.0**-27
    p_v, e_v = twoprod_veltkamp_fp64(a, b)
    p_f, e_f = twoprod_hardware_fma_fp64(a, b)
    assert p_v == 1.0 and p_f == 1.0
    assert e_v == -(2.0**-54)
    assert e_f == -(2.0**-54)

    w = np.array([a, -1.0], dtype=np.float64)
    x = np.array([b, 1.0], dtype=np.float64)
    for mode in ("veltkamp", "fma"):
        val, bnd, _ = dot2_compensated_fp64(w, x, mode=mode)
        assert val == -(2.0**-54)
        assert abs(val - (-(2.0**-54))) <= bnd

    with pytest.raises(Dot2DomainEscalationError):
        _ = twoprod_veltkamp_fp64(math.ldexp(1.0, 1000), 2.0)
    with pytest.raises(Dot2DomainEscalationError):
        _ = twoprod_veltkamp_fp64(math.ldexp(1.0, -500), math.ldexp(1.0, -500))


def test_came_v2_soundness_traps_and_cli_roundtrip(tmp_path: Path) -> None:
    v1 = CertifiedAdaptiveMathEngine()
    v2 = CertifiedAdaptiveMathEngineV2()

    # The `3x = 1` rounded-zero FP64 residual trap (`3.0 * (1.0 / 3.0) == 1.0` in binary64):
    x_fl = 1.0 / 3.0
    assert 1.0 - 3.0 * x_fl == 0.0
    q_impossible = serialize_cold_engine_query_v2(
        {
            "task_kind": "linear_observable",
            "A0": [[3.0]],
            "b": [1.0],
            "C": [[1.0]],
            "x0_cached": [x_fl],
            "tolerance": 1e-18,
        },
        schema="CAME_v1",
    )
    assert v1.solve_cold_artifact(q_impossible)["certified_error_bound"] == 0.0
    with pytest.raises(EngineFailClosedAbstentionError):
        _ = v2.solve_cold_artifact(q_impossible)

    came2_full = run_came2_prospective_soundness_and_decision_atlas_study()
    assert came2_full["all_8_adversarial_traps_zero_false_certificates"] is True
    assert came2_full["all_11_decision_atlas_cells_sound"] is True

    # Standalone CLI `actions` -> `pack` -> `inspect` -> `solve`:
    raw_q = tmp_path / "q.json"
    cold_q = tmp_path / "q.came.json"
    out_q = tmp_path / "sol.json"
    raw_q.write_text(
        json.dumps(
            {
                "task_kind": "linear_observable",
                "A0": [[3.0]],
                "b": [1.0],
                "C": [[1.0]],
                "x0_cached": [x_fl],
                "tolerance": 1e-18,
                "allow_rational_output_escalation": True,
            }
        ),
        encoding="utf-8",
    )
    cli = str(REPO_ROOT / "scripts" / "adaptive_math_engine_cli.py")
    subprocess.run([sys.executable, cli, "pack", str(raw_q), str(cold_q)], check=True, capture_output=True, timeout=20)
    subprocess.run([sys.executable, cli, "inspect", str(cold_q)], check=True, capture_output=True, timeout=20)
    subprocess.run(
        [sys.executable, cli, "solve", str(cold_q), "--out", str(out_q)],
        check=True,
        capture_output=True,
        timeout=20,
    )
    sol = json.loads(out_q.read_text(encoding="utf-8"))
    assert sol["engine_version"] == "CAME_v2"
    assert sol["selected_action"] == "A13_Exact_Rational_Q"
    assert sol["result"] == ["1/3"]
    assert sol["certified_error_bound"] == 0.0


def test_computational_information_accessibility_4term_identity() -> None:
    res = run_computational_information_accessibility_frontier_study()
    assert res["total_cells_evaluated"] == 63
    assert res["max_four_term_identity_residual_bits"] < 1e-12
    assert res["all_63_cells_four_term_exact"] is True
    assert res["r1_absent_info_no_decoder_can_rescue"] is True
    assert res["r4_parity_degree2_blind_but_walsh_and_mathir_exact"] is True
    assert res["r6_lfsr_zero_info_loss_yet_bounded_decoders_inaccessible"] is True


def test_fused_rmsnorm_swiglu_hyperdual_and_physical_coupling() -> None:
    rng = np.random.default_rng(2026121599)
    x = rng.standard_normal(32)
    g = np.ones(32) + 0.1 * rng.standard_normal(32)
    # Pure radial perturbation `u = 1.7 * x` MUST have exact zero JVP (`RMSNorm` is 0-homogeneous as `eps -> 0`):
    _, jvp_rad, vjp_rad = fused_orth_rmsnorm_fwd_jvp_vjp_fp64(x, g, 1.7 * x, (1.7 * x) / g, eps=0.0)
    assert float(np.linalg.norm(jvp_rad)) < 1e-14
    assert float(np.linalg.norm(vjp_rad)) < 1e-14

    # Exact zero input guard + adjoint pairing `<JVP(u), w> == <u, VJP(w)>`:
    u = rng.standard_normal(32)
    w = rng.standard_normal(32)
    _, jvp_z, vjp_z = fused_orth_rmsnorm_fwd_jvp_vjp_fp64(np.zeros(32), g, u, w, eps=1e-6)
    assert np.all(np.isfinite(jvp_z)) and np.all(np.isfinite(vjp_z))
    _, jvp_g, vjp_g = fused_orth_rmsnorm_fwd_jvp_vjp_fp64(x, g, u, w, eps=1e-6)
    assert abs(float(np.dot(jvp_g, w) - np.dot(u, vjp_g))) < 1e-13

    # Deep negative tail `z = -120` SwiGLU must not NaN/overflow:
    y_t, dz1_t, dz2_t, d12_t = fused_tailsafe_swiglu_hyperdual_fp64(-120.0, 1.0, 1.0, 0.0, 1.5, 0.0, 0.0, 0.0)
    assert all(math.isfinite(v) for v in (y_t, dz1_t, dz2_t, d12_t))
    assert abs(y_t) < 1e-40 and abs(dz1_t) < 1e-40

    # Fail-closed nonsmooth ReLU kink rejection in `IntervalHyperDual`:
    old_p = mpmath.iv.prec
    mpmath.iv.prec = 113
    try:
        with pytest.raises(ValueError):
            _ = ihd_unary(IntervalHyperDual.var((-0.05, 0.05), 1.0, 1.0), "relu")
    finally:
        mpmath.iv.prec = old_p

    # Physical `Delta_WA` quadratic decomposition (`PP_CERT_10`) + rounding-threshold boundary jump:
    y00 = np.array([1.0020])
    y10 = np.array([1.0038])
    y01 = np.array([1.0000])
    y11 = np.array([1.0078125])
    coup = _physical_2x2_coupling_metrics(y00, y10, y01, y11)
    assert coup["pp_cert_10_identity_residual"] < 1e-15
    assert coup["physical_Delta_WA_rel_to_sum_marginals"] > 1.0


def test_deconfounded_alignment_controls_dataset_guard_and_sgd_lie_bracket() -> None:
    ctrls = run_synthetic_alignment_deconfounding_controls()
    assert ctrls["ctrl1_exposes_false_positive_feature_vk"] is True
    assert ctrls["ctrl2_exposes_false_negative_feature_vk_while_sample_cka_exact_1"] is True

    ds = build_phase_p_guarded_dataset("B_Symmetric_Quadratic_PlusMinus", 101, n_train_per_task=120, n_eval_per_task=50)
    assert ds["train_eval_overlap_count"] == 0

    # Direct `PP_CERT_15` 2-step SGD Lie-bracket commutator check on a small smooth non-commuting quadratic/quartic:
    theta0 = torch.tensor([0.7, -0.4, 0.5], dtype=torch.float64)

    def f_loss(th: torch.Tensor) -> torch.Tensor:
        return 0.5 * (th[0] ** 2 + 3.0 * th[1] ** 2) + 0.4 * th[0] * th[1] * th[2] + F.silu(th[2])

    def g_loss(th: torch.Tensor) -> torch.Tensor:
        return 0.5 * (2.0 * th[0] ** 2 + th[2] ** 2) - 0.5 * th[0] * (th[1] ** 2) + torch.cos(th[1])

    th_r = theta0.clone().requires_grad_(True)
    gf = torch.autograd.grad(f_loss(th_r), th_r, create_graph=True)[0]
    gg = torch.autograd.grad(g_loss(th_r), th_r, create_graph=True)[0]
    hf_gg = torch.autograd.grad(torch.dot(gf, gg.detach()), th_r, retain_graph=True)[0]
    hg_gf = torch.autograd.grad(torch.dot(gg, gf.detach()), th_r, retain_graph=False)[0]
    lie = (hg_gf - hf_gg).detach()

    eta = 1e-3
    t1 = (theta0 - eta * gf.detach()).detach().requires_grad_(True)
    th_fg = (t1 - eta * torch.autograd.grad(g_loss(t1), t1)[0]).detach()
    t2 = (theta0 - eta * gg.detach()).detach().requires_grad_(True)
    th_gf = (t2 - eta * torch.autograd.grad(f_loss(t2), t2)[0]).detach()
    rel_err = float(torch.linalg.vector_norm((th_fg - th_gf) - (eta * eta) * lie) / torch.linalg.vector_norm(th_fg - th_gf))
    assert rel_err < 5e-3


def test_conditional_entropy_and_mod5_exact_q_verifiers() -> None:
    rng = np.random.default_rng(2026121588)
    a = rng.integers(0, 16, size=(32, 64), dtype=np.uint8)
    # Identical stream -> `H(B | A) == 0`:
    ent_same = _empirical_joint_and_conditional_entropy_u8(a, a)
    assert ent_same["H_B_given_A_bits"] == 0.0
    assert abs(ent_same["I_A_B_bits"] - ent_same["H_A_bits"]) < 1e-6

    packed = (a[:, 0::2] | (a[:, 1::2] << 4)).astype(np.uint8)
    assert np.array_equal(_extract_nibbles_u8(packed), a)

    # Exact Q Mod-5 convex-hull audit on full-active `(0x1FFFFFF, 0x1FFFFFF)` interior pattern pair:
    full_mask = (1 << 25) - 1
    aud = verify_mod5_survivor_exact_q_convex_hull_audit(full_mask, full_mask)
    assert aud["both_cones_nonempty_over_Q"] is True
    assert aud["central_q_ray_colliding_class_pairs_count"] > 0

    # Constructive biasless width-3 exact `(a + b) mod 5` formula over exact `Fraction`:
    for av in range(5):
        for bv in range(5):
            af, bf = Fraction(av), Fraction(bv)
            y = max(Fraction(0), af + bf) - 5 * max(Fraction(0), (af - 2) + (bf - 2)) + 5 * max(Fraction(0), (af - 2) + (bf - 3))
            assert y == Fraction((av + bv) % 5)
