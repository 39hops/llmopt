"""Offline CI unit tests for Phase O (`llmopt.weightspace` Suites O1..O6 & `adaptive_math_engine_cli.py`).

All tests run 100% offline without local model checkpoints, external shards, network access,
`scipy`, `safetensors`, or a local Lean toolchain binary.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import mpmath
import numpy as np
import pytest

from llmopt.weightspace.certified_adaptive_engine_resistor_schur_and_mesh_hpt import (
    ENGINE_ACTIONS_14,
    CertifiedAdaptiveMathEngine,
    DisconnectedInternalIslandError,
    EngineFailClosedAbstentionError,
    kron_schur_reduce_resistor_network,
    run_certified_adaptive_engine_and_residual_runtime_study,
    run_homological_perturbation_practical_mesh_study,
    serialize_cold_engine_query,
)
from llmopt.weightspace.compiled_exact_acc_logit_margins_interval_hd_and_crt import (
    IntervalHyperDual,
    ihd_unary,
    run_certified_interval_hyperdual_study,
    signed_crt_reconstruct_dyadic,
)
from llmopt.weightspace.conditional_info_repair_synergy_blackbox_and_analytic_atlas import (
    run_black_box_identifiability_frontier_study,
    run_hierarchical_predictive_information_budget_study,
)
from llmopt.weightspace.phase_o_reconciliation_general_bpl_and_lean158 import (
    emit_lean_phase_o_suite,
    run_hpt_ambient_vs_reduced_accounting_reconciliation,
)
from llmopt.weightspace.transformer_emergence_lab_optimizer_mobius_and_interactions import (
    MatrixHyperDual,
    build_guarded_family_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_phase_o_modules_import_without_scipy_or_safetensors() -> None:
    code = (
        "import json, sys\n"
        "import llmopt.weightspace.phase_o_reconciliation_general_bpl_and_lean158\n"
        "import llmopt.weightspace.compiled_exact_acc_logit_margins_interval_hd_and_crt\n"
        "import llmopt.weightspace.certified_adaptive_engine_resistor_schur_and_mesh_hpt\n"
        "import llmopt.weightspace.conditional_info_repair_synergy_blackbox_and_analytic_atlas\n"
        "import llmopt.weightspace.transformer_emergence_lab_optimizer_mobius_and_interactions\n"
        "import llmopt.weightspace.compositional_gauge_packed_exec_kimi_qwen_and_mod5\n"
        "print(json.dumps({'scipy': 'scipy' in sys.modules, 'safetensors': 'safetensors' in sys.modules}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    loaded = json.loads(proc.stdout.strip())
    assert loaded["scipy"] is False
    assert loaded["safetensors"] is False


def test_phase_o_lean_suite_emission_and_general_noncommutative_bpl() -> None:
    lean_src, specs = emit_lean_phase_o_suite()
    assert len(specs) == 20
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
    for idx in range(1, 21):
        assert f"PO_CERT_{idx}" in [s.cert_id for s in specs]

    hpt_res = run_hpt_ambient_vs_reduced_accounting_reconciliation()
    assert hpt_res["full_perturbed_sdr_all_8_laws_exact_over_q"] is True
    assert hpt_res["dense_ambient_bpl_exact_betti_matches"] == 32
    assert hpt_res["sparse_ambient_bpl_exact_betti_matches"] == 32


def test_signed_crt_dyadic_and_interval_hyperdual_fail_closed_guards() -> None:
    w = np.ones(66, dtype=np.float64)
    x = np.zeros(66, dtype=np.float64)
    x[0] = float(2**60)
    x[1:65] = 1.0 / 64.0
    x[65] = -float(2**60)

    crt = signed_crt_reconstruct_dyadic(w, x)
    assert crt["certified_bound_satisfied"] is True
    assert crt["m_canonical"] == 1
    assert crt["e_canonical"] == 0

    w_wrap = np.array([1.0, 1.0], dtype=np.float64)
    x_wrap = np.array([math.ldexp(1.0, 72), 1.0], dtype=np.float64)
    crt_insufficient = signed_crt_reconstruct_dyadic(w_wrap, x_wrap, force_num_primes=2)
    assert crt_insufficient["certified_bound_satisfied"] is False

    ihd_res = run_certified_interval_hyperdual_study()
    assert ihd_res["point_transcendental_all_4_components_enclose_320b_ref"] is True
    assert ihd_res["finite_neighborhood_taylor_remainder_contained"] is True
    assert ihd_res["all_4_fail_closed_guards_passed"] is True

    old_p = mpmath.iv.prec
    mpmath.iv.prec = 113
    try:
        with pytest.raises(ZeroDivisionError):
            _ = IntervalHyperDual.var((-0.1, 0.1), 1.0, 1.0).reciprocal()
        with pytest.raises(ValueError):
            _ = ihd_unary(IntervalHyperDual.var((-0.05, 0.05), 1.0, 1.0), "relu")
    finally:
        mpmath.iv.prec = old_p


def test_certified_adaptive_engine_cli_resistor_schur_and_mesh_hpt(tmp_path: Path) -> None:
    assert len(ENGINE_ACTIONS_14) == 14
    eng = CertifiedAdaptiveMathEngine()

    with pytest.raises(ValueError, match="Forbidden ground-truth/regime keys"):
        _ = serialize_cold_engine_query({"task_kind": "inner_product", "w": [1.0], "x": [1.0], "regime": "cheat"})

    with pytest.raises(EngineFailClosedAbstentionError):
        _ = eng.solve_cold_artifact(
            serialize_cold_engine_query({"task_kind": "inner_product", "w": [float("nan")], "x": [1.0]})
        )

    engine_study = run_certified_adaptive_engine_and_residual_runtime_study()
    assert engine_study["all_14_actions_exercised"] is True
    assert engine_study["all_14_prospective_certificates_sound"] is True
    assert engine_study["all_5_adversarial_traps_zero_false_accepts"] is True

    # Test standalone CLI in a cold subprocess:
    cli_path = REPO_ROOT / "scripts" / "adaptive_math_engine_cli.py"
    q_raw = tmp_path / "q.json"
    q_came = tmp_path / "q.came.json"
    q_out = tmp_path / "out.json"
    q_raw.write_text(
        json.dumps(
            {
                "task_kind": "linear_observable",
                "A0": [[2, 1], [1, 3]],
                "b": [1, 2],
                "C": [[1, 0], [0, 1]],
                "require_exact": True,
                "tolerance": 0.0,
            }
        ),
        encoding="utf-8",
    )
    subprocess.run([sys.executable, str(cli_path), "pack", str(q_raw), str(q_came)], check=True, timeout=20)
    subprocess.run([sys.executable, str(cli_path), "solve", str(q_came), "--out", str(q_out)], check=True, timeout=20)
    sol = json.loads(q_out.read_text(encoding="utf-8"))
    assert sol["status"] == "CERTIFIED"
    assert sol["selected_action"] == "A13_Exact_Rational_Q"
    assert sol["result"] == ["1/5", "3/5"]
    _ = eng

    # Disconnected internal resistor island must fail closed:
    lap_bad = np.array(
        [[1.0, -1.0, 0.0, 0.0], [-1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0], [0.0, 0.0, -1.0, 1.0]],
        dtype=np.float64,
    )
    with pytest.raises(DisconnectedInternalIslandError):
        _ = kron_schur_reduce_resistor_network(lap_bad, [0, 1], [2, 3])

    mesh_res = run_homological_perturbation_practical_mesh_study()
    assert mesh_res["all_16_betti_trajectories_exact_match"] is True
    assert mesh_res["all_16_harmonic_cycle_embeddings_closed"] is True
    assert mesh_res["top_svd_destroys_all_4_holes"] is True


def test_information_telescoping_blackbox_guarded_splits_and_matrix_hyperdual() -> None:
    hier = run_hierarchical_predictive_information_budget_study()
    assert hier["deterministic_chain_telescoping"]["exact_telescoping_verified"] is True
    assert hier["approximate_multilayer_non_telescoping"]["both_sub_and_super_additive_demonstrated"] is True
    assert hier["transported_allocation_beats_uniform_4_4_4"] is True

    bb = run_black_box_identifiability_frontier_study()
    assert bb["hermite_value_and_d1_blind_verified"] is True
    assert bb["internal_gauge_unidentifiable_under_all_blackbox_tiers"] is True

    for fam in (
        "A_Isomorphic_DisjointAlphabet",
        "B_Shared_Quadratic_Intermediate",
        "C_Unrelated_Linear_vs_Multiplicative",
        "D_Conflicting_AntiAligned",
    ):
        ds = build_guarded_family_dataset(fam, 101)
        assert ds["train_eval_overlap_count"] == 0

    rng = np.random.default_rng(42)
    a = MatrixHyperDual(*(rng.standard_normal((4, 4)) for _ in range(4)))
    b = MatrixHyperDual(*(rng.standard_normal((4, 4)) for _ in range(4)))
    c = MatrixHyperDual(*(rng.standard_normal((4, 4)) for _ in range(4)))
    assert float(np.linalg.norm(((a @ b) @ c).v12 - (a @ (b @ c)).v12)) < 1e-13
    assert float(np.linalg.norm((a @ b).v12 - (b @ a).v12)) > 1e-2
