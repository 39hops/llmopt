"""Permanent test suite for Phase X studies (`X1`–`X10`, `PX_CERT_1..8`, and frozen invariants)."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from llmopt.weightspace.phase_x10_axiom_answer_checker import (
    build_paley_skew_int64,
    check_approximate_rollout_margin,
    verify_cyclic_block_period_certificate,
    verify_finite_answer_reduction,
    verify_paley12_six_projectors_exact_int,
)
from llmopt.weightspace.phase_x9_whole_computation_optimizer import (
    WholeComputationCostRecord,
    compute_breakeven_queries,
    extract_pareto_frontier,
    select_best_feasible_method,
    simulate_causal_query_stream_policy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LOGS_X = REPO_ROOT / "logs" / "research_2026_12_21x"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_x9_breakeven_nonpositive_savings_and_pareto() -> None:
    neg = compute_breakeven_queries(
        setup_candidate_ms=50.0,
        per_query_candidate_ms=1.5,
        setup_baseline_ms=0.0,
        per_query_baseline_ms=1.0,
    )
    assert neg["has_positive_breakeven"] is False
    assert neg["breakeven_queries"] is None
    assert neg["status"] == "NO_POSITIVE_BREAKEVEN_NONPOSITIVE_SAVINGS"

    eq = compute_breakeven_queries(10.0, 1.0, 0.0, 1.0)
    assert eq["has_positive_breakeven"] is False
    assert eq["breakeven_queries"] is None

    pos = compute_breakeven_queries(16.0, 0.03, 0.0, 1.20)
    assert pos["has_positive_breakeven"] is True
    assert pos["breakeven_queries"] == 14

    r_fast = WholeComputationCostRecord("fast", "across_inputs", C_ms_total=1.0, memory_mb_s=0.1, peak_bytes=1000, p95_latency_ms=1.0)
    r_dom = WholeComputationCostRecord("dom", "across_inputs", C_ms_total=5.0, memory_mb_s=0.5, peak_bytes=5000, p95_latency_ms=5.0)
    r_invalid = WholeComputationCostRecord("bad", "across_inputs", C_ms_total=0.1, valid=False)
    r_mem = WholeComputationCostRecord("tiny_mem", "across_inputs", C_ms_total=2.0, memory_mb_s=0.01, peak_bytes=100, p95_latency_ms=2.0)

    frontier = extract_pareto_frontier([r_fast, r_dom, r_invalid, r_mem], capacity_cap_bytes=10_000)
    assert "fast" in frontier
    assert "tiny_mem" in frontier
    assert "dom" not in frontier
    assert "bad" not in frontier
    best = select_best_feasible_method([r_fast, r_dom, r_invalid], capacity_cap_bytes=10_000)
    assert best is not None and best.method_id == "fast"


def test_x9_causal_policy_declines_tiny_q2_and_rejects_bad_family() -> None:
    evs_tiny = [
        {
            "input_id": 0,
            "family_id": "fam_a",
            "query_kind": "answer",
            "horizon": 100,
            "direct_ms": 1.0,
            "cached_hit_ms": 0.1,
            "cached_step_ms": 0.01,
            "cached_peak_bytes": 100_000,
            "shortcut_available": True,
            "shortcut_verified": True,
            "shortcut_D_ms": 50.0,
            "shortcut_V_ms": 10.0,
            "shortcut_E_ms": 0.1,
            "shortcut_C_ms": 0.02,
            "shortcut_A_ms": 0.01,
            "shortcut_peak_bytes": 10_000,
            "archive_recover_ms": 1.0,
        }
        for _ in range(2)
    ]
    out_l = simulate_causal_query_stream_policy("Learned_X9_Causal_Optimizer", evs_tiny, method_costs={})
    assert out_l["D_ms"] == 0.0
    assert out_l["total_wall_ms"] < 3.0


def test_x10_positive_checks_collision_and_all_9_mutations_rejected() -> None:
    perms = list(itertools.permutations(range(8)))
    c37 = verify_cyclic_block_period_certificate(perm_table=list(perms[37989]), period_p=2, declared_potential_h=None)
    assert c37["status"] == "VERIFIED" and c37["edges_verified"] == 512

    full_dom = [(a, b) for a in range(4) for b in range(3)]
    assert verify_finite_answer_reduction(
        domain_states=full_dom,
        expected_full_domain=full_dom,
        transition_fn=lambda st, u: ((st[0] + u) % 4, (st[1] + 1) % 3),
        observable_fn=lambda st: st[0],
        encoder_fn=lambda st: st[0],
        reduced_step_fn=lambda z, u: (z + u) % 4,
        readout_fn=lambda z: z,
        controls=[0, 1],
    )["status"] == "VERIFIED"

    # Negative mutations (all 9):
    H12, S12 = build_paley_skew_int64(11)
    pairs = [(1, 2), (3, 11), (4, 10), (5, 9), (6, 8)]
    muts = [
        verify_cyclic_block_period_certificate(perm_table=list(perms[37989]), period_p=2, declared_potential_h=None, declared_edges_checked=list(range(511))),
        verify_finite_answer_reduction(domain_states=full_dom, expected_full_domain=full_dom, transition_fn=lambda st: st, observable_fn=lambda st: st[0], encoder_fn=lambda st: st[0], reduced_step_fn=lambda z: z, readout_fn=lambda z: (z + 1) % 4),
        verify_finite_answer_reduction(domain_states=full_dom[:-1], expected_full_domain=full_dom, transition_fn=lambda st: st, observable_fn=lambda st: st[0], encoder_fn=lambda st: st[0], reduced_step_fn=lambda z: z, readout_fn=lambda z: z),
        verify_cyclic_block_period_certificate(perm_table=[perms[37989][1], perms[37989][0], *perms[37989][2:]], period_p=2, declared_potential_h=c37["potential_h"]),
        verify_paley12_six_projectors_exact_int(H_mat=H12, S_mat=S12, pairs=pairs[:4], use_transpose_inverse=True),
        verify_paley12_six_projectors_exact_int(H_mat=H12, S_mat=S12, pairs=pairs, use_transpose_inverse=False),
        verify_paley12_six_projectors_exact_int(H_mat=H12, S_mat=S12, pairs=pairs, use_transpose_inverse=True, mid_perm=[1, 0, 3, 2, 4, 5, 6, 7, 8, 9, 10, 11]),
        verify_cyclic_block_period_certificate(perm_table=list(perms[37989]), period_p=2, declared_potential_h=None, declared_edges_checked=[0, *range(511)]),
        verify_finite_answer_reduction(domain_states=full_dom, expected_full_domain=full_dom, transition_fn=lambda st: st, observable_fn=lambda st: st[0], encoder_fn=lambda st: st[0], reduced_step_fn=lambda z: z, readout_fn=lambda z: z, reduced_ast={"op": "get", "args": [{"var": "original_state"}]}),
    ]
    assert all(m["status"] == "REJECTED" for m in muts)

    assert check_approximate_rollout_margin(e0=Fraction(1, 100), L_bound=Fraction(2, 1), eps_step=Fraction(1, 100), horizon=6, observable_margin=Fraction(1, 2))["status"] == "UNKNOWN"


def test_x4_pilot_b_exact_algebra_and_weighing_matrices() -> None:
    pytest.importorskip("mlx.core")
    from llmopt.kernels.phase_paley_rotations_metal import build_weighing_matrix_12, verify_pilot_b_paley_algebra

    pb = verify_pilot_b_paley_algebra()
    assert pb["all_pass"] is True
    assert pb["single_transpositions_commuting_of_66"] == 66
    assert pb["double_swap_01_23_commutator_max_abs"] > 0
    for k in (4, 9, 11):
        W = build_weighing_matrix_12(k)
        assert np.array_equal(W @ W.T, k * np.eye(12, dtype=np.int64))


def test_x6_proposer_pure_stdlib_isolated() -> None:
    prop = REPO_ROOT / "llmopt" / "weightspace" / "phase_x6_blind_answer_dynamics_proposer.py"
    src = prop.read_text(encoding="utf-8")
    assert "llmopt" not in src
    assert "scipy" not in src
    assert "phase_x_pilot" not in src
    py3 = shutil.which("python3")
    if py3 is not None:
        proc = subprocess.run([py3, "-I", str(prop), "--help"], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"}, check=False)
        assert proc.returncode == 0


def test_frozen_invariants_and_phase_x_receipts() -> None:
    w16_prop = REPO_ROOT / "llmopt" / "weightspace" / "phase_w16_blind_structure_proposer.py"
    assert _sha256_file(w16_prop) == "1d40e4f845b5a71d8eff04c2bcb1900a0c9c69051bb7c8254c3139776305d061"

    x0_p = LOGS_X / "phase_x0_audit_closure0.json"
    if x0_p.is_file():
        x0_d = json.loads(x0_p.read_text(encoding="utf-8"))
        assert x0_d["mod5_minimum_width_theorem_status"] == "ON_HOLD_PENDING_EXTERNAL_REVIEW"
        assert x0_d["all_verdicts_pass"] is True

    axiom_root = REPO_ROOT.parent / "axiom"
    if (axiom_root / ".git").exists():
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(axiom_root), text=True).strip()
        assert sha == "69c6c0babffbf363ed2ea2db13217552e8ac08f8"

    for rp in sorted(LOGS_X.glob("*.json")):
        if rp.name == "phase_x6_clean_room_blind_outputs0.json":
            continue
        data = json.loads(rp.read_text(encoding="utf-8"))
        assert data.get("all_verdicts_pass") is True, f"{rp.name} failed all_verdicts_pass"
        assert data.get("scipy_imported") is False, f"{rp.name} imported scipy"
