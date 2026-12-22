"""Tests for Phase AC11 & AC12 shift memory, option-to-stop decisions, and unified ledger."""

from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = REPO_ROOT / "logs" / "research_2026_12_22ac" / "phase_ac11_ac12_shift_memory_and_stop_decision0.json"
LEDGER_PATH = REPO_ROOT / "docs" / "phase_ab_ac_claim_ledger.json"


def test_ac11_ac12_receipt_and_claim_ledger() -> None:
    assert RECEIPT_PATH.exists(), "Run phase_ac11_ac12_shift_memory_and_stop_decision.py first"
    assert LEDGER_PATH.exists(), "Missing docs/phase_ab_ac_claim_ledger.json"
    r = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))

    # AC11: Memory cap respected across all policies; discrete hypothesis retention eliminates invalid interpolation
    ac11 = r["ac11_distribution_shifts_and_uncertainty_memory"]
    assert ac11["synthetic_only_no_live_finance"] is True
    by_pol = {p["policy"]: p for p in ac11["policy_comparison"]}
    for p in by_pol.values():
        assert p["active_memory_bytes"] <= ac11["memory_cap_bytes"]
    assert by_pol["anticipated_linear_summary_mean_interp"]["invalid_interpolation_errors"] > 0
    assert by_pol["discrete_multihypothesis_4worlds"]["invalid_interpolation_errors"] == 0
    assert by_pol["online_hybrid_discrete_plus_archive"]["invalid_interpolation_errors"] == 0
    assert (
        by_pol["online_hybrid_discrete_plus_archive"]["mean_total_cost"]
        < by_pol["irreversible_discard_greedy"]["mean_total_cost"]
    )

    # AC12: Stopping / computing directly chosen on all 3 direct-optimal tasks, installing chosen on beneficial tasks
    kd = {d["task_id"]: d for d in r["ac12_autonomous_representation_or_stop"]["known_horizon_decisions"]}
    assert "COMPUTE_DIRECTLY_STOP" in kd["NEW_T4_SHORT_BATCH_Q3_STOP_DIRECT_WINS"]["decision"]
    assert "COMPUTE_DIRECTLY_STOP" in kd["NEW_T5_FULL_RANK_FEISTEL_MIXER_NO_QUOTIENT_STOP"]["decision"]
    assert "COMPUTE_DIRECTLY_STOP" in kd["NEW_T6_CHEAP_DIRECT_MODULAR_SUM_MARGINAL_LOSS_STOP"]["decision"]
    assert kd["NEW_T1_RING32_ALTERNATING_INVARIANT_MOD11"]["decision"] == "INSTALL_VERIFIED_REPRESENTATION"
    assert (
        kd["NEW_T1_RING32_ALTERNATING_INVARIANT_MOD11"]["controller_total_cost"]
        < kd["NEW_T1_RING32_ALTERNATING_INVARIANT_MOD11"]["direct_baseline_cost"]
    )

    # Q = 1, 10, 100, 1000, 10000 table present for every task
    for ud in r["ac12_autonomous_representation_or_stop"]["unknown_horizon_cost_vs_query_table"]:
        assert set(ud["cumulative_costs_by_Q"].keys()) == {"1", "10", "100", "1000", "10000"}

    assert ledger["total_claims"] >= 12
    assert all("shortest_overturning_experiment" in c and "evidence_tier" in c for c in ledger["claims"])
