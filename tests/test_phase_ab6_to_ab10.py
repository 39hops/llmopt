"""Regression tests for Phase AB6–AB10 (`phase_ab6_to_ab10_instruments_and_programs.py`)."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AB610_RECEIPT = REPO_ROOT / "logs" / "research_2026_12_22ab" / "phase_ab6_to_ab10_instruments_and_programs0.json"


def test_ab6_to_ab10_receipt_complete() -> None:
    assert AB610_RECEIPT.exists(), "Run phase_ab6_to_ab10_instruments_and_programs.py first"
    doc = json.loads(AB610_RECEIPT.read_text(encoding="utf-8"))
    assert doc["all_ab6_to_ab10_gates_pass"] is True

    # AB6: Collatz 10^9 progression + K=4096 DP + flow false-visual-recurrence guard
    disc = doc["ab6_trajectories_and_flows"]["discrete_trajectories_and_exact_number_theory"]
    assert disc["collatz_billion_progression_cpp17"]["class_descent"] == 973938025
    assert disc["collatz_billion_progression_cpp17"]["individual_descent"] == 26061974
    assert disc["collatz_billion_progression_cpp17"]["witness"] == 217740015
    assert disc["collatz_4096_exact_density_dp"]["exception_range_verified_through"] == 1363353
    assert disc["goldbach_and_twins_1e6_exact_int_poly"]["twin_prime_pairs_up_to_1e6"] == 8169
    assert disc["euler_gamma_farey_exclusion"]["excluded_denominators_below"] == 102863998

    flows = doc["ab6_trajectories_and_flows"]["continuous_flow_solvers_and_symmetry_skipping"][
        "flow_comparisons_tolerance_1e_minus_4"
    ]
    assert flows["1_exact_rotated_rescaled_control"]["guarded_symmetry_skipper_cycles_skipped"] == 6
    assert flows["3_false_visual_2d_recurrence_control"]["guarded_symmetry_skipper_cycles_skipped"] == 0

    # AB7 & AB9: 128-pair pilot + 32 connected (194) + 32 disconnected BFS impossibility
    ab79 = doc["ab7_and_ab9_blindness_and_programs"]
    assert ab79["ab7_spectral_pilot_128pairs"]["budget_150_verdicts"] == {
        "different": 84,
        "equivalent": 16,
        "unknown": 28,
    }
    assert ab79["ab7_spectral_pilot_128pairs"]["budget_1800_verdicts"] == {
        "different": 96,
        "equivalent": 32,
        "unknown": 0,
    }
    assert ab79["ab7_spectral_pilot_128pairs"]["corruptions_rejected_of_128"] == 128
    assert ab79["ab7_active_128coord_switch_rig"]["connected_32_total_min_execution_price"] == 194
    assert ab79["ab7_active_128coord_switch_rig"]["disconnected_32_bfs_invariant_impossibility_proved"] == 32
    assert ab79["ab7_active_128coord_switch_rig"]["hidden_rate_999_1000_exact_recovery_of_32"] == 32

    # AB8 & AB10: positive vs None Q* and legal design pre-simulation rejection
    ab8 = doc["ab8_causal_total_cost_controller"]
    assert ab8["workload_A_positive_amortization"]["first_winning_query_Q_star"] is not None
    assert ab8["workload_B_honest_no_breakeven"]["first_winning_query_Q_star"] is None
    ab10 = doc["ab10_instrument_design"]
    assert ab10["canonical_environments_4"]["4_impossible_for_every_legal_design"][
        "long_wire_rejected_before_simulation"
    ] is True
