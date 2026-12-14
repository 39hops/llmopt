"""Phase O — Suite 4 Driver:
`PRE-REG PHASE-O-SUITE-4-CONDITIONAL-INFO-REPAIR-BIT-SYNERGY-BLACKBOX-AND-ANALYTIC-ATLAS`

Executes Track `O3` Conditional Information Recovery, Bit Synergy & Analytic Geometry (`§§13, 14, 15, 23, 24, 30`):
  1. `CONDITIONAL-INFORMATION-REPAIR-0` (`§13`, `PO_CERT_6`): Exact discrete & `Qwen3.8 L23`
     verification of `I(Y;X|Z) - I(Y;X|Z,S) = I(Y;S|Z)` across 3 recoverability regimes and 8
     side-information mechanisms with Lagrangian rate-distortion selection.
  2. `CONDITIONAL-BIT-UTILITY-AND-SYNERGY-0` (`§14`, `PO_CERT_8`): Boolean Mobius bit-utility
     decomposition across pure XOR parity synergy (`5.30x` over greedy 1-bit selection), submodular
     redundant bits, rare-spike `BF16` high-exponent outlier bits, `Qwen3.8 L23` 4-bit bitplanes,
     and cross-resource `Weight-Bits x Accumulator-Precision` Mobius synergy.
  3. `HIERARCHICAL-PREDICTIVE-INFORMATION-BUDGET-0` (`§15`, `PO_CERT_9`): Exact 3-stage
     deterministic chain telescoping (`0.0` residual) vs non-telescoping 3-layer neural
     sub-additive cancellation & super-additive amplification, plus transported sensitivity budgets.
  4. `BLACK-BOX-IDENTIFIABILITY-FRONTIER-1` (`§30`, `PO_CERT_14`): 6 oracle tiers x 6 operator
     families (Hermite `prod (x-x_j)^2` value+derivative blind twins, rational contour residues,
     Kronecker centralizers, compact ReLU hats, Nyquist-aliased trig, and internal `(B S^-1)(S A)`).
  5. `SENSITIVITY-ANALYTICITY-JOINT-ATLAS-0` (`§23`, `PO_CERT_15, PO_CERT_16`) &
     `GAUGE-CONSTRAINED-ANALYTIC-RADIUS-OPTIMIZATION-0` (`§24`): `RMSNorm` equal-radius Jacobian
     dissociation, `SiLU` `16x` equal-sensitivity pole-radius anisotropy, prospective `20 / 20`
     Cauchy Taylor degree selection, Hadamard chart optimization, and the ill-conditioned larger-`R`
     worse-error counterexample.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.compiled_exact_acc_logit_margins_interval_hd_and_crt import (  # noqa: E402
    load_phase_o_retained_operators,
)
from llmopt.weightspace.conditional_info_repair_synergy_blackbox_and_analytic_atlas import (  # noqa: E402
    run_black_box_identifiability_frontier_study,
    run_conditional_bit_utility_and_synergy_study,
    run_conditional_information_repair_study,
    run_hierarchical_predictive_information_budget_study,
    run_sensitivity_analyticity_and_gauge_radius_study,
)

BASELINE_MAIN_SHA = "a9ca014fdce00e05285d026c84d6cad18ab5ded8"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _git_branch() -> str:
    return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True).strip()


def main() -> None:
    t0 = time.perf_counter()
    ops = load_phase_o_retained_operators()

    info_repair = run_conditional_information_repair_study(ops)
    assert info_repair["exact_conditional_mi_identity_max_residual_bits"] < 1e-13
    assert info_repair["zero_byte_postproc_recovers_zero_nullspace_bits"]
    assert info_repair["task_nullspace_repair_recovers_zero_predictive_bits"]

    bit_syn = run_conditional_bit_utility_and_synergy_study(ops)
    assert bit_syn["xor_parity_synergy_vs_greedy"]["synergy_gain_over_greedy_x"] > 5.0
    assert bit_syn["weight_x_accumulator_cross_resource_synergy"]["strictly_positive_synergy"]

    hier_bud = run_hierarchical_predictive_information_budget_study()
    assert hier_bud["deterministic_chain_telescoping"]["exact_telescoping_verified"]
    assert hier_bud["approximate_multilayer_non_telescoping"]["both_sub_and_super_additive_demonstrated"]
    assert hier_bud["transported_allocation_beats_uniform_4_4_4"]

    bb_front = run_black_box_identifiability_frontier_study()
    assert bb_front["hermite_value_and_d1_blind_verified"]
    assert bb_front["internal_gauge_unidentifiable_under_all_blackbox_tiers"]

    sens_anal = run_sensitivity_analyticity_and_gauge_radius_study(ops)
    assert sens_anal["prospective_cauchy_degree_selector_20_queries"]["prospective_tolerance_passes"] == 20
    assert sens_anal["gauge_analytic_radius_optimization_and_counterexample"][
        "larger_analytic_radius_worsens_net_error_counterexample_verified"
    ]

    mod_path = ROOT / "llmopt" / "weightspace" / "conditional_info_repair_synergy_blackbox_and_analytic_atlas.py"
    receipt: dict[str, Any] = {
        "experiment_id": "CONDITIONAL-INFO-REPAIR-0-BIT-SYNERGY-0-HIER-BUDGET-0-BLACKBOX-1-AND-ANALYTIC-0",
        "phase": "O",
        "date": "2026-12-14",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "git_head_at_run": _git_head(),
        "git_branch": _git_branch(),
        "source_script": "scripts/study_conditional_info_repair_synergy_blackbox_and_analytic_atlas.py",
        "source_module": "llmopt/weightspace/conditional_info_repair_synergy_blackbox_and_analytic_atlas.py",
        "source_module_sha256": _file_sha256(mod_path),
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(time.perf_counter() - t0, 4),
        "conditional_information_repair_0": info_repair,
        "conditional_bit_utility_and_synergy_0": bit_syn,
        "hierarchical_predictive_information_budget_0": hier_bud,
        "black_box_identifiability_frontier_1": bb_front,
        "sensitivity_analyticity_and_gauge_radius_0": sens_anal,
    }
    assert not receipt["scipy_imported"], "scipy must not be imported!"

    out_dir = ROOT / "logs" / "research_2026_12_14o"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "conditional_info_repair0_bit_synergy0_hier_budget0_blackbox1_and_analytic0.json"
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[OK] Suite O4 complete in {receipt['wall_time_s']}s -> {out_path.relative_to(ROOT)} "
        f"(XOR synergy {bit_syn['xor_parity_synergy_vs_greedy']['synergy_gain_over_greedy_x']}x, "
        f"Cauchy selector 20/20)"
    )


if __name__ == "__main__":
    main()
