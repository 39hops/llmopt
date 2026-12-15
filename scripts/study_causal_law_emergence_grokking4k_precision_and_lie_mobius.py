"""Phase P Suite 4 Driver — Flagship B 7-Level Causal Mathematical Law Emergence, Deconfounded
Matched-Triple Sample-vs-Feature Alignment, 4,000-Step Grokking & Redundancy-Absorption Trajectories,
Precision-Aware Learning Feedback Loop, and Lie-Bracket Normalized Optimizer Mobius (`§§1, 3.5, 3.6, 6–9, 18, 19`).

Writes strict RFC-8259 JSON receipt (`scipy_imported: false`, `0` NaN/Inf literals):
  `logs/research_2026_12_15p/causal_law_emergence0_grokking_4k_1_precision_law0_and_lie_mobius0.json`
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.causal_law_emergence_grokking4k_precision_and_lie_mobius import (  # noqa: E402
    run_full_phase_p_suite_4,
)

MOD_PATH = ROOT / "llmopt" / "weightspace" / "causal_law_emergence_grokking4k_precision_and_lie_mobius.py"
OUT_PATH = (
    ROOT
    / "logs"
    / "research_2026_12_15p"
    / "causal_law_emergence0_grokking_4k_1_precision_law0_and_lie_mobius0.json"
)


def main() -> None:
    t0 = time.perf_counter()
    results = run_full_phase_p_suite_4()

    scipy_imported = any(name == "scipy" or name.startswith("scipy.") for name in sys.modules)
    assert not scipy_imported, "scipy forbidden in Phase P!"
    wall_s = time.perf_counter() - t0

    receipt = {
        "study_id": "PHASE-P-SUITE-4-CAUSAL-LAW-EMERGENCE-4K-GROKKING-PRECISION-AND-LIE-MOBIUS",
        "date": "2026-12-15",
        "baseline_llmopt_sha": "183dca441e6a030dd6491d89eeca35a9de0aea80",
        "baseline_axiom_sha": "69c6c0babffbf363ed2ea2db13217552e8ac08f8",
        "source_module": "llmopt/weightspace/causal_law_emergence_grokking4k_precision_and_lie_mobius.py",
        "source_module_sha256": hashlib.sha256(MOD_PATH.read_bytes()).hexdigest(),
        "driver_script": "scripts/study_causal_law_emergence_grokking4k_precision_and_lie_mobius.py",
        "scipy_imported": scipy_imported,
        "wall_time_seconds": round(wall_s, 4),
        **results,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(receipt, indent=2, sort_keys=False, allow_nan=False)
    _ = json.loads(
        rendered,
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Forbidden non-RFC8259 literal: {c}")),
    )
    OUT_PATH.write_text(rendered + "\n", encoding="utf-8")

    # Core mathematical & causal assertions:
    sc = results["deconfounded_alignment_and_controls"]["synthetic_controls_pp_cert_7"]
    assert sc["ctrl1_exposes_false_positive_feature_vk"]
    assert sc["ctrl2_exposes_false_negative_feature_vk_while_sample_cka_exact_1"]

    c_jd = results["causal_7_level_law_hierarchy"]["Joint_Dense_FamilyB"]
    c_mem = results["causal_7_level_law_hierarchy"]["NegativeControl_Memorized_RandomLUT"]
    assert c_jd["L1_heldout_generalization_acc"] > 0.90
    assert (
        c_jd["L5_counterfactual_latent_shift_z_to_z_plus_delta"]["joint_both_tasks_counterfactual_hit_rate"]
        > c_jd["L5_counterfactual_latent_shift_z_to_z_plus_delta"]["ctrl_matched_norm_random_direction_joint_hit_rate"]
        + 0.35
    )
    assert c_mem["L1_heldout_generalization_acc"] < 0.15

    lie = results["optimizer_lie_bracket_and_normalized_mobius"]
    assert lie["sgd_vector_field_lie_bracket_pp_cert_15"]["matches_theoretical_cubic_O_eta3_remainder"]
    assert lie["augmented_state_adam_noncommutativity"]["stateful_momentum_induces_noncommutativity_without_curvature"]

    print(
        f"[OK] Suite P4 complete in {wall_s:.4f}s -> {OUT_PATH.relative_to(ROOT)} "
        f"(L1={c_jd['L1_heldout_generalization_acc']:.4f}, "
        f"L5_cf={c_jd['L5_counterfactual_latent_shift_z_to_z_plus_delta']['joint_both_tasks_counterfactual_hit_rate']:.4f}, "
        f"Lie_slope={lie['sgd_vector_field_lie_bracket_pp_cert_15']['empirical_remainder_log_log_slope']:.3f})"
    )


if __name__ == "__main__":
    main()
