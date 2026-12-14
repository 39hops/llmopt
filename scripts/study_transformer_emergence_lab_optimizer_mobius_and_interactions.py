"""Phase O — Suite 5 Driver:
`PRE-REG PHASE-O-SUITE-5-TRANSFORMER-EMERGENCE-LAB-OPT-MOBIUS-AND-INTERACTION-ATLAS`

Executes Track `O4` Flagship B Transformer Emergence Lab & Perturbation Interactions (`§§16, 17, 18, 19, 27, 29` & `§21`):
  1. `SHARED-LAW-TRANSFORMER-REPRESENTATION-EMERGENCE-0` (`§16`, Flagship B & `§21` Causal `LatentMoE`):
     - Bounded Mac CPU 2-layer decoder-only transformers across 4 task-relationship families (`A..D`)
       + random-label memorization control across `3` paired string-derived seeds `{101, 202, 303}`
       with strict `exclude=` prompt guard (`0` train/eval collisions), comparing `Separate`,
       `Joint_Dense`, `Shared_Trunk_Dual_Head`, `Standard_FullDim_MoE`, `Shared_Latent_MoE`, and `Matched_MLP`.
  2. `ORDERED-OPTIMIZER-INTERACTION-MOBIUS-0` (`§17`, `PO_CERT_13`) &
     `ORDERED-OPERATOR-PERTURBATION-ALGEBRA-0` (`§29`, `PO_CERT_11`):
     - `2^5 = 32`-subset chronological replay + `4! = 24`-permutation order audit separating
       `Contract_R1_StateRecomputed_AdamW` from `Contract_R2_FrozenVector_Addition`, paired with
       noncommutative `MatrixHyperDual` propagation and commutator order gaps.
  3. `ERROR-GRAM-BLIND-REGIME-0` (`§18`, `PO_CERT_10`),
     `HESSIAN-GRAM-MOBIUS-INTERACTION-ATLAS-0` (`§19`), &
     `RESIDUAL-STREAM-INTERACTION-COMPLEX-0` (`§27`):
     - 9-regime `rho(u, v)` blind-ratio map, 4-tier adaptive interaction router, and genuine
       square-zero `d^1 o d^0 === 0` residual-stream cochain complex over `Q`.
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
from llmopt.weightspace.transformer_emergence_lab_optimizer_mobius_and_interactions import (  # noqa: E402
    run_error_gram_blind_and_residual_complex_study,
    run_ordered_optimizer_mobius_and_operator_algebra_study,
    run_shared_law_transformer_emergence_study,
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

    emergence_summary, retained_bundle = run_shared_law_transformer_emergence_study()
    assert emergence_summary["strict_exclude_zero_prompt_overlap"], "Prompt contamination detected!"
    assert emergence_summary["memorization_control"]["memorizes_train_without_eval_leakage"], (
        f"Memorization control failed: {emergence_summary['memorization_control']}"
    )

    opt_mobius = run_ordered_optimizer_mobius_and_operator_algebra_study(retained_bundle)
    assert opt_mobius["chronological_24_permutations_order_sensitivity"][
        "stateful_noncommutativity_separated_from_frozen_commutativity"
    ]
    assert opt_mobius["noncommutative_matrix_hyperdual_algebra"]["associativity_v12_residual"] < 1e-13

    blind_and_cochain = run_error_gram_blind_and_residual_complex_study(ops, retained_bundle)
    assert blind_and_cochain["orthogonal_tangent_and_saddle_blind_verified"]
    assert blind_and_cochain["residual_stream_interaction_cochain_complex"]["d1_compose_d0_exact_zero_over_Q"]
    assert blind_and_cochain["residual_stream_interaction_cochain_complex"]["nontrivial_h1_frustration_cycle_detected"]

    mod_path = ROOT / "llmopt" / "weightspace" / "transformer_emergence_lab_optimizer_mobius_and_interactions.py"
    receipt: dict[str, Any] = {
        "experiment_id": "TRANSFORMER-EMERGENCE-0-OPT-MOBIUS-0-ERROR-GRAM-BLIND-0-AND-RES-COMPLEX-0",
        "phase": "O",
        "date": "2026-12-14",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "git_head_at_run": _git_head(),
        "git_branch": _git_branch(),
        "source_script": "scripts/study_transformer_emergence_lab_optimizer_mobius_and_interactions.py",
        "source_module": "llmopt/weightspace/transformer_emergence_lab_optimizer_mobius_and_interactions.py",
        "source_module_sha256": _file_sha256(mod_path),
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(time.perf_counter() - t0, 4),
        "shared_law_transformer_representation_emergence_0": emergence_summary,
        "ordered_optimizer_mobius_and_operator_algebra_0": opt_mobius,
        "error_gram_blind_and_residual_cochain_complex_0": blind_and_cochain,
    }
    assert not receipt["scipy_imported"], "scipy must not be imported!"

    out_dir = ROOT / "logs" / "research_2026_12_14o"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "transformer_emergence0_opt_mobius0_error_gram_blind0_and_res_complex0.json"
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[OK] Suite O5 complete in {receipt['wall_time_s']}s -> {out_path.relative_to(ROOT)} "
        f"(LatentMoE overlap {emergence_summary['causal_latent_moe_vs_fulldim_moe_test']['shared_latent_moe_expert_overlap_over_haar_x']}x "
        f"vs FullDim {emergence_summary['causal_latent_moe_vs_fulldim_moe_test']['standard_fulldim_moe_expert_overlap_over_haar_x']}x)"
    )


if __name__ == "__main__":
    main()
