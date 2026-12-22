"""Phase AA1 Pre-Test Freeze Driver (runs BEFORE Commit 1; NEVER opens `test_tokens`).

1. Calls `phase_aa0_cohort_generator.generate_cohort()` to produce the 12-model opaque
   cohort (`M_00 .. M_11`) and evaluator SHA-256 commitment (without returning or
   reading `test_tokens` or true model identities).
2. Runs `phase_aa1_blind_measurement_proposer.py` in a fresh isolated subprocess
   (`python -I`, minimal env, zero `llmopt` imports, zero `scipy` imports) once per
   opaque model `M_00 .. M_11`.
3. Freezes all discovered bases `C`, polynomial coefficients `theta`, readouts `R_z, b_z`,
   costs, equal-budget null searches, single-coefficient intervention grids, pre-test
   exact-relation/partial/approx/abstention predictions, decision criteria, and
   uncertainty protocol into:
     - `logs/research_2026_12_21aa/phase_aa1_pretest_freeze_manifest0.json`
     - `docs/preregs/phase-aa-precomparison-first-pass-2026-12-21aa.json`
   pinning SHA-256 of all 4 AA code modules BEFORE Commit 1.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any

from llmopt.weightspace import phase_aa0_cohort_generator as _aa0
from llmopt.weightspace import phase_aa1_blind_measurement_proposer as _prop_meta

REPO_ROOT = Path(__file__).resolve().parents[2]
AA0_PATH = REPO_ROOT / "llmopt" / "weightspace" / "phase_aa0_cohort_generator.py"
PROPOSER_PATH = REPO_ROOT / "llmopt" / "weightspace" / "phase_aa1_blind_measurement_proposer.py"
PRETEST_PATH = REPO_ROOT / "llmopt" / "weightspace" / "phase_aa1_pretest_freeze.py"
POSTTEST_PATH = REPO_ROOT / "llmopt" / "weightspace" / "phase_aa1_posttest_evaluator.py"
OUT_DIR = REPO_ROOT / "logs" / "research_2026_12_21aa"
FREEZE_MANIFEST_PATH = OUT_DIR / "phase_aa1_pretest_freeze_manifest0.json"
PREREG_PATH = REPO_ROOT / "docs" / "preregs" / "phase-aa-precomparison-first-pass-2026-12-21aa.json"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _run_isolated_proposer(opaque_id: str, opaque_npz: Path, timeout_s: float = 120.0) -> dict[str, Any]:
    req = {"opaque_id": opaque_id, "opaque_npz_path": str(opaque_npz)}
    t0 = time.perf_counter_ns()
    proc = subprocess.run(
        [sys.executable, "-I", str(PROPOSER_PATH)],
        input=json.dumps(req),
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
        timeout=timeout_s,
    )
    wall_ms = (time.perf_counter_ns() - t0) / 1e6
    if proc.returncode != 0:
        raise RuntimeError(f"Isolated proposer failed for {opaque_id} (rc={proc.returncode}): {proc.stderr[:1000]}")
    out = json.loads(proc.stdout)
    if out.get("scipy_imported") or out.get("llmopt_imported"):
        raise RuntimeError(f"Isolation violation for {opaque_id}: scipy={out.get('scipy_imported')}, llmopt={out.get('llmopt_imported')}")
    out["subprocess_wall_ms"] = round(wall_ms, 2)
    return out


def run_pretest_freeze() -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREREG_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Guard: never run pretest freeze over an already-written post-test receipt
    post_path = OUT_DIR / "phase_aa1_posttest_evaluation0.json"
    if post_path.exists():
        raise RuntimeError("Refusing to overwrite pretest freeze after post-test evaluation already exists.")

    cohort_info = _aa0.generate_cohort()
    opaque_manifest = cohort_info["opaque_manifest"]
    eval_commitment = cohort_info["eval_commitment"]

    # Run blind proposer strictly isolated on each opaque bundle (NO names, NO test_tokens, NO laws)
    model_freezes: dict[str, dict[str, Any]] = {}
    prediction_table: list[dict[str, Any]] = []

    for entry in opaque_manifest["models"]:
        oid = entry["opaque_id"]
        npz_path = REPO_ROOT / entry["npz_relpath"]
        out = _run_isolated_proposer(oid, npz_path)
        model_freezes[oid] = out
        pred = out["pretest_prediction"]
        prediction_table.append(
            {
                "opaque_id": oid,
                "predicted_class": pred["predicted_class"],
                "has_exact_relation_predicted": pred["has_exact_relation_predicted"],
                "is_partial_relation_predicted": pred["is_partial_relation_predicted"],
                "abstained": pred["abstained"],
                "basis_source": pred["basis_source"],
                "selected_k": pred["selected_k"],
                "selected_deg": pred["selected_deg"],
                "selected_mode": pred["selected_mode"],
                "flops_ratio_vs_full48": pred["cost"]["flops_ratio_vs_full48"],
                "active_params": pred["cost"]["total_active_params"],
                "val_kl": round(pred["val_metrics"]["kl"], 6),
                "val_nll": round(pred["val_metrics"]["nll"], 6),
                "full_val_nll": pred["full_val_nll"],
                "bigram_val_nll": pred["bigram_val_nll"],
                "matched_random_val_kl": pred["matched_random_val_kl"],
                "val_max_state_err": pred["val_max_state_err"],
                "track_a_exact_closure": out["track_a_weights_only"]["exact_closure_found"],
                "track_a_eps_alg": out["track_a_weights_only"]["eps_alg"],
                "n_frozen_interventions": len(out["frozen_intervention_grid"]),
            }
        )

    total_ms = (time.perf_counter_ns() - t0) / 1e6
    pinned_hashes = {
        "llmopt/weightspace/phase_aa0_cohort_generator.py": _sha256_file(AA0_PATH),
        "llmopt/weightspace/phase_aa1_blind_measurement_proposer.py": _sha256_file(PROPOSER_PATH),
        "llmopt/weightspace/phase_aa1_pretest_freeze.py": _sha256_file(PRETEST_PATH),
        "llmopt/weightspace/phase_aa1_posttest_evaluator.py": _sha256_file(POSTTEST_PATH),
        "logs/research_2026_12_21aa/phase_aa0_proposer_opaque_manifest0.json": _sha256_file(_aa0.OPAQUE_MANIFEST_PATH),
        "logs/research_2026_12_21aa/phase_aa0_evaluator_commitment0.json": _sha256_file(_aa0.EVAL_COMMITMENT_PATH),
    }

    decision_criteria = {
        "exact_relation_rule": (
            "k <= 12 AND step_flops < 0.25 * FULL_STEP_FLOPS AND unrefreshed 2048-step val "
            "max_state_err <= 1e-8 AND max_logit_err <= 1e-8 AND not unstable."
        ),
        "partial_relation_rule": (
            "Not exact AND ((frac_1step_res < 1e-3 >= 0.70 AND token_median_spike_ratio >= 15.0 AND max > 0.05) "
            "OR (frac_1step_res < 1e-2*q95 >= 0.75 AND q95/q50 >= 15.0 AND max > 0.05)) "
            "AND val_kl < matched_random_val_kl."
        ),
        "approximate_rule": (
            "Not exact/partial AND not unstable AND step_flops < 0.50 * FULL_STEP_FLOPS "
            "AND val_nll < bigram_val_nll AND (matched_random_val_kl - val_kl) >= 0.04."
        ),
        "abstention_rule": "ABSTAIN_NO_SIMPLER_RULE whenever none of exact/partial/approximate criteria holds.",
        "tolerance_horizons_eval": [1e-6, 1e-2, 0.25],
        "intervention_scales": list(_prop_meta.INTERVENTION_SCALES),
        "hidden_state_intervention_norms": [0.1, 0.25, 0.5, 1.0],
        "single_coeff_assertion": "Every perturbation trial modifies strictly 1 entry of theta (all others frozen).",
    }

    uncertainty_protocol = {
        "scipy_imported_allowed": False,
        "exact_arithmetic_library": "stdlib fractions.Fraction + mpmath (50 dps)",
        "confidence_interval_method": "Deterministic stationary block bootstrap (block_len=32, n_draws=2000, alpha=0.05)",
        "claim_levels_separated": [
            "1_exact_algebraic_and_fraction_statements",
            "2_finite_numerical_tolerance_and_horizon",
            "3_held_out_test_accuracy_nll_kl_and_baselines",
            "4_causal_effects_subspace_and_single_coefficient",
        ],
    }

    manifest = {
        "schema_version": "phase_aa1_pretest_freeze_manifest/v1",
        "experiment_id": "PAA1-PRETEST-FREEZE-0",
        "cohort_provenance_label": _aa0.COHORT_PROVENANCE_LABEL,
        "exposure_record": opaque_manifest["exposure_record"],
        "test_set_opened_during_freeze": False,
        "full_48_step_flops": _prop_meta.FULL_STEP_FLOPS,
        "permitted_information_flow": _prop_meta.PERMITTED_INFORMATION_FLOW,
        "decision_criteria": decision_criteria,
        "uncertainty_protocol": uncertainty_protocol,
        "sealed_archive_sha256_commitment": eval_commitment["sealed_archive_sha256"],
        "pinned_file_sha256": pinned_hashes,
        "pretest_prediction_table": prediction_table,
        "counts_by_predicted_class": {
            cls: sum(1 for r in prediction_table if r["predicted_class"] == cls)
            for cls in (
                "EXACT_RELATION_PREDICTED",
                "PARTIAL_RELATION_PREDICTED",
                "APPROXIMATE_SIMPLER_RULE_PREDICTED",
                "ABSTAIN_NO_SIMPLER_RULE",
            )
        },
        "models_frozen": model_freezes,
        "wall_ms": round(total_ms, 2),
        "peak_rss_bytes": _peak_rss_bytes(),
        "scipy_imported": "scipy" in sys.modules,
    }
    FREEZE_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    freeze_sha = _sha256_file(FREEZE_MANIFEST_PATH)

    prereg = {
        "schema_version": "phase_aa_prereg/v1",
        "prereg_id": "phase-aa-precomparison-first-pass-2026-12-21aa",
        "cohort_provenance_label": _aa0.COHORT_PROVENANCE_LABEL,
        "base_commit": "978acc27536213255222d761e5c44b49f962d443",
        "core_question": (
            "Can a learned dynamical system have a small set of computationally useful "
            "measurements that evolves by a simpler rule than the complete state?"
        ),
        "test_set_opened_at_prereg": False,
        "sealed_archive_sha256_commitment": eval_commitment["sealed_archive_sha256"],
        "freeze_manifest_relpath": str(FREEZE_MANIFEST_PATH.relative_to(REPO_ROOT)),
        "freeze_manifest_sha256": freeze_sha,
        "pinned_file_sha256": pinned_hashes,
        "permitted_information_flow": _prop_meta.PERMITTED_INFORMATION_FLOW,
        "decision_criteria": decision_criteria,
        "uncertainty_protocol": uncertainty_protocol,
        "pretest_prediction_table": prediction_table,
        "counts_by_predicted_class": manifest["counts_by_predicted_class"],
        "scipy_imported": "scipy" in sys.modules,
    }
    PREREG_PATH.write_text(json.dumps(prereg, indent=2) + "\n", encoding="utf-8")

    return {
        "freeze_manifest_path": str(FREEZE_MANIFEST_PATH.relative_to(REPO_ROOT)),
        "freeze_manifest_sha256": freeze_sha,
        "prereg_path": str(PREREG_PATH.relative_to(REPO_ROOT)),
        "prereg_sha256": _sha256_file(PREREG_PATH),
        "sealed_archive_sha256": eval_commitment["sealed_archive_sha256"],
        "counts_by_predicted_class": manifest["counts_by_predicted_class"],
        "prediction_table": prediction_table,
        "wall_ms": round(total_ms, 2),
    }
