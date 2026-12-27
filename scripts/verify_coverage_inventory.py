"""CI Verifier for `docs/phase_ad_coverage_inventory.json` (Phase AD9).

Enforces two permanent CI gates:
  1. Missing-Dependency & Hash-Integrity Gate:
     - Every claim must define all 16 required schema fields, belong to one of the 9 required themes,
       and carry one of the 7 allowed classifications (`implemented`, `independently_replayed`,
       `incomplete`, `superseded`, `failed`, `blocked`, `still_open`).
     - Every path in `code_paths`, `test_paths`, and non-null `receipt_path` must exist in the repository.
     - Every `implemented` or `independently_replayed` claim MUST provide non-empty `code_paths`,
       non-empty `test_paths`, non-empty `replay_command`, and a non-null `receipt_path` whose live
       SHA-256 on disk matches `receipt_sha256` bit-for-bit.
     - Zero local filesystem paths (`<user-home>/...`) may appear anywhere in the inventory.
  2. Anti-Misleading-Promotion Gate:
     - Known withdrawn, failed, superseded, blocked, open, and incomplete claims are locked to their
       honest classification and cannot be promoted to `implemented` or `independently_replayed`.
     - `superseded` claims MUST point via `historical_replacement` to an existing active claim ID in
       the inventory.
     - Computer-assisted SMT claims (`CLM_AC1_SKIP_MOD5_MOD6_SMT`, `CLM_AC3_BIASFREE_INDEP_MOD4_SMT`)
       cannot be promoted to `LEAN4_KERNEL_UNCONDITIONAL`.
     - Apple-Metal-only claims (`CLM_AD8_EQUAL_QUALITY_FULL_BYTES_METAL`) must explicitly retain
       Apple Silicon / no-NVIDIA-extrapolation assumptions.
     - Remaining gaps (`A`, `B`, `C..R`, blocked items, open intervals) must remain explicitly enumerated
       rather than claiming full project completeness from filenames.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INVENTORY = REPO_ROOT / "docs" / "phase_ad_coverage_inventory.json"

REQUIRED_THEMES = {
    "precision",
    "phase_rotations",
    "flow_recurrence",
    "graph_languages",
    "koopman_and_latent_computation",
    "structured_models",
    "mathematical_widths",
    "arithmetic",
    "memory",
}

ALLOWED_CLASSIFICATIONS = {
    "implemented",
    "independently_replayed",
    "incomplete",
    "superseded",
    "failed",
    "blocked",
    "still_open",
}

REQUIRED_CLAIM_FIELDS = {
    "claim_id",
    "theme",
    "subtheme",
    "phase",
    "requested_experiment",
    "code_paths",
    "test_paths",
    "replay_command",
    "receipt_path",
    "receipt_sha256",
    "assumptions",
    "evidence_tier",
    "outcome",
    "classification",
    "historical_replacement",
    "owner",
}

# Exact anti-promotion lock table: every historical defect, negative result, superseded metric,
# governance hold, open mathematical interval, and unaudited early-phase gap is pinned here!
PROTECTED_NON_PROMOTABLE_CLAIMS: dict[str, str] = {
    "CLM_HIST_HAAR_ALIASED_225US": "failed",
    "CLM_AB11_QWEN_KOOPMAN_SPEC_LOSS": "failed",
    "CLM_AD4_AC62_PRIMARY_TRANSFER_0_OF_30": "failed",
    "CLM_AB11_CPU_SELECTIVE_WIDENING_WALL_LOSS": "failed",
    "CLM_S2_FRACTAL_ESCAPE_PRIOR_NEGATIVE": "failed",
    "CLM_AD25Q_LEARNED_VS_RANDOM_WHOLE_EQUATIONS_NEGATIVE": "failed",
    "CLM_AD26Q_AD28Q_CARRY_DIAG_AND_EXIT_GATE_NEGATIVES": "failed",
    "CLM_AD211Q_AD212Q_STRESS_SINGLETON_AND_DORMANT_HORIZON_NEGATIVES": "failed",
    "CLM_AD210Q_UNRELATED_JOIN_MEMORIZATION_AND_HIDDEN_GEN_NEGATIVES": "failed",
    "CLM_AD212Q_AD213Q_FRESH_AND_0_OF_12_AND_SINGLETON_STOP_NEGATIVES": "failed",
    "CLM_AD213Q_SELF_PLAY_REHEARSAL_AND_MODAL_PREFIX_NEGATIVES": "failed",
    "CLM_AD214Q_DIRECT_PREDICTION_AND_54_OUTSIDE_NEGATIVES": "failed",
    "CLM_AD215Q_LAYERED_MINIMAL_QUERY_LOSS_AND_EXTRAPOLATION_NEGATIVES": "failed",
    "CLM_AD216Q_LITERAL_STREAM_NULL_AND_EXTRA_BIT_COLLAPSE": "failed",
    "CLM_AD217Q_RANDOM_PREVIOUS_ALTERNATE_1SYMBOL_EXCLUSION_NEGATIVES": "failed",
    "CLM_AD219Q_LOCAL_PRODUCER_AND_LOW_Q_SEARCH_NEGATIVES": "failed",
    "CLM_AD221Q_AD222Q_PACKET_ONLY_COHERENT_BLINDNESS_AND_AVERAGE_RISK_RARE_BRANCH_NEGATIVES": "failed",
    "CLM_AD222Q_AD223Q_FIVE_ASSUMPTION_BREAKS_DELAY_AND_AUTOMORPHISM_NEGATIVES": "failed",
    "CLM_AD223Q_AD224Q_SINGLE_SIDE_VERDICT_6QUERY_COLDSTART_AND_GAUGE_IMPOSSIBILITY_NEGATIVES": "failed",
    "CLM_BUILD01_HONEST_OVERPLANNING_BATCH1_METAL_AND_RECURRENT_WALL_LOSSES": "failed",
    "CLM_SYNTHESIS04_DELAY_H_EARLY_EXIT_DRIFT_AND_B1_NEON_HONEST_NEGATIVES": "failed",
    "CLM_SYNTHESIS05_LEARNED_CONTROLLERS_LOSE_WALL_TIME_TO_CHEAPEST_DETERMINISTIC_NEGATIVE": "failed",
    "CLM_SYNTHESIS06_07_SINGLE_QUERY_CONVERSION_LOSS_AND_STATELESS_TWIN_NEGATIVES": "failed",
    "CLM_SYNTHESIS08_09_CPU_REALITY_JOINT_DELETION_AND_FEEDBACK_NEGATIVES": "failed",
    "CLM_SYNTHESIS10_UNIFORM_COLLAPSE_CPU_LOSS_AND_REFUSAL_CERT_NEGATIVES": "failed",
    "CLM_SYNTHESIS11_INCOMPLETE_CAL_SILENT_DRIFT_AND_PAIRWISE_BLINDNESS_NEGATIVES": "failed",
    "CLM_SYNTHESIS12_NONLINEAR_IMPOSSIBILITY_ZEROSHOT_AND_SPARSE_NEGATIVES": "failed",
    "CLM_SYNTHESIS10_BLIND_QUESTION_LATE_STREAMING_RECORDER_AND_LEAN4": "superseded",
    "CLM_SYNTHESIS10_POSTREVEAL_REPLAY_AND_ADVERSARIAL_BREAKS": "superseded",
    "CLM_SYNTHESIS04_CHARGED_ARCHITECTURE_NONPOW2_CLOSURE_AND_SCALAR_CPU_IR": "superseded",
    "CLM_SYNTHESIS04_AUDIT_REPAIRS_AND_EXPOSED_LOOP_REPLAY": "superseded",
    "CLM_SYNTHESIS05_WHOLE_INPUT_CHECK_BUYING_AND_L1_TO_L2_SHORTCUT_DISCOVERY": "superseded",
    "CLM_SYNTHESIS05R_PROSPECTIVE_UNEXPOSED_REPRESENTATIONS_AND_FACTORIAL": "superseded",
    "CLM_PRE_AC1_SKIP_MOD3_WIDTH2_DRAFT": "superseded",
    "CLM_AD_FOLLOWUP19_AD216Q_PRICED_REDUNDANT_STATE_REUSE": "superseded",
    "CLM_AD_FOLLOWUP22_AD218Q_ADAPTIVE_W_PLUS_K_AND_CHECKABLE_ABSTENTION": "superseded",
    "CLM_AD_FOLLOWUP24_AD219Q_PROTOTYPE_PRODUCER_REVERSAL_AND_SEALED_HOLDOUT": "superseded",
    "CLM_AD_FOLLOWUP26_AD222Q_ANONYMOUS_COUNTEREXAMPLE_QUESTION_DISCOVERY": "superseded",
    "CLM_BANKED_AD26Q_WHOLE_EXPERIMENT_HYPOTHESIS_DISCRIMINATION": "superseded",
    "CLM_AC6_MOD31_50PCT_PROSE_LABEL": "superseded",
    "CLM_AC8_LEAKED_TIMING_AND_POLICY_CONFLATION": "superseded",
    "CLM_AC10_UNALIGNED_W12_AND_PROJ_ONLY_BYTES": "superseded",
    "CLM_AC12_ORACLE_SUPPLIED_COST_FIELDS": "superseded",
    "CLM_AD2_TRAINING_CENTERED_BIAS_MISMATCH_SUPERSEDED": "superseded",
    "CLM_AD5_READOUT_ONLY_MOD31_HYPOTHESIS_SUPERSEDED": "superseded",
    "CLM_GOV_PR33_MOD5_CENSUS_HOLD": "blocked",
    "CLM_AD7_AXIOM_NATIVE_BATCH_VERIFIER_PROPOSAL": "blocked",
    "CLM_OPEN_SKIP_MOD7_MOD9_INTERVAL_1_2": "still_open",
    "CLM_OPEN_BIASFREE_NON4DIV_INTERVAL_3_4": "still_open",
    "CLM_OPEN_THREE_OPERAND_AND_LATIN5_LOWER": "still_open",
    "CLM_OPEN_AD213Q_TRIGRAM_PAIR_COVER_AND_ID_INTERVALS": "still_open",
    "CLM_OPEN_AD215Q_SIGNED_PATH_MONITOR_ALL_INPUT_1E9_WIDTH": "still_open",
    "CLM_Q3A_THUE_MORSE_ONE_HALF_PRIOR_WORK_NOT_IN_LEAN": "still_open",
    "CLM_Q3B_JOINT_WIDTH_LENGTH_ASYMPTOTIC_HAND_PROOF": "still_open",
    "CLM_BANKED_AD24_TO_AD28_NEXT_PHASE_PROGRAM": "still_open",
    "CLM_GAP_EARLY_PHASES_A_B_OMITTED_TESTS": "incomplete",
    "CLM_GAP_LEGACY_PHASES_C_TO_R_UNAUDITED_CLAIMS": "incomplete",
}

SMT_ASSISTED_CLAIM_IDS = {
    "CLM_AC1_SKIP_MOD5_MOD6_SMT",
    "CLM_AC3_BIASFREE_INDEP_MOD4_SMT",
}

LOCAL_PATH_RE = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+")


def validate_coverage_inventory(payload: dict[str, Any], repo_root: Path = REPO_ROOT) -> list[str]:
    errors: list[str] = []

    raw_serialized = json.dumps(payload)
    if LOCAL_PATH_RE.search(raw_serialized):
        errors.append("Inventory contains forbidden machine-local user-home path")

    claims = payload.get("claims")
    if not isinstance(claims, list) or not claims:
        return ["Inventory missing non-empty 'claims' list"]

    seen_ids: dict[str, dict[str, Any]] = {}
    themes_present: set[str] = set()
    classes_present: set[str] = set()

    for idx, c in enumerate(claims):
        if not isinstance(c, dict):
            errors.append(f"Claim #{idx} is not a JSON object")
            continue
        cid = c.get("claim_id", f"<unnamed_{idx}>")
        if cid in seen_ids:
            errors.append(f"Duplicate claim_id: {cid}")
        seen_ids[cid] = c

        missing_f = REQUIRED_CLAIM_FIELDS - set(c.keys())
        if missing_f:
            errors.append(f"{cid}: missing required fields {sorted(missing_f)}")
            continue

        theme = c["theme"]
        if theme not in REQUIRED_THEMES:
            errors.append(f"{cid}: invalid theme {theme!r}")
        else:
            themes_present.add(theme)

        cl = c["classification"]
        if cl not in ALLOWED_CLASSIFICATIONS:
            errors.append(f"{cid}: invalid classification {cl!r}")
        else:
            classes_present.add(cl)

        # Dependency existence checks
        code_paths = c["code_paths"]
        test_paths = c["test_paths"]
        if not isinstance(code_paths, list) or not code_paths:
            errors.append(f"{cid}: code_paths must be a non-empty list")
        else:
            for cp in code_paths:
                if not (repo_root / cp).exists():
                    errors.append(f"{cid}: missing code dependency {cp!r}")

        if not isinstance(test_paths, list) or not test_paths:
            errors.append(f"{cid}: test_paths must be a non-empty list")
        else:
            for tp in test_paths:
                if not (repo_root / tp).exists():
                    errors.append(f"{cid}: missing test dependency {tp!r}")

        if not isinstance(c["replay_command"], str) or not c["replay_command"].strip():
            errors.append(f"{cid}: empty replay_command")

        if not isinstance(c["assumptions"], str) or len(c["assumptions"].strip()) < 10:
            errors.append(f"{cid}: assumptions must be explicit (>=10 chars)")

        if not isinstance(c["owner"], str) or not c["owner"].strip():
            errors.append(f"{cid}: missing owner")

        rpath = c["receipt_path"]
        rsha = c["receipt_sha256"]
        if cl in ("implemented", "independently_replayed"):
            if not rpath:
                errors.append(f"{cid}: classification {cl!r} requires non-null receipt_path")
            if not rsha:
                errors.append(f"{cid}: classification {cl!r} requires non-null receipt_sha256")

        if rpath is not None:
            rp_full = repo_root / rpath
            if not rp_full.is_file():
                errors.append(f"{cid}: missing receipt_path on disk {rpath!r}")
            else:
                actual_sha = hashlib.sha256(rp_full.read_bytes()).hexdigest()
                if rsha != actual_sha:
                    errors.append(f"{cid}: receipt_sha256 mismatch for {rpath!r} (expected {rsha}, actual {actual_sha})")

        # Anti-misleading-promotion checks per claim
        if cid in SMT_ASSISTED_CLAIM_IDS and c["evidence_tier"] == "LEAN4_KERNEL_UNCONDITIONAL":
            errors.append(f"{cid}: misleading promotion of computer-assisted SMT result to LEAN4_KERNEL_UNCONDITIONAL")

        if cid == "CLM_AD8_EQUAL_QUALITY_FULL_BYTES_METAL":
            if "Apple" not in c["assumptions"] or "NVIDIA" not in c["assumptions"]:
                errors.append(f"{cid}: must explicitly preserve Apple Silicon scope and no-NVIDIA-extrapolation assumption")

    # Ensure all 9 themes and all 7 classifications are covered
    missing_themes = REQUIRED_THEMES - themes_present
    if missing_themes:
        errors.append(f"Inventory missing required themes: {sorted(missing_themes)}")

    missing_classes = ALLOWED_CLASSIFICATIONS - classes_present
    if missing_classes:
        errors.append(f"Inventory missing required classifications: {sorted(missing_classes)}")

    # Check protected non-promotable claims cannot be deleted or promoted!
    for prot_id, req_status in PROTECTED_NON_PROMOTABLE_CLAIMS.items():
        if prot_id not in seen_ids:
            errors.append(f"Protected historical/negative/open/gap claim {prot_id!r} was deleted from inventory!")
            continue
        actual_status = seen_ids[prot_id].get("classification")
        if actual_status != req_status:
            errors.append(
                f"Misleading promotion / status alteration on {prot_id!r}: required {req_status!r}, found {actual_status!r}"
            )

    # Check superseded claims link to a valid active historical_replacement
    for cid, c in seen_ids.items():
        if c.get("classification") == "superseded":
            rep = c.get("historical_replacement")
            if not isinstance(rep, str) or not rep.strip():
                errors.append(f"{cid}: superseded claim missing historical_replacement")
            elif rep not in seen_ids:
                errors.append(f"{cid}: historical_replacement {rep!r} not found in inventory claims")
            elif seen_ids[rep].get("classification") not in ("implemented", "independently_replayed"):
                errors.append(
                    f"{cid}: historical_replacement {rep!r} must be active ('implemented' or 'independently_replayed')"
                )

    # Check remaining gaps section retains omitted early phases A, B and C..R
    gaps = payload.get("remaining_coverage_gaps", {})
    omitted = set(gaps.get("omitted_or_pre_lettered_early_phases", []))
    if not {"A", "B"}.issubset(omitted):
        errors.append("remaining_coverage_gaps must retain omitted/pre-lettered early phases A and B")
    unaudited = set(gaps.get("script_and_pytest_only_phases_without_per_claim_ledger", []))
    if not {"C", "I", "M", "R"}.issubset(unaudited):
        errors.append("remaining_coverage_gaps must retain script/pytest-only un-ledgered phases C..R")

    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    args = ap.parse_args()

    if not args.inventory.is_file():
        print(f"FAIL: inventory file missing: {args.inventory}", file=sys.stderr)
        return 1

    payload = json.loads(args.inventory.read_text(encoding="utf-8"))
    errs = validate_coverage_inventory(payload, REPO_ROOT)
    if errs:
        print(f"FAIL: {len(errs)} coverage inventory violation(s):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "status": "PASS",
                "inventory": str(args.inventory.relative_to(REPO_ROOT)),
                "total_claims_verified": len(payload["claims"]),
                "protected_non_promotable_claims_checked": len(PROTECTED_NON_PROMOTABLE_CLAIMS),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
