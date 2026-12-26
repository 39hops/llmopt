"""Phase AD9: Permanent Machine-Readable Coverage Inventory & Gap Reconciler.

Builds `docs/phase_ad_coverage_inventory.json` and `logs/research_2026_12_22ad/phase_ad9_permanent_coverage_inventory0.json`
from:
  1. `audit/source_evidence.csv` (`735` snapshot/path entries across `16` `(repo, snapshot, commit)` pairs,
     optional CLI `--source-evidence-csv` so zero local user paths ever enter tracked files),
  2. `docs/handoffs/*.md` (both pre-December archive handoffs and December `U..AD` phase handoffs),
  3. Existing registries (`docs/phase_s_t_claim_ledger.json`, `docs/mod_add_width_claim_registry.json`,
     `docs/phase_ab_ac_claim_ledger.json`), and
  4. Actual repository history across ALL 30 phase slots (`A..Z`, `AA..AD`).

Covers all 9 required research themes:
  - `precision`
  - `phase_rotations`
  - `flow_recurrence`
  - `graph_languages`
  - `koopman_and_latent_computation`
  - `structured_models`
  - `mathematical_widths`
  - `arithmetic`
  - `memory`

Classifies every claim into one of the 7 required statuses:
  - `implemented`
  - `independently_replayed`
  - `incomplete`
  - `superseded`
  - `failed`
  - `blocked`
  - `still_open`

Explicitly enumerates remaining gaps (including omitted/pre-lettered Phases A–B, un-ledgered Phases C–R,
blocked governance/sibling items, and open mathematical width intervals) instead of claiming completeness
from filenames.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INVENTORY_OUT = REPO_ROOT / "docs" / "phase_ad_coverage_inventory.json"
DEFAULT_RECEIPT_OUT = REPO_ROOT / "logs" / "research_2026_12_22ad" / "phase_ad9_permanent_coverage_inventory0.json"

REQUIRED_THEMES = (
    "precision",
    "phase_rotations",
    "flow_recurrence",
    "graph_languages",
    "koopman_and_latent_computation",
    "structured_models",
    "mathematical_widths",
    "arithmetic",
    "memory",
)

ALLOWED_CLASSIFICATIONS = (
    "implemented",
    "independently_replayed",
    "incomplete",
    "superseded",
    "failed",
    "blocked",
    "still_open",
)


def _sha256_rel(rel_path: str | None) -> str | None:
    if not rel_path:
        return None
    p = REPO_ROOT / rel_path
    if not p.is_file():
        raise FileNotFoundError(f"Missing required inventory artifact on disk: {rel_path}")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _summarize_source_evidence_csv(csv_path: Path | None) -> dict[str, Any]:
    """Summarize `audit/source_evidence.csv` without embedding any local machine filesystem path."""
    if csv_path is None or not csv_path.is_file():
        # Preserve deterministic baseline metadata if run in CI without private packet mounted
        return {
            "source_csv_inspected": False,
            "recorded_total_rows": 735,
            "recorded_snapshots": 16,
            "note": "Pass --source-evidence-csv to re-parse private audit/source_evidence.csv directly.",
        }

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_snapshot: dict[str, dict[str, Any]] = {}
    fetched_blob_rows = 0
    head_existing_llmopt_paths = set()
    head_missing_historical_llmopt_paths = set()
    unique_llmopt_paths = set()

    for r in rows:
        repo = r["repo"].strip()
        snap = r["snapshot"].strip()
        commit = r["commit"].strip()
        rel_file = r["file"].strip()
        blob = r.get("Git blob SHA-1 if fetched", "").strip()
        key = f"{repo}:{snap}:{commit[:12]}"
        entry = by_snapshot.setdefault(
            key,
            {"repo": repo, "snapshot": snap, "commit": commit, "entry_count": 0, "fetched_blob_count": 0},
        )
        entry["entry_count"] += 1
        if blob:
            entry["fetched_blob_count"] += 1
            fetched_blob_rows += 1
        if repo == "llmopt":
            unique_llmopt_paths.add(rel_file)
            if (REPO_ROOT / rel_file).exists():
                head_existing_llmopt_paths.add(rel_file)
            else:
                head_missing_historical_llmopt_paths.add(rel_file)

    return {
        "source_csv_inspected": True,
        "source_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "total_snapshot_path_entries": len(rows),
        "fetched_git_blob_entries": fetched_blob_rows,
        "distinct_snapshots_count": len(by_snapshot),
        "snapshots": list(by_snapshot.values()),
        "distinct_llmopt_paths_in_csv": len(unique_llmopt_paths),
        "distinct_llmopt_paths_present_on_ad_head": len(head_existing_llmopt_paths),
        "branch_specific_paths_not_on_ad_head": sorted(head_missing_historical_llmopt_paths),
    }


def _scan_phase_timeline_a_to_ad() -> list[dict[str, Any]]:
    """Inspect actual repository files across all 30 phase letters `A..Z`, `AA..AD`."""
    phase_codes = [chr(ord("a") + i) for i in range(26)] + ["aa", "ab", "ac", "ad"]
    timeline: list[dict[str, Any]] = []

    ledger_map = {
        "s": ["docs/phase_s_t_claim_ledger.json"],
        "t": ["docs/phase_s_t_claim_ledger.json"],
        "u": ["docs/phase_s_t_claim_ledger.json"],
        "ab": ["docs/mod_add_width_claim_registry.json", "docs/phase_ab_ac_claim_ledger.json"],
        "ac": ["docs/mod_add_width_claim_registry.json", "docs/phase_ab_ac_claim_ledger.json"],
        "ad": ["docs/phase_ad_coverage_inventory.json"],
    }

    for code in phase_codes:
        t_matches = sorted(
            str(p.relative_to(REPO_ROOT))
            for p in list((REPO_ROOT / "tests").glob(f"test_phase_{code}_*.py"))
            + list((REPO_ROOT / "tests").glob(f"test_phase_{code}[0-9]*.py"))
        )
        if code == "t":
            t_matches = sorted(
                set(
                    t_matches
                    + [
                        str(p.relative_to(REPO_ROOT))
                        for p in (REPO_ROOT / "tests").glob("test_pr33_audit*.py")
                    ]
                )
            )
        if code == "ab":
            t_matches = sorted(
                set(
                    t_matches
                    + [
                        str(p.relative_to(REPO_ROOT))
                        for p in (REPO_ROOT / "tests").glob("test_mod_add_*.py")
                    ]
                )
            )

        log_dirs = sorted(
            str(p.relative_to(REPO_ROOT))
            for p in (REPO_ROOT / "logs").glob("research_*")
            if p.is_dir()
            and (
                p.name.endswith(f"_{code}")
                or (code == "ad" and p.name.endswith("ad_q"))
                or (len(p.name) > len(code) and p.name.endswith(code) and p.name[-len(code) - 1].isdigit())
            )
        )
        handoffs = sorted(
            str(p.relative_to(REPO_ROOT))
            for p in list((REPO_ROOT / "docs" / "handoffs").glob(f"*-phase-{code}-*.md"))
            + (
                list((REPO_ROOT / "docs" / "handoffs").glob("*-phase-ad[0-9]*.md"))
                if code == "ad"
                else []
            )
        )
        if code == "ab":
            handoffs = sorted(
                set(
                    handoffs
                    + [
                        str(p.relative_to(REPO_ROOT))
                        for p in (REPO_ROOT / "docs" / "handoffs").glob("2026-12-22-*mod-add*.md")
                    ]
                )
            )

        ledgers = ledger_map.get(code, [])

        if code == "a":
            cov_status = "OMITTED_PRE_LETTERED_EARLY_LOGS_ONLY"
            gap_note = "Pre-lettered early December logs (logs/research_2026_12_02..06); no test_phase_a_*.py, no phase-A handoff, no per-claim ledger."
        elif code == "b":
            cov_status = "INCOMPLETE_LOGS_ONLY_NO_PHASE_TEST_OR_LEDGER"
            gap_note = "Has logs/research_2026_12_06b but no dedicated test_phase_b_*.py, no phase-B handoff, and no per-claim ledger."
        elif code in ("f", "g"):
            cov_status = "INCOMPLETE_TEST_PRESENT_UNLETTERED_LOGS_NO_CLAIM_LEDGER"
            gap_note = f"Has {len(t_matches)} phase pytest file(s) and unlettered date logs (2026_12_08/09), but no phase-{code.upper()} handoff or per-claim SHA-256 ledger."
        elif len(code) == 1 and "c" <= code <= "r":
            cov_status = "INCOMPLETE_SCRIPT_AND_TEST_PRESENT_NO_CLAIM_LEDGER"
            gap_note = f"Has {len(t_matches)} phase pytest file(s) and {len(log_dirs)} log dir(s), mapped to representative study_*.py scripts without per-claim SHA-256 audit ledger or dedicated phase-{code.upper()} handoff."
        elif code in ("s", "t"):
            cov_status = "LEDGER_AUDITED_WITH_PR33_MOD5_HOLD_NO_DEDICATED_HANDOFF"
            gap_note = "Claim-level SHA-256 ledger present (docs/phase_s_t_claim_ledger.json); no dedicated phase-S/T handoff file; PR #33 Mod-5 computational census remains on explicit governance hold."
        elif code in ("u", "v", "w", "x", "y", "z", "aa"):
            cov_status = "HANDOFF_AND_TEST_PRESENT_CORE_CLAIMS_RECONCILED_IN_AD"
            gap_note = "Dedicated handoff(s), pytest suite(s), and log receipts present; headline cross-phase claims SHA-256-reconciled in AB0/AC8-12/AD0-AD9, while auxiliary exploratory sub-studies remain at pytest level."
        else:
            cov_status = "FULL_PER_CLAIM_MACHINE_AUDITED"
            gap_note = "Full per-claim machine-readable registry, SHA-256 receipt binding, dedicated handoff, and pytest CI gates."

        timeline.append(
            {
                "phase": code.upper(),
                "coverage_tier": cov_status,
                "test_files_count": len(t_matches),
                "test_files": t_matches,
                "log_dirs": log_dirs,
                "handoff_files": handoffs,
                "claim_ledgers": ledgers,
                "remaining_gap": gap_note,
            }
        )
    return timeline


def _build_claims() -> list[dict[str, Any]]:
    """Construct the claim-level machine-readable inventory across all 9 required themes and 7 statuses."""
    raw_claims: list[dict[str, Any]] = [
        # =====================================================================
        # THEME 1: MATHEMATICAL WIDTHS (Lean 4 unconditional, SMT, superseded, blocked, open)
        # =====================================================================
        {
            "claim_id": "CLM_WIDTH_UNIVERSAL_MODADD_MIN3_ORDERED_RING",
            "theme": "mathematical_widths",
            "subtheme": "universal_relu_minimum_width",
            "phase": "AB",
            "requested_experiment": "Prove exact universal minimum 1-layer ReLU hidden width d_min(n) = 3 for modular addition (n >= 3, free class bias, no skips, strict argmax) independently of computational census.",
            "code_paths": [
                "scratch/leancheck/ModAddMinWidth.lean",
                "scratch/leancheck/AB12_Universal.lean",
                "scratch/leancheck/ModAddWidthBridge.lean",
            ],
            "test_paths": [
                "tests/test_mod_add_universal_width3_proof.py",
                "tests/test_mod_add_universal_width3_crossval.py",
                "scripts/verify_width_claim_registry.py",
            ],
            "replay_command": "lake --dir scratch/leancheck build ModAddWidthBridge && .venv/bin/python scripts/verify_width_claim_registry.py",
            "receipt_path": "docs/mod_add_width_claim_registry.json",
            "assumptions": "1-layer ReLU, absorbable hidden bias, free class output bias, no input-to-output skips, strict argmax margin > 0, n >= 3 over any LinearlyOrderedCommRing (including Z, Q, R).",
            "evidence_tier": "LEAN4_KERNEL_UNCONDITIONAL",
            "outcome": "Proved d_min(n) = 3 for all n >= 3 (and d_min(2) = 2) with bidirectional specification equivalence between Carbon and Astra formalizations (`0` sorryAx).",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Carbon + Astra Cross-Validated (scratch/leancheck)",
        },
        {
            "claim_id": "CLM_WIDTH_PRIORITY_TIEBREAK_VS_WEAK_MEMBERSHIP",
            "theme": "mathematical_widths",
            "subtheme": "tie_breaking_semantics",
            "phase": "AB",
            "requested_experiment": "Audit fixed-priority deterministic argmax tie-breaking vs weak maximizer membership `y in argmax S`.",
            "code_paths": [
                "scratch/leancheck/PriorityWidth.lean",
                "scratch/leancheck/ModAddSharpness.lean",
            ],
            "test_paths": [
                "tests/test_mod_add_sharpness_and_precision.py",
                "scripts/verify_width_claim_registry.py",
            ],
            "replay_command": "lake --dir scratch/leancheck build PriorityWidth ModAddSharpness && .venv/bin/pytest tests/test_mod_add_sharpness_and_precision.py",
            "receipt_path": "logs/research_2026_12_22ab/mod_add_universal_width3_crossval0.json",
            "assumptions": "1-layer ReLU no-skip modular addition, n >= 3: deterministic fixed class priority vs weak maximizer set membership.",
            "evidence_tier": "LEAN4_KERNEL_UNCONDITIONAL",
            "outcome": "Deterministic fixed class priority requires width 3 (over R and Z), whereas weak maximizer membership collapses trivially to width 0 via constant scores.",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Carbon + Astra Cross-Validated (scratch/leancheck)",
        },
        {
            "claim_id": "CLM_PRE_AC1_SKIP_MOD3_WIDTH2_DRAFT",
            "theme": "mathematical_widths",
            "subtheme": "direct_skip_relu_width",
            "phase": "AB",
            "requested_experiment": "Early draft claim that direct additive input-to-logit skips require minimum ReLU hidden width 2 for all n >= 3.",
            "code_paths": ["scratch/leancheck/SkipOne.lean"],
            "test_paths": ["tests/test_phase_ac1_to_ac5.py"],
            "replay_command": "lake --dir scratch/leancheck build SkipOne && .venv/bin/pytest tests/test_phase_ac1_to_ac5.py",
            "receipt_path": "logs/research_2026_12_22ac/phase_ac1_to_ac5_width_and_biasfree0.json",
            "assumptions": "1-layer ReLU with unrestricted additive input-to-class skip tables A[a,c] + B[b,c] at n = 3.",
            "evidence_tier": "LEAN4_KERNEL_REFUTATION",
            "outcome": "REFUTED at n = 3: explicit integer width-1 witness solves Mod-3 with strict margin (`SkipOne.minimum = 1`).",
            "classification": "superseded",
            "historical_replacement": "CLM_AC1_SKIP_EXACT_MOD2_MOD3_DIV4",
            "owner": "Carbon + Astra Cross-Validated (scratch/leancheck)",
        },
        {
            "claim_id": "CLM_AC1_SKIP_EXACT_MOD2_MOD3_DIV4",
            "theme": "mathematical_widths",
            "subtheme": "direct_skip_relu_width",
            "phase": "AC",
            "requested_experiment": "Determine exact Lean 4 minimum ReLU width with direct additive input-to-score skips at n = 2, n = 3, and 4 | n.",
            "code_paths": [
                "scratch/leancheck/SkipOne.lean",
                "scratch/leancheck/SkipFour.lean",
                "scratch/leancheck/ModAddSharpness.lean",
            ],
            "test_paths": [
                "tests/test_phase_ac1_to_ac5.py",
                "scripts/verify_width_claim_registry.py",
            ],
            "replay_command": "lake --dir scratch/leancheck build SkipOne SkipFour ModAddSharpness && .venv/bin/pytest tests/test_phase_ac1_to_ac5.py",
            "receipt_path": "logs/research_2026_12_22ac/phase_ac1_to_ac5_width_and_biasfree0.json",
            "assumptions": "1-layer ReLU + additive skips A[a,c] + B[b,c] + free class bias, strict argmax.",
            "evidence_tier": "LEAN4_KERNEL_UNCONDITIONAL",
            "outcome": "Exact minimum width is 1 at n = 2 and n = 3, and 2 whenever 4 | n (with universal upper bound 2 for all n >= 2).",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Carbon + Astra Cross-Validated (scratch/leancheck)",
        },
        {
            "claim_id": "CLM_AC1_SKIP_MOD5_MOD6_SMT",
            "theme": "mathematical_widths",
            "subtheme": "direct_skip_computer_assisted",
            "phase": "AC",
            "requested_experiment": "Test whether width-1 direct-skip ReLU exists at n = 5, 6, 10 via exact QF_LRA solver transcripts.",
            "code_paths": [
                "llmopt/weightspace/phase_ac1_to_ac5_width_and_biasfree.py",
                "scratch/leancheck/PhaseAC5RelatedTasks.lean",
            ],
            "test_paths": [
                "tests/test_phase_ac1_to_ac5.py",
                "tests/test_phase_ad4_to_ad9.py",
            ],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ac1_to_ac5_width_and_biasfree",
            "receipt_path": "logs/research_2026_12_22ac/phase_ac1_to_ac5_width_and_biasfree0.json",
            "assumptions": "Computer-assisted exact rational simplex (Z3 + Yices QF_LRA UNSAT across canonical & zero-symmetry encodings); conditional divisor lift in Lean (`skip_multiple_minimum_if_no_one`), NOT an unconditional Lean kernel exclusion.",
            "evidence_tier": "COMPUTER_ASSISTED_SMT_AND_LEAN4_CONDITIONAL",
            "outcome": "Width 1 is QF_LRA UNSAT at n = 5 (12/12 + order-free) and n = 6 (60/60), implying computer-assisted minimum 2 at n = 5, 6, 10.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_OPEN_SKIP_MOD7_MOD9_INTERVAL_1_2",
            "theme": "mathematical_widths",
            "subtheme": "open_width_intervals",
            "phase": "AD",
            "requested_experiment": "Settle exact minimum width of 1-layer ReLU with direct additive skips at odd non-multiples of 5 such as n = 7 and n = 9.",
            "code_paths": [
                "llmopt/weightspace/phase_ac1_to_ac5_width_and_biasfree.py",
                "llmopt/weightspace/phase_ad7_verifier_boundary_and_axiom.py",
            ],
            "test_paths": ["tests/test_phase_ad4_to_ad9.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad7_verifier_boundary_and_axiom",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad7_verifier_boundary_and_axiom0.json",
            "assumptions": "1-layer ReLU + direct additive skips at n in {7, 9} (no 4|n or 5|n divisor obstruction).",
            "evidence_tier": "OPEN_INTERVAL_1_TO_2",
            "outcome": "STILL OPEN in [1, 2]: non-trivial lower bound >= 1 proved in Lean, universal upper bound <= 2 proved in Lean, width-1 exclusion at n in {7, 9} remains open.",
            "classification": "still_open",
            "historical_replacement": None,
            "owner": "Carbon (docs/mod_add_width_claim_registry.json)",
        },
        {
            "claim_id": "CLM_AC2_BIASFREE_SHARED_MOD4_LEAN_AND_MOD3_MIN3",
            "theme": "mathematical_widths",
            "subtheme": "bias_free_relu_width",
            "phase": "AC",
            "requested_experiment": "Formalize zero-output-bias 1-layer ReLU modular-addition minimum width at n = 3 and shared-embedding 4 | n.",
            "code_paths": [
                "scratch/leancheck/BiasFree.lean",
                "scratch/leancheck/SharedFour.lean",
            ],
            "test_paths": [
                "tests/test_phase_ac1_to_ac5.py",
                "scripts/verify_width_claim_registry.py",
            ],
            "replay_command": "lake --dir scratch/leancheck build BiasFree SharedFour && .venv/bin/pytest tests/test_phase_ac1_to_ac5.py",
            "receipt_path": "logs/research_2026_12_22ac/phase_ac1_to_ac5_width_and_biasfree0.json",
            "assumptions": "1-layer ReLU, beta_c = 0 (zero output class bias), no skips, strict argmax.",
            "evidence_tier": "LEAN4_KERNEL_UNCONDITIONAL",
            "outcome": "Universal upper bound is 4 for all n >= 2; exact minimum at n = 3 is 3 (gap 4); shared-embedding minimum for all 4 | n is 4 (`SharedFour.shared_mod_four`).",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Carbon + Astra Cross-Validated (scratch/leancheck)",
        },
        {
            "claim_id": "CLM_AC3_BIASFREE_INDEP_MOD4_SMT",
            "theme": "mathematical_widths",
            "subtheme": "bias_free_computer_assisted",
            "phase": "AC",
            "requested_experiment": "Check independent-embedding zero-output-bias width 3 at n = 4 (and 4 | n) via exact QF_LRA solver audit.",
            "code_paths": [
                "llmopt/weightspace/phase_ac1_to_ac5_width_and_biasfree.py",
                "scratch/leancheck/BiasFree.lean",
            ],
            "test_paths": ["tests/test_phase_ac1_to_ac5.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ac1_to_ac5_width_and_biasfree",
            "receipt_path": "logs/research_2026_12_22ac/phase_ac1_to_ac5_width_and_biasfree0.json",
            "assumptions": "Independent embeddings U != V, beta_c = 0, 51 canonical QF_LRA cases UNSAT in Z3 and Yices + conditional Lean divisor lift `BiasFree.independent_if_mod_four`.",
            "evidence_tier": "COMPUTER_ASSISTED_SMT_AND_LEAN4_CONDITIONAL",
            "outcome": "Computer-assisted minimum width 4 for independent embeddings when 4 | n; strictly separated from unconditional kernel theorems.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_OPEN_BIASFREE_NON4DIV_INTERVAL_3_4",
            "theme": "mathematical_widths",
            "subtheme": "open_width_intervals",
            "phase": "AD",
            "requested_experiment": "Determine whether zero-output-bias 1-layer ReLU width is 3 or 4 for n >= 5 with 4 not dividing n (n in {5, 6, 7, 9, 15}).",
            "code_paths": [
                "llmopt/weightspace/phase_ac1_to_ac5_width_and_biasfree.py",
                "llmopt/weightspace/phase_ad7_verifier_boundary_and_axiom.py",
            ],
            "test_paths": ["tests/test_phase_ad4_to_ad9.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad7_verifier_boundary_and_axiom",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad7_verifier_boundary_and_axiom0.json",
            "assumptions": "1-layer ReLU, beta_c = 0, no skips, n in {5, 6, 7, 9, 15}.",
            "evidence_tier": "OPEN_INTERVAL_3_TO_4",
            "outcome": "STILL OPEN in [3, 4]: universal lower bound >= 3 and upper bound <= 4 proved in Lean; numerical search finds no width-3 witness at n = 5, 6, 7, 9, 15, exact exclusion open.",
            "classification": "still_open",
            "historical_replacement": None,
            "owner": "Carbon (docs/mod_add_width_claim_registry.json)",
        },
        {
            "claim_id": "CLM_AC4_AC5_DEPTH2_GROUPS_AND_NONGROUP_LATIN5",
            "theme": "mathematical_widths",
            "subtheme": "two_layer_and_nonabelian_groups",
            "phase": "AC",
            "requested_experiment": "Determine exact 2-layer ReLU width profiles `(d1, d2)` and 1-layer widths for modular subtraction, non-abelian S_3, Z_2 x Z_2, and non-group Latin square L_5.",
            "code_paths": [
                "scratch/leancheck/PhaseAC5RelatedTasks.lean",
                "llmopt/weightspace/phase_ac1_to_ac5_width_and_biasfree.py",
            ],
            "test_paths": ["tests/test_phase_ac1_to_ac5.py"],
            "replay_command": "lake --dir scratch/leancheck build PhaseAC5RelatedTasks && .venv/bin/pytest tests/test_phase_ac1_to_ac5.py",
            "receipt_path": "logs/research_2026_12_22ac/phase_ac1_to_ac5_width_and_biasfree0.json",
            "assumptions": "No-skip 2-layer ReLU `(d1, d2)` for n >= 3; 1-layer ReLU for S_3, Z_2^2, and 5x5 intercalate Latin square L_5.",
            "evidence_tier": "LEAN4_KERNEL_UNCONDITIONAL",
            "outcome": "2-layer `(2,1)` and `(1,2)` are impossible for all n >= 3 (`min(d1+d2) = 4` via `(2,2)` or `(3,1)`); S_3 has exact minimum width 3; non-group L_5 admits an exact integer width-3 witness (gap 1360).",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (scratch/leancheck)",
        },
        {
            "claim_id": "CLM_OPEN_THREE_OPERAND_AND_LATIN5_LOWER",
            "theme": "mathematical_widths",
            "subtheme": "open_width_intervals",
            "phase": "AC",
            "requested_experiment": "Close exact lower bounds for 3-operand `(a+b+c) mod n` (n >= 4) and non-group 5x5 Latin square `L_5`.",
            "code_paths": ["llmopt/weightspace/phase_ac1_to_ac5_width_and_biasfree.py"],
            "test_paths": ["tests/test_phase_ac1_to_ac5.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ac1_to_ac5_width_and_biasfree",
            "receipt_path": "logs/research_2026_12_22ac/phase_ac1_to_ac5_width_and_biasfree0.json",
            "assumptions": "1-layer ReLU no-skip strict argmax on 3-operand modular addition (n >= 4) and non-group L_5.",
            "evidence_tier": "OPEN_BOUNDED_INTERVALS",
            "outcome": "STILL OPEN: 3-operand modular addition sits in [3, 5] for n >= 4 (exact 4 at n = 3); non-group L_5 sits in [2, 3] (exact integer upper witness 3 proved in Lean).",
            "classification": "still_open",
            "historical_replacement": None,
            "owner": "Carbon (docs/mod_add_width_claim_registry.json)",
        },
        {
            "claim_id": "CLM_GOV_PR33_MOD5_CENSUS_HOLD",
            "theme": "mathematical_widths",
            "subtheme": "governance_hold",
            "phase": "T",
            "requested_experiment": "Historical 10,146,710-orbit Mod-5 computational census & Stage-1..4 replay on PR #33 (`3678f11e`).",
            "code_paths": [
                "llmopt/weightspace/mod5_exhaustive_10m_orbit_stream_and_lean_s.py",
                "llmopt/weightspace/phase_t_mod5_deep_114_and_20shard_replay.py",
            ],
            "test_paths": [
                "tests/test_pr33_audit_regressions.py",
                "tests/test_pr33_audit_round2_regressions.py",
            ],
            "replay_command": ".venv/bin/pytest tests/test_pr33_audit_regressions.py tests/test_pr33_audit_round2_regressions.py",
            "receipt_path": "docs/phase_s_t_claim_ledger.json",
            "assumptions": "PR #33 kept OPEN, unmerged, auto-merge disabled, and Mod-5 computational census promotion held pending independent external source review.",
            "evidence_tier": "COMPUTATIONAL_CENSUS_ON_REVIEW_HOLD",
            "outcome": "BLOCKED / ON GOVERNANCE HOLD by explicit user directive; universal width-3 theorem is proved analytically in Lean 4 on a separate census-free track.",
            "classification": "blocked",
            "historical_replacement": None,
            "owner": "Governance Hold (PR #33 / External Audit)",
        },

        # =====================================================================
        # THEME 2: ARITHMETIC (Hidden-interaction centering, suffix-sum compiler, compression, boundary)
        # =====================================================================
        {
            "claim_id": "CLM_AC6_MOD31_50PCT_PROSE_LABEL",
            "theme": "arithmetic",
            "subtheme": "hidden_interaction_centering",
            "phase": "AC",
            "requested_experiment": "AC6 prose description of Mod-31 (`seed = 738`) orbital training split as '50% train splits'.",
            "code_paths": ["llmopt/weightspace/phase_ac6_ac7_training_margins_and_arithmetic.py"],
            "test_paths": ["tests/test_phase_ad0_to_ad3.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad0_evidence_repairs",
            "receipt_path": "logs/research_2026_12_22ac/phase_ac6_ac7_training_margins_and_arithmetic0.json",
            "assumptions": "`int(round(0.75 * 16)) = 12` training orbits per residue at n = 31 produces 372/496 unordered (75.0%) and 720/961 ordered (74.922%), NOT 50%.",
            "evidence_tier": "SUPERSEDED_SPLIT_LABEL",
            "outcome": "SUPERSEDED in AD0: 92.011% (`334/363` raw -> `363/363` centered) preserved at its actual 372/496 (75%) split alongside a new explicit 8-of-16 (`248/496 = 50.0%`) arm.",
            "classification": "superseded",
            "historical_replacement": "CLM_AD0_AD1_BLIND_DEMEANING_AND_SPLIT_REPAIR",
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD0_AD1_BLIND_DEMEANING_AND_SPLIT_REPAIR",
            "theme": "arithmetic",
            "subtheme": "hidden_interaction_centering",
            "phase": "AD",
            "requested_experiment": "Implement pre-inspection row/column/grand double centering (`AD-CENTER`), lock code SHA-256, replay 26 packet `.npz` archives (78 models) against `diagnosis/totals.csv` in float64 & exact dyadic int, and run explicit 50% (`248/496`) Mod-31 arm.",
            "code_paths": [
                "llmopt/weightspace/phase_ad0_evidence_repairs.py",
                "llmopt/weightspace/phase_ad1_independent_demeaning.py",
            ],
            "test_paths": ["tests/test_phase_ad0_to_ad3.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad0_evidence_repairs",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad1_independent_replay_summary0.json",
            "assumptions": "All 26 packet archives treated as EXPOSED_PACKET_DATA (no retrospective blinding claim); inference centering uses zero task labels and zero split masks.",
            "evidence_tier": "EXACT_DYADIC_AND_INDEPENDENT_REPLAY",
            "outcome": "0 mismatches across all 78 models vs `diagnosis/totals.csv` in float64 & exact n^2-scaled integer arithmetic; explicit 50% Mod-31 test accuracy jumps from 14.97% (`53/354`) raw to 97.74% (`346/354`) centered.",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD2_PREDECLARED_INTERACTION_STUDY",
            "theme": "arithmetic",
            "subtheme": "hidden_interaction_centering",
            "phase": "AD",
            "requested_experiment": "Frozen predeclared interaction study across new prime (19, 29, 31) and composite (20, 24, 35) moduli, tied/untied embeddings, label permutations, 25..95% fractions, post-hoc readout arms, and random Latin/non-Latin/additive/shuffled controls analyzed by paired split.",
            "code_paths": ["llmopt/weightspace/phase_ad2_interaction_study.py"],
            "test_paths": ["tests/test_phase_ad0_to_ad3.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad2_interaction_study",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad2_interaction_study0.json",
            "assumptions": "Frozen protocol SHA-256 `3c02e3df...`; paired analysis by split (`15` splits = 5 new moduli x 3 split seeds); post-hoc centering arms act on frozen `raw` scores (`training_time_centered` bias mismatch is superseded separately by `CLM_AD_FOLLOWUP1_CLEAN_OMIT_B_AND_MOD31_LOCUS`).",
            "evidence_tier": "EMPIRICAL_PREDECLARED_PAIRED_SPLITS",
            "outcome": "Post-hoc full double centering beats raw on 15/15 splits (+36.78% +- 6.88%, sign p = 6.104e-5) and scrambled corrections on 15/15 (+50.85%), collapses additive-only scores to 0, and stays near chance (~1/n) on random Latin & shuffled controls.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD2_TRAINING_CENTERED_BIAS_MISMATCH_SUPERSEDED",
            "theme": "arithmetic",
            "subtheme": "hidden_interaction_centering",
            "phase": "AD",
            "requested_experiment": "Historical AD2 `training_time_centered` arm that centered hidden activations `D(H)`, added trainable class bias `B`, and dropped `B` at evaluation via `D(HW^T + B) = D(H)W^T` while sharing raw's dev-selected `wd`.",
            "code_paths": ["llmopt/weightspace/phase_ad2_interaction_study.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad21_ad23.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad_followup1_bias_and_locus_repairs",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad2_interaction_study0.json",
            "assumptions": "Historical receipt preserved unchanged; `gB = G_tr.sum(axis=0)` is nonzero on partial masks so training with `B` changes softmax probabilities relative to `D(H)W^T`.",
            "evidence_tier": "SUPERSEDED_TRAIN_EVAL_BIAS_MISMATCH",
            "outcome": "SUPERSEDED by `CLM_AD_FOLLOWUP1_CLEAN_OMIT_B_AND_MOD31_LOCUS` separating `train_with_B_drop_at_eval` (`87.30%/97.69%`), `train_and_keep_B` (`84.12%/97.69%`), and clean `omit_B_throughout` (`92.08%/98.61%`) plus independent dev `wd` tuning.",
            "classification": "superseded",
            "historical_replacement": "CLM_AD_FOLLOWUP1_CLEAN_OMIT_B_AND_MOD31_LOCUS",
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD3_SUFFIX_SUM_COMPILER_AND_LEAN_EQUIVALENCE",
            "theme": "arithmetic",
            "subtheme": "certified_centered_readout_compiler",
            "phase": "AD",
            "requested_experiment": "Prove additive cancellation, zero row/col means, cyclic margin invariance, and hidden-mean/class-table/score centering equivalence in Lean 4; price O(d n log n) suffix-sum compilation, Q*, quantization, ties, and outward ULP precision guards.",
            "code_paths": [
                "scratch/leancheck/PhaseAD3CenteringProofs.lean",
                "llmopt/weightspace/phase_ad3_suffix_sum_compiler.py",
                "llmopt/weightspace/phase_ad3_compile_and_certify.py",
            ],
            "test_paths": ["tests/test_phase_ad0_to_ad3.py"],
            "replay_command": "lake --dir scratch/leancheck build PhaseAD3CenteringProofs && .venv/bin/python -m llmopt.weightspace.phase_ad3_compile_and_certify",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad3_compile_and_certify0.json",
            "assumptions": "1-layer ReLU `max(0, u_a + v_b)` without hidden-to-output bypass modification (training-time centered readout is tracked separately as an architecture change).",
            "evidence_tier": "LEAN4_KERNEL_UNCONDITIONAL_AND_DYADIC_CERTIFIED",
            "outcome": "`PhaseAD3CenteringProofs.lean` verified (`0` sorryAx); 200/200 square+rectangular ties match (<1.8e-14); outward ULP guard catches 150/169 catastrophic-cancellation errors with 0 false certifications; Q* = 2..3 at n=31 and Q* = 1 at n >= 128.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (scratch/leancheck + llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD4_WIDE_TO_THREE_COMPRESSION_FACTORIAL",
            "theme": "arithmetic",
            "subtheme": "optimizer_and_compression",
            "phase": "AD",
            "requested_experiment": "Replay `AC6-PILOT`, `AC61-DELETION` (16 Mod-11 parents, 64 deletion obstructions, adaptive 16/16 vs fixed 11/16 vs fresh 4/10), and run 2x2 factorial (1 vs all 4 deletions x 800 vs 3,000 updates) with common L-BFGS refinement and exact strict saved winners.",
            "code_paths": ["llmopt/weightspace/phase_ad4_ad5_compression_and_optimizer_mechanism.py"],
            "test_paths": ["tests/test_phase_ad4_to_ad9.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad4_ad5_compression_and_optimizer_mechanism",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad4_ad5_compression_and_optimizer_mechanism0.json",
            "assumptions": "Every candidate, update step, and refinement step charged; strict argmax winners verified in exact dyadic integer arithmetic.",
            "evidence_tier": "EXACT_DYADIC_AND_INDEPENDENT_REPLAY",
            "outcome": "Reproduced 16/16 adaptive, 11/16 fixed, 4/10 fresh, and 64/64 deletion obstructions (37 duplicate + 27 convex hull); factorial crossing certified 21 exact dyadic strict width-3 Mod-11 winners while 24 matched cold width-3 starts scored 0/24.",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD4_AC62_PRIMARY_TRANSFER_0_OF_30",
            "theme": "arithmetic",
            "subtheme": "optimizer_and_compression",
            "phase": "AD",
            "requested_experiment": "Test primary transfer of evolved symbolic update rule `d_t = min(sgn(g_{t-1}), sgn(m_t) sgn(g_t))` (`AC62-OPT`) to Mod-13..23 full tables (30 runs), cold width-3 starts (80 runs), and 5 unrelated tabular classification tasks.",
            "code_paths": ["llmopt/weightspace/phase_ad4_ad5_compression_and_optimizer_mechanism.py"],
            "test_paths": ["tests/test_phase_ad4_to_ad9.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad4_ad5_compression_and_optimizer_mechanism",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad4_ad5_compression_and_optimizer_mechanism0.json",
            "assumptions": "Unmodified evolved rule applied to all parameters (`embedding + head + bias`).",
            "evidence_tier": "EMPIRICAL_NEGATIVE_CONFIRMED",
            "outcome": "FAILED / NEGATIVE TRANSFER: 0/30 primary transfer on Mod-13..23, 0/80 cold width-3 starts, 0% raw Mod-31 unseen accuracy, and severe logit-inflation losses across 5/5 unrelated tabular tasks (Digits CE 85.68 vs 0.024 Adam).",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD5_READOUT_ONLY_MOD31_HYPOTHESIS_SUPERSEDED",
            "theme": "arithmetic",
            "subtheme": "optimizer_mechanism",
            "phase": "AD",
            "requested_experiment": "Initial AD5 prose attributing Mod-31 `0/2,889` raw evolved failure solely to readout head/bias marginals, citing synthetic `71.61%` Gaussian positive steps and unique-absent support everywhere.",
            "code_paths": ["llmopt/weightspace/phase_ad4_ad5_compression_and_optimizer_mechanism.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad21_ad23.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad_followup1_bias_and_locus_repairs",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad4_ad5_compression_and_optimizer_mechanism0.json",
            "assumptions": "Single Mod-23 split already showed `locus_embedding_only` at `0%` raw (`head_only` `28.57%`, `bias_only` `30.95%`), neural positive steps were `62.83%`/`62.21%`, and true target is the unique absent class in `624/2,889` (`21.60%`) Mod-31 records.",
            "evidence_tier": "SUPERSEDED_MECHANISM_ATTRIBUTION",
            "outcome": "SUPERSEDED by full 6-arm, 8-group (`24` models/arm, `2,889` test cells) original Mod-31 locus control in `CLM_AD_FOLLOWUP1_CLEAN_OMIT_B_AND_MOD31_LOCUS`.",
            "classification": "superseded",
            "historical_replacement": "CLM_AD_FOLLOWUP1_CLEAN_OMIT_B_AND_MOD31_LOCUS",
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD5_LOCUS_MECHANISM_AND_ENDANGERED_GATE_RESCUE",
            "theme": "arithmetic",
            "subtheme": "optimizer_mechanism",
            "phase": "AD",
            "requested_experiment": "Freeze generalizing endangered-gate rescue rule + sensing regime switcher prior to transfer and preserve negative transfer of raw `AC62-OPT` rule across 5 unrelated tabular tasks.",
            "code_paths": ["llmopt/weightspace/phase_ad4_ad5_compression_and_optimizer_mechanism.py"],
            "test_paths": ["tests/test_phase_ad4_to_ad9.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad4_ad5_compression_and_optimizer_mechanism",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad4_ad5_compression_and_optimizer_mechanism0.json",
            "assumptions": "Search, sensing, and failed proposals explicitly charged prior to freeze.",
            "evidence_tier": "EMPIRICAL_MECHANISM_AND_FROZEN_TRANSFER",
            "outcome": "Restricting rescue to endangered hidden units (`active_frac < 0.05..0.20`) eliminates the 5/5 tabular loss explosion of raw `AC62-OPT` while retaining narrow-width rescue.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP1_CLEAN_OMIT_B_AND_MOD31_LOCUS",
            "theme": "arithmetic",
            "subtheme": "ad23_audit_closure",
            "phase": "AD",
            "requested_experiment": "Separate `train_with_B_drop_at_eval`, `train_and_keep_B`, and clean `omit_B_throughout` (`B == 0`) at 40% & 70% with independent `dev` tuning, and run all 6 parameter-locus controls across all 8 original Mod-31 groups (`7` unique masks, `24` models / `2,889` test cells per arm).",
            "code_paths": ["llmopt/weightspace/phase_ad_followup1_bias_and_locus_repairs.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad21_ad23.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad_followup1_bias_and_locus_repairs",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad_followup1_bias_and_locus_repairs0.json",
            "assumptions": "Historical AD2 and AD4/AD5 receipts preserved bit-identical; `D(HW^T+B)=D(H)W^T` verified; single-cell non-cyclic spike `36/49` shown to survive centering.",
            "evidence_tier": "INDEPENDENT_REPLAY_AND_CAUSAL_LOCUS_AUDIT",
            "outcome": "Reproduced `87.30% / 84.12% / 92.08%` (`n=24`, 4 changed) and `97.69% / 97.69% / 98.61%` (`n=31`, 2 changed) across the 3 bias arms and `100.0%` (`15/15` splits) under independent `dev`-tuned `omit_B_throughout` at 70%; confirmed `624/2,889` (`21.60%`) unique-absent Mod-31 test cells and `61.55%` neural positive steps; initial `locus_embedding_only` (`19.37%` raw train fit) qualified by matched-`100%`-train-fit controls and conditional retention intersection in `CLM_AD_FOLLOWUP3_AUDIT_REPAIRS_AND_MATCHED_FIT`.",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP2_SELECTOR_DEDUCTION_AND_BLIND_TRANSFER",
            "theme": "arithmetic",
            "subtheme": "score_only_selector_and_deductive_forcing",
            "phase": "AD",
            "requested_experiment": "Reproduce exposed AD2.1–AD2.3 score-only representation selector, WHT-32 zero-mode projection, 200 adaptive associative completions, and 100/100 size-24 competing `2^33` symmetric Latin tables; freeze and evaluate fresh 36-model blind selector transfer and 6-family blind deduction/acquisition transfer.",
            "code_paths": ["llmopt/weightspace/phase_ad_followup2_exposed_repro_and_blind_transfer.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad21_ad23.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad_followup2_exposed_repro_and_blind_transfer",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad_followup2_exposed_repro_and_blind_transfer0.json",
            "assumptions": "AD2.1–AD2.3 packet treated strictly as `EXPOSED_RESEARCH_PACKET`; fresh transfer protocol SHA-256 `af24244d...` frozen prior to scoring; `0` unverified conditional deductions used as training labels; Track B hash-seed/heuristic/witness/conditional-state items superseded by `CLM_AD_FOLLOWUP3_AUDIT_REPAIRS_AND_MATCHED_FIT`.",
            "evidence_tier": "INDEPENDENT_REPLAY_AND_FROZEN_BLIND_TRANSFER",
            "outcome": "Reproduced 4/4 selector traces (`distance` proxy failure `96 -> 84/108`), `80`-model AD2.2 archive (`63.72% -> 82.21%` auto vs `83.97%` confidence), `200/200` adaptive skip completions, `100/100` size-24 competing Latin completions, and all 36 fresh Track A transfer models (`raw` `75.40%`, `full` `79.22%`, `scalar_shrinkage` `92.06%`, `within_axis_random_deletion` `91.72%`, `normalized_confidence` `89.43%` `28W/8T/0L`); Track B superseded in `CLM_AD_FOLLOWUP3_AUDIT_REPAIRS_AND_MATCHED_FIT`.",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP3_AUDIT_REPAIRS_AND_MATCHED_FIT",
            "theme": "arithmetic",
            "subtheme": "ad25_source_audit_closure",
            "phase": "AD",
            "requested_experiment": "Repair `hash(fid)` `PYTHONHASHSEED` instability, separate `degree_tension_heuristic` from true `actual_completion_disagreement`, separate zero-truth solver-generated two-witness completions from ground-truth witnesses, enforce `CONDITIONAL_ON_UNVERIFIED_PROMISE` (`0` verified completions on guessed promises) & closure vs probe contradiction split (`24..48/400 = 6..12%` 6-switch accounting), add standalone transcript-only verifier + adversarial spot-check evasion fixture, and run matched-`100%`-training-fit Mod-31 controls with conditional retention intersection.",
            "code_paths": ["llmopt/weightspace/phase_ad_followup3_audit_repairs_and_matched_fit.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad24_ad25.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad_followup3_audit_repairs_and_matched_fit",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad_followup3_audit_repairs_and_matched_fit0.json",
            "assumptions": "All historical AD and Follow-Up 1/2 receipts preserved untouched; cross-subprocess `PYTHONHASHSEED` invariance verified; solver-only witness finder receives `(n, observations)` only.",
            "evidence_tier": "CROSS_PROCESS_DETERMINISTIC_AND_TRANSCRIPT_VERIFIED",
            "outcome": "Cross-process `PYTHONHASHSEED` invariance verified across `901` standalone-verified transcripts (incl. adversarial 8-cell switched size-20 table passing 3/3 spot-checks kept strictly `CONDITIONAL_ON_UNVERIFIED_PROMISE`); true `actual_completion_disagreement` beat `degree_tension_heuristic` on `Relabeled_Z20` (`30/30` vs `24/30`) and `HiddenSwitched_Latin20` (`30/30` vs `25/30`), while zero-truth solver-generated two-witness completions (`2..7/30` at `n=28`, `24..27/30` on `IndependentIsotopy_Z20` under `node_cap=6000`, remainder `HONEST_UNKNOWN`) were strictly separated from external ground-truth switch witnesses (`30/30`); matched-`100.0%`-train-fit Mod-31 controls (`frozen_UV_evolved + Adam head` `0/2,889` raw, `joint_UVW_evolved + Adam B` `0/2,889` raw, `pure_UV_evolved_lr005 + Adam WB` `4/2,889 = 0.14%` raw at `~92%` ReLU saturation) vs `frozen_UV_adam + evolved head` (`2,456/2,889 = 85.01%` raw, `99.93%` centered) and `joint_UV_evolved_lr002 + Adam WB` (`2,477/2,889 = 85.74%` raw, `99.97%` centered at `54%` ReLU active) isolated the mechanism cleanly alongside `47.14%` (`1,580/3,352`) conditional train retention.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP4_AD24L_AD25Q_AND_FRESH_TRIALS",
            "theme": "arithmetic",
            "subtheme": "law_induction_and_refutation_acquisition",
            "phase": "AD",
            "requested_experiment": "Independently replay `AD2.4-L` sparse law discovery (`1,428` trees, `36,478` pairs, `1,728` candidates -> `11/0/2` survivors, `30` replications, `100` proof chains, `786/4,855` fixed-point diagnostic) and `AD2.5-Q` (`13,300` primary/control trials + `1,900` whole-equation controls) with standalone transcript verification and pre-frozen fresh generator distributions (`8563177e...`).",
            "code_paths": ["llmopt/weightspace/phase_ad_followup4_ad24l_ad25q_replay_and_fresh_trials.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad24_ad25.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad_followup4_ad24l_ad25q_replay_and_fresh_trials",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad_followup4_ad24l_ad25q_replay_and_fresh_trials0.json",
            "assumptions": "`AD2.4-L` and `AD2.5-Q` treated as `EXPOSED_RESEARCH_PACKET`; fresh generator protocol frozen by SHA-256 prior to evaluation; standalone transcript verifier imports zero solver/generator code.",
            "evidence_tier": "INDEPENDENT_REPLAY_AND_FROZEN_FRESH_GENERATORS",
            "outcome": "Reproduced `AD2.4-L` (`11` survivors, `25/30` literal associativity replications, `100/100` proof chains, `1,200/7,800` & `786/4,855 = 16.19%` identity shortcut) and all `15,200` `AD2.5-Q` episodes byte-identically (`290/600` learned, `107/600` random, `219/600` tension, `252/600` most_votes, `309/600` no_output, `310/600` whole equations); across `6,720` fresh-distribution episodes (`7` distributions incl. sizes `22/26/30`, `Z_2xZ_2xZ_6`, `3x3` order-3 coset trades, and odd-prime affine quasigroup `2(a+b) mod 19`), `learned_ad25q` beat `random_cells` `294/600` (`97.4%` witness|touch) vs `91/600` (`25.8%`) with `0/120` clean false alarms and faster early-stop ordering than full-budget shuffled queries.",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD25Q_LEARNED_VS_RANDOM_WHOLE_EQUATIONS_NEGATIVE",
            "theme": "arithmetic",
            "subtheme": "refutation_acquisition_negative_control",
            "phase": "AD",
            "requested_experiment": "Test whether `AD2.5-Q`'s learned 14-feature single-cell scoring rule (`4l + g - 4p + v + 5[h>0] - [f>0] + 5[v>0] + [v>1]`) outperforms sampling random whole equations (`((a*b)*c) == ((a*c)*b)`) with observation reuse.",
            "code_paths": ["llmopt/weightspace/phase_ad_followup4_ad24l_ad25q_replay_and_fresh_trials.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad24_ad25.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad24_ad25.py",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad_followup4_ad24l_ad25q_replay_and_fresh_trials0.json",
            "assumptions": "Equal `floor(15% unordered)` query budget; direct observed witnesses only.",
            "evidence_tier": "EMPIRICAL_NEGATIVE_CONFIRMED",
            "outcome": "FAILED / HONEST NEGATIVE PRESERVED: Learned 14-feature single-cell rule scores `290/600` (`298` touches) vs `310/600` (`337` touches) for random whole equations (`-3.33 pp`, `[-8.67, +2.17]`, and `309/600` dropping output features), and `294/600` vs `303/600` on fresh switched distributions — motivating `AD2.6-Q` whole-experiment learning.",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Astra AD2.5-Q + Carbon Independent Replay",
        },
        {
            "claim_id": "CLM_BANKED_AD24_TO_AD28_NEXT_PHASE_PROGRAM",
            "theme": "arithmetic",
            "subtheme": "banked_next_phase_investigations",
            "phase": "AD",
            "requested_experiment": "Banked AD2.4–AD2.8 next-phase investigations (Carbon weightspace/isotopy track): (AD2.4) formal projector/idempotence verification & consensus fallback, (AD2.5) general isotopy `(pi_1, pi_2, sigma)` Reidemeister/Thomsen quadrangle deduction, (AD2.6) safe 15%-budget verified-deduction + neural hub acquisition loop, (AD2.7) rectangular & pretrained Transformer logit marginal de-biasing, and (AD2.8) WHT zero-mode compiled Metal kernels.",
            "code_paths": ["docs/proposals/2026-12-22-ad24-to-ad28-next-phase-research-bank.md"],
            "test_paths": ["tests/test_phase_ad_followup_ad21_ad23.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad21_ad23.py",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad_followup2_frozen_transfer_protocol0.json",
            "assumptions": "Banked unarmed as a separate track (`BANKED_UNARMED_FOR_NEXT_PHASE`).",
            "evidence_tier": "BANKED_NEXT_PHASE_PROPOSAL",
            "outcome": "STILL OPEN / BANKED FOR NEXT PHASE across Carbon's AD2.4, AD2.5, AD2.6, AD2.7, and AD2.8 track.",
            "classification": "still_open",
            "historical_replacement": None,
            "owner": "Carbon (docs/proposals/2026-12-22-ad24-to-ad28-next-phase-research-bank.md)",
        },
        {
            "claim_id": "CLM_BANKED_AD26Q_WHOLE_EXPERIMENT_HYPOTHESIS_DISCRIMINATION",
            "theme": "arithmetic",
            "subtheme": "banked_next_phase_investigations",
            "phase": "AD",
            "requested_experiment": "Earlier banked AD2.6-Q proposal (whole-experiment acquisition and multi-hypothesis algebraic discrimination).",
            "code_paths": ["docs/proposals/2026-12-22-ad26q-whole-experiment-hypothesis-discrimination-bank.md"],
            "test_paths": ["tests/test_phase_ad_followup_ad24_ad25.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad24_ad25.py",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad_followup4_frozen_fresh_generators_protocol0.json",
            "assumptions": "Replaced by the executed AD2.6-Q through AD2.9-Q audit, replication, and internal layer-computation discovery direction while preserving the historical proposal file on disk and keeping Carbon's AD2.4-AD2.8 bank separate.",
            "evidence_tier": "SUPERSEDED_PROPOSAL_TRACK",
            "outcome": "SUPERSEDED by executed AD2.6-Q..AD2.9-Q replication and internal layer-computation discovery (`CLM_AD_FOLLOWUP5_AD26Q_AD28Q_AUDIT_AND_REPLICATION` and `CLM_AD_FOLLOWUP6_BLIND_LAYER_DISCOVERY_GROUPING_AND_QUESTION_SHIFT`).",
            "classification": "superseded",
            "historical_replacement": "CLM_AD_FOLLOWUP5_AD26Q_AD28Q_AUDIT_AND_REPLICATION",
            "owner": "Carbon + Astra Relay (docs/proposals/2026-12-22-ad26q-whole-experiment-hypothesis-discrimination-bank.md)",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP5_AD26Q_AD28Q_AUDIT_AND_REPLICATION",
            "theme": "arithmetic",
            "subtheme": "proof_depth_credit_vs_clock_and_order3_audit",
            "phase": "AD",
            "requested_experiment": "Audit order-three `3x3` generator intercalates (`56` coset edits on `Z_24`), replay `AD2.6-Q`'s `+243` offline archive refutations and online register-DSL/verifier-depth controls, and audit `AD2.7-Q` (`128,000` traces) vs `AD2.8-Q` (`280,800` timed traces) symbolic-credit vs machine-dependent soft-deadline boundaries.",
            "code_paths": ["llmopt/weightspace/phase_ad_followup5_ad26q_to_ad29q_audit_and_replication.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad26q_to_ad29q.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad_followup5_ad26q_to_ad29q_audit_and_replication",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup5_ad26q_to_ad29q_audit_and_replication0.json",
            "assumptions": "Attention controllers in AD2.7-Q/AD2.8-Q audited strictly as historical evidence; wall-clock deadline outcomes (`85/180/380 us`) are machine/OS/load-dependent with zero claim of machine-independent dominance.",
            "evidence_tier": "INDEPENDENT_CLEANROOM_REPLAY_AND_PROOF_AUDIT",
            "outcome": "Confirmed `144` `2x2` intercalates across all `56/56` order-3 `Z_24` edits while refuting `AD27Q_Findings.md` L82's `12 mod 8 == 0` step (`12 mod 8 = 4`: `6` cases preserve `144/144`, `14` break/create `9`, `36` break/create `18`); replayed all `+243` `AD2.6-Q` offline refutations (`107 -> 350` on `random`, `0/1,200` clean, isolating `[370, 'random', 'keep']` as the sole injective Latin-cancellation case), World 172 5-leaf witness (`{13, 19}`, read-only `axiom_sym` verified), premise-indexed `D` derivations, `128,000` `AD2.7-Q` traces (`37,282` hits, `19,991` clean `0` false alarms), and `280,800` `AD2.8-Q` timed traces (`123,631` on-time, `1,500` late rejected, `44,340` clean `0` false alarms).",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD26Q_AD28Q_CARRY_DIAG_AND_EXIT_GATE_NEGATIVES",
            "theme": "arithmetic",
            "subtheme": "acquisition_and_controller_negative_controls",
            "phase": "AD",
            "requested_experiment": "Test whether `AD2.6-Q` cross-equation carry (`clean_search`) beats stateless `iid` over 30k trials or whether diagonal-dependent `top_train` transfers to diagonal-protected holdouts, and whether `AD2.8-Q` adaptive recurrent depth (`pass > 0` / `pass 4`) or linear kEDMD improves primary timed refutation.",
            "code_paths": ["llmopt/weightspace/phase_ad_followup5_ad26q_to_ad29q_audit_and_replication.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad26q_to_ad29q.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad26q_to_ad29q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup5_ad26q_to_ad29q_audit_and_replication0.json",
            "assumptions": "Equal query/credit/soft-deadline budgets with negative controls preserved.",
            "evidence_tier": "EMPIRICAL_NEGATIVE_CONFIRMED",
            "outcome": "FAILED / HONEST NEGATIVES PRESERVED: `clean_search` carry loop ties stateless `iid` on 30k (`16,205` vs `16,146`), diagonal-dependent `top_train` reverses on `no_diag` (`2,297` vs `2,648`) and `xor16` (`1,905` vs `2,373`), `AD2.7-Q` loses to privileged stream provenance (`1,218` vs `1,275`), and `AD2.8-Q` primary size-24 exit gate takes `0` recurrent passes on `6,690/6,690` decisions (`pass 4 vs pass 1`: `31W/39L`, linear kEDMD `-77` winner matches).",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Astra AD2.6-Q..AD2.8-Q + Carbon Audit",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP7_AD211Q_ONE_TRIT_AUDIT_AND_LEAN4_MOD4_THEOREMS",
            "theme": "arithmetic",
            "subtheme": "one_trit_anonymous_selection_and_mod4_audit",
            "phase": "AD",
            "requested_experiment": "Independently reproduce `AD2.11-Q` public-only `(9, 81)` one-trit selection across all 3 panels (`840` targets) + `AD2.10-Q` two-rival `k=3` probe (`0 -> 2 -> 1`, `36,864 / 262,144`), freeze all decisions and contingent buckets before single-call unsealing, audit all `12` Panel-2 width-4 failures (`195 -> 183`) and positive equivalence identities in Lean 4, time candidate generation separately from query planning on the fixed-five control (`177 vs 179`), and preserve the `32` incorrect stress singleton verdicts.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup7_ad211q_audit_and_replication.py",
                "scratch/leancheck/PhaseAD211QQuantileIdentities.lean",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad211q_ad212q.py"],
            "replay_command": "lake --dir scratch/leancheck build PhaseAD211QQuantileIdentities && .venv/bin/pytest tests/test_phase_ad_followup_ad211q_ad212q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup7_ad211q_audit_and_replication0.json",
            "assumptions": "Public `(9, 81)` tape only prior to SHA-256 freeze; `OneShotSingleTritOracle` blocks any second question; counterfactual arms isolated; `AD2.10-Q` probe scoped strictly as a two-rival diagnostic where both hypotheses were already known.",
            "evidence_tier": "LEAN4_KERNEL_AND_BYTE_IDENTICAL_REPLAY",
            "outcome": "Reproduced all 3 panels with byte-identical locked decision SHA-256 digests (`152/161/176` Panel 1; `153/175/164/183` Panel 2; `165/177/179` Panel 3 fixed-five control `4W/2L`, `+0.93 pp [-1.39, +3.24]` at ~`40x` higher planning cost for variable width) and `AD2.10-Q` (`36,864/262,144 = 14.0625%`); proved in Lean 4 (`PhaseAD211QQuantileIdentities.lean`, `0` `sorry`) that all `12` Panel-2 downgrades (`0` singletons: `9` `rank` with `2` survivors, `3` `threshold` with `6` survivors) stem from omitting `4 | n` from `[10, 17, 33, 65]` (`11/12` have `0` errors at EVERY `n` not divisible by 4, `1/12` `id=19` combines `4 | n` cut-3 ties with exponential `7n/4 < S < 2n` tail rarity), while preserving all `32` incorrect stress singleton verdicts (`16` `alarm` + `16` `delay`) plus `16` dormant `twin` traps.",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Carbon (scratch/leancheck + llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP8_AD212Q_GRAMMAR_CHALLENGER_AND_MISSPECIFICATION",
            "theme": "arithmetic",
            "subtheme": "misspecification_challenger_and_verified_reward",
            "phase": "AD",
            "requested_experiment": "Execute `AD2.12-Q` under pre-frozen protocol holding out entire operation families (`threshold`, non-associative `fold`, `carry5_sum_mod3`, `plurality_mode_vote`) plus `hidden_4state`, detectable shifts (`n>=4,5`), non-canonical fiber splits, and dormant changes (`n>=11 > W_max=9`), comparing `no_query`, `fixed_five`, `matched_random`, `informative_random`, and `adaptive_width` survivor minimization against challenger-augmented downstream verified-reward maximization (`+1.0` correct, `-1.25` wrong, `0.0` calibrated abstention/enlargement, `-0.05` trit).",
            "code_paths": ["llmopt/weightspace/phase_ad_followup8_ad212q_misspecification_and_challenger.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad211q_ad212q.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad_followup8_ad212q_misspecification_and_challenger",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup8_ad212q_misspecification_and_challenger0.json",
            "assumptions": "Zero LM/attention code; decisions frozen from `(9, 81)` tape before single-call 1-trit oracle execution; entire held-out families excluded from learner grammar.",
            "evidence_tier": "FROZEN_BLIND_PROTOCOL_AND_EXACT_CERTIFICATES",
            "outcome": "Across `300` targets (`140` in-grammar + `80` held-out families + `80` stress/dormant), `survivor_min` (`-22.0` net reward, `120` wrong) actually loses to `informative_random` (`-12.0`, `41` grammar refutations vs `24`) because 3-bucket splitting leaves `0` empty sentinel buckets; `fixed_five_challenger_reward_max` (`+42.45` net reward, `39` wrong, `72` grammar refutations) and `adaptive_width_challenger_reward_max` (`+54.20` net reward, `127` correct, `48` wrong, `0/140` in-grammar wrong deployments) catch `20/20` `heldout_carry5_sum_mod3`, `20/20` `heldout_plurality_mode_vote`, and `20/20` `detectable_shift_w4_w5` targets while emitting explicit state-collision, grammar-refutation, calibrated-abstention, and width-10 minimal dormant-indistinguishability certificates.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD211Q_AD212Q_STRESS_SINGLETON_AND_DORMANT_HORIZON_NEGATIVES",
            "theme": "arithmetic",
            "subtheme": "singleton_fallacy_and_dormant_impossibility",
            "phase": "AD",
            "requested_experiment": "Test whether uniqueness within a supplied candidate grammar (`|survivors| == 1`) certifies truth on out-of-grammar stress tasks, whether adaptive width (`3..9`) beats fixed width 5 in closed-world `AD2.11-Q` Panel 3, or whether any legal `(9, 81) + 1 trit (n <= 9)` policy can detect dormant shifts beyond `W_max = 9`.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup7_ad211q_audit_and_replication.py",
                "llmopt/weightspace/phase_ad_followup8_ad212q_misspecification_and_challenger.py",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad211q_ad212q.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad211q_ad212q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup8_ad212q_misspecification_and_challenger0.json",
            "assumptions": "Legal query widths restricted to `n in {3..9}` with at most 1 additional trit.",
            "evidence_tier": "CONSTRUCTIVE_IMPOSSIBILITY_AND_EMPIRICAL_NEGATIVE",
            "outcome": "FAILED / HONEST NEGATIVES PRESERVED: (1) `32/48` `AD2.11-Q` stress singletons (`alarm` + `delay`) are false due to bucket mimicry (plus `16/48` dormant `twin`); (2) closed-world Panel-3 adaptive sizing yields an uncertain `179 vs 177` (`[-1.39, +3.24]` pp) at ~`40x` higher planning cost than fixed-5; (3) `dormant_beyond_legal_width_w11` achieves `0/20` detection across ALL 7 `AD2.12-Q` policies (`20/20` wrong on `survivor_min` & `adaptive_width_challenger`), proven indistinguishable without enlarging `W_max` via explicit width-10 dormant witnesses.",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Astra AD2.11-Q + Carbon AD2.12-Q",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP10_AD212Q_CLEANROOM_REPLAY_AND_CHALLENGES",
            "theme": "arithmetic",
            "subtheme": "historical_singleton_reopening_and_equal_count_witnesses",
            "phase": "AD",
            "requested_experiment": "Independently replay `AD2.12-Q` on the `187` Panel-2 variable-arm singletons (`139` core + `16` `twin` + `32` `alarm/delay` = `16` matched pairs), challenge with row shuffles and unobserved-label perturbations, trace every purchase including `155` correct controls, verify `465` classes, `16` width-4 three-way witnesses, `{3: 16, 2: 16}` set-cover teaching minima, `578 -> 854 -> 7,130` window/Boolean expansions (`34/36` equal-count contradictions, `18` reversals = `9` unique functions), and formalize the `342`-pair 16-query AND impossibility proof in Lean 4.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup10_ad212q_cleanroom_replay_and_challenges.py",
                "scratch/leancheck/PhaseAD212QTrigramCoveringBounds.lean",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad210q_ad212q_ad213q.py"],
            "replay_command": "lake --dir scratch/leancheck build PhaseAD212QTrigramCoveringBounds && .venv/bin/pytest tests/test_phase_ad_followup_ad210q_ad212q_ad213q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup10_ad212q_cleanroom_replay_and_challenges0.json",
            "assumptions": "Conditional on human-supplied linear-count, window, and pairwise Boolean grammars over legal coded words of lengths `1..9` (`29,523` words); teaching minima are post-unsealing instructor bounds, not blind learner costs.",
            "evidence_tier": "LEAN4_KERNEL_AND_BYTE_IDENTICAL_REPLAY",
            "outcome": "Reconstructed all `187` singletons (`0` mismatches on `5` row shuffles, `0` violations on `48` unobserved-label challenges), separated `4`-answer top-choice exactness (`32/32`, `0/32` unique) from `5`-answer uniqueness (`32/32`, `1,400` total purchases with `1,240` on `155` correct controls vs `balance` `1,232` total & `144/187` unique), verified all `16` width-4 three-way witnesses and `{3: 16, 2: 16}` teaching minima, verified `34/36` equal-histogram contradictions (`29/36` exact on `pair`) and `48/67 -> 66/67` gate recovery (`18/18` reversals), and proved `ad212q_sixteen_query_and_impossibility` (`16 * 21 = 336 < 342`) in Lean 4 (`0` `sorry`).",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Carbon (scratch/leancheck + llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP11_AD213Q_JOINT_COVERAGE_AND_TIGHTER_BOUNDS",
            "theme": "arithmetic",
            "subtheme": "joint_event_coverage_s3_permutations_and_covering_bounds",
            "phase": "AD",
            "requested_experiment": "Under pre-frozen protocol `AD2.13-Q-FROZEN-PROTOCOL-0`, derive tighter finite lower bounds and explicit attainable schedules on the `342`/`351` length-9 trigram-pair covering problem, and evaluate explicit untested joint-event coverage against disagreement, tiered `K=8`, fixed schedule, random, and cost-aware stopping across `5` seeds (`600` anonymous tasks, all `5` non-identity `S_3` permutations, no promised AND label, and an unseen out-of-dictionary family).",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup11_ad213q_joint_coverage_and_bounds.py",
                "scratch/leancheck/PhaseAD212QTrigramCoveringBounds.lean",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad210q_ad212q_ad213q.py"],
            "replay_command": "lake --dir scratch/leancheck build PhaseAD212QTrigramCoveringBounds && .venv/bin/pytest tests/test_phase_ad_followup_ad210q_ad212q_ad213q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup11_ad213q_joint_coverage_and_bounds0.json",
            "assumptions": "Protocol `b2e7e092...` frozen before execution; 16-query single-trit cap over `29,511` queryable words (`29,523` legal domain); all `5` non-identity `S_3` output permutations included without promised AND labels.",
            "evidence_tier": "LEAN4_KERNEL_INTEGER_DUAL_LP_AND_MULTI_SEED_BENCHMARK",
            "outcome": "Tightened finite length-9 covering lower bound from `17` to `20` in Lean 4 (`ad213q_tighter_twenty_query_lower_bound`, `0` `sorry`) and `21` via exhaustive 19,683-word positive-integer LP dual certificates (`11,144,050 / 552,519 = 20.17` on `342` pairs; `20.18` on `351` pairs), paired with explicit `28`-query (`342/342`) and `29`-query (`351/351`) schedules; across `5` seeds (`600` tasks, `9,567` rules), `joint_event_coverage_then_split` lifted rare-AND exactness `2.59x` over `tiered_gate_K8` (`11.4 ± 2.1 / 24 = 47.5%` vs `4.4 ± 2.1 / 24 = 18.3%`) and matched whole-pool splitting (`11.2 / 24`) at `6.12x` lower planning CPU (`5,027.8` vs `30,751.8 ms`), while `cost_aware_coverage_stop_balanced` retained `9.8 / 24` rare-AND exactness at `-37.5%` lower stable-control waste (`384 -> 240`).",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (scratch/leancheck + llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD212Q_AD213Q_FRESH_AND_0_OF_12_AND_SINGLETON_STOP_NEGATIVES",
            "theme": "arithmetic",
            "subtheme": "rare_conjunction_and_singleton_halt_blind_spots",
            "phase": "AD",
            "requested_experiment": "Test whether `AD2.12-Q` narrow-first `K=8` challenge splitting recovers fresh two-trigram AND gates (`12` cases), whether `AD2.12-Q` `Rich` (`7,130` rules) avoids false singletons on odd-length `alternating`, whether non-adaptive `AD2.13-Q` 16-query covering prefixes identify triggered rare ANDs without adaptive post-splitting, or whether `stop_at_singleton` policies detect unseen non-local mirror/checksum tasks.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup10_ad212q_cleanroom_replay_and_challenges.py",
                "llmopt/weightspace/phase_ad_followup11_ad213q_joint_coverage_and_bounds.py",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad210q_ad212q_ad213q.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad210q_ad212q_ad213q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup11_ad213q_joint_coverage_and_bounds0.json",
            "assumptions": "16-query budget over lengths `1..9` without post-singleton open-world sentinel probes.",
            "evidence_tier": "EMPIRICAL_AND_COMBINATORIAL_NEGATIVE_CONFIRMED",
            "outcome": "FAILED / HONEST NEGATIVES PRESERVED: (1) `AD2.12-Q` fresh AND scores `0/12` at `K=8` (`10/12` never triggered) and `Rich` locks a false singleton on `alternating` (`000`: pred `0`, truth `1`); (2) non-adaptive `fixed_covering_schedule_prefix16` triggers `16.4/24` rare ANDs yet solves only `0.8/24` (`3.3%`) without post-trigger splitting; (3) `S_3` transpositions suffer `1/3` fixed-point masking vs 3-cycles; (4) halting at `|survivors| == 1` suffers `13.0/16` false singletons (`0/16` abstentions) on unseen non-local tasks whereas continuing random queries achieves `9.0/16` justified abstentions with explicit `0`-survivor refutation witnesses.",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Astra AD2.12-Q + Carbon AD2.13-Q",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP12_13_AD213Q_RECONCILIATION_CERTIFICATES_AND_THREE_GRID",
            "theme": "arithmetic",
            "subtheme": "ad213q_receipt_reconciliation_24_51_schedules_and_matrix_replay",
            "phase": "AD",
            "requested_experiment": "Reconcile `b710106a` narrative directly with JSON receipts (first-choice vs sole identification, `2A+B` truth-table labels, `7,130` rows -> `7,112` functions), replace repeated unseen diagnostic rows with `80` pairwise-distinct held-out functions, verify `24`- & `51`-word schedules, `4,617/225` integer weights (`21` & `42` bounds), and depth-`27`/`53` exhaustive identification trees with Lean 4 two-output transposition necessity, and replay anonymous 3-grid matrix policies with `S_3` label-permutation and lazy-disagreement memory challenges.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup12_ad213q_reconciliation_and_distinct_heldout.py",
                "llmopt/weightspace/phase_ad_followup13_ad213q_certificates_and_anonymous_matrix.py",
                "scratch/leancheck/PhaseAD213QTranspositionMaskingBounds.lean",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad213q_comparison_and_ad214q.py"],
            "replay_command": "lake --dir scratch/leancheck build PhaseAD213QTranspositionMaskingBounds && .venv/bin/pytest tests/test_phase_ad_followup_ad213q_comparison_and_ad214q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup13_ad213q_certificates_and_anonymous_matrix0.json",
            "assumptions": "Family-aware schedules/trees (`24/51`, `27/53`) explicitly separated from anonymous matrix discovery (`7,112` functions); stable reference included for unchanged-path lower bounds; no exact optimality promoted.",
            "evidence_tier": "LEAN4_KERNEL_STDLIB_CERTIFICATES_AND_THREE_GRID_REPLAY",
            "outcome": "Reconciled `451 vs 454` first-choice exact, `321 vs 333` sole unique, `57 vs 56` AND first-choice, `53 vs 56` AND sole (`120/120` first-choice vs `0/120` sole on `24x5=120` stable controls), `2A+B` `0010=A-only` (`9/12`) & `0100=B-only` (`10/12`), `[1,2]` equal-histogram witness, `7,130 -> 7,112` (`18` duplicates), and `80` pairwise-distinct held-out functions (`60/80` & `52/80` false singletons on `joint`/`ordinary` vs `5/80` false & `23/80` empty abstentions on `random`); verified `4,617/225` weights (`21` & `42` bounds), `24`/`51` schedules, depth-`27` (`703` teachers, mean `14.41`) & depth-`53` (`1,756` teachers, mean `18.936`) trees, Lean 4 `PhaseAD213QTranspositionMaskingBounds.lean` (`0` `sorry`), and 3-grid anonymous matrix replay (`balance` `6,139.0`, `0` global/column `S_3` label-permutation violations, `18.47x` grid and `143.49x` zero-matrix lazy memory reductions).",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Astra AD2.13-Q + Carbon Independent Verification",
        },
        {
            "claim_id": "CLM_AD213Q_SELF_PLAY_REHEARSAL_AND_MODAL_PREFIX_NEGATIVES",
            "theme": "arithmetic",
            "subtheme": "self_play_rehearsal_and_quiet_path_prefix_negatives",
            "phase": "AD",
            "requested_experiment": "Test whether anonymous self-play ambiguity reweighting (`rehearse`, `rehearse2`), modal-distance rarity weighting (`sqrt`, `inverse`), or 16-probe modal-deviation quiet-path prefixes (`blind.py`) outperform unweighted balanced splitting (`balance`) across the `7,112`-function anonymous dictionary.",
            "code_paths": ["llmopt/weightspace/phase_ad_followup13_ad213q_certificates_and_anonymous_matrix.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad213q_comparison_and_ad214q.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad213q_comparison_and_ad214q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup13_ad213q_certificates_and_anonymous_matrix0.json",
            "assumptions": "16-query cap on anonymous `7,112 x 29,511` trit matrices across seeds `(3917, 6191, 8713)`; unsupervised selector prohibited from inspecting evaluator target subsets.",
            "evidence_tier": "EMPIRICAL_NEGATIVE_CONFIRMED",
            "outcome": "FAILED / HONEST NEGATIVES PRESERVED: Unweighted `balance` (`6,139.0 / 7,112`, `273.7 / 564` fresh AND) beats `rehearse` (`5,593.7`), `rehearse2` (`4,796.3`), `sqrt` (`6,053.0`), and `inverse` (`5,457.3`) across all 3 grids (`1,855–2,395 ms` charged w/ matrix & self-play vs `1,454–1,530 ms`), and the 16-probe modal-deviation prefix narrows quiet-path survivors (`736->656`, `657->647`, `661->617`) while lowering pooled fresh AND (`821 -> 818`) and dictionary singletons (`18,417 -> 18,231`).",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Astra AD2.13-Q + Carbon Independent Replay",
        },
        {
            "claim_id": "CLM_OPEN_AD213Q_TRIGRAM_PAIR_COVER_AND_ID_INTERVALS",
            "theme": "arithmetic",
            "subtheme": "open_combinatorial_covering_and_identification_gaps",
            "phase": "AD",
            "requested_experiment": "Exact minimum query counts on lengths `<= 9` for (a) 1-output cyclic-shift trigram-pair detection (`[21, 24]`), (b) cyclic-shift family identification (`[21, 27]`), (c) 2-output all-`S_3` trigram-pair detection (`[42, 51]`), and (d) all-`S_3` family identification (`[42, 53]`).",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup13_ad213q_certificates_and_anonymous_matrix.py",
                "scratch/leancheck/PhaseAD213QTranspositionMaskingBounds.lean",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad213q_comparison_and_ad214q.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad213q_comparison_and_ad214q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup13_ad213q_schedule_and_weight_archive0.json",
            "assumptions": "Non-promotion fence active: `exact_optimality_claimed: false`, `minimum_width_promoted: false`.",
            "evidence_tier": "CERTIFIED_INTERVAL_BOUNDS_ONLY",
            "outcome": "STILL OPEN EXACT OPTIMALITY: Verified integer lower bounds (`21` and `42` via `4,617/225` weights) and constructive upper bounds (`24/27` and `51/53`) remain separated by `3..11` queries.",
            "classification": "still_open",
            "historical_replacement": None,
            "owner": "Astra + Carbon AD2.13-Q Archive",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP14_PRECOMPARISON_AD214Q_OBSERVABLE_AND_AUDITS",
            "theme": "arithmetic",
            "subtheme": "observable_consensus_rep_holdouts_and_equal_budget_audits",
            "phase": "AD",
            "requested_experiment": "Pre-comparison independent `AD2.14-Q` execution (`aeaaa185...`, frozen prior to inspecting `Carbon_AD214Q.zip`): vary requested observables (`O1..O5`) on `440` fixed teachers comparing `target_consensus_stop`, `full_law_identification_stop`, and `blind_modal_guess_0`; hold out entire representations (`Rep0`, `Rep1`, `Rep2`); compare `no_audit`, `random_audit`, `matched_rep_collision_audit`, and `independent_challenger_audit` under equal `Q=16` query and calibrated wall budgets; and quantify logical sensor necessity.",
            "code_paths": ["llmopt/weightspace/phase_ad_followup14_ad214q_observable_stopping_and_audits.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad213q_comparison_and_ad214q.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad_followup14_ad214q_observable_stopping_and_audits",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup14_ad214q_observable_stopping_and_audits0.json",
            "assumptions": "Protocol frozen at Commit 1 (`51848fd9`) and branch pushed strictly prior to opening `Carbon_AD214Q.zip`.",
            "evidence_tier": "PRE_COMPARISON_FROZEN_MULTI_SEED_BENCHMARK",
            "outcome": "On single deployment target `O1`, `target_consensus_stop` cuts paid queries by `-71.89%` (`3.86` vs `13.73` queries/teacher) while hitting `100.0%` in-dictionary accuracy (`97.50%` overall vs `88.41%` blind modal guess); across nested representation holdouts (`Rep0`, `Rep1`, `Rep2`, `0` false alarms on in-rep teachers), equal-budget (`Q=16`) post-singleton audits cut false singletons `288 -> 206 (random) -> 198 (matrix collision) -> 180 (challenger)` on `Rep0`, `162 -> 97 (random) / 121 (collision) -> 54 (challenger)` on `Rep1`, and `43 -> 23 (random) -> 22 (collision) -> 5 (challenger, -88.4%)` on `Rep2`; logical sensor necessity is `0.0%` (`0/440`) on `O1..O4` vs `9.091%` (`40/440`) on width-10 `O5` for the width-`1..9` sensor and `68.182%` (`300/440`) on `O4` for the histogram-summary sensor.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP15_AD214Q_CLEANROOM_TRANSDUCER_AND_SIDEINFO",
            "theme": "arithmetic",
            "subtheme": "finite_horizon_prefix_transducers_and_conditional_sideinfo",
            "phase": "AD",
            "requested_experiment": "Reconstruct the `7,112` distinct `AD2.13-Q` teachers (`061146dc...`), freeze the Stage-1 prefix-transducer archive (`7f8023f3`) before post-freeze transfer (`phase_ad_followup15b`, zero raw-bank imports), verify all `640,080` (`284,480 + 355,600`) layer counts (`0..9`) against raw suffix equivalence, verify `7,056` profile ties (`0` arc-emission conflicts), Network `170` `000` vs `012` (`3 -> 4` live bits), `(final, turns)` `7,112/7,112` joint injectivity, solver-free `30 / 6 / 3` conditional shorter-probe budgets + Lean 4 7-member binary-branching theorem, all `234` active trees (`-39.42%` `12`-word & `-37.54%` `16`-fresh-word `returned` probe savings), and lazy single-path objective evaluation without a full `7,112` objective table.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup15a_ad214q_stage1_archive_freeze.py",
                "llmopt/weightspace/phase_ad_followup15b_ad214q_archive_only_transfer.py",
                "llmopt/weightspace/phase_ad_followup15c_ad214q_sideinfo_and_active_trees.py",
                "scratch/leancheck/PhaseAD214QFiniteHorizonMinimization.lean",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad214q_and_ad215q.py"],
            "replay_command": "lake --dir scratch/leancheck build PhaseAD214QFiniteHorizonMinimization && .venv/bin/pytest tests/test_phase_ad_followup_ad214q_and_ad215q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup15c_ad214q_sideinfo_and_active_trees0.json",
            "assumptions": "Stage-1 archive frozen at Commit 1 (`7f8023f3`) before Stage-2 transfer; new specifications explicitly framed as human-supplied (zero goal inference from labels claimed); conditional `30 / 6 / 3` shorter-probe budgets strictly conditioned on a known full length-9 table.",
            "evidence_tier": "LEAN4_KERNEL_STAGE1_FROZEN_ARCHIVE_AND_CLEANROOM_VERIFICATION",
            "outcome": "Matched `bank.npy` (`061146dc...`) and `dev.npy` (`868be672...`), verified `640,080` layer suffix checks (`0` mismatches across `1,119,883,968` word-objective outputs), `7,056` profile ties (`0` arc-emission conflicts), Network `170` `000` vs `012` (`8 -> 9` states, `3 -> 4` live bits), `(final, turns)` `7,112/7,112` joint injectivity, `2,748` `flip > final` networks, `256`-network shuffle explosions (`25 -> 2,069.0`, `10 -> 644.0`, `21 -> 715.5`), exact solver-free `30 / 6 / 3` conditional budgets (`738` and `555` probes, Lean-proved depth-3 lower bound on `5` binary-only 7-member groups), `234/234` certified trees (`0` inconsistent decisions), `-39.42%` (`12` words, `5,008/5,067` rare positives vs `98.02%` constant-`no` base rate) and `-37.54%` (`16` fresh words x `3` fresh grids) `returned` probe savings, and `3.39x` fewer candidate evaluations (`2.96x` wall speedup) via lazy post-split4 survivor-only single-path evaluation.",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Astra AD2.14-Q + Carbon Clean-Room Verification",
        },
        {
            "claim_id": "CLM_AD214Q_DIRECT_PREDICTION_AND_54_OUTSIDE_NEGATIVES",
            "theme": "arithmetic",
            "subtheme": "cross_answer_splitting_direct_and_openworld_negatives",
            "phase": "AD",
            "requested_experiment": "Test whether objective-aware cross-answer splitting (`mode 3`) improves certified accuracy over unweighted `balance + early consensus` (`mode 1`) on fine-grained direct output objectives (`final`, `one`, `first_one`, `turns_one`, `flip_one`) or avoids false consensus on the `54` excluded position-dependent outside rules.",
            "code_paths": ["llmopt/weightspace/phase_ad_followup15c_ad214q_sideinfo_and_active_trees.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad214q_and_ad215q.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad214q_and_ad215q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup15c_ad214q_sideinfo_and_active_trees0.json",
            "assumptions": "`<= 16` shorter probes (`lengths 3..8`) on `7,112` dictionary rules and `54` excluded position-dependent outside rules (`162` runs across 3 grids).",
            "evidence_tier": "EMPIRICAL_NEGATIVE_CONFIRMED",
            "outcome": "FAILED / HONEST NEGATIVES PRESERVED: While `mode 3` wins strongly on coarse invariant `returned` (`92.92% @ 7.29 -> 98.82% @ 4.42`), it certifies FEWER networks than `mode 1` on direct predictions (`6,086.89 -> 6,063.14` on 12-word `final`, `6,117.56 -> 6,086.33` on 16 fresh words, `6,097.67 -> 6,057.33` on `one`, `6,055.33 -> 5,972.67` on `flip_one`) and increases false consensus on the `54` excluded position-dependent rules from `4 / 162` (`mode 1`) to `10 / 162` (`mode 3`) with `0 / 162` outside refutations without a dedicated refutation probe.",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Astra AD2.14-Q + Carbon Independent Audit",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP16_AD215Q_LONG_HORIZON_INCREMENTAL_COMPOSITION",
            "theme": "arithmetic",
            "subtheme": "long_horizon_monitor_composition_without_3H_and_certificates",
            "phase": "AD",
            "requested_experiment": "Execute `AD2.15-Q` strictly after Stage-1 freeze (`7f8023f3`): compile compressed Mealy machines (`128`-network panel) and compose post-freeze stream monitors (`M1..M4`), single-pass reversal flip (`NL1`, `f(w) != f(w^rev)`), and half-horizon repeat (`NL2a/NL2b`) at horizons `H in {14, 18, 24, 30, 48}` without `3^H` input expansion; cross-check against exhaustive `3^H` compilation on `H = 7..11`; verify Lean-backed polynomial-size minimality certificates (`PhaseAD214QFiniteHorizonMinimization.lean`); price break-even `Q*`; and test mandatory pre-promotion refutation probes on an open-world `H = 24` task.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup16_ad215q_long_horizon_monitor_composition.py",
                "scratch/leancheck/PhaseAD214QFiniteHorizonMinimization.lean",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad214q_and_ad215q.py"],
            "replay_command": "lake --dir scratch/leancheck build PhaseAD214QFiniteHorizonMinimization && .venv/bin/python -m llmopt.weightspace.phase_ad_followup16_ad215q_long_horizon_monitor_composition",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup16_ad215q_long_horizon_monitor_composition0.json",
            "assumptions": "Post-freeze objectives chosen strictly after Commit 1 (`7f8023f3`); signed-count integer clipping horizon explicitly scoped (`max_signed_horizon = 56 >= H_max = 48`); exponential `3^(H/2)` live-state lower bound on half-horizon equality reported as a genuine nonlocal wall rather than hidden.",
            "evidence_tier": "LEAN4_CERTIFICATE_SOUNDNESS_AND_LONG_HORIZON_BENCHMARK",
            "outcome": "Matched exhaustive `3^H` compilation across `H = 7..11` with `0` layer-width or output mismatches (`31.35x` speedup at `H = 11`); compiled and standalone-certified `128` networks through `H = 48` (`3^48 ~ 7.98e22` inputs, `4/4` corrupted certificates rejected fail-closed), automatically telescoping `M3` (`33 == 33` median live states at `H = 18..48`, `Q* = 580..1,529`), compiling single-pass `NL1` reversal at `H = 24` (`3^24 ~ 2.82e11` inputs, median `5` live states, `240` bytes, `Q* = 2,904`), separating `NL2a` input half-repeat (`27, 81, 243, 729 = 3^(H/2)`) from `NL2b` linear running-sum `Z_3`-quotient (`9, 27, 81, 243 = 3^(H/2 - 1)`) and nonlinear Net `170` (`17, 46, 113, 287`), and cutting open-world `H = 24` wrong promotions `19 -> 12 -> 9 -> 6` (`-68.4%`, `0/60` in-pool false alarms) via `collision_plus_1_long_horizon_refutation_probe`.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (scratch/leancheck + llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP17_18_AD215Q_BILLION_HORIZON_REPLICATION_AND_SIGNED_EXT",
            "theme": "arithmetic",
            "subtheme": "billion_horizon_exact_length_equivalence_and_signed_counters",
            "phase": "AD",
            "requested_experiment": "Freeze an independent derivation (`0a0b92e9`) before unpacking `Carbon_AD215Q.zip`; verify `18` representative splits (`len = 10`), `6` within-group splits (`len = 11`), and off-dictionary non-identifiability (`len = 12`); verify exact-length minima at `H in {9, 100, 1000, 10^9}` across `6,774` bounded rules (incl. `42` nontrivial backward cycles, pair-distinguishability recurrence, compressed `10^9` witnesses, and plateaus `<= 19, 21, 21, 22, 22`) and `338` mixed `+/-` signed counters (`H <= 105` exhaustive DP + extreme cuts `-40..+120` + Lean 4 equivalence/collision & periodic-peak proofs); extend `10^9`-step `return`, `odd`, and `fresh_110` monitors to all `338` signed counters (C++17 `10^9`-step literal verified); and benchmark unrelated substitution grammars (`G2` non-uniform Fibonacci, `G3` 5-uniform) and random literal controls.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup17a_ad215q_preinspection_derivation.py",
                "llmopt/weightspace/phase_ad_followup18_ad215q_postinspection_verification_and_extensions.py",
                "scratch/leancheck/PhaseAD215QSignedCountersAndPeriodicPeaks.lean",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad215q_and_ad216q.py"],
            "replay_command": "lake --dir scratch/leancheck build PhaseAD215QSignedCountersAndPeriodicPeaks && .venv/bin/pytest tests/test_phase_ad_followup_ad215q_and_ad216q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup18_ad215q_postinspection_verification_and_extensions0.json",
            "assumptions": "Infinite-horizon rule continuations explicitly treated as human-supplied assumptions (unconditional continuation from finite probes refused); concrete `10^9`-step execution scoped to structured morphic/substitution inputs (arbitrary uncompressed streams require reading every symbol).",
            "evidence_tier": "PRE_INSPECTION_FROZEN_LEAN4_KERNEL_AND_CPP17_BILLION_STEP_VERIFIED",
            "outcome": "Pre-inspection Commit 1 (`0a0b92e9`, `71b32cc2...`) matched `Carbon_AD215Q` with `0` discrepancies across all `6` result JSONs (`18 + 6` splits, `6,774` bounded rules stabilizing by `H <= 19` [`final`, ID `825`], `21` [`return`, `odd`], and `22` [`flip` across `7,112` & `fresh_110` across `6,774`], `338` signed counters `999,999,995..1,500,000,000`, `{0: 1632, 1: 3854, 2: 1626}`, `[1139, 1935]`, `2,664` flips, `1,164` bounded `fresh_110`); proved signed-counter separation, `6 -> 3` 3-cycle vs `6`-state transposition endpoint behavior, transposition fixed-point equal-residue merges, and periodic-peak first-depth windows in Lean 4 (`0` `sorry`); verified `31,360` extreme-cut (`-40..120`) DP layer checks (`0` mismatches); closed all `338/338` signed counters on `10^9`-step `return` (`+18 -> 1,157`), `odd` (`+46 -> 1,981`), and `fresh_110` (`+58 -> 1,222`) with `48/48` C++17 literal `10^9`-step checks (`0` mismatches); and verified `G1/G2/G3` (`10^9`) + `G4` (`100k` random literals) showing 1-table Hopcroft minimal (`135` vs `134` states on Net `1334` `flip`, `540` vs `4,031` B) breaks even in `Q* = 8.3..9.1` (`2.69` on literals).",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Astra AD2.15-Q + Carbon Pre-Inspection & C++17/Lean4 Verification",
        },
        {
            "claim_id": "CLM_AD215Q_LAYERED_MINIMAL_QUERY_LOSS_AND_EXTRAPOLATION_NEGATIVES",
            "theme": "arithmetic",
            "subtheme": "layered_minimization_runtime_loss_and_continuation_nonuniqueness",
            "phase": "AD",
            "requested_experiment": "Test whether finite length-9 archives uniquely determine continuations at `H >= 10`, or whether exact-horizon layered minimal transducers beat the unminimized 1-table teacher in compressed `10^9`-step query wall time across the 5 `AD2.15-Q` benchmark rules (`170, 856, 1334, 2000, 6000`).",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup17a_ad215q_preinspection_derivation.py",
                "llmopt/weightspace/phase_ad_followup18_ad215q_postinspection_verification_and_extensions.py",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad215q_and_ad216q.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad215q_and_ad216q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup18_ad215q_postinspection_verification_and_extensions0.json",
            "assumptions": "Matched grammar-DAG block composition caching with phase-guarded sharing on multi-layer tables vs phase-free sharing on 1-table time-homogeneous machines.",
            "evidence_tier": "CONSTRUCTIVE_COUNTERWITNESS_AND_EMPIRICAL_NEGATIVE",
            "outcome": "FAILED / HONEST NEGATIVES PRESERVED: (1) All `18` discarded length-9 aliases diverge from their kept representative at `H = 10` (`6` more within-group pairs diverge at `H = 11`, plus off-dictionary divergence at `H = 12` after `265,719` identical probes); (2) exact-horizon layered minimal machines (`153..4,031` bytes across transient/periodic layers) lose `10^9`-step query speed (`Q* = None`) to the 1-table teacher on `856, 1334, 2000` (`G1`) and `170, 856, 1334` (`G2, G3`) because phase-dependent layers fragment block-map reuse — motivating `AD2.16-Q` priced retention of redundant states.",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Astra AD2.15-Q + Carbon Grammar Benchmark",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP19_AD216Q_PRICED_REDUNDANT_STATE_REUSE",
            "theme": "arithmetic",
            "subtheme": "priced_live_bit_table_byte_query_tradeoff",
            "phase": "AD",
            "requested_experiment": "Execute `AD2.16-Q` under pre-frozen protocol (`6a3ae224...`, frozen at Commit 1 `0a0b92e9` before unseen questions, horizons, input compressibility regimes, and price schedules): price `live_bits`, `table_bytes`, and `decision + compile + query` microseconds across `R0..R4` (`2,880` unseen decisions), testing when keeping `1..2` extra redundant live bits (`R2`/`R3`) lowers total cost while charging decision overhead and reporting failures.",
            "code_paths": ["llmopt/weightspace/phase_ad_followup19_ad216q_priced_redundant_state_reuse.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad215q_and_ad216q.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad_followup19_ad216q_priced_redundant_state_reuse",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup19_ad216q_priced_redundant_state_reuse0.json",
            "assumptions": "Latency predictor constants calibrated strictly on `32` calibration networks (`H in {9, 64, 512}`, `['final', 'returned']`) and frozen prior to evaluating `64` disjoint unseen networks x `3` unseen questions x `4` unseen horizons (`27..10^6`) x `3` compressibility regimes (`C1..C3`) x `5` price schedules (`P1..P5`).",
            "evidence_tier": "PRE_FROZEN_MULTI_REGIME_HARDWARE_TIMED_BENCHMARK",
            "outcome": "Across `2,880` unseen decisions (`5.993 us` mean charged decision fee, `1.881%` median regret incl. decision fee), hindsight oracle spends `+1..2` extra redundant live bits for a reusable transition rule (`R2/R3`) on `288` episodes (and selects 1-table `R2` at tied bits on `1,324` more), while the frozen selector matches the exact oracle representation on `1,800 / 2,880` (`62.50%`) and beats exact horizon-minbit `R0/R1` on `2,504 / 2,880` (`86.94%`, e.g., Net `3036` `H=10^6`: `5 -> 7` live bits cuts table bytes `291 -> 33 B` and total cost `79,234.9 -> 172.2` = `460x`); SUPERSEDED as a historical model-price ratio by Follow-Up 20A after repairing right-transient serialization (`291 -> 199 B` vs `206 B` physical), implementing phase/transient block-DAG reuse on `R1` + genuine `R0/R3/R4a/R4b` execution (`445.3x/460x -> 4.145x` on Net `3036`, `1.6289x` panel-wide), charging a blind 128-trit stream probe, and clustering across the `576` underlying episodes.",
            "classification": "superseded",
            "historical_replacement": "CLM_AD_FOLLOWUP20_AD216Q_AUDIT_REPAIRS_AND_PRIOR_REPLICATION",
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_OPEN_AD215Q_SIGNED_PATH_MONITOR_ALL_INPUT_1E9_WIDTH",
            "theme": "memory",
            "subtheme": "open_signed_counter_all_input_monitor_widths",
            "phase": "AD",
            "requested_experiment": "Determine the exact all-input minimum live-state width at horizon `H = 10^9` for the three path-monitor objectives (`returned`, `odd`, `110` mismatch trigram) on the `338` mixed-sign counters.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup18_ad215q_postinspection_verification_and_extensions.py",
                "llmopt/weightspace/phase_ad_followup20a_ad216q_audit_repairs_and_catchup.py",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad216q_ad217q_and_ad218q.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad216q_ad217q_and_ad218q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup20a_ad216q_audit_repairs_and_catchup0.json",
            "assumptions": "Strictly separated from Follow-Up 18's closed concrete `338 / 338` signed monitor answers on the single specified morphic word at `H = 10^9`.",
            "evidence_tier": "OPEN_PENDING_SEPARATE_PROOF",
            "outcome": "STILL OPEN: Concrete billion-step monitor outputs on one specified morphic word are verified (`338 / 338`, `48 / 48` C++17 literal checks), whereas the exact all-input suffix-equivalence live-state width at `H = 10^9` for signed path monitors remains open.",
            "classification": "still_open",
            "historical_replacement": None,
            "owner": "Astra + Carbon AD2.15-Q / AD2.17-Q Reconciliation",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP20_AD216Q_AUDIT_REPAIRS_AND_PRIOR_REPLICATION",
            "theme": "memory",
            "subtheme": "repaired_priced_reuse_and_commuting_bijection_conjugacy",
            "phase": "AD",
            "requested_experiment": "Repair all 4 `phase_ad_followup19` audit findings (`100%` unscaled measured `R0/R1(block-DAG)/R2/R3/R4a/R4b` execution, Net `3036` `291 -> 199 B` right-transient fix + physical bit-packed serialization, blind 128-symbol stream probe vs explicit format tag, `576`-episode clustering + fresh `post_inspection` holdout) AND independently replicate `Carbon_AD216Q` (`768` primary + `6` challenges + `512` counters, `1,804 / 1,804` `entries + 8*maps`, Lean 4 commuting-bijection conjugacy + stabilization + `4` invalid-shortcut counterexamples, and Apple Silicon C++17 retiming).",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup20a_ad216q_audit_repairs_and_catchup.py",
                "llmopt/weightspace/phase_ad_followup20b_prior_ad216q_replication.py",
                "scratch/leancheck/PhaseAD216QAndAD217QCoordinateAndFoldingProofs.lean",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad216q_ad217q_and_ad218q.py"],
            "replay_command": "lake --dir scratch/leancheck build PhaseAD216QAndAD217QCoordinateAndFoldingProofs && .venv/bin/pytest tests/test_phase_ad_followup_ad216q_ad217q_and_ad218q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup20b_prior_ad216q_replication0.json",
            "assumptions": "Historical `phase_ad_followup19` receipt preserved untouched; recursive `10^9` speedups explicitly scoped to structured grammars (`0` transfer to literal streams); post-inspection holdout explicitly labeled `post_inspection_fresh_holdout`.",
            "evidence_tier": "LEAN4_KERNEL_AND_100PCT_MEASURED_CPP17_REPLICATION",
            "outcome": "In Follow-Up 20A (`3,456/3,456` measured, `0` scaled/assumed, `2/2` wrong-answer mutations rejected), Net `3036` (`odd`, `10^6`) reproduces `291 -> 199 B` (`[18,15,4,4,2]`) vs `206 B` physical (`169+3+34 B`) and `R1` block-DAG reuse (`2.49 us`) reduces the historical `445.3x/460x` model-price ratio to `4.145x` on Net `3036` and `1.6289x` across `576` episodes (`2,721/2,880` blind-probe wins vs min-bit, `95%` clustered CI `[93.40%, 95.49%]`; `2.1321x` & `2,037/2,160` on fresh `432`-episode post-inspection holdout); in Follow-Up 20B, verified `6,738/6,774` stationary extras (`1,824` @ `9`, `6` @ `10^9`), `1,804/1,804` archived `entries + 8*maps` matches, Apple Silicon C++17 `dev` ratio `5.4028` (`1.4664x` primary `10^9` speedup vs `min`, `1.2291x` vs `raw`, `764/768` final-13 extras, `0/768` extra peak bits, `Q* = 1,035/2,765`), Lean 4 `commuting_perm_fixed_horizon_equivalence` & `identity_letter_stationary_quotient_attains_exact_step_r_width` (`0` `sorry`), `4/4` invalid-shortcut counterexamples, and `11 -> 0 / 518` extra-bit collapse (Counter `226`: `1,283.0 -> 621.5 -> 281.25 ns` at `8` IDs; Counter `420`: `138.92 ns` at `2` IDs).",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Astra AD2.16-Q + Carbon Audit Repair & Lean4/C++17 Replication",
        },
        {
            "claim_id": "CLM_AD216Q_LITERAL_STREAM_NULL_AND_EXTRA_BIT_COLLAPSE",
            "theme": "memory",
            "subtheme": "literal_stream_null_and_coordinate_gauge_extra_bits",
            "phase": "AD",
            "requested_experiment": "Test whether keeping redundant states accelerates literal symbol-by-symbol inputs (`L = 9` and `L = 4,096`), whether a learned selector is required over counting `entries` or a fixed `k1` last-step exception on the `768` primary tasks, or whether the `11` (`6 + 5`) extra-peak-bit counter wins survive a commuting-bijection coordinate change.",
            "code_paths": ["llmopt/weightspace/phase_ad_followup20b_prior_ad216q_replication.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad216q_ad217q_and_ad218q.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad216q_ad217q_and_ad218q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup20b_prior_ad216q_replication0.json",
            "assumptions": "Matched 16-bit C++17 table executor across `768` primary tasks and `518` counter challenges.",
            "evidence_tier": "EMPIRICAL_AND_ALGEBRAIC_NEGATIVE_CONFIRMED",
            "outcome": "FAILED / HONEST NEGATIVES PRESERVED: (1) Literal streaming (`9` and `4,096` symbols) yields `0 / 768` repeated `> 5%` wins (`1.0003x` / `1.0000x` archived; `0` strict wins on Apple Silicon); (2) counting `entries` alone matches `768 / 768` primary choices and fixed `k1` comes within `0.89%..1.24%` of the learned selector; (3) all `11` (`6 + 5`) apparent extra-peak-bit wins disappear (`0 / 518` extra peak bits) once commuting-bijection coordinates `J(x) = V^-1 o T(x)` are added.",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Astra AD2.16-Q + Carbon Apple Silicon Replication",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP21_AD217Q_ANONYMOUS_WIDTH_W_FOLDING_AND_EXCLUSIONS",
            "theme": "memory",
            "subtheme": "anonymous_stationary_width_w_folding_and_exclusion_certificates",
            "phase": "AD",
            "requested_experiment": "Freeze a clean-room anonymous width-`W` stationary folding solver & Lean 4 exclusion/paired-table lemmas (`671a49ef`) strictly before unpacking `AD2.17-Q` sources; then independently verify all `7,798` `AD2.17-Q` cases (`6,978` baseline, `537` initial reductions, `13` repairs, `270` exclusions = `131` equality-signature + `126` output-conflict + `13` complete alignment searches), `35` power-of-two crossings, `128` paired-table certificates, `final13` completeness up to `S_W` relabeling, Apple Silicon C++17 `550`-reduction speedups, and all `7` mandatory mutation tests.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup21a_ad217q_preinspection_anonymous_folding.py",
                "llmopt/weightspace/phase_ad_followup21b_ad217q_full_audit_and_replay.py",
                "scratch/leancheck/PhaseAD216QAndAD217QCoordinateAndFoldingProofs.lean",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad216q_ad217q_and_ad218q.py"],
            "replay_command": "lake --dir scratch/leancheck build PhaseAD216QAndAD217QCoordinateAndFoldingProofs && .venv/bin/pytest tests/test_phase_ad_followup_ad216q_ad217q_and_ad218q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup21b_ad217q_full_audit_and_replay0.json",
            "assumptions": "Pure anonymous `(T_anon, start=0, Y_anon, H=10^9)` input with zero descriptors, counter formulas, commutation tests, or inverse hints; Commit 1 (`671a49ef`) frozen before opening `AD2.17-Q` sources; two-symbol (`9`-ary) table size and serial buffering accounted separately.",
            "evidence_tier": "PRE_INSPECTION_FROZEN_LEAN4_KERNEL_AND_EXHAUSTIVE_ALIGNMENT_VERIFIED",
            "outcome": "Pre-inspection Commit-1 solver (`671a49ef`, `bb9a668b...`) solved `6,774/6,774` bounded rules (`185` reductions) and `512/512` counters (`245` reductions) on Pass 1 and agreed on `7,798 / 7,798` `AD2.17-Q` cases (`550 / 550` reductions found without post-hoc repair, `0` contradictions with `270` exclusions); verified `6,978` baseline + `537` initial (`338` idle columns) + `13` repairs (`13` idle -> `351` idle; `118/120` `clock` wins without idle column) + `270` exclusions (`131` row-equality + `126` output-conflict + `13` complete alignment searches), `35` power-of-two exclusions, `128` 9-ary paired certificates, `final13` surjectivity & 2-way enumerator parity (`1` unique interior alignment x `W` colliding start states on all `13`), Lean 4 `full_width_step_incompatible_signature_excludes` / `stationary_output_collision_impossibility` / `two_adjacent_table_even_horizon_equivalence` (`0` `sorry`), `1.9001x` Apple Silicon C++17 geomean speedup across `550` reductions (`549/550` faster, `495/550` `>5%`), and `7/7` mandatory mutations rejected.",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Astra AD2.17-Q + Carbon Pre-Inspection Freeze & Lean4/C++17 Audit",
        },
        {
            "claim_id": "CLM_AD217Q_RANDOM_PREVIOUS_ALTERNATE_1SYMBOL_EXCLUSION_NEGATIVES",
            "theme": "memory",
            "subtheme": "width_w_one_symbol_impossibility_and_low_query_search_nulls",
            "phase": "AD",
            "requested_experiment": "Test whether anonymous width-`W` 1-symbol stationary folding improves fresh random ternary graphs (`128`), previous-step readouts (`128`), or alternating transition controls (`128`), or whether folding search pays off at low query reuse (`Q <= 100..1,000`).",
            "code_paths": ["llmopt/weightspace/phase_ad_followup21b_ad217q_full_audit_and_replay.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad216q_ad217q_and_ad218q.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad216q_ad217q_and_ad218q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup21b_ad217q_full_audit_and_replay0.json",
            "assumptions": "Single time-homogeneous 1-symbol transition table of capacity `W` at `H = 10^9`.",
            "evidence_tier": "CERTIFIED_IMPOSSIBILITY_AND_EMPIRICAL_NEGATIVE",
            "outcome": "FAILED / HONEST NEGATIVES PRESERVED: `0 / 128` reductions on fresh `random` graphs (`121` already at `W`, `7` certified excluded), `0 / 128` on `previous` (`1` at `W`, `127` certified excluded), and `0 / 128` 1-symbol width-`W` tables on `alternate` (`128` certified excluded; `35 / 270` exclusions sit at `W = 2^m` forcing an extra physical ID bit for any `>= W + 1` 1-symbol table), while at `Q <= 100..1,000` search fees exceed per-query savings.",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Astra AD2.17-Q + Carbon Verification",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP22_AD218Q_ADAPTIVE_W_PLUS_K_AND_CHECKABLE_ABSTENTION",
            "theme": "memory",
            "subtheme": "w_plus_k_width_relaxation_and_certificate_gated_abstention",
            "phase": "AD",
            "requested_experiment": "Execute `AD2.18-Q` under Commit-1 frozen protocol (`cd0a0f29...`): test `W + 1` through smallest useful 1-symbol stationary width across all `270` `AD2.17-Q` exclusions, and evaluate the 4-part budgeted architecture (`CandidateGenerator -> ExactVerifier -> BudgetedCostSelector -> ReusableExecutor`) across `320` unseen nonperiodic, sparse-delayed, arbitrary-literal, and recursive-monitor tasks against `B1` ordinary minimization, `B2` always-pairs (charging 2-symbol buffering & 9-ary tables), `B3` fixed `k1`, and `B4` unbudgeted search while requiring checkable certificates for every abstention.",
            "code_paths": ["llmopt/weightspace/phase_ad_followup22_ad218q_adaptive_width_and_abstention.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad216q_ad217q_and_ad218q.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad_followup22_ad218q_adaptive_width_and_abstention",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup22_ad218q_adaptive_width_and_abstention0.json",
            "assumptions": "Historical initial AD2.18-Q run: U1 special branch skipped B1/B3 tie counters (111->191/320, 109->189/320) and used modeled +450 us / 1.15x B4 pricing (97.65% of B4 gap), and treated bounded 1..16 period / 128-trit prefix screens as global exclusion certificates.",
            "evidence_tier": "SUPERSEDED_BY_FOLLOWUP23B_EQUAL_EXECUTION_AND_SCOPED_CERTS",
            "outcome": "SUPERSEDED by Follow-Up 23B (`CLM_AD_FOLLOWUP23B_AD218Q_AUDIT_REPAIRS_AND_SCOPED_CERTS`); historical receipt preserved immutable (`45dd46ea...`), including `128 / 128` alternating `2W` impossibility, `3 / 8` `clock` `W+1`/`W+2` collapses, `-39.92%` `U4` saving vs `B1`, and honest `-1.09%` aggregate gap vs `B3_fixed_k1`.",
            "classification": "superseded",
            "historical_replacement": "CLM_AD_FOLLOWUP23B_AD218Q_AUDIT_REPAIRS_AND_SCOPED_CERTS",
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_Q3A_BINARY_ONE_THIRD_AND_CLOCK_UPPER_LEAN",
            "theme": "mathematical_widths",
            "subtheme": "fixed_length_timed_vs_clockless_automaton_bounds",
            "phase": "AD",
            "requested_experiment": "Independently verify the standalone Lean 4 fixed-width Thue-Morse cube-free `(N + 1) <= 3 * m` lower bound and `(N + 1) * w` clock simulation upper bound (`ClockWidth.lean`), incorporate the surjective alphabet-projection equivalence bridge (`AlphabetProjection.lean`), and prove the abstract deterministic stable-incidence charging & stage-averaging lemmas (`ClockWidthStableCharging.lean`) separating deterministic §3b combinatorics from schedule existence.",
            "code_paths": [
                "scratch/leancheck/ClockWidth.lean",
                "scratch/leancheck/AlphabetProjection.lean",
                "scratch/leancheck/ClockWidthStableCharging.lean",
                "llmopt/weightspace/phase_ad_followup23a_question3b_alphabet_repair_and_audit.py",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad218q_repairs_3b_and_ad219q.py"],
            "replay_command": "lake --dir scratch/leancheck build ClockWidth AlphabetProjection ClockWidthStableCharging && .venv/bin/pytest tests/test_phase_ad_followup_ad218q_repairs_3b_and_ad219q.py",
            "receipt_path": "logs/research_2026_12_24ad_19q/phase_ad_followup23a_question3b_alphabet_repair_and_audit0.json",
            "assumptions": "Fixed positive input length `N`, left-to-right single-pass Boolean readout, `w >= 2`; alphabet extension uses surjective projection `pi : Sigma -> Bool` with right inverse `e : Bool -> Sigma` (`0` `sorry`, standard Lean axioms `[propext, Classical.choice, Quot.sound]` only).",
            "evidence_tier": "LEAN4_KERNEL_UNCONDITIONAL",
            "outcome": "Verified `ClockWidth.questionThree` and `ClockWidth.billion` plus `AlphabetProjection.timedBudget/fixedBudget/extendedWitness` under both Lean 4.19.0 and Lean 4.33.0-rc2, proved `ClockWidthCharging.total_stable_incidences_lower_bound`, `exists_transition_more_than_half_stable`, `stable_incidence_charging_bound`, and `deterministic_multiplicity_width_lower_bound` (`0` `sorry`), and locked finite residual regressions `(2,7), (4,8), (8,9), (16,10)` showing aliasing preserves width `w` while §3a rejection inflates saturated cuts to `w + 1`.",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Astra ClockWidth/AlphabetProjection + Carbon Adversarial Review & Stable-Charging Lean Proof",
        },
        {
            "claim_id": "CLM_Q3A_THUE_MORSE_ONE_HALF_PRIOR_WORK_NOT_IN_LEAN",
            "theme": "mathematical_widths",
            "subtheme": "fixed_length_automatic_complexity_literature_bound",
            "phase": "AD",
            "requested_experiment": "Track the sharper `floor(N / 2)` deterministic automatic-complexity lower bound on binary overlap-free / Thue-Morse prefixes (Shallit & Wang 2001; Hyde & Kjos-Hanssen 2015) separately from our Lean `ceil((N + 1) / 3)` cube-free formalization.",
            "code_paths": ["llmopt/weightspace/phase_ad_followup23a_question3b_alphabet_repair_and_audit.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad218q_repairs_3b_and_ad219q.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad218q_repairs_3b_and_ad219q.py",
            "receipt_path": "logs/research_2026_12_24ad_19q/phase_ad_followup23a_question3b_alphabet_repair_and_audit0.json",
            "assumptions": "Published prior literature theorem using overlap-freeness beyond cube-freeness; NOT formalized in `ClockWidth.lean`.",
            "evidence_tier": "PRIOR_PUBLISHED_LITERATURE_NOT_FORMALIZED_IN_REPO",
            "outcome": "STILL OPEN FOR REPO LEAN FORMALIZATION: explicitly tracked as prior work (Shallit & Wang 2001; Hyde & Kjos-Hanssen 2015) and excluded from `ClockWidth.lean` claims.",
            "classification": "still_open",
            "historical_replacement": None,
            "owner": "Prior Literature Tracking Fence",
        },
        {
            "claim_id": "CLM_Q3B_JOINT_WIDTH_LENGTH_ASYMPTOTIC_HAND_PROOF",
            "theme": "mathematical_widths",
            "subtheme": "joint_width_length_clock_vs_fixed_table_separation",
            "phase": "AD",
            "requested_experiment": "Track the joint width-and-length asymptotic formula `M(w, N) = Theta_a(sum_{t=0}^N min(w, a^t, 2^(a^(N-t))))` (`Seven_Questions.md` §3b + `Section_3b_Repair.md`, including alphabet projection `pi : Sigma -> {0,1}`, `b = 16` schedule floor `51,544` at `c = 3` / `41,768` at `c = 1`, and finite-tail convergence `53/32 -> 1.5` at `N = 2^k + k + 1`) strictly as a reviewed hand proof until probabilistic schedule existence and the full joint sum are formalized in Lean 4.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup23a_question3b_alphabet_repair_and_audit.py",
                "scratch/leancheck/AlphabetProjection.lean",
                "scratch/leancheck/ClockWidthStableCharging.lean",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad218q_repairs_3b_and_ad219q.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad218q_repairs_3b_and_ad219q.py",
            "receipt_path": "logs/research_2026_12_24ad_19q/phase_ad_followup23a_question3b_alphabet_repair_and_audit0.json",
            "assumptions": "Fixed alphabet size `a >= 2`, `w >= 2`, `N >= 1`, labeled fixed-table count `m^(a*m) * 2^m`, zero priority claim pending full literature review.",
            "evidence_tier": "REVIEWED_HAND_ARGUMENT_WITH_LEAN_SUBLEMMAS",
            "outcome": "STILL OPEN FOR FULL LEAN FORMALIZATION: hand proof survived adversarial review after replacing §3a rejection with surjective alphabet aliasing `pi : Sigma -> {0,1}` and recording exact numerical cutoffs (`51,544` at `c = 3`, `53/32 -> 1.5`); alphabet projection and deterministic stable-incidence charging are proved in Lean 4, while probabilistic schedule existence and full joint asymptotics remain a reviewed hand argument.",
            "classification": "still_open",
            "historical_replacement": None,
            "owner": "Astra Hand Proof + Carbon Adversarial Review (Full Lean Pending)",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP23B_AD218Q_AUDIT_REPAIRS_AND_SCOPED_CERTS",
            "theme": "memory",
            "subtheme": "assert_free_scoped_width_exclusion_and_equal_arm_execution",
            "phase": "AD",
            "requested_experiment": "Repair all 5 `AD2.18-Q` source-audit findings (`Carbon_AD219Q_Relay.md`) without mutating historical `phase_ad_followup22` receipts: derive `strict_wins + exact_ties + strict_losses == N` from per-case records, eliminate `U1` task-flag dispatch and `+450 us / 1.15x` modeled `B4` penalties with equal independent execution and separate `measured` vs `modeled` columns, separate `bounded_screening_decision`s (`audit18.py` period-17 and period-128 screens) from `scoped_mathematical_exclusion_certificate`s (`excludes_W_only`, `'unknown'` on exhausted bounded search), enforce verified `W`-exclusion preconditions before `W_stat = W + 1` with recomputed teacher `W` binding, and eliminate removable Python `assert`s (`python -O` safe).",
            "code_paths": ["llmopt/weightspace/phase_ad_followup23b_ad218q_audit_repairs.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad218q_repairs_3b_and_ad219q.py"],
            "replay_command": ".venv/bin/python -O -m llmopt.weightspace.phase_ad_followup23b_ad218q_audit_repairs && .venv/bin/pytest tests/test_phase_ad_followup_ad218q_repairs_3b_and_ad219q.py",
            "receipt_path": "logs/research_2026_12_24ad_19q/phase_ad_followup23b_ad218q_audit_repairs0.json",
            "assumptions": "Zero Python `assert` statements in verifiers (`python -O` invariant); `output_conflict` and `incompatible_equality_signature` at `W` exclude `[W]` only; `adjacent_W_stat_equals_W_plus_1` requires a verified width-`W` subcertificate.",
            "evidence_tier": "ASSERT_FREE_SCOPED_VERIFIER_AND_EQUAL_ARM_MEASURED_RUNTIME",
            "outcome": "Reconciled historical `111 -> 191 / 320` (`B1`) and `109 -> 189 / 320` (`B3`) ties and `97.6453%` `U1` share of historical `B4` gap (`0.1412%` on `U2-U4`), verified `audit18.py` period-17 & period-128 screens pass ONLY as `bounded_screening_decision`s and fail closed as exclusion certificates, enforced `strict_wins + exact_ties + strict_losses == N` across all 320 per-case records, and measured independent equal-execution savings (`+4.086%` measured / `+5.302%` modeled vs real 2,048-layer `B4`, `+0.702%` vs `B1`, `+16.12%` vs `B2`, and honest `-3.312%` overall vs `B3_fixed_k1` / `-0.508%` modeled vs `B4` on `U2-U4`).",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP24_AD219Q_PROTOTYPE_PRODUCER_REVERSAL_AND_SEALED_HOLDOUT",
            "theme": "memory",
            "subtheme": "observation_conditioned_state_forgetting_and_producer_ownership",
            "phase": "AD",
            "requested_experiment": "Freeze the 3-piece `AD2.19-Q` assert-free prototype (`Reference + 2-history counterexample witness`, `5-family Search + exposed-dev pre-eval ranker`, `7-mutation Verifier + checkpoint sync recovery + typed llmopt.verifier_boundary.v1 fixtures`) and behavior-deduplicated `WL1`, `WL2`, `WL6`, + sealed `WL_SEALED_ResettingBlockAutomata` protocol in Commit 1 (`c49ded11`) BEFORE scoring; then replicate `AD219Q_Replay.zip` (`248` tasks / `172` behaviors, `744` certs, `1,488` mutations, `42`-case C++17 producer-ownership reversal extended with `fused_producer_and_readout`) and evaluate all frozen & sealed panels across `Q in {1, 10, 1000, 100000}`.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup24a_ad219q_prototype_and_generator_freeze.py",
                "llmopt/weightspace/phase_ad_followup24b_ad219q_evaluation_and_cpp_benchmarks.py",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad218q_repairs_3b_and_ad219q.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad218q_repairs_3b_and_ad219q.py",
            "receipt_path": "logs/research_2026_12_24ad_19q/phase_ad_followup24b_ad219q_evaluation_and_cpp_benchmarks0.json",
            "assumptions": "Commit 1 (`c49ded11`, `43e38b8a...`) frozen prior to fresh/sealed scoring (`post_freeze_retuning_performed: false`); `248` packet tasks treated strictly as `EXPOSED_DEV`; `0` canonical behavior overlap on `WL_SEALED`; sibling `../axiom` untouched (`native_axiom_controller_verifier_status: pending`).",
            "evidence_tier": "PRE_FROZEN_ASSERT_FREE_VERIFIED_AND_CPP17_BENCHMARKED",
            "outcome": "SUPERSEDED by `CLM_AD_FOLLOWUP25_AD219Q_SUPERSEDING_CORRECTIONS_AND_BLIND_SPAN` (original `43e38b8a...` and `01d60a42...` receipts retained untouched): `24a -> 24b` froze metadata/seed-prefix only (`WEAK_METADATA_ONLY_FREEZE_OPEN_GENERATOR_BODY`), `(acc + [acc>=2]) % 3 == acc & 1` made `24/24` reset tasks memoryless via exposed bits, `Q=100,000` totals were single-stream arithmetic projections omitting compile/packing/guards, and `2026-12-24-1` prose had manual transcription drift corrected programmatically in Follow-Up 25/27.",
            "classification": "superseded",
            "historical_replacement": "CLM_AD_FOLLOWUP25_AD219Q_SUPERSEDING_CORRECTIONS_AND_BLIND_SPAN",
            "owner": "Astra AD2.19-Q Pilot + Carbon Pre-Frozen Prototype & Sealed Evaluation",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP25_AD219Q_SUPERSEDING_CORRECTIONS_AND_BLIND_SPAN",
            "theme": "memory",
            "subtheme": "receipt_bound_handoff_separated_projection_host_integration_and_blind_span",
            "phase": "AD",
            "requested_experiment": "Reconcile `796f24cf` (`24a/24b`) programmatically from JSON receipts (`WL6` `16` tasks / `9` behaviors / `48->11` bits / `8,283.179 ms`; `WL1_external_clock` `90->40` bits / `1,122.229 s` local; `WL2` `71->39` bits / `1,195.678 s` local; `148/146/0` as `price in {1,6,40}` sweeps; `0.3707/3.0429 ns` 42-case `p95`), separate single-stream C++17 measurements (`N=21` nearest-rank `p95 = s[19]`) and directly timed `Q=64` runs from `Q=100,000` projections, separate `_exogenous_signals(T)` discovery from pre-supplied-`O` synthesis and `array<int,4>`/`array<int,5>` live storage, time real captured Python-lexer and CSR-BFS host integration including the delayed `WL6` fallback arm, freeze `WL_BLIND_SPAN_36` source+digests (`fb535bf4...`) before ranker evaluation, and quantify 5-component + zero-delay recovery scope.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup25a_ad219q_review_repairs_and_blind_span_freeze.py",
                "llmopt/weightspace/phase_ad_followup25b_ad219q_corrected_benchmarks_and_host_recovery.py",
                "llmopt/weightspace/phase_ad_followup27_receipt_bound_handoff_generator.py",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad219q_corrections_ad221q_and_ad222q.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad219q_corrections_ad221q_and_ad222q.py",
            "receipt_path": "logs/research_2026_12_24ad_21q/phase_ad_followup25b_ad219q_corrected_benchmarks_and_host_recovery0.json",
            "assumptions": "Original `24a`/`24b` receipts preserved untouched; Commit 1 (`add5b7e9`) froze `WL_BLIND_SPAN_36` generator source & split digests strictly before scoring (`STRONG_SOURCE_AND_SPLIT_DIGEST_FREEZE`); `rolling_poly_xor_digest8` scoped strictly as a non-universal 8-bit check; `native_axiom_controller_verifier_status: pending`.",
            "evidence_tier": "STRONG_SOURCE_DIGEST_FROZEN_CPP17_MEASURED_AND_RECEIPT_GENERATED",
            "outcome": "Verified all 5 numerical corrections and programmatic receipt-to-handoff parity (`0` drift); quantified packed break-even shifts once `clang++ -O3` compile + live bit-bus packing + 8-bit rolling digest guard are charged (`WL6` `10,852 -> 40,303` streams, `WL_SEALED` `7,336 -> 15,876` streams); timed captured 65,536-byte repository Python lexer integration (`0.8068 ns` host-only, `0.8380 ns` integrated supplied readout vs `0.9473 ns` duplicate tracker, `1.1724 ns` delayed 1-step metadata fallback catching skew at tick `32,853` with `0` errors) and CSR-BFS integration; confirmed `12/12/12` realized strata on `WL_BLIND_SPAN_36` (`cheapest_first` `4.6912%` regret / `24/36` optima vs `pre_eval_ranker` `6.7975%` / `13/36`); and quantified 5-component recovery across `900` schedules plus zero-delay 1-bit parity (`0` single-flip errors, `630` late-skew errors) and an explicit 2-fault `[0, 6]` `digest8 == 223` collision witness.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP26_AD221Q_BLIND_AND_EXACT_REPLAY_PAIR_VERIFIER_AND_LEAN4_PULSE_NECESSITY",
            "theme": "memory",
            "subtheme": "blind_observation_drift_monitoring_and_lean4_pulse_classification",
            "phase": "AD",
            "requested_experiment": "Execute blind `AD2.21-Q` replication from `protocol.md` and `controller.txt` alone in Commit 1 (`add5b7e9`) BEFORE opening `AD221Q_Replay.zip` results/scripts/Lean files; afterward run bundled replay, separate exact/learned monitors from offline selected question (`mask = 240`) and post-test isolated-pulse diagnostic (`3 / 128` questions), independently implement a pair-of-worlds verifier covering 6 boundary/mutation tests, and verify `Recovery.lean`, `Warning.lean`, plus full 256-question isolated-pulse necessity (`IsolatedPulseNecessity.lean`) under Lean `4.19.0` and `4.33.0-rc2`.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup26a_ad221q_and_ad222q_blind_freeze.py",
                "llmopt/weightspace/phase_ad_followup26b_ad221q_pair_verifier_and_ad222q_study.py",
                "scratch/leancheck/Recovery.lean",
                "scratch/leancheck/Warning.lean",
                "scratch/leancheck/IsolatedPulseNecessity.lean",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad219q_corrections_ad221q_and_ad222q.py"],
            "replay_command": "lake --dir scratch/leancheck build Recovery Warning IsolatedPulseNecessity && .venv/bin/pytest tests/test_phase_ad_followup_ad219q_corrections_ad221q_and_ad222q.py",
            "receipt_path": "logs/research_2026_12_24ad_21q/phase_ad_followup26b_ad221q_pair_verifier_and_ad222q_study0.json",
            "assumptions": "Synthetic streams only; no claim of wall-time acceleration or native Axiom verification; blind Commit 1 (`add5b7e9`) separated from post-unsealing exact replay, offline selected question (`mask=240`), and post-test isolated-pulse theorem.",
            "evidence_tier": "BLIND_COMMIT_LOCKED_AND_DUAL_LEAN4_KERNEL_VERIFIED",
            "outcome": "Blind Commit 1 independently recovered `k = 5`, `18` exact causal belief states, and `0` nominal product errors (`22` states); post-reveal clean-room replay matched `59`-state learned vs `18`-state exact monitors across `4,224,000` ticks (`8,285` early / `3,526` veto / `1,596` late / `3,999` silent / `474` harmless / `321,917` residual wrong bits / `1,430,747` fallback calls; `K=2` residuals `[3213, 1249, 1179]`), offline `mask = 240` (`next`, missing `944/2,000` pulses), Carbon 30-clock transfer (`16` early, `40` veto, `4` safe), and `6 / 6` pair-of-worlds tests (`startup [0,0]`, `erasure 8`, `stale`, `remerge`, `accept_all`, `off_by_one`), while `IsolatedPulseNecessity.lean` (`0` `sorry` in Lean `4.19.0` & `4.33.0-rc2`) proved `deadlineGuarantee_iff_isAllowedThree` (`{x^y, y^z, x^y^z}` up to complement) and `noQuestionGuaranteesStrictEarlyWarning` across all `256` questions.",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Astra AD2.21-Q + Carbon Blind Freeze, Pair Verifier, & Lean 4 Pulse Necessity",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP26_AD222Q_ANONYMOUS_COUNTEREXAMPLE_QUESTION_DISCOVERY",
            "theme": "memory",
            "subtheme": "counterexample_guided_unnamed_sensor_question_discovery",
            "phase": "AD",
            "requested_experiment": "Under Commit-1 frozen protocol (`add5b7e9`, `0` named `'parity'` features, `true_output` excluded from default features with direct-output shortcut scanning), test whether disagreeing explanation pairs `(w_a, w_b)` teach unnamed sensor questions across static, alternating, belief-conditioned adaptive, and abstaining policies at equal trusted bandwidth (`6` cost components + fresh permuted-latent generators).",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup26a_ad221q_and_ad222q_blind_freeze.py",
                "llmopt/weightspace/phase_ad_followup26b_ad221q_pair_verifier_and_ad222q_study.py",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad219q_corrections_ad221q_and_ad222q.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad219q_corrections_ad221q_and_ad222q.py",
            "receipt_path": "logs/research_2026_12_24ad_21q/phase_ad_followup26b_ad221q_pair_verifier_and_ad222q_study0.json",
            "assumptions": "Historical `26a`/`26b` receipts preserved immutable: `F1` in `26a` was the static 3D hypercube `Q_3` single-bit-flip conflict task (`1` unique bipartition `{0x69, 0x96}`, distinct from the temporal two-packet pulse), and `_cegis_learn_unnamed_static_question` sorted `(f_wp, cex_unres, m)` by full-world score first (`[0, 105]` in `1` round, valid only as an oracle baseline).",
            "evidence_tier": "SUPERSEDED_PROPOSER_ISOLATION_AND_TASK_LABELING",
            "outcome": "SUPERSEDED by `CLM_AD_FOLLOWUP28_AD222Q_REPAIRS_TEMPORAL_CEGIS_AND_LEAN4_STRICT_BRIDGE` (historical `d2bd391d...` and `610b4027...` receipts preserved untouched): separated `F1_StaticCube3_SingleBitFlipConflict` (`7`-round pure counterexample path `[0, 1, 2, 6, 9, 22, 41, 105]`) from `TemporalTwoPacketPulse_EvenTickProbe` (`3` partitions `{x^y, y^z, x^y^z}`), isolated `propose_from_clauses_only` behind an unreported-world canary test, and replaced repeated-witness stopping with exact accumulated-clause `UNSAT`.",
            "classification": "superseded",
            "historical_replacement": "CLM_AD_FOLLOWUP28_AD222Q_REPAIRS_TEMPORAL_CEGIS_AND_LEAN4_STRICT_BRIDGE",
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP28_AD222Q_REPAIRS_TEMPORAL_CEGIS_AND_LEAN4_STRICT_BRIDGE",
            "theme": "memory",
            "subtheme": "isolated_temporal_cegis_response_minima_and_lean4_full_history_bridge",
            "phase": "AD",
            "requested_experiment": "Repair `718c1057` (`26a/26b`) static-cube vs temporal-pulse labeling, full-world proposer leakage (`[0, 105]` `1` round vs `[0, 1, 2, 6, 9, 22, 41, 105]` `7` rounds), and infeasible `UNSAT` certification; freeze an independent temporal two-packet-pulse CEGIS implementation in Commit 1 (`3fb0aef8`) before opening `AD222Q_Replay.zip` scripts/findings/`Strict.lean`; replicate all `256` shuffles (`41000..41255`), `K = 2..6` `K / 2` & `K^2 / 3` minima, and `K = 2..10` `[0, 2, 1, 0]` transfer; and formalize the stream-to-local reduction bridging `Strict.lean` to full infinite histories in Lean 4 (`4.19.0` & `4.33.0-rc2`).",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup28a_ad222q_repairs_and_temporal_cegis_freeze.py",
                "llmopt/weightspace/phase_ad_followup28b_ad222q_comparison_assumptions_and_scale.py",
                "llmopt/weightspace/phase_ad_followup30_receipt_bound_handoff_ad222q_ad223q.py",
                "scratch/leancheck/Strict.lean",
                "scratch/leancheck/StrictHistoryBridge.lean",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad222q_and_ad223q.py"],
            "replay_command": "lake --dir scratch/leancheck build Strict StrictHistoryBridge && .venv/bin/python -O -m pytest tests/test_phase_ad_followup_ad222q_and_ad223q.py",
            "receipt_path": "logs/research_2026_12_25ad_22q/phase_ad_followup28b_ad222q_comparison_assumptions_and_scale0.json",
            "assumptions": "Clean reset `(zero, zero)`, even-tick query clock, synchronized public packet, `>= 2` clean packets between nominal faults, and extra supplied 3-field coordinate alignments + equality tests for the compact `[0, 2, 1, 0]` transfer; `propose_from_clauses_only` sees zero world tables or hidden labels.",
            "evidence_tier": "PRECOMPARISON_COMMIT_LOCKED_AND_DUAL_LEAN4_KERNEL_VERIFIED",
            "outcome": "Pre-unseal Commit 1 (`3fb0aef8`) independently recovered `{x^y, y^z, x^y^z}` across `256 / 256` shuffles (`8` refutations + `3` certified = `11` verifier calls on seed `41000`) and exact `K / 2` (deadline) & `K^2 / 3` (strict lead) minima for `K = 2, 3`; post-unseal replay matched `AD222Q_Replay` (`Counter({8: 138, 9: 26, 10: 32, 11: 60})`, `[128, 96, 48, 24, 12, 10, 5, 4, 3]`, `K = 2..6` minima, and `[0, 2, 1, 0]` across `K = 2..10` up to `18,200` pair states / `2,810,000` transitions), re-audited `F1..F5` under zero-leakage clause `UNSAT`, and proved `strictLeadFullHistory_iff_separates` over arbitrary `A : Type` in Lean `4.19.0` (`-DwarningAsError=true`) and `4.33.0-rc2` (`0` `sorry`).",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Astra AD2.22-Q + Carbon Pre-Comparison CEGIS & Lean 4 Full-History Bridge",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP29_AD223Q_ANONYMOUS_FACTORIZATION_AND_6TERM_ECONOMICS",
            "theme": "memory",
            "subtheme": "anonymous_debruijn_token_factorization_and_return_path_economics",
            "phase": "AD",
            "requested_experiment": "Remove supplied field alignment in `AD2.23-Q`: freeze `infer_anonymous_token_factorization` (`4c9f07a5...`) in Commit 1 (`3fb0aef8`) before testing fresh alphabets (`K = 3, 4`), non-product tokenizations, missing symbols, shifted tick phases, one-sided feedback, observation reply delays (`Delta in {0, 1, 2}`), 4-way baselines, coordinate-automorphism contradictions, and separated 6-component economics.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup29a_ad223q_anonymous_factorization_freeze.py",
                "llmopt/weightspace/phase_ad_followup29b_ad223q_postfreeze_evaluation_and_economics.py",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad222q_and_ad223q.py"],
            "replay_command": ".venv/bin/python -O -m llmopt.weightspace.phase_ad_followup29b_ad223q_postfreeze_evaluation_and_economics && .venv/bin/python -O -m pytest tests/test_phase_ad_followup_ad222q_and_ad223q.py",
            "receipt_path": "logs/research_2026_12_25ad_22q/phase_ad_followup29b_ad223q_postfreeze_evaluation_and_economics0.json",
            "assumptions": "Solver frozen prior to `K = 3, 4` and stress regimes; mathematical response alphabet `r` kept strictly separate from 6-component measured wire/compute economics.",
            "evidence_tier": "PRE_FROZEN_SOLVER_EXACT_PAIR_PRODUCT_AND_6TERM_PRICED",
            "outcome": "Recovered exact 3-field de Bruijn coordinates from anonymous clean transitions alone across `16 / 16` shuffles at `K = 3` (`27` tokens, `0.095 ms` setup, `2` automorphisms `= Aut(Z_3)`) and `16 / 16` at `K = 4` (`64` tokens, `0.178 ms` setup + `1.628 ms` verify, `1` verifier call vs `400` calls / `4,647.97 ms` uncertified for unfactorized scratch CEGIS and `0 / 64` random rules), verified announced odd-tick phase transfer, abstained fail-closed with concrete witnesses on all non-product (`7`-token quotient, `8`-token degree-skew, `8`-token `2`-regular circulant) and missing-symbol graphs, and quantified the 6-component return-path cost.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD222Q_AD223Q_FIVE_ASSUMPTION_BREAKS_DELAY_AND_AUTOMORPHISM_NEGATIVES",
            "theme": "memory",
            "subtheme": "temporal_assumption_failures_delay_collapse_and_z4_automorphism_clash",
            "phase": "AD",
            "requested_experiment": "Test whether `AD2.22-Q` / `AD2.23-Q` strict-lead and deadline guarantees survive breaking `reset`, `field_alignment`, `clock`, `synchronization`, or `permit_one_nominal_fault`, whether one-sided feedback or reply delays `Delta in {1, 2}` preserve early/deadline warning, whether `Z_4` linear sum `(y + z) mod 4` is invariant across anonymous `K = 4` shift-graph automorphisms, or whether `r = 3` `[0, 2, 1, 0]` beats `r = K^2` static `(y, z)` in wire bits when the producer lacks the public bus.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup28b_ad222q_comparison_assumptions_and_scale.py",
                "llmopt/weightspace/phase_ad_followup29b_ad223q_postfreeze_evaluation_and_economics.py",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad222q_and_ad223q.py"],
            "replay_command": ".venv/bin/python -O -m pytest tests/test_phase_ad_followup_ad222q_and_ad223q.py",
            "receipt_path": "logs/research_2026_12_25ad_22q/phase_ad_followup29b_ad223q_postfreeze_evaluation_and_economics0.json",
            "assumptions": "Constructive finite trace and pair-product closure counterexamples.",
            "evidence_tier": "CONSTRUCTIVE_MINIMAL_TRACE_AND_AUTOMORPHISM_NEGATIVES",
            "outcome": "FAILED / HONEST NEGATIVES & BOUNDARIES PRESERVED: (1) Minimal `1..4`-tick traces break all 5 assumptions (`reset` `1/2` ticks, `field_alignment` `2/3` ticks, `clock` `2/4` ticks, `synchronization` `3` ticks, `permit_one_nominal_fault` `1/3/2` ticks); (2) one-sided feedback collapses (`nominal_only` `0%` pulse detection, `pulse_only` `100%` single-fault false alarms), `(x + y) mod 3` fails deadline at `Delta = 1` (`3` ticks), no `r <= 27` achieves strict lead at `Delta = 1`, and no `r <= 27` meets deadline at `Delta = 2` (`4` ticks); (3) at `K = 4`, `|S_3| = 6 > |Aut(Z_4)| = 2` splits `(y + z) mod 4` into `3` contradictory partitions across indistinguishable coordinate systems; (4) when the producer lacks the public report, `r = 3` `[0, 2, 1, 0]` costs `2x` MORE wire bits at `K = 4` (`768` vs `384` bits/episode) due to `576` consumer->producer return-path bits.",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Astra AD2.22-Q + Carbon Assumption/Automorphism/Economics Audit",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP31_AD223Q_COMPARISON_BOUNDARY_HITTING_SET_AND_LEAN4_OVERLAP",
            "theme": "memory",
            "subtheme": "counterexample_history_overlap_factorization_and_arbitrary_length_lean4",
            "phase": "AD",
            "requested_experiment": "Replicate `AD223Q_Replay.zip` (`256` historical seeds, `12` observed + `4` held-back edges, `40,320` binary enumeration + `A/D` verdict ambiguity, `288 + 120` equivalence-query graphs, and `27` fresh transfer episodes across `K = 2..10`), instrument the true-history-only boundary, check whether single sides force a code under a stronger `20,160`-class learner, recheck the `6`-edge minimum with an independent algorithm, charge 6 transfer cost components vs equal-observation unselected clean samples, and extend `Overlap.lean` to arbitrary word length under an explicit partial-connectivity condition in Lean 4 (`4.19.0` & `4.33.0-rc2`).",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup31_ad223q_comparison_and_audit.py",
                "llmopt/weightspace/phase_ad_followup33_receipt_bound_handoff_ad223q_ad224q.py",
                "scratch/leancheck/Overlap.lean",
                "scratch/leancheck/OverlapArbitraryLength.lean",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad223q_and_ad224q.py"],
            "replay_command": "lake --dir scratch/leancheck build Overlap OverlapArbitraryLength && .venv/bin/python -O -m pytest tests/test_phase_ad_followup_ad223q_and_ad224q.py",
            "receipt_path": "logs/research_2026_12_25ad_23q/phase_ad_followup31_ad223q_comparison_and_audit0.json",
            "assumptions": "Failed-question counterexample histories kept strictly separate from full-graph equivalence queries; boundary telemetry rejects reset tags, report values, edge probabilities, and certified traces; `../axiom` untouched (`status: pending`).",
            "evidence_tier": "CLEANROOM_REPLAY_INDEPENDENT_HITTING_SET_AND_DUAL_LEAN4_KERNEL",
            "outcome": "Reproduced all `256` paired fits (`12` observed + `4` held-back edges, `0` interim wrong), `288 / 288` equivalence-query graphs (`41,701` queries, `41,413 / 65,304` positive edges, `0 / 120` controls), and `27 / 27` fresh transfers (`7,671` failures / `8,031` draws vs `23/27` and `24/27` unselected clean samples without `O(N^2)` table memory); proved under the stronger `20,160`-class learner that `rival`-only forces a unique code on `256 / 256` seeds while `actual`-only leaves `2` (`76` seeds) or `6` (`180` seeds) worlds and `bus`-only yields `0` shift worlds; quantified the `40,320`-bijection hierarchy (`2` exact ⊂ `8` ordered-equality ⊂ `48` verdict-compatible ⊂ `1,024` useful `[0,2,1,0]` codes), confirmed `0` 5-edge and `26` 6-edge sets via Pareto-antichain hitting-set B&B, proved `4^4 = 256 / 1,820 = 14.07%` uniform 12-edge fiber connectivity (`7.11x` counterexample bias), and proved `recursiveWordFactorization_arbitraryLength` in Lean `4.19.0` & `4.33.0-rc2` (`0` `sorry`).",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Astra AD2.23-Q + Carbon Stronger-Learner, Hitting-Set, & Lean 4 Arbitrary-Length Extension",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP32_AD224Q_ACTIVE_AMBIGUITY_UNEQUAL_DEPTH_AND_TWO_WORLD_WITNESSES",
            "theme": "memory",
            "subtheme": "active_ambiguity_resolution_unequal_depth_factorization_and_impossibility_witnesses",
            "phase": "AD",
            "requested_experiment": "Freeze the `AD2.24-Q` active ambiguity-resolution learner (`07ba566d...`) in Commit 1 (`9bf9ee98`) strictly before unpacking `AD223Q_Replay.zip`; compare `random`, `balanced_split`, `worst_case_active`, and `fixed_offline_evidence` across directed membership probes (`u ->? v`, pos+neg) and feasible counterexample requests for whole-encoding recovery vs answering a single target equality question (`z(0) == z(3)`); recover independent unequal-depth histories (`B(2,3)xB(2,2)`, `B(2,4)xB(2,2)`, `B(3,3)xB(2,2)`); and certify unidentifiable coordinate queries with explicit two-world witnesses.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup32a_ad224q_active_ambiguity_freeze.py",
                "llmopt/weightspace/phase_ad_followup32b_ad224q_postfreeze_evaluation.py",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad223q_and_ad224q.py"],
            "replay_command": ".venv/bin/python -O -m llmopt.weightspace.phase_ad_followup32b_ad224q_postfreeze_evaluation && .venv/bin/python -O -m pytest tests/test_phase_ad_followup_ad223q_and_ad224q.py",
            "receipt_path": "logs/research_2026_12_25ad_23q/phase_ad_followup32b_ad224q_postfreeze_evaluation0.json",
            "assumptions": "Solver frozen prior to unpacking `AD223Q_Replay.zip` and evaluating `64`-shuffle panels; 6-edge positive teaching set excluded from cold-start policies (`ceil(log2(20,160)) = 15` worst-case binary tree floor); every impossibility claim requires two observation-consistent worlds disagreeing on the target.",
            "evidence_tier": "PRE_UNPACK_COMMIT_LOCKED_AND_EXACT_TWO_WORLD_CERTIFIED",
            "outcome": "Across `64` shuffled 8-token graphs, active `balanced_split` and `worst_case_active` strictly reduced membership probes over `random` and `fixed_offline_evidence`, and Goal-B single-equality stopping (`z(0) == z(3)`) halted early with significantly fewer probes than full `20,160 -> 1` encoding recovery; uniform-multiplicity multi-stream overlap factorization recovered `24 / 24` `mixed` `B(2,3)xB(2,2)` (`32`-token), `12 / 12` `B(2,4)xB(2,2)` (`64`-token), and `12 / 12` coprime `B(3,3)xB(2,2)` (`108`-token) unequal-depth graphs (`0 / 96` false accepts on unstructured controls); and `4 / 4` unidentifiable coordinate regimes were certified with explicit two-world witnesses.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD223Q_AD224Q_SINGLE_SIDE_VERDICT_6QUERY_COLDSTART_AND_GAUGE_IMPOSSIBILITY_NEGATIVES",
            "theme": "memory",
            "subtheme": "verdict_ambiguity_coldstart_lower_bound_and_cross_stream_shear_gauge",
            "phase": "AD",
            "requested_experiment": "Test whether binary pass/fail verdicts on all `128` fixed questions uniquely identify the 8-token codebook, whether `actual`-only or `delivered`-only counterexample traces determine the code, whether the `6`-edge positive teaching set yields a `6`-query cold-start policy, whether `41,701`-query equivalence recovery is sparse, or whether shorter-stream coordinates in unequal-depth `B(2,3)xB(2,2)` are uniquely identifiable without cross-stream shear ambiguity.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup31_ad223q_comparison_and_audit.py",
                "llmopt/weightspace/phase_ad_followup32b_ad224q_postfreeze_evaluation.py",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad223q_and_ad224q.py"],
            "replay_command": ".venv/bin/python -O -m pytest tests/test_phase_ad_followup_ad223q_and_ad224q.py",
            "receipt_path": "logs/research_2026_12_25ad_23q/phase_ad_followup32b_ad224q_postfreeze_evaluation0.json",
            "assumptions": "Exact `40,320`-bijection enumeration and constructive two-world automorphism witnesses.",
            "evidence_tier": "EXACT_COMBINATORIAL_LOWER_BOUND_AND_TWO_WORLD_COUNTEREXAMPLES",
            "outcome": "FAILED / HONEST NEGATIVES & IMPOSSIBILITIES PRESERVED: (1) All `128` pass/fail verdicts still leave `48` bijections (`24` mod global rename, disagreeing on `z(A) == z(D)`), `actual`-only leaves `2` or `6` classes on `256 / 256` seeds even under an exhaustive learner (`0 / 256` under recursive union-find), and `delivered`-only leaves `0` consistent shift worlds on `256 / 256` seeds; (2) `20,160 > 2^14` forbids any `< 15`-query worst-case cold-start binary membership policy (`6` positive edges requires an informed teacher); (3) equivalence-query recovery consumes `41,413 / 65,304` (`63.4%`) positive edges (non-sparse) and exploratory counterexample transfer allocates `O(N^2)` table memory; (4) four unidentifiable coordinate queries (`U1` absolute bit under `0<->1`, `U2` `z` vs `x` under undirected edges, `U3` stream swap in `B(2,3)^2`, and `U4` additive cross-stream shear `(b_0,b_1) <-> (b_0^a_0, b_1^a_1)` in unequal-depth `B(2,3)xB(2,2)`) are proved impossible via observation-identical two-world witnesses.",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Astra AD2.23-Q + Carbon Stronger-Learner & Gauge-Shear Audit",
        },
        {
            "claim_id": "CLM_AD221Q_AD222Q_PACKET_ONLY_COHERENT_BLINDNESS_AND_AVERAGE_RISK_RARE_BRANCH_NEGATIVES",
            "theme": "memory",
            "subtheme": "sound_alarm_impossibility_and_skewed_risk_failure_modes",
            "phase": "AD",
            "requested_experiment": "Test whether any zero-false-alarm packet-only monitor can detect a coherent alternative future (`Warning.noWarning`), whether any of the `128` even-tick Boolean questions guarantees a strictly early warning on an isolated 2-packet pulse, whether offline noise-selected `mask = 240` (`next`) covers isolated pulses, whether 8-bit `rolling_poly_xor_digest8` is collision-free on multi-fault bursts, or whether `average_risk` question selection protects rare adversarial branches.",
            "code_paths": [
                "scratch/leancheck/Warning.lean",
                "scratch/leancheck/IsolatedPulseNecessity.lean",
                "llmopt/weightspace/phase_ad_followup25b_ad219q_corrected_benchmarks_and_host_recovery.py",
                "llmopt/weightspace/phase_ad_followup26b_ad221q_pair_verifier_and_ad222q_study.py",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad219q_corrections_ad221q_and_ad222q.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad219q_corrections_ad221q_and_ad222q.py",
            "receipt_path": "logs/research_2026_12_24ad_21q/phase_ad_followup26b_ad221q_pair_verifier_and_ad222q_study0.json",
            "assumptions": "Zero-false-alarm soundness constraint on legal nominal histories; `K = 2` even-tick 1-bit probe bandwidth.",
            "evidence_tier": "LEAN4_IMPOSSIBILITY_AND_REPRODUCIBLE_COUNTEREXAMPLE_WITNESSES",
            "outcome": "FAILED / HONEST IMPOSSIBILITIES & NEGATIVES PRESERVED: (1) Both learned (`59`-state) and exact (`18`-state) packet-only monitors detect `0 / 2,000` coherent alternative futures (`221,404` wrong bits; `Warning.noWarning`); (2) `0 / 128` even-tick Boolean questions guarantee strict early warning on an isolated 2-packet pulse (`IsolatedPulseNecessity.noQuestionGuaranteesStrictEarlyWarning`), `125 / 128` fail deadline veto (`mask=240` misses `944 / 2,000` pulses), and table monitoring adds no C++17 wall-time speedup (`~2.29-2.36 ns/tick`); (3) 2-fault burst `[0, 6]` collides `rolling_poly_xor_digest8 == 223` with `4` undetected output errors; (4) in `AD2.22-Q` `F3`, `average_risk` merges rare `y=2` worlds with `y=1` (`4` vs `1` unresolved pairs), failing `100%` of rare-branch episodes.",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Astra AD2.21-Q + Carbon Lean 4 & Counterexample Audit",
        },
        {
            "claim_id": "CLM_AD219Q_LOCAL_PRODUCER_AND_LOW_Q_SEARCH_NEGATIVES",
            "theme": "memory",
            "subtheme": "producer_materialization_reversal_and_state_only_checkpoint_limits",
            "phase": "AD",
            "requested_experiment": "Test whether external-observation readout speedups survive when the consumer must locally compute and materialize the observation buffer, whether partition synthesis amortizes at low query counts `Q in {1, 10}`, or whether state-ID-only checkpoints without an epoch observation digest catch transient within-epoch output corruptions when `code` re-merges.",
            "code_paths": ["llmopt/weightspace/phase_ad_followup24b_ad219q_evaluation_and_cpp_benchmarks.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad218q_repairs_3b_and_ad219q.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ad_followup_ad218q_repairs_3b_and_ad219q.py",
            "receipt_path": "logs/research_2026_12_24ad_19q/phase_ad_followup24b_ad219q_evaluation_and_cpp_benchmarks0.json",
            "assumptions": "65,536-step C++17 `-O3` streams charging producer execution, setup, feature discovery, and verification.",
            "evidence_tier": "EMPIRICAL_AND_STRUCTURAL_NEGATIVE_CONFIRMED",
            "outcome": "FAILED / HONEST REVERSALS PRESERVED: (1) On the `42` memoryless-readout cases (`22` behaviors), locally running the producer + buffer materialization reverses the external speedup into a net slowdown vs the ordinary minimal machine (`> 1.0x` runtime on both Linux g++ and Apple Silicon clang++), while adaptive tree evaluation is slower than flat tables; (2) at `Q in {1, 10}`, partition synthesis + feature discovery + verification makes `ordinary_self_contained` faster end-to-end across `WL1`, `WL2`, `WL6`, and `WL_SEALED`; (3) `146 / 146` middle-price sensor plans fail on an existential 1-bit flip, and state-ID-only checkpoints miss silent within-epoch output flips whenever `mem_g` re-merges before the checkpoint (requiring an epoch observation digest + rollback).",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Astra AD2.19-Q + Carbon Fused-Producer & Checkpoint Audit",
        },
        {
            "claim_id": "CLM_AD7_VERIFIER_BOUNDARY_V1_FIXTURES",
            "theme": "arithmetic",
            "subtheme": "verifier_boundary",
            "phase": "AD",
            "requested_experiment": "Create versioned language-neutral `llmopt.verifier_boundary.v1` verifier & fixtures for centering, affine scores, strict margins, quotient updates, and answer-only certificates with corrupted-proof rejection and read-only `axiom_sym` Interface 11 check.",
            "code_paths": ["llmopt/weightspace/phase_ad7_verifier_boundary_and_axiom.py"],
            "test_paths": ["tests/test_phase_ad4_to_ad9.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad7_verifier_boundary_and_axiom",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad7_verifier_boundary_and_axiom0.json",
            "assumptions": "Exact integer verification inside `llmopt`; sibling `../axiom` accessed strictly read-only for symbolic equivalence (`partial_coverage_label: PARTIAL_SYMBOLIC_ROW_EQUIVALENCE_ONLY`).",
            "evidence_tier": "EXACT_INTEGER_BOUNDARY_VERIFIED",
            "outcome": "5/5 canonical fixtures verified, 12/12 invalid-input and corrupted-proof mutations rejected fail-closed, and live read-only `axiom_sym` Interface 11 verified 2/2 symbolic laws + rejected 2/2 corruptions in 0.43 ms.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD7_AXIOM_NATIVE_BATCH_VERIFIER_PROPOSAL",
            "theme": "arithmetic",
            "subtheme": "verifier_boundary",
            "phase": "AD",
            "requested_experiment": "Native C++ batch `verify_boundary_v1_json` extension inside sibling repository `../axiom` (`Interface 12`) for full-grid suffix-sum centering, strict margins, and finite quotient commutation.",
            "code_paths": ["docs/proposals/2026-12-22-axiom-verifier-extension-proposal.md"],
            "test_paths": ["tests/test_phase_ad4_to_ad9.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad7_verifier_boundary_and_axiom",
            "receipt_path": "logs/research_2026_12_22ad/ad7_verifier_fixtures_v1.json",
            "assumptions": "Sibling `../axiom` writes are explicitly outside Phase AD delivery scope (`sibling_repo_modified: false`).",
            "evidence_tier": "DESIGN_PROPOSAL_ONLY",
            "outcome": "BLOCKED by delivery scope boundary forbidding sibling `../axiom` writes; standalone proposal and language-neutral `v1` fixtures published in `llmopt`.",
            "classification": "blocked",
            "historical_replacement": None,
            "owner": "Sibling Proposal (docs/proposals/2026-12-22-axiom-verifier-extension-proposal.md)",
        },

        # =====================================================================
        # THEME 3: PRECISION (Outward bounds, selective widening, CPU wall-time loss, cosine precision floor)
        # =====================================================================
        {
            "claim_id": "CLM_T0_OUTWARD_PRECISION_G_SQ_503X_REPAIR",
            "theme": "precision",
            "subtheme": "outward_error_certification",
            "phase": "T",
            "requested_experiment": "Reconcile exact rational `G^2 = c^T (Phi^T Phi)^-1 c` (`35163354183929342559713672979571675776911734187/56`) and repair Phase S's 503.115x underestimated residual multiplier with valid outward QR/NormalEq bounds.",
            "code_paths": ["llmopt/weightspace/phase_t_numerical_errata_and_claim_ledger.py"],
            "test_paths": ["tests/test_phase_t_studies.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_t_studies.py",
            "receipt_path": "logs/research_2026_12_18t/phase_t0_numerical_errata_and_claim_ledger0.json",
            "assumptions": "Exact rational vs arbitrary-precision Householder QR (106b), Regional Demotion QR ([106,106,80]), and Normal Equations (160b) on 6x4 observable benchmark.",
            "evidence_tier": "EXACT_RATIONAL_CERTIFIED",
            "outcome": "Exact G^2 verified and outward bounds enclose actual returned error across all repaired strategies (`0 <= exact_err <= certified_bound <= 1e-8`), while unsupported Phase S L99 prose numbers remain withdrawn.",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Carbon (docs/phase_s_t_claim_ledger.json)",
        },
        {
            "claim_id": "CLM_AC4_AC7_COSINE_PRECISION_FLOOR_AND_SELECTIVE_GUARD",
            "theme": "precision",
            "subtheme": "activation_margin_vs_ulp",
            "phase": "AC",
            "requested_experiment": "Prove real-number width-1 shifted cosine `phi = pi/(2n)` over R (free bias) vs width-2 zero-bias lower bound in Lean 4, and quantify its `O(n^-4)` FP16/BF16 failure floor and outward-guarded FP16->FP64 selective widening accuracy.",
            "code_paths": [
                "scratch/leancheck/CosineModAdd.lean",
                "llmopt/weightspace/phase_ac6_ac7_training_margins_and_arithmetic.py",
            ],
            "test_paths": ["tests/test_phase_ac6_ac7.py"],
            "replay_command": "lake --dir scratch/leancheck build CosineModAdd && .venv/bin/pytest tests/test_phase_ac6_ac7.py",
            "receipt_path": "logs/research_2026_12_22ac/phase_ac6_ac7_training_margins_and_arithmetic0.json",
            "assumptions": "Single shifted cosine over R vs rounded IEEE FP16/BF16/FP32/FP64 evaluation.",
            "evidence_tier": "LEAN4_KERNEL_AND_EXACT_IEEE_EVAL",
            "outcome": "Over R, affine 1-cosine solves all n >= 2 (`CosineModAdd.affine_minimum = 1`), but in FP16/BF16 its `O(n^-4)` margin collapses by n >= 17; outward-guarded selective widening achieves 0 false certifications and 100% FP64 agreement.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (scratch/leancheck + llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AB11_CPU_SELECTIVE_WIDENING_WALL_LOSS",
            "theme": "precision",
            "subtheme": "selective_widening_wall_time",
            "phase": "AB",
            "requested_experiment": "Benchmark whether Python/NumPy CPU selective `FP16 -> FP64` outward-guarded widening beats uniform `FP64` in actual CPU wall-clock latency.",
            "code_paths": ["llmopt/weightspace/phase_ab11_ab13_trained_models_and_joint_challenge.py"],
            "test_paths": ["tests/test_phase_ab11_ab13.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ab11_ab13.py",
            "receipt_path": "logs/research_2026_12_22ab/phase_ab11_ab13_trained_models_and_joint_challenge0.json",
            "assumptions": "Small-matrix CPU NumPy execution where native hardware FP64 ALU throughput matches or beats software-cast FP16 + guard overhead.",
            "evidence_tier": "EMPIRICAL_HARDWARE_NEGATIVE",
            "outcome": "FAILED SPEED CLAIM (HONEST LOSS RETAINED): Selective widening achieves 0 false certifications (correctness gate passes), but loses CPU wall-clock time to uniform native FP64 due to FP16 conversion + two-pass guard overhead.",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },

        # =====================================================================
        # THEME 4: PHASE ROTATIONS (Givens angles, packed roots of unity, Paley-12, fractal negative)
        # =====================================================================
        {
            "claim_id": "CLM_U1_AC10_PHASE_ROTATIONS_AND_PACKED_ROOTS",
            "theme": "phase_rotations",
            "subtheme": "learned_givens_and_roots_of_unity",
            "phase": "AC",
            "requested_experiment": "Evaluate learned planar Givens rotations, 2-bit/4-bit packed complex roots of unity (`M in {4, 16}`), and Paley-12 block-orthogonal transforms inside trained causal byte-level decoder LMs across `d in {128, 256, 768, 1024}`.",
            "code_paths": [
                "llmopt/kernels/phase_paley_rotations_metal.py",
                "llmopt/weightspace/phase_ac10_structured_metal_lms_and_haar.py",
            ],
            "test_paths": ["tests/test_phase_ac10.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ac10.py",
            "receipt_path": "logs/research_2026_12_22ac/phase_ac10_structured_metal_lms_and_haar0.json",
            "assumptions": "2-layer causal byte-level decoder LM on Apple Silicon MLX; packed projection bytes vs full loaded model+KV bytes reported separately.",
            "evidence_tier": "EMPIRICAL_TRAINED_APPLE_METAL",
            "outcome": "Packed roots of unity (`2` and `4` bits/pair) and Paley-12 orthogonal blocks train stably and match equal-quality NLL (`3.16..3.41` nats at d=768 in AD8), though without a custom fused Metal kernel their generic MLX matmul path is slower than `W12_k9` custom Metal.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/kernels + llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_S2_FRACTAL_ESCAPE_PRIOR_NEGATIVE",
            "theme": "phase_rotations",
            "subtheme": "complex_plane_weight_priors",
            "phase": "S",
            "requested_experiment": "Test whether complex-plane Mandelbrot/Julia escape-time weight initialization beats matched spectral/orthogonal phase controls.",
            "code_paths": ["llmopt/weightspace/fractal_weight_prior_and_spectral_controls.py"],
            "test_paths": ["tests/test_phase_s_audit_fractal_dynamics_reuse_and_mod5.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_s_audit_fractal_dynamics_reuse_and_mod5.py",
            "receipt_path": "logs/research_2026_12_18s/fractal_weight_prior0_spectral_invariance_and_training.json",
            "assumptions": "Four-regime matched spectral/norm training controls.",
            "evidence_tier": "EMPIRICAL_NEGATIVE_CONFIRMED",
            "outcome": "FAILED / REFUTED (`fractal_beats_strongest_matched_control == false`): any apparent gain comes from spectral norm scaling rather than fractal escape geometry.",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Carbon (docs/phase_s_t_claim_ledger.json)",
        },

        # =====================================================================
        # THEME 5: FLOW RECURRENCE (Navier-Stokes controlled trajectories, Burgers/Cole-Hopf, phase-change)
        # =====================================================================
        {
            "claim_id": "CLM_V7_W15_AB6_NONLINEAR_FLOW_AND_COLE_HOPF_CONTROLS",
            "theme": "flow_recurrence",
            "subtheme": "nonlinear_flow_and_chart_boundaries",
            "phase": "AB",
            "requested_experiment": "Evaluate transformed linearizing chart recurrences (Cole-Hopf viscous Burgers vs KPP reaction breaking, phase-change enthalpy latent-heat plateau, and 2D vortex/Navier-Stokes observable tracking) with explicit chart-validity guards.",
            "code_paths": [
                "llmopt/weightspace/phase_w15_nonlinear_flow_prediction.py",
                "llmopt/weightspace/phase_ab6_to_ab10_instruments_and_programs.py",
            ],
            "test_paths": [
                "tests/test_phase_w15_nonlinear_flow_prediction.py",
                "tests/test_phase_ab6_to_ab10.py",
            ],
            "replay_command": ".venv/bin/pytest tests/test_phase_w15_nonlinear_flow_prediction.py tests/test_phase_ab6_to_ab10.py",
            "receipt_path": "logs/research_2026_12_22ab/phase_ab6_to_ab10_instruments_and_programs0.json",
            "assumptions": "Finite-grid numerical PDE trajectories only (strictly distinguished from analytical continuum Navier-Stokes regularity theorems; finite Collatz checks strictly distinguished from settling Collatz).",
            "evidence_tier": "EMPIRICAL_FINITE_TRAJECTORY_WITH_FAILURE_CONTROLS",
            "outcome": "Cole-Hopf chart linearizes diffusive Burgers advection (`<1e-6` multi-step error) and triggers outward chart rejection immediately when reaction/shock terms violate closure; enthalpy state resolves isothermal phase-change plateau where temperature-only state fails.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },

        # =====================================================================
        # THEME 6: GRAPH LANGUAGES (W/Y/Z/AC8/AD6 graph invariants, timing leak repair, blind 7v/9v discovery)
        # =====================================================================
        {
            "claim_id": "CLM_AC8_LEAKED_TIMING_AND_POLICY_CONFLATION",
            "theme": "graph_languages",
            "subtheme": "historical_provenance_and_timing_leak",
            "phase": "AC",
            "requested_experiment": "AC8 historical receipt path checks (`w16_eca_and_338_audit0.json`, `z3_z4_graph_reconciliation0.json`), `14/14` residual separation summary, and `t_pred == t_first or seq_a[t_pred-1] != seq_b[t_pred-1]` timing score.",
            "code_paths": ["llmopt/weightspace/phase_ac8_ac9_discovery_loop_and_latent_coordinates.py"],
            "test_paths": ["tests/test_phase_ad0_to_ad3.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad0_evidence_repairs",
            "receipt_path": "logs/research_2026_12_22ac/phase_ac8_ac9_discovery_loop_and_latent_coordinates0.json",
            "assumptions": "At `eef266ac`, 2 AC8 paths resolved to 404, `z3_reconciliation` was nested under `results`, and the `OR` condition leaked ground-truth simulation on 3-node mutation `(10, 14, n=3)`.",
            "evidence_tier": "SUPERSEDED_PROVENANCE_AND_SCORER",
            "outcome": "SUPERSEDED in AD0 & AD6: paths/schemas bound by SHA-256, swapped cohorts rejected fail-closed, `14/14` catalogue union separated from `12/14` comparator, `3/14` random, `0/14` learned/gated, and `0/14` timing, and simulated truth removed from predictor.",
            "classification": "superseded",
            "historical_replacement": "CLM_AD0_AD6_GRAPH_RECONCILIATION_AND_BLIND_INVENTION",
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD0_AD6_GRAPH_RECONCILIATION_AND_BLIND_INVENTION",
            "theme": "graph_languages",
            "subtheme": "blind_counterexample_operator_invention",
            "phase": "AD",
            "requested_experiment": "SHA-256-bind W (`512 -> 174 + 338`, `80/338` self-updating = 254), Y5 (`197`), Z (`536 -> 522 + 14`), and AA6 timing; evaluate task-blind counterexample proposer (Stage A invention vs Stage B fixed library vs Stage C scheduler with `UNKNOWN`) on unseen 7v/9v graphs and 96-state instruments.",
            "code_paths": [
                "llmopt/weightspace/phase_ad0_evidence_repairs.py",
                "llmopt/weightspace/phase_ad6_blind_measurement_discovery.py",
            ],
            "test_paths": [
                "tests/test_phase_ad0_to_ad3.py",
                "tests/test_phase_ad4_to_ad9.py",
            ],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad6_blind_measurement_discovery",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad6_blind_measurement_discovery0.json",
            "assumptions": "Proposer sees only anonymous counterexample trajectories/matrices with zero task names; Stage C requires `update_ops < direct_ops` and reserves fallback for `UNKNOWN`.",
            "evidence_tier": "EXACT_FINITE_AND_BLIND_VALIDATION",
            "outcome": "On 24 unseen 7v/9v graph pairs, Stage B fixed library separates 0/24 while Stage A blind operator invention separates 18/18 reachable pairs and Stage C abstains `UNKNOWN` on 6/6 unreachable regular cycles (0 false claims); on 24 unseen 96-state instruments, 12/12 connected certified (`339.4x` update speedup) and 12/12 disconnected abstain `UNKNOWN` (`0` false accepts).",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD29Q_PORT_AUTOMATA_CERTIFIER_AND_LEAN4_THEOREMS",
            "theme": "graph_languages",
            "subtheme": "compositional_automata_and_lean4_quotients",
            "phase": "AD",
            "requested_experiment": "Independently implement `AD2.9-Q` finite reachable-pair closure and reverse one-hole context distinguishability across all `21` models and `90` separating contexts, test malformed/incomplete tables, swapped operand order, omitted permanent exit self-loops, and wrong-alphabet proofs, verify `k = 2, 3` row-quotient checks, and formalize universal `k`-port minimum-state theorems in Lean 4.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup5_ad26q_to_ad29q_audit_and_replication.py",
                "scratch/leancheck/PhaseAD29QPortAutomata.lean",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad26q_to_ad29q.py"],
            "replay_command": "lake --dir scratch/leancheck build PhaseAD29QPortAutomata && .venv/bin/pytest tests/test_phase_ad_followup_ad26q_to_ad29q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup5_ad26q_to_ad29q_audit_and_replication0.json",
            "assumptions": "Scoped strictly to total deterministic bottom-up compositional interfaces over the specified elementary generators and series/parallel context operations; automaton states, summary bits, circuit size, and elapsed wall cost tracked separately.",
            "evidence_tier": "LEAN4_KERNEL_AND_EXACT_FINITE_CLOSURE",
            "outcome": "Certified all `21/21` models (`7, 7, 2, 16, 25, 16, 64` minimal states) and `90/90` separating contexts, rejected `56/56` adversarial corruptions across all 7 mandatory classes, verified `k = 2` (`4,096` pairs/op) and `k = 3` (`16,777,216` pairs/op: `512 / 729 / 4,096` states), and machine-checked all universal `k`-port row-summary homomorphism and separating-context theorems in Lean 4 (`PhaseAD29QPortAutomata.lean`, `0` `sorry`).",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Carbon (scratch/leancheck + llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP6_BLIND_LAYER_DISCOVERY_GROUPING_AND_QUESTION_SHIFT",
            "theme": "graph_languages",
            "subtheme": "internal_layer_computation_discovery",
            "phase": "AD",
            "requested_experiment": "Under a pre-frozen non-attention/non-LM protocol, discover separating-context intermediate representations and select among competing internal layer families (`trivial_projection`, `integer_modular_affine`, `monotone_bilinear_2dnf`, `f2_bilinear_polynomial`, `general_signed_3dnf`, `direct_lookup_table`, plus separately declared-approximation `small_non_attention_mlp`) from anonymous shuffled leaves/operators, test unbracketed ordered-leaf grouping ambiguity, post-compression question shift, and full 5-component 256-leaf cost accounting beyond `k = 2`.",
            "code_paths": ["llmopt/weightspace/phase_ad_followup6_layer_computation_discovery.py"],
            "test_paths": ["tests/test_phase_ad_followup_ad26q_to_ad29q.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad_followup6_layer_computation_discovery",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup6_layer_computation_discovery0.json",
            "assumptions": "Zero language modeling, zero transformer/attention/looped-transformer code; protocol `022df104...` frozen prior to `k > 2` and unseen-family transfer; all candidates tagged `HYPOTHESIS_UNTIL_SEALED_VERIFIED` until verified by isolated `SealedCompleteReferenceEvaluator`; single-use (`Q=1`) losses and non-repeated tree boundaries retained alongside amortized repeated-subgraph wins.",
            "evidence_tier": "EXACT_SEALED_HOMOMORPHISM_AND_FULL_COST_TIMED",
            "outcome": "`14/14` tasks passed `SEALED_EXACT_REFERENCE_VERIFIED`, replacing aborted `>128`-state tables on `route_k3` (`512` states -> `9` bits, `54` gates), `exit_k3` (`729` states -> `12` bits, `84` gates), `route_k4` (`65,536` states -> `16` bits, `128` gates vs `8.59B` table cells), unseen `mod2_path_parity_k3` (`512` states -> `54` GF(2) XOR-AND gates, refuting OR-DNF), and unseen `phase_flip_route_k3` (`262,144` states -> `18` bits, `216` gates vs `137.4B` table cells), while selecting `3`-gate cyclic modular layers on `add_mod7`/`subtract_mod7` and falling back honestly to `direct_lookup_table` on `frozen_4bit_threshold_net`; unbracketed grouping DP scored `100%` exact invariance/two-witness ambiguity separation (`0` arbitrary hidden-bracketing guesses across `840` sequences); post-compression shift recovered `100.0%` on `Q2a/Q2b` from `4`-bit `Q1` summary, proved `+0.0 pp` gain (`51.6% -> 51.6%`) from `+4` blind `Q1` probes on orthogonal `Q2c`, and hit `100.0%` via pointer-DAG archive & `64`-state joint model; full cost accounting won end-to-end on amortized repeated-motif 256-leaf circuits at `k >= 3` while losing honestly at single-use `Q = 1`.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD_FOLLOWUP9_AD210Q_PREKEY_AND_LEAN4_CONDITIONAL_UNIQUENESS",
            "theme": "graph_languages",
            "subtheme": "anonymous_table_to_program_and_conditional_uniqueness",
            "phase": "AD",
            "requested_experiment": "Isolate `AD2.10-Q` `anonymous.json` and freeze an independent table-only decomposition before opening `key.json`/`learned.json`/`synth.py`; verify `29,862` small transitions, axis alignment, quotient exit convention, and `24/24/192/58` controls; stress-test and formalize conditional uniqueness (ordinary matrix units first, then surviving exit variants) in Lean 4; and reconstruct clean-room C++ reference kernels across `100,663,296` raw vs `35,141,602` projected `k=3` checks, word boundaries up to `512`, `186,240+` chain checks, and separated costs.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup9_ad210q_prekey_table_decomposition.py",
                "llmopt/weightspace/phase_ad_followup9b_ad210q_audit_uniqueness_and_scale.py",
                "scratch/leancheck/PhaseAD210QConditionalUniqueness.lean",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad210q_ad212q_ad213q.py"],
            "replay_command": "lake --dir scratch/leancheck build PhaseAD210QConditionalUniqueness && .venv/bin/pytest tests/test_phase_ad_followup_ad210q_ad212q_ad213q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup9b_ad210q_audit_uniqueness_and_scale0.json",
            "assumptions": "Deliberately biased semilattice + coordinate-equality search (never blind human discovery); `25`-state `C_exit(i) => C(i, j)` treated strictly as a quotient coding convention; conditional uniqueness requires fixed generator set with zero extra hidden generators and `E_i * 0 = E_i != 0` nonempty right-join law.",
            "evidence_tier": "PREKEY_FROZEN_LEAN4_KERNEL_AND_CLEANROOM_CPP",
            "outcome": "Pre-key Commit 1 (`9f8a7512`, receipt `37b524ab...`) recovered `9/9` models (`29,862` cells, `0` memorizers); post-key audit verified axis alignment, `24/24` shuffles, `24/24` misaligned rejections, `192/192` single-edit rejections, `100,663,296` raw vs `35,141,602` projected `k=3` checks, word boundaries `2..512`, `186,240` + non-degenerate chain checks, and proved all 3 conditional uniqueness theorems + model inhabitations (`E_i * 0 = E_i != 0`) in Lean 4 (`PhaseAD210QConditionalUniqueness.lean`, `0` `sorry`).",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Carbon (scratch/leancheck + llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD210Q_UNRELATED_JOIN_MEMORIZATION_AND_HIDDEN_GEN_NEGATIVES",
            "theme": "graph_languages",
            "subtheme": "memorization_fallback_and_uniqueness_countermodels",
            "phase": "AD",
            "requested_experiment": "Test whether `AD2.10-Q` coordinate-equality synthesis generalizes on `58` (`50 + 8`) random join-compatible products, whether conditional uniqueness survives dropping associativity, binary distributivity, zero annihilation, full-row saturated exit support, or hidden-generator exclusion, or whether clause-unfused set-bit C++ universally beats single-pass conventional C++ on Apple Silicon.",
            "code_paths": [
                "llmopt/weightspace/phase_ad_followup9b_ad210q_audit_uniqueness_and_scale.py",
                "scratch/leancheck/PhaseAD210QConditionalUniqueness.lean",
            ],
            "test_paths": ["tests/test_phase_ad_followup_ad210q_ad212q_ad213q.py"],
            "replay_command": "lake --dir scratch/leancheck build PhaseAD210QConditionalUniqueness && .venv/bin/pytest tests/test_phase_ad_followup_ad210q_ad212q_ad213q.py",
            "receipt_path": "logs/research_2026_12_23ad_q/phase_ad_followup9b_ad210q_audit_uniqueness_and_scale0.json",
            "assumptions": "Fixed-size `domain == 1` scalar memorization counted strictly as a failure to generalize; Apple Silicon `clang++ -O3` timing.",
            "evidence_tier": "LEAN4_COUNTERMODELS_AND_EMPIRICAL_NEGATIVE",
            "outcome": "FAILED / HONEST NEGATIVES PRESERVED: (1) `0/58` generalization on unrelated join-compatible products (`58/58` fall back to `domain == 1` scalar memorization); (2) all 5 uniqueness assumptions are proved sharp by Lean 4 countermodels — including `ParityOrdRel 3` (`18` generators), where additional hidden generators break `R_{01} * R_{12} = R_{02}` even under associativity, distributivity, zero annihilation, and `768/768` exact 2-label subalgebra transitions; (3) on Apple Silicon `clang++ -O3`, clause-unfused set-bit emission pays a ~`1.8x-2.8x` 2-pass penalty against single-pass/short-circuit conventional C++ on `25`- and `64`-state exit models.",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Astra AD2.10-Q + Carbon Lean/C++ Audit",
        },

        # =====================================================================
        # THEME 7: KOOPMAN AND LATENT COMPUTATION (Non-normal blowup, MDL minimal poly, Qwen Koopman loss vs N-gram win)
        # =====================================================================
        {
            "claim_id": "CLM_AC9_AD0_MINIMAL_POLY_NONNORMAL_AND_AXIOM_COST_SPLIT",
            "theme": "koopman_and_latent_computation",
            "subtheme": "minimal_polynomial_and_nonnormal_transient",
            "phase": "AD",
            "requested_experiment": "Verify unbiased MDL minimal-polynomial recovery (`0` privilege for `x^3-x-1`), non-normal transient Jordan/shear amplification falsifying 1-step residual stability, and separate `axiom_sym` 1-row checks (`16/16`) from temp C++ full-object checks (`64/64`, `210.6 ms` compile+run vs `0.43 ms` in-process).",
            "code_paths": [
                "llmopt/weightspace/phase_ac8_ac9_discovery_loop_and_latent_coordinates.py",
                "llmopt/weightspace/phase_ad0_evidence_repairs.py",
            ],
            "test_paths": [
                "tests/test_phase_ac8_ac9.py",
                "tests/test_phase_ad0_to_ad3.py",
            ],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad0_evidence_repairs",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad0_evidence_repairs0.json",
            "assumptions": "Linear active-subspace recurrence without unmodeled external forcing; `axiom_sym` Interface 11 used strictly read-only.",
            "evidence_tier": "EXACT_ALGEBRAIC_AND_TIMED_VERIFIER_SPLIT",
            "outcome": "Unbiased degree-ordered MDL recovers active minimal polynomials cleanly; non-normal shear exhibits >10x transient growth despite stable eigenvalues; `16/16` row-level `axiom_sym` checks and `64/64` local C++ full-object checks are explicitly separated and priced.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AB11_QWEN_KOOPMAN_SPEC_LOSS",
            "theme": "koopman_and_latent_computation",
            "subtheme": "live_llm_latent_speculation",
            "phase": "AB",
            "requested_experiment": "Benchmark `Parallel_Koopman_Forecast_k4` latent hidden-state token speculation on live `Qwen2.5-0.5B-Instruct-4bit` against ordinary KV greedy decoding.",
            "code_paths": ["llmopt/weightspace/phase_ab11_ab13_trained_models_and_joint_challenge.py"],
            "test_paths": ["tests/test_phase_ab11_ab13.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ab11_ab13.py",
            "receipt_path": "logs/research_2026_12_22ab/phase_ab11_ab13_trained_models_and_joint_challenge0.json",
            "assumptions": "Token-identical greedy verification on live `Qwen2.5-0.5B-Instruct-4bit` on Apple Silicon MLX (`qserve.py` untouched).",
            "evidence_tier": "EMPIRICAL_LIVE_LLM_NEGATIVE",
            "outcome": "FAILED / HONEST WALL-TIME LOSS: `Parallel_Koopman_Forecast_k4` runs at `1775.98 ms` vs `957.04 ms` ordinary KV (`0.5389x` slowdown) due to low multi-token acceptance and linear predictor draft overhead.",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AB11_QWEN_LEARNED_TRIGGER_NGRAM_SPEC_WIN",
            "theme": "koopman_and_latent_computation",
            "subtheme": "zero_param_speculative_verification",
            "phase": "AB",
            "requested_experiment": "Benchmark 0-parameter `Learned_Trigger_Prefix_Ngram_Spec_k4` oracle-verified speculative decoding on live `Qwen2.5-0.5B-Instruct-4bit`.",
            "code_paths": ["llmopt/weightspace/phase_ab11_ab13_trained_models_and_joint_challenge.py"],
            "test_paths": ["tests/test_phase_ab11_ab13.py"],
            "replay_command": ".venv/bin/pytest tests/test_phase_ab11_ab13.py",
            "receipt_path": "logs/research_2026_12_22ab/phase_ab11_ab13_trained_models_and_joint_challenge0.json",
            "assumptions": "Structured/repetitive token prefixes where online trigger detects sufficient acceptance rate; token-identical greedy output (`0` diffs); NOT promoted to `qserve.py` default.",
            "evidence_tier": "EMPIRICAL_LIVE_LLM_VERIFIED",
            "outcome": "Achieves `892.41 ms` vs `957.04 ms` ordinary KV (`1.0724x` E2E wall speedup) with 100% token-identical greedy equivalence.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },

        # =====================================================================
        # THEME 8: STRUCTURED MODELS (Withdrawn Haar 225.37 us, disjoint Haar repair, AC10->AD8 equal-quality Metal)
        # =====================================================================
        {
            "claim_id": "CLM_HIST_HAAR_ALIASED_225US",
            "theme": "structured_models",
            "subtheme": "haar_buffer_aliasing_withdrawal",
            "phase": "U",
            "requested_experiment": "Historical pre-U0 in-place Haar transform `225.37 us` figure.",
            "code_paths": [
                "llmopt/weightspace/phase_u0_haar_repair_and_orientation.py",
                "llmopt/weightspace/phase_ac10_structured_metal_lms_and_haar.py",
            ],
            "test_paths": [
                "tests/test_phase_u0_haar_repair.py",
                "tests/test_phase_ac10.py",
            ],
            "replay_command": ".venv/bin/pytest tests/test_phase_u0_haar_repair.py tests/test_phase_ac10.py",
            "receipt_path": "logs/research_2026_12_22ac/phase_ac10_structured_metal_lms_and_haar0.json",
            "assumptions": "Pre-U0 implementation suffered an in-place input/output buffer aliasing bug.",
            "evidence_tier": "WITHDRAWN_DEFECT",
            "outcome": "FAILED / PERMANENTLY WITHDRAWN (`225.37 us` corrupted by buffer aliasing); disjoint-workspace C++ Haar rejects all partial/exact overlaps (`-1`) and runs `d=1024, batch=64` in `20.03 us`.",
            "classification": "failed",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AC10_UNALIGNED_W12_AND_PROJ_ONLY_BYTES",
            "theme": "structured_models",
            "subtheme": "apple_metal_structured_lm_accounting",
            "phase": "AC",
            "requested_experiment": "AC10 `d=768` fixed-36-step `W12_k9_Metal` training (`_B_const` using untransposed `W9` without `64x12` gather before custom Metal eval) and projection-only runtime byte tables.",
            "code_paths": ["llmopt/weightspace/phase_ac10_structured_metal_lms_and_haar.py"],
            "test_paths": [
                "tests/test_phase_ad0_to_ad3.py",
                "tests/test_phase_ad4_to_ad9.py",
            ],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad8_oracle_free_runtime_and_metal",
            "receipt_path": "logs/research_2026_12_22ac/phase_ac10_structured_metal_lms_and_haar0.json",
            "assumptions": "AC10 reported projection-only bytes (`36,864 B`) and formula-estimated dispatches (`12`), and trained `W12_k9` with `use_custom_metal=False` untransposed `W9` before evaluating `z14_w12_9_fast_fwd`.",
            "evidence_tier": "SUPERSEDED_ACCOUNTING_AND_TRAIN_EVAL_ALIGNMENT",
            "outcome": "SUPERSEDED in AD0 & AD8: full loaded model + KV bytes (`2.80 MB` vs `16.92 MB` FP16 and `6.75 MB` INT4g64) + MLX Metal peak bytes reported, and `W12_k9` training operator aligned (`<1e-5` parity) so all 7/7 arms hit equal held-out NLL (`<= 3.45` nats).",
            "classification": "superseded",
            "historical_replacement": "CLM_AD8_EQUAL_QUALITY_FULL_BYTES_METAL",
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD8_EQUAL_QUALITY_FULL_BYTES_METAL",
            "theme": "structured_models",
            "subtheme": "apple_metal_equal_quality_recheck",
            "phase": "AD",
            "requested_experiment": "Recheck `d = 768` trained Apple Metal structured and dense LM alternatives at equal held-out quality (`<= 3.45` nats) and full loaded model + KV-cache + MLX peak bytes with setup, prefill, warm decode, and projection-only timings separated.",
            "code_paths": [
                "llmopt/kernels/phase_z14_real_metal_decode.py",
                "llmopt/weightspace/phase_ad8_oracle_free_runtime_and_metal.py",
            ],
            "test_paths": ["tests/test_phase_ad4_to_ad9.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad8_oracle_free_runtime_and_metal",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad8_oracle_free_runtime_and_metal0.json",
            "assumptions": "Serialized Apple Silicon MLX Metal execution ONLY (zero NVIDIA/CUDA extrapolation claimed); 2-layer `d = 768` causal byte-token LM, 64-tok prefill + 32-tok KV decode.",
            "evidence_tier": "EMPIRICAL_APPLE_METAL_ONLY",
            "outcome": "All 7/7 arms reach equal quality (`3.16..3.41` nats <= `3.45`): `W12_k9_Metal_Transpose` (`3.306` nats, `2,804,736` full+KV bytes, `0.4870 ms/tok` decode) beats `Dense_FP16` (`3.386` nats, `16,923,648` bytes, `0.6263 ms/tok`) by `1.286x` speed and `6.03x` full bytes, and approaches `Dense_INT4g64` (`0.4760 ms/tok`, `6,749,184` bytes) at `2.41x` fewer full bytes; non-custom-kernel orthogonal arms (`~0.70 ms/tok`) lose decode speed to `Dense_FP16`.",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/kernels + llmopt/weightspace)",
        },

        # =====================================================================
        # THEME 9: MEMORY (Conditional predictive retention, M_07 4D vs 48D rank, multi-hypothesis, AD8 oracle-free runtime)
        # =====================================================================
        {
            "claim_id": "CLM_AA3_AB1_CONDITIONAL_MEMORY_AND_M07_RANK48_BOUNDARY",
            "theme": "memory",
            "subtheme": "predictive_state_retention_and_rank_scope",
            "phase": "AB",
            "requested_experiment": "Reconcile AA original freeze misses (`M_07`, `M_08`), quantify 4D predictive omitted-state reduction on familiar `M_07` fixtures vs exact `2^128`-certified 48D arbitrary reachable-state differential rank, and validate blind RNN omitted-state discovery.",
            "code_paths": [
                "llmopt/weightspace/phase_ab1_to_ab5_memory_and_regimes.py",
                "llmopt/weightspace/phase_ad6_blind_measurement_discovery.py",
            ],
            "test_paths": [
                "tests/test_phase_ab1_to_ab5.py",
                "tests/test_phase_ad4_to_ad9.py",
            ],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad6_blind_measurement_discovery",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad6_blind_measurement_discovery0.json",
            "assumptions": "Original AA freeze commits (`7bafff1d`, `59a16593`) kept immutable; 4 extra directions reduce familiar-fixture MSE (>92.9%) and do NOT replace the exact 48D worst-case arbitrary-state differential rank; trained 36-unit tanh RNNs include chaotic negative controls.",
            "evidence_tier": "EXACT_MODULAR_RANK_AND_EMPIRICAL_RNN",
            "outcome": "`M_07`/`M_08` original misses preserved; 4D vs 48D scope enforced; task-blind proposer installs verified low-order predictors on 3/4 structured 36-unit RNNs and routes 2/2 chaotic RNNs to `UNKNOWN` fallback (0 false locks).",
            "classification": "independently_replayed",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AC12_ORACLE_SUPPLIED_COST_FIELDS",
            "theme": "memory",
            "subtheme": "representation_lifecycle_controller",
            "phase": "AC",
            "requested_experiment": "AC12 lifecycle controller evaluated on 8 tasks supplying `direct_cost_per_query`, `candidate_setup_total`, `candidate_marginal_per_query`, `has_valid_cheaper_representation`, and `representation_code`.",
            "code_paths": ["llmopt/weightspace/phase_ac11_ac12_shift_memory_and_stop_decision.py"],
            "test_paths": [
                "tests/test_phase_ac11_ac12.py",
                "tests/test_phase_ad0_to_ad3.py",
            ],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad0_evidence_repairs",
            "receipt_path": "logs/research_2026_12_22ac/phase_ac11_ac12_shift_memory_and_stop_decision0.json",
            "assumptions": "Valid conditional ski-rental decision table given known/supplied cost and feasibility fields; does NOT establish oracle-free feasibility inference or target-machine latency measurement.",
            "evidence_tier": "SUPERSEDED_AUTONOMY_SCOPE",
            "outcome": "SUPERSEDED for end-to-end autonomy claims by AD8 (retained as conditional decision-rule baseline).",
            "classification": "superseded",
            "historical_replacement": "CLM_AD8_ORACLE_FREE_END_TO_END_MEASURED_RUNTIME",
            "owner": "Carbon (llmopt/weightspace)",
        },
        {
            "claim_id": "CLM_AD8_ORACLE_FREE_END_TO_END_MEASURED_RUNTIME",
            "theme": "memory",
            "subtheme": "oracle_free_shift_and_multihypothesis_runtime",
            "phase": "AD",
            "requested_experiment": "Replace all 5 AC12 oracle fields with hardware-timed (`perf_counter_ns`) feasibility probing, compilation, outward-guarded execution, mid-stream shift archival recovery, 2-world discrete hypothesis tracking, and direct-win stopping across 8 opaque streaming workloads.",
            "code_paths": ["llmopt/weightspace/phase_ad8_oracle_free_runtime_and_metal.py"],
            "test_paths": ["tests/test_phase_ad4_to_ad9.py"],
            "replay_command": ".venv/bin/python -m llmopt.weightspace.phase_ad8_oracle_free_runtime_and_metal",
            "receipt_path": "logs/research_2026_12_22ad/phase_ad8_oracle_free_runtime_and_metal0.json",
            "assumptions": "Zero oracle cost/feasibility/code fields supplied; unknown horizon `Q`; every calibration query, probe, compilation, canary check, and fallback charged in real wall-clock microseconds.",
            "evidence_tier": "EMPIRICAL_END_TO_END_HARDWARE_TIMED",
            "outcome": "0 wrong answers across all 8 workloads: wins on 192D Krylov (`2.12x`), AD3 ReLU grid (`43.46x`), guarded 160D sensor (`1.46x`), mid-stream shift recovery (`1.52x` vs `121/140` post-shift errors without archive, max_err 0.482), and bimodal hypotheses (`15.17x` vs `2/2` odd-step midpoint errors); stops cleanly on Q=3 short batch (`1.49x`), nonlinear mixer (`1.01x`), and cheap 8D dot (`0.89x`).",
            "classification": "implemented",
            "historical_replacement": None,
            "owner": "Carbon (llmopt/weightspace)",
        },

        # =====================================================================
        # EXPLICIT REMAINING REPOSITORY COVERAGE GAPS (Phases A–B & Phases C–R)
        # =====================================================================
        {
            "claim_id": "CLM_GAP_EARLY_PHASES_A_B_OMITTED_TESTS",
            "theme": "precision",
            "subtheme": "historical_coverage_gap",
            "phase": "A_B",
            "requested_experiment": "Recover per-claim machine-readable inventory, dedicated `test_phase_{a,b}_*.py` suites, and handoff links for early December Phases A (`2026-12-02..05`) and B (`2026-12-06b`).",
            "code_paths": ["scripts/INDEX.md"],
            "test_paths": ["tests/test_phase_ad4_to_ad9.py"],
            "replay_command": ".venv/bin/python scripts/verify_coverage_inventory.py",
            "receipt_path": None,
            "assumptions": "Early pre-lettered (`logs/research_2026_12_02..06`) and Phase B (`logs/research_2026_12_06b`) runs predate the Phase S/AB/AC/AD machine-readable claim-ledger standard.",
            "evidence_tier": "UNAUDITED_HISTORICAL_GAP",
            "outcome": "INCOMPLETE: raw early December log directories exist on disk, but Phases A and B have 0 dedicated `test_phase_{a,b}_*.py` files, 0 phase handoff docs, and 0 per-claim SHA-256 ledger rows.",
            "classification": "incomplete",
            "historical_replacement": None,
            "owner": "Backlog / Historical Audit Gap",
        },
        {
            "claim_id": "CLM_GAP_LEGACY_PHASES_C_TO_R_UNAUDITED_CLAIMS",
            "theme": "flow_recurrence",
            "subtheme": "historical_coverage_gap",
            "phase": "C_TO_R",
            "requested_experiment": "Audit per-claim SHA-256 receipt bindings and assumptions across Phases C through R (`2026-12-07c..2026-12-17r`, including `I, K, L, M, O, R` scripts on `main` and `C, D, E, F, G, H, J, N, P, Q` in repo history).",
            "code_paths": [
                "scripts/study_adaptive_geometry_superposition_and_multiview.py",
                "scripts/study_amgm_isoperimetric_butterfly_and_qwen38_parity.py",
                "scripts/study_phase_m_reconciliation_quotient_bounds_and_lean96.py",
                "scripts/study_certified_adaptive_engine_resistor_schur_and_mesh_hpt.py",
                "scripts/study_phase_r_reconciliation_global_precision_and_mobius.py",
            ],
            "test_paths": [
                "tests/test_phase_c_rigorous_zonotope_2d_and_mdl.py",
                "tests/test_phase_i_adaptive_geometry_adjoint_spectral_search.py",
                "tests/test_phase_m_quotients_kl_chain_qwen38_polar_blind_laws.py",
                "tests/test_phase_r_compositional_precision_multiscale_and_quotients.py",
            ],
            "replay_command": ".venv/bin/python scripts/verify_coverage_inventory.py",
            "receipt_path": None,
            "assumptions": "Phases C–R have phase-level `test_phase_<letter>_*.py` suites and `scripts/study_*.py` entry points on `HEAD`, but lack dedicated `docs/handoffs/*phase-<letter>*.md` summaries and per-claim SHA-256 ledger rows.",
            "evidence_tier": "SCRIPT_AND_TEST_PRESENT_CLAIM_LEDGER_UNAUDITED",
            "outcome": "INCOMPLETE: 16 phases (C..R) have script/pytest files in git, but individual report sub-claims remain unaudited at the SHA-256 claim-ledger tier and must not be declared fully audited solely from filenames.",
            "classification": "incomplete",
            "historical_replacement": None,
            "owner": "Backlog / Historical Audit Gap",
        },
    ]

    for c in raw_claims:
        c["receipt_sha256"] = _sha256_rel(c["receipt_path"])
    return raw_claims


def build_coverage_inventory(source_evidence_csv: Path | None = None) -> dict[str, Any]:
    csv_summary = _summarize_source_evidence_csv(source_evidence_csv)
    phase_timeline = _scan_phase_timeline_a_to_ad()
    claims = _build_claims()

    by_theme: dict[str, int] = {t: 0 for t in REQUIRED_THEMES}
    by_class: dict[str, int] = {cl: 0 for cl in ALLOWED_CLASSIFICATIONS}
    for c in claims:
        by_theme[c["theme"]] = by_theme.get(c["theme"], 0) + 1
        by_class[c["classification"]] = by_class.get(c["classification"], 0) + 1

    pre_dec_handoffs = sorted(
        str(p.relative_to(REPO_ROOT))
        for p in (REPO_ROOT / "docs" / "handoffs").glob("2026-0[789]-*.md")
    ) + sorted(
        str(p.relative_to(REPO_ROOT))
        for p in (REPO_ROOT / "docs" / "handoffs").glob("2026-10-*.md")
    )

    remaining_gaps = {
        "omitted_or_pre_lettered_early_phases": ["A", "B"],
        "script_and_pytest_only_phases_without_per_claim_ledger": [
            "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R",
        ],
        "phases_without_dedicated_handoff_markdown": [
            "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
        ],
        "pre_december_archive_handoffs_outside_phase_ledgers_count": len(pre_dec_handoffs),
        "blocked_items": [
            "CLM_GOV_PR33_MOD5_CENSUS_HOLD (PR #33 open/unmerged pending external source review)",
            "CLM_AD7_AXIOM_NATIVE_BATCH_VERIFIER_PROPOSAL (sibling ../axiom C++ writes outside Phase AD scope)",
        ],
        "still_open_mathematical_questions": [
            "CLM_OPEN_SKIP_MOD7_MOD9_INTERVAL_1_2: 1-layer ReLU + direct additive skips at n in {7, 9} remains in [1, 2]",
            "CLM_OPEN_BIASFREE_NON4DIV_INTERVAL_3_4: 1-layer zero-output-bias ReLU at n in {5, 6, 7, 9, 15} remains in [3, 4]",
            "CLM_OPEN_THREE_OPERAND_AND_LATIN5_LOWER: 3-operand mod-add (n >= 4) in [3, 5]; non-group Latin L_5 in [2, 3]",
        ],
        "computer_assisted_smt_not_yet_in_lean_kernel": [
            "CLM_AC1_SKIP_MOD5_MOD6_SMT (QF_LRA UNSAT transcripts for skip width-1 at n=5, 6)",
            "CLM_AC3_BIASFREE_INDEP_MOD4_SMT (51 QF_LRA UNSAT cases for independent zero-bias width-3 at n=4)",
        ],
        "hardware_scope_boundaries": [
            "CLM_AD8_EQUAL_QUALITY_FULL_BYTES_METAL verified on Apple Silicon MLX Metal only (no NVIDIA/CUDA extrapolation)",
            "CLM_AB11_QWEN_LEARNED_TRIGGER_NGRAM_SPEC_WIN verified in isolated harness only (qserve.py production serving untouched)",
        ],
    }

    return {
        "schema_version": "phase-ad9-permanent-coverage-inventory-v1",
        "date_utc": "2026-12-22",
        "base_ac_tip_sha": "eef266acef3b740694ecfa7decd8609c8e90504a",
        "early_ad_checkpoint_sha": "296c3cc83b53630c25fda1ecdb7267250323796a",
        "source_evidence_audit_summary": csv_summary,
        "summary_counts": {
            "total_claims": len(claims),
            "by_theme": by_theme,
            "by_classification": by_class,
            "total_phase_slots_a_to_ad": len(phase_timeline),
        },
        "remaining_coverage_gaps": remaining_gaps,
        "phase_timeline_a_to_ad": phase_timeline,
        "claims": claims,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-evidence-csv", type=Path, default=None)
    ap.add_argument("--out-inventory", type=Path, default=DEFAULT_INVENTORY_OUT)
    ap.add_argument("--out-receipt", type=Path, default=DEFAULT_RECEIPT_OUT)
    args = ap.parse_args()

    inv = build_coverage_inventory(args.source_evidence_csv)
    args.out_inventory.parent.mkdir(parents=True, exist_ok=True)
    inv_bytes = (json.dumps(inv, indent=2) + "\n").encode("utf-8")
    args.out_inventory.write_bytes(inv_bytes)
    inv_sha = hashlib.sha256(inv_bytes).hexdigest()

    receipt = {
        "phase": "AD9_permanent_coverage_inventory",
        "inventory_path": str(args.out_inventory.relative_to(REPO_ROOT)),
        "inventory_sha256": inv_sha,
        "summary_counts": inv["summary_counts"],
        "remaining_coverage_gaps": inv["remaining_coverage_gaps"],
    }
    args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.out_receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
