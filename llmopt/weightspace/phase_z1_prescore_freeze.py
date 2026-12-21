"""Phase Z1 Pre-Score Freeze Driver (runs BEFORE Commit 1, zero holdout/6v scoring).

1. Enumerates 5v canonical root-reachable cohort (32,404) and computes the exact
   SHA-256 `[R, T]_{0..9}` family split (138 collision families -> 46 holdout / 92 train).
2. Passes ONLY the 92 training collision families (133 mechanism pairs, NO true
   assignments, NO evaluator readouts, NO holdout graphs, NO 6v graphs) + 16 training
   `old_question_suffices` pairs to `phase_z1_blind_proposer.py` under `python3 -I`.
3. Writes `logs/research_2026_12_21z/phase_z1_prescore_freeze_manifest0.json` and
   `docs/preregs/phase-z-precomparison-independent-pass-2026-12-21z.json`, pinning
   SHA-256 of the blind proposer, cohort/certifier, independent replay checker,
   and frozen post-score evaluator BEFORE Commit 1 (`pre_score_commit`).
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

from llmopt.weightspace import phase_z1_cohort_and_certificates as _zc

REPO_ROOT = Path(__file__).resolve().parents[2]
PROPOSER_PATH = REPO_ROOT / "llmopt" / "weightspace" / "phase_z1_blind_proposer.py"
COHORT_PATH = REPO_ROOT / "llmopt" / "weightspace" / "phase_z1_cohort_and_certificates.py"
REPLAY_PATH = REPO_ROOT / "llmopt" / "weightspace" / "phase_z1_independent_replay_checker.py"
POSTSCORE_PATH = REPO_ROOT / "llmopt" / "weightspace" / "phase_z1_postscore_evaluator.py"
MANIFEST_OUT = REPO_ROOT / "logs" / "research_2026_12_21z" / "phase_z1_prescore_freeze_manifest0.json"
PREREG_OUT = REPO_ROOT / "docs" / "preregs" / "phase-z-precomparison-independent-pass-2026-12-21z.json"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _run_blind_proposer(payload: dict[str, Any], timeout_s: float = 120.0) -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    proc = subprocess.run(
        [sys.executable, "-I", str(PROPOSER_PATH)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
        timeout=timeout_s,
    )
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    if proc.returncode != 0:
        raise RuntimeError(f"Blind proposer failed (rc={proc.returncode}): {proc.stderr[:800]}")
    out = json.loads(proc.stdout)
    out["_subprocess_ms"] = round(elapsed_ms, 3)
    return out


def run_prescore_freeze() -> dict[str, Any]:
    t0 = time.perf_counter()
    split = _zc.build_5v_cohort_and_split()
    graphs = split["graphs"]
    rt_sha_map = split["rt_sha_map"]
    coll_classes_by_rt = split["coll_classes_by_rt"]

    # Build train-only collision pairs (STRICTLY from the 92 training families!).
    train_fam_set = set(split["train_fams"])
    holdout_fam_set = set(split["holdout_fams"])
    assert train_fam_set.isdisjoint(holdout_fam_set)

    train_pairs: list[list[list[list[int]]]] = []
    train_class_count = 0
    for rt_j in split["train_fams"]:
        for sg in coll_classes_by_rt[rt_j]:
            train_class_count += 1
            for a_i in range(len(sg)):
                for b_i in range(a_i + 1, len(sg)):
                    train_pairs.append([graphs[sg[a_i]], graphs[sg[b_i]]])

    # Count holdout families/classes/pairs WITHOUT passing any holdout graphs to the proposer!
    holdout_class_count = sum(len(coll_classes_by_rt[rt_j]) for rt_j in split["holdout_fams"])
    holdout_pair_count = sum(
        len(sg) * (len(sg) - 1) // 2
        for rt_j in split["holdout_fams"]
        for sg in coll_classes_by_rt[rt_j]
    )

    train_ctrl_old_pairs = [[graphs[e["indices"][0]], graphs[e["indices"][1]]] for e in split["ctrl_old_train"]]

    # Invoke blind proposer strictly under `python3 -I` on TRAIN ONLY.
    invent_out = _run_blind_proposer(
        {
            "mode": "train_invent",
            "train_pairs": train_pairs,
            "train_ctrl_old_pairs": train_ctrl_old_pairs,
        },
        timeout_s=180.0,
    )

    manifest = {
        "experiment_id": "phase_z1_prescore_freeze_manifest_2026_12_21z",
        "stage": "PRE_SCORE_FREEZE_BEFORE_HOLDOUT_AND_6V_EVALUATION",
        "base_commit_phase_y": "a5db4bf926deabf0898bf831cde15c09d9b1c104",
        "evaluation_module": "llmopt/weightspace/phase_z1_prescore_freeze.py",
        "evaluation_module_sha256": _sha256_file(Path(__file__).resolve()),
        "scipy_imported": "scipy" in sys.modules,
        "exposure": {
            "prior_session_exposure": "PHASE_S_THROUGH_Y_AUTHOR",
            "comparator_phase_z_material_seen": False,
            "holdout_5v_passed_to_proposer": False,
            "cohort_6v_constructed_or_peeked_before_freeze": False,
        },
        "pinned_module_sha256": {
            "llmopt/weightspace/phase_z1_blind_proposer.py": _sha256_file(PROPOSER_PATH),
            "llmopt/weightspace/phase_z1_cohort_and_certificates.py": _sha256_file(COHORT_PATH),
            "llmopt/weightspace/phase_z1_independent_replay_checker.py": _sha256_file(REPLAY_PATH),
            "llmopt/weightspace/phase_z1_postscore_evaluator.py": _sha256_file(POSTSCORE_PATH),
        },
        "cohort_5v_split_spec": {
            "n_graphs_5v": split["n_graphs_5v"],
            "n_rt_families_total": split["n_rt_families_total"],
            "n_rt_families_with_ge2_graphs": split["n_rt_families_with_ge2_graphs"],
            "n_collision_families": split["n_collision_families"],
            "split_rule": "compact JSON [[R(k),T(k)] for k in 0..9] without spaces, ascending SHA-256, first floor(n_coll_fams/3) held out",
            "n_holdout_families": split["n_holdout_families"],
            "n_train_families": split["n_train_families"],
            "n_train_collision_classes": train_class_count,
            "n_train_collision_pairs": len(train_pairs),
            "n_holdout_collision_classes_count_only": holdout_class_count,
            "n_holdout_collision_pairs_count_only": holdout_pair_count,
            "all_138_collision_family_sha256_sorted": [rt_sha_map[s] for s in split["coll_fams_sorted"]],
            "holdout_46_family_sha256": [rt_sha_map[s] for s in split["holdout_fams"]],
            "train_92_family_sha256": [rt_sha_map[s] for s in split["train_fams"]],
            "ctrl_old_train_16_sha256": [e["rt_sha256"] for e in split["ctrl_old_train"]],
            "ctrl_old_holdout_8_sha256": [e["rt_sha256"] for e in split["ctrl_old_holdout"]],
        },
        "proposer_isolation": {
            "mode": "python3 -I",
            "env": {"PATH": "/usr/bin:/bin"},
            "subprocess_wall_ms": invent_out["_subprocess_ms"],
        },
        "proposer_train_invent_output": {k: v for k, v in invent_out.items() if k != "_subprocess_ms"},
        "frozen_learned_menu_sha256": hashlib.sha256(
            json.dumps(invent_out["frozen_learned_menu"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "peak_rss_bytes": _peak_rss_bytes(),
    }
    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    prereg = {
        "prereg_id": "PHASE-Z-PRECOMPARISON-INDEPENDENT-PASS-2026-12-21Z",
        "base_commit_phase_y": "a5db4bf926deabf0898bf831cde15c09d9b1c104",
        "branch": "feat/phase-z-precomparison-independent-pass",
        "frozen_before_holdout_5v_and_6v_scoring": True,
        "exposure": manifest["exposure"],
        "prescore_manifest_relpath": "logs/research_2026_12_21z/phase_z1_prescore_freeze_manifest0.json",
        "prescore_manifest_sha256": _sha256_file(MANIFEST_OUT),
        "frozen_learned_menu_sha256": manifest["frozen_learned_menu_sha256"],
        "pinned_module_sha256": manifest["pinned_module_sha256"],
        "non_negotiable_rules": {
            "no_scipy": True,
            "no_push_in_precomparison_stage": True,
            "pr33_remains_open_unmerged": True,
            "mod5_dmin5_status": "ON_HOLD_PENDING_EXTERNAL_REVIEW",
            "blind_proposer_isolated_python3_I": True,
            "historical_receipts_immutable": True,
            "axiom_and_main_untouched": True,
        },
        "receipts": [
            "logs/research_2026_12_21z/phase_z0_y5_measurement_repair0.json",
            "logs/research_2026_12_21z/phase_z1_prescore_freeze_manifest0.json",
            "logs/research_2026_12_21z/phase_z1_independent_challenge_postscore0.json",
        ],
    }
    PREREG_OUT.parent.mkdir(parents=True, exist_ok=True)
    PREREG_OUT.write_text(json.dumps(prereg, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = run_prescore_freeze()
    inv = m["proposer_train_invent_output"]
    print(
        json.dumps(
            {
                "status": "OK",
                "manifest": "logs/research_2026_12_21z/phase_z1_prescore_freeze_manifest0.json",
                "prereg": "docs/preregs/phase-z-precomparison-independent-pass-2026-12-21z.json",
                "l0_adequacy": inv["l0_adequacy_check"],
                "adopted_changes": inv["adopted_changes"],
                "rejected_changes": inv["rejected_changes"],
                "train_covered": f"{inv['train_pairs_covered_by_frozen_menu']}/{inv['train_pairs_total']}",
                "frozen_menu_len": len(inv["frozen_learned_menu"]),
                "retained_library_bytes": inv["retained_library_bytes"],
                "total_acquisition_cost": inv["total_acquisition_cost"],
                "total_failure_cost": inv["total_failure_cost"],
                "discovery_ms": inv["discovery_ms"],
                "frozen_learned_menu_sha256": m["frozen_learned_menu_sha256"],
                "wall_s": m["wall_seconds"],
            },
            indent=2,
        )
    )
