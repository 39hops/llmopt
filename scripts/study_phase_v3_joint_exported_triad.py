"""Run Phase V3: Single Exported Checkpoint Triad, Multi-Seed Deduplicated Confirmation & Qwen/Hybrid Continuations (`2026-12-19V`)."""

from __future__ import annotations

import json
from pathlib import Path

from llmopt.weightspace.phase_v3_joint_exported_triad import (
    run_phase_v3_joint_exported_triad_study,
)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    res = run_phase_v3_joint_exported_triad_study(repo_root)
    summary = {
        "experiment_id": res["experiment_id"],
        "locked_artifact_manifest": res["v3_3_locked_single_artifact_manifest"],
        "primary_contrast_5_seeds": res["v3_2_paired_multiseed_training_and_confirmation"][
            "primary_contrast_5_paired_seeds"
        ],
        "all_verdicts_pass": res["all_verdicts_pass"],
        "total_wall_s": res["total_wall_s"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
