#!/usr/bin/env python3
"""Run Phase V9: Human-Checkable Proof Map, Second Checker, Literature Patterns, Self-Discovery & Lean 260/260."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_v9_checkable_proof_map import (  # noqa: E402
    run_phase_v9_checkable_proof_map_study,
)


def main() -> None:
    res = run_phase_v9_checkable_proof_map_study(REPO_ROOT)
    out_dir = REPO_ROOT / "logs" / "research_2026_12_19v"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_v9_checkable_proof_map0.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "receipt": str(out_path.relative_to(REPO_ROOT)),
                "all_verdicts_pass": res["all_verdicts_pass"],
                "cumulative_lean_propositions": res["v9_5_lean4_cumulative_260_formal_verification"][
                    "cumulative_lean_propositions_verified"
                ],
                "wall_s": res["resource_accounting"]["total_wall_s"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
