"""CLI driver for Phase AA Independent First Pass (`--stage pretest` or `--stage posttest`).

Stage `pretest` (before Commit 1):
  Generates the 12-model opaque 48-unit cohort, runs the isolated blind proposer
  (`python -I`, zero `llmopt` / `scipy` imports), and freezes bases, coefficients,
  costs, null searches, single-coefficient intervention grid, and predictions
  without opening `test_tokens`.

Stage `posttest` (after Commit 1):
  Verifies clean git tree + Commit-1 SHA-256 locks and evaluates frozen artifacts
  on the sealed test set with zero retuning across all 4 claim levels.
"""

from __future__ import annotations

import argparse
import json

from llmopt.weightspace import phase_aa1_posttest_evaluator as _post
from llmopt.weightspace import phase_aa1_pretest_freeze as _pre


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase AA Independent First Pass runner")
    parser.add_argument("--stage", choices=("pretest", "posttest"), required=True)
    args = parser.parse_args()
    if args.stage == "pretest":
        out = _pre.run_pretest_freeze()
        print(json.dumps(out, indent=2))
    else:
        out = _post.run_posttest_evaluation()
        print(
            json.dumps(
                {
                    "experiment_id": out["experiment_id"],
                    "pretest_commit_sha": out["pretest_commit_sha"],
                    "headline_summary": out["headline_summary"],
                    "summary_table": out["summary_table"],
                    "wall_ms": out["wall_ms"],
                    "scipy_imported": out["scipy_imported"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
