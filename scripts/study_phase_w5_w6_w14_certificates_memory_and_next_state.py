#!/usr/bin/env python3
"""CLI driver for Phase W5, W6, and W14 (`Winner Certificates, KV Memory Policies & Next-State Counterexamples`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_w5_w6_w14_certificates_memory_and_next_state import (
    run_phase_w5_w6_w14_study,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT
        / "logs"
        / "research_2026_12_20w"
        / "phase_w5_w6_w14_certificates_memory_and_next_state0.json",
    )
    args = ap.parse_args()
    res = run_phase_w5_w6_w14_study(args.out)
    summary = {
        "all_verdicts_pass": res["all_verdicts_pass"],
        "total_wall_s": res["total_wall_s"],
        "verdicts": res["verdicts"],
        "w6_trained_replacements": res["w6_memory_without_full_kv"][
            "trained_replacement_architectures_associative_recall"
        ],
        "w14_cheapest_states": res["w14_usable_next_state_and_counterexample_loop"][
            "w14_3_training_proposer_cheapest_sufficient_state"
        ]["cheapest_tested_state_by_requirement"],
    }
    print(json.dumps(summary, indent=2))
    return 0 if res["all_verdicts_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
