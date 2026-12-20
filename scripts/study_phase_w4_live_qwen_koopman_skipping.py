#!/usr/bin/env python3
"""Driver for Phase W4 (`Can a Koopman Model Accelerate an Actual LLM?` on live Qwen2.5-0.5B + Qwen3-30B-A3B)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llmopt.weightspace.phase_w4_live_qwen_koopman_skipping import run_phase_w4_study


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase W4 live Qwen computational skipping study.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("logs/research_2026_12_20w/phase_w4_live_qwen_koopman_skipping0.json"),
    )
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    out_p = (repo_root / args.out) if not args.out.is_absolute() else args.out
    res = run_phase_w4_study(repo_root=repo_root, out_receipt_path=out_p)
    arms = res["w4b_w4c_live_generation_benchmarks"]["arms_summary_12_heldout_prompts_64tok"]
    print(
        json.dumps(
            {
                "all_verdicts_pass": res["all_verdicts_pass"],
                "total_wall_s": res["total_wall_s"],
                "arms_speed_and_steps_avoided": {
                    k: {
                        "mean_tok_s": v["mean_tok_per_s"],
                        "speed_ratio_mean_x": v["e2e_speed_ratio_vs_ordinary_mean_x"],
                        "steps_avoided_of_63": v["serial_target_steps_avoided_of_63"],
                        "emitted_per_block": v["mean_emitted_tokens_per_verify_block"],
                        "exact_of_12": v["exact_reference_output_matches_of_12"],
                        "fp16_near_ties": v["fp16_near_tie_divergences_of_12"],
                        "unexplained_divs": v["unexplained_non_tie_divergences_of_12"],
                    }
                    for k, v in arms.items()
                },
                "qwen3_30b_replication": res["w4b_w4c_live_generation_benchmarks"][
                    "larger_checkpoint_qwen3_30b_a3b_replication"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
