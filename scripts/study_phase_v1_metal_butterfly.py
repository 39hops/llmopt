"""Driver for Phase V1 Flagship A: Fused Apple Metal Learned-Phase & Paley-12 Mixed-Hadamard Butterflies."""

from __future__ import annotations

import json
from pathlib import Path

from llmopt.weightspace.phase_v1_metal_butterfly import run_phase_v1_metal_butterfly_study


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    res = run_phase_v1_metal_butterfly_study(repo_root)
    e2e = res["v1_2_to_v1_4_operator_grid_choreographies_and_e2e_decode"][
        "trained_4block_lm_e2e_kv_cached_decode_and_prefill"
    ]
    tr = res["v1_5_reversible_metal_backward_and_full_training_speedup"][
        "full_4block_training_wall_comparison_50steps"
    ]
    print(
        json.dumps(
            {
                "experiment_id": res["experiment_id"],
                "d256_m16_r4_short_ctx_decode": e2e["d256_m16_r4"]["short_ctx32_gen48"],
                "d128_real_givens_r4_short_ctx_decode": e2e["d128_real_givens_r4"]["short_ctx32_gen48"],
                "training_speedups": tr,
                "paley12_d192_lm": res["v1_7_paley12_mixed_hadamard_192_384_768"][
                    "four_block_d192_lm_comparison_180steps"
                ],
                "all_verdicts_pass": res["all_verdicts_pass"],
                "total_wall_s": res["total_wall_s"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
