"""Driver for Phase V0 PR #33 & Phase U independent audit closure (`logs/research_2026_12_19v/phase_v0_audit_closure.json`)."""

from __future__ import annotations

import json
from pathlib import Path

from llmopt.weightspace.phase_v0_audit_closure import run_phase_v0_audit_closure


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    res = run_phase_v0_audit_closure(repo_root)
    print(
        json.dumps(
            {
                "experiment_id": res["experiment_id"],
                "corrected_pr33_branch_head": res["corrected_pr33_branch_head"],
                "integrated_phase_v_merge_head": res["integrated_phase_v_merge_head"],
                "closure_table_schema_check": res["closure_table_schema_check"],
                "claim_ledger_summary": res["claim_ledger_summary"],
                "u3_remaining_5_ids": res["v0_1_u3_96_hcone_bijection_replay"]["validated_remaining_open_ids"],
                "u5_bias_aware_gqa_flips": res["v0_4_u5_qwen25_05b_bias_aware_gqa_gauge_audit"][
                    "valid_bias_aware_gqa_v_o_24layers"
                ]["overall_token_flip_rate"],
                "all_verdicts_pass": res["all_verdicts_pass"],
                "total_wall_s": res["total_wall_s"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
