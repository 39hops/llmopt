"""Driver for Phase V2: Shared Token Table Compression & Tammes/Thomson Angular Crowding Diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

from llmopt.weightspace.phase_v2_shared_token_table import run_phase_v2_shared_token_table_study


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    res = run_phase_v2_shared_token_table_study(repo_root)
    arms_summary = {
        k: {
            "total_model_bytes": v["total_model_bytes_with_m16_r4_body"],
            "overall_nats": v["stratified_quality"]["overall_nats"],
            "rare_nats": v["stratified_quality"]["rare_tokens_nats"],
            "excess_nats": v["excess_overall_nats_vs_fp16_table"],
            "lookup_us": v["stage_latencies_b1"]["embedding_lookup_b1_p50_us"],
            "proj_us": v["stage_latencies_b1"]["full_vocab_projection_b1_p50_us"],
        }
        for k, v in res["eight_tied_table_arms_on_d256_m16_r4"].items()
    }
    print(
        json.dumps(
            {
                "experiment_id": res["experiment_id"],
                "byte_offset_audit": res["byte_offset_audit_d256"],
                "arms_summary": arms_summary,
                "angular_penalty_decision": res["tammes_thomson_weak_angular_penalty_control_d128"]["decision"],
                "all_verdicts_pass": res["all_verdicts_pass"],
                "total_wall_s": res["total_wall_s"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
