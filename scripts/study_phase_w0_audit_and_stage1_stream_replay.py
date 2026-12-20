#!/usr/bin/env python3
"""Driver for Phase W0 (`W0a` Corrected-Source Audit Package + `W0b` `MOD5-STAGE1-FULL-STREAM-REPLAY-0`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llmopt.weightspace.phase_w0_audit_and_stage1_stream_replay import run_phase_w0_study


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase W0 audit package and Mod-5 Stage-1 full stream replay.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("logs/research_2026_12_20w/phase_w0_audit_and_stage1_replay0.json"),
        help="Output JSON receipt path.",
    )
    parser.add_argument(
        "--stream-dir",
        type=Path,
        default=Path("logs/phase_w0_stage1_stream_2026_12_20w"),
        help="Directory for compact WS1Bv001 Stage-1 binary chunks.",
    )
    parser.add_argument("--workers", type=int, default=10, help="Parallel Python verification workers.")
    parser.add_argument("--pilot-only", action="store_true", help="Run boundary + shard_00 1-shard pilot only.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    res = run_phase_w0_study(
        repo_root=repo_root,
        out_receipt_path=(repo_root / args.out) if not args.out.is_absolute() else args.out,
        stream_dir=(repo_root / args.stream_dir) if not args.stream_dir.is_absolute() else args.stream_dir,
        max_workers=args.workers,
        pilot_only=args.pilot_only,
    )
    s1 = res["w0b_mod5_stage1_full_stream_replay"]["stage1_stream_replay_summary"]
    print(
        json.dumps(
            {
                "all_verdicts_pass": res["all_verdicts_pass"],
                "partitions_completed": s1["partitions_completed"],
                "verified_stage1_orbits": s1["verified_stage1_orbits"],
                "verified_stage3_orbits": s1["verified_stage3_orbits"],
                "verified_stage4_orbits": s1["verified_stage4_orbits"],
                "total_verified_live_orbits": s1["total_verified_live_orbits"],
                "total_ws1b_stream_bytes": s1["total_ws1b_stream_bytes"],
                "python_verify_orbits_per_s": s1["python_verify_orbits_per_s"],
                "total_wall_s": res["total_wall_s"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
