#!/usr/bin/env python3
"""Phase T Addendum Entry Point: `MOD5-DEEP-114-ESCALATION-AND-20SHARD-GUARDED-REPLAY-5` (`2026-12-18T`).

Executes:
  1. Pre-multiplication `58`-bit + `__builtin_*_overflow`-guarded replay of all 20 historical Phase S
     interior census shards (`10,146,710` orbits) + `1,743` boundary/linear/equal orbits (`10,148,453`
     live `G400` orbits) with unrestricted Stage-3 certificate export (`0` `<= 85` node cap) and 100%
     independent pure-Python arbitrary-precision rational verification.
  2. Read-only `--resume` from Phase T2's `244` `cap=750` `Fraction`-verified closures, escalating the
     remaining `114` aligned-Weyl Mod-5 orbits through `--max-nodes 15000` and `--escalate-max-nodes 50000`
     plus a `13,400`-restart width-2 counterexample search and exact `Fraction` 5-class boundary-collision
     proof, preserving all existing Phase T receipts untouched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_t_mod5_deep_114_and_20shard_replay import (  # noqa: E402
    run_phase_t_mod5_deep_114_and_20shard_replay,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", default=True, help="Resume from verified cap=750 & shard caches")
    parser.add_argument("--no-resume", action="store_true", help="Disable resume and recompute from scratch")
    parser.add_argument("--max-nodes", type=int, default=15000, help="Tier-1 Stage-4 node cap per chamber (default: 15000)")
    parser.add_argument(
        "--escalate-max-nodes",
        type=int,
        default=50000,
        help="Tier-2 Stage-4 escalation node cap per chamber for surviving orbits (default: 50000)",
    )
    parser.add_argument("--primal-restarts", type=int, default=100, help="Targeted primal restarts per open orbit")
    parser.add_argument("--no-replay-20-shards", action="store_true", help="Skip 20-shard guarded replay")
    parser.add_argument("--shards", type=str, default="", help="Optional comma-separated shard subset for smoke tests")
    parser.add_argument(
        "--out",
        type=str,
        default="logs/research_2026_12_18t/addendum_mod5_deep_114_and_20shard_replay0.json",
        help="Output JSON receipt path (relative to repo root)",
    )
    args = parser.parse_args()

    use_resume = False if args.no_resume else bool(args.resume)
    shard_subset = [int(x) for x in args.shards.split(",") if x.strip()] if args.shards.strip() else None

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    res = run_phase_t_mod5_deep_114_and_20shard_replay(
        REPO_ROOT,
        cap_tier1=args.max_nodes,
        cap_tier2=args.escalate_max_nodes,
        primal_restarts_per_orbit=args.primal_restarts,
        replay_20_shards=not args.no_replay_20_shards,
        shard_ids=shard_subset,
        resume=use_resume,
    )
    txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if "/Users/" in txt:
        raise RuntimeError("Host path leak `/Users/` detected in Phase T Addendum JSON receipt!")
    if len(txt.encode("utf-8")) >= 80_000:
        raise RuntimeError(f"Receipt size {len(txt.encode('utf-8'))} B exceeds 80 KB compact budget!")
    out_path.write_text(txt, encoding="utf-8")

    esc = res["stage4_deep_114_escalation_and_counterexample_audit"]
    rep = res["guarded_20shard_and_boundary_replay"]
    rep_msg = (
        f"shards_verified={rep['unrestricted_stage3_trees_python_exact_verified']}/{rep['unrestricted_stage3_trees_exported_total']} s3_trees, "
        f"overflow_triggers={rep['total_overflow_guard_triggers_across_all_shards']}, "
        if rep is not None
        else "shards_skipped, "
    )
    print(
        f"[phase-t-addendum] wrote {out_path.relative_to(REPO_ROOT)} "
        f"({rep_msg}"
        f"s4_closed={esc['cumulative_stage4_closed_and_fraction_verified_of_358']}/358, "
        f"rem_open={esc['exact_remaining_open_orbits_of_358']}, "
        f"counterexamples={esc['targeted_primal_counterexample_search']['strict_25_of_25_counterexamples_found']}, "
        f"all_pass={res['all_verdicts_pass']}, "
        f"wall={res['resource_accounting']['total_wall_s']}s)",
        flush=True,
    )
    if not res["all_verdicts_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
