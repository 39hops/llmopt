#!/usr/bin/env python3
"""CLI driver for Phase S Suite 6 (`MOD5-EXHAUSTIVE-ORBIT-STREAM-STAGE1-3-CENSUS-3` & Lean 4 `230 / 230`).

Supports deterministic resumable 20-shard streaming:
  .venv/bin/python scripts/study_mod5_exhaustive_10m_orbit_stream_and_lean_s.py \
      --resume --num-shards 20 --shard-dir logs/mod5_exhaustive_2026_12_18s
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.mod5_exhaustive_10m_orbit_stream_and_lean_s import (  # noqa: E402
    run_mod5_exhaustive_10m_orbit_stream_and_lean_s_suite,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase S Suite 6 exhaustive Mod-5 20-shard stream & Lean 230.")
    parser.add_argument(
        "--shard-dir",
        type=str,
        default="logs/mod5_exhaustive_2026_12_18s",
        help="Directory for per-shard JSON checkpoints and master manifest.",
    )
    parser.add_argument("--num-shards", type=int, default=20, help="Number of deterministic bucket shards (default: 20).")
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=25000,
        help="Max Stage-3 Diagonal-Blowup Weyl-Ray CAD nodes per Stage-1 survivor.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Resume from existing verified complete shard JSON files (default: enabled).",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Force recomputation of all shards from scratch.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="logs/research_2026_12_18s/mod5_exhaustive_10146710_census3_and_lean_phase_s.json",
        help="Output JSON receipt path.",
    )
    args = parser.parse_args()

    shard_dir = Path(args.shard_dir)
    if not shard_dir.is_absolute():
        shard_dir = REPO_ROOT / shard_dir
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    receipt = run_mod5_exhaustive_10m_orbit_stream_and_lean_s_suite(
        repo_root=REPO_ROOT,
        shard_dir=shard_dir,
        num_shards=int(args.num_shards),
        max_nodes_per_orbit=int(args.max_nodes),
        resume=bool(args.resume),
    )
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (all_verdicts_pass={receipt['all_verdicts_pass']}, wall_s={receipt['total_wall_s']})")
    return 0 if receipt["all_verdicts_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
