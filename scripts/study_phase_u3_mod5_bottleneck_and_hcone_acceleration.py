#!/usr/bin/env python3
"""CLI runner for Phase U3 (`MOD5-101-ORBIT-BOTTLENECK-AND-HCONE-ACCELERATION-0`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_u3_mod5_bottleneck_and_hcone_acceleration import (  # noqa: E402
    run_phase_u3_mod5_bottleneck_and_hcone_study,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase U3 Mod-5 Bottleneck Profile & H-Cone Hyperplane Acceleration")
    ap.add_argument("--max-nodes", type=int, default=1200)
    ap.add_argument("--max-depth", type=int, default=14)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "logs" / "research_2026_12_19u" / "phase_u3_mod5_bottleneck_and_hcone0.json",
    )
    args = ap.parse_args()

    res = run_phase_u3_mod5_bottleneck_and_hcone_study(
        REPO_ROOT, hcone_max_nodes=args.max_nodes, hcone_max_depth=args.max_depth
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(res, indent=2, sort_keys=True) + "\n"
    assert "/Users/" not in raw, "Host path leak in U3 receipt!"
    args.out.write_text(raw, encoding="utf-8")
    h_sec = res["hcone_z9_hyperplane_acceleration_results"]
    print(
        f"[U3] Newly closed & Python-int-verified: {h_sec['newly_closed_and_python_exact_verified_orbits_of_101']} / 101 "
        f"(remaining open: {h_sec['remaining_open_orbits_after_u3']} orbits = {h_sec['remaining_open_original_pairs_after_u3']} pairs) "
        f"in {res['resource_accounting']['total_wall_s']:.2f} s -> {args.out.relative_to(REPO_ROOT)}"
    )


if __name__ == "__main__":
    main()
