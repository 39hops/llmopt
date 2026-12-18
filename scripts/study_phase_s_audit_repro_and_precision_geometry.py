"""Phase S Suite 1 Driver: Phase R Audit Reproduction, CAME_v5, and Algorithm-Induced Precision Geometry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.phase_s_audit_repro_and_precision_geometry import (  # noqa: E402
    run_phase_s_suite_1_all,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase S Suite 1 audit reproduction & precision geometry.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "logs" / "research_2026_12_18s" / "phase_s_audit_errata0_came_v5_and_alg_precision_geom0.json",
    )
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res = run_phase_s_suite_1_all(ROOT)
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} (all_verdicts_pass={res['all_verdicts_pass']}, wall_s={res['total_wall_s']})")
    return 0 if res["all_verdicts_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
