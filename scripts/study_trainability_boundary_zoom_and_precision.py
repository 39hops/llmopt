"""Phase S Suite 3 Driver: TRAINABILITY-BOUNDARY-ZOOM-0 & Misiurewicz Tip Precision Control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.trainability_boundary_zoom_and_precision import (  # noqa: E402
    run_phase_s_suite_3_all,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase S Suite 3 trainability boundary zoom & precision control.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "logs" / "research_2026_12_18s" / "trainability_boundary_zoom0_2d_decoder_and_misiurewicz_prec.json",
    )
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res = run_phase_s_suite_3_all()
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} (all_verdicts_pass={res['all_verdicts_pass']}, wall_s={res['total_wall_s']})")
    return 0 if res["all_verdicts_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
