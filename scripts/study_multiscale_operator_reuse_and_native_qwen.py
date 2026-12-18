"""Phase S Suite 4 Driver: MULTISCALE-OPERATOR-REUSE-0 & NATIVE-HIDDEN-STATE-SHARED-SUBSPACE-CALIBRATION-1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.multiscale_operator_reuse_and_native_qwen import (  # noqa: E402
    run_phase_s_suite_4_all,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase S Suite 4 multiscale operator reuse & native Qwen study.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT
        / "logs"
        / "research_2026_12_18s"
        / "multiscale_operator_reuse0_sierpinski_and_native_qwen_wkdl2.json",
    )
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res = run_phase_s_suite_4_all(ROOT)
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} (all_verdicts_pass={res['all_verdicts_pass']}, wall_s={res['total_wall_s']})")
    return 0 if res["all_verdicts_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
