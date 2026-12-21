#!/usr/bin/env python3
"""Phase U0 Entry Point: `PHASE-T4-HAAR-ALIASING-REPAIR-AND-ORIENTATION-REQUALIFICATION-0` (`2026-12-19U`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_u0_haar_repair_and_orientation import (  # noqa: E402
    run_phase_u0_haar_repair_and_orientation,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5, help="Number of fresh uncontended subprocess timing trials")
    parser.add_argument(
        "--out",
        type=str,
        default="logs/research_2026_12_19u/phase_u0_haar_repair_and_orientation0.json",
        help="Output JSON receipt path relative to repo root",
    )
    args = parser.parse_args()

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    res = run_phase_u0_haar_repair_and_orientation(REPO_ROOT, num_fresh_process_trials=args.trials)
    txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if "/Users/" in txt:
        raise RuntimeError("Host path leak `/Users/` detected in Phase U0 JSON receipt!")
    if len(txt.encode("utf-8")) >= 80_000:
        raise RuntimeError(f"Receipt size {len(txt.encode('utf-8'))} B exceeds 80 KB compact budget!")
    out_path.write_text(txt, encoding="utf-8")

    hl = res["u0_5_requalified_uncontended_hardware_benchmarks"]["d4096_headline_comparison"]
    v77 = res["u0_1_to_u0_3_reproduction_and_524160_coeff_verification"]
    print(
        f"[phase-u0] wrote {out_path.relative_to(REPO_ROOT)} "
        f"(all_pass={res['all_verdicts_pass']}, "
        f"mt77_524160_err={v77['mt19937_77_max_abs_err']:.3e}, "
        f"d4096_b64_syn={hl['repaired_haar_synthesis_b64_p50_us']}us [{hl['repaired_haar_synthesis_b64_speedup_vs_materialized_x']}x], "
        f"d4096_b1_syn={hl['repaired_haar_synthesis_b1_p50_us']}us [{hl['repaired_haar_synthesis_b1_speedup_vs_materialized_x']}x], "
        f"wall={res['resource_accounting']['total_wall_s']}s)",
        flush=True,
    )
    if not res["all_verdicts_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
