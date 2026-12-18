#!/usr/bin/env python3
"""Phase T2 Entry Point: `MOD5-STAGE4-BILINEAR-CROSS-RATIO-CAD-358-0` (`2026-12-18T`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_t_mod5_stage4_audit_and_cad import (  # noqa: E402
    run_phase_t2_mod5_stage4_audit_and_cad,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-nodes", type=int, default=750)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    out_dir = REPO_ROOT / "logs" / "research_2026_12_18t"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_t2_mod5_stage4_audit_and_cad0.json"

    res = run_phase_t2_mod5_stage4_audit_and_cad(
        REPO_ROOT,
        stage4_max_nodes_per_chamber=args.max_nodes,
        resume=not args.no_resume,
    )
    txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if "/Users/" in txt:
        raise RuntimeError("Host path leak `/Users/` detected in Phase T2 JSON receipt!")
    out_path.write_text(txt, encoding="utf-8")
    c_info = res["stage4_simplex_surjection_exact_rational_exclusions"]
    print(
        f"[phase-t2] wrote {out_path.relative_to(REPO_ROOT)} "
        f"(all_verdicts_pass={res['all_verdicts_pass']}, "
        f"s4_closed={c_info['orbits_closed_and_verified_in_python_fraction_of_358']}/358, "
        f"rem_open={c_info['orbits_remaining_open_of_358']}, "
        f"wall={res['resource_accounting']['total_wall_s']}s)"
    )
    if not res["all_verdicts_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
