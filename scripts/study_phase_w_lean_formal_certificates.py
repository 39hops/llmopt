#!/usr/bin/env python3
"""CLI driver for Phase W Lean 4 Formal Certificates (`PW_CERT_1` through `PW_CERT_8`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_w_lean_formal_certificates import (
    run_phase_w_lean_formal_verification,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "logs" / "research_2026_12_20w" / "phase_w_lean_formal_certificates0.json",
    )
    args = ap.parse_args()
    res = run_phase_w_lean_formal_verification(args.out)
    print(
        json.dumps(
            {
                "all_verdicts_pass": res["all_verdicts_pass"],
                "new_phase_w_theorems_count": res["new_phase_w_theorems_count"],
                "new_phase_w_compile_wall_s": res["new_phase_w_compile_wall_s"],
                "total_wall_s": res["total_wall_s"],
                "verdicts": res["verdicts"],
            },
            indent=2,
        )
    )
    return 0 if res["all_verdicts_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
