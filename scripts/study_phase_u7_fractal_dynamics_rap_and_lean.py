#!/usr/bin/env python3
"""CLI runner for Phase U7 & Cumulative 250-Proposition Lean 4 Verification (`FRACTAL-DYNAMICS-JOINT-RAP-AND-LEAN-250-0`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_u7_fractal_dynamics_rap_and_lean import (  # noqa: E402
    run_phase_u7_and_lean_study,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase U7 Fractal Dynamics, Joint RAP & Lean 250 Suite")
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "logs" / "research_2026_12_19u" / "phase_u7_fractal_dynamics_rap_and_lean0.json",
    )
    args = ap.parse_args()

    res = run_phase_u7_and_lean_study(REPO_ROOT)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(res, indent=2, sort_keys=True) + "\n"
    assert "/Users/" not in raw, "Host path leak in U7 receipt!"
    args.out.write_text(raw, encoding="utf-8")
    l_sec = res["u7_4_lean4_cumulative_250_formal_verification"]
    print(
        f"[U7+Lean] Verified {l_sec['cumulative_lean_propositions_verified']}/250 Lean propositions "
        f"(zero_sorry={l_sec['zero_sorry']}, zero_native_decide={l_sec['zero_native_decide']}) "
        f"in {res['resource_accounting']['total_wall_s']:.1f} s -> {args.out.relative_to(REPO_ROOT)}"
    )


if __name__ == "__main__":
    main()
