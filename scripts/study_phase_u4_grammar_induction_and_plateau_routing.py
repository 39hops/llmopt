#!/usr/bin/env python3
"""CLI runner for Phase U4 (`GRAMMAR-INDUCTION-GATED-ROUTING-AND-REPLAY-PLATEAU-0`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_u4_grammar_induction_and_plateau_routing import (  # noqa: E402
    run_phase_u4_grammar_induction_study,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase U4 Grammar Induction, Gated Routing & Replay Plateau Study")
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "logs" / "research_2026_12_19u" / "phase_u4_grammar_induction_and_plateau_routing0.json",
    )
    args = ap.parse_args()

    res = run_phase_u4_grammar_induction_study()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(res, indent=2, sort_keys=True) + "\n"
    assert "/Users/" not in raw, "Host path leak in U4 receipt!"
    args.out.write_text(raw, encoding="utf-8")
    arms = res["seven_arm_sealed_transfer_52tasks"]
    print(
        f"[U4] Weak L0: {arms['1_Fixed_Weak_Flat_L0']['total_sealed_solved']}/52, "
        f"Uncond Learned: {arms['3_Learned_Grammar_Unconditional_NoGate']['total_sealed_solved']}/52, "
        f"Gated+Reserved: {arms['6_Gated_Learned_Grammar_Reserved_L0']['total_sealed_solved']}/52, "
        f"Router+Abstain: {arms['7_Learned_Specialist_Generalist_Router_Abstain']['total_sealed_solved']}/52 "
        f"(false_transfer={arms['7_Learned_Specialist_Generalist_Router_Abstain']['total_false_transfer']}) "
        f"in {res['resource_accounting']['total_wall_s']:.2f} s."
    )


if __name__ == "__main__":
    main()
