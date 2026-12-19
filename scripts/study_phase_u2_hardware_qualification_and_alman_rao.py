#!/usr/bin/env python3
"""CLI runner for Phase U2 (`HARDWARE-QUALIFICATION-132X-AND-ALMAN-RAO-0`).

Must be executed with ZERO competing background jobs!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_u2_hardware_qualification_and_alman_rao import (  # noqa: E402
    run_phase_u2_hardware_qualification,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase U2 Uncontended Hardware Qualification & Alman-Rao")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "logs" / "research_2026_12_19u" / "phase_u2_hardware_qualification_and_alman_rao0.json",
    )
    args = ap.parse_args()

    res = run_phase_u2_hardware_qualification(REPO_ROOT, trials=args.trials)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(res, indent=2, sort_keys=True) + "\n"
    assert "/Users/" not in raw, "Host path leak in U2 receipt!"
    args.out.write_text(raw, encoding="utf-8")
    print(f"[U2] Wrote {args.out.relative_to(REPO_ROOT)} ({len(raw):,} B) in {res['resource_accounting']['total_wall_s']:.1f} s.")


if __name__ == "__main__":
    main()
