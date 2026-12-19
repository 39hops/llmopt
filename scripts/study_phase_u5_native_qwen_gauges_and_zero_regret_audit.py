#!/usr/bin/env python3
"""CLI runner for Phase U5 (`NATIVE-QWEN-GAUGES-ZERO-REGRET-AUDIT-AND-ISOLATED-BUTTERFLY-0`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_u5_native_qwen_gauges_and_zero_regret_audit import (  # noqa: E402
    run_phase_u5_native_qwen_study,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase U5 Native Qwen Gauges, T5 Audit & Isolated Butterfly")
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "logs" / "research_2026_12_19u" / "phase_u5_native_qwen_gauges_and_audit0.json",
    )
    args = ap.parse_args()

    res = run_phase_u5_native_qwen_study(REPO_ROOT)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(res, indent=2, sort_keys=True) + "\n"
    assert "/Users/" not in raw, "Host path leak in U5 receipt!"
    args.out.write_text(raw, encoding="utf-8")
    print(f"[U5] Wrote {args.out.relative_to(REPO_ROOT)} ({len(raw):,} B) in {res['resource_accounting']['total_wall_s']:.1f} s.")


if __name__ == "__main__":
    main()
