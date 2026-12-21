#!/usr/bin/env python3
"""Phase T6 Entry Point: Optimizer Gauge Geometry, Automatic Transformation Inference, and Downstream Tests (`2026-12-18T`)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_t_optimizer_gauge_geometry import (  # noqa: E402
    run_phase_t6_optimizer_gauge_geometry,
)


def main() -> None:
    out_dir = REPO_ROOT / "logs" / "research_2026_12_18t"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_t6_optimizer_gauge_geometry0.json"

    res = run_phase_t6_optimizer_gauge_geometry()
    txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if "/Users/" in txt:
        raise RuntimeError("Host path leak `/Users/` detected in Phase T6 JSON receipt!")
    out_path.write_text(txt, encoding="utf-8")
    print(
        f"[phase-t6] wrote {out_path.relative_to(REPO_ROOT)} "
        f"(all_verdicts_pass={res['all_verdicts_pass']}, wall={res['resource_accounting']['total_wall_s']}s)"
    )
    if not res["all_verdicts_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
