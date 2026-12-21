#!/usr/bin/env python3
"""Phase T7 Entry Point: Unbiased Random Boundary Sampling, Trajectory-Adaptive Precision, and Sensitivity vs Chaos (`2026-12-18T`)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_t_boundary_sampling_and_adaptive_precision import (  # noqa: E402
    run_phase_t7_boundary_sampling_and_adaptive_precision,
)


def main() -> None:
    resume = "--no-resume" not in sys.argv[1:]
    out_dir = REPO_ROOT / "logs" / "research_2026_12_18t"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_t7_boundary_sampling_and_adaptive_precision0.json"
    cache_path = REPO_ROOT / "logs" / "research_t7_2026_12_18t" / "boundary_zoom_cache.json"

    res = run_phase_t7_boundary_sampling_and_adaptive_precision(
        boundary_cache_path=cache_path,
        resume=resume,
    )
    txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if "/Users/" in txt:
        raise RuntimeError("Host path leak `/Users/` detected in Phase T7 JSON receipt!")
    out_path.write_text(txt, encoding="utf-8")
    print(
        f"[phase-t7] wrote {out_path.relative_to(REPO_ROOT)} "
        f"(all_verdicts_pass={res['all_verdicts_pass']}, wall={res['resource_accounting']['total_wall_s']}s)"
    )
    if not res["all_verdicts_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
