#!/usr/bin/env python3
"""Phase T4 Entry Point: Structured 1-Block Transformers, Position/Token/Delay Randomization, and Fast Kernels (`2026-12-18T`)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_t_structured_transformers_and_kernels import (  # noqa: E402
    run_phase_t4_structured_transformers_and_kernels,
)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    out_dir = REPO_ROOT / "logs" / "research_2026_12_18t"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_t4_structured_transformers_and_kernels0.json"

    res = run_phase_t4_structured_transformers_and_kernels(REPO_ROOT, resume=not args.no_resume)
    txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if "/Users/" in txt:
        raise RuntimeError("Host path leak `/Users/` detected in Phase T4 JSON receipt!")
    out_path.write_text(txt, encoding="utf-8")
    print(
        f"[phase-t4] wrote {out_path.relative_to(REPO_ROOT)} "
        f"(all_verdicts_pass={res['all_verdicts_pass']}, wall={res['resource_accounting']['total_wall_s']}s)"
    )
    if not res["all_verdicts_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
