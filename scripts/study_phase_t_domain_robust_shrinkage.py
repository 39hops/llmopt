#!/usr/bin/env python3
"""Phase T5 Entry Point: `DOMAIN-ROBUST-SHRINKAGE-SHARED-SUBSPACE-0` (`2026-12-18T`)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_t_domain_robust_shrinkage import (  # noqa: E402
    run_phase_t5_domain_robust_shrinkage,
)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    out_dir = REPO_ROOT / "logs" / "research_2026_12_18t"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_t5_domain_robust_shrinkage0.json"

    res = run_phase_t5_domain_robust_shrinkage(REPO_ROOT, resume=not args.no_resume)
    txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if "/Users/" in txt:
        raise RuntimeError("Host path leak `/Users/` detected in Phase T5 JSON receipt!")
    out_path.write_text(txt, encoding="utf-8")
    print(
        f"[phase-t5] wrote {out_path.relative_to(REPO_ROOT)} "
        f"(all_verdicts_pass={res['all_verdicts_pass']}, wall={res['resource_accounting']['total_wall_s']}s)"
    )
    if not res["all_verdicts_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
