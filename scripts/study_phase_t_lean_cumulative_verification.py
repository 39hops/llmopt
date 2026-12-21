#!/usr/bin/env python3
"""Phase T Cumulative Lean 4 Verification Entry Point (`240 / 240` propositions, `2026-12-18T`)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_t_lean_cumulative_verification import (  # noqa: E402
    run_phase_t_cumulative_lean_240_verification,
)


def main() -> None:
    out_dir = REPO_ROOT / "logs" / "research_2026_12_18t"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_t_lean_cumulative_240_verification0.json"

    res = run_phase_t_cumulative_lean_240_verification(REPO_ROOT)
    txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if "/Users/" in txt:
        raise RuntimeError("Host path leak `/Users/` detected in Phase T Lean JSON receipt!")
    out_path.write_text(txt, encoding="utf-8")
    print(
        f"[phase-t-lean] wrote {out_path.relative_to(REPO_ROOT)} "
        f"(all_verdicts_pass={res['all_verdicts_pass']}, "
        f"cumulative={res['cumulative_lean_propositions_verified']}/240, "
        f"wall={res['total_cumulative_compile_wall_s']}s)"
    )
    if not res["all_verdicts_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
