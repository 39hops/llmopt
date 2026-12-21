"""CLI runner for Phase T0: numerical errata, outward bound repair, split gates & claim ledger audit."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_t_numerical_errata_and_claim_ledger import (
    run_phase_t0_numerical_errata_and_claim_ledger,
)


def main() -> None:
    out_dir = REPO_ROOT / "logs" / "research_2026_12_18t"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_t0_numerical_errata_and_claim_ledger0.json"

    res = run_phase_t0_numerical_errata_and_claim_ledger(REPO_ROOT)
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[phase-t0] wrote {out_path.relative_to(REPO_ROOT)} (all_verdicts_pass={res['all_verdicts_pass']}, wall={res['total_wall_s']}s)")
    if not res["all_verdicts_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
