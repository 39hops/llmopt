"""CLI runner for Phase T1: neural DAG synthesis ablation, budget curves, fresh families & macro induction."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_t_learned_dag_ablation_and_macros import (
    run_phase_t1_learned_dag_ablation_and_macros,
)


def main() -> None:
    out_dir = REPO_ROOT / "logs" / "research_2026_12_18t"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_t1_learned_dag_ablation_and_macros0.json"

    res = run_phase_t1_learned_dag_ablation_and_macros(REPO_ROOT)
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[phase-t1] wrote {out_path.relative_to(REPO_ROOT)} (all_verdicts_pass={res['all_verdicts_pass']}, wall={res['total_wall_s']}s)")
    if not res["all_verdicts_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
