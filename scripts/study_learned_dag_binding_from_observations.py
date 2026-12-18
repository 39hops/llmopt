"""Phase S Suite 5 Driver: END-TO-END-LEARNED-DAG-BINDING-FROM-OBSERVATIONS-1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.learned_dag_binding_from_observations import (  # noqa: E402
    run_end_to_end_learned_dag_binding_study,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase S Suite 5 hidden-schedule DAG binding from observations.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT
        / "logs"
        / "research_2026_12_18s"
        / "end_to_end_learned_dag_binding1_hidden_schedule_and_reuse.json",
    )
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res = run_end_to_end_learned_dag_binding_study()
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} (all_verdicts_pass={res['all_verdicts_pass']}, wall_s={res['total_wall_s']})")
    return 0 if res["all_verdicts_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
