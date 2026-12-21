#!/usr/bin/env python3
"""Phase T3 (Flagship) Entry Point: Algorithm Discovery vs Recall, Sealed Transfer (`n=64..4096`),
AST-Bound Formal Verification (`Axiom IV=11` + `Lean 4` + `C++23`), Equal-Compute Plateau Fork
Hypothesis Test (`live MLX LoRA`), and Isolated Decoder Workload Self-Application (`2026-12-18T`)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.weightspace.phase_t_algorithm_discovery_plateau_and_self_opt import (  # noqa: E402
    run_phase_t3_flagship_discovery_plateau_and_self_opt,
)


def main() -> None:
    out_dir = REPO_ROOT / "logs" / "research_2026_12_18t"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_t3_flagship_discovery_plateau_and_self_opt0.json"

    res = run_phase_t3_flagship_discovery_plateau_and_self_opt(REPO_ROOT)
    txt = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if "/Users/" in txt:
        raise RuntimeError("Host path leak `/Users/` detected in Phase T3 JSON receipt!")
    out_path.write_text(txt, encoding="utf-8")
    print(
        f"[phase-t3] wrote {out_path.relative_to(REPO_ROOT)} "
        f"(all_verdicts_pass={res['all_verdicts_pass']}, "
        f"llm_calls={res['resource_accounting']['total_local_mlx_llm_calls']}, "
        f"wall={res['resource_accounting']['total_wall_s']}s)"
    )
    if not res["all_verdicts_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
