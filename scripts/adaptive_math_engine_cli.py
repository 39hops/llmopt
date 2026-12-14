"""Standalone Usable CLI for Flagship A (`CERTIFIED-ADAPTIVE-MATHEMATICAL-COMPUTATION-ENGINE-0`, `§4`):

Usage:
  .venv/bin/python scripts/adaptive_math_engine_cli.py actions
  .venv/bin/python scripts/adaptive_math_engine_cli.py pack <raw_query.json> <cold_artifact.came.json>
  .venv/bin/python scripts/adaptive_math_engine_cli.py inspect <cold_artifact.came.json>
  .venv/bin/python scripts/adaptive_math_engine_cli.py solve <cold_artifact.came.json> [--out <result.json>]

Operates strictly on cold serialized `CAME_v1` mathematical query artifacts with zero supplied
regime labels and zero benchmark reference answers, outputting prospective certified error bounds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.certified_adaptive_engine_resistor_schur_and_mesh_hpt import (  # noqa: E402
    CertifiedAdaptiveMathEngine,
    ENGINE_ACTIONS_14,
    serialize_cold_engine_query,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adaptive_math_engine_cli",
        description="Flagship A 14-action Certified Adaptive Mathematical Computation Engine CLI.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    sub.add_parser("actions", help="List the 14 supported mathematical execution actions.")

    p_pack = sub.add_parser("pack", help="Pack a label-free JSON query into a SHA-256-sealed CAME_v1 artifact.")
    p_pack.add_argument("input_json", type=Path, help="Input label-free JSON query specification.")
    p_pack.add_argument("output_came", type=Path, help="Output CAME_v1 cold artifact path.")

    p_insp = sub.add_parser("inspect", help="Inspect a cold CAME_v1 query artifact and rank candidate actions.")
    p_insp.add_argument("artifact", type=Path, help="Input CAME_v1 cold artifact path.")

    p_solve = sub.add_parser("solve", help="Solve and prospectively certify a cold CAME_v1 query artifact.")
    p_solve.add_argument("artifact", type=Path, help="Input CAME_v1 cold artifact path.")
    p_solve.add_argument("--out", type=Path, default=None, help="Optional output JSON receipt path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    engine = CertifiedAdaptiveMathEngine()

    if args.subcommand == "actions":
        payload = {"supported_actions": list(ENGINE_ACTIONS_14), "count": len(ENGINE_ACTIONS_14)}
        print(json.dumps(payload, indent=2))
        return 0

    if args.subcommand == "pack":
        raw_q = json.loads(args.input_json.read_text(encoding="utf-8"))
        sealed = serialize_cold_engine_query(raw_q)
        args.output_came.write_bytes(sealed)
        print(json.dumps({"status": "PACKED", "bytes": len(sealed), "artifact": args.output_came.name}))
        return 0

    if args.subcommand == "inspect":
        plan = engine.inspect_cold_artifact(args.artifact.read_bytes())
        print(json.dumps(plan, indent=2))
        return 0

    if args.subcommand == "solve":
        result = engine.solve_cold_artifact(args.artifact.read_bytes())
        rendered = json.dumps(result, indent=2)
        if args.out is not None:
            args.out.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
