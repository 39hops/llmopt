"""Standalone Usable CLI for Flagship A (`CERTIFIED-ADAPTIVE-MATHEMATICAL-COMPUTATION-ENGINE`, `CAME_v1`..`CAME_v5`):

Usage:
  .venv/bin/python scripts/adaptive_math_engine_cli.py actions [--engine v2|v3|v4|v5]
  .venv/bin/python scripts/adaptive_math_engine_cli.py pack <raw_query.json> <cold_artifact.came.json> [--schema CAME_v1|CAME_v2|CAME_v3|CAME_v4|CAME_v5]
  .venv/bin/python scripts/adaptive_math_engine_cli.py inspect <cold_artifact.came.json>
  .venv/bin/python scripts/adaptive_math_engine_cli.py solve <cold_artifact.came.json> [--out <result.json>]

Preserves full backward compatibility with `CAME_v1`..`CAME_v4` cold artifacts while dispatching
`CertifiedAdaptiveMathEngineV5` (`ENGINE_ACTIONS_24`, outward `mpmath.iv` + `binary64` half-ULP enclosure & `SHA-256(A, c)` cache binding) on `CAME_v5` artifacts or `actions --engine v5`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.linear_query_alignment_quotient_comms_and_came_v4 import (  # noqa: E402
    ENGINE_ACTIONS_24,
    CertifiedAdaptiveMathEngineV4,
    serialize_cold_engine_query_v4,
)
from llmopt.weightspace.phase_p_reconciliation_typed_bpl_came2_and_248k_sound import (  # noqa: E402
    ENGINE_ACTIONS_14,
    CertifiedAdaptiveMathEngineV2,
    serialize_cold_engine_query_v2,
)
from llmopt.weightspace.phase_q_reconciliation_exact_integrity_and_alg_kernels import (  # noqa: E402
    ENGINE_ACTIONS_18,
    CertifiedAdaptiveMathEngineV3,
    serialize_cold_engine_query_v3,
)
from llmopt.weightspace.phase_s_audit_repro_and_precision_geometry import (  # noqa: E402
    ENGINE_ACTIONS_25,
    CertifiedAdaptiveMathEngineV5,
    deserialize_cold_engine_query_v5,
    serialize_cold_engine_query_v5,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adaptive_math_engine_cli",
        description="Flagship A Certified Adaptive Mathematical Computation Engine CLI (CAME_v2..CAME_v5).",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_act = sub.add_parser("actions", help="List supported mathematical execution actions.")
    p_act.add_argument(
        "--engine",
        choices=("v2", "v3", "v4", "v5"),
        default="v2",
        help="Engine generation (v2=14 actions, v3=18 actions, v4=24 actions, v5=25 actions).",
    )

    p_pack = sub.add_parser("pack", help="Pack a label-free JSON query into a SHA-256-sealed cold artifact.")
    p_pack.add_argument("input_json", type=Path, help="Input label-free JSON query specification.")
    p_pack.add_argument("output_came", type=Path, help="Output CAME cold artifact path.")
    p_pack.add_argument(
        "--schema",
        choices=("CAME_v1", "CAME_v2", "CAME_v3", "CAME_v4", "CAME_v5"),
        default="CAME_v2",
        help="Cold artifact schema tag (defaults to CAME_v2 for backward CLI compatibility; pass CAME_v3..CAME_v5 for newer actions).",
    )

    p_insp = sub.add_parser("inspect", help="Inspect a cold CAME_v1..CAME_v5 query artifact and rank candidate actions.")
    p_insp.add_argument("artifact", type=Path, help="Input CAME cold artifact path.")

    p_solve = sub.add_parser("solve", help="Solve and prospectively certify a cold CAME query artifact.")
    p_solve.add_argument("artifact", type=Path, help="Input CAME cold artifact path.")
    p_solve.add_argument("--out", type=Path, default=None, help="Optional output JSON receipt path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.subcommand == "actions":
        if args.engine == "v5":
            payload = {
                "engine_version": "CAME_v5",
                "supported_actions": list(ENGINE_ACTIONS_25),
                "count": len(ENGINE_ACTIONS_25),
            }
        elif args.engine == "v4":
            payload = {
                "engine_version": "CAME_v4",
                "supported_actions": list(ENGINE_ACTIONS_24),
                "count": len(ENGINE_ACTIONS_24),
            }
        elif args.engine == "v3":
            payload = {
                "engine_version": "CAME_v3",
                "supported_actions": list(ENGINE_ACTIONS_18),
                "count": len(ENGINE_ACTIONS_18),
            }
        else:
            payload = {
                "engine_version": "CAME_v2",
                "supported_actions": list(ENGINE_ACTIONS_14),
                "count": len(ENGINE_ACTIONS_14),
            }
        print(json.dumps(payload, indent=2))
        return 0

    if args.subcommand == "pack":
        raw_q = json.loads(args.input_json.read_text(encoding="utf-8"))
        if args.schema == "CAME_v5":
            sealed = serialize_cold_engine_query_v5(raw_q, schema="CAME_v5")
        elif args.schema == "CAME_v4":
            sealed = serialize_cold_engine_query_v4(raw_q, schema="CAME_v4")
        elif args.schema == "CAME_v3":
            sealed = serialize_cold_engine_query_v3(raw_q, schema="CAME_v3")
        else:
            sealed = serialize_cold_engine_query_v2(raw_q, schema=args.schema)
        args.output_came.write_bytes(sealed)
        print(
            json.dumps(
                {
                    "status": "PACKED",
                    "schema": args.schema,
                    "bytes": len(sealed),
                    "artifact": args.output_came.name,
                }
            )
        )
        return 0

    if args.subcommand == "inspect":
        raw_b = args.artifact.read_bytes()
        schema, _ = deserialize_cold_engine_query_v5(raw_b)
        eng: Any = (
            CertifiedAdaptiveMathEngineV5()
            if schema == "CAME_v5"
            else (
                CertifiedAdaptiveMathEngineV4()
                if schema == "CAME_v4"
                else (CertifiedAdaptiveMathEngineV3() if schema == "CAME_v3" else CertifiedAdaptiveMathEngineV2())
            )
        )
        plan = eng.inspect_cold_artifact(raw_b)
        print(json.dumps(plan, indent=2))
        return 0

    if args.subcommand == "solve":
        raw_b = args.artifact.read_bytes()
        schema, _ = deserialize_cold_engine_query_v5(raw_b)
        eng = (
            CertifiedAdaptiveMathEngineV5()
            if schema == "CAME_v5"
            else (
                CertifiedAdaptiveMathEngineV4()
                if schema == "CAME_v4"
                else (CertifiedAdaptiveMathEngineV3() if schema == "CAME_v3" else CertifiedAdaptiveMathEngineV2())
            )
        )
        result = eng.solve_cold_artifact(raw_b)
        rendered = json.dumps(result, indent=2)
        if args.out is not None:
            args.out.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
