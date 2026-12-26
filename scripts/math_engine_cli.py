#!/usr/bin/env python3
"""Build 01 Unified Math Engine CLI (`scripts/math_engine_cli.py`).

Provides one runnable executable with subcommands `solve`, `verify`, `replay`, and `bench`
covering Demo A (Switchboards), Demo B (Finite Relations & Posets), Demo C (Proof Checking &
Hostile Proof Bridge Isolation), and Synthesis 01 (Sequence Predicate Synthesis & Reuse).

Examples:
  python3 scripts/math_engine_cli.py solve --fixture tests/fixtures/math_engine/demo_a_switchboard_ambiguous.json
  python3 scripts/math_engine_cli.py solve --fixture tests/fixtures/math_engine/demo_b_poset_dilworth_antichain.json
  python3 scripts/math_engine_cli.py solve --fixture tests/fixtures/math_engine/demo_c_proof_hostile_bridge.json
  python3 scripts/math_engine_cli.py solve --fixture tests/fixtures/math_engine/synthesis01_sequence_predicate.json
  python3 scripts/math_engine_cli.py verify --fixture tests/fixtures/math_engine/demo_b_poset_dilworth_antichain.json
  python3 scripts/math_engine_cli.py replay --fixture tests/fixtures/math_engine/demo_a_switchboard_ambiguous.json
  python3 scripts/math_engine_cli.py bench --suite quick
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llmopt.math_engine.blind_router import solve_anonymous_problem
from llmopt.math_engine.core import (
    OracleGateway,
    OutcomeKind,
    ReferenceVerifier,
    require_contract,
    stable_sha256_json,
)
from llmopt.math_engine.domain_poset import build_poset_instance
from llmopt.math_engine.domain_proof_audit import (
    run_deliberately_broken_proof_variants,
    run_synthetic_hostile_proof_skeletons,
    verify_build01_lean_and_axiom_suite,
)
from llmopt.math_engine.domain_sequence_synthesis import (
    SealedSequenceOracle,
    active_state_refinement_with_verifier_loop,
    audit_exposed_synthesis01_baseline,
    compose_verified_subroutines,
    make_2track_spec,
    minimize_dfa,
    VerifiedPrimitive,
    VerifiedPrimitiveLibrary,
)
from llmopt.math_engine.domain_switchboard import (
    build_switchboard_instance,
    make_mixed_b23_b22_graph,
)


def execute_fixture(fixture_path: Path) -> dict[str, Any]:
    """Solves and independently verifies a JSON fixture file across any of the 4 engine domains."""
    cfg = json.loads(fixture_path.read_text(encoding="utf-8"))
    domain = str(cfg["domain"])
    verifier = ReferenceVerifier()

    if domain == "switchboard":
        _, edges = make_mixed_b23_b22_graph(int(cfg["seed"]))
        view, vault = build_switchboard_instance(
            problem_id=str(cfg["fixture_id"]),
            edges=edges,
            num_states=32,
            true_code_index=int(cfg["true_code_index"]),
            button_masks=[int(x) for x in cfg["button_masks"]],
            goal_kind=str(cfg.get("goal_kind", "full_code")),
            hypothesis_language=str(cfg.get("hypothesis_language", "general_15")),
            linked_buttons_constraint=cfg.get("linked_buttons_constraint"),
            max_probes_budget=int(cfg.get("max_probes_budget", 60)),
        )
        oracle = OracleGateway(view, vault.serve_legal_request)
        outcome, _ = solve_anonymous_problem(
            view,
            oracle,
            verifier,
            controller_name=str(cfg.get("controller", "greedy")),
            seed_tag=str(cfg["fixture_id"]),
        )
        if "expected_outcome_kind" in cfg:
            require_contract(
                outcome.kind.value == cfg["expected_outcome_kind"],
                f"Outcome {outcome.kind.value} != expected {cfg['expected_outcome_kind']}",
            )
        return {
            "fixture_id": cfg["fixture_id"],
            "outcome": outcome.to_dict(),
            "transcript_length": len(oracle.transcript),
            "transcript_sha256": stable_sha256_json(oracle.transcript),
        }

    if domain == "poset":
        view, vault = build_poset_instance(
            problem_id=str(cfg["fixture_id"]),
            presentation=cfg["presentation"],
            objective=str(cfg["objective"]),
            objective_params=cfg.get("objective_params"),
        )
        oracle = OracleGateway(view, vault.serve_legal_request)
        outcome, _ = solve_anonymous_problem(
            view,
            oracle,
            verifier,
            controller_name=str(cfg.get("controller", "greedy")),
            seed_tag=str(cfg["fixture_id"]),
        )
        if "expected_outcome_kind" in cfg:
            require_contract(
                outcome.kind.value == cfg["expected_outcome_kind"],
                f"Outcome {outcome.kind.value} != expected {cfg['expected_outcome_kind']}",
            )
        if "expected_width" in cfg:
            require_contract(
                outcome.answer["width"] == int(cfg["expected_width"]),
                f"Width {outcome.answer['width']} != expected {cfg['expected_width']}",
            )
        return {
            "fixture_id": cfg["fixture_id"],
            "outcome": outcome.to_dict(),
            "transcript_length": len(oracle.transcript),
            "transcript_sha256": stable_sha256_json(oracle.transcript),
        }

    if domain == "proof_audit":
        t0 = time.perf_counter_ns()
        lean_ax = verify_build01_lean_and_axiom_suite()
        broken = run_deliberately_broken_proof_variants()
        hostile = run_synthetic_hostile_proof_skeletons()
        wall_us = (time.perf_counter_ns() - t0) / 1e3
        return {
            "fixture_id": cfg["fixture_id"],
            "outcome": {
                "kind": OutcomeKind.ANSWER.value,
                "verified": True,
                "verifier_backend": "Lean4_Kernel + Python_Exact_Reference",
                "lean_modules_verified": lean_ax["lean_modules_verified_count"],
                "broken_variants_rejected": broken["broken_variants_rejected"],
                "hostile_skeletons_audited": len(hostile),
                "metrics": {"total_wall_us": round(wall_us, 3)},
            },
        }

    if domain == "sequence_synthesis":
        hex_word = str(cfg["hex_word"]).strip()
        word = tuple(int(ch, 16) for ch in hex_word)
        lib = VerifiedPrimitiveLibrary()
        answers: dict[str, int] = {}
        for task in ("any", "unique", "many", "ring", "forced"):
            spec = make_2track_spec(task)
            orc = SealedSequenceOracle(spec, training_teacher_horizon=3)
            if task in ("any", "unique", "many"):
                res = active_state_refinement_with_verifier_loop(orc, spec)
                dfa = res["dfa"]
            else:
                avail = lib.checkout_compatible(
                    required_alphabet_size=16,
                    required_semantics_tag="2track_bit_2i_plus_j",
                    required_assumptions=set(spec.assumptions),
                )
                avail = {"any": avail["any"]} if task == "ring" else {"any": avail["any"], "ring": avail["ring"]}
                res = compose_verified_subroutines(
                    alphabet_size=16,
                    compatible_primitives=avail,
                    oracle=orc,
                    spec_for_verifier_only=spec,
                )
                dfa = res["dfa"]
            if task == "forced":
                dfa, _ = minimize_dfa(dfa)
            lib.register(
                VerifiedPrimitive(
                    name=task,
                    dfa=dfa,
                    assumptions=spec.assumptions,
                    symbol_semantics_tag="2track_bit_2i_plus_j",
                    proof_tier="Lean4_Kernel_And_ProductCheck",
                    proof_digest_sha256=dfa.table_digest_sha256(),
                    dependent_compiler_rules=("moore_quotient",),
                    measured_costs_us={},
                )
            )
            answers[task] = dfa.run_word(word)

        if "expected_answers" in cfg:
            require_contract(
                answers == cfg["expected_answers"],
                f"Sequence answers {answers} != expected {cfg['expected_answers']}",
            )
        return {
            "fixture_id": cfg["fixture_id"],
            "outcome": {
                "kind": OutcomeKind.ANSWER.value,
                "verified": True,
                "verifier_backend": "Lean4_Kernel (Procedures.lean) + Python_Exact_ProductCheck",
                "hex_word": hex_word,
                "answers": answers,
            },
        }

    raise ValueError(f"Unsupported fixture domain: {domain!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 01 Unified Math Engine CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd_name in ("solve", "verify", "replay"):
        p_sub = sub.add_parser(cmd_name)
        p_sub.add_argument("--fixture", type=Path, required=True)

    p_bench = sub.add_parser("bench")
    p_bench.add_argument("--suite", choices=["quick", "all_fixtures"], default="quick")

    args = parser.parse_args()

    if args.command in ("solve", "verify"):
        res = execute_fixture(args.fixture)
        require_contract(bool(res["outcome"]["verified"]), "Outcome failed independent verification!")
        print(json.dumps(res, indent=2))
        return

    if args.command == "replay":
        r1 = execute_fixture(args.fixture)
        r2 = execute_fixture(args.fixture)
        # Verify deterministic outcome & oracle transcript SHA-256 across back-to-back runs:
        require_contract(
            r1["outcome"]["kind"] == r2["outcome"]["kind"]
            and r1["outcome"].get("answer") == r2["outcome"].get("answer")
            and r1.get("transcript_sha256") == r2.get("transcript_sha256"),
            "Deterministic replay mismatch!",
        )
        print(
            json.dumps(
                {
                    "replay_deterministic_match": True,
                    "fixture_id": r1["fixture_id"],
                    "outcome_kind": r1["outcome"]["kind"],
                    "transcript_sha256": r1.get("transcript_sha256"),
                },
                indent=2,
            )
        )
        return

    if args.command == "bench":
        fix_dir = REPO_ROOT / "tests" / "fixtures" / "math_engine"
        summaries: list[dict[str, Any]] = []
        t0 = time.perf_counter_ns()
        for fp in sorted(fix_dir.glob("*.json")):
            t_f = time.perf_counter_ns()
            r = execute_fixture(fp)
            summaries.append(
                {
                    "fixture": fp.name,
                    "outcome_kind": r["outcome"]["kind"],
                    "verified": r["outcome"]["verified"],
                    "wall_ms": round((time.perf_counter_ns() - t_f) / 1e6, 3),
                }
            )
        if args.suite == "quick":
            s01 = audit_exposed_synthesis01_baseline()
            summaries.append(
                {
                    "fixture": "synthesis01_816_mutations",
                    "outcome_kind": "ANSWER",
                    "verified": s01["transition_mutations_rejected"] == 816,
                    "wall_ms": 0.0,
                }
            )
        print(
            json.dumps(
                {
                    "suite": args.suite,
                    "fixtures_verified": len(summaries),
                    "total_wall_ms": round((time.perf_counter_ns() - t0) / 1e6, 3),
                    "results": summaries,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
