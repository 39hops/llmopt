"""Permanent Round-2 Independent Source-Audit Regressions for PR #33 (`T2` & `T3`).

Covers:
  1. `T3` strict decrementing per-task vector-evaluation allowance across candidate screening,
     let-reuse refinement, library/2-stage composition, AND ambiguity checks:
       - Tests caps of `0`, `1`, and `completion_cost - 1` (must refuse incomplete verification
         rather than returning `VERIFIED` or overspending `max_vec_evals`) vs `completion_cost`.
       - Asserts zero over-cap tasks across all `evaluation_matched_branches` (including
         `retention_audit.per_example_predictions_16` and both unseen suites' per-example rows)
         in the superseding T3 receipt.
  2. `T2` / Mod-5 strict integer certificate schema (`reject float and bool before int() conversion`,
     validate indices, uniqueness, and mask ranges before creating sets or dense arrays) across
     Stage-4 row validator, Stage-4 bisection tree verifier, and Stage-3 tree/partition verifiers.
  3. `T2` replacement-stream cache provenance binding (`require inputs_sha256 and solver_code_sha256`
     whenever stream bytes differ from a historical pinned SHA-256; no duplicate overwritten
     `pinned_tier2_50000_sha` constant).
"""

from __future__ import annotations

import ast
import copy
from fractions import Fraction
import json
from pathlib import Path
import tempfile

import pytest

from llmopt.weightspace.mod5_bijection_validator import (
    ExpectedOrbitSpec,
    Mod5CacheBindingError,
    Mod5ValidationError,
    compute_cache_binding_metadata,
    cache_sidecar_path,
    g400_canonical_pair_py,
    g400_pair_orbit_size_py,
    validate_stage3_partition_identity_bijection,
    validate_stage4_orbit_row_bijection,
    verify_cache_binding_metadata,
)
from llmopt.weightspace.mod5_exhaustive_10m_orbit_stream_and_lean_s import (
    verify_stage3_tree_exact_fraction,
)
from llmopt.weightspace.phase_t_algorithm_discovery_plateau_and_self_opt import (
    build_g0_flat_candidate_space,
    build_g1_candidate_space,
    build_track_a_and_track_b_tasks,
    extract_public_contract,
    solve_task_symbolic_g0_flat,
    solve_task_symbolic_g1,
)
from llmopt.weightspace.phase_t_mod5_stage4_audit_and_cad import (
    verify_stage4_bisection_tree_exact_fraction,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_t3_strict_decrementing_allowance_caps_0_1_and_one_below_completion() -> None:
    g1_pool = build_g1_candidate_space()
    g0_pool = build_g0_flat_candidate_space()
    task_a, _ = build_track_a_and_track_b_tasks()
    ct = extract_public_contract(task_a)

    # Cap = 0 -> zero evaluations, must NOT verify:
    r0 = solve_task_symbolic_g1(ct, g1_pool, max_vec_evals=0)
    assert r0.public_vec_evals == 0
    assert r0.status != "VERIFIED"

    r0_g0 = solve_task_symbolic_g0_flat(ct, g0_pool, max_vec_evals=0)
    assert r0_g0.public_vec_evals == 0
    assert r0_g0.status != "VERIFIED"

    # Cap = 1 -> at most 1 evaluation, must NOT verify:
    r1 = solve_task_symbolic_g1(ct, g1_pool, max_vec_evals=1)
    assert r1.public_vec_evals <= 1
    assert r1.status != "VERIFIED"

    r1_g0 = solve_task_symbolic_g0_flat(ct, g0_pool, max_vec_evals=1)
    assert r1_g0.public_vec_evals <= 1
    assert r1_g0.status != "VERIFIED"

    # Full budget run to measure exact completion cost (including ambiguity verification):
    r_full = solve_task_symbolic_g1(ct, g1_pool, max_vec_evals=4500)
    assert r_full.status == "VERIFIED"
    completion_cost = r_full.public_vec_evals
    assert completion_cost > 20

    # Cap = one below completion (`completion_cost - 1`): MUST NOT overspend and MUST refuse incomplete verification!
    r_minus_1 = solve_task_symbolic_g1(ct, g1_pool, max_vec_evals=completion_cost - 1)
    assert r_minus_1.public_vec_evals <= completion_cost - 1
    assert r_minus_1.status != "VERIFIED", (
        f"Expected incomplete verification refusal at cap={completion_cost - 1}, got VERIFIED with evals={r_minus_1.public_vec_evals}"
    )

    # Cap = exact completion_cost: MUST verify within exact allowance!
    r_exact = solve_task_symbolic_g1(ct, g1_pool, max_vec_evals=completion_cost)
    assert r_exact.public_vec_evals <= completion_cost
    assert r_exact.status == "VERIFIED"


def test_t3_superseding_receipt_zero_overcap_and_retains_unseen_per_example_rows() -> None:
    rec_path = (
        REPO_ROOT
        / "logs"
        / "research_2026_12_18t"
        / "phase_t3_flagship_discovery_plateau_and_self_opt_v1_strict_budget0.json"
    )
    assert rec_path.exists(), f"Missing superseding strict-budget T3 receipt: {rec_path}"
    doc = json.loads(rec_path.read_text(encoding="utf-8"))
    t3c = doc["t3_c_plateau_hypothesis_equal_compute_forks"]
    for fork_key in ("fixed_round_2_fork_comparison", "operational_plateau_fork_comparison"):
        fk = t3c[fork_key]
        cap = int(fk["equal_extra_eval_budget_per_task"])
        for arm_name, b_data in fk["evaluation_matched_branches"].items():
            if b_data.get("status") == "MODEL_UNAVAILABLE":
                continue
            # Both unseen suites must retain per-example rows and obey `public_vec_evals <= cap`:
            assert len(b_data["sealed_fresh_compositional_8_per_example"]) == 8
            assert len(b_data["sealed_family_shift_6_per_example"]) == 6
            assert len(b_data["retention_audit"]["per_example_predictions_16"]) == 16
            for suite_rows in (
                b_data["sealed_fresh_compositional_8_per_example"],
                b_data["sealed_family_shift_6_per_example"],
                b_data["retention_audit"]["per_example_predictions_16"],
            ):
                for row in suite_rows:
                    assert int(row["public_vec_evals"]) <= cap, (
                        f"Over cap on {fork_key} / {arm_name} / {row['anon_id']}: {row['public_vec_evals']} > {cap}"
                    )


def test_t2_mod5_rejects_float_bool_coercion_and_invalid_ranges() -> None:
    pi = tuple(range(5))
    can = g400_canonical_pair_py(65395, 65395)
    spec = ExpectedOrbitSpec(
        orbit_idx=7,
        shard_id=0,
        s1=65395,
        s2=65395,
        can_s1=can[0],
        can_s2=can[1],
        original_pairs=g400_pair_orbit_size_py(65395, 65395),
        deg_h2_zero_verified=True,
        deg_h1_zero_verified=True,
        s3_partition_verified=True,
        expected_chambers=frozenset({(pi, pi)}),
    )
    ray = [Fraction(i == 0) for i in range(25)]

    def _check(_sp: ExpectedOrbitSpec, a: list[int], b: list[int], n: list[dict]) -> dict:
        return verify_stage4_bisection_tree_exact_fraction([ray], [ray], a, b, n)

    clean_row = {
        "closed": True,
        "orbit_idx": 7,
        "s1": 65395,
        "s2": 65395,
        "perm_trees": [
            {
                "inv_pi": list(pi),
                "inv_sig": list(pi),
                "nodes": [{"kind": "leaf", "nz": [[2, 1], [60, 1]]}],
            }
        ],
    }
    assert validate_stage4_orbit_row_bijection(clean_row, spec, _check)["status"] == "VERIFIED_CLOSED"

    # Every float/bool/duplicate-index variant from the audit replay MUST fail closed:
    bad_mutations = []
    for key in ("orbit_idx", "s1", "s2"):
        m = copy.deepcopy(clean_row)
        m[key] = float(m[key]) + 0.5
        bad_mutations.append((f"float_{key}", m))

    m_pi_float = copy.deepcopy(clean_row)
    m_pi_float["perm_trees"][0]["inv_pi"][0] = 0.5
    bad_mutations.append(("float_inv_pi", m_pi_float))

    m_pi_bool = copy.deepcopy(clean_row)
    m_pi_bool["perm_trees"][0]["inv_pi"][1] = True
    bad_mutations.append(("bool_inv_pi", m_pi_bool))

    m_nz_val_float = copy.deepcopy(clean_row)
    m_nz_val_float["perm_trees"][0]["nodes"][0]["nz"][0][1] = 1.5
    bad_mutations.append(("float_leaf_multiplier", m_nz_val_float))

    m_nz_idx_float = copy.deepcopy(clean_row)
    m_nz_idx_float["perm_trees"][0]["nodes"][0]["nz"][0][0] = 2.5
    bad_mutations.append(("float_leaf_index", m_nz_idx_float))

    m_nz_bool = copy.deepcopy(clean_row)
    m_nz_bool["perm_trees"][0]["nodes"][0]["nz"][0][1] = True
    bad_mutations.append(("bool_leaf_multiplier", m_nz_bool))

    m_nz_dup = copy.deepcopy(clean_row)
    m_nz_dup["perm_trees"][0]["nodes"][0]["nz"] = [[2, 1], [2, 1], [60, 1]]
    bad_mutations.append(("duplicate_leaf_index", m_nz_dup))

    for label, mutated_row in bad_mutations:
        with pytest.raises(Mod5ValidationError):
            validate_stage4_orbit_row_bijection(mutated_row, spec, _check)

    # Also test Stage-3 tree verifier & partition validator reject floats/booleans:
    bad_s3_float_id = {"s1": 65395, "s2": 65395, "nodes": [{"id": 0.5, "kind": 0, "supp": [0, 1]}]}
    assert verify_stage3_tree_exact_fraction(65395, 65395, bad_s3_float_id)["verified"] is False
    bad_s3_bool_kind = {"s1": 65395, "s2": 65395, "nodes": [{"id": 0, "kind": False, "supp": [0, 1]}]}
    assert verify_stage3_tree_exact_fraction(65395, 65395, bad_s3_bool_kind)["verified"] is False
    bad_s3_float_supp = {"s1": 65395, "s2": 65395, "nodes": [{"id": 0, "kind": 0, "supp": [0.5, 1]}]}
    assert verify_stage3_tree_exact_fraction(65395, 65395, bad_s3_float_supp)["verified"] is False

    with tempfile.TemporaryDirectory() as td:
        s3_p = Path(td) / "s3.jsonl"
        s3_p.write_text(json.dumps({"s1": 65395.5, "s2": 65395, "nodes": [{"id": 0, "kind": 0, "supp": []}]}) + "\n")
        with pytest.raises(Mod5ValidationError):
            validate_stage3_partition_identity_bijection(
                expected_stage1_survivor_pairs_by_partition={"p0": [(65395, 65395)]},
                s3_jsonl_paths_by_partition={"p0": s3_p},
                open_orbits_by_partition={"p0": []},
                verify_s3_tree_fn=lambda obj: {"verified": True, "total_nodes": 1, "farkas_leaves_verified": 1},
            )


def test_t2_replacement_stream_requires_full_provenance_hashes_and_no_duplicate_pin() -> None:
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "replacement_s4.jsonl"
        sp.write_text('{"orbit_idx": 0, "s1": 65395, "s2": 65395, "closed": false}\n', encoding="utf-8")
        meta = compute_cache_binding_metadata(
            stream_path=sp,
            schema_version="mod5_s4_v1",
            inputs_sha256="a" * 64,
            max_nodes_cap=750,
            solver_code_sha256="b" * 64,
        )
        cache_sidecar_path(sp).write_text(json.dumps(meta), encoding="utf-8")

        # Schema+cap-only binding without `expected_stream_sha256` OR (`inputs_sha256` + `solver_code_sha256`) MUST fail closed!
        with pytest.raises(Mod5CacheBindingError):
            verify_cache_binding_metadata(sp, {"schema_version": "mod5_s4_v1", "max_nodes_cap": 750})

        # Full provenance binding succeeds:
        verify_cache_binding_metadata(
            sp,
            {
                "schema_version": "mod5_s4_v1",
                "inputs_sha256": "a" * 64,
                "max_nodes_cap": 750,
                "solver_code_sha256": "b" * 64,
            },
        )

    # Check AST of `phase_t_mod5_deep_114_and_20shard_replay.py` has no overwritten duplicate `pinned_tier2_50000_sha`:
    deep_src = (REPO_ROOT / "llmopt" / "weightspace" / "phase_t_mod5_deep_114_and_20shard_replay.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(deep_src)
    t2_assigns = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "pinned_tier2_50000_sha" for t in node.targets)
    ]
    assert len(t2_assigns) == 1, f"Expected exactly 1 assignment to pinned_tier2_50000_sha, got {len(t2_assigns)}"
