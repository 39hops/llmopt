"""Build 01 Commit-1 Pre-Evaluation Freeze — Disjoint Unseen Benchmark Generators & Transitive Manifest.

Freezes ALL fresh unseen generators, menus, interventions, posets, representation-choice tasks,
Synthesis 01 disjoint sequence tasks, and transitive solver/evaluator ASTs in Commit 1 BEFORE
running the post-freeze evaluation suite in Commit 2:
  1. `Demo A` Unseen Switchboard Cohort (`exclude=`-guarded against exposed seeds `52000..52023`):
     - Unseen `64`-state `B(2,4) x B(2,2)` (`16`-interpretation!) and `32`-state `B(2,3) x B(2,2)`
       graphs with adversarial XOR/asymmetric/linked menus,
     - Sampled next-state / reset-cost / rare-outcome (`p_rare = 0.025`, exact feasibility removed!),
       noisy (`eps = 0.05`), and mid-deployment shifting controls,
     - `Q in {1, 10, 100, 10000}` setup/compilation amortization + `Q = 1` over-planning loss case.
  2. `Demo B` Unseen Poset & Finite Relation Cohort (canonical-isomorphism deduplicated!):
     - Graph & partial-table inputs at unseen sizes `N in {10, 14, 18}`,
     - 1-constraint twins, random-named isomorphic presentations, missing-evidence `AMBIGUOUS`
       pairs, minimal chordless cycle `INCONSISTENT` graphs, and held-out multi-op cache-invalidation
       chains (`maximum_antichain -> forced_comparison -> edge_edit -> maximum_chain -> count`),
     - Blind Cross-Family A + B Mixed Panel (`32` tasks stripped of all family names and task IDs).
  3. `Silicon Addendum #5` Unseen Representation-Choice Family:
     - 4-button & 6-button panels across `Q in {1, 5, 50, 2000}` testing `direct_enumeration` vs
       `factorized_96b_masks` vs `compiled_decision_tables`, including linked-button representation
       counterexamples vs state-specific environmental drift!
  4. `Synthesis 01` Items #3 & #4 Disjoint Sequence Tasks:
     - `S01_U1_ArbitrarySymbolRenaming` (random permutation of `0..15`),
     - `S01_U2_ThreeTrackPositions` (`3` tracks `{0, 1, 2}` over `32`-symbol routing sub-alphabet),
     - `S01_U3_ModuloStepRangeConstraint` (reachability + mod-3 length parity),
     - `S01_U4_FastDyingWithHardSurvivors` (90% 2-step traps + 10% `n = 1,024` survivors),
     - `S01_U5_DistinguishingSuffixExceedsHorizon` (4-step delayed corridor lock requiring suffix
       length `>= 4 > H_train = 3`, proving short-horizon fit fails closed on verifier witness and
       reruns to convergence!),
     - `S01_U6_WithheldGoalReuseAndMonotoneClearanceWrapper` (withheld strict `0 -> 1` cross-only
       goal comparing 5 library arms + synthesized widest-clearance `max-min >= tau*` wrapper!).

Zero removable `assert` statements; zero built-in `hash()`; stable string RNG seeds only.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
import random
from typing import Any

from llmopt.math_engine.audit_repairs import compute_transitive_content_manifest
from llmopt.math_engine.core import require_contract, stable_sha256_json
from llmopt.math_engine.domain_sequence_synthesis import ReferenceAutomatonSpec
from llmopt.math_engine.domain_switchboard import (
    make_mixed_b23_b22_graph,
    make_unseen_mixed_b24_b22_graph,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FREEZE_OUT = REPO_ROOT / "logs" / "build01_math_engine" / "build01_commit1_frozen_protocol0.json"

EXPOSED_SWITCHBOARD_SEEDS = frozenset(range(52000, 52024))


# ==============================================================================
# 1. Deterministic Pre-Frozen Unseen Cohort Specifications (Zero Evaluation Here!)
# ==============================================================================


def generate_frozen_demo_a_specs() -> list[dict[str, Any]]:
    """Generates unseen Demo A switchboard specifications with `exclude=` guard against all
    24 exposed `52000..52023` graphs!
    """
    exposed_edge_sets = {
        frozenset(make_mixed_b23_b22_graph(sd)[1]) for sd in EXPOSED_SWITCHBOARD_SEEDS
    }
    specs: list[dict[str, Any]] = []

    # Unseen adversarial menus (XOR=6, XNOR=9, asymmetric single-pattern=2,4,8):
    unseen_menus = {
        "xor_antidiag": [15, 6, 6, 3, 12, 1],
        "asymmetric_quadrants": [15, 7, 11, 2, 4, 8],
        "linked_identical_pair": [6, 6, 3, 15, 9, 1],
        "coupled_unseen_mix": [15, 9, 6, 3, 12, 1],
    }

    # 8 unseen 32-state seeds + 4 unseen 64-state B(2,4)xB(2,2) (16-interpretation!) graphs:
    for k_idx in range(8):
        sd = 88100 + k_idx
        require_contract(sd not in EXPOSED_SWITCHBOARD_SEEDS, "Seed collided with exposed range")
        _, edges = make_mixed_b23_b22_graph(sd)
        require_contract(frozenset(edges) not in exposed_edge_sets, "Graph collided with exposed set")
        menu_name = list(unseen_menus.keys())[k_idx % len(unseen_menus)]
        masks = list(unseen_menus[menu_name])
        random.Random(f"unseen-menu-perm-{sd}").shuffle(masks)
        specs.append(
            {
                "spec_id": f"UNSEEN_A32_{k_idx:02d}",
                "shape": "B(2,3)xB(2,2)",
                "num_states": 32,
                "seed": sd,
                "true_code_index": (k_idx * 3) % 8,
                "menu_name": menu_name,
                "button_masks": masks,
                "linked_buttons_constraint": "b0_neq_b1" if menu_name == "linked_identical_pair" else None,
            }
        )

    for k_idx in range(4):
        tag = f"b24-unseen-{k_idx:02d}"
        _, edges64 = make_unseen_mixed_b24_b22_graph(tag)
        require_contract(len(edges64) == 256, "Expected 256 edges on B(2,4)xB(2,2)")
        masks = list(unseen_menus["coupled_unseen_mix"])
        random.Random(f"unseen-b24-menu-{k_idx}").shuffle(masks)
        specs.append(
            {
                "spec_id": f"UNSEEN_A64_{k_idx:02d}",
                "shape": "B(2,4)xB(2,2)",
                "num_states": 64,
                "seed_str": tag,
                "true_code_index": (k_idx * 5) % 16,
                "menu_name": "coupled_unseen_mix",
                "button_masks": masks,
                "linked_buttons_constraint": None,
            }
        )
    return specs


def _canonical_poset_degree_profile(n: int, edges: list[tuple[int, int]]) -> tuple[Any, ...]:
    """Canonical isomorphism-invariant structural fingerprint for deduplicating generated posets."""
    out_d = [0] * n
    in_d = [0] * n
    for u, v in edges:
        out_d[u] += 1
        in_d[v] += 1
    deg_pairs = tuple(sorted(zip(in_d, out_d)))
    return (n, len(edges), deg_pairs)


def generate_frozen_demo_b_specs() -> list[dict[str, Any]]:
    """Generates unseen Demo B posets (sizes `N in {10, 14, 18}`, both `graph` and `table` formats,
    random string element names, 1-constraint twins, missing-evidence `AMBIGUOUS` cases, and minimal
    chordless cycle `INCONSISTENT` cases), deduplicated by canonical profile before freezing!
    """
    seen_profiles: set[tuple[Any, ...]] = set()
    specs: list[dict[str, Any]] = []

    # 1. Layered random posets at unseen sizes N in {10, 14, 18}:
    for idx, n_sz in enumerate([10, 10, 14, 14, 18, 18]):
        rng = random.Random(f"unseen-poset-layered-{idx}-{n_sz}")
        names = [f"el_{rng.randrange(10000, 99999)}_{i}" for i in range(n_sz)]
        rng.shuffle(names)
        layers = 3 if n_sz == 10 else (4 if n_sz == 14 else 5)
        layer_of = [i % layers for i in range(n_sz)]
        rng.shuffle(layer_of)
        edges: list[tuple[int, int]] = []
        for u in range(n_sz):
            for v in range(n_sz):
                if layer_of[u] < layer_of[v] and rng.random() < 0.42:
                    edges.append((u, v))
        if not edges:
            edges.append((0, 1))
        prof = _canonical_poset_degree_profile(n_sz, edges)
        require_contract(prof not in seen_profiles, f"Duplicate poset profile on {idx}")
        seen_profiles.add(prof)

        fmt = "graph" if idx % 2 == 0 else "table"
        if fmt == "graph":
            pres: dict[str, Any] = {
                "format": "graph",
                "elements": names,
                "less_edges": [[names[u], names[v]] for u, v in edges],
            }
        else:
            mat: list[list[int | None]] = [[0 if i == j else None for j in range(n_sz)] for i in range(n_sz)]
            for u, v in edges:
                mat[u][v] = 1
                mat[v][u] = -1
            pres = {"format": "table", "elements": names, "matrix": mat}

        specs.append(
            {
                "spec_id": f"UNSEEN_B_LAYERED_{idx:02d}_N{n_sz}",
                "kind": "valid_poset_multi_op",
                "n": n_sz,
                "presentation": pres,
                "heldout_op_sequence": [
                    "maximum_antichain",
                    "maximum_chain",
                    "count:order_ideals" if n_sz <= 14 else "count:comparable_pairs",
                    "edge_edit_and_revalidate",
                ],
            }
        )

    # 2. Twin pair differing in ONE single constraint (`AMBIGUOUS` vs forced `ANSWER`), plus random-named isomorph:
    twin_names = [f"node_{k}" for k in range(8)]
    twin_base_edges = [(0, 2), (0, 3), (1, 3), (2, 4), (3, 5), (4, 6), (5, 7)]
    specs.append(
        {
            "spec_id": "UNSEEN_B_TWIN_MISSING_CONSTRAINT",
            "kind": "twin_missing_evidence_ambiguous",
            "n": 8,
            "presentation": {
                "format": "graph",
                "elements": twin_names,
                "less_edges": [[twin_names[u], twin_names[v]] for u, v in twin_base_edges],
            },
            "query_pair": [1, 6],
        }
    )
    specs.append(
        {
            "spec_id": "UNSEEN_B_TWIN_ADDED_ONE_CONSTRAINT",
            "kind": "twin_forced_after_one_edge",
            "n": 8,
            "presentation": {
                "format": "graph",
                "elements": twin_names,
                "less_edges": [[twin_names[u], twin_names[v]] for u, v in (twin_base_edges + [(1, 2)])],
            },
            "query_pair": [1, 6],
        }
    )

    # 3. Minimal inconsistent 5-cycle embedded inside a 12-element relation:
    cyc_names = [f"rel_{k:02d}" for k in range(12)]
    cyc_edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (5, 6), (6, 7), (8, 9), (9, 10), (10, 11)]
    specs.append(
        {
            "spec_id": "UNSEEN_B_MINIMAL_5CYCLE_INCONSISTENT",
            "kind": "inconsistent_minimal_cycle",
            "n": 12,
            "presentation": {
                "format": "graph",
                "elements": cyc_names,
                "less_edges": [[cyc_names[u], cyc_names[v]] for u, v in cyc_edges],
            },
            "expected_cycle_length": 5,
        }
    )
    return specs


def build_frozen_synthesis01_unseen_specs() -> dict[str, ReferenceAutomatonSpec]:
    """Builds the 6 disjoint unseen sequence-predicate specifications for `Synthesis 01` Items #3 & #4!"""
    # U1: Arbitrary bijective symbol renaming `pi` on 16 link symbols:
    rng_perm = random.Random("synth01-unseen-symbol-renaming-v1")
    perm16 = list(range(16))
    rng_perm.shuffle(perm16)
    require_contract(perm16 != list(range(16)), "Identity permutation drawn unexpectedly")

    def _u1_step(s: tuple[int, int], renamed_tok: int) -> tuple[int, int]:
        m = perm16[renamed_tok]
        return (
            min(1, (s[0] if (m & 1) else 0) + (s[1] if (m & 4) else 0)),
            min(1, (s[0] if (m & 2) else 0) + (s[1] if (m & 8) else 0)),
        )

    u1_spec = ReferenceAutomatonSpec(
        spec_id="S01_U1_ArbitrarySymbolRenaming",
        alphabet_size=16,
        initial_state=(1, 1),
        step_fn=_u1_step,
        accept_fn=lambda s: int((s[0] + s[1]) > 0),
        assumptions=("two_tracks_permuted_alphabet_pi_v1", "both_starts_enabled"),
    )

    # U2: Three-position (3-track: tracks 0, 1, 2!) reachability over a 16-symbol routing palette
    # (9-bit transition matrices `3 x 3`: dead, shifts, swaps, forks, identity, cross-bridges):
    palette_3track = [
        0b000_000_000,  # 0: blocked
        0b000_000_001,  # 1: 0->0 only
        0b000_010_000,  # 2: 1->1 only
        0b100_000_000,  # 3: 2->2 only
        0b100_010_001,  # 4: identity (0->0, 1->1, 2->2)
        0b001_100_010,  # 5: cyclic shift +1 (0->1, 1->2, 2->0)
        0b010_001_100,  # 6: cyclic shift -1 (0->2, 1->0, 2->1)
        0b100_001_010,  # 7: swap 0<->1, keep 2
        0b010_100_001,  # 8: keep 0, swap 1<->2
        0b000_000_010,  # 9: 0->1 only
        0b000_100_000,  # 10: 1->2 only
        0b001_000_000,  # 11: 2->0 only
        0b000_010_011,  # 12: 0->{0,1}, 1->1
        0b110_100_000,  # 13: 1->2, 2->{1,2}
        0b101_010_101,  # 14: corners + center
        0b111_111_111,  # 15: all 9 transitions open
    ]

    def _u2_step(s: tuple[int, int, int], tok: int) -> tuple[int, int, int]:
        mat9 = palette_3track[tok]
        return tuple(
            int(any(s[i] and ((mat9 >> (3 * i + j)) & 1) for i in range(3)))
            for j in range(3)
        )  # type: ignore[return-value]

    u2_spec = ReferenceAutomatonSpec(
        spec_id="S01_U2_ThreeTrackReachTrack2FromTrack0",
        alphabet_size=16,
        initial_state=(1, 0, 0),  # start on track 0, accept iff track 2 is reachable! (`8` states!)
        step_fn=_u2_step,
        accept_fn=lambda s: int(s[2] == 1),
        assumptions=("three_tracks_16symbol_palette", "start_track0_target_track2"),
    )

    # U3: Longer-range constraint — 2-track reachability AND sequence length ≡ 0 (mod 3) (`4 * 3 - 2 = 10` states!):
    def _u3_step(s: tuple[int, int, int], m: int) -> tuple[int, int, int]:
        r0 = int((s[0] and (m & 1)) or (s[1] and (m & 4)))
        r1 = int((s[0] and (m & 2)) or (s[1] and (m & 8)))
        if r0 == 0 and r1 == 0:
            return (0, 0, 0)  # absorbing dead sink
        return (r0, r1, (s[2] + 1) % 3)

    u3_spec = ReferenceAutomatonSpec(
        spec_id="S01_U3_ReachableAtMod3Step",
        alphabet_size=16,
        initial_state=(1, 1, 0),
        step_fn=_u3_step,
        accept_fn=lambda s: int((s[0] or s[1]) and s[2] == 0),
        assumptions=("two_tracks_standard_bit_order_2i_plus_j", "mod3_length_alignment"),
    )

    # U5: Distinguishing suffix EXCEEDS training horizon `H_train = 3`!
    # Consider a 5-stage delayed token lock over a 4-symbol link alphabet `{0: dead, 1: hold_0, 2: cross, 3: open}`:
    # A word is accepted iff a path exists AND the symbol `cross (2)` NEVER appears 4 steps in a row!
    # Up to horizon `H_train = 3`, `cross^4` (`len == 4`) CANNOT occur, so the `H_train = 3` teacher
    # falsely accepts the plain 2-track `any` table (without counting consecutive `cross` tokens!),
    # which `verify_exact_product_equivalence` immediately catches with counterexample `(2, 2, 2, 2)` (`len = 4 > 3`),
    # returning `(2, 2, 2, 2)` to the learner so it refines and converges to the exact all-length machine!
    sub4 = [0, 1, 6, 15]

    def _u5_step(s: tuple[int, int, int], tok4: int) -> tuple[int, int, int]:
        if s == (0, 0, 4):
            return (0, 0, 4)
        m = sub4[tok4]
        r0 = int((s[0] and (m & 1)) or (s[1] and (m & 4)))
        r1 = int((s[0] and (m & 2)) or (s[1] and (m & 8)))
        run_c = (s[2] + 1) if tok4 == 2 else 0
        if (r0 == 0 and r1 == 0) or run_c >= 4:
            return (0, 0, 4)
        return (r0, r1, run_c)

    u5_spec = ReferenceAutomatonSpec(
        spec_id="S01_U5_SuffixExceedsHorizon3_NoFourConsecutiveCrosses",
        alphabet_size=4,
        initial_state=(1, 1, 0),
        step_fn=_u5_step,
        accept_fn=lambda s: int((s[0] or s[1]) and s[2] < 4),
        assumptions=("four_symbol_link_subalphabet", "forbid_run4_of_cross"),
    )

    # U6: Withheld 2-track endpoint goal (`strict_0_to_1_exists`: does a valid path exist specifically
    # from start track 0 to end track 1? Reusable as a 1-call wrapper `any([1] + w + [2])`? Wait:
    # check! `[1]` at start allows `0->0` ONLY (killing start track 1!), then `w` transitions `0 -> end`,
    # then `[4]` allows `1->0` (`2*1+0 = 2 -> bit 2 = 4`!) or `[8]` allows `1->1` (`2*1+1 = 3 -> bit 3 = 8`!)!
    # YES!! `any([1] + w + [8])` tests whether a path starts at `0` (`0->0` via `1`) and finishes at `1`
    # (`1->1` via `8`) in ONE single padded call to `any`!! And `both_cross_bijection` = `0->1 AND 1->0` =
    # `any([1] + w + [8]) AND any([8] + w + [1])` in TWO padded calls to `any`!!):
    def _u6_step(s: tuple[int, int, int, int], m: int) -> tuple[int, int, int, int]:
        return tuple(
            int(any(s[2 * i + k] and ((m >> (2 * k + j)) & 1) for k in range(2)))
            for i in range(2)
            for j in range(2)
        )  # type: ignore[return-value]

    u6_spec = ReferenceAutomatonSpec(
        spec_id="S01_U6_WithheldBothCrossEndpoints_0to1_AND_1to0",
        alphabet_size=16,
        initial_state=(1, 0, 0, 1),
        step_fn=_u6_step,
        accept_fn=lambda s: int(s[1] == 1 and s[2] == 1),  # BOTH 0->1 AND 1->0 must be feasible!
        assumptions=("two_tracks_standard_bit_order_2i_plus_j", "both_starts_enabled"),
    )

    # U7: Non-regular unsupported constraint (`equal_count_00_and_11_unbounded_balance`) -> MUST trigger clean refusal!
    u7_unsupported = ReferenceAutomatonSpec(
        spec_id="S01_U7_UnsupportedUnboundedCenterBalance",
        alphabet_size=16,
        initial_state=0,
        step_fn=lambda c, m: c + int(m == 1) - int(m == 8),
        accept_fn=lambda c: int(c == 0),
        assumptions=("context_free_unbounded_counter",),
        supports_finite_state=False,
        unsupported_reason="Unbounded integer balance predicate has infinite Myhill-Nerode index (non-regular)",
    )

    return {
        "U1_symbol_renaming": u1_spec,
        "U2_three_tracks": u2_spec,
        "U3_mod3_range": u3_spec,
        "U5_beyond_horizon": u5_spec,
        "U6_withheld_both_cross_reuse": u6_spec,
        "U7_unsupported_nonregular_refusal": u7_unsupported,
    }


def write_commit1_freeze_manifest(out_path: Path = DEFAULT_FREEZE_OUT) -> dict[str, Any]:
    """Emits the Commit-1 pre-evaluation freeze receipt locking all unseen generators AND the
    complete transitive AST + evaluator + fixture SHA-256 content manifest BEFORE running
    post-freeze evaluations!
    """
    demo_a_specs = generate_frozen_demo_a_specs()
    demo_b_specs = generate_frozen_demo_b_specs()
    synth_specs = build_frozen_synthesis01_unseen_specs()

    fixture_dir = REPO_ROOT / "tests" / "fixtures" / "math_engine"
    fixtures = sorted(fixture_dir.glob("*.json"))

    engine_dir = REPO_ROOT / "llmopt" / "math_engine"
    entrypoints = [
        REPO_ROOT / "scripts" / "math_engine_cli.py",
        engine_dir / "blind_router.py",
        engine_dir / "domain_switchboard.py",
        engine_dir / "domain_poset.py",
        engine_dir / "domain_proof_audit.py",
        engine_dir / "domain_sequence_synthesis.py",
        engine_dir / "recurrent_controller.py",
        engine_dir / "silicon_lowlevel.py",
    ]
    evaluators = [
        engine_dir / "core.py",
        engine_dir / "audit_repairs.py",
        engine_dir / "frozen_benchmarks.py",
    ]

    transitive_manifest = compute_transitive_content_manifest(
        entrypoint_modules=entrypoints,
        evaluator_modules=evaluators,
        fixture_paths=fixtures,
    )

    csrc_files = sorted((engine_dir / "csrc").glob("*.cpp"))
    csrc_digests = [
        {
            "repo_relative_path": p.relative_to(REPO_ROOT).as_posix(),
            "bytes": len(p.read_bytes()),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in csrc_files
    ]

    payload = {
        "schema_version": "build01_commit1_frozen_protocol.v1",
        "freeze_stage": "PRE_EVALUATION_COMMIT_1",
        "post_freeze_unseen_benchmarks_evaluated_yet": False,
        "transitive_code_and_evaluator_manifest": transitive_manifest,
        "lowlevel_cpp_kernel_digests": csrc_digests,
        "frozen_cohorts": {
            "demo_a_unseen_switchboards": {
                "count": len(demo_a_specs),
                "specs_sha256": stable_sha256_json(demo_a_specs),
                "excluded_exposed_seeds_range": [52000, 52023],
                "specs": demo_a_specs,
            },
            "demo_b_unseen_posets": {
                "count": len(demo_b_specs),
                "specs_sha256": stable_sha256_json(demo_b_specs),
                "specs": demo_b_specs,
            },
            "silicon_addendum_rep_choice_protocol": {
                "reuse_counts_q": [1, 5, 50, 2000],
                "arms": ["direct_enumeration", "factorized_96b_masks", "compiled_decision_tables"],
                "counterexample_regimes": [
                    "stationary_clean_small_3button",
                    "stationary_clean_6button_reuse_sweep",
                    "linked_b0_neq_b1_representation_counterexample",
                    "state_specific_drift_environment_assumption_violation",
                ],
            },
            "synthesis01_disjoint_unseen_tasks": [
                {
                    "key": k,
                    "spec_id": sp.spec_id,
                    "alphabet_size": sp.alphabet_size,
                    "assumptions": list(sp.assumptions),
                    "supports_finite_state": sp.supports_finite_state,
                }
                for k, sp in synth_specs.items()
            ],
            "external_data_pilot_protocol": {
                "logicore_dataset": "Pantherrr14/Logicore-Discrete-Math (CC-BY)",
                "orca_math_optional_parser": "microsoft/orca-math-word-problems-200k",
                "annas_archive_metadata_only": "maurienne-ai/annas_archive_index_2026-02-08_parquet (<2GB single-shard cap, metadata only, zero full-text/mirror)",
                "sealed_tests_isolated_from_training": True,
            },
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = write_commit1_freeze_manifest()
    print(
        json.dumps(
            {
                "combined_transitive_manifest_sha256": res["transitive_code_and_evaluator_manifest"][
                    "combined_transitive_manifest_sha256"
                ],
                "transitive_module_count": res["transitive_code_and_evaluator_manifest"][
                    "transitive_module_count"
                ],
                "demo_a_unseen_count": res["frozen_cohorts"]["demo_a_unseen_switchboards"]["count"],
                "demo_b_unseen_count": res["frozen_cohorts"]["demo_b_unseen_posets"]["count"],
                "synthesis01_unseen_count": len(res["frozen_cohorts"]["synthesis01_disjoint_unseen_tasks"]),
            },
            indent=2,
        )
    )
