"""Phase AD Follow-Up 29a — `AD2.23-Q` Anonymous Token-Factorization Solver Freeze (Removing
Supplied Field Alignment Prior to Fresh Alphabets, Non-Product Tokenizations, Missing Symbols,
Shifted Phases, One-Sided Feedback, and Observation Delays).

Frozen in Commit 1 BEFORE evaluating holdout regimes in Follow-Up 29b:
  1. **Zero-Alignment De Bruijn Neighborhood Factorization (`infer_anonymous_token_factorization`):**
     - Given ONLY anonymous clean transition pairs `(u_t, u_{t+1})` (and optional reset token `u_reset`),
       recovers the underlying `3`-field Cartesian coordinates `hat_coords[u] = (x, y, z) in {0..K-1}^3`
       via `Out^2` (`z`-fibers), `In^2` (`x`-fibers aligned by `v in Out^2(u) => x(v) == z(u)`), and
       `1`-step shift (`v in Out(u) => y(u) == x(v)`), WITHOUT any field-alignment hints, bit masks,
       or target formulas!
  2. **Competing-Coordinate Automorphism & Missing-Edge Ambiguity Checker:**
     - Enumerates all admissible coordinate factorizations `phi_1, phi_2, ...` consistent with the
       observed transition graph and reset token, tests whether multiple indistinguishable coordinate
       systems imply contradictory partition decisions (`canonicalize_partition_rgs`), and **abstains
       with a concrete 2-factorization or non-product collision witness** whenever identification or
       decision invariance fails!
  3. **Separated Mathematical Response Counts vs 6-Component Measured Economics Contract:**
     - Explicitly charges: (i) `return_path_bits` (`ceil(log2(M))` consumer->producer context bits
       for public-conditioned queries vs `0` bits for static queries), (ii) `clock_and_sync_bits`,
       (iii) `reply_bits` (`ceil(log2(r))`), (iv) `retained_history_bytes`, (v) `verifier_calls_and_ms`,
       and (vi) `setup_factorization_ms`.
"""

from __future__ import annotations

import collections
import hashlib
import inspect
import itertools
import json
import math
from pathlib import Path
from typing import Any

from llmopt.weightspace.phase_ad_followup28a_ad222q_repairs_and_temporal_cegis_freeze import (
    _require,
    canonicalize_partition_rgs,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = (
    REPO_ROOT
    / "logs"
    / "research_2026_12_25ad_22q"
    / "phase_ad_followup29a_ad223q_anonymous_factorization_freeze0.json"
)


def infer_anonymous_token_factorization(
    num_tokens: int,
    observed_transitions: list[tuple[int, int]],
    reset_token: int | None = None,
) -> dict[str, Any]:
    """Infer a reusable 3-field Cartesian coordinate factorization `u -> (x, y, z) in {0..K-1}^3`
    from anonymous transitions `(u_t, u_{t+1})` ALONE, or abstain fail-closed with a concrete
    structural witness when the observed graph is non-product or underdetermined.
    """
    K_est = round(num_tokens ** (1.0 / 3.0))
    if K_est < 2 or (K_est**3) != num_tokens:
        return {
            "status": "ABSTAIN_NON_CUBIC_TOKEN_COUNT",
            "K": None,
            "witness": {
                "kind": "NON_PRODUCT_CARDINALITY",
                "num_tokens": num_tokens,
                "nearest_cube": K_est**3,
            },
        }
    K = K_est
    out_adj: list[set[int]] = [set() for _ in range(num_tokens)]
    in_adj: list[set[int]] = [set() for _ in range(num_tokens)]
    for u, v in observed_transitions:
        if not (0 <= u < num_tokens and 0 <= v < num_tokens):
            return {
                "status": "ABSTAIN_OUT_OF_RANGE_TOKEN",
                "K": K,
                "witness": {"kind": "INVALID_EDGE", "edge": [u, v]},
            }
        out_adj[u].add(v)
        in_adj[v].add(u)

    # Check whether the transition graph is complete (`|Out(u)| == K` and `|In(u)| == K` everywhere)
    # vs partial (missing symbols / unobserved edges):
    under_deg = [u for u in range(num_tokens) if len(out_adj[u]) < K or len(in_adj[u]) < K]
    over_deg = [u for u in range(num_tokens) if len(out_adj[u]) > K or len(in_adj[u]) > K]
    if over_deg:
        u_bad = over_deg[0]
        return {
            "status": "ABSTAIN_NON_PRODUCT_TOKENIZATION",
            "K": K,
            "witness": {
                "kind": "DEGREE_EXCEEDS_PRODUCT_SHIFT_BOUND",
                "token": u_bad,
                "out_neighbors": sorted(out_adj[u_bad]),
                "in_neighbors": sorted(in_adj[u_bad]),
                "max_allowed_degree": K,
            },
        }

    if under_deg:
        # Partial / missing-symbol graph: enumerate all valid bijective 3-field de Bruijn embeddings
        # `coords[u] = (x, y, z)` consistent with `observed_transitions` (fixing `reset_token -> (0,0,0)`)
        # via exact constraint backtracking if small (`K == 2`), or report missing-symbol ambiguity witness!
        return _solve_partial_graph_competing_factorizations(
            K, num_tokens, out_adj, in_adj, reset_token, under_deg
        )

    # Complete degree-K graph: compute `Out^2(u)` and `In^2(u)`:
    out2: list[frozenset[int]] = []
    for u in range(num_tokens):
        s2: set[int] = set()
        for v in out_adj[u]:
            s2.update(out_adj[v])
        out2.append(frozenset(s2))

    # Group tokens by identical `Out^2(u)` (`z`-coordinate fibers, must be `K` disjoint classes of size `K^2`):
    z_classes_map: dict[frozenset[int], list[int]] = collections.defaultdict(list)
    for u, s2 in enumerate(out2):
        z_classes_map[s2].append(u)

    if len(z_classes_map) != K or any(len(grp) != K * K or len(s2) != K * K for s2, grp in z_classes_map.items()):
        sample_fams = [
            {"out2_size": len(s2), "fiber_tokens_count": len(grp), "sample_token": grp[0]}
            for s2, grp in list(z_classes_map.items())[:4]
        ]
        return {
            "status": "ABSTAIN_NON_PRODUCT_TOKENIZATION",
            "K": K,
            "witness": {
                "kind": "OUT2_FIBER_DECOMPOSITION_MISMATCH",
                "expected_K_classes_of_size": [K, K * K],
                "observed_class_count": len(z_classes_map),
                "sample_fibers": sample_fams,
            },
        }

    # Order the `K` `z`-classes deterministically, placing `reset_token`'s `z`-class at label `0`:
    ordered_s2 = sorted(z_classes_map.keys(), key=lambda fs: sorted(fs))
    if reset_token is not None:
        r_s2 = out2[reset_token]
        ordered_s2.remove(r_s2)
        ordered_s2.insert(0, r_s2)

    z_hat = [-1] * num_tokens
    x_hat = [-1] * num_tokens
    for label_c, s2_set in enumerate(ordered_s2):
        for u in z_classes_map[s2_set]:
            z_hat[u] = label_c
        # Every `v in s2_set == Out^2(u)` has `x(v) == z(u) == label_c`!
        for v in s2_set:
            if x_hat[v] != -1 and x_hat[v] != label_c:
                return {
                    "status": "ABSTAIN_NON_PRODUCT_TOKENIZATION",
                    "K": K,
                    "witness": {
                        "kind": "X_Z_ALIGNMENT_COLLISION",
                        "token": v,
                        "conflicting_x_labels": [x_hat[v], label_c],
                    },
                }
            x_hat[v] = label_c

    if any(v < 0 for v in x_hat) or any(v < 0 for v in z_hat):
        return {
            "status": "ABSTAIN_NON_PRODUCT_TOKENIZATION",
            "K": K,
            "witness": {"kind": "UNASSIGNED_COORDINATE", "x_hat": x_hat, "z_hat": z_hat},
        }

    # Recover aligned `y_hat[u]` via `v in Out(u) => x(v) == y(u)`:
    y_hat = [-1] * num_tokens
    for u in range(num_tokens):
        x_vals = {x_hat[v] for v in out_adj[u]}
        if len(x_vals) != 1:
            return {
                "status": "ABSTAIN_NON_PRODUCT_TOKENIZATION",
                "K": K,
                "witness": {
                    "kind": "INCONSISTENT_MIDDLE_SHIFT_COORDINATE",
                    "token": u,
                    "out_neighbors": sorted(out_adj[u]),
                    "neighbor_x_labels": sorted(x_vals),
                },
            }
        y_hat[u] = next(iter(x_vals))

    coords = [(x_hat[u], y_hat[u], z_hat[u]) for u in range(num_tokens)]
    if len(set(coords)) != num_tokens:
        # Find explicit colliding token pair:
        seen_c: dict[tuple[int, int, int], int] = {}
        pair_col = (0, 0)
        for u, c_tup in enumerate(coords):
            if c_tup in seen_c:
                pair_col = (seen_c[c_tup], u)
                break
            seen_c[c_tup] = u
        return {
            "status": "ABSTAIN_NON_PRODUCT_TOKENIZATION",
            "K": K,
            "witness": {
                "kind": "DUPLICATE_INFERRED_TRIPLE",
                "colliding_tokens": list(pair_col),
                "shared_triple": list(coords[pair_col[0]]),
            },
        }

    # Verify exact shift edges `(u, v) in E <=> (x(v), y(v)) == (y(u), z(u))`:
    inv_coords = {c_tup: u for u, c_tup in enumerate(coords)}
    for u in range(num_tokens):
        expected_out = {inv_coords[(coords[u][1], coords[u][2], w)] for w in range(K)}
        if out_adj[u] != expected_out:
            return {
                "status": "ABSTAIN_NON_PRODUCT_TOKENIZATION",
                "K": K,
                "witness": {
                    "kind": "SHIFT_GRAPH_ISOMORPHISM_FAILURE",
                    "token": u,
                    "observed_out": sorted(out_adj[u]),
                    "expected_out": sorted(expected_out),
                },
            }

    if reset_token is not None and coords[reset_token] != (0, 0, 0):
        return {
            "status": "ABSTAIN_INVALID_RESET_FIXED_POINT",
            "K": K,
            "witness": {
                "kind": "RESET_TOKEN_NOT_SELF_LOOP",
                "reset_token": reset_token,
                "inferred_coords": list(coords[reset_token]),
            },
        }

    # Enumerate all `(K - 1)!` (or `K!` if no reset_token) diagonal symbol automorphisms `tau in S_K`:
    automorphisms: list[tuple[tuple[int, int, int], ...]] = []
    sym_perms = (
        [(0,) + p for p in itertools.permutations(range(1, K))]
        if reset_token is not None
        else list(itertools.permutations(range(K)))
    )
    for tau in sym_perms:
        automorphisms.append(tuple((tau[c[0]], tau[c[1]], tau[c[2]]) for c in coords))

    return {
        "status": "FACTORIZED_OK",
        "K": K,
        "canonical_coords": [list(c) for c in coords],
        "indistinguishable_coordinate_systems_count": len(automorphisms),
        "all_indistinguishable_coordinate_systems": [[list(c) for c in aut] for aut in automorphisms],
    }


def _solve_partial_graph_competing_factorizations(
    K: int,
    num_tokens: int,
    out_adj: list[set[int]],
    in_adj: list[set[int]],
    reset_token: int | None,
    under_deg_tokens: list[int],
) -> dict[str, Any]:
    """On a partial transition graph with missing edges/symbols, search up to 2 distinct valid
    de Bruijn coordinate embeddings (modulo diagonal symbol relabeling when `K == 2`) to test
    unique recoverability vs genuine competing-completion ambiguity!
    """
    if K > 2:
        return {
            "status": "ABSTAIN_MISSING_SYMBOLS_UNDERDETERMINED",
            "K": K,
            "witness": {
                "kind": "INCOMPLETE_TRANSITION_DEGREES",
                "underdetermined_tokens_count": len(under_deg_tokens),
                "sample_underdetermined_tokens": under_deg_tokens[:6],
            },
        }

    # For `K == 2` (`8` tokens, `8! = 40,320` bijections; `20,160` fixing `reset_token -> (0,0,0)`):
    # Enumerate ALL valid embeddings consistent with `out_adj`!
    triples_8 = [(x, y, z) for x in range(2) for y in range(2) for z in range(2)]
    valid_embeddings: list[tuple[tuple[int, int, int], ...]] = []
    for perm_tr in itertools.permutations(triples_8):
        if reset_token is not None and perm_tr[reset_token] != (0, 0, 0):
            continue
        if reset_token is None and perm_tr[0][0] != 0:
            continue
        ok = True
        for u in range(8):
            if not out_adj[u]:
                continue
            xu, yu, zu = perm_tr[u]
            for v in out_adj[u]:
                xv, yv, _zv = perm_tr[v]
                if xv != yu or yv != zu:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            valid_embeddings.append(perm_tr)
            if len(valid_embeddings) >= 8:
                break

    if not valid_embeddings:
        return {
            "status": "ABSTAIN_NON_PRODUCT_TOKENIZATION",
            "K": K,
            "witness": {"kind": "NO_CONSISTENT_DE_BRUIJN_EMBEDDING_EXISTS"},
        }
    if len(valid_embeddings) == 1:
        return {
            "status": "FACTORIZED_OK",
            "K": K,
            "canonical_coords": [list(c) for c in valid_embeddings[0]],
            "indistinguishable_coordinate_systems_count": 1,
            "all_indistinguishable_coordinate_systems": [[list(c) for c in valid_embeddings[0]]],
        }

    return {
        "status": "MULTIPLE_COMPETING_FACTORIZATIONS",
        "K": K,
        "canonical_coords": [list(c) for c in valid_embeddings[0]],
        "indistinguishable_coordinate_systems_count": len(valid_embeddings),
        "all_indistinguishable_coordinate_systems": [[list(c) for c in emb] for emb in valid_embeddings],
        "witness": {
            "kind": "TWO_COMPETING_COORDINATE_EMBEDDINGS",
            "embedding_a": [list(c) for c in valid_embeddings[0]],
            "embedding_b": [list(c) for c in valid_embeddings[1]],
            "underdetermined_tokens": under_deg_tokens,
        },
    }


def check_coordinate_ambiguity_decision_consistency(
    candidate_coord_systems: list[list[list[int]]],
    K: int,
    rule_kind: str = "deadline_sum_yz_mod_K",
) -> dict[str, Any]:
    """Given all indistinguishable coordinate systems `[coords_0, coords_1, ...]`, lift `rule_kind`
    into each coordinate system, canonicalize the resulting partition modulo response renaming,
    and check whether ALL indistinguishable coordinate systems induce the IDENTICAL partition
    decision (safe to deploy!) or CONTRADICTORY partitions (must abstain with explicit witness!).
    """
    canonical_partitions: list[tuple[tuple[int, ...], ...]] = []
    for coords in candidate_coord_systems:
        if rule_kind == "deadline_sum_yz_mod_K":
            # Cyclic group Z_K addition `(y + z) mod K`:
            row = tuple((c[1] + c[2]) % K for c in coords)
            tbl = canonicalize_partition_rgs((row,))
        elif rule_kind == "strict_lead_public_3trit":
            # Public-conditioned 3-trit `{0: pub==true, 1: y_true!=y_pub, 2: other_diff}`:
            D = len(coords)
            rows = []
            for p_idx in range(D):
                py = coords[p_idx][1]
                r_p = []
                for t_idx in range(D):
                    if t_idx == p_idx:
                        r_p.append(0)
                    elif coords[t_idx][1] != py:
                        r_p.append(1)
                    else:
                        r_p.append(2)
                rows.append(tuple(r_p))
            tbl = canonicalize_partition_rgs(tuple(rows))
        elif rule_kind == "asymmetric_weighted_y_plus_2z_mod_K":
            row = tuple((c[1] + 2 * c[2]) % K for c in coords)
            tbl = canonicalize_partition_rgs((row,))
        else:
            raise ValueError(f"Unknown rule_kind: {rule_kind}")
        canonical_partitions.append(tbl)

    unique_parts = list(dict.fromkeys(canonical_partitions))
    if len(unique_parts) == 1:
        return {
            "contradictory_decisions": False,
            "action": "CERTIFIED_INVARIANT_DECISION",
            "canonical_partition": [list(r) for r in unique_parts[0]],
            "witness": None,
        }

    # Find concrete disagreeing pair of coordinate systems `(i=0, j)` and concrete token `u`:
    j_diff = next(j for j in range(1, len(canonical_partitions)) if canonical_partitions[j] != canonical_partitions[0])
    diff_cells = [
        (c_i, s_i, canonical_partitions[0][c_i][s_i], canonical_partitions[j_diff][c_i][s_i])
        for c_i in range(len(canonical_partitions[0]))
        for s_i in range(len(canonical_partitions[0][0]))
        if canonical_partitions[0][c_i][s_i] != canonical_partitions[j_diff][c_i][s_i]
    ]
    return {
        "contradictory_decisions": True,
        "action": "ABSTAIN_CONTRADICTORY_COORDINATE_DECISIONS",
        "distinct_partition_count": len(unique_parts),
        "witness": {
            "coord_system_0": candidate_coord_systems[0],
            "coord_system_alt": candidate_coord_systems[j_diff],
            "first_disagreeing_cells_ctx_tok_val0_valAlt": [list(d) for d in diff_cells[:6]],
        },
    }


def price_ad223q_deployment_economics(
    num_tokens_M: int,
    response_alphabet_r: int,
    public_conditioned: bool,
    probe_period_ticks: int,
    horizon_ticks: int,
    retained_history_bytes: int,
    verifier_calls: int,
    verifier_ms: float,
    setup_factorization_ms: float,
) -> dict[str, Any]:
    """Keep mathematical response count `r` strictly separate from 6-component measured economics!"""
    paid_probes = (horizon_ticks + probe_period_ticks - 1) // probe_period_ticks
    return_path_bits_per_probe = math.ceil(math.log2(max(2, num_tokens_M))) if public_conditioned else 0
    reply_bits_per_probe = 0 if response_alphabet_r <= 1 else math.ceil(math.log2(response_alphabet_r))
    clock_sync_bits_per_tick = 1  # 1-bit modulo-2 even/odd phase synchronization bit

    return {
        "mathematical_response_alphabet_r": response_alphabet_r,
        "measured_6component_economics": {
            "return_path_to_trusted_producer_bits_per_episode": paid_probes * return_path_bits_per_probe,
            "clock_and_synchronization_bits_per_episode": horizon_ticks * clock_sync_bits_per_tick,
            "trusted_reply_bits_per_episode": paid_probes * reply_bits_per_probe,
            "total_wire_side_channel_bits_per_episode": paid_probes * (return_path_bits_per_probe + reply_bits_per_probe),
            "retained_history_bytes": retained_history_bytes,
            "verifier_calls": verifier_calls,
            "verifier_wall_ms": round(verifier_ms, 3),
            "setup_factorization_wall_ms": round(setup_factorization_ms, 3),
        },
    }


def freeze_followup29a(out_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    # Self-test strictly on binary `K = 2` (`8` tokens) BEFORE freezing for `K = 3, 4` fresh alphabets,
    # non-product tokenizations, missing symbols, shifted tick phases, one-sided feedback, & delays!
    edges_k2 = [
        (x + 2 * y + 4 * z, y + 2 * z + 4 * w)
        for x in range(2)
        for y in range(2)
        for z in range(2)
        for w in range(2)
    ]
    fac_k2 = infer_anonymous_token_factorization(8, edges_k2, reset_token=0)
    _require(
        fac_k2["status"] == "FACTORIZED_OK" and fac_k2["indistinguishable_coordinate_systems_count"] == 1,
        f"Binary K=2 factorization self-test failed: {fac_k2}",
    )
    cons_k2 = check_coordinate_ambiguity_decision_consistency(
        fac_k2["all_indistinguishable_coordinate_systems"], K=2, rule_kind="deadline_sum_yz_mod_K"
    )
    _require(not cons_k2["contradictory_decisions"], "K=2 unique coordinate system cannot disagree")

    src_sha = hashlib.sha256(
        inspect.getsource(infer_anonymous_token_factorization).encode("utf-8")
    ).hexdigest()

    receipt = {
        "schema_version": "phase_ad_followup29a_ad223q_anonymous_factorization_freeze.v1",
        "frozen_before_fresh_alphabets_and_stress_regimes": True,
        "factorization_solver_source_sha256": src_sha,
        "binary_K2_dev_selftest": {
            "status": fac_k2["status"],
            "indistinguishable_coordinate_systems_count": fac_k2["indistinguishable_coordinate_systems_count"],
            "decision_consistency": cons_k2["action"],
        },
        "predeclared_post_freeze_evaluation_matrix": {
            "fresh_alphabets": ["K=3 (27 anonymous tokens)", "K=4 (64 anonymous tokens, Z_4 order-2 vs order-4 automorphism clash)"],
            "non_product_tokenizations": [
                "merged_7token_lossy_quotient",
                "8token_degree_skewed_non_cartesian_shift",
            ],
            "missing_symbol_regimes": [
                "K=2 sparse_clean_prefix_competing_embeddings",
                "K=3 unobserved_symbol_underdetermined_abstention",
            ],
            "temporal_and_feedback_challenges": [
                "shifted_tick_phase_odd_vs_even",
                "one_sided_feedback_nominal_only_vs_pulse_only",
                "observation_reply_delay_delta_0_1_2_ticks",
            ],
            "baselines": [
                "explicit_field_alignment_hints",
                "anonymous_debruijn_factorization_lifted_transfer",
                "train_from_scratch_cegis_no_factorization",
                "random_frozen_rules",
            ],
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    res = freeze_followup29a()
    print(json.dumps({"status": "FROZEN_29A_PASS", "solver_sha256": res["factorization_solver_source_sha256"]}, indent=2))
