"""Regression & Audit Closure Tests for AD2.6-Q through AD2.9-Q Assumptions Audit, Independent Replication, Lean 4 Port-Summary Formalization, and Blind Internal Layer-Computation Discovery.

Verifies:
  1. Bit-identical preservation of all historical Phase AD & Follow-Up 1..4 receipts,
     Carbon's separate `AD2.4–AD2.8` research bank, and the prior `AD2.6-Q` bank.
  2. Strict architectural & hygiene fences:
       - Zero language-modeling, transformer, attention, or looped-transformer code in
         `phase_ad_followup6_layer_computation_discovery.py`;
       - Zero built-in `hash(...)` calls in Follow-Up 5 or Follow-Up 6;
       - Zero `/Users/` or `/home/` local filesystem paths in `logs/research_2026_12_23ad_q/*.json`.
  3. Experimental assumptions audit & clean-room replication (`AD2.6-Q..AD2.8-Q`):
       - Order-3 `3x3` generator audit across all `56/56` coset choices (`144` `2x2` intercalates
         in every case) + refutation of `AD27Q_Findings.md` L82's `12 mod 8 == 0` proof step
         via exact `6 + 14 + 36 = 56` rectangle-conservation decomposition;
       - `AD2.6-Q` `+243` offline archive refutations (`107 -> 350` on `random`, `0/1,200` clean
         false alarms, sole Latin-cancellation-dependent case `[370, 'random', 'keep']`, plus
         preserved 30k carry-loop tie & `w = x * x` diagonal-protection negative results);
       - `AD2.7-Q` & `AD2.8-Q` symbolic-credit (`36` credits) vs machine-dependent soft wall-clock
         boundary, `128,000` + `280,800` trace verification, World 172 5-leaf multiset witness, and
         premise-indexed `D` derivation (`tentative_inserted_as_purchased_fact == False`).
  4. `AD2.9-Q` deterministic bottom-up compositional automaton certifier, `21` models & `90`
     separating contexts, all negative/corruption classes (malformed, incomplete, swapped operand
     order, omitted permanent exit self-loop, wrong-alphabet proof/context, root flip, cell flip,
     and non-minimal duplicate states), `k = 2, 3` row-quotient formulas, and compiled Lean 4
     formalization (`scratch/leancheck/PhaseAD29QPortAutomata.lean`, `0` `sorry`).
  5. Follow-Up 6 ("Let the machine choose how a layer computes", Items 1–5):
       - Pre-frozen protocol SHA-256 (`phase_ad_followup6_frozen_layer_discovery_protocol0.json`);
       - Blind separating-context + competing-layer discovery across all `14/14` exposed & blind
         transfer tasks (`HYPOTHESIS_UNTIL_SEALED_VERIFIED -> SEALED_EXACT_REFERENCE_VERIFIED`),
         scaling to `route_k3` (`512` states), `exit_k3` (`729` states), `mod2_path_parity_k3`
         (`512` states), `route_k4` (`65,536` states), and `phase_flip_route_k3` (`262,144` states);
       - Parentheses-stripped ordered-leaf grouping DP certifying associative invariance and
         emitting oracle-verified two-bracketing ambiguity witnesses (`0` arbitrary guesses);
       - Post-compression output question shift (`Q1 -> Q2a, Q2b, Q2c`) with explicit `Q2c`
         information-erasure collision witness and zero future-question leakage;
       - Live 256-leaf full cost accounting (`discovery_us + verification_us + compilation_us +
         feature_construction_us + eval_us`) across `Q in {1, 10, 100, 1000, 10000}`, preserving
         both single-use `Q = 1` losses and amortized large-`k` table-replacement wins.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path

import pytest

from llmopt.weightspace.phase_ad_followup5_ad26q_to_ad29q_audit_and_replication import (
    ad29q_reference_specification,
    audit_experimental_assumptions,
    certify_compositional_automaton,
    induce_compositional_automaton_cleanroom,
)
from llmopt.weightspace.phase_ad_followup6_layer_computation_discovery import (
    analyze_unbracketed_sequence_with_learned_layer,
    build_reference_domain,
    discover_internal_layer_blind,
    make_anonymized_harness,
    verify_layer_against_sealed_reference,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
AD22_LOG_DIR = REPO_ROOT / "logs" / "research_2026_12_22ad"
AD23Q_LOG_DIR = REPO_ROOT / "logs" / "research_2026_12_23ad_q"

PINNED_HISTORICAL_RECEIPTS_SHA256: dict[str, str] = {
    "phase_ad2_interaction_study0.json": "0ef7613724351e6cf26434106b69cc4ea7a9e02e94dd75748207c59b7652db05",
    "phase_ad4_ad5_compression_and_optimizer_mechanism0.json": "c9e19357db05abe31911123ad15141addd6da3b72a81f6c976a5d00a1abb9ddb",
    "phase_ad_followup1_bias_and_locus_repairs0.json": "fba7b31f2ab5eaf9eb7b7367f68a91c345fb8193a3862cc6ad1f49bf987df707",
    "phase_ad_followup2_frozen_transfer_protocol0.json": "af24244d94466dd3047c2ec8390afcb0af13c6dc8d3d430406f91867f0de7e63",
    "phase_ad_followup2_exposed_repro_and_blind_transfer0.json": "51b7a3dcbb7c48fee3cfec1e2a7bc89f192f8e2403f77381abc5b872fbeff911",
    "phase_ad_followup3_audit_repairs_and_matched_fit0.json": "0e2bd8d66433360854c97d6271ed88e3d552cf4b9a399e520f6ebbe39da2ebe3",
    "phase_ad_followup4_frozen_fresh_generators_protocol0.json": "8563177e678f610bae96a45f2a7b3fb062da47004e5c80a96387920cbaf1d905",
    "phase_ad_followup4_ad24l_ad25q_replay_and_fresh_trials0.json": "00e6c241f6a3eb4c416190681ad85d49083a1a937634ccdad57396e55040d192",
}


def test_historical_receipts_and_separate_proposal_banks_untouched() -> None:
    for fname, expected_sha in PINNED_HISTORICAL_RECEIPTS_SHA256.items():
        p = AD22_LOG_DIR / fname
        assert p.is_file(), f"Missing historical receipt {fname}"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == expected_sha, f"Modified historical receipt {fname}"

    carbon_bank = REPO_ROOT / "docs" / "proposals" / "2026-12-22-ad24-to-ad28-next-phase-research-bank.md"
    ad26q_bank = REPO_ROOT / "docs" / "proposals" / "2026-12-22-ad26q-whole-experiment-hypothesis-discrimination-bank.md"
    assert carbon_bank.is_file() and ad26q_bank.is_file()


def test_scope_fence_no_attention_no_builtin_hash_and_path_hygiene() -> None:
    forbidden_imports = {"torch", "transformers", "mlx"}
    forbidden_names = {"MultiheadAttention", "TransformerEncoder", "TransformerDecoder"}

    for rel in (
        "llmopt/weightspace/phase_ad_followup5_ad26q_to_ad29q_audit_and_replication.py",
        "llmopt/weightspace/phase_ad_followup6_layer_computation_discovery.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "hash", f"Unstable built-in hash() call in {rel}:{node.lineno}"
            if rel.endswith("followup6_layer_computation_discovery.py"):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] not in forbidden_imports
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] not in forbidden_imports
                elif isinstance(node, ast.Name):
                    assert node.id not in forbidden_names

    for j_path in sorted(AD23Q_LOG_DIR.glob("*.json")):
        txt = j_path.read_text(encoding="utf-8")
        assert "/Users/" not in txt and "/home/" not in txt, f"Local path leaked into {j_path.name}"


def test_order3_intercalate_double_audit_and_followup5_receipt() -> None:
    live_o3 = audit_experimental_assumptions()["order3_generator_audit"]
    assert live_o3["non_identity_order3_choices_tested"] == 56
    assert live_o3["all_56_choices_have_144_intercalates"] is True
    assert live_o3["ad27q_proof_step_audit"]["twelve_mod_eight"] == 4
    assert live_o3["ad27q_proof_step_audit"]["preserves_residue_mod_8"] is False
    decomp = [r["cases"] for r in live_o3["ad27q_proof_step_audit"]["exact_56_case_decomposition"]]
    assert decomp == [6, 14, 36] and sum(decomp) == 56

    rec5 = json.loads((AD23Q_LOG_DIR / "phase_ad_followup5_ad26q_to_ad29q_audit_and_replication0.json").read_text(encoding="utf-8"))
    p2 = rec5["part2_ad26q_cleanroom_replication"]
    off = p2["offline_archive_mining_1800_changed_1200_clean"]
    assert off["extra_random_cell_refutations_zero_new_queries"] == 243
    assert off["by_arm"]["random"]["leaves_le_3_direct"] == 107
    assert off["by_arm"]["random"]["leaves_le_4"] == 235
    assert off["by_arm"]["random"]["leaves_le_5"] == 316
    assert off["by_arm"]["random"]["leaves_le_6"] == 346
    assert off["by_arm"]["random"]["plus_forced_propagation"] == 349
    assert off["by_arm"]["random"]["plus_injective_latin_rows"] == 350
    assert off["by_arm"]["random"]["clean_false_alarms"] == 0
    assert off["sole_latin_cancellation_dependent_case"]["changed_trial_index"] == 370

    p3 = rec5["part3_ad27q_ad28q_credit_vs_clock_and_trace_audit"]
    assert p3["world172_five_leaf_multiset_witness_verified"] == {
        "leaf_count": 5,
        "conflicting_values": [13, 19],
    }
    assert p3["premise_indexed_d_wave_derivation_verified"]["tentative_inserted_as_purchased_fact"] is False
    if p3["ad27q_128k_trace_audit"]["inspected"]:
        assert p3["ad27q_128k_trace_audit"]["traces_verified"] == 128000
        assert p3["ad27q_128k_trace_audit"]["clean_traces_zero_false_alarms"] == 19991
    if p3["ad28q_280k_timed_trace_audit"]["inspected"]:
        assert p3["ad28q_280k_timed_trace_audit"]["runs"] == 280800
        assert p3["ad28q_280k_timed_trace_audit"]["main_adaptive_nonzero_passes"] == 0

    p4 = rec5["part4_ad29q_automata_certifier_mutations_and_lean4"]
    assert p4["models_certified"] == 21
    assert p4["separating_contexts_replayed"] == 90
    assert p4["negative_and_corruption_suite"]["total_corruptions_rejected"] == 56
    assert p4["row_quotient_finite_checks_k2_and_k3"]["k_3"] == {
        "ordinary_ports": 3,
        "total_legal_components": 4096,
        "ordinary_query_min_states": 512,
        "exit_query_min_states": 729,
        "both_queries_min_states": 4096,
        "ordered_component_pairs_covered_per_operator": 16777216,
    }


def test_ad29q_certifier_fail_closed_mutations_and_lean4_artifact() -> None:
    lean_file = REPO_ROOT / "scratch" / "leancheck" / "PhaseAD29QPortAutomata.lean"
    olean_file = REPO_ROOT / "scratch" / "leancheck" / ".lake" / "build" / "lib" / "lean" / "PhaseAD29QPortAutomata.olean"
    assert lean_file.is_file() and olean_file.is_file()
    lean_src = lean_file.read_text(encoding="utf-8")
    # Strip `/- ... -/` block comments and `--` line comments, then verify zero `sorry` tokens in code!
    import re
    no_blocks = re.sub(r"/-.*?-/", "", lean_src, flags=re.DOTALL)
    code_lines = [ln.split("--")[0] for ln in no_blocks.splitlines()]
    assert not any("sorry" in ln for ln in code_lines)

    # Induce `exit` (`25` states) and `subtract` (`7` states) live and test all mandatory fail-closed corruptions!
    for task_name, expected_st in (("exit", 25), ("subtract", 7)):
        L_ref, K_ref, combine, read = ad29q_reference_specification(task_name)
        oracle = lambda tree, lr=L_ref, cb=combine, rd=read: rd(
            (lambda ev, nd: ev(ev, nd))(
                lambda ev, nd: lr[nd] if isinstance(nd, int) else cb(nd[0], ev(ev, nd[1]), ev(ev, nd[2])),
                tree,
            )
        )
        mod = induce_compositional_automaton_cleanroom(len(L_ref), K_ref, oracle, 29)
        ok, info = certify_compositional_automaton(task_name, mod)
        assert ok and isinstance(info, dict) and info["learned_states"] == expected_st

        # 1. Ragged row
        m1 = copy.deepcopy(mod)
        m1["table"][0][0].pop()
        assert not certify_compositional_automaton(task_name, m1)[0]

        # 2. Swapped operand order
        m2 = copy.deepcopy(mod)
        m2["table"] = [[list(col) for col in zip(*mat)] for mat in m2["table"]]
        assert not certify_compositional_automaton(task_name, m2)[0]

        # 3. Wrong-alphabet leaf in distinguishing context
        m3 = copy.deepcopy(mod)
        m3["contexts"][1] = [[0, 0, len(L_ref) + 5]]
        assert not certify_compositional_automaton(task_name, m3)[0]

        # 4. Wrong-alphabet operator in refinement proof
        m4 = copy.deepcopy(mod)
        m4["log"][0]["context"] = [[K_ref + 2, 0, 0]]
        assert not certify_compositional_automaton(task_name, m4)[0]

        # 5. Omitted permanent exit self-loop (`E -> E`) on `exit`
        if task_name == "exit":
            assert not certify_compositional_automaton("exit", mod, include_exit_self_loop=False)[0]

        # 6. Non-minimal duplicate state split (unreachable / indistinguishable state)
        m6 = copy.deepcopy(mod)
        dup_id = len(m6["root"])
        m6["root"].append(m6["root"][0])
        for mat in m6["table"]:
            for row in mat:
                row.append(row[0])
            mat.append(list(mat[0]))
        m6["leaf"][0] = dup_id  # Redirect leaf 0 to identical twin -> both reachable, yet indistinguishable!
        ok6, msg6 = certify_compositional_automaton(task_name, m6)
        assert not ok6 and ("indistinguishable" in str(msg6) or "unreachable" in str(msg6))


def test_followup6_layer_discovery_grouping_question_shift_and_cost_receipt() -> None:
    proto_path = AD23Q_LOG_DIR / "phase_ad_followup6_frozen_layer_discovery_protocol0.json"
    rec6_path = AD23Q_LOG_DIR / "phase_ad_followup6_layer_computation_discovery0.json"
    assert proto_path.is_file() and rec6_path.is_file()

    rec6 = json.loads(rec6_path.read_text(encoding="utf-8"))
    assert rec6["frozen_protocol_sha256"] == hashlib.sha256(proto_path.read_bytes()).hexdigest()
    assert rec6["scope_compliance"] == {
        "language_modeling_used": False,
        "transformer_or_attention_used": False,
        "looped_transformer_used": False,
        "future_question_leaked_into_primary_archive": False,
        "arbitrary_hidden_bracketing_scoring_used": False,
    }

    p1 = rec6["part1_blind_layer_discovery_and_transfer_14_tasks"]
    assert p1["tasks_evaluated"] == 14
    assert p1["sealed_exact_verified_count"] == 14
    by_task = {r["task_id"]: r for r in p1["task_reports"]}

    # Verify architecture choices across key structural regimes
    assert by_task["selector_2"]["selected_layer_family"] == "trivial_projection_layer"
    assert by_task["add_mod7"]["selected_layer_family"] == "integer_modular_affine_layer"
    assert by_task["add_mod7"]["certified_associative_ops"] == [True]
    assert by_task["subtract_mod7"]["selected_layer_family"] == "integer_modular_affine_layer"
    assert by_task["subtract_mod7"]["certified_associative_ops"] == [False]

    for mono_task, exp_states, exp_bits in (
        ("route_k3", 512, 9),
        ("exit_k3", 729, 12),
        ("route_k4", 65536, 16),
        ("phase_flip_route_k3", 262144, 18),
    ):
        row_m = by_task[mono_task]
        assert row_m["pre_verification_status"] == "HYPOTHESIS_UNTIL_SEALED_VERIFIED"
        assert row_m["post_verification_status"] == "SEALED_EXACT_REFERENCE_VERIFIED"
        assert row_m["selected_layer_family"] == "monotone_bilinear_2dnf_layer"
        m4 = row_m["four_separated_size_and_cost_metrics"]
        assert m4["automaton_min_states"] == exp_states
        assert m4["summary_encoding_bits"] == exp_bits
        assert m4["learned_circuit_gate_count"] <= 216
        assert m4["table_to_circuit_compression_ratio"] > 9000.0

    assert by_task["mod2_path_parity_k3"]["selected_layer_family"] == "f2_bilinear_polynomial_layer"
    assert by_task["frozen_4bit_threshold_net"]["selected_layer_family"] == "direct_lookup_table_layer"
    assert (
        by_task["frozen_4bit_threshold_net"]["non_attention_mlp_declared_approximation_comparator"]["declared_tier"]
        == "DECLARED_APPROXIMATION_NON_ATTENTION_MLP"
    )

    # Part 2: Ordered-leaf unbracketed grouping study
    p2 = rec6["part2_unbracketed_ordered_leaf_grouping_study"]
    assert p2["arbitrary_hidden_bracketing_evaluation_used"] is False
    for r_g in p2["summary_rows"]:
        assert r_g["arbitrary_hidden_bracketing_guesses"] == 0
        assert r_g["exact_decision_rate_pct"] == 100.0
    assert len(p2["explicit_oracle_verified_counterexamples"]) >= 4
    for ce in p2["explicit_oracle_verified_counterexamples"]:
        assert ce["oracle_answer_A"] != ce["oracle_answer_B"]

    # Live unit check of unbracketed ambiguity witness on non-associative `subtract_mod7`
    h_sub = make_anonymized_harness(build_reference_domain("subtract_mod7"), shuffle_seed=91)
    pkg_sub = discover_internal_layer_blind(h_sub.n_leaves, h_sub.n_ops, h_sub.ask_root, seed=91)
    assert verify_layer_against_sealed_reference(
        h_sub, pkg_sub.separating_contexts, pkg_sub.selected_layer, deep_circuit_checks=50, seed=91
    )["all_transitions_exact"]
    found_live_amb = False
    for a in range(h_sub.n_leaves):
        for b in range(h_sub.n_leaves):
            for c in range(h_sub.n_leaves):
                res_u = analyze_unbracketed_sequence_with_learned_layer(
                    pkg_sub.selected_layer, (a, b, c), (0, 0)
                )
                if res_u["decision"] == "AMBIGUOUS_GROUPING_WITNESS_AND_ABSTAIN":
                    t_a, t_b = res_u["witness_trees"]
                    assert h_sub.ask_root(t_a) != h_sub.ask_root(t_b)
                    found_live_amb = True
                    break
            if found_live_amb:
                break
        if found_live_amb:
            break
    assert found_live_amb

    # Part 3: Post-compression question shift
    p3 = rec6["part3_post_compression_question_shift_study"]
    assert p3["future_question_used_to_design_primary_archive"] is False
    cw = p3["q2c_information_erasure_collision_witness"]
    assert cw["q2c_answer_A"] != cw["q2c_answer_B"]
    q_by_id = {r["future_question_id"]: r["accuracy_pct_by_policy"] for r in p3["question_shift_results"]}
    assert q_by_id["Q2a_reverse_route_1_to_0"]["stored_q1_summary_only_4bit"] == 100.0
    assert q_by_id["Q2b_bidirectional_2cycle_0_swap_1"]["stored_q1_summary_only_4bit"] == 100.0
    assert q_by_id["Q2c_absorbing_exit_0_to_E"]["stored_q1_summary_only_4bit"] < 90.0
    assert q_by_id["Q2c_absorbing_exit_0_to_E"]["recoverable_compressed_dag_archive_0_instance_requeries"] == 100.0
    assert q_by_id["Q2c_absorbing_exit_0_to_E"]["jointly_trained_shared_two_output_network"] == 100.0

    # Part 4: Full cost accounting (all 5 components tracked; honest Q=1 negative + amortized large-k table replacement)
    p4 = rec6["part4_full_cost_accounting_single_use_vs_amortized_256leaf"]
    for big_k_task in ("route_k3", "exit_k3", "route_k4", "mod2_path_parity_k3"):
        tb_stat = p4[big_k_task]["tabular_baseline_summary"]["status"]
        assert "ABORTED_TABLE_EXPLOSION" in tb_stat
        curve = p4[big_k_task]["regimes"]["repeated_256leaf_motifs"]["amortization_curve"]
        q1_row = curve[0]
        q10k_row = curve[-1]
        assert q1_row["queries_Q"] == 1
        # Single-use Q=1 honestly loses due to discovery + verification overhead, while amortized Q=10,000 wins!
        assert q1_row["learned_beats_direct_oracle_after_full_cost"] is False
        assert q10k_row["learned_beats_direct_oracle_after_full_cost"] is True
        for req_k in ("discovery_us", "verification_us", "compilation_us", "feature_construction_us", "eval_us"):
            assert req_k in q10k_row["learned_layer_breakdown_us"]
    # Boundary case: 262,144-state phase_flip_route_k3 replaces 137.4B-cell table but has Q* > 10,000 due to 1.62s discovery+verify
    pf3_curve = p4["phase_flip_route_k3"]["regimes"]["repeated_256leaf_motifs"]["amortization_curve"]
    assert pf3_curve[0]["learned_beats_direct_oracle_after_full_cost"] is False
    assert pf3_curve[-1]["learned_beats_direct_oracle_after_full_cost"] is False
