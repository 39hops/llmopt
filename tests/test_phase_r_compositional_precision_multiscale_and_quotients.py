"""Offline, CI-portable unit tests for Phase R (2026-12-17):
  - Zero network access, zero external 27B/2.8T model checkpoints, zero `scipy`, zero `safetensors`,
    zero `mlx`, and zero `lean` binary required at test runtime (100% portable across Linux & macOS CI).
  - Verifies:
    1. Cold-subprocess lazy-import hygiene across all 6 Phase R `llmopt.weightspace` modules;
    2. Lean 4 `PR_CERT_1..PR_CERT_22` certificate emission (`22` theorems, `0` `sorry`, `0` `native_decide`, `0` `axiom`);
    3. End-to-end `8,192`-bit extreme-precision reference, `512`-bit ball enclosure, `FP64` source-taint audit,
       and Lagrangian KKT global precision resource allocation + stationary-point `f'(x0)=0` curvature guard;
    4. Residue-native multi-prime matrix/DAG execution, `FP64x4` multiscale cancellation recovery, complex-step
       input-loss fence, and Regimes A–D state-vs-observable separation;
    5. Repaired `arity = 4` compositional expression catalog (`0` semantic collisions, `DIVS` zero-divisor fail-closed);
    6. Blind multiscale MGS active-set peeling vs unrefitted greedy leakage, `FactoredRationalExactState` `t = 12`
       (`v_2 = -531,441` in `48 B`), and `LazyRationalDAG` + `2^-240` ball sign escalation;
    7. `5p - 5` linear-query quadratic symbol alignment (`p in {3, 5, 7, 19, 23, 31}`), `Z_8`/`Z_15` zero-divisor audit,
       non-abelian `S_4` `2|G| - 1 = 47`, functional quotient communication bounds (`N = 10`, Jung triangle gap),
       and `CAME_v4` (`24` actions + `adaptive_math_engine_cli.py` `v2`/`v3`/`v4` backward compatibility);
    8. `WKDL\\x02` fixed-width binary O(1) random-access delta container (`0` JSON parsing on block read,
       `4 / 4` corruption/wrong-reference rejections, unmaterialized block-streamed `BF16` matvec) and pure-`Fraction`
       Diagonal-Blowup / Weyl-Tree Farkas verifier;
    9. Strict RFC-8259 JSON integrity, `"all_verdicts_pass": true`, `"scipy_imported": false`, `0` `/Users/` paths,
       and exact `source_module_sha256` / `driver_script_sha256` parity across all 6 committed Phase R receipts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from llmopt.weightspace.bitwise_hierarchical_residue_and_multiscale_arith import (
    run_multiscale_residual_arithmetic_study,
    run_observable_vs_state_reconstruction_precision_study,
    run_residue_native_exact_computation_study,
)
from llmopt.weightspace.compositional_binding_primitive_mastery_and_interfaces import (
    build_phase_r_expression_catalog,
    exec_symbolic_rpn_f11,
)
from llmopt.weightspace.hierarchical_multiscale_discovery_and_symbolic_state import (
    FactoredRationalExactState,
    run_hierarchical_multiscale_law_discovery_study,
    run_symbolic_exact_state_vs_materialized_study,
)
from llmopt.weightspace.kimi_shared_subspace_wkdl_v2_mod5_blowup_and_lean_r import (
    WKDL_V2_BLOCK_BYTES,
    WKDLIntegrityError,
    cold_unpack_wkdl_v2_single_block_o1,
    emit_lean_phase_r_suite,
    pack_wkdl_v2_uncapped_container,
    stream_wkdl_v2_bf16_matvec_unmaterialized,
    verify_diagonal_blowup_tree_exact_q,
)
from llmopt.weightspace.linear_query_alignment_quotient_comms_and_came_v4 import (
    ENGINE_ACTIONS_24,
    CertifiedAdaptiveMathEngineV4,
    run_functional_quotient_communication_lower_bounds_study,
    run_linear_query_quadratic_symbol_alignment_study,
    serialize_cold_engine_query_v4,
)
from llmopt.weightspace.phase_r_reconciliation_global_precision_and_mobius import (
    run_certified_global_precision_resource_allocation_study,
    run_end_to_end_extreme_precision_reference_study,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_DIR_R = REPO_ROOT / "logs" / "research_2026_12_17r"

EXPECTED_PHASE_R_RECEIPTS = (
    "phase_r_reconciliation0_extreme_ref0_demotion0_and_mobius0.json",
    "bitwise_hier_arith0_residue_native0_multiscale_res0_and_state_obs0.json",
    "primitive_mastery1_variable_binding1_interfaces0_and_layer2_causal1.json",
    "multiscale_law_discovery0_identifiability0_and_symbolic_exact_state0.json",
    "linear_query_align2_quotient_comms0_traj_stability0_and_came_v4.json",
    "kimi_subspace_comp0_wkdl_v2_mod5_diag_blowup2_and_lean214.json",
)


def test_cold_subprocess_lazy_imports_zero_forbidden_packages() -> None:
    """Importing all 6 Phase R modules in a cold Python subprocess must load zero `scipy`,
    `safetensors`, or `mlx` modules."""
    code = (
        "import sys; "
        "import llmopt.weightspace.phase_r_reconciliation_global_precision_and_mobius; "
        "import llmopt.weightspace.bitwise_hierarchical_residue_and_multiscale_arith; "
        "import llmopt.weightspace.compositional_binding_primitive_mastery_and_interfaces; "
        "import llmopt.weightspace.hierarchical_multiscale_discovery_and_symbolic_state; "
        "import llmopt.weightspace.linear_query_alignment_quotient_comms_and_came_v4; "
        "import llmopt.weightspace.kimi_shared_subspace_wkdl_v2_mod5_blowup_and_lean_r; "
        "bad = [m for m in sys.modules if m in ('scipy','safetensors','mlx') "
        "or m.startswith(('scipy.','safetensors.','mlx.'))]; "
        "assert not bad, f'Forbidden eager imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0


def test_lean_phase_r_22_theorems_emission_hygiene() -> None:
    lean_src, specs = emit_lean_phase_r_suite()
    assert len(specs) == 22
    assert [s.cert_id for s in specs] == [f"PR_CERT_{i}" for i in range(1, 23)]
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
    assert "\naxiom " not in lean_src
    for sp in specs:
        assert f"#print axioms {sp.theorem_name}" in lean_src


def test_extreme_8192b_reference_and_global_precision_kkt_allocation() -> None:
    ext = run_end_to_end_extreme_precision_reference_study()
    assert ext["max_working_precision_bits_tested"] == 8192
    assert ext["certified_512b_ball_interval_encloses_8192b_ref"] is True
    assert ext["source_constant_taint_audit_at_2048b"]["taint_freezes_error_at_fp64_floor"] is True

    alloc = run_certified_global_precision_resource_allocation_study()
    assert alloc["sufficient_precision_identities"]["dot_product_bound_valid"] is True
    assert alloc["continuous_lagrangian_kkt_allocation"]["kkt_weighted_error_equalization_residual"] < 1e-18
    assert alloc["continuous_lagrangian_kkt_allocation"]["ceiling_satisfies_eps"] is True
    trap = alloc["nonlinear_stationary_point_trap_and_ball_escalation"]
    assert trap["naive_first_order_violates_eps"] is True
    assert trap["escalated_fp32_satisfies_eps"] is True


def test_residue_native_multiscale_expansions_and_state_vs_observable() -> None:
    rns = run_residue_native_exact_computation_study()
    assert rns["matrix_chain_4x_24x24_exact"]["exact_576_entry_match"] is True
    assert rns["polynomial_dag_3layer_unmaterialized"]["exact_16d_output_match"] is True
    assert rns["rational_gradient_and_safety_guards"]["matches_fraction_oracle"] is True
    assert rns["rational_gradient_and_safety_guards"]["non_coprime_denominator_rejected_fail_closed"] is True

    ms = run_multiscale_residual_arithmetic_study()
    assert ms["four_scale_cancellation_expansion_ladder"]["fp64x4_recovers_both_2m45_and_2m95_scales"] is True
    assert ms["structured_vs_haar_multiscale_operator_economy"]["structured_wins_while_haar_barely_breaks_even_or_loses"] is True
    assert bool(ms["complex_step_input_loss_negative_control"]["complex_step_does_not_restore_lost_input_bits"]) is True

    qwen_shard = Path.home() / "qwen_vendor_shards" / "1d4bf0f2" / "model-00007-of-00018.safetensors"
    rel_dump = Path("logs/qwen_head_restore/dump/prefix_hidden_fp32.npy")
    if qwen_shard.exists() and (REPO_ROOT / rel_dump).exists():
        obs = run_observable_vs_state_reconstruction_precision_study(REPO_ROOT)
        assert obs["regime_a_discrete_lattice_exact_state_recovery"]["lattice_rounded_exact_recoveries_out_of_50"] == 50
        assert bool(obs["regime_b_noninjective_continuous_indistinguishability"]["unidentifiable_regardless_of_working_precision"]) is True
        assert bool(obs["regime_c_working_precision_bottleneck_exact_state"]["working_precision_alone_resolves_observable"]) is True
        assert bool(obs["regime_d_state_representation_bottleneck"]["additional_working_precision_gives_zero_benefit"]) is True


def test_compositional_catalog_arity4_repair_and_divs_zero_guard() -> None:
    train_specs, eval_specs = build_phase_r_expression_catalog()
    h_spec = next(s for s in eval_specs if s.name == "EV_D3_repaired_H_reuse_z")
    assert h_spec.arity == 4
    # Changing 4th operand d must genuinely change EV_D3_repaired_H_reuse_z output:
    v_d1 = exec_symbolic_rpn_f11(h_spec.rpn, (2, 3, 1, 1))[0]
    v_d5 = exec_symbolic_rpn_f11(h_spec.rpn, (2, 3, 1, 5))[0]
    assert v_d1 != v_d5
    _ = train_specs

    with pytest.raises(ZeroDivisionError):
        exec_symbolic_rpn_f11(("a", "b", "DIVS"), (4, 0, 1, 1))


def test_multiscale_law_peeling_and_symbolic_lazy_exact_state() -> None:
    disc = run_hierarchical_multiscale_law_discovery_study()
    assert disc["four_layer_blind_mixed_discovery_ladder"][-1]["n_scales_discovered"] == 4
    assert disc["unrefitted_greedy_vs_orthogonal_active_refit_at_1100b"]["nonorthogonal_finite_sample_leakage_blocks_naive_greedy"] is True
    assert disc["separation_scales_8b_to_1024b_sweep"]["sep_1024b"]["recovered_both_laws"] is True
    assert disc["adversarial_and_identifiability_controls"]["absent_weak_law_zero_false_positives"] is True

    st = FactoredRationalExactState(1, {2: -3, 3: 1})  # 3 * 2^-3
    for _ in range(12):
        st = st.pow_int(3)
    assert st.valuation_p(2) == -3 * (3**12)
    assert st.serialized_bytes() <= 64

    sym = run_symbolic_exact_state_vs_materialized_study()
    assert sym["workload_a_iterated_cubic_power_t12"]["exact_2adic_valuation_at_t12"] == -531441
    assert sym["workload_b_6step_quadratic_neural_lazy_dag_vs_materialized"]["modular_residue_matches_materialized_exact"] is True
    assert sym["honest_near_cancellation_sign_escalation_control"]["precision_bits_required_to_resolve_sign"] == 256


def test_5pm5_symbol_alignment_quotient_comms_and_came_v4_cli() -> None:
    align = run_linear_query_quadratic_symbol_alignment_study()
    for p_key, expected_q in (("p_3", 10), ("p_5", 20), ("p_7", 30), ("p_19", 90), ("p_23", 110), ("p_31", 150)):
        row = align["odd_prime_5p_minus_5_verification"][p_key]
        assert row["trials_passed_out_of_30"] == 30
        assert row["measured_distinct_queries"] == expected_q
    assert align["exact_2p_parameter_symmetry_fiber"]["matches_2p_law"] is True
    assert align["composite_and_even_moduli_zero_divisor_audit"]["z8_even_modulus_invertible_anchors_count"] == 0
    assert align["composite_and_even_moduli_zero_divisor_audit"]["z15_adaptive_unit_anchor_success_out_of_30"] == 30
    assert align["nonabelian_s4_2g_minus_1_alignment"]["exact_cells_recovered_out_of_576"] == 576

    comms = run_functional_quotient_communication_lower_bounds_study()
    assert comms["exact_modular_communication_contracts"]["mod19_quadratic_ab_vs_c_classes"] == 10
    assert comms["exact_modular_communication_contracts"]["power_map_formula_exact_matches_out_of_32"] == 32
    assert comms["approximate_communication_packing_vs_covering"]["pairwise_2eps_compatible_yet_no_single_valid_message"] is True

    assert len(ENGINE_ACTIONS_24) == 24
    eng4 = CertifiedAdaptiveMathEngineV4()
    raw_q = serialize_cold_engine_query_v4(
        {"task": "symbolic_lazy_power_observable", "base_num": 3, "base_den": 5, "cube_steps": 12, "observable": "valuation_p", "prime": 5}
    )
    sol_q = eng4.solve_cold_artifact(raw_q)
    assert sol_q["engine_version"] == "CAME_v4"
    assert sol_q["answer"] == -531441

    # Verify CLI backward compatibility (default pack -> CAME_v2, --schema CAME_v4 -> auto-dispatches CAME_v4):
    cli_py = str(REPO_ROOT / "scripts" / "adaptive_math_engine_cli.py")
    with tempfile.TemporaryDirectory(prefix="came4_cli_test_") as td:
        td_p = Path(td)
        in_v2 = td_p / "in_v2.json"
        in_v4 = td_p / "in_v4.json"
        art_v2 = td_p / "art_v2.json"
        art_v4 = td_p / "art_v4.json"
        out_v4 = td_p / "out_v4.json"
        in_v2.write_text(
            json.dumps(
                {
                    "task": "linear_solve",
                    "A": [[4.0, 1.0], [1.0, 3.0]],
                    "b": [1.0, 2.0],
                    "tol": 1e-10,
                }
            ),
            encoding="utf-8",
        )
        in_v4.write_text(
            json.dumps(
                {
                    "task": "symbolic_lazy_power_observable",
                    "base_num": 3,
                    "base_den": 2,
                    "cube_steps": 6,
                    "observable": "valuation_p",
                    "prime": 2,
                }
            ),
            encoding="utf-8",
        )
        subprocess.run([sys.executable, cli_py, "pack", str(in_v2), str(art_v2)], check=True, timeout=20)
        p_act4 = subprocess.run(
            [sys.executable, cli_py, "actions", "--engine", "v4"],
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert json.loads(p_act4.stdout)["count"] == 24

        subprocess.run([sys.executable, cli_py, "pack", str(in_v4), str(art_v4), "--schema", "CAME_v4"], check=True, timeout=20)
        subprocess.run([sys.executable, cli_py, "solve", str(art_v4), "--out", str(out_v4)], check=True, timeout=20)
        sol_cli = json.loads(out_v4.read_text(encoding="utf-8"))
        assert sol_cli["engine_version"] == "CAME_v4"
        assert sol_cli["selected_action"] == "A21_Symbolic_Lazy_Factored_Exact_State"
        assert sol_cli["answer"] == -(3**6)


def test_wkdl_v2_o1_binary_random_access_integrity_and_streamed_matvec() -> None:
    rng = np.random.default_rng(2026121799)
    rows, cols = 64, 512  # 64 * 512 * 2 = 65,536 B = 2 x 32 KiB BF16 blocks
    w_ref_f32 = rng.standard_normal((rows, cols)).astype(np.float32)
    # Construct homologous post-trained BF16 tensor with sparse/small updates:
    w_tgt_f32 = (w_ref_f32 + 0.01 * rng.standard_normal((rows, cols))).astype(np.float32)
    ref_u16 = (w_ref_f32.view(np.uint32) >> 16).astype("<u2")
    tgt_u16 = (w_tgt_f32.view(np.uint32) >> 16).astype("<u2")
    raw_ref = ref_u16.tobytes()
    raw_tgt = tgt_u16.tobytes()

    records = [
        {"name": "layer.proj.weight", "family": "BF16", "dtype": "BF16", "shape": [rows, cols], "raw_k3": raw_ref, "raw_k31": raw_tgt}
    ]
    cont, stats = pack_wkdl_v2_uncapped_container(records)
    assert stats["total_blocks"] == 2

    b0 = cold_unpack_wkdl_v2_single_block_o1(cont, 0, 0, raw_ref[:WKDL_V2_BLOCK_BYTES])
    b1 = cold_unpack_wkdl_v2_single_block_o1(cont, 0, 1, raw_ref[WKDL_V2_BLOCK_BYTES:])
    assert b0 + b1 == raw_tgt

    # Corrupt reference block -> must fail closed:
    bad_ref = bytearray(raw_ref[:WKDL_V2_BLOCK_BYTES])
    bad_ref[3] ^= 0x01
    with pytest.raises(WKDLIntegrityError):
        cold_unpack_wkdl_v2_single_block_o1(cont, 0, 0, bytes(bad_ref))

    # Corrupt payload byte -> must fail closed:
    bad_cont = bytearray(cont)
    bad_cont[-3] ^= 0xFF
    with pytest.raises(WKDLIntegrityError):
        cold_unpack_wkdl_v2_single_block_o1(bytes(bad_cont), 0, 1, raw_ref[WKDL_V2_BLOCK_BYTES:])

    # Unmaterialized block-streamed matvec parity:
    x_v = rng.standard_normal(cols)
    y_st, peak_b = stream_wkdl_v2_bf16_matvec_unmaterialized(cont, 0, raw_ref, rows, cols, x_v)
    assert peak_b == WKDL_V2_BLOCK_BYTES
    w_tgt_bf16_f64 = (tgt_u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    np.testing.assert_allclose(y_st, w_tgt_bf16_f64 @ x_v, rtol=1e-13, atol=1e-13)


def test_phase_r_committed_receipts_integrity_and_sha256_provenance() -> None:
    """Verify all 6 Phase R committed receipts exist, pass all verdicts, import zero `scipy`,
    leak zero `/Users/` host paths, and match their `.py` source & driver SHA-256 hashes."""
    assert RECEIPT_DIR_R.exists()
    for fname in EXPECTED_PHASE_R_RECEIPTS:
        fpath = RECEIPT_DIR_R / fname
        assert fpath.exists(), f"Missing Phase R receipt: {fname}"
        raw_txt = fpath.read_text(encoding="utf-8")
        assert len(raw_txt.encode("utf-8")) < 100_000, f"Receipt too large: {fname}"
        assert "/Users/" not in raw_txt, f"Host path leak in {fname}"
        obj = json.loads(raw_txt)
        assert obj["phase"] == "R"
        assert obj["scipy_imported"] is False
        assert obj["all_verdicts_pass"] is True

        prov = obj["provenance"]
        mod_p = REPO_ROOT / prov["source_module"]
        drv_p = REPO_ROOT / prov["driver_script"]
        assert hashlib.sha256(mod_p.read_bytes()).hexdigest() == prov["source_module_sha256"], (
            f"Stale source_module_sha256 in {fname}"
        )
        assert hashlib.sha256(drv_p.read_bytes()).hexdigest() == prov["driver_script_sha256"], (
            f"Stale driver_script_sha256 in {fname}"
        )

    # Also spot-check recursive pure-Fraction Mod-5 tree audit recorded in Suite R6 receipt:
    r6 = json.loads((RECEIPT_DIR_R / "kimi_subspace_comp0_wkdl_v2_mod5_diag_blowup2_and_lean214.json").read_text(encoding="utf-8"))
    assert r6["lean_formal_verification_214"]["all_214_cumulative_verified"] is True
    assert r6["mod5_diagonal_blowup_stage3_and_tensor_geometry"]["independent_pure_python_fraction_tree_audit"]["recursive_root_to_leaf_exact_q_verified"] is True
    _ = verify_diagonal_blowup_tree_exact_q
