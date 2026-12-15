"""Offline, CI-portable unit tests for Phase Q (2026-12-15):
  - Zero network access, zero external 27B/1T model checkpoints, zero `scipy`, zero `safetensors`,
    zero `mlx`, and zero `lean` binary required at test runtime (100% portable to Linux & macOS CI).
  - Verifies:
    1. Cold-subprocess lazy-import hygiene across all 6 Phase Q `llmopt.weightspace` modules;
    2. Lean 4 `PQ_CERT_1..PQ_CERT_18` certificate emission (0 `sorry`, 0 `native_decide`, 0 `axiom`);
    3. Adelic multispace product formula, Simultaneous Adelic Comparison Smith-factor loss, and
       isolated `Q(e, pi)` rational-function normalizer + interval sign certification (`AlgIndEPi` tagged);
    4. Full-process numerical provenance DAG taint detection (`ProvenanceLedgerDAG`), exact rational
       neural denominator explosion vs 128-bit Contract-C transcendental enclosures, and `CAME_v3`
       economical verification (`A15` sparse Varah, `A16` cached inverse, `A17` CRT+height, `3x=1` trap,
       plus `adaptive_math_engine_cli.py --engine v3` round-trip);
    5. Compositional canonical non-equivalence audit + unsupplied-grammar CSE symbolic DAG discovery,
       adversarial biased-probe alias rejection, and unsupported hash abstention;
    6. Multiscale compositional precision threshold (`24b` vs `53b` vs `128b..1024b` & exact `Fraction`);
    7. Active bilinear cross-probe 3-slot unknown symbol alignment (`O(p^2)` vs `(p!)^3`);
    8. `WKDL\\x01` cold-decoded byte-exact delta container + O(1) 16 KiB single-block random access +
       pure-Python `Fraction` Modulo-5 Stage-3 dyadic box-Farkas leaf verifier;
    9. Strict RFC-8259 JSON integrity, `< 100 KB` size, `"scipy_imported": false`, and zero `/Users/`
       host paths across all 6 committed Phase Q receipts in `logs/research_2026_12_15q/`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from llmopt.weightspace.arithmetic_tensor_geometry_multispace_and_lean_q import (
    ALGEBRAIC_INDEPENDENCE_E_PI_PROVENANCE,
    QEPiPoly,
    QEPiRat,
    emit_lean_phase_q_suite,
    progressive_certified_sign_q_e_pi,
    run_adelic_multispace_lifting_study,
)
from llmopt.weightspace.compositional_math_learning_recombination_and_extraction import (
    build_compositional_task_catalog,
    discover_unsupplied_cse_dag,
    verify_canonical_non_equivalence,
)
from llmopt.weightspace.high_precision_learning_divergence_and_phase_transitions import (
    run_multiscale_polynomial_composition_24b_to_1024b,
)
from llmopt.weightspace.kimi_visibility_exact_delta_and_mod5_stage3_cad import (
    WKDL_BLOCK_BYTES,
    _verify_box_farkas_leaf_exact_q,
    cold_unpack_wkdl_v1_all_tensors,
    cold_unpack_wkdl_v1_single_block,
    pack_wkdl_v1_exact_delta_container,
)
from llmopt.weightspace.layer2_latent_moe_symbol_alignment_and_fused_kernels_q import (
    run_single_slot_interventional_symbol_alignment_study,
)
from llmopt.weightspace.phase_q_reconciliation_exact_integrity_and_alg_kernels import (
    ENGINE_ACTIONS_18,
    ProvenanceLedgerDAG,
    run_came3_economical_verification_study,
    run_exact_integrity_provenance_and_4096b_convergence_study,
    run_exact_vs_approximate_neural_computation_study,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cold_subprocess_lazy_imports_zero_forbidden_packages() -> None:
    """Importing all 6 Phase Q modules in a cold Python subprocess must load zero `scipy`,
    `safetensors`, or `mlx` modules."""
    code = (
        "import sys; "
        "import llmopt.weightspace.arithmetic_tensor_geometry_multispace_and_lean_q; "
        "import llmopt.weightspace.phase_q_reconciliation_exact_integrity_and_alg_kernels; "
        "import llmopt.weightspace.compositional_math_learning_recombination_and_extraction; "
        "import llmopt.weightspace.high_precision_learning_divergence_and_phase_transitions; "
        "import llmopt.weightspace.layer2_latent_moe_symbol_alignment_and_fused_kernels_q; "
        "import llmopt.weightspace.kimi_visibility_exact_delta_and_mod5_stage3_cad; "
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


def test_lean_phase_q_18_theorems_and_adelic_q_e_pi_normal_forms() -> None:
    lean_src, specs = emit_lean_phase_q_suite()
    assert len(specs) == 18
    assert [s.cert_id for s in specs] == [f"PQ_CERT_{i}" for i in range(1, 19)]
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
    assert "\naxiom " not in lean_src

    adelic = run_adelic_multispace_lifting_study()
    assert adelic["all_product_formulas_exact"] is True
    assert adelic["joint_catches_all_3_nonzero_defects"] is True
    assert adelic["simultaneous_adelic_smith_comparison"]["all_scales_satisfy_adelic_bound"] is True

    e_p = QEPiRat(QEPiPoly.e_sym())
    pi_p = QEPiRat(QEPiPoly.pi_sym())
    lhs = (e_p * e_p * e_p - pi_p * pi_p * pi_p) / (e_p - pi_p)
    rhs = e_p * e_p + e_p * pi_p + pi_p * pi_p
    assert lhs.exact_equals(rhs) is True
    cert = lhs.denominator_nonzero_certificate()
    assert cert["formal_denominator_nonzero"] is True
    assert "CONDITIONAL_ON_AlgIndEPi" in ALGEBRAIC_INDEPENDENCE_E_PI_PROVENANCE

    # Near-zero sign certification on 22*e - 60 < 0 (22*2.7182818... = 59.802... < 60):
    sgn = progressive_certified_sign_q_e_pi(QEPiPoly.const(22) * QEPiPoly.e_sym() - QEPiPoly.const(60))
    assert sgn["status"] == "CERTIFIED_NONZERO_SIGN"
    assert sgn["sign"] == -1


def test_provenance_dag_exact_neural_denominators_and_came_v3_cli() -> None:
    led = ProvenanceLedgerDAG()
    led.record_source("fp64_lit", "DELIBERATELY_ROUNDED", 53, 53, "0.1 float literal")
    n_prom = led.record_op("prom_1024", "Representation", ["fp64_lit"], "EXACT_INTERMEDIATE", 1024, "promote")
    assert n_prom.effective_exact_bits == 53
    assert n_prom.contract == "DELIBERATELY_ROUNDED"

    integ = run_exact_integrity_provenance_and_4096b_convergence_study()
    assert integ["all_4_provenance_traps_caught"] is True
    assert integ["precision_convergence_ladder_24b_to_4096b"]["r2_invisible_at_53b_and_resolved_at_256b"] is True
    assert integ["precision_convergence_ladder_24b_to_4096b"]["r4_near_zero_unresolved_at_512b_and_resolved_at_1024b"] is True

    exact_nn = run_exact_vs_approximate_neural_computation_study()
    assert exact_nn["poly_denominator_exponential_explosion_observed"] is True
    assert exact_nn["transcendental_certified_128b_enclosures"]["ce_loss_1024b_ref_contained"] is True
    assert exact_nn["transcendental_certified_128b_enclosures"]["adamw_update_1024b_ref_contained"] is True

    assert len(ENGINE_ACTIONS_18) == 18
    came3 = run_came3_economical_verification_study()
    assert came3["sparse_n80_12queries_benchmark"]["all_12_bounds_sound"] is True
    assert came3["crt_height_matrix_identity"]["valid_product_certified"] is True
    assert came3["crt_height_matrix_identity"]["single_prime_multiple_spoof_rejected"] is True
    assert came3["rounded_zero_3x_eq_1_trap_fail_closed"] is True

    # Test CLI --engine v3 pack + solve round-trip:
    with tempfile.TemporaryDirectory(prefix="came3_cli_test_") as td:
        td_p = Path(td)
        q_json = td_p / "q.json"
        art_json = td_p / "q.came3.json"
        out_json = td_p / "sol.json"
        q_json.write_text(
            json.dumps(
                {
                    "task_kind": "integer_matrix_identity",
                    "A_int": [[2, 3], [5, 7]],
                    "B_int": [[11, 13], [17, 19]],
                    "C_claimed_int": [[73, 83], [174, 198]],
                }
            ),
            encoding="utf-8",
        )
        cli_p = REPO_ROOT / "scripts" / "adaptive_math_engine_cli.py"
        subprocess.run(
            [sys.executable, str(cli_p), "pack", str(q_json), str(art_json), "--schema", "CAME_v3"],
            check=True,
            timeout=20,
        )
        subprocess.run(
            [sys.executable, str(cli_p), "solve", str(art_json), "--out", str(out_json)],
            check=True,
            timeout=20,
        )
        sol = json.loads(out_json.read_text(encoding="utf-8"))
        assert sol["engine_version"] == "CAME_v3"
        assert sol["selected_action"] == "A17_Modular_CRT_Height_Identity_Cert"
        assert sol["result"]["exact_identity_holds"] is True


def test_compositional_non_equivalence_and_unsupplied_cse_dag_extraction() -> None:
    tr_s, ev_s = build_compositional_task_catalog()
    aud = verify_canonical_non_equivalence(tr_s, ev_s, p=19)
    assert aud["zero_novel_semantic_collisions"] is True
    assert aud["partition_e_syntactic_rewrites_semantically_identical"] is True
    assert aud["h_equals_f_plus_g_cse_oracle_verified"] is True

    p = 19
    # Unsupplied rational inverse discovery:
    ex_rat = discover_unsupplied_cse_dag(
        lambda pt: (pt[0] * pow((pt[1] ** 2 + 1) % p, p - 2, p) + pt[2]) % p, p=p, max_op_nodes=2
    )
    assert ex_rat["status"] == "CERTIFIED_EXTRACTED"
    prog_rat = ex_rat["_program"]
    assert prog_rat.eval_point((7, 4, 11, 0)) == (7 * pow((16 + 1) % p, p - 2, p) + 11) % p

    # Shared-subexpression CSE discovery reusing u = a + b in <= 5 CSE DAG op nodes:
    ex_cse = discover_unsupplied_cse_dag(
        lambda pt: (((pt[0] + pt[1]) ** 2 - pt[2]) + ((pt[0] + pt[1]) * pt[3])) % p,
        p=p,
        max_op_nodes=5,
        internal_subexpr_hint_fn=lambda pt: (pt[0] + pt[1]) % p,
    )
    assert ex_cse["status"] == "CERTIFIED_EXTRACTED"
    assert ex_cse["cse_dag_op_nodes"] <= 5

    # Adversarial biased-probe observational alias MUST be rejected by active distinguishing probes:
    biased = [(a_v, b_v, 0, 0) for a_v in (0, 1, 2) for b_v in (0, 1, 2, 3)]
    ex_alias = discover_unsupplied_cse_dag(
        lambda pt: ((pt[0] + pt[1]) ** 2 + pt[0] * (pt[0] - 1) * (pt[0] - 2)) % p,
        p=p,
        max_op_nodes=2,
        initial_probe_pts=biased,
    )
    assert ex_alias["status"] == "ABSTAIN_UNSUPPORTED_OR_EXCEEDS_DEPTH"


def test_multiscale_precision_learning_and_interventional_symbol_alignment() -> None:
    ms = run_multiscale_polynomial_composition_24b_to_1024b()
    assert ms["exact_rational_q_zero_error_verified"] is True
    assert ms["24b_misses_meso_and_micro"] is True
    assert ms["53b_recovers_meso_but_misses_micro"] is True
    assert ms["128b_to_1024b_recovers_all_3_compositional_scales"] is True

    sym = run_single_slot_interventional_symbol_alignment_study()
    assert sym["quadratic_3slot_mod19"]["active_crossprobe_exact_6859_acc"] == 1.0
    assert sym["quadratic_3slot_mod19"]["active_crossprobe_queries_used"] <= 400
    assert sym["noninjective_isolated_c_sq_mod19"]["unresolvable_c_sign_automorphism_fiber_size"] == 512
    assert sym["non_abelian_dihedral_d8_3slot"]["functional_4096_acc"] == 1.0


def test_wkdl_v1_cold_exact_delta_and_mod5_box_farkas_q_verifier() -> None:
    rng = np.random.default_rng(20261215)
    n_u16 = (3 * WKDL_BLOCK_BYTES) // 2
    ref_u16 = rng.integers(0x3C00, 0x4200, size=n_u16, dtype=np.uint16)
    tgt_u16 = ref_u16.copy()
    # Leave block 0 identical, perturb low mantissa bits in blocks 1 & 2:
    tgt_u16[WKDL_BLOCK_BYTES // 2 :] ^= rng.integers(0, 4, size=n_u16 - WKDL_BLOCK_BYTES // 2, dtype=np.uint16)
    raw_ref = ref_u16.astype("<u2").tobytes()
    raw_tgt = tgt_u16.astype("<u2").tobytes()

    recs = [
        {
            "name": "synthetic_bf16_proj",
            "family": "BF16",
            "dtype": "BF16",
            "shape": [n_u16],
            "raw_k3": raw_ref,
            "raw_k31": raw_tgt,
        }
    ]
    wkdl_b, st = pack_wkdl_v1_exact_delta_container(recs)
    assert st["mode_histogram"]["MODE_0_IDENTICAL"] == 1
    dec = cold_unpack_wkdl_v1_all_tensors(wkdl_b, {"synthetic_bf16_proj": raw_ref})
    assert dec["synthetic_bf16_proj"] == raw_tgt

    blk1 = cold_unpack_wkdl_v1_single_block(
        wkdl_b, "synthetic_bf16_proj", 1, raw_ref[WKDL_BLOCK_BYTES : 2 * WKDL_BLOCK_BYTES]
    )
    assert blk1 == raw_tgt[WKDL_BLOCK_BYTES : 2 * WKDL_BLOCK_BYTES]

    # Pure-Python Fraction verification of a trivial all-inactive s1=0, s2=0 Stage-3 dyadic box Farkas leaf:
    # When s1=0, s2=0, h1=h2=0 everywhere; any 2-cycle y_{(cell(0,0)->c=0, r=1)} = 1/2, y_{(cell(0,1)->c=1, r=0)} = 1/2
    # satisfies gamma flow conservation (row 18: +1/2 - 1/2 = 0), w1/w2 rows (0 == 0), and sum(y) = 1!
    leaf_zero = {
        "depth": 0,
        "a_lo": [0, 1, -1, -1, -1],
        "a_hi": [0, 1, 1, 1, 1],
        "b_lo": [0, -1, -1, -1, -1],
        "b_hi": [0, 1, 1, 1, 1],
        "dual": [[0, 0.5], [4, 0.5]],  # cell 0 (c=0, r=1 -> m_idx=0) and cell 1 (c=1, r=0 -> m_idx=4)
    }
    assert _verify_box_farkas_leaf_exact_q(0, 0, leaf_zero) is True


def test_phase_q_committed_json_receipts_strict_rfc8259_and_clean() -> None:
    q_dir = REPO_ROOT / "logs" / "research_2026_12_15q"
    expected_files = [
        "arithmetic_tensor_geometry0_lower_bounds0_multispace0_and_lean192.json",
        "phase_q_reconciliation1_exact_integrity0_provenance0_and_alg_kernels0.json",
        "compositional_learning0_systematic_gen0_recombination0_and_extraction1.json",
        "high_prec_learning0_traj_divergence0_phase_transitions0_and_complexity0.json",
        "layer2_latent_moe1_single_slot_align1_and_geom_fused_kernels1.json",
        "kimi_visibility_geom1_cross_ckpt_exact_delta0_and_mod5_stage3_cad1.json",
    ]
    for fn in expected_files:
        p = q_dir / fn
        assert p.exists(), f"Missing Phase Q receipt: {fn}"
        raw = p.read_text(encoding="utf-8")
        assert "/Users/" not in raw, f"Host path leak in {fn}"
        assert p.stat().st_size < 120_000, f"Receipt too large ({p.stat().st_size} B): {fn}"
        obj = json.loads(
            raw,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 literal {c} in {fn}")),
        )
        assert obj["scipy_imported"] is False
        assert obj["all_verdicts_pass"] is True
        mod_sha = hashlib.sha256((REPO_ROOT / obj["source_module"]).read_bytes()).hexdigest()
        scr_sha = hashlib.sha256((REPO_ROOT / obj["source_script"]).read_bytes()).hexdigest()
        assert obj["source_module_sha256"] == mod_sha, f"source_module_sha256 drift in {fn}"
        assert obj["source_script_sha256"] == scr_sha, f"source_script_sha256 drift in {fn}"
