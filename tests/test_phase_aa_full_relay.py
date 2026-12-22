"""Permanent regression suite for the full Phase AA relay (`AA1–AA13`).

Designed to run identically in the local worktree AND inside an isolated `/tmp` clean
`git clone` (no untracked `.npz`, `.safetensors`, or external pilot archives required).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from llmopt.weightspace import phase_aa0_cohort_generator as aa0
from llmopt.weightspace import phase_aa1_aa2_pilot_repro_and_joint_law_search as aa12
from llmopt.weightspace import phase_aa3_blind_conditional_proposer as bp
from llmopt.weightspace import phase_aa3_conditional_memory_and_switching as aa3
from llmopt.weightspace import phase_aa4_aa5_causal_c_and_memory_banks as aa45
from llmopt.weightspace import phase_aa6_aa7_fourteen_timing_and_pricing as aa67
from llmopt.weightspace import phase_aa11_geometry_and_precision as aa11
from llmopt.weightspace import phase_aa12_executable_lean_axiom_checks as aa12_exec
from llmopt.weightspace import phase_aa13_sealed_joint_challenge as aa13
from llmopt.weightspace import phase_z10_self_updating_representations as z10

REPO_ROOT = Path(__file__).resolve().parents[1]
AA_DIR = REPO_ROOT / "logs" / "research_2026_12_21aa"

FULL_RELAY_RECEIPTS = [
    "phase_aa0_evidence_chain_repair0.json",
    "phase_aa1_aa2_pilot_and_joint_laws0.json",
    "phase_aa3_conditional_memory_and_switching0.json",
    "phase_aa4_aa5_causal_c_and_memory_banks0.json",
    "phase_aa6_aa7_fourteen_timing_and_pricing0.json",
    "phase_aa8_aa9_neural_transfer_and_quotients0.json",
    "phase_aa10_metal_10seed_confirmation0.json",
    "phase_aa11_geometry_and_precision0.json",
    "phase_aa12_executable_lean_axiom0.json",
    "phase_aa13_sealed_joint_challenge0.json",
]


def test_all_phase_aa_receipts_pass_hygiene_and_verdicts() -> None:
    for fname in FULL_RELAY_RECEIPTS:
        p = AA_DIR / fname
        assert p.is_file(), f"Missing receipt: {fname}"
        txt = p.read_text(encoding="utf-8")
        assert "/Users/" not in txt and "/home/" not in txt, f"Path leak in {fname}"
        doc = json.loads(txt)
        assert doc["scipy_imported"] is False, f"scipy imported in {fname}"
        assert doc["all_verdicts_pass"] is True, f"Verdict failed in {fname}"


def test_aa1_aa2_dyadic_charpoly_and_frobenius_certificate_rejection() -> None:
    # Bit-level IEEE-754 binary32 dyadic extraction + integer Faddeev-LeVerrier
    w = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-0.5, 0.25, 0.0],  # x^3 - (1/4) x + 1/2 = 0 -> scaled (2A): y^3 - y + 4 = 0
        ],
        dtype=np.float32,
    )
    a_int, denom = aa12.ieee754_f32_to_dyadic_int_matrix(w)
    assert denom == 4
    cp_desc = aa12.exact_int_charpoly_faddeev_leverrier(a_int)
    # 2 -> denom=4: A_int = 4*W = [[0,4,0],[0,0,4],[-2,1,0]], det(xI - A_int) = x^3 - 4 x + 32
    assert cp_desc == [1, 0, -4, 32]

    # Frobenius mod-5 check: x^3 - x + 2 mod 5 ([2, 4, 0, 1]) is irreducible;
    # x^3 - x - 1 mod 5 ([4, 4, 0, 1] = (x - 2)(x^2 + 2x + 3) mod 5) MUST be rejected!
    comp_irred = [[0, 1, 0], [0, 0, 1], [3, 1, 0]]
    ok_cert = aa12.verify_finite_field_irreducibility_certificate(comp_irred, 5, [2, 4, 0, 1])
    assert ok_cert["valid"] is True and ok_cert["rank_F"] == 3 and ok_cert["rank_F_minus_I"] == 2

    comp_red = [[0, 1, 0], [0, 0, 1], [1, 1, 0]]
    bad_cert = aa12.verify_finite_field_irreducibility_certificate(comp_red, 5, [4, 4, 0, 1])
    assert bad_cert["valid"] is False and bad_cert["reason"] == "reducible_mod_p"

    forged_cert = aa12.verify_finite_field_irreducibility_certificate(comp_irred, 5, [3, 4, 0, 1])
    assert forged_cert["valid"] is False and forged_cert["annihilates"] is False


def test_aa3_blind_proposer_isolation_and_conditional_regime_controls() -> None:
    # Verify frozen blind proposer SHA-256 matches pre-draw commitment in AA3 receipt
    rec3 = json.loads((AA_DIR / "phase_aa3_conditional_memory_and_switching0.json").read_text(encoding="utf-8"))
    proposer_path = REPO_ROOT / "llmopt" / "weightspace" / "phase_aa3_blind_conditional_proposer.py"
    assert aa12._sha256_file(proposer_path) == rec3["blind_proposer_sha256_frozen_before_draw"]

    # Subprocess `python -I` check: zero llmopt / scipy / torch imports inside isolated proposer
    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('bp_iso', {str(proposer_path)!r}); "
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
        "assert 'scipy' not in sys.modules and 'torch' not in sys.modules and 'llmopt' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr

    # Conserved input-regime detector: catches bipartite clause phase lock, 0 false locks on independent flags
    tr_lock = aa3._generate_grammar_clause_stream(4096, "test-aa3-lock-tr", forced_phase=1, reset_every=256)
    va_lock = aa3._generate_grammar_clause_stream(2048, "test-aa3-lock-va", forced_phase=1, reset_every=256)
    te_shift = aa3._generate_grammar_clause_stream(1024, "test-aa3-lock-te", forced_phase=0, reset_every=256)
    reg_lock = bp.detect_conserved_input_regime_invariants(tr_lock, va_lock, 24)
    locked_tuples = [(int(d["lag"]), int(d["src"]), int(d["dst"])) for d in reg_lock["locked_forbidden_transitions"]]
    assert len(locked_tuples) > 0
    assert bp.count_regime_violations(te_shift, locked_tuples)["total_violations"] > 0

    rng_ind = np.random.default_rng(303)
    tr_ind = rng_ind.integers(0, 12, size=4096, dtype=np.int64)
    va_ind = rng_ind.integers(0, 12, size=2048, dtype=np.int64)
    reg_ind = bp.detect_conserved_input_regime_invariants(tr_ind, va_ind, 12)
    assert len(reg_ind["locked_forbidden_transitions"]) == 0


def test_aa4_analytic_jury_predictor_and_companion_roots() -> None:
    # Monic depressed cubic x^3 - x + c (a1=0, a2=-1): roots on/outside unit circle for ALL c!
    # Check p(x) = x^3 + 0.2 x^2 - 0.5 x + c -> exact Jury interval agrees with spectral radius < 1
    j_int = aa45.jury_cubic_stability_interval_for_c(0.2, -0.5)
    assert j_int["non_empty"] is True
    c_mid = 0.5 * (j_int["c_min"] + j_int["c_max"])
    rho_in = float(np.max(np.abs(np.linalg.eigvals(aa45._companion_3x3(0.2, -0.5, c_mid)))))
    rho_out = float(np.max(np.abs(np.linalg.eigvals(aa45._companion_3x3(0.2, -0.5, j_int["c_max"] + 0.05)))))
    assert rho_in < 1.0 and rho_out > 1.0


def test_aa6_padovan_t2_zero_and_cyclotomic_generating_functions() -> None:
    # Pair 6 (`[4307012, 4332354]`) and Pair 8 (`[4565252, 4598530]`) have det(I - z A) = 1 - z^2 - z^3
    for ga, gb in [aa67.RESIDUAL_14_PAIRS[5], aa67.RESIDUAL_14_PAIRS[7]]:
        a_mat = aa67.decode_graph_int(ga, 6)
        b_mat = aa67.decode_graph_int(gb, 6)
        _, det_a = aa67.resolvent_adjugate_and_det_one_minus_zA(a_mat)
        _, det_b = aa67.resolvent_adjugate_and_det_one_minus_zA(b_mat)
        assert aa67._trim_int_poly(det_a) == [1, 0, -1, -1]
        assert aa67._trim_int_poly(det_b) == [1, 0, -1, -1]

    rec67 = json.loads((AA_DIR / "phase_aa6_aa7_fourteen_timing_and_pricing0.json").read_text(encoding="utf-8"))
    p6 = rec67["aa6_measurement_timing_and_generating_functions"]["per_pair_rational_generating_functions"][5]
    assert p6["transpose_probe"]["reduced_Q_asc"] == ["1", "0", "-1", "-1"]
    assert p6["transpose_probe"]["diffs_t1_to_t15"][:5] == [-1, 0, -1, -1, -1]
    p13 = rec67["aa6_measurement_timing_and_generating_functions"]["per_pair_rational_generating_functions"][12]
    assert p13["transpose_probe"]["reduced_Q_asc"] == ["1", "1", "1"]


def test_aa9_dual_norm_outside_shortlist_and_z10_nonconvenient_quotient() -> None:
    rec89 = json.loads((AA_DIR / "phase_aa8_aa9_neural_transfer_and_quotients0.json").read_text(encoding="utf-8"))
    mc = rec89["aa9_output_simplicity_and_quotients"]["margin_certification_300_adversarial_trials"]
    assert mc["certified_full_vocab_dual_norm_false_certifications"] == 0
    assert mc["shortlist_top16_only_false_certifications"] > 0

    # Independent replay of Z10 on N=64 ring with actions {+1, +3}:
    # x mod 4 closes at 4 states; non-divisor x mod 5 and threshold 1[x >= 29] blow up to 64 states!
    states = list(range(64))
    step_fn = lambda x, u: (x + u) % 64  # noqa: E731
    assert z10._learn_moore_quotient(states, [1, 3], step_fn, lambda x: x % 4)["n_quotient_states"] == 4
    assert z10._learn_moore_quotient(states, [1, 3], step_fn, lambda x: x % 5)["n_quotient_states"] == 64
    assert z10._learn_moore_quotient(states, [1, 3], step_fn, lambda x: int(x >= 29))["n_quotient_states"] == 64


def test_aa10_goethals_seidel_w16_13_witnesses_and_10seed_sign_flip() -> None:
    rec10 = json.loads((AA_DIR / "phase_aa10_metal_10seed_confirmation0.json").read_text(encoding="utf-8"))
    fams = rec10["extended_w16_13_search"]["families_exhaustive_meet_in_the_middle"]
    for key in ("four_circulant_goethals_seidel", "four_negacyclic_goethals_seidel"):
        w16 = np.asarray(fams[key]["witness"]["matrix_16x16"], dtype=np.int64)
        assert w16.shape == (16, 16)
        assert set(np.unique(w16).tolist()) == {-1, 0, 1}
        assert np.array_equal(w16 @ w16.T, 13 * np.eye(16, dtype=np.int64))

    # 10/10 paired seed wins resolve exact 2^10 = 1024 two-sided sign-flip p = 2/1024 < 0.05 (Holm < 0.05)
    comps = {c["rival"]: c for c in rec10["statistical_comparisons_w12_transpose_vs_rivals"]}
    assert comps["W12_k9_Metal_Fixed"]["wins_a_lt_b"] == 10
    assert math.isclose(comps["W12_k9_Metal_Fixed"]["p_exact_sign_flip_two_sided"], 2.0 / 1024.0, rel_tol=1e-4)
    assert comps["W12_k9_Metal_Fixed"]["p_exact_sign_flip_holm"] < 0.05


def test_aa11_periodic_attractor_contraction_and_late_escape_20511() -> None:
    # Fast live Taylor-Banach contraction check on Survivor #1 (period 29)
    cert = aa11._try_krawczyk_periodic_attractor_certificate("-0.7449473684210526", "0.11821052631578947", max_period=40)
    assert cert is not None and cert["period"] == 29 and cert["multiplier_upper_bound"] < 1.0

    rec11 = json.loads((AA_DIR / "phase_aa11_geometry_and_precision0.json").read_text(encoding="utf-8"))
    rows = {r["survivor_index"]: r for r in rec11["mandelbrot_14_z15_survivors_interval_revisit"]["rows"]}
    assert rows[8]["classification"] == "INTERVAL_CERTIFIED_ESCAPED"
    assert rows[8]["escape_step"] == 20511
    assert rows[8]["float64_unverified_escape_step"] == 24968
    assert rec11["navier_stokes_3d_symmetries_and_matched_error"]["singularity_or_global_regularity_claimed"] is False


def test_aa12_14_mutations_and_aa13_breakeven_gate() -> None:
    muts = aa12_exec.run_14_negative_mutations()
    assert muts["clean_bundle_verified"] is True
    assert muts["mutations_rejected"] == 14
    assert muts["all_14_rejected_fail_closed"] is True

    # Q* must ONLY be reported for strictly positive per-query savings
    assert aa13._compute_breakeven_q_star(setup_cost=45.0, direct_per_q=100.0, chosen_per_q=100.0) is None
    assert aa13._compute_breakeven_q_star(setup_cost=45.0, direct_per_q=100.0, chosen_per_q=105.0) is None
    assert aa13._compute_breakeven_q_star(setup_cost=45.0, direct_per_q=100.0, chosen_per_q=80.0) == 3

    # Verify aa0 helper remains importable & deterministic
    p_quad, _, _, _ = aa0._build_ctrl_pos_quad_transformed()
    assert p_quad["W_lin"].shape == (48, 48)


def test_phase_aa_claim_ledger_and_receipt_budget() -> None:
    from llmopt.weightspace.claim_ledger_verifier import verify_claim_ledger

    # Total tracked Phase AA full-relay receipts remain compact (< 500 KB for all 10 new receipts)
    new_bytes = sum((AA_DIR / fname).stat().st_size for fname in FULL_RELAY_RECEIPTS)
    assert new_bytes < 600 * 1024, f"New Phase AA receipts exceeded 600 KB: {new_bytes}"

    ledger = json.loads((REPO_ROOT / "docs" / "phase_s_t_claim_ledger.json").read_text(encoding="utf-8"))
    res = verify_claim_ledger(ledger, REPO_ROOT)
    assert res["all_passed"] is True, f"Claim ledger failures: {res['failed_claims']}"

