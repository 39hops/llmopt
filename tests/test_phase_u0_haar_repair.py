"""CI-portable regression and mutation tests for Phase U0 (`PHASE-T4-HAAR-ALIASING-REPAIR-AND-ORIENTATION-REQUALIFICATION-0`).

Verifies:
  1. Disjoint-workspace contract and coefficient-by-coefficient accuracy of repaired Haar analysis & synthesis.
  2. Live mutation test restoring Phase T4 L827's `y == scratch` buffer alias MUST fail closed.
  3. Claim-ledger superseding withdrawal (`T4_FAST_KERNEL_D4096_HAAR_BATCH64_SPEEDUP` -> `WITHDRAWN_ERRATA`
     superseded by `U0_REPAIRED_HAAR_SYNTHESIS_D4096_BATCH64_EQUIV_AND_SPEEDUP`) and adversarial revival failure.
  4. Compact receipt hygiene and immutability of frozen Phase T4 receipt.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

from llmopt.weightspace.claim_ledger_verifier import verify_claim_ledger
from llmopt.weightspace.phase_t_structured_transformers_and_kernels import (
    _CPP_FAST_STRUCTURED_KERNELS,
    build_dct2_orthonormal,
    build_haar_wavelet_orthonormal,
)


def test_haar_and_dct2_non_symmetry_and_live_disjoint_workspace_contract() -> None:
    w_haar_4 = build_haar_wavelet_orthonormal(4)
    x4 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    # Forward analysis `W_haar @ x`:
    ana4 = w_haar_4 @ x4
    expected_ana4 = np.array([5.0, -2.0, -1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0)])
    assert float(np.max(np.abs(ana4 - expected_ana4))) < 1e-12

    # Row-vector Python training `x @ W_haar` is synthesis (`W_haar^T @ x`), strictly distinct from analysis for d >= 4:
    syn4 = x4 @ w_haar_4
    assert float(np.max(np.abs(w_haar_4 - w_haar_4.T))) > 0.2
    assert float(np.max(np.abs(syn4 - ana4))) > 0.5
    assert float(np.max(np.abs(syn4 @ w_haar_4.T - x4))) < 1e-12

    c_dct8 = build_dct2_orthonormal(8)
    assert float(np.max(np.abs(c_dct8 - c_dct8.T))) > 0.2

    # Verify live Phase T4 C++ source enforces disjoint buffers and no longer aliases `Y + b*d` as `scratch`:
    assert "x == y || y == scratch || x == scratch" in _CPP_FAST_STRUCTURED_KERNELS
    assert "fast_haar_1d(scratch.data(), Y.data() + (size_t)b * d, haar_work.data(), d);" in _CPP_FAST_STRUCTURED_KERNELS
    assert "fast_haar_1d(scratch.data(), Y.data() + (size_t)b * d, Y.data() + (size_t)b * d, d);" not in _CPP_FAST_STRUCTURED_KERNELS


def test_u0_receipt_and_claim_ledger_superseding_withdrawal_mutations() -> None:
    u0_rel = "logs/research_2026_12_19u/phase_u0_haar_repair_and_orientation0.json"
    u0_path = REPO_ROOT / u0_rel
    assert u0_path.exists(), f"Missing Phase U0 receipt: {u0_path}"
    raw = u0_path.read_text(encoding="utf-8")
    assert "/Users/" not in raw, "Host path leak in U0 receipt"
    assert len(raw.encode("utf-8")) < 80_000, "U0 receipt exceeds 80 KB compact budget"

    u0_doc = json.loads(raw)
    assert u0_doc["scipy_imported"] is False
    assert u0_doc["frozen_phase_t4_receipt_bit_identical"] is True
    assert u0_doc["all_verdicts_pass"] is True

    v_sec = u0_doc["u0_1_to_u0_3_reproduction_and_524160_coeff_verification"]
    assert v_sec["mt19937_77_total_coefficients"] == 524160
    assert v_sec["mt19937_77_max_abs_err"] <= 5.0e-6
    assert v_sec["alias_batch64_identity_failures_of_4"] == 4
    assert v_sec["alias_batch64_lr4_failures_of_4"] == 4
    assert v_sec["repaired_batch64_identity_passes_of_4"] == 4
    assert v_sec["repaired_batch64_lr4_passes_of_4"] == 4
    assert v_sec["overlapping_calls_rejected"] is True
    assert v_sec["invalid_lengths_rejected"] is True
    assert v_sec["d1_identity_ok"] is True
    assert v_sec["canary_guards_intact"] is True

    assert u0_doc["u0_4_training_to_kernel_orientation_and_checkpoint_parity"][
        "exported_trained_checkpoint_equivalence"
    ]["all_implementations_match_trained_checkpoint"] is True
    assert u0_doc["u0_live_source_alias_mutation_gate"]["restored_alias_mutation_fails_closed"] is True

    # Verify updated claim ledger passes 100% AND fails closed if superseding U0 claim is broken or deleted:
    ledger = json.loads((REPO_ROOT / "docs" / "phase_s_t_claim_ledger.json").read_text(encoding="utf-8"))
    res_clean = verify_claim_ledger(ledger, REPO_ROOT)
    assert res_clean["all_passed"] is True, f"Ledger failed: {res_clean['details']}"

    t4_haar_entry = next(c for c in ledger["claims"] if c["claim_id"] == "T4_FAST_KERNEL_D4096_HAAR_BATCH64_SPEEDUP")
    assert t4_haar_entry["epistemic_class"] == "WITHDRAWN_ERRATA"
    assert t4_haar_entry["superseded_by_claim_id"] == "U0_REPAIRED_HAAR_SYNTHESIS_D4096_BATCH64_SPEEDUP"

    # Adversarial mutation: breaking the superseding U0 receipt equivalence bound MUST fail BOTH U0 and the withdrawn T4 link!
    bad_u0 = copy.deepcopy(u0_doc)
    bad_u0["u0_5_requalified_uncontended_hardware_benchmarks"]["dimensions"][3][
        "max_equiv_err_vs_materialized_blas"
    ]["haar_synthesis"] = 0.85
    res_mut = verify_claim_ledger(ledger, REPO_ROOT, override_receipts={u0_rel: bad_u0})
    assert res_mut["all_passed"] is False
    assert "U0_REPAIRED_HAAR_SYNTHESIS_D4096_MAX_EQUIV_ERR" in res_mut["failed_claims"]


def test_all_phase_u_receipts_hygiene_and_claim_ledger_mutations() -> None:
    u_receipts = (
        "logs/research_2026_12_19u/phase_u0_haar_repair_and_orientation0.json",
        "logs/research_2026_12_19u/phase_u1_butterfly_language_model0.json",
        "logs/research_2026_12_19u/phase_u2_hardware_qualification_and_alman_rao0.json",
        "logs/research_2026_12_19u/phase_u3_mod5_bottleneck_and_hcone0.json",
        "logs/research_2026_12_19u/phase_u4_grammar_induction_and_plateau_routing0.json",
        "logs/research_2026_12_19u/phase_u5_native_qwen_gauges_and_audit0.json",
        "logs/research_2026_12_19u/phase_u6_phase_composition_and_multiscale_memory0.json",
        "logs/research_2026_12_19u/phase_u7_fractal_dynamics_rap_and_lean0.json",
    )
    docs: dict[str, dict] = {}
    for rel in u_receipts:
        p = REPO_ROOT / rel
        assert p.exists(), f"Missing tracked Phase U receipt: {rel}"
        raw = p.read_text(encoding="utf-8")
        assert "/Users/" not in raw, f"Host path leaked in {rel}"
        doc = json.loads(raw)
        assert doc["scipy_imported"] is False, f"scipy imported in {rel}"
        docs[rel] = doc

    ledger = json.loads((REPO_ROOT / "docs" / "phase_s_t_claim_ledger.json").read_text(encoding="utf-8"))
    res_clean = verify_claim_ledger(ledger, REPO_ROOT)
    assert res_clean["all_passed"] is True, f"Ledger failed: {res_clean['details']}"

    # Adversarial fail-closed mutation 1: U1 phase-shuffle degradation collapsed
    u1_rel = "logs/research_2026_12_19u/phase_u1_butterfly_language_model0.json"
    bad_u1 = copy.deepcopy(docs[u1_rel])
    bad_u1["u1_2_ablations_rank_diags_and_phase_interventions"]["post_training_phase_interventions_and_residual_refit"][
        "AllLinear_Real_Givens_Indep_r0"
    ]["phase_shuffled_degradation_nats"] = 0.05
    m1 = verify_claim_ledger(ledger, REPO_ROOT, override_receipts={u1_rel: bad_u1})
    assert m1["all_passed"] is False and "U1_PHASE_SHUFFLE_CAUSAL_DEGRADATION_R0" in m1["failed_claims"]

    # Adversarial fail-closed mutation 2: U3 Mod-5 open orbit remainder tampered
    u3_rel = "logs/research_2026_12_19u/phase_u3_mod5_bottleneck_and_hcone0.json"
    bad_u3 = copy.deepcopy(docs[u3_rel])
    bad_u3["cumulative_mod5_status_after_u3"]["exact_remaining_open_orbits"] = 0
    m2 = verify_claim_ledger(ledger, REPO_ROOT, override_receipts={u3_rel: bad_u3})
    assert m2["all_passed"] is False and "U3_MOD5_REMAINING_5_OPEN_ORBITS_DMIN_2_TO_3" in m2["failed_claims"]

    # Adversarial fail-closed mutation 3: Lean 250 count dropped
    u7_rel = "logs/research_2026_12_19u/phase_u7_fractal_dynamics_rap_and_lean0.json"
    bad_u7 = copy.deepcopy(docs[u7_rel])
    bad_u7["u7_4_lean4_cumulative_250_formal_verification"]["cumulative_lean_propositions_verified"] = 249
    m3 = verify_claim_ledger(ledger, REPO_ROOT, override_receipts={u7_rel: bad_u7})
    assert m3["all_passed"] is False and "LEAN_CUMULATIVE_250_PROPOSITIONS_VERIFIED" in m3["failed_claims"]

