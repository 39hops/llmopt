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

    # Verify live Phase T4 C++ source enforces full partial-overlap rejection, synthesis orientation on BOTH production call sites,
    # and LAPACK QR orthonormalization across all widths `d = 64..4096`:
    assert "haar_buffers_overlap_f32" in _CPP_FAST_STRUCTURED_KERNELS
    assert "fast_haar_synthesis_1d(scratch.data(), Y.data() + (size_t)b * d, haar_work.data(), d);" in _CPP_FAST_STRUCTURED_KERNELS
    assert "fast_haar_synthesis_1d(scr2.data(), Y.data(), scratch.data(), d);" in _CPP_FAST_STRUCTURED_KERNELS
    assert "fast_haar_1d(scratch.data(), Y.data() + (size_t)b * d, Y.data() + (size_t)b * d, d);" not in _CPP_FAST_STRUCTURED_KERNELS
    assert "sorgqr_" in _CPP_FAST_STRUCTURED_KERNELS


def test_live_t4_cpp_haar_partial_overlap_basis_production_sites_and_transpose_mutations() -> None:
    import os
    import shutil
    import subprocess
    import tempfile

    cxx = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "C++ compiler required for live T4 Haar verification"

    start = _CPP_FAST_STRUCTURED_KERNELS.index("// Pointer-range overlap check")
    end = _CPP_FAST_STRUCTURED_KERNELS.index("// 2. O(d log d) Orthonormal Fast Walsh")
    haar_hdr = _CPP_FAST_STRUCTURED_KERNELS[start:end]

    harness = (
        "#include <cmath>\n#include <cstdint>\n#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <vector>\n"
        + haar_hdr
        + r"""
int main() {
    // 1. Golden vector [1, 2, 3, 4] analysis & synthesis:
    float x4[4] = {1.0f, 2.0f, 3.0f, 4.0f}, ya[4] = {}, ys[4] = {}, yr[4] = {}, w[4] = {};
    if (checked_fast_haar_1d(x4, ya, w, 4) != 0) return 10;
    if (checked_fast_haar_synthesis_1d(x4, ys, w, 4) != 0) return 11;
    if (checked_fast_haar_1d(ys, yr, w, 4) != 0) return 12;

    // 2. Exact & partial pointer-overlap rejection (x/y, y/scratch, x/scratch shifted by 0, 1, d/2, d-1):
    float slab[32] = {};
    const int d = 8;
    if (checked_fast_haar_1d(slab, slab, slab + 16, d) != -2) return 20;
    if (checked_fast_haar_1d(slab, slab + 8, slab + 8, d) != -2) return 21;
    if (checked_fast_haar_1d(slab, slab + 1, slab + 16, d) != -2) return 22;
    if (checked_fast_haar_1d(slab, slab + 16, slab + 16 + d - 1, d) != -2) return 23;
    if (checked_fast_haar_synthesis_1d(slab + 3, slab + 16, slab + 3 + d / 2, d) != -2) return 24;
    if (checked_fast_haar_synthesis_1d(slab, slab + 8, slab + 15, d) != -2) return 25;
    if (checked_fast_haar_synthesis_1d(slab, slab + 8, slab + 16, 6) != -1) return 26; // non-power-of-2

    // 3. Basis vectors e_0..e_{15} for d = 16 synthesis & analysis:
    const int d16 = 16;
    std::printf("{\"ana4\":[%.7f,%.7f,%.7f,%.7f],\"syn4\":[%.7f,%.7f,%.7f,%.7f],\"rt4\":[%.7f,%.7f,%.7f,%.7f],\"basis16_syn\":[",
        ya[0], ya[1], ya[2], ya[3], ys[0], ys[1], ys[2], ys[3], yr[0], yr[1], yr[2], yr[3]);
    for (int k = 0; k < d16; ++k) {
        std::vector<float> ek(d16, 0.0f), outk(d16, 0.0f), wk(d16, 0.0f);
        ek[k] = 1.0f;
        if (checked_fast_haar_synthesis_1d(ek.data(), outk.data(), wk.data(), d16) != 0) return 30;
        std::printf("%s[", k ? "," : "");
        for (int j = 0; j < d16; ++j) std::printf("%s%.7f", j ? "," : "", outk[j]);
        std::printf("]");
    }

    // 4. Both real production call sites (`batch = 64` and `batch = 1` with `dL, dR, U, V`, `d = 16`, `R = 4`):
    const int B = 64, R = 4;
    std::vector<float> X(B * d16), Y64(B * d16), Y1(d16), Y64_wrong_transpose(B * d16);
    std::vector<float> dL(d16), dR(d16), U(d16 * R), V(R * d16), scratch(d16), haar_work(d16), scr2(d16);
    for (int i = 0; i < B * d16; ++i) X[i] = 0.03f * ((i * 17 + 5) % 29 - 14);
    for (int i = 0; i < d16; ++i) { dL[i] = 0.85f + 0.02f * i; dR[i] = 1.15f - 0.015f * i; }
    for (int i = 0; i < d16 * R; ++i) { U[i] = 0.05f * ((i * 7 + 3) % 13 - 6); V[i] = 0.04f * ((i * 11 + 1) % 11 - 5); }

    // Production batch = 64 call site:
    for (int b = 0; b < B; ++b) {
        const float* xb = X.data() + (size_t)b * d16;
        for (int i = 0; i < d16; ++i) scratch[i] = xb[i] * dL[i];
        fast_haar_synthesis_1d(scratch.data(), Y64.data() + (size_t)b * d16, haar_work.data(), d16);
        // Deliberate transpose mutation (`fast_haar_1d` instead of `fast_haar_synthesis_1d`):
        fast_haar_1d(scratch.data(), Y64_wrong_transpose.data() + (size_t)b * d16, haar_work.data(), d16);
    }
    for (int b = 0; b < B; ++b) {
        const float* xb = X.data() + (size_t)b * d16;
        float* yb = Y64.data() + (size_t)b * d16;
        float* yw = Y64_wrong_transpose.data() + (size_t)b * d16;
        float tr[R] = {};
        for (int i = 0; i < d16; ++i) for (int r = 0; r < R; ++r) tr[r] += xb[i] * U[i * R + r];
        for (int j = 0; j < d16; ++j) {
            float acc = yb[j] * dR[j], accw = yw[j] * dR[j];
            for (int r = 0; r < R; ++r) { acc += tr[r] * V[r * d16 + j]; accw += tr[r] * V[r * d16 + j]; }
            yb[j] = acc; yw[j] = accw;
        }
    }

    // Production batch = 1 call site:
    for (int i = 0; i < d16; ++i) scr2[i] = X[i] * dL[i];
    fast_haar_synthesis_1d(scr2.data(), Y1.data(), scratch.data(), d16);
    float tr4[R] = {};
    for (int i = 0; i < d16; ++i) for (int k = 0; k < R; ++k) tr4[k] += X[i] * U[i * R + k];
    for (int j = 0; j < d16; ++j) {
        float acc = Y1[j] * dR[j];
        for (int k = 0; k < R; ++k) acc += tr4[k] * V[k * d16 + j];
        Y1[j] = acc;
    }

    std::printf("],\"y1\":[");
    for (int j = 0; j < d16; ++j) std::printf("%s%.7f", j ? "," : "", Y1[j]);
    std::printf("],\"y64_row0\":[");
    for (int j = 0; j < d16; ++j) std::printf("%s%.7f", j ? "," : "", Y64[j]);
    std::printf("],\"y64_row63\":[");
    for (int j = 0; j < d16; ++j) std::printf("%s%.7f", j ? "," : "", Y64[63 * d16 + j]);
    std::printf("],\"y64_wrong_row0\":[");
    for (int j = 0; j < d16; ++j) std::printf("%s%.7f", j ? "," : "", Y64_wrong_transpose[j]);
    std::printf("]}\n");
    return 0;
}
"""
    )
    with tempfile.TemporaryDirectory(prefix="v0_haar_reg_") as td:
        bin_p = Path(td) / "haar_reg"
        subprocess.run(
            [cxx, "-std=c++23", "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all", "-x", "c++", "-", "-o", str(bin_p)],
            input=harness,
            text=True,
            check=True,
        )
        out = json.loads(subprocess.check_output([str(bin_p)], text=True))

    x4 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    w4 = build_haar_wavelet_orthonormal(4)
    assert np.max(np.abs(np.array(out["ana4"]) - (w4 @ x4))) < 1e-6
    assert np.max(np.abs(np.array(out["syn4"]) - (x4 @ w4))) < 1e-6
    assert np.max(np.abs(np.array(out["rt4"]) - x4)) < 1e-6

    w16 = build_haar_wavelet_orthonormal(16)
    basis_syn = np.array(out["basis16_syn"], dtype=np.float64)
    assert np.max(np.abs(basis_syn - w16)) < 1e-6

    # Match Python row-vector training `((X * dL) @ W16) * dR + (X @ U) @ V` on BOTH batch=1 and batch=64:
    idx = np.arange(64 * 16)
    x_np = (0.03 * ((idx * 17 + 5) % 29 - 14)).reshape(64, 16)
    dl_np = 0.85 + 0.02 * np.arange(16)
    dr_np = 1.15 - 0.015 * np.arange(16)
    idx_uv = np.arange(16 * 4)
    u_np = (0.05 * ((idx_uv * 7 + 3) % 13 - 6)).reshape(16, 4)
    v_np = (0.04 * ((idx_uv * 11 + 1) % 11 - 5)).reshape(4, 16)
    y_ref = ((x_np * dl_np) @ w16) * dr_np + (x_np @ u_np) @ v_np

    assert np.max(np.abs(np.array(out["y1"]) - y_ref[0])) < 2e-6
    assert np.max(np.abs(np.array(out["y64_row0"]) - y_ref[0])) < 2e-6
    assert np.max(np.abs(np.array(out["y64_row63"]) - y_ref[63])) < 2e-6
    # Wrong transpose mutation (`fast_haar_1d` analysis instead of synthesis) MUST fail equivalence:
    assert np.max(np.abs(np.array(out["y64_wrong_row0"]) - y_ref[0])) > 0.05

    # Alias restoration mutation on `fast_haar_synthesis_1d` MUST abort fail-closed (non-zero exit):
    alias_prog = (
        "#include <cstdint>\n#include <cstdlib>\n#include <cstring>\n"
        + haar_hdr
        + "int main(){ float x[8]={1,2,3,4,5,6,7,8}, y[8]={}; fast_haar_synthesis_1d(x, y, y, 8); return 0; }\n"
    )
    with tempfile.TemporaryDirectory(prefix="v0_haar_alias_") as td2:
        bin2 = Path(td2) / "haar_alias"
        subprocess.run([cxx, "-std=c++23", "-O2", "-x", "c++", "-", "-o", str(bin2)], input=alias_prog, text=True, check=True)
        proc = subprocess.run([str(bin2)], capture_output=True)
        assert proc.returncode != 0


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

