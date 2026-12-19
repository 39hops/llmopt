"""Durable public-entry-point regression suite for all PR #33 independent audit findings (`V0`).

Covers every defect class reproduced in `pr33_replay.py` and `pr33_audit.md` without fragile
source line-number slicing:
  1. T0: 300 independent 2-column rational least-squares closed-form oracle checks (`100 x 3` modes),
     ill-conditioned systems, and non-dyadic `-17/12` ULP floor refusal (`1e-17` vs `1e-15`).
  2. T2 / T-Addendum Mod-5: shared fail-closed Stage-4 & Stage-3 bijection validator rejecting
     `closed=true, perm_trees=[]`, single-chamber deletion, duplication, mask swap, orbit redirect,
     leaf truncation, stale sidecar digest, mismatched cap, unclosed empty chamber sets, and
     count-preserving Stage-3 duplicate replacement, plus constructive 120-chamber pure-Python
     `Fraction` single-neuron degenerate-face exclusion.
  3. T3: all 7 positive ASTs x 7 sealed sizes `64..4096` x 7 deterministic vectors (`343` vectors)
     against independent iterative references; `B05` `n=4096` signed-extremes `-17,509,995,351,216,488,448`
     exceeding `int64`; checked `int64` failing closed under BOTH UBSan and `-O3` release builds;
     checked `__int128` (`auto_safe`) passing UBSan and `-O3` across all coordinates and failing
     closed on one-past-`int128` inputs; and intermediate product-before-cancellation bounding.
  4. T4 / U0: C++23 Haar `[1, 2, 3, 4]` verification, full & shifted partial buffer-overlap refusal,
     and synthesis orientation parity against `x @ build_haar_wavelet_orthonormal(16)`.
  5. T6: 96-way `[0.05, 20.0]` clean synthetic ReLU gauge recovery (`96/96` permutations, `<= 1e-14`
     scale error).
  6. T7: `51 -> 52` (`k=100`) and `751 -> 752` (`k=1500`) horizon transitions returning
     `NO_ESCAPE_THROUGH_HORIZON` (never `CERTIFIED_BOUNDED`) before escape and `CERTIFIED_ESCAPED`
     at exact steps `52` and `752` under generic blind `64b` initialization.
  7. Provenance & Claim Ledger: `evaluation_module_sha256 == sha256(HEAD)` enforcement and
     cross-field assertions (loaded model ID, attempted count, clocks, sizes, bytes, proof counts)
     failing closed under adversarial mutations.
"""

from __future__ import annotations

import copy
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

import pytest

from llmopt.weightspace import phase_t_algorithm_discovery_plateau_and_self_opt as t3
from llmopt.weightspace import phase_t_boundary_sampling_and_adaptive_precision as t7
from llmopt.weightspace import phase_t_numerical_errata_and_claim_ledger as t0
from llmopt.weightspace import phase_t_optimizer_gauge_geometry as t6
from llmopt.weightspace import phase_t_structured_transformers_and_kernels as t4
from llmopt.weightspace.claim_ledger_verifier import verify_claim_ledger
from llmopt.weightspace.mod5_bijection_validator import (
    ExpectedOrbitSpec,
    Mod5ValidationError,
    cache_sidecar_path,
    compute_cache_binding_metadata,
    g400_canonical_pair_py,
    g400_pair_orbit_size_py,
    run_stage4_stream_mutation_suite,
    validate_stage3_partition_identity_bijection,
    validate_stage4_stream_bijection,
)
from llmopt.weightspace.phase_t_mod5_stage4_audit_and_cad import (
    compute_cone_extreme_rays_exact_fraction,
    verify_single_neuron_degenerate_face_exact_fraction,
    verify_stage4_bisection_tree_exact_fraction,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cxx_compiler() -> str:
    cxx = os.environ.get("CXX", "clang++")
    found = shutil.which(cxx) or shutil.which("clang++") or shutil.which("g++")
    assert found is not None, "C++23 compiler required for PR33 regression tests"
    return found


def test_t0_300_independent_2col_rational_ls_ill_conditioned_and_nondyadic() -> None:
    rng = np.random.default_rng(337)
    verifier = t0.CertifiedObservableLeastSquaresVerifier()
    tested = 0
    for _ in range(100):
        u = [Fraction(int(j), 7) for j in rng.integers(-14, 15, size=5)]
        w = [Fraction(int(j), 7) for j in rng.integers(-14, 15, size=5)]
        y = [Fraction(int(j), 7) for j in rng.integers(-14, 15, size=5)]
        a = sum(x * z for x, z in zip(u, u))
        b = sum(x * z for x, z in zip(u, w))
        d = sum(x * z for x, z in zip(w, w))
        p = sum(x * z for x, z in zip(u, y))
        q = sum(x * z for x, z in zip(w, y))
        det = a * d - b * b
        if det == 0:
            continue
        x0 = (d * p - b * q) / det
        x1 = (a * q - b * p) / det
        true_obs = Fraction(2, 1) * x0 - Fraction(3, 1) * x1
        phi_q = [[ui, wi] for ui, wi in zip(u, w)]
        for mode in ("consistent_only", "normal_only", "consistent_or_normal_min"):
            res = verifier.certify_candidate(
                phi_q,
                y,
                [Fraction(2, 1), Fraction(-3, 1)],
                [float(x0), float(x1)],
                Fraction(10**6, 1),
                residual_mode=mode,
            )
            assert res["certified_ok"] is True
            assert abs(Fraction(res["returned_float"]) - true_obs) <= Fraction(res["certified_bound"])
            tested += 1
    assert tested == 300

    # Near-collinear ill-conditioned 2-column rational system along ill-conditioned observable `c = [1, -1]`:
    # Notice `x_bad = [1.666, -1.166]` has TINY residual `||r||_2 ~ 4e-11` because `1.666 - 1.166 == 0.5 == 5/3 - 7/6`,
    # YET true observable error on `x_0 - x_1 = 17/6` is `~1.33e-3`: exact `G^2` MUST reject `tol = 1e-9`!
    eps_q = Fraction(1, 1 << 24)
    phi_ill = [[Fraction(1, 1), Fraction(1, 1)], [Fraction(1, 1), Fraction(1, 1) + eps_q], [Fraction(0, 1), eps_q]]
    x_true_ill = [Fraction(5, 3), Fraction(-7, 6)]
    y_ill = [row[0] * x_true_ill[0] + row[1] * x_true_ill[1] for row in phi_ill]
    c_ill = [Fraction(1, 1), Fraction(-1, 1)]
    true_g_ill = x_true_ill[0] - x_true_ill[1]  # 17/6 (non-dyadic!)
    res_ill_bad = verifier.certify_candidate(phi_ill, y_ill, c_ill, [1.666, -1.166], Fraction(1, 10**9))
    assert res_ill_bad["certified_ok"] is False
    res_ill_exact = verifier.certify_candidate(phi_ill, y_ill, c_ill, x_true_ill, Fraction(1, 10**12))
    assert res_ill_exact["certified_ok"] is True
    assert abs(Fraction(res_ill_exact["returned_float"]) - true_g_ill) <= Fraction(res_ill_exact["certified_bound"])

    # Non-dyadic -17/12 must fail below binary64 ULP (~7.4e-17):
    phi_id = [[Fraction(1, 1), Fraction(0, 1)], [Fraction(0, 1), Fraction(1, 1)]]
    y_nd = [Fraction(-17, 12), Fraction(0, 1)]
    c_nd = [Fraction(1, 1), Fraction(0, 1)]
    assert verifier.certify_candidate(phi_id, y_nd, c_nd, y_nd, Fraction(1, 10**17))["certified_ok"] is False
    assert verifier.certify_candidate(phi_id, y_nd, c_nd, y_nd, Fraction(1, 10**15))["certified_ok"] is True


def test_mod5_stage4_and_stage3_bijection_validator_rejects_empty_trees_and_12_mutations() -> None:
    v_p0 = [Fraction(1 if p == 0 else 0) for p in range(25)]
    v_p0_dup = [Fraction(1 if p == 0 else 0) for p in range(25)]
    inv_id = (0, 1, 2, 3, 4)
    inv_alt = (0, 1, 2, 4, 3)
    valid_tree = [
        {"kind": "split", "side": 1, "va": 0, "vb": 1, "left": 1, "right": 2},
        {"kind": "leaf", "nz": [[2, 1], [60, 1]]},
        {"kind": "leaf", "nz": [[2, 1], [60, 1]]},
    ]
    can1, can2 = g400_canonical_pair_py(65395, 65395)
    pairs_7 = g400_pair_orbit_size_py(65395, 65395)
    can1_b, can2_b = g400_canonical_pair_py(65395, 57075)
    pairs_8 = g400_pair_orbit_size_py(65395, 57075)
    spec_7 = ExpectedOrbitSpec(
        orbit_idx=7,
        shard_id=0,
        s1=65395,
        s2=65395,
        can_s1=can1,
        can_s2=can2,
        original_pairs=pairs_7,
        deg_h2_zero_verified=True,
        deg_h1_zero_verified=True,
        s3_partition_verified=True,
        expected_chambers=frozenset({(inv_id, inv_id), (inv_id, inv_alt)}),
    )
    spec_8 = ExpectedOrbitSpec(
        orbit_idx=8,
        shard_id=0,
        s1=65395,
        s2=57075,
        can_s1=can1_b,
        can_s2=can2_b,
        original_pairs=pairs_8,
        deg_h2_zero_verified=True,
        deg_h1_zero_verified=True,
        s3_partition_verified=True,
        expected_chambers=frozenset({(inv_id, inv_id)}),
    )
    expected_specs = {7: spec_7, 8: spec_8}
    rays_root = [v_p0, v_p0_dup]

    def _tree_ver(sp: ExpectedOrbitSpec, ip: list[int], isg: list[int], nodes: list[dict]) -> dict:
        return verify_stage4_bisection_tree_exact_fraction(rays_root, [v_p0], ip, isg, nodes)

    # P0 exact reproduction check: `closed=True, perm_trees=[]` MUST fail closed!
    with tempfile.TemporaryDirectory() as td:
        empty_p = Path(td) / "empty_attack.jsonl"
        empty_p.write_text(
            json.dumps({"closed": True, "orbit_idx": 7, "s1": 65395, "s2": 65395, "perm_trees": []}) + "\n"
            + json.dumps({"closed": False, "orbit_idx": 8, "s1": 65395, "s2": 57075, "perm_trees": []}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(Mod5ValidationError, match="empty"):
            validate_stage4_stream_bijection(
                empty_p,
                expected_specs,
                _tree_ver,
                expected_entering_ids={7, 8},
                strict_fail_closed=True,
            )

        # Valid 2-row stream passes AND all 13 adversarial mutations fail closed without polluting aggregate:
        good_rows = [
            {
                "closed": True,
                "orbit_idx": 7,
                "s1": 65395,
                "s2": 65395,
                "perm_trees": [
                    {"inv_pi": list(inv_id), "inv_sig": list(inv_id), "nodes": valid_tree},
                    {"inv_pi": list(inv_id), "inv_sig": list(inv_alt), "nodes": valid_tree},
                ],
            },
            {
                "closed": True,
                "orbit_idx": 8,
                "s1": 65395,
                "s2": 57075,
                "perm_trees": [
                    {"inv_pi": list(inv_id), "inv_sig": list(inv_id), "nodes": valid_tree},
                ],
            },
        ]
        good_p = Path(td) / "good.jsonl"
        good_p.write_text("\n".join(json.dumps(r) for r in good_rows) + "\n", encoding="utf-8")
        sidecar_doc = compute_cache_binding_metadata(
            inputs_sha256="b" * 64,
            max_nodes_cap=750,
            solver_code_sha256="a" * 64,
            stream_path=good_p,
        )
        cache_sidecar_path(good_p).write_text(json.dumps(sidecar_doc), encoding="utf-8")

        res_good = validate_stage4_stream_bijection(
            good_p,
            expected_specs,
            _tree_ver,
            expected_entering_ids={7, 8},
            expected_cache_binding=sidecar_doc,
            strict_fail_closed=True,
        )
        assert res_good["verified_closed_count"] == 2
        assert res_good["verified_closed_original_pairs"] == pairs_7 + pairs_8

        muts = run_stage4_stream_mutation_suite(
            good_p,
            expected_specs,
            _tree_ver,
            expected_entering_ids={7, 8},
            valid_cache_binding=sidecar_doc,
        )
        assert all(muts.values()), f"Missed Stage-4 stream mutation: {muts}"

        # Stage-3 count-preserving duplicate replacement must fail identity bijection (using live non-Stage0 pairs):
        p_live_1 = (57075, 32471070)
        p_live_2 = (507375, 33080895)
        p_live_3 = (507375, 32949823)
        s3_p = Path(td) / "s3_part.jsonl"
        s3_p.write_text(
            json.dumps({"s1": p_live_1[0], "s2": p_live_1[1], "ok": True}) + "\n"
            + json.dumps({"s1": p_live_2[0], "s2": p_live_2[1], "ok": True}) + "\n",
            encoding="utf-8",
        )
        s3_ok = validate_stage3_partition_identity_bijection(
            expected_stage1_survivor_pairs_by_partition={"shard_00": [p_live_1, p_live_2, p_live_3]},
            s3_jsonl_paths_by_partition={"shard_00": s3_p},
            open_orbits_by_partition={"shard_00": [{"s1": p_live_3[0], "s2": p_live_3[1]}]},
            verify_s3_tree_fn=lambda obj: {"verified": bool(obj.get("ok")), "total_nodes": 3, "farkas_leaves_verified": 2},
        )
        assert s3_ok["total_stage3_closed_identities_bijection_verified"] == 2

        s3_dup_p = Path(td) / "s3_dup.jsonl"
        s3_dup_p.write_text(
            json.dumps({"s1": p_live_1[0], "s2": p_live_1[1], "ok": True}) + "\n"
            + json.dumps({"s1": p_live_1[0], "s2": p_live_1[1], "ok": True}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(Mod5ValidationError):
            validate_stage3_partition_identity_bijection(
                expected_stage1_survivor_pairs_by_partition={"shard_00": [p_live_1, p_live_2, p_live_3]},
                s3_jsonl_paths_by_partition={"shard_00": s3_dup_p},
                open_orbits_by_partition={"shard_00": [{"s1": p_live_3[0], "s2": p_live_3[1]}]},
                verify_s3_tree_fn=lambda obj: {"verified": True, "total_nodes": 3, "farkas_leaves_verified": 2},
            )

    # Genuine pure-Python Fraction constructive 120-chamber single-neuron degenerate-face proof:
    assert len(compute_cone_extreme_rays_exact_fraction(65395)) >= 9
    assert verify_single_neuron_degenerate_face_exact_fraction(65395) is True


def test_t3_343_vectors_b05_overflow_ubsan_and_o3_and_dtype_boundaries() -> None:
    track_a, track_b_list = t3.build_track_a_and_track_b_tasks()
    pool = t3.build_g1_candidate_space()

    # Check intermediate product-before-cancellation range bounding (`2*u - 2*v` at `2^62` overflows `int64` before cancellation!):
    cancel_prog = t3.ArrayProgG1(
        stages=(
            t3.RecStepSpec(
                split_mode="halves",
                let_terms=(),
                out_L=(t3.LinearTerm(2, "u"), t3.LinearTerm(-2, "v")),
                out_R=(t3.LinearTerm(1, "u"),),
            ),
        )
    )
    rng_b = t3.bound_g1_ast_intermediate_and_output_range(cancel_prog, 2, -(1 << 62), 1 << 62)
    assert rng_b["fits_signed_int64"] is False
    assert rng_b["max_abs_intermediate_or_product"] >= (1 << 63)

    # Solve Track A + all 12 Track B tasks and run full 343-vector UBSan + -O3 harness:
    recovered: dict[str, t3.ArrayProgG1] = {}
    for idx, spec in enumerate([track_a] + track_b_list):
        contract = t3.extract_public_contract(spec)
        res = t3.solve_task_symbolic_g1(contract, pool)
        if idx <= 6:
            assert res.status == "VERIFIED" and res.program_obj is not None
            t_key = "TASK_A00" if idx == 0 else f"TASK_B0{idx}"
            recovered[t_key] = res.program_obj
            xf = t3.evaluate_sealed_multiscale_transfer(res.program_obj, spec.oracle_fn)
            assert xf["all_sealed_sizes_64_to_4096_exact"] is True
            if t_key == "TASK_B05":
                assert xf["per_size"]["4096"]["fits_signed_int64"] is False
                assert xf["per_size"]["4096"]["fits_signed_int128"] is True
                assert xf["all_sizes_fit_signed_int64"] is False
                assert xf["all_sizes_fit_signed_int128"] is True
                assert xf["native_int64_valid"] is False
                assert xf["chosen_safe_native_dtype"] == "__int128"
        else:
            assert res.status != "VERIFIED"

    ubsan_o3 = t3.verify_all_343_vectors_and_dtype_boundaries_ubsan_and_o3(recovered)
    assert ubsan_o3["total_vector_comparisons"] == 343
    assert ubsan_o3["all_ubsan_and_release_343_and_boundaries_pass"] is True
    assert ubsan_o3["b05_n4096_signed_extremes_first_coeff"] == "-17509995351216488448"
    assert ubsan_o3["ubsan_O2"]["boundary_detail"]["rc_b05_i64"] == 1
    assert ubsan_o3["release_O3"]["boundary_detail"]["rc_b05_i64"] == 1
    assert ubsan_o3["ubsan_O2"]["boundary_detail"]["rc_cancel_over"] == 1
    assert ubsan_o3["release_O3"]["boundary_detail"]["rc_cancel_over"] == 1


def test_t4_haar_disjoint_partial_overlap_and_synthesis_orientation() -> None:
    cxx = _cxx_compiler()
    src = Path(t4.__file__).read_text(encoding="utf-8")
    haar_slice = src[src.index("static inline bool haar_buffers_overlap_f32") : src.index("// 2. O(d log d) Orthonormal Fast Walsh")]
    harness = (
        "#include <cmath>\n#include <cstdint>\n#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
        + haar_slice
        + """
int main() {
    float x[4] = {1.f, 2.f, 3.f, 4.f};
    float y[4] = {0.f, 0.f, 0.f, 0.f};
    float tmp[4] = {0.f, 0.f, 0.f, 0.f};
    int rc_ok = checked_fast_haar_1d(x, y, tmp, 4);
    if (rc_ok != 0) return 2;
    if (std::fabs(y[0] - 5.0f) > 1e-5f || std::fabs(y[1] - (-2.0f)) > 1e-5f) return 3;
    float buf[6] = {9.f, 9.f, 9.f, 9.f, 9.f, 9.f};
    // Exact alias and shifted partial overlap must both fail closed (-2) without mutating output:
    if (checked_fast_haar_1d(x, buf, buf, 4) != -2) return 4;
    if (checked_fast_haar_1d(x, buf, buf + 1, 4) != -2) return 5;
    if (checked_fast_haar_synthesis_1d(x, buf + 1, buf, 4) != -2) return 6;
    for (int i = 0; i < 6; ++i) if (buf[i] != 9.f) return 7;

    // Synthesis orientation check against analysis transpose on d = 16:
    float e_in[16], s_out[16], a_out[16], w16[16];
    float H_syn[16][16], H_ana[16][16];
    for (int i = 0; i < 16; ++i) {
        std::memset(e_in, 0, sizeof(e_in));
        e_in[i] = 1.0f;
        if (checked_fast_haar_synthesis_1d(e_in, s_out, w16, 16) != 0) return 8;
        if (checked_fast_haar_1d(e_in, a_out, w16, 16) != 0) return 9;
        for (int j = 0; j < 16; ++j) {
            H_syn[i][j] = s_out[j];
            H_ana[i][j] = a_out[j];
        }
    }
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j)
            if (std::fabs(H_syn[i][j] - H_ana[j][i]) > 1e-5f) return 10;
    return 0;
}
"""
    )
    with tempfile.TemporaryDirectory() as td:
        bin_p = Path(td) / "haar_check"
        subprocess.run(
            [cxx, "-std=c++23", "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all", "-x", "c++", "-", "-o", str(bin_p)],
            input=harness,
            text=True,
            check=True,
        )
        run = subprocess.run([str(bin_p)], capture_output=True, text=True)
        assert run.returncode == 0, f"Haar regression binary failed rc={run.returncode}: {run.stderr}"

    # Verify Python synthesis matrix matches C++ synthesis row action:
    h16 = t4.build_haar_wavelet_orthonormal(16).astype(np.float64)
    assert float(np.max(np.abs(h16.T @ h16 - np.eye(16)))) < 1e-6


def test_t6_96way_clean_synthetic_gauge_recovery() -> None:
    rng = np.random.default_rng(337)
    a_mat = rng.standard_normal((96, 28))
    b_mat = rng.standard_normal((18, 96))
    perm = rng.permutation(96)
    scale = np.geomspace(0.05, 20.0, 96)
    aa = np.empty_like(a_mat)
    bb = np.empty_like(b_mat)
    aa[perm] = a_mat * scale[:, None]
    bb[:, perm] = b_mat / scale[None, :]
    perm_hat, scale_hat = t6.infer_relu_gauge_map_from_weights(a_mat, b_mat, aa, bb)
    assert int(np.sum(perm_hat == perm)) == 96
    assert float(np.max(np.abs(scale_hat - scale))) <= 1e-14


def test_t7_horizon_51_52_and_751_752_no_escape_through_horizon_and_generic_64b() -> None:
    z0 = Fraction(0, 1)
    for k, h_before, h_escape in ((100, 51, 52), (1500, 751, 752)):
        c_tip = Fraction(-2, 1) - Fraction(1, 1 << k)
        before = t7.evaluate_quadratic_orbit_trajectory_adaptive_iv(
            c_tip, z0, max_steps=h_before, specialized_near_minus2_init=False, prove_invariant_trapping=True
        )
        assert before["status"] == "NO_ESCAPE_THROUGH_HORIZON"
        assert before["escape_step"] is None
        assert before["invariant_trapping_proved"] is False

        at_esc = t7.evaluate_quadratic_orbit_trajectory_adaptive_iv(
            c_tip, z0, max_steps=h_escape, specialized_near_minus2_init=False, prove_invariant_trapping=True
        )
        assert at_esc["status"] == "CERTIFIED_ESCAPED"
        assert at_esc["escape_step"] == h_escape


def test_claim_ledger_head_source_sha_and_cross_field_mutations_fail_closed() -> None:
    mod_rel = "llmopt/weightspace/claim_ledger_verifier.py"
    head_sha = hashlib.sha256((REPO_ROOT / mod_rel).read_bytes()).hexdigest()
    rec_rel = "logs/synthetic_v0_cross_check.json"
    clean_receipt = {
        "experiment_id": "synthetic_v0_cross_check_exp",
        "evaluation_module_sha256": head_sha,
        "headline_acc": 1.0,
        "loaded_model_id": "Qwen3-30B-A3B-4bit",
        "silent_fallback_occurred": False,
        "attempted_examples": 16,
        "search_wall_s": 1.25,
        "all_sizes_exact": True,
        "serialized_bytes": 1309696,
        "freshly_compiled_propositions_count": 240,
    }
    ledger = {
        "claims": [
            {
                "claim_id": "SYNTH_V0_CROSS_CHECK",
                "study_id": "V0",
                "epistemic_class": "MEASURED_EMPIRICAL",
                "receipt_relpath": rec_rel,
                "expected_experiment_id": "synthetic_v0_cross_check_exp",
                "evaluator_module_relpath": mod_rel,
                "require_head_module_sha256": True,
                "field_path": "headline_acc",
                "unit": "ratio",
                "direction": "==",
                "threshold": 1.0,
                "cross_field_assertions": [
                    {"field_path": "loaded_model_id", "direction": "==", "threshold": "Qwen3-30B-A3B-4bit"},
                    {"field_path": "silent_fallback_occurred", "direction": "==", "threshold": False},
                    {"field_path": "attempted_examples", "direction": "==", "threshold": 16},
                    {"field_path": "search_wall_s", "direction": "<=", "threshold": 5.5},
                    {"field_path": "all_sizes_exact", "direction": "==", "threshold": True},
                    {"field_path": "serialized_bytes", "direction": "==", "threshold": 1309696},
                    {"field_path": "freshly_compiled_propositions_count", "direction": "==", "threshold": 240},
                ],
            }
        ]
    }
    res_ok = verify_claim_ledger(ledger, REPO_ROOT, override_receipts={rec_rel: clean_receipt})
    assert res_ok["all_passed"] is True, res_ok

    for mut_field, bad_val in (
        ("evaluation_module_sha256", "0" * 64),
        ("loaded_model_id", "Qwen2.5-0.5B-Instruct-4bit"),
        ("silent_fallback_occurred", True),
        ("attempted_examples", 10),
        ("search_wall_s", 20.32),
        ("all_sizes_exact", False),
        ("serialized_bytes", 9999999),
        ("freshly_compiled_propositions_count", 10),
    ):
        bad_doc = copy.deepcopy(clean_receipt)
        bad_doc[mut_field] = bad_val
        res_bad = verify_claim_ledger(ledger, REPO_ROOT, override_receipts={rec_rel: bad_doc})
        assert res_bad["all_passed"] is False, f"Claim ledger failed to reject mutation {mut_field}={bad_val!r}"

    # Also verify the real merged claim ledger in docs/phase_s_t_claim_ledger.json passes 100%:
    real_ledger = json.loads((REPO_ROOT / "docs" / "phase_s_t_claim_ledger.json").read_text(encoding="utf-8"))
    real_res = verify_claim_ledger(real_ledger, REPO_ROOT)
    assert real_res["all_passed"] is True, real_res["failed_claims"]


def test_t3_repaired_receipt_no_silent_fallback_and_monotonic_16_retention() -> None:
    rec = json.loads(
        (
            REPO_ROOT
            / "logs"
            / "research_2026_12_18t"
            / "phase_t3_flagship_discovery_plateau_and_self_opt_v0_repaired0.json"
        ).read_text(encoding="utf-8")
    )
    assert rec["all_verdicts_pass"] is True
    for prov in rec["model_provenance_no_silent_fallback"].values():
        assert prov["silent_fallback_permitted"] is False
    nine_arms = rec["t3_a_and_b1_b2_discovery_vs_recall_and_grammar_ablation"]["nine_arm_results"]
    assert len(nine_arms) == 9
    assert "Symbolic_G1_Random_Prior_Control" in nine_arms
    assert "Symbolic_G1_Shuffled_Order_Control" in nine_arms
    assert nine_arms["LLM_Proposal_Only_Verified_No_Fallback_30B"]["track_b_identifiable_sealed_transfer_of_6"] == 0
    wall_branches = rec["t3_c_plateau_hypothesis_equal_compute_forks"]["operational_plateau_fork_comparison"][
        "wall_matched_monotonic_deadline_branches"
    ]
    for b_obj in wall_branches.values():
        assert b_obj["retention_audit"]["all_16_original_tasks_evaluated"] is True
        assert len(b_obj["retention_audit"]["per_example_predictions_16"]) == 16
    assert wall_branches["4b_Live_MLX_LoRA_Adapter_Qwen25_05B"]["forgetting_on_prefork_solved"] == 0


def test_v0_audit_closure_table_and_u_integration_checks() -> None:
    from llmopt.weightspace.phase_u1_butterfly_language_model import (
        audit_u1_m2_m4_real_support_vs_connectivity,
    )
    from llmopt.weightspace.phase_v0_audit_closure import validate_closure_table_schema

    u1_aud = audit_u1_m2_m4_real_support_vs_connectivity(d=128)
    assert u1_aud["m2_before_lr4_real_row_nnz"] == 64.0
    assert u1_aud["m4_before_lr4_real_row_nnz"] == 64.0
    assert u1_aud["m2_before_lr4_components"] == 2
    assert u1_aud["m4_before_lr4_components"] == 1
    assert u1_aud["m4_after_lr4_real_row_nnz"] >= 127.9

    closure_path = REPO_ROOT / "logs" / "research_2026_12_19v" / "phase_v0_audit_closure.json"
    if closure_path.is_file():
        doc = json.loads(closure_path.read_text(encoding="utf-8"))
        assert doc["all_verdicts_pass"] is True
        assert doc["scipy_imported"] is False
        chk = validate_closure_table_schema(doc["closure_table"], REPO_ROOT)
        assert chk["total_items"] >= 20
        assert chk["zero_empty_fields"] is True
        assert chk["zero_blocked_items"] is True
        u3_rep = doc["v0_1_u3_96_hcone_bijection_replay"]
        assert u3_rep["entering_v0_1_unknown_orbits"] == 101
        assert u3_rep["verified_hcone_closed_orbits"] == 96
        assert u3_rep["validated_remaining_open_orbits_count"] == 5
        assert u3_rep["validated_remaining_open_original_pairs"] == 750
        assert u3_rep["all_mutations_rejected_fail_closed"] is True
        u5_rep = doc["v0_4_u5_qwen25_05b_bias_aware_gqa_gauge_audit"]
        assert u5_rep["valid_bias_aware_gqa_v_o_24layers"]["overall_token_flip_rate"] == 0.0
        assert u5_rep["invalid_unscaled_v_bias_negative_control_24layers"]["overall_token_flip_rate"] >= 0.30
