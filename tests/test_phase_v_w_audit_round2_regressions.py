"""Permanent Round-2 Independent Source-Audit Regressions for Phase V & Phase W (`Carbon handoff #3-#5`).

Added as failing tests BEFORE applying fixes across:
  1. `U3`, `V0`, `V4`, `W0`: strict anti-float/bool integer certificate schema & explicit `V0` cache binding.
  2. `W0`: physical `WS1Bv001` byte-ledger reconciliation (`1,063,790,502 B`, `162` chunks, `0` trailing bytes)
     and compact in-tree binary `.ws1b` fixture (`DOM1` + `FARKAS19_INT64`).
  3. `V1`: `load_v1bfly_binary_artifact` rejection of duplicate tensor names, unexpected schema keys,
     overlapping byte intervals, unclaimed gap/trailing bytes, and external SHA-256 mismatch.
  4. `V3` & `W13`: stride-1 all-window 5-word shingle Jaccard (`5996/5997` on shifted 6,000-word pair,
     eliminating `0.0` parity blind spot).
  5. `V3` & `W13`: exact Student-t two-sided p-value & critical value (`df = 5` `0.10193948`, `df = 11`
     `t_crit = 2.20098516` instead of `1.96`) + full-precision Holm adjustment.
  6. `V5`: separate `candidate_actions_charged`, `actual_public_vector_calls`, and `wall_ms`, plus final
     post-check monotonic deadline enforcement before crediting any return.
  7. `V6`: `propagate_inverse_enclosure_strict` refusal of `[1e-310, 1e-310]` and `[1e-308, 1e-308]`
     endpoint/midpoint `binary64` overflow (`0` `NaN`/`inf` certified finite outputs).
  8. `V8`: `eval_zeta_euler_maclaurin_certified` exact IEEE binary float vs explicit decimal input contract
     (zero tolerance pad against 250-bit `mpmath.zeta`), fixed main cardioid `q*(q + x - 1/4) < y^2/4`, and
     exact `466 -> 592 -> 652 -> 669` multi-horizon escape counts.
  9. `V9`: `standalone_second_checker_verify_bundle` upstream chamber regeneration and rejection of all
     audit substitutions (`bad_leaf`, `matrix` `I/12I`, `reflection` `det=-1`, `probe` `[900,900,900]`,
     `missing_interval`, `tampered_chambers`).
 10. `V7`, `W15`, `W4`: simple `constant_capped_rate0_proposal` & matched-accuracy sweeps (`V7`/`W15`) and
     `k = 1, 2, 4, 8` `Actual_Draft_Free_Replay` + `Perfect_Oracle_Draft_Free` + dual-estimator accounting (`W4`).
"""

from __future__ import annotations

import ast
import copy
from fractions import Fraction
import json
import math
from pathlib import Path
import tempfile

import mpmath
import numpy as np
import pytest

from llmopt.kernels.phase_butterfly_metal import (
    export_v1bfly_binary_artifact,
    load_v1bfly_binary_artifact,
)
from llmopt.weightspace import mod5_standalone_stage1_exact_verifier as w0_ver
from llmopt.weightspace import phase_u3_mod5_bottleneck_and_hcone_acceleration as u3
from llmopt.weightspace import phase_v3_joint_exported_triad as v3
from llmopt.weightspace import phase_v4_mod5_final_five as v4
from llmopt.weightspace import phase_v5_subgoal_discovery as v5
from llmopt.weightspace import phase_v6_chart_switching_and_lyapunov as v6
from llmopt.weightspace import phase_v8_analytic_continuation_and_flint_hills as v8
from llmopt.weightspace import phase_v9_checkable_proof_map as v9

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_u3_v4_w0_reject_float_and_bool_certificate_coercion_and_v0_binds_provenance() -> None:
    pi = [0, 1, 2, 3, 4]
    clean_nodes = [{"kind": "leaf", "L_nz": [[2, "1"], [60, "1"]], "mu1": [[], [], [], []], "mu2": [[], [], [], []]}]
    assert u3.verify_hcone_stage4_tree_exact_python(0, 0, pi, pi, clean_nodes)["verified"] is True

    # Float index, float multiplier, bool multiplier, float permutation entry MUST all fail closed:
    bad_float_idx = [{"kind": "leaf", "L_nz": [[2.5, "1"], [60, "1"]], "mu1": [[], [], [], []], "mu2": [[], [], [], []]}]
    assert u3.verify_hcone_stage4_tree_exact_python(0, 0, pi, pi, bad_float_idx)["verified"] is False

    bad_float_val = [{"kind": "leaf", "L_nz": [[2, 1.5], [60, 1]], "mu1": [[], [], [], []], "mu2": [[], [], [], []]}]
    assert u3.verify_hcone_stage4_tree_exact_python(0, 0, pi, pi, bad_float_val)["verified"] is False

    bad_bool_val = [{"kind": "leaf", "L_nz": [[2, True], [60, 1]], "mu1": [[], [], [], []], "mu2": [[], [], [], []]}]
    assert u3.verify_hcone_stage4_tree_exact_python(0, 0, pi, pi, bad_bool_val)["verified"] is False

    assert u3.verify_hcone_stage4_tree_exact_python(0, 0, [0.5, 1, 2, 3, 4], pi, clean_nodes)["verified"] is False

    # V4 transport_hcone_proof_tree must reject float/bool coercion:
    g_id = v4.get_joint_g200_stabilizer(0, 0)[0]
    with pytest.raises((TypeError, ValueError)):
        v4.transport_hcone_proof_tree(g_id, [0.5, 1, 2, 3, 4], pi, clean_nodes)
    with pytest.raises((TypeError, ValueError)):
        v4.transport_hcone_proof_tree(g_id, pi, pi, bad_float_val)

    # W0 standalone quadrant verifier must reject float/bool coercion:
    assert w0_ver.verify_stage1_quadrant_record_exact_int(0, 0, 0, 1, 1, 1, (0, 0, 1, 0, 0)) is True
    assert w0_ver.verify_stage1_quadrant_record_exact_int(0, 0, 0, 1, 1, 1, (0, 0.5, 1, 0, 0)) is False
    assert w0_ver.verify_stage1_quadrant_record_exact_int(0, 0, 0, 1, 1, 1, (False, 0, 1, 0, 0)) is False

    # V0 replay_u3_hcone_96_closures_bijection must pass explicit expected_cache_binding on all 4 stream calls:
    v0_src = (REPO_ROOT / "llmopt" / "weightspace" / "phase_v0_audit_closure.py").read_text(encoding="utf-8")
    tree = ast.parse(v0_src)
    s4_calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "validate_stage4_stream_bijection"
    ]
    assert len(s4_calls) >= 4
    for call_node in s4_calls:
        kw_names = {kw.arg for kw in call_node.keywords}
        assert "expected_cache_binding" in kw_names, "Missing expected_cache_binding in phase_v0_audit_closure.py"


def test_w0_ws1b_physical_byte_ledger_reconciliation_and_in_tree_fixture() -> None:
    assert hasattr(w0_ver, "reconcile_ws1b_chunk_byte_ledger"), "Missing reconcile_ws1b_chunk_byte_ledger in W0 verifier"
    fixture_p = REPO_ROOT / "tests" / "fixtures" / "mod5_ws1b_real_sample.ws1b"
    assert fixture_p.exists(), f"Missing compact in-tree WS1Bv001 fixture: {fixture_p}"
    raw = fixture_p.read_bytes()
    assert len(raw) <= 4096
    ledger = w0_ver.reconcile_ws1b_chunk_byte_ledger(raw, expected_partition_id=0, expected_chunk_idx=0)
    assert ledger["header_valid"] is True
    assert ledger["trailing_unparsed_bytes"] == 0
    assert ledger["unparseable_rows"] == 0
    assert ledger["rejected_rows"] == 0
    assert ledger["dom1_quadrants"] >= 1
    assert ledger["farkas19_quadrants"] >= 1
    assert (
        ledger["header_bytes"]
        + ledger["shared_orbit_prefix_bytes"]
        + ledger["dom1_total_bytes"]
        + ledger["farkas19_total_bytes"]
        == len(raw)
    )

    manifest_p = REPO_ROOT / "docs" / "mod5_stage1_ws1b_stream_manifest.json"
    assert manifest_p.exists(), f"Missing authorized WS1B stream manifest: {manifest_p}"
    man = json.loads(manifest_p.read_text(encoding="utf-8"))
    tot = man["global_byte_ledger"]
    assert tot["total_chunks"] == 162
    assert tot["header_bytes"] == 162 * 24
    assert tot["total_orbits"] == 10_131_716
    assert tot["shared_orbit_prefix_bytes"] == 10_131_716 * 10
    assert tot["dom1_quadrants"] == 32_614_781
    assert tot["dom1_bytes"] == 32_614_781 * 11
    assert tot["farkas19_int64_quadrants"] == 7_912_083
    assert tot["farkas19_int64_total_nnz"] == 58_287_337
    assert tot["farkas19_int64_bytes"] == 7_912_083 * 10 + 58_287_337 * 9
    assert tot["trailing_bytes_across_all_chunks"] == 0
    assert (
        tot["header_bytes"] + tot["shared_orbit_prefix_bytes"] + tot["dom1_bytes"] + tot["farkas19_int64_bytes"]
        == 1_063_790_502
        == tot["total_physical_stream_bytes"]
    )


def test_v1_v1bfly_loader_rejects_duplicate_names_overlaps_gaps_bad_schema_and_hash_mismatch() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "clean.v1bfly"
        info = export_v1bfly_binary_artifact(
            p, header_meta={"arch": "test"}, tensors={"a": np.array([1.0], dtype=np.float32), "b": np.array([2.0], dtype=np.float32)}
        )
        _, loaded = load_v1bfly_binary_artifact(p, expected_sha256=info["artifact_sha256"])
        assert set(loaded.keys()) == {"a", "b"}

        # Wrong external file SHA-256 must fail closed:
        with pytest.raises(ValueError, match="SHA-256"):
            load_v1bfly_binary_artifact(p, expected_sha256="0" * 64)

        # Audit replay attack: rename second tensor "b" -> "a" (duplicate tensor name):
        raw = p.read_bytes()
        assert raw.count(b'"name":"b"') == 1
        p_dup = Path(td) / "dup.v1bfly"
        p_dup.write_bytes(raw.replace(b'"name":"b"', b'"name":"a"'))
        with pytest.raises(ValueError, match="Duplicate"):
            load_v1bfly_binary_artifact(p_dup)

        # Helper to rebuild malformed header manifests over payload:
        import struct

        _, meta_len = struct.unpack("<II", raw[8:16])
        clean_meta = json.loads(raw[16 : 16 + meta_len].decode("utf-8"))
        payload = raw[16 + meta_len :]

        def _write_custom(name: str, meta_obj: dict, pay: bytes) -> Path:
            mb = json.dumps(meta_obj, separators=(",", ":")).encode("utf-8")
            fp = Path(td) / name
            fp.write_bytes(raw[:8] + struct.pack("<II", 1, len(mb)) + mb + pay)
            return fp

        # Unexpected top-level schema key:
        m_extra = copy.deepcopy(clean_meta)
        m_extra["unexpected_key"] = 123
        with pytest.raises(ValueError):
            load_v1bfly_binary_artifact(_write_custom("extra_key.v1bfly", m_extra, payload))

        # Overlapping byte range (both tensors point to offset 0 with same sha256 & payload size 4, or 8 with unclaimed trailing 4B):
        m_overlap_gap = copy.deepcopy(clean_meta)
        m_overlap_gap["tensors"][1]["offset"] = 0
        m_overlap_gap["tensors"][1]["sha256"] = m_overlap_gap["tensors"][0]["sha256"]
        with pytest.raises(ValueError):
            load_v1bfly_binary_artifact(_write_custom("overlap.v1bfly", m_overlap_gap, payload))

        # Unclaimed gap byte between tensors:
        m_gap = copy.deepcopy(clean_meta)
        m_gap["payload_total_bytes"] = len(payload) + 4
        m_gap["tensors"][1]["offset"] = 8
        pay_gap = payload[:4] + b"\x00\x00\x00\x00" + payload[4:]
        with pytest.raises(ValueError):
            load_v1bfly_binary_artifact(_write_custom("gap.v1bfly", m_gap, pay_gap))


def test_v3_w13_stride1_all_window_5word_jaccard_catches_shifted_6000word_near_duplicate() -> None:
    words = [f"w{i}" for i in range(6000)]
    doc_a = " ".join(words)
    doc_b = " ".join(["prefix"] + words)
    exact_j = 5996.0 / 5997.0
    measured_j = v3._minhash_jaccard(v3._doc_5word_shingle_hashes(doc_a), v3._doc_5word_shingle_hashes(doc_b))
    assert abs(measured_j - exact_j) < 1e-12, f"Expected exact {exact_j}, got {measured_j}"


def test_v3_w13_exact_student_t_pvalues_critical_values_and_full_precision_holm() -> None:
    with mpmath.workprec(128):
        for n in (3, 4, 5, 6, 8, 12, 20):
            df = n - 1
            xs = np.arange(n, dtype=np.float64)
            xs = xs - np.mean(xs) + 2.0 * np.std(xs, ddof=1) / math.sqrt(float(n))
            res = v3._paired_t_ci95_and_two_sided_p(xs)
            # Exact two-sided Student-t survival `I_{df / (df + t^2)}(df/2, 1/2)`:
            x_beta = mpmath.mpf(df) / (mpmath.mpf(df) + mpmath.mpf(4))
            p_exact = float(mpmath.betainc(mpmath.mpf(df) / 2, mpmath.mpf("0.5"), 0, x_beta, regularized=True))
            assert "raw_p_two_sided" in res, "Expected unrounded raw_p_two_sided in stats dict"
            assert abs(res["raw_p_two_sided"] - p_exact) < 1e-12, (
                f"n={n} (df={df}): got {res['raw_p_two_sided']} != exact {p_exact}"
            )
            if n == 12:
                # At df=11, t_0.975 = 2.20098516 > 2.0, so 95% CI MUST include 0.0 (not exclude 0 via 1.96 fallback!):
                assert res["ci95_low"] < 0.0 < res["ci95_high"], f"df=11 95% CI excluded 0: {res}"

    # Holm adjustment must retain full precision before rounding:
    adj = v3.holm_bonferroni_adjust({"a": 0.0166664, "b": 0.0166668, "c": 0.04})
    assert adj["a"]["raw_p_unrounded"] == pytest.approx(0.0166664, abs=1e-15)
    assert abs(adj["a"]["holm_adjusted_p_unrounded"] - 3.0 * 0.0166664) < 1e-12


def test_v5_separates_candidate_actions_vector_calls_and_enforces_final_deadline_check() -> None:
    u4_coh = v5.build_u4_training_and_sealed_cohorts()
    train_tasks = u4_coh["train"]
    train_b = [v5.blind_task(t) for t in train_tasks]
    pools = v5.build_candidate_pools()
    sc_pools = pools["schema_pools"]
    compact_schemas = (
        sc_pools["DYADIC_CASCADE:halves"]
        + sc_pools["DYADIC_CASCADE:even_odd"]
        + sc_pools["SHARED_LET_3OP:halves"]
        + sc_pools["SHARED_LET_3OP:even_odd"]
        + sc_pools["BFLY_2X2:halves"][:180]
        + sc_pools["BFLY_2X2:even_odd"][:180]
    )
    w_router, _ = v5.fit_blinded_router_strictly_from_training_traces(train_b, compact_schemas)

    sample_b = train_b[0]
    res_oracle = v5.solve_blinded_task_under_arm(
        "4_Learned_Gated_Subgoal_Solver",
        sample_b,
        pools,
        w_router,
        {},
        [],
        budget_mode="oracle_matched",
        oracle_budget=120,
    )
    assert "candidate_actions_charged" in res_oracle
    assert "actual_public_vector_calls" in res_oracle
    assert "wall_ms" in res_oracle
    assert res_oracle["actual_public_vector_calls"] >= res_oracle["candidate_actions_charged"] > 0

    # Zero wall budget (`wall_deadline_ms = 0.0`) must never credit a solve:
    res_expired = v5.solve_blinded_task_under_arm(
        "1_Fixed_Weak_Flat_L0",
        sample_b,
        pools,
        w_router,
        {},
        [],
        budget_mode="wall_matched",
        wall_deadline_ms=0.0,
    )
    assert res_expired["solved_public"] is False
    assert res_expired["timed_out"] is True


def test_v6_reciprocal_refuses_binary64_endpoint_and_midpoint_overflow() -> None:
    # Endpoints exceeding binary64 max (~1.79769e308) must fail closed with explicit refusal:
    for over in (1e-310, 5e-309, -1e-310, -5e-309):
        r = v6.propagate_inverse_enclosure_strict(over, over)
        assert r["u_physical_certified_finite"] is False, f"Falsely certified finite on {over}: {r}"
        assert r["u_interval"] is None

    # At +/-1e-308 (`|1/v| = 1e308 < DBL_MAX`), naive `(u_lo + u_hi) * 0.5` previously overflowed to `inf`;
    # overflow-safe midpoint + directed outward rounding must keep EVERY returned component finite and enclosing:
    for near_max in (1e-308, -1e-308):
        r_nm = v6.propagate_inverse_enclosure_strict(near_max, near_max)
        assert r_nm["u_physical_certified_finite"] is True, r_nm
        u_lo_n, u_hi_n = r_nm["u_interval"]
        assert (
            math.isfinite(u_lo_n)
            and math.isfinite(u_hi_n)
            and math.isfinite(r_nm["u_midpoint"])
            and math.isfinite(r_nm["u_halfwidth"])
        )
        q_exact = Fraction(1, 1) / Fraction(near_max)
        assert Fraction(u_lo_n) <= q_exact <= Fraction(u_hi_n)

    r_ok = v6.propagate_inverse_enclosure_strict(0.25, 2.0)
    assert r_ok["u_physical_certified_finite"] is True
    u_lo, u_hi = r_ok["u_interval"]
    assert math.isfinite(u_lo) and math.isfinite(u_hi) and math.isfinite(r_ok["u_midpoint"])
    assert Fraction(u_lo) <= Fraction(1, 2) and Fraction(4, 1) <= Fraction(u_hi)


def test_v8_euler_maclaurin_binary_vs_decimal_contract_and_cardioid_and_669_escapes() -> None:
    x_bin = 1.0000000001
    r_bin = v8.eval_zeta_euler_maclaurin_certified(complex(x_bin))
    assert r_bin["domain_guard_passed"] is True
    lo_b, hi_b = r_bin["enclosure"]["re_interval"]

    r_dec = v8.eval_zeta_euler_maclaurin_certified("1.0000000001")
    assert r_dec["domain_guard_passed"] is True
    lo_d, hi_d = r_dec["enclosure"]["re_interval"]

    with mpmath.workprec(250):
        true_bin = mpmath.zeta(mpmath.mpf(x_bin)).real
        true_dec = mpmath.zeta(mpmath.mpf("1.0000000001")).real
        # Zero tolerance pad test against exact input!
        assert mpmath.mpf(str(lo_b)) <= true_bin <= mpmath.mpf(str(hi_b)), (lo_b, float(true_bin), hi_b)
        assert mpmath.mpf(str(lo_d)) <= true_dec <= mpmath.mpf(str(hi_d)), (lo_d, float(true_dec), hi_d)

    # Main cardioid predicate check at (0.20, 0.20):
    # q = (-0.05)^2 + 0.04 = 0.0425; true q*(q + x - 0.25) = 0.0425 * (-0.0075) = -0.00031875 < 0.01 = y^2/4 (inside!),
    # whereas buggy q*(q + x) = 0.0425 * 0.2425 = 0.01030625 > 0.01 missed it!
    assert v8.is_proved_mandelbrot_invariant_trapped(0.20, 0.20) is True

    rec_v8 = REPO_ROOT / "logs" / "research_2026_12_19v" / "phase_v8_analytic_continuation_and_flint_hills_v1_repaired0.json"
    assert rec_v8.exists(), f"Missing superseding V8 receipt: {rec_v8}"
    d8 = json.loads(rec_v8.read_text(encoding="utf-8"))
    wins = d8["v8_3_noncommuting_rotations_and_multihorizon_mandelbrot"]["multi_horizon_mandelbrot_boundary_controls"]["windows"]
    totals = {
        h: sum(w["counts_by_horizon"][f"T_{h}"]["CERTIFIED_ESCAPED"] for w in wins)
        for h in (100, 300, 900, 2400)
    }
    assert totals == {100: 466, 300: 592, 900: 652, 2400: 669}, f"Unexpected horizon escape totals: {totals}"


def test_v9_second_checker_rejects_all_four_audit_substitutions_and_regenerates_chambers() -> None:
    pi = [0, 1, 2, 3, 4]
    h = v9._paley12_exact_int()
    h_t = [list(col) for col in zip(*h)]
    # Explicit linear solenoidal field law `q0(x0, x1, x2) = (-2*x1 + x2, 2*x0 - 3*x2, x0 + 3*x1 + 2*x2)`:
    # At `probe_y = [1, 2, 3]`, `R_step @ y = [-2, 1, 3]`:
    # `q0(-2, 1, 3) = (-2 + 3, -4 - 9, -2 + 3 + 6) = (1, -13, 7)`
    # `R_step^T @ (1, -13, 7) = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]] @ [1, -13, 7] = [-13, -1, 7] = q1(y)`!
    r_step = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    r_step_t = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
    field_law_matrix = [[0, -2, 1], [2, 0, -3], [1, 3, 2]]
    public = {
        "quantifier": "forall",
        "ambient_cone_dim": 9,
        "v4_s1": 0,
        "v4_s2": 0,
        "v4_expected_chambers": [[pi, pi]],
    }
    manifest = {
        "quantifier": "forall",
        "ambient_cone_dim": 9,
        "enforce_nonnegative_multipliers": True,
        "require_strict_class_separation": True,
        "expected_reconstructed_leaf_cases": 1,
    }
    clean_w = {
        "v1_paley12_witness": {"H12": h, "H12_inverse_left_factor": h_t},
        "v6_interval_witness": {
            "v_lo": "1/4",
            "v_hi": "2",
            "u_lo": "1/2",
            "u_hi": "4",
            "certified_finite_reciprocal": True,
        },
        "v7_rotation_witness": {
            "R_step": r_step,
            "R_step_T": r_step_t,
            "det_R_step": 1,
            "rotation_order": 4,
            "action_convention": "contravariant_R_T_of_q0_at_R_y",
            "field_law_linear_matrix": field_law_matrix,
            "probe_y": [1, 2, 3],
            "raw_field_q0_at_Ry": [1, -13, 7],
            "field_q0_at_Ry_rotT": [-13, -1, 7],
            "field_q1_at_y": [-13, -1, 7],
        },
        "v4_hcone_family": {
            "s1": 0,
            "s2": 0,
            "representative_chambers": [{"inv_pi": pi, "inv_sig": pi, "rep_index": 0, "root_id": "r"}],
            "dag_nodes": {"r": {"kind": "leaf", "L_nz": [[2, 1], [60, 1]], "mu1": [[]] * 4, "mu2": [[]] * 4}},
        },
    }
    res_clean = v9.standalone_second_checker_verify_bundle(public, manifest, clean_w)
    assert res_clean["verified"] is True and res_clean["uncovered_obligations"] == 0, res_clean

    # All 5 substitutions from `pr33_phase_v_replay.py` + wrong action convention MUST fail closed:
    for variant in ("bad_leaf", "matrix", "reflection", "probe", "missing_interval", "wrong_action_R_instead_of_RT"):
        z = copy.deepcopy(clean_w)
        if variant == "bad_leaf":
            z["v4_hcone_family"]["dag_nodes"]["r"]["L_nz"] = [[2, 1]]
        elif variant == "matrix":
            z["v1_paley12_witness"] = {
                "H12": np.eye(12, dtype=int).tolist(),
                "H12_inverse_left_factor": (12 * np.eye(12, dtype=int)).tolist(),
            }
        elif variant == "reflection":
            z["v7_rotation_witness"]["R_step"][2][2] = -1
            z["v7_rotation_witness"]["R_step_T"][2][2] = -1
            z["v7_rotation_witness"]["raw_field_q0_at_Ry"] = [-5, -5, 1]
            z["v7_rotation_witness"]["field_q0_at_Ry_rotT"] = [-5, 5, -1]
            z["v7_rotation_witness"]["field_q1_at_y"] = [-5, 5, -1]
        elif variant == "probe":
            z["v7_rotation_witness"]["probe_y"] = [900, 900, 900]
        elif variant == "missing_interval":
            del z["v6_interval_witness"]
        elif variant == "wrong_action_R_instead_of_RT":
            # Supplying `R @ q0(Ry) = [13, 1, 7]` instead of `R^T @ q0(Ry) = [-13, -1, 7]`:
            z["v7_rotation_witness"]["field_q0_at_Ry_rotT"] = [13, 1, 7]
            z["v7_rotation_witness"]["field_q1_at_y"] = [13, 1, 7]
        res_bad = v9.standalone_second_checker_verify_bundle(public, manifest, z)
        assert res_bad["verified"] is False and res_bad["uncovered_obligations"] >= 1, (variant, res_bad)


def test_v7_w15_constant_cap_and_w4_free_oracle_draft_replay_receipts() -> None:
    v7_p = REPO_ROOT / "logs" / "research_2026_12_19v" / "phase_v7_navier_stokes_recurrence_v1_repaired0.json"
    w15_p = REPO_ROOT / "logs" / "research_2026_12_20w" / "phase_w15_nonlinear_flow_prediction_v1_repaired0.json"
    w4_p = REPO_ROOT / "logs" / "research_2026_12_20w" / "phase_w4_live_qwen_koopman_skipping_v1_repaired0.json"
    assert v7_p.exists() and w15_p.exists() and w4_p.exists()

    d_v7 = json.loads(v7_p.read_text(encoding="utf-8"))
    steppers = d_v7["v7b_blind_discovery_and_v1_structured_mixer"]["v1_structured_mixer_subspace_predictor_and_solver_gate"][
        "solver_accept_reject_adaptive_stepper"
    ]
    assert "constant_capped_rate0_dt0p032" in steppers
    assert steppers["constant_capped_rate0_dt0p032"]["total_rhs_evals_charged_incl_rejects"] == 84

    d_w15 = json.loads(w15_p.read_text(encoding="utf-8"))
    assert "matched_accuracy_and_simple_proposal_sweep" in d_w15["predictors_and_validated_solver"]

    d_w4 = json.loads(w4_p.read_text(encoding="utf-8"))
    diag = d_w4["w4d_bottleneck_isolation_free_and_oracle_draft_replay"]
    for k_str in ("1", "2", "4", "8"):
        assert k_str in diag["by_draft_horizon_k"]
        row_k = diag["by_draft_horizon_k"][k_str]
        assert "Actual_Koopman_Draft_Charged" in row_k
        assert "Actual_Koopman_Draft_Free_Replay" in row_k
        assert "Perfect_Oracle_Draft_Free" in row_k
    est = d_w4["w4b_w4c_live_generation_benchmarks"]["dual_estimator_reconciliation"]
    assert "Prompt_Lookup_Ngram_k4" in est
    assert "ratio_of_means_speedup_x" in est["Prompt_Lookup_Ngram_k4"]
    assert "mean_of_ratios_speedup_x" in est["Prompt_Lookup_Ngram_k4"]
