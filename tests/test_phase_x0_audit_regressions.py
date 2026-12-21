"""Permanent pre-fix failing regression tests for Phase X0 audit findings (`X0.1-X0.6`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_x0_1_strict_int_boundaries_and_t3_780_rows() -> None:
    from llmopt.weightspace import mod5_bijection_validator as mbv

    assert hasattr(mbv, "parse_strict_decimal_int_str"), "X0.1 requires parse_strict_decimal_int_str helper"
    for bad_val in (True, False, 1.0, 7.5, None, [1]):
        with pytest.raises(mbv.Mod5ValidationError):
            mbv.require_strict_int(bad_val, "x")
    for bad_str in ("12.0", "1e2", "+5", "42\n", " 42", "42 ", "01", "-0", ""):
        with pytest.raises(mbv.Mod5ValidationError):
            mbv.parse_strict_decimal_int_str(bad_str, "s")
    assert mbv.parse_strict_decimal_int_str("0", "s") == 0
    assert mbv.parse_strict_decimal_int_str("-1100", "s") == -1100
    assert mbv.parse_strict_decimal_int_str("1100", "s") == 1100

    t3 = json.loads(
        (REPO_ROOT / "logs/research_2026_12_18t/phase_t3_flagship_discovery_plateau_and_self_opt_v1_strict_budget0.json").read_text()
    )
    counts: list[int] = []
    n_lists = 0

    def _walk(obj: object) -> None:
        nonlocal n_lists
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in (
                    "per_example_predictions_16",
                    "sealed_fresh_compositional_8_per_example",
                    "sealed_family_shift_6_per_example",
                ):
                    counts.extend(int(z["public_vec_evals"]) for z in v)
                    n_lists += 1
                elif k != "branches":
                    _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(t3["t3_c_plateau_hypothesis_equal_compute_forks"])
    assert n_lists == 78 and len(counts) == 780 and min(counts) >= 0 and max(counts) <= 1100


def test_x0_2_w0_prefix_schema_prose_and_local_manifest_verifier() -> None:
    from llmopt.weightspace import phase_w0_audit_and_stage1_stream_replay as w0

    src = (REPO_ROOT / "llmopt/weightspace/phase_w0_audit_and_stage1_stream_replay.py").read_text()
    assert "original_pairs:u16" not in src, "X0.2: stale wrong prefix prose original_pairs:u16 still present"
    assert "c1:u8, c2:u8" in src
    assert hasattr(w0, "verify_local_162_ws1b_chunks_against_manifest")
    chk = w0.verify_local_162_ws1b_chunks_against_manifest(REPO_ROOT)
    assert chk["manifest_total_chunks"] == 162
    assert chk["manifest_total_bytes"] == 1_063_790_502
    assert chk["status"] in ("VERIFIED_ALL_162_CHUNKS_SHA256", "LOCAL_PRIVATE_STREAM_NOT_PRESENT")


def test_x0_3_w4_exact_prefix_keyed_replay_and_divergence_fields() -> None:
    from llmopt.weightspace import phase_w4_live_qwen_koopman_skipping as w4

    assert hasattr(w4, "classify_prefix_divergence"), "X0.3 requires separate first_div/suffix/eos_diff helper"
    d_info = w4.classify_prefix_divergence([10, 20, 30, 40], [10, 20, 99, 88, 77], [0.5, 0.4, 0.001, 0.9])
    assert d_info["pre_divergence_exact_len"] == 2
    assert d_info["first_divergence_pos"] == 2
    assert d_info["first_divergence_margin"] == pytest.approx(0.001)
    assert d_info["post_divergence_suffix_changes"] == 1
    assert d_info["eos_length_diff"] == 1

    src = (REPO_ROOT / "llmopt/weightspace/phase_w4_live_qwen_koopman_skipping.py").read_text()
    assert "koop_map.get(pos_cur" not in src, "X0.3: position-only replay lookup must be replaced by exact prefix key"
    assert "forced_identical_prefix_microbenchmark" in src


def test_x0_4_w13_strict_resume_validation_and_w8_positive_control_label(tmp_path: Path) -> None:
    from llmopt.weightspace import phase_w13_metal_butterfly_triad_ladder as w13

    assert hasattr(w13, "verify_w13_resume_record_strict"), "X0.4 requires strict resume record verification"
    art = tmp_path / "dummy.v1bfly"
    art.write_bytes(b"clean-artifact-bytes")
    import hashlib

    sha_ok = hashlib.sha256(b"clean-artifact-bytes").hexdigest()
    expected = {
        "artifact_sha256": sha_ok,
        "train_corpus_sha256": "aaa",
        "tokenizer_sha256": "bbb",
        "seed": 101,
        "operator_code_sha256": "ccc",
        "training_config": {"n_steps": 160, "batch_size": 12, "ctx_len": 256, "peak_lr": 2.4e-3},
    }
    rec = dict(expected)
    assert w13.verify_w13_resume_record_strict(rec, art, expected) is True

    # Tampered artifact bytes -> rejected:
    art.write_bytes(b"corrupted-bytes")
    assert w13.verify_w13_resume_record_strict(rec, art, expected) is False
    art.write_bytes(b"clean-artifact-bytes")

    # Mismatched config/tokenizer/seed -> rejected:
    for field, bad_v in (("tokenizer_sha256", "xxx"), ("train_corpus_sha256", "yyy"), ("seed", 202), ("operator_code_sha256", "zzz")):
        bad_r = dict(rec)
        bad_r[field] = bad_v
        assert w13.verify_w13_resume_record_strict(bad_r, art, expected) is False

    w8_src = (REPO_ROOT / "llmopt/weightspace/phase_w7_w8_w9_continuous_reasoning_koopman_and_multifuture.py").read_text()
    assert "SUPPLIED_INVARIANT_POSITIVE_CONTROL" in w8_src


def test_x0_5_w16_exact_274bit_dp_max_and_packed_roundtrip() -> None:
    from llmopt.weightspace import phase_w16_eca_replication_gate_ablations_and_rule136 as w16

    assert hasattr(w16, "compute_exact_max_filtered_rle_bits"), "X0.5 requires exact DP worst-case bit calculator"
    res = w16.compute_exact_max_filtered_rle_bits(1024, 16)
    assert res["max_bits"] == 274
    assert res["distinct_run_lengths"] == 30
    witness_lens = sorted(j for j, _m in res["pairs"])
    assert witness_lens == list(range(18, 44)) + list(range(48, 52))
    assert res["equal_56x17_bits"] == 16

    # Exhaustive check on small n=3..9, h=1:
    for n in range(3, 10):
        dp_v = w16.compute_exact_max_filtered_rle_bits(n, 1)["max_bits"]
        brute = 0
        for i in range(1 << n):
            s = format(i, f"0{n}b")
            if "0" not in s:
                continue
            j0 = s.index("0")
            runs = [len(v) for v in (s[j0:] + s[:j0]).split("0") if len(v) > 1]
            u_runs = set(runs)
            g = lambda x: 2 * x.bit_length() - 1  # noqa: E731
            brute = max(brute, 1 + g(len(u_runs) + 1) + sum(g(x - 1) + g(runs.count(x)) for x in u_runs))
        assert dp_v == brute

    # Real packed bitstream round-trip:
    sample_state = {"unif": 0, "rle": [(18, 1), (25, 3), (40, 2)]}
    blob = w16.pack_filtered_rle_bitstream(sample_state, thresh_h=16)
    assert isinstance(blob, bytes)
    decoded = w16.unpack_filtered_rle_bitstream(blob, thresh_h=16)
    assert decoded == sample_state


def test_x0_6_w16_causal_cache_all_ring_schedules_and_w15_zero_forced_accept() -> None:
    w16_src = (REPO_ROOT / "llmopt/weightspace/phase_w16_eca_replication_gate_ablations_and_rule136.py").read_text()
    assert "9_Causal_Growing_Direct_Cache" in w16_src
    assert "randomized_all_ring_schedules" in w16_src

    w15_src = (REPO_ROOT / "llmopt/weightspace/phase_w15_nonlinear_flow_prediction.py").read_text()
    assert "forced_floor_acceptances" in w15_src
    assert "strict_gate_feasible" in w15_src
