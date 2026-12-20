"""Unit & integration tests for Phase W0 (`W0a` Audit Evidence Package + `W0b` Standalone Pure-Python Stage-1 Verifier)."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import struct

from llmopt.weightspace.mod5_standalone_stage1_exact_verifier import (
    WS1B_HEADER_STRUCT,
    WS1B_MAGIC,
    parse_and_verify_ws1b_chunk_bytes,
    reconstruct_mod5_admissible_masks_standalone,
    run_restart_boundary_mutation_suite_standalone,
    verify_stage1_quadrant_record_exact_int,
)
from llmopt.weightspace.phase_w0_audit_and_stage1_stream_replay import (
    resolve_v8_flint_hills_s2000_outward_presentation,
    run_defect_restored_scratch_failure_test,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_w0a_v8_s2000_outward_decimal_integer_and_hexfloat_roundtrip() -> None:
    res = resolve_v8_flint_hills_s2000_outward_presentation()
    assert res["v8_token_read_as_ieee_binary64_encloses"] is True
    assert res["v8_token_read_as_exact_decimal_encloses"] is False
    assert res["outward_decimal_15dp"] == ["30.307963126683560", "30.307963126683561"]
    assert all(res["destination_parser_roundtrips"].values())
    assert res["infinite_series_convergence_claimed"] is False

    lo_d = Decimal(res["outward_decimal_15dp"][0])
    hi_d = Decimal(res["outward_decimal_15dp"][1])
    q_pow = int(res["scaled_int_enclosure"]["scale_power10"])
    lo_f = Fraction(int(res["scaled_int_enclosure"]["lo_scaled_int"]), 10**q_pow)
    hi_f = Fraction(int(res["scaled_int_enclosure"]["hi_scaled_int"]), 10**q_pow)
    assert Fraction(lo_d) <= lo_f <= hi_f <= Fraction(hi_d)


def test_w0a_defect_restored_scratch_fails_while_repaired_passes() -> None:
    res = run_defect_restored_scratch_failure_test(REPO_ROOT)
    assert res["defect_restored_scratch_fails_regression_as_required"] is True
    assert res["repaired_validator_passes_regression"] is True


def test_w0b_standalone_mask_reconstructor_and_ws1b_restart_mutations(tmp_path: Path) -> None:
    spec = reconstruct_mod5_admissible_masks_standalone()
    assert len(spec.all_masks_sorted) == 329462
    assert len(spec.reps) == 1742
    assert spec.constructive_witnesses_verified == 329462
    assert spec.rank9_reps_verified == 1742
    assert spec.g200_class_equivariant is True

    # Construct two genuine minimal `dom1` WS1B records on inactive zero-pair `(s1=0, s2=0)`?
    # Note `(0, 0)` has `sp=False, sq=False` -> `dom1` with `mu1=0, mu2=0` satisfies 9D zero sum identically!
    # Also test a nontrivial active mask `dom1` and negative corruptions:
    q9_1 = struct.pack("<BBBII", 0, 9, 1, 0, 0)  # cell 9 (a=1,b=4 -> cls 0), cell 1 (a=0,b=1 -> cls 1)
    rec_a = struct.pack("<IIBB", 0, 1, 0, 1) + q9_1 * 4
    rec_b = struct.pack("<IIBB", 0, 4, 0, 1) + q9_1 * 4

    assert verify_stage1_quadrant_record_exact_int(0, 1, 0, 1, 1, 1, (0, 9, 1, 0, 0)) is True
    # Corrupt `p=0` (active in s2=1) with `mu2=0` MUST fail:
    assert verify_stage1_quadrant_record_exact_int(0, 1, 0, 1, 1, 1, (0, 0, 1, 0, 0)) is False

    c0_bytes = WS1B_HEADER_STRUCT.pack(WS1B_MAGIC, 99, 0, 2, 1) + rec_a
    c1_bytes = WS1B_HEADER_STRUCT.pack(WS1B_MAGIC, 99, 1, 2, 1) + rec_b
    parsed0 = parse_and_verify_ws1b_chunk_bytes(c0_bytes, 99, 0)
    assert parsed0["header_valid"] is True and len(parsed0["accepted_keys"]) == 1

    exp_w = {(0 << 32) | 1: 10, (0 << 32) | 4: 20, (1 << 32) | 2: 5}
    s3_set = {(1 << 32) | 2}
    muts = run_restart_boundary_mutation_suite_standalone(
        c0_bytes, c1_bytes, 99, exp_w, s3_set, set(), tmp_path
    )
    assert all(muts.values()), f"Restart-boundary mutation missed: {muts}"

    # Verify JSON receipt schema if W0 receipt already exists:
    w0_receipt = REPO_ROOT / "logs" / "research_2026_12_20w" / "phase_w0_audit_and_stage1_replay0.json"
    if w0_receipt.exists():
        doc = json.loads(w0_receipt.read_text(encoding="utf-8"))
        assert doc["all_verdicts_pass"] is True
        assert doc["scipy_imported"] is False
        s1_sum = doc["w0b_mod5_stage1_full_stream_replay"]["stage1_stream_replay_summary"]
        assert s1_sum["verified_stage1_orbits"] == 10131716
        assert s1_sum["verified_stage3_orbits"] == 16379
        assert s1_sum["verified_stage4_orbits"] == 358
        assert s1_sum["total_verified_live_orbits"] == 10148453
        assert s1_sum["missing_rows"] == 0
        assert s1_sum["rejected_rows"] == 0
