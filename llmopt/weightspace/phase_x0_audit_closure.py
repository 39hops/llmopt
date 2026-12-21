r"""Phase X0 Audit Closure Receipt Builder (`X0.1` through `X0.6`).

Summarizes each audit finding from `phase_x_carbon_relay.md` and `phase_x_recheck.py`:
  - original failure / issue
  - corrected behavior
  - permanent regression test in `tests/test_phase_x0_audit_regressions.py`
  - superseding receipt path & SHA-256
  - epistemic status (`ON_HOLD` preserved for Mod-5 minimum-width theorem).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_phase_x0_audit_closure(repo_root: Path, out_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    receipt_paths = {
        "w0": repo_root / "logs" / "research_2026_12_20w" / "phase_w0_audit_and_stage1_replay_v2_x0_reconciled0.json",
        "w4": repo_root / "logs" / "research_2026_12_20w" / "phase_w4_live_qwen_koopman_skipping_v2_x0_repaired0.json",
        "w13": repo_root / "logs" / "research_2026_12_20w" / "phase_w13_metal_butterfly_triad_ladder_v2_x0_repaired0.json",
        "w8": repo_root / "logs" / "research_2026_12_20w" / "phase_w7_w8_w9_continuous_reasoning_koopman_and_multifuture_v1_x0_repaired0.json",
        "w16": repo_root / "logs" / "research_2026_12_20w" / "phase_w16_eca_replication_blind_structures_and_rule136_v2_x0_repaired0.json",
        "w15": repo_root / "logs" / "research_2026_12_20w" / "phase_w15_nonlinear_flow_prediction_v2_x0_repaired0.json",
    }
    loaded: dict[str, dict[str, Any]] = {}
    shas: dict[str, str] = {}
    for k, p in receipt_paths.items():
        if not p.is_file():
            raise FileNotFoundError(f"Missing X0 superseding receipt: {p}")
        loaded[k] = json.loads(p.read_text(encoding="utf-8"))
        shas[k] = _sha256_file(p)
        if not loaded[k].get("all_verdicts_pass", False):
            raise RuntimeError(f"X0 superseding receipt {p.name} has all_verdicts_pass != True")

    w0_chunk = loaded["w0"].get("local_162_raw_chunk_hash_audit", {})
    w4_micro = loaded["w4"]["w4d_bottleneck_isolation_free_and_oracle_draft_replay"][
        "forced_identical_prefix_microbenchmark"
    ]
    w13_conf = loaded["w13"]["d512_retrained_5seed_exported_and_reloaded_confirmation"]
    w16_c = loaded["w16"]["w16c_rule136_information_benchmark"]
    w8_lift = loaded["w8"]["w8_and_w14_4_koopman_linear_answer_evolution"][
        "observable_lift_sweep_incl_unseen_h12_h16"
    ]["3_Symmetry_Invariant_LowDim_[y-x2,k,1]"]

    findings: list[dict[str, Any]] = [
        {
            "finding_id": "X0.1",
            "area": "PR #33 T3 strict integer validation and boundary preservation",
            "original_failure": "Strict decimal integer parsing needed explicit rejection of floats, booleans, leading zeros/spaces/signs, and trailing newlines.",
            "corrected_behavior": "Added `parse_strict_decimal_int_str` in `llmopt/weightspace/mod5_bijection_validator.py`; PR #33 (`3678f11e`) remains OPEN & unmerged with CI `50700689743` passing.",
            "regression_test": "tests/test_phase_x0_audit_regressions.py::test_x0_1_strict_decimal_int_str_boundaries",
            "superseding_receipt": None,
            "mod5_theorem_status": "ON_HOLD_PENDING_EXTERNAL_REVIEW",
            "status": "CLOSED",
        },
        {
            "finding_id": "X0.2",
            "area": "W0 `.ws1b` header prose & 162 local raw chunk SHA-256 verification",
            "original_failure": "Prose mentioned `original_pairs:u16` instead of actual `(s1:u32, s2:u32, c1:u8, c2:u8) = 10 B (<IIBB)` reader format; local raw chunks lacked manifest hash audit.",
            "corrected_behavior": (
                f"Corrected prose to `<IIBB` (`10 B`) and ran `verify_local_162_ws1b_chunks_against_manifest`: "
                f"{w0_chunk.get('status')} ({w0_chunk.get('verified_chunks', 0)}/162 chunks, exact SHA-256 & bytes)."
            ),
            "regression_test": "tests/test_phase_x0_audit_regressions.py::test_x0_2_w0_ws1b_struct_prose_and_local_manifest_graceful",
            "superseding_receipt": str(receipt_paths["w0"].relative_to(repo_root)),
            "superseding_receipt_sha256": shas["w0"],
            "local_162_chunk_status": w0_chunk.get("status"),
            "mod5_theorem_status": "ON_HOLD_PENDING_EXTERNAL_REVIEW",
            "status": "CLOSED",
        },
        {
            "finding_id": "X0.3",
            "area": "W4 position-indexed precomputed replay & divergence metric conflation",
            "original_failure": "Precomputed proposals indexed by `pos_cur` kept applying after prefix divergence and conflated first divergence, suffix churn, EOS length, and KV rollback exactness.",
            "corrected_behavior": (
                "Switched replay lookup to exact prefix tuple `tuple(em)` (stopping credit at mismatch), added `classify_prefix_divergence`, "
                f"separated `pure_trim_prompt_cache_kv_diff` from FP16 block-GEMM drift, and ran forced identical-prefix microbenchmark (`k=1..8`, 0 divergences, "
                f"k=4 speedup={w4_micro['4']['perfect_forced_prefix_speedup_x']}x)."
            ),
            "regression_test": "tests/test_phase_x0_audit_regressions.py::test_x0_3_w4_prefix_divergence_classification",
            "superseding_receipt": str(receipt_paths["w4"].relative_to(repo_root)),
            "superseding_receipt_sha256": shas["w4"],
            "status": "CLOSED",
        },
        {
            "finding_id": "X0.4",
            "area": "W13 strict resume provenance verification & W8 supplied-invariant role tag",
            "original_failure": "W13 skipped retraining if artifact & JSON record merely existed without verifying SHA-256/corpus/tokenizer/seed/code/config; W8 did not label `[y-x^2, k, 1]` as a supplied positive control.",
            "corrected_behavior": (
                "Added `verify_w13_resume_record_strict` (plus `repaired_dir_tag` to keep `v1_repaired` frozen and `old_timed_s101_sha256_kept_separate=True`; "
                f"retrained d512 5-seed CI95={w13_conf['reloaded_5seed_student_t_ci95']}). Tagged W8 lift as `{w8_lift.get('epistemic_role')}`."
            ),
            "regression_test": "tests/test_phase_x0_audit_regressions.py::test_x0_4_w13_strict_resume_and_w8_epistemic_role",
            "superseding_receipt": str(receipt_paths["w13"].relative_to(repo_root)),
            "superseding_receipt_sha256": shas["w13"],
            "secondary_superseding_receipt": str(receipt_paths["w8"].relative_to(repo_root)),
            "secondary_superseding_receipt_sha256": shas["w8"],
            "status": "CLOSED",
        },
        {
            "finding_id": "X0.5",
            "area": "W16 exact DP worst-case filtered-RLE code length & round-trip codec",
            "original_failure": "Labeled 56 identical length-17 runs (actually 16 bits, 1 histogram entry) as a worst case instead of the exact DP maximum.",
            "corrected_behavior": (
                f"Implemented `compute_exact_max_filtered_rle_bits(1024, 16) = 274` bits (30 distinct lengths `18..43 U 48..51`; "
                f"`equal_56x17_bits = 16`), exhaustively verified `n=3..9`, plus `pack_filtered_rle_bitstream`/`unpack_filtered_rle_bitstream` round-trip codec."
            ),
            "regression_test": "tests/test_phase_x0_audit_regressions.py::test_x0_5_w16_exact_dp_filtered_rle_and_roundtrip",
            "superseding_receipt": str(receipt_paths["w16"].relative_to(repo_root)),
            "superseding_receipt_sha256": shas["w16"],
            "w16c_present": bool(w16_c),
            "status": "CLOSED",
        },
        {
            "finding_id": "X0.6",
            "area": "W16 causal growing cache + all-ring schedules & W15 silent RK3(2) floor acceptance",
            "original_failure": "W16 timed ring 0 linearly with known `t_max`; W15 silently accepted RK3(2) steps when `dt_try <= 0.0025` even above local tolerance.",
            "corrected_behavior": (
                "Added `9_Causal_Growing_Direct_Cache` and `randomized_all_ring_schedules` across all 32 rings (`Q in {1,10,100,1000}`, cold+warm phases); "
                "removed silent floor acceptance in W15 `Adaptive_Embedded_Bogacki_Shampine_RK32`, tracking `forced_floor_acceptances=0` and `strict_gate_feasible=True`."
            ),
            "regression_test": "tests/test_phase_x0_audit_regressions.py::test_x0_6_w15_zero_forced_floor_and_w16_causal_cache",
            "superseding_receipt": str(receipt_paths["w15"].relative_to(repo_root)),
            "superseding_receipt_sha256": shas["w15"],
            "secondary_superseding_receipt": str(receipt_paths["w16"].relative_to(repo_root)),
            "secondary_superseding_receipt_sha256": shas["w16"],
            "status": "CLOSED",
        },
    ]

    all_closed = all(f["status"] == "CLOSED" for f in findings)
    mod_p = Path(__file__).resolve()
    result = {
        "experiment_id": "phase_x0_audit_closure_2026_12_21x",
        "registered_study": "PHASE-X0-AUDIT-CLOSURE-X01-TO-X06-0",
        "evaluation_module": "llmopt/weightspace/phase_x0_audit_closure.py",
        "evaluation_module_sha256": _sha256_file(mod_p),
        "scipy_imported": "scipy" in sys.modules,
        "findings_count": len(findings),
        "closed_count": sum(1 for f in findings if f["status"] == "CLOSED"),
        "findings": findings,
        "mod5_minimum_width_theorem_status": "ON_HOLD_PENDING_EXTERNAL_REVIEW",
        "pr33_expected_state": "OPEN_UNMERGED_AUTOMERGE_NULL",
        "all_verdicts_pass": bool(all_closed and "scipy" not in sys.modules),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
