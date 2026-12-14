"""Phase O — Suite 2 Driver:
`PRE-REG PHASE-O-SUITE-2-COMPILED-EXACT-ACC-SELECTIVE-ESCALATION-LOGIT-MARGINS-INTERVAL-HD-AND-CRT`

Executes Track `O1` Practical Exact Arithmetic (`§§7, 8, 9, 10, 11, 12, 28` & `§3.4`):
  1. `COMPILED-EXACT-ACCUMULATOR-QUALIFICATION-1` (`§7`): Isolated compiled C++23 microbenchmark
     comparing 10 accumulation paths (`Accelerate cblas_sdot/ddot`, `ARM64 FMA Seq`, `Pairwise FP32`,
     `Compiled FMA Dot2`, `Pre-Validated __int128`, `Stack 640-bit Kulisch RNE`, `Dynamic BigInt`,
     read-only `axiom` `ax::bigint`, and `Python Fraction`) including intermediate-overflow traps,
     subnormals, RNE halfway ties, and non-finite fail-closed rejection.
  2. `FINITE-FIELD-DYADIC-VERIFICATION-0` (`§28`): Certified multi-prime signed Chinese Remainder
     Theorem (`CRT`) dyadic reconstruction, 1-ULP corruption detection, and insufficient-modulus
     wrap-around negative control (`PO_CERT_4`).
  3. `SELECTIVE-ACCUMULATOR-ESCALATION-0` (`§8`): 7 precision-escalation policies scored on
     false-negative rate, false-positive rate, and compiled execution latency across 96 decision queries.
  4. `CERTIFIED-LOGIT-MARGIN-ESCALATION-0` (`§9 & §3.4`): Global `248,077`-live (`248,320`-physical)
     vocabulary outward-interval branch-and-bound argmax & top-5 certification across all `402`
     held-out `Qwen3.8-27B` post-`final_norm` tokens (`PO_CERT_5`), plus upstream `||delta h_t|| <= eta`.
  5. `JOINT-WEIGHT-RANK-ACCUMULATOR-ALLOCATION-0` (`§10`): Exhaustive discrete Pareto frontier vs
     Branch-and-Bound vs Alternating vs Continuous marginal-benefit relaxation across `(b_W, b_act,
     acc_mode, rank_r, b_fac)` with optimal-decoding monotonicity (`PO_CERT_7`) and `BF16 -> FP32 FMA`.
  6. `PRECISION-CONVERGENCE-STRUCTURAL-DIAGNOSTICS-0` (`§11`): Fits `e(p) ≈ e_struct + C * 2^(-alpha*p)`
     across `24..1024` bits separating fixed stored exact dyadic slices from re-synthesized benchmarks.
  7. `CERTIFIED-INTERVAL-HYPERDUAL-ARITHMETIC-0` (`§12`): Outward-rounded `IntervalHyperDual`
     (`PO_CERT_12`) across transcendentals, CSE + subdivision tightening, finite-neighborhood Taylor
     remainders, and 4 fail-closed domain/kink guards.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.compiled_exact_acc_logit_margins_interval_hd_and_crt import (  # noqa: E402
    load_phase_o_retained_operators,
    run_certified_interval_hyperdual_study,
    run_certified_logit_margin_escalation_study,
    run_compiled_exact_accumulator_qualification,
    run_finite_field_dyadic_verification_study,
    run_joint_weight_rank_accumulator_allocation_study,
    run_precision_convergence_structural_diagnostics_study,
    run_selective_accumulator_escalation_study,
)

BASELINE_MAIN_SHA = "a9ca014fdce00e05285d026c84d6cad18ab5ded8"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _git_branch() -> str:
    return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True).strip()


def main() -> None:
    t0 = time.perf_counter()
    ops = load_phase_o_retained_operators()

    comp_acc = run_compiled_exact_accumulator_qualification(ops)
    assert comp_acc["zero_final_overflow_trap_caught_by_int128_precheck"], "Intermediate overflow trap escaped!"
    assert comp_acc["rne_halfway_even_rounding_exact"], "RNE halfway tie check failed!"
    assert comp_acc["nonfinite_inf_fail_closed_rejected"], "Non-finite fail-closed guard failed!"

    crt_ver = run_finite_field_dyadic_verification_study(ops)
    assert crt_ver["exact_crt_reconstructions"] == crt_ver["cases_tested"], "CRT reconstruction mismatch!"
    assert crt_ver["insufficient_modulus_bound_rejected"], "Insufficient CRT modulus not rejected!"

    sel_esc = run_selective_accumulator_escalation_study(ops)
    assert sel_esc["certified_decision_margin_zero_false_negatives"], "Certified decision margin had false negatives!"

    logit_global = run_certified_logit_margin_escalation_study(ops)
    assert logit_global["all_402_tokens_uniquely_certified_across_248077_live_vocab"], (
        f"Global 248,077-vocab argmax certification incomplete: {logit_global}"
    )

    joint_alloc = run_joint_weight_rank_accumulator_allocation_study(ops)
    assert joint_alloc["optimal_decoding_weight_bit_monotonic_3_to_16"], "Weight-bit ladder monotonicity failed!"
    assert joint_alloc["branch_and_bound_matches_exhaustive_optimum"], "Branch-and-bound missed exhaustive optimum!"

    prec_diag = run_precision_convergence_structural_diagnostics_study(ops)
    ihd_study = run_certified_interval_hyperdual_study()
    assert ihd_study["point_transcendental_all_4_components_enclose_320b_ref"], "IntervalHyperDual enclosure failed!"
    assert ihd_study["finite_neighborhood_taylor_remainder_contained"], "IntervalHyperDual Taylor remainder failed!"
    assert ihd_study["all_4_fail_closed_guards_passed"], "IntervalHyperDual domain guards failed!"

    mod_path = ROOT / "llmopt" / "weightspace" / "compiled_exact_acc_logit_margins_interval_hd_and_crt.py"
    receipt: dict[str, Any] = {
        "experiment_id": "COMPILED-EXACT-ACC-1-SELECTIVE-ESC-0-LOGIT-MARGINS-0-JOINT-ALLOC-0-AND-CRT-0",
        "phase": "O",
        "date": "2026-12-14",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "git_head_at_run": _git_head(),
        "git_branch": _git_branch(),
        "source_script": "scripts/study_compiled_exact_acc_logit_margins_interval_hd_and_crt.py",
        "source_module": "llmopt/weightspace/compiled_exact_acc_logit_margins_interval_hd_and_crt.py",
        "source_module_sha256": _file_sha256(mod_path),
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(time.perf_counter() - t0, 4),
        "compiled_exact_accumulator_qualification_1": comp_acc,
        "finite_field_dyadic_verification_0": crt_ver,
        "selective_accumulator_escalation_0": sel_esc,
        "certified_logit_margin_escalation_0": logit_global,
        "joint_weight_rank_accumulator_allocation_0": joint_alloc,
        "precision_convergence_structural_diagnostics_0": prec_diag,
        "certified_interval_hyperdual_arithmetic_0": ihd_study,
    }
    assert not receipt["scipy_imported"], "scipy must not be imported!"

    out_dir = ROOT / "logs" / "research_2026_12_14o"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "compiled_exact_acc1_selective_esc0_logit_margins0_joint_alloc0_and_crt0.json"
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[OK] Suite O2 complete in {receipt['wall_time_s']}s -> {out_path.relative_to(ROOT)} "
        f"(Kulisch640 {comp_acc['compiled_kulisch640_speedup_over_python_kulisch_qwen38_x']}x vs Py, "
        f"Global 248077-vocab argmax {logit_global['certified_unique_argmax_tokens']}/402)"
    )


if __name__ == "__main__":
    main()
