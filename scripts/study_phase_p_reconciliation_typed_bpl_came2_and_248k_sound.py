"""Phase P — Suite 1 Driver:
`PRE-REG PHASE-P-SUITE-1-RECONCILIATION-TYPED-BPL-LEAN-174-CAME2-AND-248K-SOUND`

Executes:
  1. Preservation check of all `97 / 97` prior December JSON receipts bit-identical against
     `183dca441e6a030dd6491d89eeca35a9de0aea80`, plus `dps = 100` (`~332`-bit) `mpmath`
     numerical cross-checks of Foundations BA–BF (`§§55–60`).
  2. `TYPED-MODULE-BASIC-PERTURBATION-LEAN-2` (`§23, §26`): `16 / 16` new machine-checked Lean 4
     (`v4.33.0-rc2`, `0` `sorry`, `0` `native_decide`, `0` warnings, `#print axioms` count verified)
     theorems (`PP_CERT_1..PP_CERT_16`) + live re-verification of all `158 / 158` prior Phase E–O
     theorems = `174 / 174` cumulative theorems, plus executable exact-`Fraction` distinct-dimension
     (`dim C = [17, 29, 21, 9]`) graded BPL fill-in diagnostics.
  3. `CAME-PROSPECTIVE-CERTIFICATE-SOUNDNESS-2` (`§3.1, §20, §21`) &
     `COMPENSATED-DOT2-PRODUCT-RESIDUAL-REPAIR-1` (`§3.2`).
  4. `GLOBAL-QWEN-LOGIT-CERTIFICATE-SOUND-REPAIR-1` (`§3.3`).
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

from llmopt.weightspace.extended_precision_oracle_exact_dyadic_and_lean_na import (  # noqa: E402
    verify_lean_phase_na_suite,
)
from llmopt.weightspace.functional_quotient_bounds_and_lean_m import (  # noqa: E402
    verify_lean_phase_m_suite,
)
from llmopt.weightspace.hyperdual_cauchy_fft_singularity_multialgebra_and_lean_nb import (  # noqa: E402
    verify_lean_phase_nb_suite,
)
from llmopt.weightspace.kl_puiseux_and_lean_l import (  # noqa: E402
    verify_lean_phase_l_suite,
)
from llmopt.weightspace.lean_adaptive_adjoint_spectral import (  # noqa: E402
    verify_lean_adaptive_adjoint_spectral_suite,
)
from llmopt.weightspace.lean_double_pendulum_symmetry import (  # noqa: E402
    verify_lean_double_pendulum_symmetry_suite,
)
from llmopt.weightspace.lean_generators_width_jepa_lifts import (  # noqa: E402
    verify_lean_phase_j_suite,
)
from llmopt.weightspace.lean_hamiltonian_cert import (  # noqa: E402
    verify_lean_hamiltonian_and_gronwall_suite,
)
from llmopt.weightspace.lean_taylor_cert import (  # noqa: E402
    verify_lean_math_ir_taylor_suite,
)
from llmopt.weightspace.lean_transcendental_symplectic import (  # noqa: E402
    verify_lean_transcendental_symplectic_suite,
)
from llmopt.weightspace.mod3_replay_functional_rd_fisher_and_lean_n import (  # noqa: E402
    verify_lean_phase_n_suite,
)
from llmopt.weightspace.phase_o_reconciliation_general_bpl_and_lean158 import (  # noqa: E402
    verify_lean_phase_o_suite,
)
from llmopt.weightspace.phase_p_reconciliation_typed_bpl_came2_and_248k_sound import (  # noqa: E402
    run_came2_prospective_soundness_and_decision_atlas_study,
    run_compensated_dot2_product_residual_repair_study,
    run_distinct_dimension_typed_bpl_fillin_study,
    run_global_qwen_logit_certificate_sound_repair_study,
    verify_foundations_ba_to_bf_mp100,
    verify_lean_phase_p_suite,
    verify_prior_97_december_receipts,
)
from llmopt.weightspace.puiseux_pendulum_and_lean_k import (  # noqa: E402
    verify_lean_phase_k_suite,
)

BASELINE_MAIN_SHA = "183dca441e6a030dd6491d89eeca35a9de0aea80"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _git_branch() -> str:
    return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True).strip()


def run_all_174_lean_suites() -> dict[str, Any]:
    """Compile and verify `LEAN-PHASE-P-FOUNDATIONS-0` (`16` new theorems) plus live
    re-verification of all `158` historical Phase E–O theorems = `174 / 174` cumulative!"""
    pp = verify_lean_phase_p_suite(ROOT)
    historical = [
        verify_lean_phase_o_suite(ROOT),
        verify_lean_phase_nb_suite(ROOT),
        verify_lean_phase_na_suite(ROOT),
        verify_lean_phase_n_suite(ROOT),
        verify_lean_phase_m_suite(ROOT),
        verify_lean_phase_l_suite(ROOT),
        verify_lean_phase_k_suite(ROOT),
        verify_lean_phase_j_suite(ROOT),
        verify_lean_adaptive_adjoint_spectral_suite(ROOT),
        verify_lean_double_pendulum_symmetry_suite(ROOT),
        verify_lean_transcendental_symplectic_suite(ROOT),
        verify_lean_hamiltonian_and_gronwall_suite(ROOT),
        verify_lean_math_ir_taylor_suite(ROOT),
    ]
    all_suites = [pp, *historical]
    total_checked = sum(int(s.get("num_theorems_checked", 0)) for s in all_suites)
    all_ok = all(bool(s.get("lean_verified", False)) for s in all_suites)
    all_no_sorry = all(bool(s.get("zero_sorry", False)) for s in all_suites)
    all_no_native = all(bool(s.get("zero_native_decide", False)) for s in all_suites)
    all_std_ax = all(bool(s.get("only_standard_lean_axioms", False)) for s in all_suites)
    return {
        "cumulative_theorems_checked": total_checked,
        "historical_theorems_reverified": sum(int(s.get("num_theorems_checked", 0)) for s in historical),
        "new_phase_p_theorems_checked": int(pp.get("num_theorems_checked", 0)),
        "all_suites_verified": all_ok and total_checked == 174,
        "all_zero_sorry": all_no_sorry,
        "all_zero_native_decide": all_no_native,
        "all_only_standard_axioms": all_std_ax,
        "formal_vs_runtime_qualification_fence": (
            "Lean 4 theorems prove exact algebraic, real-analytic, and module-theoretic identities over "
            "arbitrary Rings/Modules/Reals; compiled C++23/NEON/Metal floating-point implementations are "
            "independently qualified at runtime via outward rounding, exact dyadic/Fraction oracles, and "
            "adversarial boundary traps."
        ),
        "phase_p_new_suite": pp,
        "reverified_historical_suite_counts": {
            s.get("lean_suite_id", s.get("suite_id", f"historical_suite_{idx}")): int(
                s.get("num_theorems_checked", 0)
            )
            for idx, s in enumerate(historical, start=1)
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    pres = verify_prior_97_december_receipts(ROOT)
    assert pres["all_97_bit_identical"], f"Prior December receipt drift or missing Foundation BA-BF: {pres}"

    mp100 = verify_foundations_ba_to_bf_mp100()
    assert mp100["all_checks_below_1e_98"], f"Foundations BA-BF mp100 check failed: {mp100}"

    lean174 = run_all_174_lean_suites()
    if not lean174["all_suites_verified"]:
        raise RuntimeError(
            f"Lean 174 verification failed: {json.dumps(lean174['phase_p_new_suite'], indent=2)}"
        )

    typed_bpl_q = run_distinct_dimension_typed_bpl_fillin_study()
    assert typed_bpl_q["perturbed_sdr_all_8_laws_exact_over_q"]
    assert typed_bpl_q["exact_betti_agreement"]

    dot2_repair = run_compensated_dot2_product_residual_repair_study()
    assert dot2_repair["veltkamp_exact_zero_error_on_trap"]
    assert dot2_repair["fma_exact_zero_error_on_trap"]
    assert dot2_repair["cpp23_exact_parity_on_trap"]

    came2 = run_came2_prospective_soundness_and_decision_atlas_study()
    assert came2["all_8_adversarial_traps_zero_false_certificates"], f"CAME_v2 trap failure: {came2}"
    assert came2["all_11_decision_atlas_cells_sound"], f"CAME_v2 decision atlas failure: {came2}"

    qwen248k = run_global_qwen_logit_certificate_sound_repair_study(ROOT)
    assert qwen248k["spot_check_64_exact_kulisch_pairs"]["outward_bound_violations"] == 0
    assert qwen248k["unresolved_exact_ties"] == 0

    mod_path = ROOT / "llmopt" / "weightspace" / "phase_p_reconciliation_typed_bpl_came2_and_248k_sound.py"
    receipt: dict[str, Any] = {
        "experiment_id": "PHASE-P-RECONCILIATION-0-TYPED-BPL-2-CAME-2-DOT2-1-AND-QWEN-248K-SOUND-1",
        "phase": "P",
        "date": "2026-12-15",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "git_head_at_run": _git_head(),
        "git_branch": _git_branch(),
        "source_script": "scripts/study_phase_p_reconciliation_typed_bpl_came2_and_248k_sound.py",
        "source_module": "llmopt/weightspace/phase_p_reconciliation_typed_bpl_came2_and_248k_sound.py",
        "source_module_sha256": _file_sha256(mod_path),
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(time.perf_counter() - t0, 4),
        "prior_97_receipts_and_ledger_audit": pres,
        "foundations_ba_to_bf_mp100_crosscheck": mp100,
        "lean_174_verification": lean174,
        "distinct_dim_typed_bpl_fillin_over_q": typed_bpl_q,
        "compensated_dot2_product_residual_repair_1": dot2_repair,
        "came_v2_prospective_soundness_and_decision_atlas_2": came2,
        "global_qwen_248k_logit_certificate_sound_repair_1": qwen248k,
    }
    assert not receipt["scipy_imported"], "scipy must not be imported!"

    out_dir = ROOT / "logs" / "research_2026_12_15p"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase_p_reconciliation0_typed_bpl2_came2_dot2_and_248k_sound1.json"
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[OK] Suite P1 complete in {receipt['wall_time_s']}s -> {out_path.relative_to(ROOT)} "
        f"(Lean {lean174['cumulative_theorems_checked']}/174, "
        f"Qwen248k actual_kulisch_dots={qwen248k['actual_exact_kulisch_dot_products_executed']} "
        f"vs contenders={qwen248k['surviving_contenders_total']})"
    )


if __name__ == "__main__":
    main()
