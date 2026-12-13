"""Phase N `PRE-REG BASIS-VS-COMP-0-BLIND-CHART-1-COUPLED-ODE-1-CURV-TRACK-0-AND-GEN-0`:
Executes:
  1. `BASIS-INCOMPRESSIBILITY-VS-COMPOSITIONAL-COMPLEXITY-0` (`§16`) &
     `GENERATOR-UNDERSTANDING-VS-INFORMATION-RETENTION-0` (`§27`):
     6 cross-basis archetypes across 10 cold-serialized executable representations + raw table
     fallback + blind unsupplied-family discovery, and exact mutual-information chain-rule
     decomposition `I(Theta; Z) = I(T(Theta); Z) + I(Theta; Z | T(Theta))` across 5 representation
     contracts evaluated on in-domain, OOD domain extrapolation, and counterfactual parameter edits.
  2. `BLIND-EXECUTABLE-CHART-SWITCH-1` (`§17 & §3.3`) &
     `BLIND-COUPLED-ODE-LOG-RESONANCE-1` (`§18` — Banked Study Executed):
     100% zero-analytical-init, zero-fixture-RHS autonomous chain-rule chart-switching integrator
     tested across 8 ODEs (including wrong-exponent proposals and regular no-benefit controls),
     and 18-system blinded ODE singularity discovery (`S01..S18`) resolving Phase M's `S06`, `S11`,
     and `S13` alongside autonomous 2D polynomial log-resonances and misleading regular peaks.
  3. `DYNAMIC-CURVATURE-SUBSPACE-TRACKING-0` (`§24`) &
     `PROBE-COMPLETE-LAW-CERTIFICATION-0` (`§25 & §3.5`):
     6 live-timed curvature-refresh policies across slow rotation, Davis–Kahan spectral-gap closure,
     and abrupt regime shocks; `B05` balanced `0.0` global vs `0.2493` local minimum, `B14` Lanczos
     negative-curvature escape, and randomly permuted unique IDs in `LOCAL` cycle coloring; and
     exact probe completeness `k_min(F)` across 8 linear operator families vs invisible nullspace twins.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.basis_comp_blind_chart_coupled_ode_curv_and_gen import (  # noqa: E402
    run_basis_incompressibility_and_generator_understanding_study,
    run_blind_chart_switch_and_18system_ode_study,
    run_dynamic_curvature_and_probe_completeness_study,
)

BASELINE_MAIN_SHA = "d67da7c7f27269a32416b447013967107354a94a"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, check=False
    ).stdout.strip()


def _git_branch() -> str:
    return subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, check=False
    ).stdout.strip()


def main() -> None:
    t0 = time.perf_counter()
    basis_and_gen = run_basis_incompressibility_and_generator_understanding_study()
    chart_and_ode = run_blind_chart_switch_and_18system_ode_study()
    curv_and_probes = run_dynamic_curvature_and_probe_completeness_study()
    wall_s = time.perf_counter() - t0

    assert "scipy" not in sys.modules, "scipy must not be imported!"
    assert basis_and_gen["basis_incompressibility_vs_compositional_complexity_0"][
        "structured_5_compressed_over_12x_while_prng_abstains_honestly"
    ]
    assert basis_and_gen["generator_understanding_vs_information_retention_0"][
        "generator_achieves_full_6bit_understanding_zero_nuisance_and_exact_ood_counterfactual"
    ]
    assert chart_and_ode["blind_coupled_ode_log_resonance_1"]["phase_m_s06_s11_s13_all_resolved"]
    assert curv_and_probes["probe_complete_law_certification_0"]["all_8_families_probe_complete_and_minimal"]

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "BASIS_VS_COMP_0_BLIND_CHART_1_COUPLED_ODE_1_CURV_TRACK_0_AND_GEN_0",
        "prereg_id": "PRE-REG BASIS-VS-COMP-0-BLIND-CHART-1-COUPLED-ODE-1-CURV-TRACK-0-AND-GEN-0",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_branch": _git_branch(),
        "execution_parent_head_sha": _git_head(),
        "provenance_note": (
            "execution_parent_head_sha records the pre-commit parent HEAD at experiment execution time; "
            "script_sha256 and module_sha256s bind the exact executed source files committed in the booking commit."
        ),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
            "llmopt/weightspace/basis_comp_blind_chart_coupled_ode_curv_and_gen.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "basis_comp_blind_chart_coupled_ode_curv_and_gen.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(float(wall_s), 4),
        **basis_and_gen,
        **chart_and_ode,
        **curv_and_probes,
    }

    out_dir = ROOT / "logs" / "research_2026_12_13n"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "basis_vs_comp0_blind_chart1_coupled_ode1_curv_track0_and_gen0.json"
    txt = json.dumps(payload, indent=2, allow_nan=False)
    assert "/Users/" not in txt and "/Volumes/" not in txt, "Host path leak detected!"
    out_path.write_text(txt + "\n", encoding="utf-8")
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} | wall={wall_s:.2f}s | "
        f"ode_exact={chart_and_ode['blind_coupled_ode_log_resonance_1']['exact_matches_fraction']} | "
        f"cs3_gain={chart_and_ode['blind_executable_chart_switch_1']['s03_zero_leak_gain_over_naive_x']}x | "
        f"probes_ok={curv_and_probes['probe_complete_law_certification_0']['all_8_families_probe_complete_and_minimal']}"
    )


if __name__ == "__main__":
    main()
