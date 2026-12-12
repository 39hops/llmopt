"""Phase M `PRE-REG BLIND-LAW-OPT-1-PORT-HAM-1-AMORT-SCALING-0-VERSIONSPACE-0-AND-LOCAL-GLOBAL-0`:
Executes:
  1. `BLIND-LAW-OPTIMIZER-QUALIFICATION-1` (`§16` & `§3.5`): 100% live-timed (`0` modeled multipliers),
     zero-fixture-ID black-box `(f, grad, hv)` oracle pipeline across `14` tasks incl. adversarial
     `eps`-broken symmetries, `S_n` projected-oracle Newton vs spontaneous symmetry-breaking saddles,
     and stationary indefinite saddle escape.
  2. `PORT-HAMILTONIAN-NATURAL-PRECOND-1` (`§17`): `4 Geometries x 3 Dynamics = 12-Cell` factorial +
     nonlinear MLP function discovery + `M = 1..16` multi-purpose amortization crossover.
  3. `OPERATOR-AMORTIZATION-SCALING-LAWS-0` (`§18` & Foundation AI): `Q^*(n, r, eps)` across
     `n = 512..8192`, 2D Kronecker Sylvester baseline, non-amortizable controls, and `WQOT\\x02`
     `d = 4..24` companion vs orthonormal Arnoldi-Hessenberg conditioning cliff.
  4. `INFORMATION-GAIN-VERSION-SPACE-SEARCH-0` (`§19` & `§3.5`), `LOCAL-GLOBAL-CONSTRUCTIBILITY-0` (`§20`),
     and `BOUNDED-META-REPRESENTATION-SELECTION-0` (`§21`, `physics/0004057`).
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

from llmopt.weightspace.blind_law_port_ham_scaling_versionspace_and_meta import (  # noqa: E402
    run_blind_law_optimizer_qualification_1,
    run_information_gain_version_space_study,
    run_local_global_and_bounded_meta_study,
    run_operator_amortization_scaling_laws_study,
    run_port_hamiltonian_natural_precond_1,
)

BASELINE_MAIN_SHA = "35748d3671815b1592e59c89c8d64c7fbb5e7b0a"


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
    blind_opt = run_blind_law_optimizer_qualification_1()
    port_ham = run_port_hamiltonian_natural_precond_1()
    amort_scale = run_operator_amortization_scaling_laws_study()
    vs_info = run_information_gain_version_space_study()
    loc_meta = run_local_global_and_bounded_meta_study()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "BLIND_LAW_OPT_1_PORT_HAM_1_AMORT_SCALING_0_VERSIONSPACE_0_AND_LOCAL_GLOBAL_0",
        "prereg_id": "PRE-REG BLIND-LAW-OPT-1-PORT-HAM-1-AMORT-SCALING-0-VERSIONSPACE-0-AND-LOCAL-GLOBAL-0",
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
            "llmopt/weightspace/blind_law_port_ham_scaling_versionspace_and_meta.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "blind_law_port_ham_scaling_versionspace_and_meta.py"
            ),
            "llmopt/weightspace/law_induced_geometry_active_jepa_and_scaling.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "law_induced_geometry_active_jepa_and_scaling.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(float(wall_s), 4),
        "blind_law_optimizer_qualification_1": blind_opt,
        "port_hamiltonian_natural_precond_1": port_ham,
        "operator_amortization_scaling_laws_0": amort_scale,
        "information_gain_version_space_search_0": vs_info,
        **loc_meta,
    }

    out_dir = ROOT / "logs" / "research_2026_12_12m"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "blind_law_opt1_port_ham1_amort_scaling0_versionspace0_and_local_global0.json"
    txt = json.dumps(payload, indent=2, allow_nan=False)
    assert "/Users/" not in txt and "/Volumes/" not in txt, "Host path leak detected!"
    out_path.write_text(txt + "\n", encoding="utf-8")
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} | wall={wall_s:.2f}s | "
        f"broken_sym_rejected={blind_opt['adversarial_broken_symmetries_rejected_cleanly']} | "
        f"voi_best={loc_meta['bounded_meta_representation_selection_0']['bounded_voi_beats_fixed_and_unbounded_meta']}"
    )


if __name__ == "__main__":
    main()
