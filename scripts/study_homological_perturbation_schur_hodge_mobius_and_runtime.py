"""Phase N Precision Addendum II — Suite B Driver:
`PRE-REG HOMOLOGICAL-PERTURBATION-0-SCHUR-BRIDGE-0-HODGE-MORSE-0-MOBIUS-0-AND-RUNTIME-0`

Executes:
  1. `HOMOLOGICAL-PERTURBATION-REDUCED-MODEL-0` (§7, Foundation AS).
  2. `HOMOLOGICAL-RESOLVENT-SCHUR-BRIDGE-0` (§8, Foundation AS).
  3. `HODGE-MORSE-SPECTRAL-REDUCTION-0` (§9, Foundation AS).
  4. `COMBINATORIAL-PERTURBATION-INTERACTION-0` (§10, Foundation AT).
  5. `PERTURBATION-AWARE-REPRESENTATION-RUNTIME-0` (§11, Foundation AT).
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

from llmopt.weightspace.homological_perturbation_schur_hodge_mobius_and_runtime_nb import (  # noqa: E402
    run_combinatorial_perturbation_interaction_study,
    run_hodge_morse_spectral_reduction_study,
    run_homological_perturbation_reduced_model_study,
    run_homological_resolvent_schur_bridge_study,
    run_perturbation_aware_representation_runtime_study,
)
from llmopt.weightspace.hyperdual_cauchy_fft_singularity_multialgebra_and_lean_nb import (  # noqa: E402
    _load_addendum2_neural_subblocks,
)

BASELINE_MAIN_SHA = "1bac9b63062579252d7c0f65650da07e5c13501e"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _git_branch() -> str:
    return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True).strip()


def main() -> int:
    t0 = time.perf_counter()
    ops = _load_addendum2_neural_subblocks()

    hpt_res = run_homological_perturbation_reduced_model_study()
    schur_res = run_homological_resolvent_schur_bridge_study()
    hodge_res = run_hodge_morse_spectral_reduction_study(ops)
    mobius_res = run_combinatorial_perturbation_interaction_study(ops)
    runtime_res = run_perturbation_aware_representation_runtime_study(ops)

    scipy_imported = any(k == "scipy" or k.startswith("scipy.") for k in sys.modules)
    assert not scipy_imported, "scipy must not be imported!"
    wall_s = time.perf_counter() - t0

    out_dir = ROOT / "logs" / "research_2026_12_13n_addendum2"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "homological_perturbation0_schur_bridge0_hodge_morse0_mobius0_and_runtime0.json"

    payload = {
        "experiment_id": "HOMOLOGICAL-PERTURBATION-0-SCHUR-BRIDGE-0-HODGE-MORSE-0-MOBIUS-0-AND-RUNTIME-0",
        "phase": "N-Addendum-II",
        "date": "2026-12-13",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "git_head_at_run": _git_head(),
        "git_branch": _git_branch(),
        "source_script": "scripts/study_homological_perturbation_schur_hodge_mobius_and_runtime.py",
        "source_module": "llmopt/weightspace/homological_perturbation_schur_hodge_mobius_and_runtime_nb.py",
        "source_module_sha256": _file_sha256(
            ROOT / "llmopt" / "weightspace" / "homological_perturbation_schur_hodge_mobius_and_runtime_nb.py"
        ),
        "scipy_imported": scipy_imported,
        "wall_time_s": round(wall_s, 4),
        "homological_perturbation_reduced_model_0": hpt_res,
        "homological_resolvent_schur_bridge_0": schur_res,
        "hodge_morse_spectral_reduction_0": hodge_res,
        "combinatorial_perturbation_interaction_0": mobius_res,
        "perturbation_aware_representation_runtime_0": runtime_res,
    }
    txt = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    txt = txt.replace(str(ROOT), "<REPO>").replace(str(Path.home()), "<HOME>")
    out_path.write_text(txt, encoding="utf-8")
    print(f"[OK] Wrote {out_path.relative_to(ROOT)} in {wall_s:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
