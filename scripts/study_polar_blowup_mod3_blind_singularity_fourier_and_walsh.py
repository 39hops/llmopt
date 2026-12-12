"""Phase M `PRE-REG POLAR-BLOWUP-MOD3-3-BLIND-SINGULARITY-0-FOURIER-SIMPLEX-0-AND-WALSH-0`:
Executes:
  1. `POLAR-BLOWUP-MOD3-CORNER-3` (`§13`): exact `Fraction` real projective / polar corner sector
     & 1D edge-normal blow-up Positivstellensatz across all `15` previously unclosed Stage-3
     bilinear orbits (`297` cones) and all `26,565` cones of 1-layer `p = 3` width-2 ReLU.
  2. `BLIND-SINGULARITY-ATLAS-DISCOVERY-0` (`§12`): 14-system genuinely blinded black-box ODE/coupled-ODE
     singularity & logarithmic-resonance analyzer + automated conditioning-gated chart switching.
  3. `GROUP-FOURIER-SIMPLEX-ROBUSTNESS-0` (`§14` & Foundation AH): 80-digit `mpmath` regular-simplex
     identities and cold `WMOD\\x01` 8-family modular benchmark (`p in {17, 31}`) scored on true
     output-logit Fisher conditioning `kappa_2(I_logit)`, low-bit/noise robustness, and discoverability.
  4. `WALSH-BOOLEAN-STRUCTURAL-DISCOVERY-0` (`§15`): fast `O(n 2^n)` FWHT vs flat-spectrum bent
     functions (`1,024 / 1,024` equal Walsh modes vs `24 B` bilinear DAG!) + `64 x 64` blind
     structured operator discovery.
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

from llmopt.weightspace.polar_blowup_singularity_fourier_and_walsh import (  # noqa: E402
    run_blind_singularity_atlas_study,
    run_group_fourier_simplex_robustness_study,
    run_polar_blowup_mod3_corner_study,
    run_walsh_boolean_structural_discovery_study,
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
    polar_mod3 = run_polar_blowup_mod3_corner_study()
    blind_sing = run_blind_singularity_atlas_study()
    fourier_mod = run_group_fourier_simplex_robustness_study()
    walsh_bool = run_walsh_boolean_structural_discovery_study()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "POLAR_BLOWUP_MOD3_3_BLIND_SINGULARITY_0_FOURIER_SIMPLEX_0_AND_WALSH_0",
        "prereg_id": "PRE-REG POLAR-BLOWUP-MOD3-3-BLIND-SINGULARITY-0-FOURIER-SIMPLEX-0-AND-WALSH-0",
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
            "llmopt/weightspace/polar_blowup_singularity_fourier_and_walsh.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "polar_blowup_singularity_fourier_and_walsh.py"
            ),
            "llmopt/weightspace/cad_mod3_quotient_irka_and_bounds.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "cad_mod3_quotient_irka_and_bounds.py"
            ),
            "llmopt/weightspace/periodic_width_relu_rank2_and_tradeoff.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "periodic_width_relu_rank2_and_tradeoff.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(float(wall_s), 4),
        "polar_blowup_mod3_corner_3": polar_mod3,
        "blind_singularity_atlas_discovery_0": blind_sing,
        "group_fourier_simplex_robustness_0": fourier_mod,
        "walsh_boolean_structural_discovery_0": walsh_bool,
    }

    out_dir = ROOT / "logs" / "research_2026_12_12m"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "polar_blowup_mod3_3_blind_singularity0_fourier_simplex0_and_walsh0.json"
    txt = json.dumps(payload, indent=2, allow_nan=False)
    assert "/Users/" not in txt and "/Volumes/" not in txt, "Host path leak detected!"
    out_path.write_text(txt + "\n", encoding="utf-8")
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} | wall={wall_s:.2f}s | "
        f"mod3_cones={polar_mod3['total_cones_certified_exact_fraction']}/{polar_mod3['total_unordered_cone_pairs']} | "
        f"blind_ode={blind_sing['exact_blind_classification_matches']} | "
        f"bent_sep={walsh_bool['bent_function_proves_fast_fwht_ne_walsh_sparsity']}"
    )


if __name__ == "__main__":
    main()
