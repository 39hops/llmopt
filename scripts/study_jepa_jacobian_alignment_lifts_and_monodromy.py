"""Phase J `PRE-REG JEPA-PLATONIC-JACOBIAN-0-PROJECTIVE-LIFT-0-AND-MONODROMY-GALOIS-0`:
Driver script executing:
  1. `JEPA-SHARED-GENERATOR-0`, `PLATONIC-REPRESENTATION-ALIGNMENT-0`, &
     `JACOBIAN-SPACE-ALIGNMENT-0` (§§7.1–7.6)
  2. `PROJECTIVE-DYNAMICAL-LIFT-0`, `SINGULARITY-REGULARIZATION-0`, &
     `COMPLEX-TIME-POLE-QUALIFICATION-1` (§§19, 20, 25)
  3. `COMPLEX-CONTINUATION-MONODROMY-0`, `MONODROMY-MEMORY-0`, &
     `GALOIS-REPRESENTABILITY-0` (§§21, 22)

Writes `logs/research_2026_12_11j/jepa_jacobian0_projective_lifts0_and_monodromy_galois0.json`
(`scipy_imported = false`, `0` host paths).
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

from llmopt.weightspace.jepa_alignment_and_monodromy import (  # noqa: E402
    run_double_pendulum_complex_time_pole_qualification,
    run_jepa_shared_generator_and_multimodal_study,
    run_monodromy_memory_and_galois_study,
    run_platonic_gram_and_jacobian_alignment_study,
    run_projective_lifts_and_singularity_regularization_study,
)

BASELINE_MAIN_SHA = "c1b702c273cda8c797ec5d2b09af0bb915e5dab5"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip()


def main() -> None:
    t0 = time.perf_counter()
    jepa_res = run_jepa_shared_generator_and_multimodal_study()
    platonic_jac = run_platonic_gram_and_jacobian_alignment_study()
    lifts_reg = run_projective_lifts_and_singularity_regularization_study()
    pend_poles = run_double_pendulum_complex_time_pole_qualification()
    mono_galois = run_monodromy_memory_and_galois_study()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    mod_path = ROOT / "llmopt" / "weightspace" / "jepa_alignment_and_monodromy.py"

    payload = {
        "experiment": "JEPA_PLATONIC_JACOBIAN_0_PROJECTIVE_LIFT_0_AND_MONODROMY_GALOIS_0",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
            "llmopt/weightspace/jepa_alignment_and_monodromy.py": _file_sha256(mod_path),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "jepa_shared_generator_and_multimodal_0": jepa_res,
        "platonic_gram_and_jacobian_alignment_0": platonic_jac,
        "projective_lifts_and_singularity_regularization_0": lifts_reg,
        "double_pendulum_complex_time_pole_qualification_1": pend_poles,
        "monodromy_memory_and_galois_0": mono_galois,
    }

    text_out = json.dumps(payload, indent=2) + "\n"
    assert "/Users/" not in text_out and "/Volumes/" not in text_out, "Host path leak detected!"
    assert not payload["scipy_imported"], "scipy must not be imported!"

    out_path = ROOT / "logs" / "research_2026_12_11j" / "jepa_jacobian0_projective_lifts0_and_monodromy_galois0.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text_out, encoding="utf-8")
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"jac_steer_cos={platonic_jac['jacobian_space_alignment_and_causal_steering']['causal_steering_cosine_jacobian_Q_on_model_B']}, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
