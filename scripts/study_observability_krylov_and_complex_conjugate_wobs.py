"""Phase J `PRE-REG OBSERVABILITY-KRYLOV-0-SENSITIVITY-SUBSPACE-0-AND-WOBS-CONJUGATE-1`:
Driver script executing:
  1. `OBSERVABILITY-ADAPTIVE-KRYLOV-0` (§12)
  2. `SENSITIVITY-GUIDED-SHARED-SUBSPACE-0` (§13)
  3. `WOBS-COMPLEX-CONJUGATE-POLES-1` (§14 — fresh cold-subprocess `WMOB\\x01` execution
     across both `fp32` and `fp64` containers with realified conjugate shifts fairly
     counted as `2` real dimensions at `m_real = 24`)

Writes `logs/research_2026_12_11j/observability_krylov0_sensitivity_subspace0_and_wobs_conj1.json`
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

from llmopt.weightspace.observability_and_complex_wobs import (  # noqa: E402
    run_observability_adaptive_krylov_study,
    run_sensitivity_guided_shared_subspace_study,
    run_wobs_complex_conjugate_poles_study,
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
    obs_krylov = run_observability_adaptive_krylov_study()
    sens_subspace = run_sensitivity_guided_shared_subspace_study()
    wobs_conj = run_wobs_complex_conjugate_poles_study(ROOT)
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    mod_path = ROOT / "llmopt" / "weightspace" / "observability_and_complex_wobs.py"

    payload = {
        "experiment": "OBSERVABILITY_KRYLOV_0_SENSITIVITY_SUBSPACE_0_AND_WOBS_CONJUGATE_1",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "execution_head_sha": _git_head(),
        "script_relpath": str(script_path.relative_to(ROOT)),
        "script_sha256": _file_sha256(script_path),
        "module_sha256s": {
            "llmopt/weightspace/observability_and_complex_wobs.py": _file_sha256(mod_path),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_clock_s": round(wall_s, 3),
        "observability_adaptive_krylov_0": obs_krylov,
        "sensitivity_guided_shared_subspace_0": sens_subspace,
        "wobs_complex_conjugate_poles_1": wobs_conj,
    }

    text_out = json.dumps(payload, indent=2) + "\n"
    assert "/Users/" not in text_out and "/Volumes/" not in text_out, "Host path leak detected!"
    assert not payload["scipy_imported"], "scipy must not be imported!"

    out_path = (
        ROOT / "logs" / "research_2026_12_11j" / "observability_krylov0_sensitivity_subspace0_and_wobs_conj1.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text_out, encoding="utf-8")
    print(
        f"[done] {out_path.relative_to(ROOT)} ({out_path.stat().st_size} B, {wall_s:.2f} s, "
        f"wave_gain={wobs_conj['mixed_vs_real_shift_F1_wave_error_reduction_x']}x, "
        f"scipy={payload['scipy_imported']})"
    )


if __name__ == "__main__":
    main()
