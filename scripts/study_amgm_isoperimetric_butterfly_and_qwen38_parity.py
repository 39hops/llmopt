"""Phase K `PRE-REG AMGM-ISOPERIMETRIC-0-BUTTERFLY-0-AND-QWEN38-PARITY-HYBRID-HOLO-1`:
Executes:
  1. `AMGM-ISOPERIMETRIC-RESOURCE-GEOMETRY-0`, `CONSTRAINT-ELIMINATING-COORDINATES-0`,
     `SPECTRAL-RESOURCE-ISOTROPY-0`, & `SENSITIVITY-HETEROGENEITY-ROUTER-0` (`§7` & Addendum `§§1-3`).
  2. `STRUCTURED-BASIS-ECONOMY-0` & `SIGN-BUTTERFLY-OPERATOR-0` (`§6`, `QuaRot` `arXiv:2404.00456`).
  3. Read-Only `Qwen3.8-27B` Full-Layer 454-Token Vendor Parity, Cold `WQPK\\x01` Bit-Packing,
     Fair Component & Un-Interleaved Semantic-Slice Allocation (`prefix3..5` 46 tokens AND `corpus`
     356 tokens), `QWEN38-HYBRID-PAIR-JACOBIAN-1`, & `QWEN38-HOLOMORPHIC-COMPLEX-STEP-0` (`§8`).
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

from llmopt.weightspace.amgm_butterfly_and_qwen38_parity import (  # noqa: E402
    run_amgm_isoperimetric_and_coordinates_study,
    run_qwen38_parity_fair_alloc_hybrid_jacobian_and_holomorphic_suite,
    run_structured_basis_and_butterfly_economy_study,
)

BASELINE_MAIN_SHA = "711078538bfdd3a3414288c2174aa241bf43c346"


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
    amgm_geom = run_amgm_isoperimetric_and_coordinates_study()
    butterfly_econ = run_structured_basis_and_butterfly_economy_study()
    qwen38_suite = run_qwen38_parity_fair_alloc_hybrid_jacobian_and_holomorphic_suite(ROOT)
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "AMGM_ISOPERIMETRIC_0_BUTTERFLY_0_AND_QWEN38_PARITY_HYBRID_HOLO_1",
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
            "llmopt/weightspace/amgm_butterfly_and_qwen38_parity.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "amgm_butterfly_and_qwen38_parity.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(float(wall_s), 4),
        "amgm_isoperimetric_and_coordinates_0": amgm_geom,
        "structured_basis_and_butterfly_economy_0": butterfly_econ,
        "qwen38_parity_fair_alloc_hybrid_jacobian_and_holomorphic_1": qwen38_suite,
    }

    out_dir = ROOT / "logs" / "research_2026_12_11k"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "amgm_isoperimetric0_butterfly0_and_qwen38_parity_hybrid_holo1.json"
    txt = json.dumps(payload, indent=2)
    assert "/Users/" not in txt and "/Volumes/" not in txt, "Host path leak detected!"
    out_path.write_text(txt + "\n", encoding="utf-8")
    par = qwen38_suite["full_layer_454token_vendor_parity"]
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} | wall={wall_s:.2f}s | "
        f"qwen_454tok_l22_err={par['l22_max_rel_l2_vs_mlx_vendor_oracle']:.2e} | "
        f"l23_err={par['l23_max_rel_l2_vs_mlx_vendor_oracle']:.2e} | "
        f"wqpk_parity={qwen38_suite['cold_wqpk_bitpacked_slice_verification']['exact_packed_execution_parity']}"
    )


if __name__ == "__main__":
    main()
