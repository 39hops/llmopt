"""Phase L `PRE-REG QWEN38-MULTILAYER-KL-ATLAS-0-SUBSPACE-TRANSPORT-0-AND-HOLO-ATLAS-1`:
Strictly read-only multi-layer `Qwen3.8-27B` qualification executing:
  1. Per-context AND per-token 454-token vendor & Arm-C reconstructed-forward parity (`§1` + `§6`).
  2. All-64-layer (`496` tower projections) Tier-0 weight-norm `KL(w || q_W)` census +
     10-boundary 3-tier diagnostic cascade (`Tier-0 -> Tier-1 -> Tier-2 4-VJP`), calibration
     token sweep (`14, 52, 98`), math/reason vs chat/know MLP regime KL, and cold two-sided
     `WRPR\\x01` task-weighted residual repair on `L23 v_proj`.
  3. `INTERLAYER-SINGULAR-SUBSPACE-TRANSPORT-0` (`§7`): converged Block Subspace Rayleigh-Ritz
     SVD across the 6-layer causal chain `L22 -> L23 -> L24 -> L25 -> L26 -> L27`, principal
     angles, and recursive downstream pullback `G_22 = J_22^T G_23 J_22`.
  4. `QWEN38-HOLOMORPHIC-COMPLEX-STEP-ATLAS-1` (`§8`): all 7 contexts, early/final/cross-token
     causal probes, 5 direction classes, 10 sub-operator boundaries, complex branch-radius
     breakdown sweep, and directional probe wall-clock accounting.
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

from llmopt.weightspace.qwen38_multilayer_transport_and_holo_atlas import (  # noqa: E402
    run_qwen38_multilayer_kl_transport_and_holomorphic_suite,
)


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


def _git_branch() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip()


def main() -> None:
    t0 = time.perf_counter()
    res = run_qwen38_multilayer_kl_transport_and_holomorphic_suite(ROOT)
    total_wall_s = time.perf_counter() - t0

    scipy_imported = any(k == "scipy" or k.startswith("scipy.") for k in sys.modules)
    if scipy_imported:
        raise RuntimeError("Hard scipy-free contract violated!")

    out_dir = ROOT / "logs" / "research_2026_12_12l"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "qwen38_multilayer_kl_atlas0_subspace_transport0_and_holo_atlas1.json"

    receipt = {
        "study_id": "QWEN38-MULTILAYER-KL-ATLAS-0-SUBSPACE-TRANSPORT-0-AND-HOLO-ATLAS-1",
        "prereg_id": "PRE-REG QWEN38-MULTILAYER-KL-ATLAS-0-SUBSPACE-TRANSPORT-0-AND-HOLO-ATLAS-1",
        "date_utc": "2026-12-12",
        "git_branch": _git_branch(),
        "git_head_at_run": _git_head(),
        "baseline_main_sha": "ffa1194f65a97b128e1836023f97106e868fdde7",
        "provenance_note": (
            "Executed pre-commit on branch off baseline_main_sha; exact executing source is "
            "cryptographically bound via script_sha256 and module_sha256s."
        ),
        "script_relpath": "scripts/study_qwen38_multilayer_kl_atlas_transport_and_holomorphic.py",
        "script_sha256": _file_sha256(Path(__file__).resolve()),
        "module_sha256s": {
            "llmopt/weightspace/qwen38_multilayer_transport_and_holo_atlas.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "qwen38_multilayer_transport_and_holo_atlas.py"
            ),
            "llmopt/weightspace/amgm_butterfly_and_qwen38_parity.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "amgm_butterfly_and_qwen38_parity.py"
            ),
            "llmopt/weightspace/kl_puiseux_and_lean_l.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "kl_puiseux_and_lean_l.py"
            ),
            "llmopt/weightspace/structural_recovery_and_portfolio.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "structural_recovery_and_portfolio.py"
            ),
        },
        "runtime_environment": {
            "python_version": sys.version.split()[0],
            "platform": sys.platform,
            "scipy_imported": scipy_imported,
        },
        "wall_clock_s": {
            "total_wall_s": round(total_wall_s, 4),
        },
        **res,
    }

    serialized = json.dumps(receipt, indent=2, sort_keys=False, allow_nan=False) + "\n"
    if "/Users/" in serialized or "/Volumes/" in serialized:
        raise RuntimeError("Host-path sanitization check failed in Suite 3 JSON receipt!")
    out_path.write_text(serialized, encoding="utf-8")
    p_info = res["expanded_454token_per_token_and_context_parity"]
    h_info = res["holomorphic_complex_step_atlas_1"]
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} in {total_wall_s:.2f}s | "
        f"max_tok_parity=({p_info['vendor_l22_max_per_token_rel_l2']:.2e}, {p_info['vendor_l23_max_per_token_rel_l2']:.2e}) | "
        f"max_holo_err={h_info['max_holomorphic_rel_err_across_all_contexts_dirs_subops']:.2e}"
    )


if __name__ == "__main__":
    main()
