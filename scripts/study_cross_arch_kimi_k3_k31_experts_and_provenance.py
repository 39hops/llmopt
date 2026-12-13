"""Phase N `PRE-REG CROSS-ARCH-ATLAS-0-KIMI-K3-K31-EXPERTS-0-AND-PROVENANCE-0`:
Executes:
  1. Bounded `< 2.0 GiB` Selective HTTP-`Range` Tensor Slice Acquisition & SHA-256 Provenance (`§20`):
     acquires predeclared early/middle/late operator slices from pinned revisions of `moonshotai/Kimi-K3`
     (`2.8T / 104B` active) and `moonshotai/Kimi-K3.1-Pro` (`2.8T / 104B` active + `DSA Indexer`), plus
     one small native-`BF16` Level-B model (`HuggingFaceTB/SmolLM2-135M-Instruct`), stored outside Git
     under gitignored `checkpoints/kimi_phase_n_2026_12_13/` (`0` complete Kimi shards, `0` remote code
     execution) alongside locally cached `Qwen2.5-0.5B-Instruct-4bit`, `Qwen3.8-27B`, and
     `Qwen3-30B-A3B-4bit`.
  2. `CROSS-ARCHITECTURE-GEOMETRY-ATLAS-0` (`§20`):
     uniform normalized singular-spectrum, stable/effective rank, Tier-0 sensitivity-KL, Hadamard
     crest-equalization, architectural factorization (`KDA` `f_b @ f_a`, `MLA` `kv_b @ kv_a`,
     `DSA Indexer`, `LatentMoE`), and matched-byte `WRPR\\x02` evaluation across Levels A, B, and C.
  3. `KIMI-K3-EXPERT-STRUCTURE-CENSUS-0` (`§21`):
     OCP `MXFP4` (`E2M1` + block-32 `E8M0`) routed expert anatomy (`w1` `SiTU` gate vs `w3` up vs `w2`
     down), inter-expert principal-angle subspace sharing inside the `3584`-D `LatentMoE` bottleneck vs
     Gaussian/shuffled controls & `Qwen3-30B-A3B` experts, and byte-charged shared-factor economy.
  4. `KIMI-K3-K31-PAIRED-STRUCTURE-0` (`§22`) & `QUANTIZATION-PROVENANCE-CONTROL-0` (`§23`):
     paired `K3` vs `K3.1-Pro` operator drift, `DSA Indexer` spectral anatomy, and 6-tier quantization
     provenance control (`Native BF16`, `FP32 Copy`, `PTQ 4-bit`, `Native QAT MXFP4`,
     `Double-Requantized Low-Bit`, `Cold WRPR\\x02`).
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

from llmopt.weightspace.cross_arch_kimi_k3_k31_experts_and_provenance import (  # noqa: E402
    HARD_MAX_ACQUISITION_BYTES,
    run_cross_architecture_kimi_k3_k31_and_provenance_study,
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
    study_res = run_cross_architecture_kimi_k3_k31_and_provenance_study(ROOT)
    wall_s = time.perf_counter() - t0

    assert "scipy" not in sys.modules, "scipy must not be imported!"
    acq = study_res["bounded_selective_acquisition_and_provenance"]
    assert acq["cumulative_acquired_bytes"] <= HARD_MAX_ACQUISITION_BYTES
    assert acq["complete_kimi_shards_downloaded"] == 0
    assert acq["remote_python_code_executed"] is False
    assert study_res["quantization_provenance_control_0"]["native_mxfp4_idempotent_under_ocp_roundtrip"]
    assert study_res["quantization_provenance_control_0"]["double_requantization_strictly_inflates_error_on_bf16"]

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "CROSS_ARCH_ATLAS_0_KIMI_K3_K31_EXPERTS_0_AND_PROVENANCE_0",
        "prereg_id": "PRE-REG CROSS-ARCH-ATLAS-0-KIMI-K3-K31-EXPERTS-0-AND-PROVENANCE-0",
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
            "llmopt/weightspace/cross_arch_kimi_k3_k31_experts_and_provenance.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "cross_arch_kimi_k3_k31_experts_and_provenance.py"
            ),
            "llmopt/weightspace/kl_chain_policy_and_joint_rank.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "kl_chain_policy_and_joint_rank.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(float(wall_s), 4),
        **study_res,
    }

    out_dir = ROOT / "logs" / "research_2026_12_13n"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cross_arch_atlas0_kimi_k3_k31_experts0_and_provenance0.json"
    txt = json.dumps(payload, indent=2, allow_nan=False)
    assert "/Users/" not in txt and "/Volumes/" not in txt, "Host path leak detected!"
    out_path.write_text(txt + "\n", encoding="utf-8")
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} | wall={wall_s:.2f}s | "
        f"acquired={acq['cumulative_acquired_mib']:.2f}MiB ({acq['budget_utilization_pct']:.1f}%) | "
        f"atlas_ops={study_res['cross_architecture_geometry_atlas_0']['operators_analyzed_count']} | "
        f"mxfp4_idemp={study_res['quantization_provenance_control_0']['native_mxfp4_idempotent_under_ocp_roundtrip']}"
    )


if __name__ == "__main__":
    main()
