"""Phase M `PRE-REG QWEN38-FORCED-ROUTER-1-LATE-WRPR-1-AND-MULTILAYER-INTERFERENCE-0`:
Executes strictly read-only on local retained `Qwen3.8-27B` artifacts:
  1. `SENSITIVITY-ROUTER-FORCED-PROBE-ATLAS-1` (`§8` & `§3.4`): native Shard-18 `mtp.fc` pre-fusion
     self-certification vs raw `h_63` bypass, forced-VJP counterfactuals across `14` GDN/SwiGLU/Attn
     boundaries, and `7`-gate disjoint router benchmark charging 100% of forward + backward diagnostics.
  2. `QWEN38-LATE-ATTN-WRPR-READONLY-1` (`§9`): cold `WRPR\\x01` & `WRPR\\x02` residual repair across
     `L23` Vendor, late Full-Attention peak band `L51, L55, L59, L63` Arm C, and native `MTP0` Vendor,
     factorized execution traffic/latency, and downstream `L59..L63 -> final_norm -> lm_head` logit KL.
  3. `MULTILAYER-RESIDUAL-INTERFERENCE-0` (`§10` & `§3.5`): Two-Sided Golub-Kahan Block Lanczos SVD
     verifying both left & right residuals across homogeneous all-Arm-C chains, contexts, and token
     positions, 5-layer cross-layer interference decomposition, and 6-arm joint/shared-subspace repair.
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

from llmopt.weightspace.qwen38_forced_router_late_wrpr_and_interference import (  # noqa: E402
    run_qwen38_forced_router_late_wrpr_and_interference_suite,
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
    results = run_qwen38_forced_router_late_wrpr_and_interference_suite(ROOT)
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "QWEN38_FORCED_ROUTER_1_LATE_WRPR_1_AND_MULTILAYER_INTERFERENCE_0",
        "prereg_id": "PRE-REG QWEN38-FORCED-ROUTER-1-LATE-WRPR-1-AND-MULTILAYER-INTERFERENCE-0",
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
            "llmopt/weightspace/qwen38_forced_router_late_wrpr_and_interference.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "qwen38_forced_router_late_wrpr_and_interference.py"
            ),
            "llmopt/weightspace/qwen38_multilayer_transport_and_holo_atlas.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "qwen38_multilayer_transport_and_holo_atlas.py"
            ),
            "llmopt/weightspace/kl_chain_policy_and_joint_rank.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "kl_chain_policy_and_joint_rank.py"
            ),
            "llmopt/weightspace/functional_quotient_bounds_and_lean_m.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "functional_quotient_bounds_and_lean_m.py"
            ),
            "llmopt/weightspace/structural_recovery_and_portfolio.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "structural_recovery_and_portfolio.py"
            ),
            "llmopt/weightspace/amgm_butterfly_and_qwen38_parity.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "amgm_butterfly_and_qwen38_parity.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(float(wall_s), 4),
        **results,
    }

    out_dir = ROOT / "logs" / "research_2026_12_12m"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "qwen38_forced_router1_late_wrpr1_and_multilayer_interference0.json"
    txt = json.dumps(payload, indent=2, allow_nan=False)
    assert "/Users/" not in txt and "/Volumes/" not in txt, "Host path leak detected!"
    out_path.write_text(txt + "\n", encoding="utf-8")
    ds_kl = results["qwen38_late_attn_wrpr_readonly_1"]["downstream_l59_to_l63_lm_head_402tok_logit_kl"]
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} | wall={wall_s:.2f}s | "
        f"wrpr_logit_kl_gain={ds_kl['wrpr_logit_kl_reduction_vs_4b_x']}x | "
        f"beats_5b={ds_kl['wrpr_beats_5bit_on_downstream_logit_kl']}"
    )


if __name__ == "__main__":
    main()
