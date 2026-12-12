"""Phase M `PRE-REG KL-CHAIN-RULE-0-POLICY-COMPRESS-0-AND-JOINT-PRECISION-RANK-0`:
Executes:
  1. `KL-CHAIN-RULE-PARTITION-OPTIMIZATION-0` (`§6` & Foundation AG): weighted KL partition chain rule
     verification, exhaustive `677`-tree variable-depth dyadic partition benchmark vs Bottom-Up Bellman
     Tree-DP, Top-Down Greedy, Lookahead Beam-2, and Shared-Template DAG, `[0, 8]` 0-bit dead-leaf
     pruning, correlated-error sweep, and 95% LCB finite-sample split stopping.
  2. `STRUCTURAL-POLICY-COMPRESSION-0` (`§5`): cold-subprocess-verified `WPOL\\x01` container across
     10 policy representations evaluated on BOTH the real 64-layer (`496`-projection / `3,968`-subslice)
     `Qwen3.8-27B` sensitivity atlas and `64 x 64 = 4,096`-block 2D multi-scale operators.
  3. `JOINT-PRECISION-RANK-RESOURCE-ALLOCATION-0` (`§7`): cold-subprocess-verified `WRPR\\x02`
     container (`variable per-group bit-widths + embedded WPOL\\x01 + quantized task-weighted low-rank
     factors + pre-SVD sparse outliers`), non-separable spectrum coupling audit, exact small-budget
     exhaustive frontier vs alternating joint solver, and dense-vs-factorized runtime latency/traffic.
  4. `OBSERVABLE-OPERATOR-IDENTIFIABILITY-0` (`§11`): full-rank exact `W = Y X^+`, rank-deficient
     subspace recovery vs orthogonal nullspace twins, bilinear `Z = C W X` observability, noisy
     Cramer-Rao vs Tikhonov floors, and read-only `Qwen3.8-27B` `L23 v_proj` token identifiability.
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

from llmopt.weightspace.kl_chain_policy_and_joint_rank import (  # noqa: E402
    run_joint_precision_rank_allocation_study,
    run_kl_chain_rule_partition_study,
    run_observable_operator_identifiability_study,
    run_structural_policy_compression_study,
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
    kl_chain = run_kl_chain_rule_partition_study()
    wpol_study = run_structural_policy_compression_study()
    joint_wrpr2 = run_joint_precision_rank_allocation_study()
    op_ident = run_observable_operator_identifiability_study()
    wall_s = time.perf_counter() - t0

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "KL_CHAIN_RULE_0_POLICY_COMPRESS_0_AND_JOINT_PRECISION_RANK_0",
        "prereg_id": "PRE-REG KL-CHAIN-RULE-0-POLICY-COMPRESS-0-AND-JOINT-PRECISION-RANK-0",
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
            "llmopt/weightspace/kl_chain_policy_and_joint_rank.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "kl_chain_policy_and_joint_rank.py"
            ),
            "llmopt/weightspace/functional_quotient_bounds_and_lean_m.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "functional_quotient_bounds_and_lean_m.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(float(wall_s), 4),
        "kl_chain_rule_partition_optimization_0": kl_chain,
        "structural_policy_compression_0": wpol_study,
        "joint_precision_rank_resource_allocation_0": joint_wrpr2,
        "observable_operator_identifiability_0": op_ident,
    }

    out_dir = ROOT / "logs" / "research_2026_12_12m"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "kl_chain_rule0_policy_compress0_and_joint_precision_rank0.json"
    txt = json.dumps(payload, indent=2, allow_nan=False)
    assert "/Users/" not in txt and "/Volumes/" not in txt, "Host path leak detected!"
    out_path.write_text(txt + "\n", encoding="utf-8")
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} | wall={wall_s:.2f}s | "
        f"tree_dp_opt={kl_chain['exhaustive_677_dyadic_tree_benchmark']['tree_dp_matches_exhaustive_continuous_opt_exact']} | "
        f"wrpr2_cold={joint_wrpr2['cold_wrpr_v2_bit_exact']} | "
        f"alt_gap_pct={joint_wrpr2['alternating_vs_exhaustive_gap_pct']}"
    )


if __name__ == "__main__":
    main()
