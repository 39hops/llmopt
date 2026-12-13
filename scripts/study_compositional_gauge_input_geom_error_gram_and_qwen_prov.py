"""Phase N `PRE-REG COMPOSITIONAL-GAUGE-0-INPUT-GEOM-0-ERROR-GRAM-0-AND-QWEN-PROV-2`:
Executes:
  1. `COMPOSITIONAL-GAUGE-REPRESENTATION-0` (`§10`) & `SHARED-COMPOSITIONAL-OPERATOR-STRUCTURE-0` (`§11`):
     8 gauge representations of `f(x) = B A x = (B S^-1)(S A) x`, local-compression collapse
     counterexamples vs zero-runtime-overhead offline gauge balancing, exact nonlinear transformer
     gauge admissibility (`RMSNorm`, `RoPE` planar `SO(2)`, `SwiGLU`/`SiTU-GLU`, `GQA`), and shared
     operator generators `W_i = U C_i V^T + R_i` (`100%` bytes charged) across shared-core cohorts,
     permuted twins, parameter-close Jacobian-opposite traps, and Haar-random negative controls.
  2. `INPUT-CONDITIONAL-TASK-GEOMETRY-0` (`§12`):
     end-to-end 24-layer next-token Fisher VJP pullback across 4 benign input families + outlier
     stress on complete locally cached `Qwen2.5-0.5B-Instruct` (`0` network bytes) + retained
     `Qwen3.8-27B` `L23`, testing `G_k ~ G_shared + dG_k` and `Global-Mean`, `Single-Family`,
     `Shared + Low-Rank`, and `Minimax Worst-Family DRO` static bit allocations.
  3. `ERROR-GRAM-SPARSITY-AND-JOINT-REPAIR-0` (`§13 & §3.5`) &
     `FACTORIZED-REPAIR-EXECUTION-QUALIFICATION-1` (`§14 & §3.5`):
     closed `(S, S+1)` Two-Sided Golub–Kahan Lanczos (`forward & adjoint residuals ~ 1e-14`),
     complete `5 x 5` unnormalized transported-error Gram matrix `K_{ij} = <v_i, v_j>` across
     `Qwen3.8 L59..L63` + `PN_CERT_8` cut-error bounds + 5-way multi-layer joint/blockwise repair,
     and isolated 5-way execution benchmark (`Packed 4b`, `Packed 5b`, `KL Mixed`, `4b + Dense`,
     `4b + Factorized`) across `T in {1, 8, 64, 356}`.
  4. `QWEN38-VENDOR-BF16-LATE-ATTN-WRPR-2` (`§15 & §3.4` — Banked Study Executed Within Local Shards):
     identical-layer, identical-projection provenance control across `L23` (`v_proj, k_proj, q_proj,
     o_proj`) & `L22` (`out_proj`) comparing pristine Vendor `BF16` (`Shard 7`), `WHOLE-0T` Arm `C`,
     and pre-quantized `W4` counterfactuals, plus uniform `1.0 + w` `Qwen3NextRMSNorm` reconciliation
     across all 3 Shard-18 `mtp.*` norms (`Vendor L51..L63` kept explicitly banked).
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

from llmopt.weightspace.compositional_gauge_input_geom_error_gram_and_qwen_prov import (  # noqa: E402
    run_compositional_gauge_and_shared_generator_study,
    run_input_conditional_task_geometry_study,
    run_qwen38_error_gram_execution_and_provenance_study,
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
    gauge_and_shared = run_compositional_gauge_and_shared_generator_study()
    qwen38_res, ctx_bundle = run_qwen38_error_gram_execution_and_provenance_study()
    input_geom = run_input_conditional_task_geometry_study(ctx_bundle)
    del ctx_bundle
    wall_s = time.perf_counter() - t0

    assert "scipy" not in sys.modules, "scipy must not be imported!"
    assert qwen38_res["error_gram_sparsity_and_joint_repair_0"]["cal_52tok_4bit_gram_5x5"]["pn_cert_8_bounds_verified"]
    assert qwen38_res["error_gram_sparsity_and_joint_repair_0"]["ood_corpus_356tok_4bit_gram_5x5"]["pn_cert_8_bounds_verified"]

    script_path = Path(__file__).resolve()
    payload = {
        "experiment": "COMPOSITIONAL_GAUGE_0_INPUT_GEOM_0_ERROR_GRAM_0_AND_QWEN_PROV_2",
        "prereg_id": "PRE-REG COMPOSITIONAL-GAUGE-0-INPUT-GEOM-0-ERROR-GRAM-0-AND-QWEN-PROV-2",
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
            "llmopt/weightspace/compositional_gauge_input_geom_error_gram_and_qwen_prov.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "compositional_gauge_input_geom_error_gram_and_qwen_prov.py"
            ),
            "llmopt/weightspace/qwen38_forced_router_late_wrpr_and_interference.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "qwen38_forced_router_late_wrpr_and_interference.py"
            ),
            "llmopt/weightspace/qwen38_multilayer_transport_and_holo_atlas.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "qwen38_multilayer_transport_and_holo_atlas.py"
            ),
            "llmopt/weightspace/kl_chain_policy_and_joint_rank.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "kl_chain_policy_and_joint_rank.py"
            ),
        },
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(float(wall_s), 4),
        "compositional_gauge_and_shared_operator_structure_0": gauge_and_shared,
        "input_conditional_task_geometry_0": input_geom,
        **qwen38_res,
    }

    out_dir = ROOT / "logs" / "research_2026_12_13n"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "compositional_gauge0_input_geom0_error_gram0_and_qwen_prov2.json"
    txt = json.dumps(payload, indent=2, allow_nan=False)
    assert "/Users/" not in txt and "/Volumes/" not in txt, "Host path leak detected!"
    out_path.write_text(txt + "\n", encoding="utf-8")
    max_adj = max(r["max_rel_adjoint_residual"] for r in qwen38_res["closed_twosided_golub_kahan_lanczos_verification"])
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} | wall={wall_s:.2f}s | "
        f"gauge_gain={gauge_and_shared['local_compression_collapse_vs_balanced_gain_x']}x | "
        f"gk_max_adj_res={max_adj:.2e} | "
        f"dro_ok={input_geom['level_b_complete_qwen25_05b_24layer_pullback']['minimax_dro_maximizes_worst_family_gain']}"
    )


if __name__ == "__main__":
    main()
