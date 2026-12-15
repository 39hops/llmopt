"""Phase P Suite 5 Driver — Bounded (`< 110 MiB` of `2.0 GiB` Cap, `0` Full Shards) `Kimi-K3` &
`Kimi-K3.1-Pro` `L43` `LatentMoE` Pathway Completion, Compositional Visibility Ladder (`Levels 0 -> 5`),
Charged Conditional Redundancy `C(A, B) = C(A) + C(B | A) + C_meta`, and Native `MXFP4`/`BF16`
Lattice Controls (`§10.1–10.4`).

Writes strict RFC-8259 JSON receipt (`scipy_imported: false`, `0` NaN/Inf literals):
  `logs/research_2026_12_15p/kimi_compositional_visibility0_conditional_redundancy0_and_native_lattice0.json`
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.kimi_compositional_visibility_and_conditional_redundancy import (  # noqa: E402
    acquire_and_load_phase_p_kimi_l43_bundle,
    run_conditional_redundancy_and_native_lattice_study,
    run_kimi_compositional_visibility_ladder_study,
)

MOD_PATH = ROOT / "llmopt" / "weightspace" / "kimi_compositional_visibility_and_conditional_redundancy.py"
OUT_PATH = (
    ROOT
    / "logs"
    / "research_2026_12_15p"
    / "kimi_compositional_visibility0_conditional_redundancy0_and_native_lattice0.json"
)


def main() -> None:
    t0 = time.perf_counter()
    bundle, acq_summary = acquire_and_load_phase_p_kimi_l43_bundle(ROOT)
    assert acq_summary["complete_shards_downloaded"] == 0
    assert acq_summary["phase_p_newly_acquired_mib"] < 110.0

    visibility = run_kimi_compositional_visibility_ladder_study(bundle)
    assert visibility["level_2_linear_vs_nonlinear_composition_fence"][
        "nonlinear_gated_expert_forbids_linear_matrix_collapse"
    ]
    assert visibility["level_3_complete_7168_latent_moe_pathway"]["w2_matched_byte_visibility_test"][
        "exact_byte_parity"
    ]

    cond_and_lattice = run_conditional_redundancy_and_native_lattice_study(bundle)
    assert cond_and_lattice["native_mxfp4_lattice_controls"][
        "lattice_mismatch_destroys_native_qat_mxfp4_efficiency"
    ]

    scipy_imported = any(name == "scipy" or name.startswith("scipy.") for name in sys.modules)
    assert not scipy_imported, "scipy forbidden in Phase P!"
    wall_s = time.perf_counter() - t0

    receipt = {
        "study_id": "PHASE-P-SUITE-5-KIMI-COMPOSITIONAL-VISIBILITY-AND-CONDITIONAL-REDUNDANCY",
        "date": "2026-12-15",
        "baseline_llmopt_sha": "183dca441e6a030dd6491d89eeca35a9de0aea80",
        "baseline_axiom_sha": "69c6c0babffbf363ed2ea2db13217552e8ac08f8",
        "source_module": "llmopt/weightspace/kimi_compositional_visibility_and_conditional_redundancy.py",
        "source_module_sha256": hashlib.sha256(MOD_PATH.read_bytes()).hexdigest(),
        "driver_script": "scripts/study_kimi_compositional_visibility_and_conditional_redundancy.py",
        "scipy_imported": scipy_imported,
        "wall_time_seconds": round(wall_s, 4),
        "phase_p_selective_acquisition": acq_summary,
        "compositional_visibility_ladder_levels_0_to_5": visibility,
        **cond_and_lattice,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(receipt, indent=2, sort_keys=False, allow_nan=False)
    _ = json.loads(
        rendered,
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Forbidden non-RFC8259 literal: {c}")),
    )
    OUT_PATH.write_text(rendered + "\n", encoding="utf-8")
    l3_vis = visibility["level_3_complete_7168_latent_moe_pathway"]["w2_matched_byte_visibility_test"]
    print(
        f"[OK] Suite P5 complete in {wall_s:.4f}s -> {OUT_PATH.relative_to(ROOT)} "
        f"(acquired={acq_summary['phase_p_newly_acquired_mib']:.2f} MiB, "
        f"L3_err: L0_unw={l3_vis['end_to_end_7168_block_rel_err_level0_unweighted']:.4f} -> "
        f"L3_pw={l3_vis['end_to_end_7168_block_rel_err_level3_pathway_weighted']:.4f})"
    )


if __name__ == "__main__":
    main()
