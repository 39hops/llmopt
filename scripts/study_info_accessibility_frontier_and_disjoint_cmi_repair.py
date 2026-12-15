"""Phase P — Suite 2 Driver:
`PRE-REG PHASE-P-SUITE-2-COMPUTATIONAL-INFO-ACCESSIBILITY-AND-DISJOINT-CMI-REPAIR`

Executes:
  1. Flagship A `COMPUTATIONAL-INFORMATION-ACCESSIBILITY-FRONTIER-0` (`§4`, `PP_CERT_8`):
     9 frozen-`Z` decoder families x 7 canonical source-encoding regimes + sample-complexity
     sweep `N_obs in {64, 256, 2048}`, verifying exact 4-term decomposition across all 63 cells.
  2. `IRREDUCIBLE-INFORMATION-LOSS-VS-DECODER-MISMATCH-0` (`§5 & §3.4`, `PP_CERT_9`):
     Matched-budget Retention (add side info `S`) vs. Interpretation (upgrade decoder `F` at
     frozen `Z`) vs. Joint `A + B`, plus strictly disjoint `Qwen3.8-27B L23` (`180` calibration
     vs. `222` held-out tokens, `52`-token buffer gap, `0` overlap) cold-serialized repair study.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.info_accessibility_frontier_and_disjoint_cmi_repair import (  # noqa: E402
    run_computational_information_accessibility_frontier_study,
    run_irreducible_loss_vs_decoder_mismatch_and_disjoint_qwen_study,
)

BASELINE_MAIN_SHA = "183dca441e6a030dd6491d89eeca35a9de0aea80"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _git_branch() -> str:
    return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True).strip()


def main() -> None:
    t0 = time.perf_counter()
    frontier = run_computational_information_accessibility_frontier_study()
    assert frontier["all_63_cells_four_term_exact"], f"4-term identity residual drift: {frontier}"
    assert frontier["r1_absent_info_no_decoder_can_rescue"]
    assert frontier["r4_parity_degree2_blind_but_walsh_and_mathir_exact"]
    assert frontier["r6_lfsr_zero_info_loss_yet_bounded_decoders_inaccessible"]

    interv_qwen = run_irreducible_loss_vs_decoder_mismatch_and_disjoint_qwen_study(ROOT)
    qwen_b = interv_qwen["part_B_disjoint_qwen38_l23_cold_repair"]
    assert qwen_b["exact_token_row_overlap_count"] == 0
    assert qwen_b["all_discrete_mi_strictly_below_source_ceiling"]
    assert qwen_b["nullspace_control_zero_heldout_gain"]

    mod_path = ROOT / "llmopt" / "weightspace" / "info_accessibility_frontier_and_disjoint_cmi_repair.py"
    receipt: dict[str, Any] = {
        "experiment_id": "COMPUTATIONAL-INFO-ACCESSIBILITY-0-IRREDUCIBLE-VS-DECODER-0-AND-QWEN-DISJOINT-1",
        "phase": "P",
        "date": "2026-12-15",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "git_head_at_run": _git_head(),
        "git_branch": _git_branch(),
        "source_script": "scripts/study_info_accessibility_frontier_and_disjoint_cmi_repair.py",
        "source_module": "llmopt/weightspace/info_accessibility_frontier_and_disjoint_cmi_repair.py",
        "source_module_sha256": _file_sha256(mod_path),
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(time.perf_counter() - t0, 4),
        "computational_information_accessibility_frontier_0": frontier,
        "irreducible_loss_vs_decoder_mismatch_and_disjoint_qwen_1": interv_qwen,
    }
    assert not receipt["scipy_imported"], "scipy must not be imported!"

    out_dir = ROOT / "logs" / "research_2026_12_15p"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "info_accessibility_frontier0_irreducible_vs_decoder0_and_qwen_disjoint1.json"
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[OK] Suite P2 complete in {receipt['wall_time_s']}s -> {out_path.relative_to(ROOT)} "
        f"(63/63 4-term res={frontier['max_four_term_identity_residual_bits']:.2e} bits, "
        f"Qwen disjoint overlap={qwen_b['exact_token_row_overlap_count']})"
    )


if __name__ == "__main__":
    main()
