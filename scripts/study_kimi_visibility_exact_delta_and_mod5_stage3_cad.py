#!/usr/bin/env python3
"""Phase Q Suite 6 Driver — Read-Only Kimi-K3 / K3.1-Pro Arithmetic Tensor-Cut & Visibility (§25),
Cold-Decoded Reference-Charged Cross-Checkpoint Exact Delta Container WKDL v1 (§26), and
Modulo-5 Survivor Full-Cone Bilinear Box-Farkas Stage-3 CAD (§28).

Emits strict RFC-8259 JSON receipt:
  `logs/research_2026_12_15q/kimi_visibility_geom1_cross_ckpt_exact_delta0_and_mod5_stage3_cad1.json`
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.kimi_visibility_exact_delta_and_mod5_stage3_cad import (  # noqa: E402
    run_phase_q_suite_6,
)

MOD_REL = "llmopt/weightspace/kimi_visibility_exact_delta_and_mod5_stage3_cad.py"
SCRIPT_REL = "scripts/study_kimi_visibility_exact_delta_and_mod5_stage3_cad.py"
OUT_REL = "logs/research_2026_12_15q/kimi_visibility_geom1_cross_ckpt_exact_delta0_and_mod5_stage3_cad1.json"


def _git_str(args: list[str]) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main() -> None:
    res = run_phase_q_suite_6(ROOT)
    assert res["all_verdicts_pass"], f"Suite Q6 verdict failure: {res['suite']}"
    assert not res["scipy_imported"], "scipy must not be imported!"

    payload = {
        "experiment_id": "KIMI-VISIBILITY-GEOM-1-CROSS-CKPT-EXACT-DELTA-0-AND-MOD5-STAGE3-CAD-1",
        "phase": "Q",
        "date": "2026-12-15",
        "baseline_main_sha": "b16e696346ab8d49eb4c4154f5912a6fe4cc33d3",
        "git_head_at_run": _git_str(["rev-parse", "HEAD"]),
        "git_branch": _git_str(["rev-parse", "--abbrev-ref", "HEAD"]),
        "source_script": SCRIPT_REL,
        "source_script_sha256": hashlib.sha256((ROOT / SCRIPT_REL).read_bytes()).hexdigest(),
        "source_module": MOD_REL,
        "source_module_sha256": hashlib.sha256((ROOT / MOD_REL).read_bytes()).hexdigest(),
        **res,
    }

    out_path = ROOT / OUT_REL
    out_path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    assert "/Users/" not in txt, "Host path leak detected in Suite Q6 receipt!"
    out_path.write_text(txt, encoding="utf-8")
    cad = res["mod5_survivor_bilinear_stage3_cad"]
    dlt = res["cross_checkpoint_exact_delta_wkdl_v1"]["storage_accounting_bytes"]
    print(
        f"[OK] Suite Q6 complete in {res['wall_time_s']:.3f}s -> {OUT_REL} "
        f"(WKDL marginal savings={dlt['marginal_delta_compression_vs_standalone_lzma_pct']:.2f}%, "
        f"Mod-5 Stage-3 closed={cad['stage3_full_cone_closed_survivors']}/171)"
    )


if __name__ == "__main__":
    main()
