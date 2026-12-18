#!/usr/bin/env python3
"""Phase R Suite 6 Driver — Kimi L43 Shared Input-Subspace Compression (§15 & §3.8),
Uncapped Binary O(1) `WKDL\\x02` Random-Access Container & Unmaterialized Block-Streamed Execution (§16 & §3.7),
Modulo-5 Diagonal Blow-Up / Weyl-Tree Full-Cone Farkas Stage-3 CAD + Pure-Fraction Verification (§17 & §18),
and Cumulative Lean 4 Verification (`214 / 214` Propositions, §22).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import llmopt.weightspace.kimi_shared_subspace_wkdl_v2_mod5_blowup_and_lean_r as mod  # noqa: E402


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def main() -> int:
    out_dir = REPO_ROOT / "logs" / "research_2026_12_17r"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "kimi_subspace_comp0_wkdl_v2_mod5_diag_blowup2_and_lean214.json"

    payload = mod.run_kimi_shared_subspace_wkdl_v2_mod5_blowup_and_lean_r_suite(REPO_ROOT)
    mod_rel = "llmopt/weightspace/kimi_shared_subspace_wkdl_v2_mod5_blowup_and_lean_r.py"
    drv_rel = "scripts/study_kimi_shared_subspace_wkdl_v2_mod5_blowup_and_lean_r.py"
    out_rel = "logs/research_2026_12_17r/kimi_subspace_comp0_wkdl_v2_mod5_diag_blowup2_and_lean214.json"

    payload["provenance"] = {
        "git_baseline_commit": _git_head(),
        "source_module": mod_rel,
        "source_module_sha256": _sha256_file(REPO_ROOT / mod_rel),
        "driver_script": drv_rel,
        "driver_script_sha256": _sha256_file(REPO_ROOT / drv_rel),
        "output_receipt": out_rel,
    }

    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if "/Users/" in text:
        raise RuntimeError("Absolute /Users/ path leaked into receipt JSON!")
    out_path.write_text(text, encoding="utf-8")

    ok = bool(payload.get("all_verdicts_pass", False))
    print(
        f"[Suite R6] all_verdicts_pass={ok} wall={payload['total_wall_s']}s "
        f"bytes={len(text)} -> {out_rel}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
