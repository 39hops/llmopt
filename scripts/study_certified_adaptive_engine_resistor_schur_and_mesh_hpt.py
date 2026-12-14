"""Phase O — Suite 3 Driver:
`PRE-REG PHASE-O-SUITE-3-CERTIFIED-ADAPTIVE-ENGINE-RESIDUAL-RUNTIME-RESISTOR-AND-MESH-HPT`

Executes Track `O2` Flagship A & Practical Homological / Schur Applications (`§§4, 5, 6, 26` & `§§3.5, 3.6`):
  1. `CERTIFIED-ADAPTIVE-MATHEMATICAL-COMPUTATION-ENGINE-0` (`§4`, Flagship A) &
     `RESIDUAL-CERTIFIED-MATHEMATICAL-RUNTIME-1` (`§5 & §3.6`, `PO_CERT_18`), PLUS fresh
     cold-process OS subprocess qualification of `scripts/adaptive_math_engine_cli.py`
     (`actions`, `pack`, `inspect`, `solve`, and forbidden-regime-key rejection).
  2. `PRACTICAL-TERMINAL-NETWORK-REDUCTION-0` (`§6`, `PO_CERT_19`): Passive electrical resistor
     grids/bridges (`N in {64, 256, 625}`, `|T| in {4, 8, 16}`), Kron/Schur terminal conductance
     Laplacians, effective resistances, Joule power, Woodbury local conductance updates, exact
     `Fraction` + outward `mpmath.iv` cross-checks, and fail-closed disconnected internal islands.
  3. `HOMOLOGICAL-PERTURBATION-PRACTICAL-APPLICATION-1` (`§26 & §3.5`): Dynamic 4-hole punctured
     cubical surface mesh (`dim C = 165 -> dim H = 9`) under genuine ambient differential
     perturbations (`h * delta != 0`) and dimension-changing face insertions, charging 100% of
     contraction storage `(i, p, h)` and ambient BPL transfer against full ambient RREF, dynamic
     Morse rebuilds, and Top-SVD Hodge truncation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llmopt.weightspace.certified_adaptive_engine_resistor_schur_and_mesh_hpt import (  # noqa: E402
    run_certified_adaptive_engine_and_residual_runtime_study,
    run_homological_perturbation_practical_mesh_study,
    run_practical_terminal_network_reduction_study,
)

BASELINE_MAIN_SHA = "a9ca014fdce00e05285d026c84d6cad18ab5ded8"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _git_branch() -> str:
    return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True).strip()


def run_cold_subprocess_cli_qualification() -> dict[str, Any]:
    """Qualify `scripts/adaptive_math_engine_cli.py` in fresh cold OS subprocesses across
    `actions`, `pack`, `inspect`, `solve`, and fail-closed rejection of forbidden `"regime"` keys."""
    cli_path = ROOT / "scripts" / "adaptive_math_engine_cli.py"
    with tempfile.TemporaryDirectory(prefix="came_cli_qual_") as td:
        td_p = Path(td)
        # 1. `actions`
        p_act = subprocess.run(
            [sys.executable, str(cli_path), "actions"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        act_json = json.loads(p_act.stdout)

        # 2. `pack` -> `inspect` -> `solve` on an extreme `±2^60` cancellation inner product:
        w = [1.0] * 66
        x = [0.0] * 66
        x[0] = float(2**60)
        for j in range(1, 65):
            x[j] = 1.0 / 64.0
        x[65] = -float(2**60)
        q_raw_path = td_p / "query_raw.json"
        q_came_path = td_p / "query.came.json"
        q_res_path = td_p / "result.json"
        q_raw_path.write_text(
            json.dumps({"task_kind": "inner_product", "w": w, "x": x, "tolerance": 1e-12}),
            encoding="utf-8",
        )
        subprocess.run(
            [sys.executable, str(cli_path), "pack", str(q_raw_path), str(q_came_path)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        p_insp = subprocess.run(
            [sys.executable, str(cli_path), "inspect", str(q_came_path)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        insp_json = json.loads(p_insp.stdout)
        subprocess.run(
            [sys.executable, str(cli_path), "solve", str(q_came_path), "--out", str(q_res_path)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        sol_json = json.loads(q_res_path.read_text(encoding="utf-8"))

        # 3. Forbidden `"regime"` label leak must fail closed with non-zero exit code!
        q_leak_path = td_p / "leaked.json"
        q_leak_path.write_text(
            json.dumps({"task_kind": "inner_product", "w": [1.0], "x": [1.0], "regime": "cheating_label"}),
            encoding="utf-8",
        )
        p_leak = subprocess.run(
            [sys.executable, str(cli_path), "pack", str(q_leak_path), str(td_p / "bad.came.json")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    return {
        "cli_actions_reported": act_json["count"],
        "cold_subprocess_selected_action": sol_json["selected_action"],
        "cold_subprocess_result": sol_json["result"],
        "cold_subprocess_certified_bound": sol_json["certified_error_bound"],
        "cold_subprocess_exact_match": sol_json["result"] == 1.0 and sol_json["status"] == "CERTIFIED",
        "inspect_top_candidate": insp_json["ranked_candidates"][0]["action"],
        "forbidden_regime_label_rejected_nonzero_exit": p_leak.returncode != 0,
    }


def main() -> None:
    t0 = time.perf_counter()

    engine_study = run_certified_adaptive_engine_and_residual_runtime_study()
    assert engine_study["all_14_actions_exercised"], f"Missing engine actions: {engine_study}"
    assert engine_study["all_14_prospective_certificates_sound"], "Unsound prospective certificate!"
    assert engine_study["all_5_adversarial_traps_zero_false_accepts"], "Adversarial trap escaped!"

    cli_qual = run_cold_subprocess_cli_qualification()
    assert cli_qual["cold_subprocess_exact_match"], f"CLI cold subprocess mismatch: {cli_qual}"
    assert cli_qual["forbidden_regime_label_rejected_nonzero_exit"], "Forbidden regime label not rejected!"

    resistor_study = run_practical_terminal_network_reduction_study()
    assert resistor_study["disconnected_internal_island_rejected_fail_closed"], "Disconnected island not caught!"

    mesh_hpt = run_homological_perturbation_practical_mesh_study()
    assert mesh_hpt["all_16_betti_trajectories_exact_match"], "Mesh HPT Betti trajectory mismatch!"
    assert mesh_hpt["all_16_harmonic_cycle_embeddings_closed"], "Mesh HPT harmonic cycles not closed!"
    assert mesh_hpt["nonzero_h0_del1_ambient_twist_verified"], "Ambient h0*del1 twist check failed!"
    assert mesh_hpt["top_svd_destroys_all_4_holes"], "Top-SVD control expectation mismatch!"

    mod_path = ROOT / "llmopt" / "weightspace" / "certified_adaptive_engine_resistor_schur_and_mesh_hpt.py"
    receipt: dict[str, Any] = {
        "experiment_id": "CERTIFIED-ADAPTIVE-ENGINE-0-RESIDUAL-RUNTIME-1-RESISTOR-SCHUR-0-AND-MESH-HPT-1",
        "phase": "O",
        "date": "2026-12-14",
        "baseline_main_sha": BASELINE_MAIN_SHA,
        "git_head_at_run": _git_head(),
        "git_branch": _git_branch(),
        "source_script": "scripts/study_certified_adaptive_engine_resistor_schur_and_mesh_hpt.py",
        "cli_script": "scripts/adaptive_math_engine_cli.py",
        "source_module": "llmopt/weightspace/certified_adaptive_engine_resistor_schur_and_mesh_hpt.py",
        "source_module_sha256": _file_sha256(mod_path),
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(time.perf_counter() - t0, 4),
        "certified_adaptive_engine_and_residual_runtime_1": engine_study,
        "cold_subprocess_cli_qualification": cli_qual,
        "practical_terminal_network_reduction_0": resistor_study,
        "homological_perturbation_practical_mesh_1": mesh_hpt,
    }
    assert not receipt["scipy_imported"], "scipy must not be imported!"

    out_dir = ROOT / "logs" / "research_2026_12_14o"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "certified_adaptive_engine0_residual_runtime1_resistor_schur0_and_mesh_hpt1.json"
    out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[OK] Suite O3 complete in {receipt['wall_time_s']}s -> {out_path.relative_to(ROOT)} "
        f"(14/14 engine actions, 5/5 traps zero false accepts, CLI cold subprocess OK)"
    )


if __name__ == "__main__":
    main()
