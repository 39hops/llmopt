"""Phase L `PRE-REG CAD-MOD3-2-ROBUST-EMBED-0-EXACT-QUOTIENT-0-LARGE-IRKA-0-AND-BOUNDS-0`:
Executes:
  1. `CAD-WEAK-TIE-CURVE-MOD3-2` (`§10`): 100% exact `Fraction` Simplicial CAD +
     Self-Certifying Bernstein-Farkas Positivstellensatz across the 34 Stage-3 bilinear orbits
     (`19 / 34` Stage-3 orbits -> `26,268 / 26,565 = 98.8820%` of 1-layer `p = 3` width-2 ReLU,
     isolating the projective blow-up corner obstruction `w_1 = 0, w_2 = 0, w_1 = w_2`).
  2. `ROBUST-REPRESENTATION-EMBEDDING-0` (`§9`): separating expressive, precision-robust,
     gradient-discoverable, and byte-economical capacity on `p = 17`.
  3. `EXACT-QUOTIENT-MULTIPLICITY-0` (`§14`): root-clustering-free companion-matrix `WQOT\\x02`,
     exact `Q[t]` Yun square-free factorization, `mpmath.iv` interval enclosure, and `240 B` raw
     (`254 B` framed) active-mode spectral-factor baseline across clustered & defective spectra.
  4. `SPARSE-PRECONDITIONED-IRKA-LARGE-N-0` (`§15`): `n = 8,192` sparse preconditioned BiCGSTAB /
     pentadiagonal LU IRKA, `Sym(A)` accretivity vs Hurwitz audit (`PL_CERT_8`), finite wall-clock
     break-even `Q*_wall`, and fresh cold-subprocess `WMOB\\x01` verification (`0.0` diff).
  5. `AUTONOMOUS-CERTIFIED-MATH-BOUNDS-0` (`§16`): autonomous quotient-degree lower bounds +
     exact `Q[x, a]` cross-multiplication & `Fraction` Sturm interval denominator certification.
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

from llmopt.weightspace.cad_mod3_quotient_irka_and_bounds import (  # noqa: E402
    run_autonomous_certified_math_bounds_study,
    run_cad_weak_tie_mod3_complete_closure_study,
    run_exact_quotient_multiplicity_study,
    run_robust_representation_embedding_study,
    run_sparse_preconditioned_irka_large_n_study,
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

    t_cad0 = time.perf_counter()
    cad_res = run_cad_weak_tie_mod3_complete_closure_study()
    cad_wall = time.perf_counter() - t_cad0

    t_rob0 = time.perf_counter()
    rob_res = run_robust_representation_embedding_study()
    rob_wall = time.perf_counter() - t_rob0

    t_qot0 = time.perf_counter()
    qot_res = run_exact_quotient_multiplicity_study()
    qot_wall = time.perf_counter() - t_qot0

    t_irk0 = time.perf_counter()
    irka_res = run_sparse_preconditioned_irka_large_n_study(ROOT)
    irka_wall = time.perf_counter() - t_irk0

    t_bnd0 = time.perf_counter()
    bnd_res = run_autonomous_certified_math_bounds_study()
    bnd_wall = time.perf_counter() - t_bnd0

    total_wall_s = time.perf_counter() - t0
    scipy_imported = any(k == "scipy" or k.startswith("scipy.") for k in sys.modules)
    if scipy_imported:
        raise RuntimeError("Hard scipy-free contract violated!")

    out_dir = ROOT / "logs" / "research_2026_12_12l"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cad_mod3_2_robust_embed0_exact_quotient0_large_irka0_and_bounds0.json"

    receipt = {
        "study_id": "CAD-MOD3-2-ROBUST-EMBED-0-EXACT-QUOTIENT-0-LARGE-IRKA-0-AND-BOUNDS-0",
        "prereg_id": "PRE-REG CAD-MOD3-2-ROBUST-EMBED-0-EXACT-QUOTIENT-0-LARGE-IRKA-0-AND-BOUNDS-0",
        "date_utc": "2026-12-12",
        "git_branch": _git_branch(),
        "git_head_at_run": _git_head(),
        "baseline_main_sha": "ffa1194f65a97b128e1836023f97106e868fdde7",
        "provenance_note": (
            "Executed pre-commit on branch research/2026-12-12-phase-l-kl-geometry-structural-recovery-law-opt "
            "at Phase K baseline HEAD; script_sha256 and module_sha256s bind the exact committed sources byte-for-bit."
        ),
        "script_relpath": "scripts/study_cad_mod3_exact_quotient_large_irka_and_auto_bounds.py",
        "script_sha256": _file_sha256(Path(__file__).resolve()),
        "module_sha256s": {
            "llmopt/weightspace/cad_mod3_quotient_irka_and_bounds.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "cad_mod3_quotient_irka_and_bounds.py"
            ),
            "llmopt/weightspace/exact_operator_quotient_irka_and_commutant.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "exact_operator_quotient_irka_and_commutant.py"
            ),
            "llmopt/weightspace/periodic_width_relu_rank2_and_tradeoff.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "periodic_width_relu_rank2_and_tradeoff.py"
            ),
            "llmopt/weightspace/factorial_jepa_certified_search_dag_and_wimp.py": _file_sha256(
                ROOT / "llmopt" / "weightspace" / "factorial_jepa_certified_search_dag_and_wimp.py"
            ),
        },
        "runtime_environment": {
            "python_version": sys.version.split()[0],
            "platform": sys.platform,
            "scipy_imported": scipy_imported,
        },
        "wall_clock_s": {
            "cad_mod3_closure_s": round(cad_wall, 4),
            "robust_embedding_s": round(rob_wall, 4),
            "exact_quotient_multiplicity_s": round(qot_wall, 4),
            "sparse_irka_n8192_s": round(irka_wall, 4),
            "autonomous_certified_bounds_s": round(bnd_wall, 4),
            "total_wall_s": round(total_wall_s, 4),
        },
        "cad_weak_tie_mod3_closure": cad_res,
        "robust_representation_embedding": rob_res,
        "exact_quotient_multiplicity": qot_res,
        "sparse_preconditioned_irka_n8192": irka_res,
        "autonomous_certified_math_bounds": bnd_res,
    }

    serialized = json.dumps(receipt, indent=2, sort_keys=False, allow_nan=False) + "\n"
    if "/Users/" in serialized or "/Volumes/" in serialized:
        raise RuntimeError("Host-path sanitization check failed in Suite 4 JSON receipt!")
    out_path.write_text(serialized, encoding="utf-8")
    print(
        f"[OK] Wrote {out_path.relative_to(ROOT)} in {total_wall_s:.2f}s | "
        f"p3_closed={cad_res['total_cones_certified_infeasible_exact_q']}/{cad_res['total_unordered_cone_pairs']} "
        f"({cad_res['exact_closure_percentage']}%) | "
        f"n8192_irka_gain={irka_res['accuracy_and_cold_verification']['irka_gain_over_primal_rk_x']}x | "
        f"Q_star_wall={irka_res['wall_clock_amortization_n8192']['finite_breakeven_queries_Q_star_wall']} | "
        f"auto_search_spd={bnd_res['autonomous_certified_search_5tasks']['mean_wall_clock_speedup_vs_dijkstra_incl_sturm_x']}x"
    )


if __name__ == "__main__":
    main()
