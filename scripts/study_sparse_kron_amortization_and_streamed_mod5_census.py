"""Phase P Suite 6 Driver — Passive Resistor Sparse-vs-Kron Observable Amortization Benchmark
and Multi-Chunk Compiled C++23 Streamed Mod-5 `G_400` Stage-1/2/3 Survivor Census (`§§22, 24`).

Writes strict RFC-8259 JSON receipt (`scipy_imported: false`, `0` NaN/Inf literals):
  `logs/research_2026_12_15p/sparse_kron_amortization1_and_streamed_mod5_survivor_census2.json`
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

from llmopt.weightspace.sparse_kron_amortization_and_streamed_mod5_census import (  # noqa: E402
    run_sparse_kron_observable_amortization_study,
    run_streamed_mod5_stage2_3_survivor_census_study,
)

MOD_PATH = ROOT / "llmopt" / "weightspace" / "sparse_kron_amortization_and_streamed_mod5_census.py"
OUT_PATH = (
    ROOT
    / "logs"
    / "research_2026_12_15p"
    / "sparse_kron_amortization1_and_streamed_mod5_survivor_census2.json"
)


def main() -> None:
    t0 = time.perf_counter()
    sparse_kron = run_sparse_kron_observable_amortization_study()
    assert sparse_kron["large_terminal_crossover_cases_where_csr_beats_dense_kron_storage"] >= 2
    assert sparse_kron["small_terminal_multi_query_cases_where_kron_beats_sparse_cholesky_at_Q500"] >= 3

    mod5_census = run_streamed_mod5_stage2_3_survivor_census_study()
    assert mod5_census["all_329462_pointed_rank9_verified"]
    assert mod5_census["stream_accounting"]["distinct_canonical_interior_g400_orbits_screened"] == 100000
    assert mod5_census["independent_exact_python_fraction_audit"]["all_exported_stage1_witnesses_exact_over_Q"]
    assert mod5_census["constructive_biasless_d3_upper_bound_verification"]["biasless_width3_exact_25_of_25"]

    scipy_imported = any(name == "scipy" or name.startswith("scipy.") for name in sys.modules)
    assert not scipy_imported, "scipy forbidden in Phase P!"
    wall_s = time.perf_counter() - t0

    receipt = {
        "study_id": "PHASE-P-SUITE-6-SPARSE-KRON-OBSERVABLE-AMORTIZATION-AND-STREAMED-MOD5-CENSUS",
        "date": "2026-12-15",
        "baseline_llmopt_sha": "183dca441e6a030dd6491d89eeca35a9de0aea80",
        "baseline_axiom_sha": "69c6c0babffbf363ed2ea2db13217552e8ac08f8",
        "source_module": "llmopt/weightspace/sparse_kron_amortization_and_streamed_mod5_census.py",
        "source_module_sha256": hashlib.sha256(MOD_PATH.read_bytes()).hexdigest(),
        "driver_script": "scripts/study_sparse_kron_amortization_and_streamed_mod5_census.py",
        "scipy_imported": scipy_imported,
        "wall_time_seconds": round(wall_s, 4),
        "sparse_kron_observable_amortization_1": sparse_kron,
        "streamed_mod5_stage2_3_survivor_census_2": mod5_census,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(receipt, indent=2, sort_keys=False, allow_nan=False)
    _ = json.loads(
        rendered,
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Forbidden non-RFC8259 literal: {c}")),
    )
    OUT_PATH.write_text(rendered + "\n", encoding="utf-8")
    print(
        f"[OK] Suite P6 complete in {wall_s:.4f}s -> {OUT_PATH.relative_to(ROOT)} "
        f"(Mod-5 100k orbits: {mod5_census['stage1_and_stage2_results']['stage1_closure_rate_pct']:.2f}% Stage-1 closed)"
    )


if __name__ == "__main__":
    main()
