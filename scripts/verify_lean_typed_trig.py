"""Independent Lean 4 kernel qualification for opt-in typed Mathlib Real trig mode.

Evaluates `axiom_sym.to_lean(..., mode="mathlib_real_trig")` against `leanprover/lean4:v4.33.0-rc2`
and `Mathlib.Analysis.Complex.Trigonometric`:
  1. Target certificates `e6026`, `m6029`, `e25994`, `e70190` in both default
     `"algebraic"` mode (expected rejected) and `"mathlib_real_trig"` mode (expected accepted).
  2. Five mathematical and semantic negative controls (including `tan(x)*cos(x) = sin(x)`
     without syntactic `/cos(x)`, exposing Lean's totalized `a / 0 = 0` semantics at `x = pi/2`).
  3. Complete 21,914-certificate `scratch/lean_real_corpus/parity_certs_v2.jsonl` qualification.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "scratch" / "lean_real_corpus" / "parity_certs_v2.jsonl"
LEANCHECK_DIR = ROOT / "scratch" / "leancheck"
OUT_JSON = ROOT / "logs" / "research_2026_12_03" / "lean_typed_trig_verification.json"

LEAN_HEADER = (
    "import Mathlib.Tactic.Ring\n"
    "import Mathlib.Data.Real.Basic\n"
    "import Mathlib.Analysis.Complex.Trigonometric\n"
    "set_option linter.unusedVariables false\n"
    "set_option linter.unusedSimpArgs false\n\n"
)

TARGET_IDS = ("e6026", "m6029", "e25994", "e70190")


def _find_lake() -> str:
    env_lake = os.environ.get("LAKE_BIN")
    if env_lake:
        return env_lake
    tc = (LEANCHECK_DIR / "lean-toolchain").read_text().strip()
    slug = tc.replace("/", "--").replace(":", "---")
    cand = Path.home() / ".elan" / "toolchains" / slug / "bin" / "lake"
    if cand.exists():
        return str(cand)
    return "lake"


def _load_axiom_sym():
    ax_dir = os.environ.get("AXIOM_BUILD_DIR")
    if ax_dir:
        sys.path.insert(0, ax_dir)
    else:
        sibling = ROOT.parent / "axiom" / "build-rel"
        if sibling.exists():
            sys.path.insert(0, str(sibling))
    import axiom_sym  # type: ignore

    return axiom_sym


def _run_lean_source(lake_bin: str, content: str, timeout_s: float = 120.0) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".lean", dir=str(LEANCHECK_DIR), delete=False
    ) as tf:
        tf.write(content)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [lake_bin, "env", "lean", str(tmp_path)],
            cwd=str(LEANCHECK_DIR),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        out = out.replace(str(LEANCHECK_DIR), "scratch/leancheck")
        out = out.replace(str(ROOT), ".")
        return (proc.returncode == 0, out)
    finally:
        tmp_path.unlink(missing_ok=True)


def _verify_batch(
    lake_bin: str, batch: list[tuple[str, str]]
) -> tuple[list[str], list[tuple[str, str, str]]]:
    body = LEAN_HEADER + "\n\n".join(stmt for _, stmt in batch) + "\n"
    ok, _ = _run_lean_source(lake_bin, body, timeout_s=180.0)
    if ok:
        return ([rid for rid, _ in batch], [])

    accepted: list[str] = []
    failed: list[tuple[str, str, str]] = []
    for rid, stmt in batch:
        ok1, msg1 = _run_lean_source(lake_bin, LEAN_HEADER + stmt + "\n", timeout_s=60.0)
        if ok1:
            accepted.append(rid)
        else:
            failed.append((rid, stmt, msg1[:500]))
    return (accepted, failed)


def main() -> int:
    t0 = time.perf_counter()
    lake_bin = _find_lake()
    ax = _load_axiom_sym()

    rows = [json.loads(line) for line in CORPUS.read_text().splitlines() if line.strip()]
    by_id = {r["id"]: r for r in rows}

    # 1. Verify the 4 target trig rows in both modes.
    target_results: dict[str, dict] = {}
    for tid in TARGET_IDS:
        r = by_id[tid]
        c_alg = ax.to_lean(r["lhs"], r["rhs"], "x", "algebraic")
        c_trig = ax.to_lean(r["lhs"], r["rhs"], "x", "mathlib_real_trig")
        ok_alg, err_alg = _run_lean_source(lake_bin, LEAN_HEADER + c_alg.statement + "\n")
        ok_trig, err_trig = _run_lean_source(lake_bin, LEAN_HEADER + c_trig.statement + "\n")
        target_results[tid] = {
            "lhs": r["lhs"],
            "rhs": r["rhs"],
            "algebraic_mode": {
                "eligible": c_alg.eligible,
                "statement": c_alg.statement,
                "kernel_accepted": ok_alg,
            },
            "mathlib_real_trig_mode": {
                "eligible": c_trig.eligible,
                "statement": c_trig.statement,
                "atoms": dict(c_trig.atoms),
                "kernel_accepted": ok_trig,
                "error": "" if ok_trig else err_trig[:400],
            },
        }

    # 2. Verify 5 mathematical & totalized-division negative controls.
    neg_specs = [
        ("neg1_swapped_tan_ratio", "tan(x)", "cos(x)/sin(x)", True, False),
        ("neg2_false_linear_trig", "sin(x) + cos(x)", "1", True, False),
        (
            "neg3_totalized_pole_tan_mul_cos_no_cos_hyp",
            "tan(x)*cos(x)",
            "sin(x)",
            True,
            False,
        ),
        ("neg4_literal_zero_denom", "sin(x)/0", "0", False, False),
        ("neg5_ring_level_sqrt", "sqrt(x)*sqrt(x)", "x", False, False),
    ]
    negative_controls: dict[str, dict] = {}
    for name, lhs_s, rhs_s, exp_elig, exp_accept in neg_specs:
        c = ax.to_lean(lhs_s, rhs_s, "x", "mathlib_real_trig")
        if c.eligible:
            ok, msg = _run_lean_source(lake_bin, LEAN_HEADER + c.statement + "\n")
        else:
            ok, msg = False, "ineligible_fenced"
        negative_controls[name] = {
            "lhs": lhs_s,
            "rhs": rhs_s,
            "eligible": c.eligible,
            "expected_eligible": exp_elig,
            "statement": c.statement,
            "kernel_accepted": ok,
            "expected_accepted": exp_accept,
            "control_passed": (c.eligible == exp_elig and ok == exp_accept),
            "diagnostic": msg[:240],
        }

    # 3. Full 21,914-row corpus verification in mathlib_real_trig mode.
    emitted: list[tuple[str, str]] = []
    ineligible_ids: list[str] = []
    tactic_counts = {
        "rfl": 0,
        "ring": 0,
        "ring_nf": 0,
        "div_clear_simp_ring_nf": 0,
        "tan_unfold_div_clear_simp_ring_nf": 0,
    }
    sorry_or_axiom_violations = 0

    for r in rows:
        c = ax.to_lean(r["lhs"], r["rhs"], "x", "mathlib_real_trig")
        if not c.eligible:
            ineligible_ids.append(r["id"])
            continue
        if "sorry" in c.statement or "\naxiom " in c.statement:
            sorry_or_axiom_violations += 1
        if c.tactic == "rfl":
            tactic_counts["rfl"] += 1
        elif c.tactic == "ring":
            tactic_counts["ring"] += 1
        elif c.tactic == "ring_nf":
            tactic_counts["ring_nf"] += 1
        elif "Real.tan_eq_sin_div_cos" in c.tactic:
            tactic_counts["tan_unfold_div_clear_simp_ring_nf"] += 1
        else:
            tactic_counts["div_clear_simp_ring_nf"] += 1
        emitted.append((r["id"], c.statement))

    batch_size = 250
    batches = [emitted[i : i + batch_size] for i in range(0, len(emitted), batch_size)]
    accepted_total = 0
    failures: dict[str, dict] = {}

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_verify_batch, lake_bin, b) for b in batches]
        for fut in as_completed(futs):
            acc, fail = fut.result()
            accepted_total += len(acc)
            for rid, stmt, err in fail:
                failures[rid] = {"statement": stmt, "error": err}

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "experiment": "LEAN-TYPED-TRIG-0",
        "corpus": "scratch/lean_real_corpus/parity_certs_v2.jsonl",
        "lean_version": (LEANCHECK_DIR / "lean-toolchain").read_text().strip(),
        "mathlib_module": "Mathlib.Analysis.Complex.Trigonometric",
        "axiom_git_sha": getattr(ax, "GIT_SHA", "unknown"),
        "elapsed_sec": elapsed,
        "total_rows": len(rows),
        "eligible_rows": len(emitted),
        "ineligible_rows": len(ineligible_ids),
        "sorry_or_axiom_violations": sorry_or_axiom_violations,
        "tactic_breakdown": tactic_counts,
        "kernel_accepted": accepted_total,
        "kernel_failed": len(failures),
        "acceptance_rate": round(accepted_total / max(len(rows), 1), 6),
        "target_4_trig_certificates": target_results,
        "negative_controls": negative_controls,
        "all_negative_controls_passed": all(
            v["control_passed"] for v in negative_controls.values()
        ),
        "remaining_failures": failures,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {
                "accepted": accepted_total,
                "total": len(rows),
                "failed": len(failures),
                "all_targets_ok": all(
                    v["mathlib_real_trig_mode"]["kernel_accepted"]
                    and not v["algebraic_mode"]["kernel_accepted"]
                    for v in target_results.values()
                ),
                "all_neg_controls_ok": summary["all_negative_controls_passed"],
                "elapsed_sec": elapsed,
            },
            indent=2,
        )
    )
    return 0 if (accepted_total == len(rows) and summary["all_negative_controls_passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
