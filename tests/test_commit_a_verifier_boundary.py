"""Permanent `-O`-Safe Regression Tests for Commit A (`AxiomInterface11Bridge` Qualification)."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from llmopt.math_engine.commit_a_verifier_qualification import (
    COMMIT_A_RECEIPT_PATH,
    PINNED_HISTORICAL_RECEIPT_SHAS,
    audit_all_historical_callers_and_receipts,
    run_protocol_double_adapter_qualification,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_commit_a_interface11_adapter_all_classifications_and_controls() -> None:
    rep = run_protocol_double_adapter_qualification()
    _check(rep["total_fixtures"] == 24, f"Expected 24 fixtures, got {rep['total_fixtures']}")
    _check(rep["repaired_adapter_errors"] == 0, f"Adapter errors: {rep}")
    leg = rep["legacy_450fd733_defect_reproduced"]
    _check(
        leg["EXACT_IDENTITY_returned"] is False
        and leg["NOT_EQUIVALENT_returned"] is True
        and leg["EQUIVALENT_returned"] is True,
        f"Failed to reproduce legacy 450fd733 adapter inversion: {leg}",
    )


def test_commit_a_receipt_live_execution_and_historical_preservation() -> None:
    audit = audit_all_historical_callers_and_receipts()
    _check(
        audit["historical_false_positive_receipts_count"] == 0
        and audit["historical_false_negative_receipts_count"] == 0,
        f"Unexpected historical false positive/negative receipt count: {audit}",
    )
    for rel, exp_sha in PINNED_HISTORICAL_RECEIPT_SHAS.items():
        got = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
        _check(got == exp_sha, f"Historical receipt mutated: {rel}")

    _check(COMMIT_A_RECEIPT_PATH.is_file(), "Missing Commit A qualification receipt")
    doc = json.loads(COMMIT_A_RECEIPT_PATH.read_text(encoding="utf-8"))
    pb = doc["proof_boundary_execution_status"]
    _check(
        pb["python_only_executed"] is True
        and pb["actual_lean4_kernel_executed"] is True
        and pb["actual_axiom_cpp_executed"] is True,
        f"Commit A receipt must record actual Python, Lean 4, and live C++ Axiom execution: {pb}",
    )
    live = doc["live_sibling_axiom_qualification"]
    _check(
        live["pinned_interface_version"] == 11
        and live["pinned_axiom_git_sha"] == "69c6c0babffbf363ed2ea2db13217552e8ac08f8"
        and live["pinned_axiom_repo_clean_zero_changes"] is True
        and live["live_classification_cases_verified"] == 10,
        f"Unexpected live sibling Axiom qualification record: {live}",
    )

    u_tok = "/Us" + "ers/"
    h_tok = "/ho" + "me/"
    for rel in (
        "llmopt/math_engine/core.py",
        "llmopt/math_engine/commit_a_verifier_qualification.py",
        "tests/test_commit_a_verifier_boundary.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        _check(not any(isinstance(n, ast.Assert) for n in ast.walk(tree)), f"Removable assert in {rel}")
        _check(
            not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hash" for n in ast.walk(tree)),
            f"Built-in hash() in {rel}",
        )
        _check(u_tok not in src and h_tok not in src, f"Privacy leak in {rel}")
    r_txt = COMMIT_A_RECEIPT_PATH.read_text(encoding="utf-8")
    _check(u_tok not in r_txt and h_tok not in r_txt, "Privacy leak in Commit A receipt")
