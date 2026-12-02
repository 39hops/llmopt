"""Verify the Lean 4 proof fixture for the remaining parity_certs_v2 tactic
limitations (`ResidueTacticProof.lean`) compiles with zero `sorry` when the
local Lean 4.33.0-rc2 + Ring/FieldSimp cache is present (skipped on CI)."""
from __future__ import annotations

import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
LEAN_DIR = ROOT / "scratch" / "leancheck"
FILE = LEAN_DIR / "ResidueTacticProof.lean"
TOOLCHAIN_LAKE = (
    pathlib.Path.home()
    / ".elan"
    / "toolchains"
    / "leanprover--lean4---v4.33.0-rc2"
    / "bin"
    / "lake"
)
RING_OLEAN = (
    LEAN_DIR
    / ".lake"
    / "packages"
    / "mathlib"
    / ".lake"
    / "build"
    / "lib"
    / "lean"
    / "Mathlib"
    / "Tactic"
    / "Ring.olean"
)


def test_residue_tactic_proof_has_no_sorry():
    body = FILE.read_text().split("namespace ResidueTacticProof", 1)[1]
    assert "sorry" not in body


@pytest.mark.skipif(
    not TOOLCHAIN_LAKE.exists() or not RING_OLEAN.exists(),
    reason="Lean v4.33.0-rc2 toolchain or Ring/FieldSimp build cache absent",
)
def test_residue_tactic_proof_compiles_in_lean_kernel():
    r = subprocess.run(
        [str(TOOLCHAIN_LAKE), "--dir", str(LEAN_DIR), "env", "lean", str(FILE)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "error" not in r.stdout + r.stderr
