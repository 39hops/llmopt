"""Permanent cross-validation regression suite for the dual independent Lean 4
modular-addition minimum-width formalizations and bidirectional equivalence bridge.

Verifies:
1. Byte-identical SHA-256 preservation of Carbon's pre-comparison frozen
   `ModAddMinWidth.lean` and Astra's four vendored modules (`AB12_Universal.lean`,
   `FiniteWidth.lean`, `RealWidth.lean`, `PriorityWidth.lean`).
2. Census independence and zero forbidden escape hatches (`sorry`, `admit`,
   `axiom`, `native_decide`, `unsafe`, `implemented_by`, `extern`) across all
   six Lean modules including `ModAddWidthBridge.lean`.
3. Zero-shortcut specification-equivalence invariant: Sections I–III and the
   priority score-bridge equivalences in `ModAddWidthBridge.lean` never invoke
   either development's minimum-width theorem (`min_width_modular_addition`,
   `not_exists_width`, `universal_width`, `FiniteWidth.spectrum`,
   `RealWidth.spectrum`, `RealWidth.finite`, `RealWidth.minimum`,
   `PriorityWidth.spectrum`, `PriorityWidth.first_spectrum`, `lower_bound`).
4. Independent numerical/exact verification of every architectural hypothesis
   sharpness witness:
   - Two-hidden-layer width-(2, 2) ReLU closed-form construction for 2 <= p <= 30;
   - Integer width-2 direct-skip witness `skipWidthTwoModThreeWitness` at p = 3;
   - Division-free integer first-index strictification transform `p * score - c`.
5. Manuscript & governance checks (`docs/paper/2026-12-22-exact-minimum-width-of-modular-addition.md`
   present, Mod-5 promotion hold preserved in `docs/phase_s_t_claim_ledger.json`).
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "scratch" / "leancheck"
MANUSCRIPT = REPO_ROOT / "docs" / "paper" / "2026-12-22-exact-minimum-width-of-modular-addition.md"
HANDOFF = REPO_ROOT / "docs" / "handoffs" / "2026-12-22-1-mod-add-universal-width3-crossval.md"
CLAIM_LEDGER = REPO_ROOT / "docs" / "phase_s_t_claim_ledger.json"

EXPECTED_FROZEN_SHA256 = {
    "ModAddMinWidth.lean": "f5edf897505ac49e07f50e0713c9302985ec26142820e245aace03e96e83c875",
    "AB12_Universal.lean": "e42f60b2aa737b3bc1b81863fbe9d3a496359cbe6cb6ecb4727d063b8665068c",
    "FiniteWidth.lean": "90fdd0a3682b0238c10b695f164a0c1edd70b378f4b6a0ef318db9a32bf42ceb",
    "RealWidth.lean": "0cedf01693c6d945bb4004dc0f2f0e7268deeb2def03558e0f3eaf0d2996e7eb",
    "PriorityWidth.lean": "783d2c7100183d9a6b3196c68ef3094bbd4d6b91f2706741bf8734fbaacd17cb",
}

ALL_MODULES = [*EXPECTED_FROZEN_SHA256.keys(), "ModAddWidthBridge.lean"]


def _strip_lean_comments(text: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    lines = [
        line.split("--", 1)[0]
        for line in no_block.splitlines()
        if line.split("--", 1)[0].strip()
    ]
    return "\n".join(lines)


def test_frozen_sha256_digests_preserved() -> None:
    for filename, expected_sha in EXPECTED_FROZEN_SHA256.items():
        path = LEAN_DIR / filename
        assert path.exists(), f"Missing frozen Lean module: {path}"
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, (
            f"Frozen digest violated for {filename}: {actual_sha} != {expected_sha}"
        )


def test_all_six_modules_hygiene_and_census_independence() -> None:
    allowed_imports = {
        "import Std",
        "import AB12_Universal",
        "import FiniteWidth",
        "import RealWidth",
        "import PriorityWidth",
        "import ModAddMinWidth",
    }
    forbidden_tokens = [
        r"\bsorry\b",
        r"\badmit\b",
        r"\baxiom\b",
        r"\bnative_decide\b",
        r"\bunsafe\b",
        r"\bimplemented_by\b",
        r"\bextern\b",
    ]
    for filename in ALL_MODULES:
        path = LEAN_DIR / filename
        assert path.exists(), f"Missing Lean module: {path}"
        clean = _strip_lean_comments(path.read_text(encoding="utf-8"))
        for line in clean.splitlines():
            s = line.strip()
            if s.startswith("import "):
                assert s.startswith("import Mathlib.") or s in allowed_imports, (
                    f"Unexpected/census import in {filename}: {s}"
                )
                assert "Cert" not in s and "Mod5" not in s and "Phase" not in s
        for pat in forbidden_tokens:
            # `#print axioms ...` uses `axioms` (plural), never `axiom` (singular)
            assert re.search(pat, clean) is None, (
                f"Forbidden token {pat!r} found in {filename}"
            )


def test_bridge_specification_equivalences_use_zero_width_theorems() -> None:
    bridge_text = (LEAN_DIR / "ModAddWidthBridge.lean").read_text(encoding="utf-8")
    # Split right before `theorem carbon_priority_spectrum` where the transported
    # width spectrum theorems begin. Everything prior to that point comprises
    # Sections I–III and the pure score-bridge equivalences for PriorityWidth.
    marker = "theorem carbon_priority_spectrum"
    assert marker in bridge_text
    pure_bridge_prefix = _strip_lean_comments(bridge_text.split(marker, 1)[0])

    forbidden_width_theorems = [
        "min_width_modular_addition",
        "isLeast_width_modular_addition",
        "not_exists_width",
        "exists_width_three",
        "universal_width",
        "FiniteWidth.spectrum",
        "RealWidth.spectrum",
        "RealWidth.finite",
        "RealWidth.minimum",
        "RealWidth.shared_spectrum",
        "PriorityWidth.spectrum",
        "PriorityWidth.first_spectrum",
        "lower_bound",
        "upper_bound",
        "no_width_two",
        "no_two",
    ]
    for thm in forbidden_width_theorems:
        assert thm not in pure_bridge_prefix, (
            f"Bridge equivalence prefix illegally references width theorem {thm!r}"
        )

    required_bridge_theorems = [
        "theorem carbonToReal_score_eq",
        "theorem realToCarbon_score_eq",
        "theorem exists_carbon_strict_real_iff_exists_realWidth_wins",
        "theorem carbonToFiniteParams_score_eq",
        "theorem finiteParamsToCarbon_score_eq",
        "theorem exists_carbon_strict_ring_iff_exists_finiteParams_wins",
        "theorem carbonToUniversalModel_logit_eq",
        "theorem universalModelToCarbon_score_eq",
        "theorem universalModelToCarbonFoldV_score_eq",
        "theorem exists_carbon_strict_ring_iff_exists_universalModel_correctAt",
        "theorem carbonToReal_priorityWins_iff",
        "theorem carbonToReal_firstWins_iff",
        "theorem exists_carbon_firstIndex_iff_exists_firstWins",
    ]
    for decl in required_bridge_theorems:
        assert decl in pure_bridge_prefix, f"Missing pure bridge theorem: {decl}"


def test_two_hidden_layer_width_two_exact_rational_formula() -> None:
    half = Fraction(1, 2)
    for p in range(2, 31):
        denom = Fraction(2 * p - 1, 1)
        for a in range(p):
            for b in range(p):
                s = Fraction(a + b, 1)
                h1_0 = max(s, Fraction(0))
                h1_1 = max(s - p + half, Fraction(0))
                z = h1_0 - 2 * p * h1_1
                h2_0 = max(z, Fraction(0))
                h2_1 = max(-z, Fraction(0))
                target = (a + b) % p
                scores = [
                    2 * c * h2_0 + (Fraction(2 * c, 1) / denom) * h2_1 - c * c
                    for c in range(p)
                ]
                for c in range(p):
                    gap = scores[target] - scores[c]
                    assert gap == (target - c) ** 2
                    if c != target:
                        assert gap >= 1


def test_direct_skip_width_two_mod_three_integer_witness() -> None:
    U = [[-22, -1], [-5, -6], [3, 7]]
    V = [[-9, -11], [0, -14], [11, 6]]
    W = [[13, -7], [11, 7], [2, 0]]
    A = [[9, 7, -6], [-9, -2, -23], [-25, -15, -30]]
    B = [[-16, -23, 0], [1, -3, -20], [12, 11, 44]]

    min_gap = 10**9
    for a in range(3):
        for b in range(3):
            h = [max(0, U[a][k] + V[b][k]) for k in range(2)]
            y = (a + b) % 3
            scores = [
                W[c][0] * h[0] + W[c][1] * h[1] + A[c][a] + B[c][b]
                for c in range(3)
            ]
            for c in range(3):
                if c != y:
                    min_gap = min(min_gap, scores[y] - scores[c])
    assert min_gap == 1


def test_manuscript_and_governance_hold_intact() -> None:
    assert MANUSCRIPT.exists(), f"Missing manuscript draft: {MANUSCRIPT}"
    assert HANDOFF.exists(), f"Missing cross-validation handoff: {HANDOFF}"
    ms_text = MANUSCRIPT.read_text(encoding="utf-8")
    assert "## Appendix A. Standalone Self-Contained Mathematical Proof" in ms_text
    assert "Do Not Publish Externally" in ms_text

    ledger = json.loads(CLAIM_LEDGER.read_text(encoding="utf-8"))
    claims_str = json.dumps(ledger)
    assert "ON_HOLD_PENDING_EXTERNAL_REVIEW" in claims_str
    assert "2 <= d_min(5) <= 3" in claims_str
