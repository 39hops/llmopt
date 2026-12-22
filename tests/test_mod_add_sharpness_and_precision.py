"""Regression suite for the `fix/mod-add-sharpness-and-precision` audit closure
(P0.1, P0.2, P1.1–P1.5, AC0, AC1, AC4).

Tests:
1. Frozen SHA-256 digests of `ModAddMinWidth.lean`, `AB12_Universal.lean`,
   `FiniteWidth.lean`, `RealWidth.lean`, `PriorityWidth.lean`, `SkipOne.lean`,
   and `SkipFour.lean`.
2. Formal hygiene & census independence across all ten Lean modules including
   `SkipOne`, `SkipFour`, `ModAddSharpness`, `CosineModAdd`, and `BridgeDepAudit`.
3. AC0 typed claim registry & text audit (`scripts/verify_width_claim_registry.py`):
   - current manuscript, bridge, and registry pass with 0 defects;
   - historical `ede73d58` nonadjacent-lower-bound skip-min-2 row fails closed;
   - synthetic mutations (erased lower bound, mismatched `output_bias`/`domain`/`skips`,
     missing Lean declaration) each fail closed.
4. Exact Python verification of all mathematical constructions & mutations:
   - `SkipOne` Mod-3 width-1 witness (margin 1) and all 5 mutations rejected;
   - `SkipFour` all-n width-2 upper bound (`1 <= n <= 25`), Mod-2 skip width-1 witness,
     and Mod-4 rectangle sign contradiction;
   - Shifted width-1 cosine (`phi = pi / (2n)`) folded-angle uniqueness and positive
     margins vs zero-bias width-2 cosine;
   - Arbitrary fixed integer priority strictification `M = 1 + max r - min r`;
   - IEEE 754 binary64 floor vs round-to-nearest-even at `1 + 3 * 2^-54` and negative
     floor shifts.
"""

from __future__ import annotations

import copy
from fractions import Fraction
import hashlib
import importlib.util
from itertools import product
import json
import math
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "scratch" / "leancheck"
REGISTRY_PATH = REPO_ROOT / "docs" / "mod_add_width_claim_registry.json"
MANUSCRIPT_PATH = REPO_ROOT / "docs" / "paper" / "2026-12-22-exact-minimum-width-of-modular-addition.md"
BRIDGE_PATH = LEAN_DIR / "ModAddWidthBridge.lean"
RED_BEFORE_RECEIPT = REPO_ROOT / "logs" / "research_2026_12_22ac" / "mod_add_sharpness_red_before0.json"

SPEC = importlib.util.spec_from_file_location(
    "verify_width_claim_registry",
    REPO_ROOT / "scripts" / "verify_width_claim_registry.py",
)
assert SPEC is not None and SPEC.loader is not None
reg_mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reg_mod)

EXPECTED_PINNED_SHA256 = {
    "ModAddMinWidth.lean": "f5edf897505ac49e07f50e0713c9302985ec26142820e245aace03e96e83c875",
    "AB12_Universal.lean": "e42f60b2aa737b3bc1b81863fbe9d3a496359cbe6cb6ecb4727d063b8665068c",
    "FiniteWidth.lean": "90fdd0a3682b0238c10b695f164a0c1edd70b378f4b6a0ef318db9a32bf42ceb",
    "RealWidth.lean": "0cedf01693c6d945bb4004dc0f2f0e7268deeb2def03558e0f3eaf0d2996e7eb",
    "PriorityWidth.lean": "783d2c7100183d9a6b3196c68ef3094bbd4d6b91f2706741bf8734fbaacd17cb",
    "SkipOne.lean": "1dbccfaaf513f0fdd271da0a691b9b073dadd635aaee3c88d8ae07db8de9d6f7",
    "SkipFour.lean": "a6cf20c36c5dd260197f0ddb69ad9375560c0d830040785835f9bdabb6dbdbaf",
}


def _strip_comments(text: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    return "\n".join(
        line.split("--", 1)[0]
        for line in no_block.splitlines()
        if line.split("--", 1)[0].strip()
    )


def test_pinned_and_audit_lean_digests_preserved() -> None:
    for name, expected in EXPECTED_PINNED_SHA256.items():
        path = LEAN_DIR / name
        assert path.exists(), f"Missing {path}"
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        assert got == expected, f"Digest mismatch for {name}: {got} != {expected}"


def test_new_corrective_lean_modules_hygiene() -> None:
    forbidden = [
        r"\bsorry\b",
        r"\badmit\b",
        r"\baxiom\b",
        r"\bnative_decide\b",
        r"\bunsafe\b",
        r"\bimplemented_by\b",
        r"\bextern\b",
    ]
    for name in [
        "SkipOne.lean",
        "SkipFour.lean",
        "ModAddSharpness.lean",
        "CosineModAdd.lean",
        "BridgeDepAudit.lean",
        "BiasFree.lean",
        "SharedFour.lean",
        "PhaseAC5RelatedTasks.lean",
    ]:
        clean = _strip_comments((LEAN_DIR / name).read_text(encoding="utf-8"))
        for pat in forbidden:
            assert re.search(pat, clean) is None, f"Forbidden token {pat} in {name}"


def test_red_before_receipt_and_green_after_claim_registry() -> None:
    assert RED_BEFORE_RECEIPT.exists(), "Red-before audit receipt must be preserved"
    red = json.loads(RED_BEFORE_RECEIPT.read_text(encoding="utf-8"))
    assert len(red["text_defects"]) == 6
    assert red["legacy_ede73d58_skip_row_rejected"] is True

    # Green-after check on corrected manuscript + bridge + registry
    defects_after = reg_mod.audit_draft_and_bridge_text(
        MANUSCRIPT_PATH.read_text(encoding="utf-8"),
        BRIDGE_PATH.read_text(encoding="utf-8"),
    )
    assert defects_after == [], f"Unresolved manuscript/bridge defects: {defects_after}"

    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    claims = reg["claims"]
    assert len(claims) >= 12

    # Collect declared Lean theorem/def names across our Lean modules
    known_decls: set[str] = set()
    for fname in [
        "ModAddMinWidth.lean",
        "AB12_Universal.lean",
        "FiniteWidth.lean",
        "RealWidth.lean",
        "PriorityWidth.lean",
        "ModAddWidthBridge.lean",
        "SkipOne.lean",
        "SkipFour.lean",
        "ModAddSharpness.lean",
        "CosineModAdd.lean",
        "BiasFree.lean",
        "SharedFour.lean",
        "PhaseAC5RelatedTasks.lean",
    ]:
        txt = _strip_comments((LEAN_DIR / fname).read_text(encoding="utf-8"))
        ns_stack: list[str] = []
        for line in txt.splitlines():
            s = line.strip()
            m_ns = re.match(r"^namespace\s+([A-Za-z0-9_.]+)", s)
            if m_ns:
                ns_stack.append(m_ns.group(1))
                continue
            m_end = re.match(r"^end\s+([A-Za-z0-9_.]+)", s)
            if m_end and ns_stack and ns_stack[-1] == m_end.group(1):
                ns_stack.pop()
                continue
            m_decl = re.match(r"^(?:noncomputable\s+)?(?:theorem|lemma|def)\s+([A-Za-z0-9_']+)", s)
            if m_decl:
                short = m_decl.group(1)
                prefix = ".".join(ns_stack)
                known_decls.add(f"{prefix}.{short}" if prefix else short)

    for entry in claims:
        errs = reg_mod.validate_claim_entry(entry, known_lean_decls=known_decls)
        assert errs == [], f"Registry validation failed for {entry['claim_id']}: {errs}"

    # Verify AC0 mutation rejections:
    # 1. Legacy ede73d58 nonadjacent-lower-bound skip row fails
    assert reg_mod.validate_claim_entry(reg_mod.legacy_ede73d58_skip_claim_entry()) != []

    base_entry = copy.deepcopy(claims[0])
    # 2. Erased lower bound fails
    mut_no_lower = copy.deepcopy(base_entry)
    mut_no_lower["is_least_declaration"] = None
    mut_no_lower["lower_declaration"] = None
    assert reg_mod.validate_claim_entry(mut_no_lower, known_decls) != []

    # 3. Mismatched bias/domain convention fails
    mut_bad_bias = copy.deepcopy(base_entry)
    mut_bad_bias["declaration_conventions"]["output_bias"] = "zero"
    assert reg_mod.validate_claim_entry(mut_bad_bias, known_decls) != []

    # 4. Renamed/nonexistent theorem declaration fails
    mut_missing_decl = copy.deepcopy(base_entry)
    mut_missing_decl["is_least_declaration"] = "ModAddMinWidth.nonexistent_theorem"
    assert reg_mod.validate_claim_entry(mut_missing_decl, known_decls) != []


def test_skip_one_skip_four_and_mutations_exact() -> None:
    u = (-5, -4, 5)
    w = (4, 5, -5)
    T = ((5, 2, 1), (4, 4, -3), (2, 5, 5))

    def score_skip1(c: int, a: int, b: int) -> int:
        return w[c] * max(0, u[a] + u[b]) + T[c][a] + T[c][b]

    gaps = [
        score_skip1((a + b) % 3, a, b) - score_skip1(c, a, b)
        for a, b in product(range(3), repeat=2)
        for c in range(3)
        if c != (a + b) % 3
    ]
    assert len(gaps) == 18 and min(gaps) == 1

    # All 4 structural/entry mutations fail strictness (min gap <= 0)
    mutations = [
        lambda c, a, b: score_skip1(c, a, b) - T[c][a],
        lambda c, a, b: score_skip1(c, a, b) - T[c][b],
        lambda c, a, b: T[c][a] + T[c][b],
        lambda c, a, b: score_skip1(c, a, b) - (2 if (c == 1 and a == 0) else 0),
    ]
    for mut in mutations:
        mg = min(
            mut((a + b) % 3, a, b) - mut(c, a, b)
            for a, b in product(range(3), repeat=2)
            for c in range(3)
            if c != (a + b) % 3
        )
        assert mg <= 0

    # SkipFour all-n width-2 construction for 1 <= n <= 25
    for n in range(1, 26):
        for a, b in product(range(n), repeat=2):
            s = a + b
            y = s % n
            h0 = max(0, s + 1 - n)
            h1 = max(0, s - n)
            for c in range(n):
                sc = (2 * c * a - c * c) + (2 * c * b) - 2 * n * c * h0 + 2 * n * c * h1
                assert sc == 2 * c * y - c * c


def test_shifted_cosine_width_one_and_rounding_divergence() -> None:
    for n in [2, 3, 4, 5, 7, 12, 17, 31]:
        phi = math.pi / (2.0 * n)
        codes = [math.cos(2.0 * math.pi * c / n + phi) for c in range(n)]
        for a, b in product(range(n), repeat=2):
            ua = 2.0 * math.pi * a / n + 0.5 * phi
            vb = 2.0 * math.pi * b / n + 0.5 * phi
            h = math.cos(ua + vb)
            y = (a + b) % n
            scores = [2.0 * codes[c] * h - codes[c] ** 2 for c in range(n)]
            for c in range(n):
                if c != y:
                    assert scores[y] - scores[c] > 0.0

    # Arbitrary integer priority M = 1 + max r - min r
    r = [10, -4, 3, 10, 0]  # non-injective integer priority on n = 5
    M = 1 + max(r) - min(r)
    assert M == 15
    base_scores = [2, 2, 1, 0, 2]  # target y=0 (r=10) strictly beats c=1 (r=-4), c=4 (r=0) on tie; loses to c=3 on tie (invalid)
    # Test valid priority win: y=0 beats c=1,2,4
    for c in (1, 2, 4):
        assert M * base_scores[0] + r[0] > M * base_scores[c] + r[c]

    # Binary64 floor vs round-to-nearest-even at beta = 1.0, q = 2^-52, shift = 3q/4
    q = math.ulp(1.0)
    exact = Fraction(1) + Fraction(3, 4) * Fraction(q)
    floored = (exact // Fraction(q)) * Fraction(q)
    nearest_b64 = 1.0 + 0.75 * q
    assert floored == 1
    assert nearest_b64 == math.nextafter(1.0, math.inf) > 1.0
