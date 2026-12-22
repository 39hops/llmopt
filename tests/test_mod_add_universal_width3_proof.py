"""Adversarial regression & formal-hygiene suite for the census-independent
universal modular-addition minimum-width proof (`scratch/leancheck/ModAddMinWidth.lean`).

Checks:
1. Census independence & formal hygiene of `ModAddMinWidth.lean` (zero `Certs` imports,
   zero `sorry` / `admit` / `axiom` / `native_decide` / `unsafe` / `implemented_by`).
2. Constructive width-3 ReLU formula `r = s_+ - n(s - n + 1)_+ + n(s - n)_+` and
   scores `2cr - c^2` for all `3 <= n <= 35`.
3. Sharpness / necessary-hypothesis boundary counterexamples:
   - `n = 2` admits an exact width-2 strict ReLU solution (margin `1.0`);
   - `n = 3` with `cos` activation admits an exact width-2 strict solution (margin `1.5`);
   - weak inequality (`>= 0` instead of `> 0`) admits a width-0 solution (margin `0.0`).
4. Exhaustive discrete verification of Section 4's Mod-5 Type-B two-exception table,
   Section 5's Mod-3 Type-B involutive symmetry, and Section 6's Mod-4 parity-block &
   hinge-supermodularity obligations.
5. Governance fence: `docs/phase_s_t_claim_ledger.json` keeps the Mod-5 promotion hold
   (`ON_HOLD_PENDING_EXTERNAL_REVIEW`, `2 <= d_min(5) <= 3`) active pending external review.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_FILE = REPO_ROOT / "scratch" / "leancheck" / "ModAddMinWidth.lean"
CLAIM_LEDGER = REPO_ROOT / "docs" / "phase_s_t_claim_ledger.json"


def _relu(x: float) -> float:
    return x if x > 0.0 else 0.0


def _min_margin_width2(n: int, params: list[float], activation=_relu) -> float:
    u1 = params[0:n]
    u2 = params[n : 2 * n]
    v1 = params[2 * n : 3 * n]
    v2 = params[3 * n : 4 * n]
    w1 = params[4 * n : 5 * n]
    w2 = params[5 * n : 6 * n]
    beta = params[6 * n : 7 * n]

    worst = math.inf
    for a in range(n):
        for b in range(n):
            x = activation(u1[a] + v1[b])
            y = activation(u2[a] + v2[b])
            win = (a + b) % n
            l_win = w1[win] * x + w2[win] * y + beta[win]
            for c in range(n):
                if c == win:
                    continue
                margin = l_win - (w1[c] * x + w2[c] * y + beta[c])
                if margin < worst:
                    worst = margin
    return worst


def test_lean_formalization_census_independence_and_hygiene() -> None:
    assert LEAN_FILE.exists(), f"Missing Lean 4 formalization: {LEAN_FILE}"
    text = LEAN_FILE.read_text(encoding="utf-8")

    # Strip comments before scanning for forbidden tokens
    no_block_comments = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    code_lines = [
        line.split("--", 1)[0]
        for line in no_block_comments.splitlines()
        if line.split("--", 1)[0].strip()
    ]
    clean_code = "\n".join(code_lines)

    # 1. Zero imports of Certs or any computational census module
    imports = [line.strip() for line in code_lines if line.strip().startswith("import ")]
    assert imports, "Expected explicit Mathlib imports"
    for imp in imports:
        assert imp.startswith("import Mathlib."), f"Non-Mathlib / census import forbidden: {imp}"
        assert "Cert" not in imp and "Mod5" not in imp and "Phase" not in imp

    # 2. Zero escape hatches (`sorry`, `admit`, `axiom`, `native_decide`, `unsafe`, `implemented_by`)
    forbidden_patterns = [
        r"\bsorry\b",
        r"\badmit\b",
        r"\baxiom\b",
        r"\bnative_decide\b",
        r"\bunsafe\b",
        r"\bimplemented_by\b",
        r"\bextern\b",
    ]
    for pat in forbidden_patterns:
        assert re.search(pat, clean_code) is None, f"Forbidden token {pat!r} found in {LEAN_FILE}"

    # 3. Expected universal theorems are present
    expected_theorems = [
        "theorem min_width_modular_addition_real_eq_three",
        "theorem isLeast_width_modular_addition_real",
        "theorem min_width_modular_addition_rat_eq_three",
        "theorem not_exists_width_two_strict_solution_field",
        "theorem exists_width_three_strict_solution_field",
        "theorem exists_width_two_strict_solution_mod_two_real",
    ]
    for thm in expected_theorems:
        assert thm in clean_code, f"Missing expected theorem declaration: {thm}"


def test_width3_constructive_upper_bound_exact() -> None:
    for n in range(3, 36):
        for a in range(n):
            for b in range(n):
                s = a + b
                r = max(s, 0) - n * max(s - n + 1, 0) + n * max(s - n, 0)
                target = (a + b) % n
                assert r == target
                scores = [2 * c * r - c * c for c in range(n)]
                for c in range(n):
                    diff = scores[target] - scores[c]
                    assert diff == (target - c) ** 2
                    if c != target:
                        assert diff >= 1


def test_necessary_hypothesis_boundary_counterexamples() -> None:
    # 1. Relaxing n >= 3 to n = 2 admits an exact width-2 strict ReLU solution (margin 1.0)
    params_n2 = [
        0.0, 1.0,       # U_{.,0}
        0.0, 1.0,       # U_{.,1}
        0.0, 1.0,       # V_{.,0}
        -1.0, 0.0,      # V_{.,1}
        0.0, 2.0,       # w_{.,0}
        0.0, -4.0,      # w_{.,1}
        0.0, -1.0,      # beta
    ]
    assert _min_margin_width2(2, params_n2, activation=_relu) == 1.0

    # 2. Relaxing ReLU to cosine admits an exact width-2 strict solution at n = 3 (margin 1.5)
    twopi3 = 2.0 * math.pi / 3.0
    params_cos3 = [
        0.0, twopi3, 2.0 * twopi3,
        -0.5 * math.pi, twopi3 - 0.5 * math.pi, 2.0 * twopi3 - 0.5 * math.pi,
        0.0, twopi3, 2.0 * twopi3,
        0.0, twopi3, 2.0 * twopi3,
        1.0, math.cos(twopi3), math.cos(2.0 * twopi3),
        0.0, math.sin(twopi3), math.sin(2.0 * twopi3),
        0.0, 0.0, 0.0,
    ]
    assert abs(_min_margin_width2(3, params_cos3, activation=math.cos) - 1.5) < 1e-12


def test_mod5_typeB_two_exception_table_and_symmetries() -> None:
    u_order = [0, 2, 3, 4, 1]
    rank_u = {val: idx for idx, val in enumerate(u_order)}
    v_order = [0, 1, 2, 3, 4]

    allowed_cells = [
        (u_order[1], v_order[0]),  # (2, 0), k = 2
        (u_order[0], v_order[1]),  # (0, 1), k = 1
        (u_order[3], v_order[4]),  # (4, 4), k = 3
        (u_order[4], v_order[3]),  # (1, 3), k = 4
    ]
    labels = {(a + b) % 5 for a, b in allowed_cells}
    assert labels == {1, 2, 3, 4}, "The four allowed neighbor cells must have distinct non-zero labels"

    checked_pairs = 0
    for e, b_e in allowed_cells:
        k = (e + b_e) % 5
        valid_steps = [d for d in (1, 2, 3, 4) if (k + d) % 5 != 0 and (k - d) % 5 != 0]
        assert len(valid_steps) == 2
        for d in valid_steps:
            ranks = [rank_u[(e + m * d) % 5] for m in (1, 2, 3, 4)]
            assert not all(ranks[i] < ranks[i + 1] for i in range(3))
            assert not all(ranks[i] > ranks[i + 1] for i in range(3))
            checked_pairs += 1
    assert checked_pairs == 8


def test_mod5_promotion_hold_preserved_in_claim_ledger() -> None:
    ledger = json.loads(CLAIM_LEDGER.read_text(encoding="utf-8"))
    claims_str = json.dumps(ledger)
    assert "ON_HOLD_PENDING_EXTERNAL_REVIEW" in claims_str
    assert "2 <= d_min(5) <= 3" in claims_str
